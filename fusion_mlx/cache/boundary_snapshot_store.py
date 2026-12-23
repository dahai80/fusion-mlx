# SPDX-License-Identifier: Apache-2.0
"""
Boundary Snapshot SSD Store for FusionMLX.

Stores non-sliceable cache layer snapshots (e.g. ArraysCache) to SSD during
prefill, freeing GPU memory immediately.  At request completion the snapshots
are loaded back one block at a time for final SSD cache storage.

Uses the same async-write pattern as PagedSSDCacheManager: tensors are
serialized to raw bytes on the inference thread (Metal-safe), buffered in
``_pending_writes`` for instant read-back, and flushed to disk by a
background writer thread via ``_write_safetensors_no_mx``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import shutil
import struct
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .paged_ssd_cache import (
    HAS_MLX,
    _encode_shape,
    _extract_tensor_bytes,
    _has_zero_dim,
    _restore_tensor_from_bytes,
    _write_safetensors_no_mx,
)

if HAS_MLX:
    import mlx.core as mx

logger = logging.getLogger(__name__)


def _serialize_non_tensor_element(info: dict[str, str], key: str, elem: Any) -> None:
    if elem is None:
        info[key] = json.dumps({"type": "none"})
    elif isinstance(elem, (bool, int, float, str)):
        info[key] = json.dumps({"type": "json", "value": elem})
    elif isinstance(elem, (list, tuple)):
        try:
            encoded = json.dumps(elem)
        except (TypeError, ValueError):
            encoded = None
        if encoded is not None:
            info[key] = json.dumps(
                {"type": "json", "sequence": type(elem).__name__, "value": elem}
            )
            return
        logger.warning("Boundary snapshot cannot serialize non-tensor element: %s", key)
        info[key] = json.dumps({"type": "none"})
    else:
        logger.warning("Boundary snapshot cannot serialize non-tensor element: %s", key)
        info[key] = json.dumps({"type": "none"})


def _deserialize_non_tensor_element(info: dict[str, str], key: str) -> Any:
    encoded = info.get(key)
    if encoded is None:
        return None
    if encoded == "1":
        return None
    try:
        spec = json.loads(encoded)
        if not isinstance(spec, dict):
            logger.warning(
                "Boundary snapshot invalid non-tensor element metadata: %s", key
            )
            return None
        if spec.get("type") == "json":
            value = spec.get("value")
            if spec.get("sequence") == "tuple":
                return tuple(value)
            return value
        return None
    except (TypeError, ValueError, json.JSONDecodeError):
        logger.warning("Boundary snapshot invalid non-tensor element metadata: %s", key)
        return None


# Default queue bounds — overridden dynamically by memory pressure.
_DEFAULT_MAX_PENDING_WRITES = 128
_MIN_PENDING_WRITES = 16
_MAX_PENDING_WRITES_CAP = 512

_SOFT_LIMIT_PCT = 0.80

# Low-rank factorized storage for GDN (ArraysCache) recurrent states
# (issue #1702). Real generation with r=8 truncated states is bit-exact
# (fusion-research probe9), while int8 quantization diverges — the
# recursion reads the top singular directions and ignores the tail.
# Writer-thread SVD keeps the per-head matrix rank at max(energy_rank, 8),
# capped at 32; the floor matches the smallest probe-validated rank.
_LOWRANK_MIN_RANK = 8
_LOWRANK_MAX_RANK = 32
_LOWRANK_TAIL_ENERGY = 1e-3


def _lowrank_candidate(shape: list[int]) -> bool:
    # GDN recurrent state slots are (batch=1, heads, D, D). Other arrays
    # (KV tensors, conv states, anything non-square) stay dense.
    return len(shape) == 4 and shape[0] == 1 and shape[2] == shape[3] and shape[2] >= 64


def _st_bytes_to_np(raw: bytes, dtype_str: str, shape: list[int]):
    # numpy-only byte decode (writer thread must not touch the Metal
    # queue). BF16 has no native numpy dtype: its bits are the top 16
    # bits of fp32, so widen uint16 -> uint32 -> view as float32.
    import numpy as np

    if dtype_str == "BF16":
        bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (bits << 16).view(np.float32).reshape(shape)
    np_map = {
        "F32": np.float32,
        "F16": np.float16,
        "I8": np.int8,
        "I16": np.int16,
        "I32": np.int32,
        "I64": np.int64,
        "U8": np.uint8,
        "U16": np.uint16,
        "U32": np.uint32,
        "U64": np.uint64,
    }
    np_dtype = np_map.get(dtype_str, np.float32)
    return np.frombuffer(raw, dtype=np_dtype).reshape(shape)


def _bf16_bytes_from_np_f32(arr) -> bytes:
    # Round fp32 values to BF16 by truncating the mantissa via uint16
    # view of the top halves (matches MX bf16 storage closely enough for
    # state factors; probe9 validated bf16-rounded truncated states).
    import numpy as np

    bits = arr.astype(np.float32).view(np.uint32) >> 16
    return bits.astype(np.uint16).tobytes()


def _lowrank_reconstruct_state(u, s, v, orig_shape, out_dtype=None):
    # u: (H, r, D), s: (H, r), v: (H, r, D) -> dense (1, H, D, D).
    # einsum runs in F32 regardless of factor storage; the result is cast
    # to out_dtype (the source state dtype recorded in the spec) so
    # BF16-stored factors of an F32 state widen back instead of silently
    # downcasting the reconstructed state. Legacy specs without
    # orig_dtype fall back to u.dtype (F32 factors -> F32 state).
    approx = mx.einsum(
        "hrd,hr,hre->hde",
        u.astype(mx.float32),
        s.astype(mx.float32),
        v.astype(mx.float32),
    )
    target = out_dtype if out_dtype is not None else u.dtype
    return approx.reshape(orig_shape).astype(target)


def _spec_out_dtype(spec):
    # Source state dtype recorded in the lowrank spec. Legacy specs
    # (pre-BF16-factors) have no orig_dtype and fall back to u.dtype.
    name = spec.get("orig_dtype")
    if name == "F32":
        return mx.float32
    if name == "BF16":
        return mx.bfloat16
    if name == "F16":
        return mx.float16
    return None


# #1543: how long has_prefix waits for an async prefix write to flush before
# answering miss. Covers the immediate-repeat window only; a real miss pays
# at most this much latency once.
_PENDING_FLUSH_WAIT_S = 2.0
_PENDING_FLUSH_POLL_S = 0.05

_PREFIX_DEFAULT_MAX_BYTES = 20 * 1024 * 1024 * 1024

# Live store instances per base_dir, mirroring PagedSSDCacheManager's
# _ACTIVE_MANAGERS_BY_CACHE_DIR (#1299). _boundary_snapshots lives under the
# shared SSD cache dir, so a second engine's store init rmtree'ing it deletes
# the first store's in-flight writes (observed 2026-10-26: startup rmtree at
# 20:55:05 killed request 57633a26's background snapshot write with ENOENT).
_ACTIVE_STORES_BY_BASE_DIR: dict[str, int] = {}


class _PrefixEntry:
    __slots__ = (
        "prefix_hash",
        "token_count",
        "file_path",
        "size_bytes",
        "last_access",
    )

    def __init__(self, prefix_hash, token_count, file_path, size_bytes, last_access):
        self.prefix_hash = prefix_hash
        self.token_count = token_count
        self.file_path = file_path
        self.size_bytes = size_bytes
        self.last_access = last_access


class BoundarySnapshotSSDStore:
    """Temporary SSD storage for boundary cache snapshots.

    Stores ArraysCache/RotatingKVCache boundary snapshots to SSD during
    prefill to avoid GPU memory accumulation.  Files are ephemeral and
    cleaned up when the request completes or aborts.

    Parameters
    ----------
    base_dir : Path
        Parent directory for the SSD cache (typically ``paged_ssd_cache_dir``).
        Snapshots are stored under ``base_dir/_boundary_snapshots/``.
    """

    # Timeouts applied when acquiring _writer_busy from each cleanup
    # path. cleanup_request is called from the scheduler's abort hot
    # path (~3 sites) and must yield faster than cleanup_all, which
    # also runs at startup / reset where blocking longer is tolerable
    # in exchange for a stronger orphan-avoidance guarantee. The
    # worst-case impact on the timeout fallback is identical in both
    # paths — an orphan file in the recreated dir until the next
    # constructor cleanup — so the only knob is per-call latency.
    _CLEANUP_ALL_TIMEOUT_S = 5.0
    _CLEANUP_REQUEST_TIMEOUT_S = 2.0
    # Disk budget for the ephemeral _boundary_snapshots dir. Without a cap a
    # long-running server accumulates orphaned per-request snapshots until the
    # volume fills (observed: 224GB → "No space left on device" → scheduler
    # stall + image admission 507). Evicted snapshots degrade gracefully:
    # load() returns None on a missing file.
    _DISK_BUDGET_BYTES = 64 * 1024**3
    # #1032: max lifetime of a cancelled-request counter entry. A live writer
    # drains the counter (and removes the entry) well within this window; a
    # dead/stuck writer never does, so the entry auto-expires in
    # _is_cancelled instead of lingering for the process lifetime and
    # discarding every later save for the rid.
    _CANCELLED_TTL_S = 60.0

    def __init__(
        self,
        base_dir: Path,
        prefix_persist: bool = False,
        prefix_max_bytes: int | None = None,
        lowrank_gdn_state: bool = True,
        lowrank_tail_energy: float = _LOWRANK_TAIL_ENERGY,
    ) -> None:
        self._snapshot_dir = base_dir / "_boundary_snapshots"
        self._lowrank_gdn_state = lowrank_gdn_state
        # N48 probe (fusion-research 1126): per-head effective rank at 99%
        # energy is 1.2-10.9 on Qwen3.5-4B GDN states; relaxing the tail
        # energy trades bit-exactness for smaller snapshots. Default keeps
        # the probe9 bit-exact 0.1% tail.
        self._lowrank_tail_energy = float(lowrank_tail_energy)
        # Register before the rmtree decision so the count includes us.
        base_key = str(base_dir)
        _ACTIVE_STORES_BY_BASE_DIR[base_key] = (
            _ACTIVE_STORES_BY_BASE_DIR.get(base_key, 0) + 1
        )
        self._base_dir_key = base_key
        # Clean up orphaned files from previous crashes. Retry a few times:
        # rmtree can race with a dying writer thread recreating files, which
        # surfaces as Errno 66 and (before the retry) left 100s of GB of
        # orphans behind permanently.
        # Skip entirely while another live store shares this base_dir — its
        # writer may be mid-write (same shared-dir rule as the SSD orphan
        # sweep, #1299). Crash orphans still get reclaimed later by
        # _enforce_disk_budget and per-request cleanup_request.
        if self._snapshot_dir.exists():
            if _ACTIVE_STORES_BY_BASE_DIR.get(base_key, 0) > 1:
                logger.warning(
                    "Boundary snapshot startup rmtree skipped for %s: %d "
                    "BoundarySnapshotStore instances share this base_dir — "
                    "cleaning would delete live in-flight writes",
                    base_dir,
                    _ACTIVE_STORES_BY_BASE_DIR[base_key],
                )
            else:
                for _attempt in range(3):
                    try:
                        shutil.rmtree(self._snapshot_dir)
                        break
                    except Exception as e:
                        logger.warning(
                            "Failed to clean up orphaned boundary snapshots "
                            "(attempt %d/3): %s",
                            _attempt + 1,
                            e,
                        )
                        time.sleep(0.5)
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._disk_bytes = self._scan_disk_bytes()

        # request_id -> {token_count -> file_path}
        self._file_registry: dict[str, dict[int, Path]] = {}
        self._registry_lock = threading.Lock()

        # Pending writes buffer — raw bytes for instant read-back.
        # key: (request_id, token_count)
        self._pending_writes: dict[tuple[str, int], dict] = {}
        self._pending_lock = threading.Lock()

        # Cancelled requests with remaining queue item counts. Writer
        # thread decrements on each skip; entry is deleted when count
        # reaches zero, preventing unbounded growth. All access is
        # guarded by ``_cancelled_lock`` — the dict was previously
        # mutated unlocked from cleanup_request, cleanup_all, and the
        # writer thread, creating lost-cancellation and counter-
        # underflow races.
        #
        # Value is (remaining_count, created_monotonic). #1032: the
        # timestamp lets _is_cancelled expire entries whose writer never
        # drained the counter (dead/stuck thread) after _CANCELLED_TTL_S,
        # instead of the key lingering for the process lifetime.
        self._cancelled_requests: dict[str, tuple[int, float]] = {}
        self._cancelled_lock = threading.Lock()

        # Background writer thread.
        self._write_queue: queue.Queue = queue.Queue(
            maxsize=_DEFAULT_MAX_PENDING_WRITES
        )
        # Per-request rmtree ops drained by the writer thread between
        # write items. cleanup_request() must never block the scheduler
        # on _writer_busy — measured (#1879): the writer spends ~1s per
        # item serializing the next request's ~50-60MB snapshot, so a
        # blocking acquire stalled the scheduler ~0.9s per request.
        self._cleanup_queue: queue.Queue = queue.Queue()
        self._shutdown = threading.Event()
        # Held by the writer for the duration of each item's processing.
        # cleanup_all() acquires it after draining the queue so the writer
        # can't be mid-item (creating files inside the just-cleaned dir)
        # when rmtree runs.
        self._writer_busy = threading.Lock()
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="boundary-snapshot-writer",
            daemon=True,
        )
        self._writer_thread.start()

        # Cross-restart prefix-keyed persistence namespace. Unlike
        # _snapshot_dir (rmtree'd at startup + per-request, ephemeral),
        # _prefix_dir SURVIVES restart so prefix cache states can be reused
        # across server restarts. Opt-in via prefix_persist (default OFF).
        self._prefix_persist = prefix_persist
        self._prefix_dir = base_dir / "_prefix_snapshots"
        self._prefix_max_bytes = (
            prefix_max_bytes
            if prefix_max_bytes and prefix_max_bytes > 0
            else _PREFIX_DEFAULT_MAX_BYTES
        )
        self._prefix_index: dict[bytes, _PrefixEntry] = {}
        self._prefix_lock = threading.Lock()
        # #1543: snapshots enqueued but not yet flushed. has_prefix waits a
        # bounded window for these so an immediate repeat does not miss
        # warm-start while the async writer is still in flight.
        self._prefix_pending: set[tuple[bytes, int]] = set()
        self._prefix_total_bytes = 0
        self._prefix_stats = {
            "writes": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "load_failures": 0,
        }
        self._prefix_write_queue: queue.Queue | None = None
        self._prefix_shutdown = threading.Event()
        self._prefix_writer_thread = None
        self._prefix_writer_busy = threading.Lock()
        if prefix_persist:
            # NO rmtree here - prefix snapshots persist across restarts.
            self._prefix_dir.mkdir(parents=True, exist_ok=True)
            self._scan_prefix_dir()
            self._prefix_write_queue = queue.Queue(maxsize=_DEFAULT_MAX_PENDING_WRITES)
            self._prefix_writer_thread = threading.Thread(
                target=self._prefix_writer_loop,
                name="prefix-snapshot-writer",
                daemon=True,
            )
            self._prefix_writer_thread.start()
            logger.info(
                "Boundary prefix persistence enabled (dir=%s, max_bytes=%d)",
                self._prefix_dir,
                self._prefix_max_bytes,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(
        self,
        request_id: str,
        token_count: int,
        snapshot_cache: list[Any],
        extract_cache_states_fn: Callable,
    ) -> bool:
        """Serialize snapshot to SSD (non-blocking).

        Must be called from the inference thread (Metal-safe for mx.eval).

        Parameters
        ----------
        request_id : str
            Unique request identifier.
        token_count : int
            Token boundary count.
        snapshot_cache : list
            Per-layer cache objects (None for skipped sliceable layers).
        extract_cache_states_fn : callable
            ``Scheduler._extract_cache_states`` — converts raw cache objects
            to ``List[Dict[str, Any]]``.

        Returns
        -------
        bool
            True if successfully enqueued for writing.
        """
        if not HAS_MLX:
            return False

        try:
            # 1. Extract dict-format states on inference thread.
            extracted, model_cache_config = extract_cache_states_fn(snapshot_cache)
            if not extracted:
                return False

            # 2. Flatten tensors + metadata for safetensors serialization.
            tensors_raw, metadata = self._serialize_extracted(
                extracted, request_id, token_count
            )

            # 3. Buffer in pending writes for instant read-back.
            pw_key = (request_id, token_count)
            with self._pending_lock:
                self._pending_writes[pw_key] = {
                    "tensors_raw": tensors_raw,
                    "metadata": metadata,
                    "extracted": extracted,  # keep for cheap read-back
                }

            # 4. Compute file path and register.
            file_path = self._file_path(request_id, token_count)
            with self._registry_lock:
                self._file_registry.setdefault(request_id, {})[token_count] = file_path

            # Backpressure check: warn at 80% capacity so caller can
            # throttle new prefills before the hard cap drops snapshots.
            qsize = self._write_queue.qsize()
            soft_limit = int(_DEFAULT_MAX_PENDING_WRITES * _SOFT_LIMIT_PCT)
            if qsize >= soft_limit:
                logger.warning(
                    "Boundary snapshot write queue at %d/%d (%.0f%%) — "
                    "backpressure active; consider reducing concurrent prefills",
                    qsize,
                    _DEFAULT_MAX_PENDING_WRITES,
                    qsize / _DEFAULT_MAX_PENDING_WRITES * 100,
                )

            # 5. Enqueue for background write (hard capacity check).
            # TODO: make this bound dynamic on MLX allocator pressure
            # (see _MIN_PENDING_WRITES / _MAX_PENDING_WRITES_CAP). The
            # original 5b8607cf refactor referenced a
            # _get_dynamic_queue_bound method that was never defined,
            # so every save() raised AttributeError and returned False
            # — silently breaking cross-restart prefix cache (#257).
            max_bound = _DEFAULT_MAX_PENDING_WRITES
            if qsize >= max_bound:
                # Queue at dynamic capacity — drop snapshot to protect memory
                logger.warning(
                    "Boundary snapshot queue at dynamic capacity (%d/%d), "
                    "dropping snapshot %s/%d",
                    qsize,
                    max_bound,
                    request_id,
                    token_count,
                )
                with self._pending_lock:
                    self._pending_writes.pop(pw_key, None)
                with self._registry_lock:
                    req_files = self._file_registry.get(request_id)
                    if req_files is not None:
                        req_files.pop(token_count, None)
                        if not req_files:
                            self._file_registry.pop(request_id, None)
                return False
            try:
                self._write_queue.put_nowait((pw_key, tensors_raw, metadata, file_path))
            except queue.Full:
                # Roll back the pending + registry entries: with no
                # queue item the writer can never decrement
                # _cancelled_requests for this entry, so if a later
                # cleanup_request counts it the rid stays pinned in
                # _cancelled_requests forever and every subsequent
                # save under that rid is silently discarded by the
                # _is_cancelled gates. The previous "stays in memory
                # only" promise was already broken because cleanup
                # discards the in-memory copy anyway.
                logger.warning(
                    "Boundary snapshot write queue full, dropping snapshot %s/%d",
                    request_id,
                    token_count,
                )
                with self._pending_lock:
                    self._pending_writes.pop(pw_key, None)
                with self._registry_lock:
                    req_files = self._file_registry.get(request_id)
                    if req_files is not None:
                        req_files.pop(token_count, None)
                        if not req_files:
                            self._file_registry.pop(request_id, None)
                return False

            return True

        except Exception as e:
            logger.debug("Failed to save boundary snapshot: %s", e)
            return False

    def load(
        self,
        request_id: str,
        token_count: int,
    ) -> list[dict[str, Any]] | None:
        """Load a snapshot, returning extracted cache state dicts.

        Checks the in-memory pending-writes buffer first (zero I/O), then
        falls back to reading the safetensors file from disk.

        Returns
        -------
        list or None
            List of per-layer dicts matching ``_extract_cache_states`` output
            format, or None on failure.
        """
        pw_key = (request_id, token_count)

        # Fast path: still in pending writes buffer.
        with self._pending_lock:
            pending = self._pending_writes.get(pw_key)
            if pending is not None:
                extracted = pending.get("extracted")
                if extracted is not None:
                    return extracted

                # Fallback: reconstruct from raw bytes.
                tensors_raw = pending.get("tensors_raw")
                metadata = pending.get("metadata")
                if tensors_raw and metadata:
                    return self._deserialize(tensors_raw, metadata)

        # Slow path: read from disk.
        file_path = self._file_path(request_id, token_count)
        if not file_path.exists():
            return None

        try:
            data = mx.load(str(file_path), return_metadata=True)
            if isinstance(data, tuple) and len(data) == 2:
                arrays, metadata = data
            else:
                return None
            return self._reconstruct_from_safetensors(arrays, metadata)
        except Exception as e:
            logger.debug(
                "Failed to load boundary snapshot %s/%d: %s",
                request_id,
                token_count,
                e,
            )
            return None

    def has(self, request_id: str, token_count: int) -> bool:
        """Check if a snapshot exists (in memory or on disk)."""
        pw_key = (request_id, token_count)
        with self._pending_lock:
            if pw_key in self._pending_writes:
                return True
        with self._registry_lock:
            req_files = self._file_registry.get(request_id)
            if req_files and token_count in req_files:
                return True
        return False

    def cleanup_request(self, request_id: str) -> None:
        """Delete all snapshot files and pending writes for a request.

        Caller must guarantee no async store_cache worker is still reading
        snapshots for this request — concurrent ``rmtree`` here would race
        the worker's :meth:`load` calls and silently strip block storage.
        :class:`fusion_mlx.scheduler.Scheduler` defers this call until the
        ``store_future`` for ``request_id`` is done.

        Marks the request cancelled, then hands the ``rmtree`` to the
        writer thread via ``_cleanup_queue`` (non-blocking). The writer
        serializes the removal with in-flight write items under
        ``_writer_busy``, so a late ``os.rename`` cannot recreate files
        after the removal runs — the same guarantee the old blocking
        ``_writer_busy.acquire`` provided, without stalling the caller
        (scheduler hot path) while the writer serializes a large
        snapshot (~1s per item, #1879). If the writer thread is dead,
        removal runs inline.

        The cancelled-counter is bumped additively and only when at
        least one pending item exists for the rid — see the inline
        comment at the bump site for the two distinct bugs that
        rules out (stale ``rid: 0`` after a timeout for an empty
        cleanup, and overwrites racing with re-entrant cleanup_request
        calls for the same rid).
        """
        # Atomically: count pending items for this rid, drop them, mark
        # the rid cancelled. Holding both locks during the snapshot is
        # required to keep the counter consistent with what the writer
        # will see — a save() call from another thread cannot interleave
        # an enqueue between our count and our cancellation mark.
        #
        # The bump is additive (``get + count``) and skipped entirely
        # when ``count == 0``. Both rules close real bugs:
        #   * Skip-on-zero: cleanup_request("X") for an rid with no
        #     pending items previously wrote ``cancelled[X] = 0`` then
        #     popped it on the acquired path. On the timeout fallback
        #     the pop never runs and the ``X: 0`` entry lingers for
        #     the process lifetime — every subsequent save() under
        #     that rid (or any later reuse of the same string) is
        #     discarded by the writer's ``_is_cancelled`` gates,
        #     which check key membership not value > 0. The counter
        #     must only exist when there is at least one in-flight
        #     item to drain it.
        #   * Additive: a re-entrant cleanup_request("X") for an rid
        #     that already has an in-flight cancellation must NOT
        #     overwrite the previous count. The writer's
        #     ``cleared_by_cleanup`` branch + ``_writer_busy`` lock
        #     together close the file-write race today, but the
        #     per-item dec_cancelled bookkeeping still has to balance.
        #     Overwriting drops the remaining decs on the floor; on
        #     the next ``save()`` under the same rid the writer would
        #     see a non-zero counter from the earlier batch and
        #     silently discard the new item.
        with self._pending_lock:
            keys_to_remove = [k for k in self._pending_writes if k[0] == request_id]
            count = len(keys_to_remove)
            for key in keys_to_remove:
                del self._pending_writes[key]
            if count > 0:
                with self._cancelled_lock:
                    existing = self._cancelled_requests.get(request_id)
                    if existing is None:
                        self._cancelled_requests[request_id] = (
                            count,
                            time.monotonic(),
                        )
                    else:
                        # #1032: bump the count but keep the original
                        # timestamp so a burst of re-cancels cannot refresh
                        # the TTL forever — a dead writer's entry must still
                        # expire.
                        self._cancelled_requests[request_id] = (
                            existing[0] + count,
                            existing[1],
                        )

        # Remove from registry.
        with self._registry_lock:
            self._file_registry.pop(request_id, None)

        # Hand the rmtree to the writer thread instead of blocking on
        # _writer_busy. The old blocking acquire (timeout 2.0s) stalled
        # the scheduler hot path for ~0.9s per request whenever the
        # writer was mid-item (#1879). FIFO serialization on the writer
        # thread gives the same late-rename safety by construction: by
        # the time the op runs, every write item enqueued before this
        # cleanup has consulted ``_is_cancelled`` (and been decremented
        # from the counter), so popping the counter here matches the
        # old acquired-path semantics. If the writer thread is dead,
        # remove inline — there is no writer left to race.
        if self._writer_thread.is_alive():
            self._cleanup_queue.put_nowait(request_id)
        else:
            logger.warning(
                "cleanup_request(%s): writer thread dead — removing files inline",
                request_id,
            )
            self._rmtree_request_dir(request_id)
            with self._cancelled_lock:
                self._cancelled_requests.pop(request_id, None)

    def _rmtree_request_dir(self, request_id: str) -> None:
        req_dir = self._snapshot_dir / request_id
        if req_dir.exists():
            try:
                shutil.rmtree(req_dir)
            except Exception as e:
                logger.debug("Failed to clean up snapshots for %s: %s", request_id, e)

    def cleanup_all(self) -> None:
        """Delete all snapshot files (for reset/startup).

        Synchronizes with the background writer: we drain the queue to
        prevent it from starting a new item, then acquire ``_writer_busy``
        to wait until any item it had already pulled finishes. Without
        this barrier the writer can create ``req-X/temp.safetensors``
        and ``os.rename`` it to its final path *after* we've already
        rmtree'd and recreated the snapshot directory, leaving an
        orphaned file behind.

        Threading: concurrent ``save()`` is safe because the writer
        consults ``_pending_writes`` and ``_is_cancelled`` while
        holding ``_writer_busy``, and ``cleanup_all`` clears both
        under the same lock before rmtree. The earlier "must run on
        the save() thread" constraint is therefore no longer required.
        """
        # Drain write queue so the writer thread doesn't process stale
        # items after the directory is deleted. Put_nowait the sentinel
        # back so shutdown still sees it; on Full just drop and let
        # shutdown re-issue.
        while True:
            try:
                item = self._write_queue.get_nowait()
                if item is None:  # Sentinel — put it back for shutdown.
                    try:
                        self._write_queue.put_nowait(item)
                    except queue.Full:
                        # Drop the sentinel; shutdown will re-enqueue.
                        # If cleanup_all is the LAST call before process
                        # exit without an explicit shutdown(), the writer
                        # thread will only be reaped on daemon teardown.
                        logger.debug("cleanup_all: dropped writer-sentinel on Full")
                    break
            except queue.Empty:
                break

        # Wait for the writer to finish any item it had already pulled.
        # When we own _writer_busy the writer is between items, and we
        # just drained the queue so no new item can start. Bounded so a
        # stuck writer (slow disk, dead thread) cannot deadlock callers
        # — scheduler calls cleanup_all() from its abort / reset hot
        # path. After the timeout we proceed anyway: the worst case is
        # an orphaned file in the recreated directory, which next
        # startup's cleanup_all() will clear.
        acquired = self._writer_busy.acquire(timeout=self._CLEANUP_ALL_TIMEOUT_S)
        try:
            if not acquired:
                logger.warning(
                    "cleanup_all: writer thread did not yield within "
                    "%.1fs; proceeding with rmtree — late-rename may "
                    "orphan a file under the recreated snapshot dir "
                    "until next startup.",
                    self._CLEANUP_ALL_TIMEOUT_S,
                )
            with self._pending_lock:
                self._pending_writes.clear()
            with self._registry_lock:
                self._file_registry.clear()
            with self._cancelled_lock:
                # Only safe to clear when we own _writer_busy — otherwise
                # a writer mid-_dec_cancelled would race. On timeout we
                # leave the counter intact so the rescue path stays
                # effective for in-flight items.
                if acquired:
                    self._cancelled_requests.clear()

            if self._snapshot_dir.exists():
                try:
                    shutil.rmtree(self._snapshot_dir)
                except Exception as e:
                    logger.debug("Failed to clean up all boundary snapshots: %s", e)
            self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        finally:
            if acquired:
                self._writer_busy.release()

    def shutdown(self) -> None:
        """Stop background writer thread."""
        remaining = _ACTIVE_STORES_BY_BASE_DIR.get(self._base_dir_key, 1) - 1
        if remaining > 0:
            _ACTIVE_STORES_BY_BASE_DIR[self._base_dir_key] = remaining
        else:
            _ACTIVE_STORES_BY_BASE_DIR.pop(self._base_dir_key, None)
        self._shutdown.set()
        try:
            self._write_queue.put_nowait(None)  # Sentinel
        except queue.Full:
            pass
        self._writer_thread.join(timeout=5.0)
        # Writer may have exited on the sentinel with cleanup ops still
        # queued — drain them inline (no writer left to race).
        while True:
            try:
                request_id = self._cleanup_queue.get_nowait()
            except queue.Empty:
                break
            self._rmtree_request_dir(request_id)
        if self._prefix_persist and self._prefix_writer_thread is not None:
            self._prefix_shutdown.set()
            if self._prefix_write_queue is not None:
                try:
                    self._prefix_write_queue.put_nowait(None)  # Sentinel
                except queue.Full:
                    pass
            self._prefix_writer_thread.join(timeout=5.0)

    # ------------------------------------------------------------------
    # Cross-restart prefix persistence
    # ------------------------------------------------------------------

    @staticmethod
    def compute_prefix_chain_hashes(
        token_ids,
        block_size: int,
        model_name: str,
        cache_namespace: str = "default",
    ) -> list[bytes]:
        """Chain-hash each full-block boundary of token_ids.

        hash_k = sha256(hash_{k-1} || block_k_tokens || model_name).
        Incremental -> O(N) for all boundaries. Stable across restart
        so a re-hashed prompt prefix matches a previously persisted one.
        """
        hashes: list[bytes] = []
        if block_size <= 0 or not token_ids:
            return hashes
        parent = b""
        model_bytes = model_name.encode("utf-8")
        namespace = str(cache_namespace or "default")
        namespace_bytes = (
            b"fusion-mlx-namespace-v1\0" + namespace.encode("utf-8") + b"\0"
            if namespace != "default"
            else b""
        )
        n_full = len(token_ids) // block_size
        for k in range(n_full):
            start = k * block_size
            block = token_ids[start : start + block_size]
            h = hashlib.sha256()
            h.update(parent)
            h.update(struct.pack(f"<{len(block)}i", *block))
            h.update(model_bytes)
            h.update(namespace_bytes)
            parent = h.digest()
            hashes.append(parent)
        return hashes

    @staticmethod
    def compute_tail_prefix_hash(
        token_ids,
        block_size: int,
        model_name: str,
        cache_namespace: str = "default",
    ) -> tuple[bytes, int] | None:
        """Domain-separated hash for a NON-block-aligned tail snapshot (#1532).

        Chain-hashes the full-block prefix exactly like
        compute_prefix_chain_hashes, then folds in the trailing tokens under
        a ``b"tail"`` domain separator so a tail key can never collide with
        a block-boundary key. Returns (hash, token_count) where token_count
        is len(token_ids) — the caller snapshots state valid at exactly this
        many tokens. Returns None for empty input.
        """
        if not token_ids or block_size <= 0:
            return None
        chain = BoundarySnapshotSSDStore.compute_prefix_chain_hashes(
            token_ids, block_size, model_name, cache_namespace
        )
        parent = chain[-1] if chain else b""
        tail_start = (len(token_ids) // block_size) * block_size
        tail = token_ids[tail_start:]
        h = hashlib.sha256()
        h.update(parent)
        h.update(b"tail")
        h.update(struct.pack(f"<{len(tail)}i", *tail))
        h.update(model_name.encode("utf-8"))
        namespace = str(cache_namespace or "default")
        if namespace != "default":
            h.update(b"fusion-mlx-namespace-v1\0")
            h.update(namespace.encode("utf-8"))
            h.update(b"\0")
        return h.digest(), len(token_ids)

    def _prefix_file_path(self, prefix_hash: bytes, token_count: int) -> Path:
        hex_hash = prefix_hash.hex()
        return self._prefix_dir / hex_hash[:2] / f"{hex_hash}_{token_count}.safetensors"

    def save_prefix(
        self,
        prefix_hash: bytes,
        token_count: int,
        snapshot_cache: list[Any],
        extract_cache_states_fn: Callable,
        model_name: str,
    ) -> bool:
        """Persist a prefix-keyed snapshot to SSD (non-blocking, survives restart).

        Called from the inference thread (Metal-safe for mx.eval). Reuses the
        same safetensors format as the in-session save(). Returns False when
        persistence is disabled, inputs are invalid, or the write queue is full.
        """
        if not HAS_MLX or not self._prefix_persist:
            return False
        if not prefix_hash or token_count <= 0:
            return False
        try:
            extracted, _model_cache_config = extract_cache_states_fn(snapshot_cache)
            if not extracted:
                return False
            tensors_raw, metadata = self._serialize_extracted(
                extracted, f"prefix:{prefix_hash.hex()[:8]}", token_count
            )
            metadata["prefix_model_name"] = model_name
            file_path = self._prefix_file_path(prefix_hash, token_count)
            qsize = self._prefix_write_queue.qsize()
            soft_limit = int(_DEFAULT_MAX_PENDING_WRITES * _SOFT_LIMIT_PCT)
            if qsize >= soft_limit:
                logger.warning(
                    "Prefix snapshot write queue at %d/%d - backpressure active",
                    qsize,
                    _DEFAULT_MAX_PENDING_WRITES,
                )
            if qsize >= _DEFAULT_MAX_PENDING_WRITES:
                logger.warning(
                    "Prefix snapshot queue full, dropping %s/%d",
                    prefix_hash.hex()[:8],
                    token_count,
                )
                return False
            try:
                self._prefix_write_queue.put_nowait(
                    (prefix_hash, token_count, tensors_raw, metadata, file_path)
                )
            except queue.Full:
                logger.warning(
                    "Prefix snapshot queue full (race), dropping %s/%d",
                    prefix_hash.hex()[:8],
                    token_count,
                )
                return False
            with self._prefix_lock:
                self._prefix_pending.add((prefix_hash, token_count))
            return True
        except Exception as e:
            logger.debug("Failed to save prefix snapshot: %s", e)
            return False

    def has_prefix(self, prefix_hash: bytes, token_count: int) -> bool:
        if not self._prefix_persist or not prefix_hash:
            return False
        # #1543: the tail snapshot save is async. A repeat that lands inside
        # the flush window would otherwise miss warm-start and pay a full
        # tail re-prefill. Wait a bounded time for the pending write instead.
        deadline = time.monotonic() + _PENDING_FLUSH_WAIT_S
        while True:
            with self._prefix_lock:
                entry = self._prefix_index.get(prefix_hash)
                if entry is not None:
                    return entry.token_count == token_count
                pending = (prefix_hash, token_count) in self._prefix_pending
            if not pending or time.monotonic() >= deadline:
                return False
            time.sleep(_PENDING_FLUSH_POLL_S)

    def find_prefix_snapshot(
        self,
        prefix_hashes: list[bytes],
    ) -> tuple[bytes, int] | None:
        """Return (prefix_hash, token_count) of the longest cached boundary.

        prefix_hashes must be ordered by increasing boundary (output of
        compute_prefix_chain_hashes). Returns None when none are present.
        """
        if not self._prefix_persist or not prefix_hashes:
            return None
        best: tuple[bytes, int] | None = None
        with self._prefix_lock:
            for prefix_hash in prefix_hashes:
                entry = self._prefix_index.get(prefix_hash)
                if entry is not None:
                    best = (entry.prefix_hash, entry.token_count)
        return best

    def load_prefix(
        self,
        prefix_hash: bytes,
        token_count: int,
    ) -> list[dict[str, Any]] | None:
        """Load a prefix snapshot, returning extracted cache state dicts.

        Returns None when persistence is disabled or the snapshot is absent /
        unreadable. Bumps last_access (LRU) on a hit.
        """
        if not self._prefix_persist or not prefix_hash:
            return None
        file_path = self._prefix_file_path(prefix_hash, token_count)
        with self._prefix_lock:
            entry = self._prefix_index.get(prefix_hash)
            if entry is not None and entry.token_count == token_count:
                entry.last_access = time.time()
        if not file_path.exists():
            logger.debug(
                "Prefix snapshot missing on disk: %s/%d",
                prefix_hash.hex()[:8],
                token_count,
            )
            return None
        try:
            data = mx.load(str(file_path), return_metadata=True)
            if isinstance(data, tuple) and len(data) == 2:
                arrays, metadata = data
            else:
                return None
            return self._reconstruct_from_safetensors(arrays, metadata)
        except Exception as e:
            logger.debug(
                "Failed to load prefix snapshot %s/%d: %s",
                prefix_hash.hex()[:8],
                token_count,
                e,
            )
            return None

    def get_prefix_stats(self) -> dict:
        if not self._prefix_persist:
            return {}
        with self._prefix_lock:
            return {
                **self._prefix_stats,
                "entries": len(self._prefix_index),
                "total_bytes": self._prefix_total_bytes,
                "max_bytes": self._prefix_max_bytes,
            }

    def cleanup_prefix_all(self) -> None:
        """Clear all prefix snapshots (manual reset / tests).

        Does NOT affect the in-session _snapshot_dir. Drains the prefix write
        queue and acquires _prefix_writer_busy so the writer is not mid-write.
        """
        if not self._prefix_persist:
            return
        if self._prefix_write_queue is not None:
            while True:
                try:
                    item = self._prefix_write_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    try:
                        self._prefix_write_queue.put_nowait(None)
                    except queue.Full:
                        pass
                    break
        acquired = self._prefix_writer_busy.acquire(timeout=self._CLEANUP_ALL_TIMEOUT_S)
        try:
            with self._prefix_lock:
                self._prefix_index.clear()
                self._prefix_total_bytes = 0
            if self._prefix_dir.exists():
                try:
                    shutil.rmtree(self._prefix_dir)
                except Exception as e:
                    logger.debug("Failed to clean up prefix snapshots: %s", e)
            self._prefix_dir.mkdir(parents=True, exist_ok=True)
        finally:
            if acquired:
                self._prefix_writer_busy.release()

    def _scan_prefix_dir(self) -> None:
        """Rebuild _prefix_index from on-disk prefix snapshots at startup.

        Cheap: parses filename (hex_hash, token_count) + stat() for size/mtime.
        Does NOT load tensor data. num_layers / model_name validated lazily at
        load_prefix time against the safetensors metadata.
        """
        if not self._prefix_dir.exists():
            return
        scanned = 0
        total = 0
        tmp_orphans = 0
        dedupe_drops = 0
        stale: list[Path] = []
        for path in self._prefix_dir.rglob("*.safetensors"):
            name = path.stem
            if name.endswith("_tmp"):
                # Crash orphan from a killed writer: temp file never renamed.
                # Not a valid snapshot (token_count suffix missing) and never
                # accounted — unlink so the space is reclaimed.
                try:
                    path.unlink()
                    tmp_orphans += 1
                except OSError as e:
                    logger.debug("Failed to unlink tmp snapshot %s: %s", path, e)
                continue
            if "_" not in name:
                continue
            hex_hash, tc_str = name.rsplit("_", 1)
            try:
                token_count = int(tc_str)
                prefix_hash = bytes.fromhex(hex_hash)
            except ValueError:
                continue
            if len(prefix_hash) != 32:
                continue
            try:
                size_bytes = path.stat().st_size
                mtime = path.stat().st_mtime
            except OSError:
                continue
            with self._prefix_lock:
                existing = self._prefix_index.get(prefix_hash)
                if existing is not None:
                    # One snapshot per prefix hash (index is keyed by hash).
                    # A second file for the same hash means an overwrite left
                    # two token_count variants on disk across restarts; keep
                    # the newest and drop the other or it leaks forever while
                    # inflating _prefix_total_bytes.
                    if existing.last_access >= mtime:
                        stale.append(path)
                        continue
                    stale.append(existing.file_path)
                    self._prefix_total_bytes -= existing.size_bytes
                    scanned -= 1
                    total -= existing.size_bytes
                entry = _PrefixEntry(
                    prefix_hash=prefix_hash,
                    token_count=token_count,
                    file_path=path,
                    size_bytes=size_bytes,
                    last_access=mtime,
                )
                self._prefix_index[prefix_hash] = entry
                self._prefix_total_bytes += size_bytes
            scanned += 1
            total += size_bytes
        for p in stale:
            try:
                p.unlink()
                dedupe_drops += 1
            except OSError as e:
                logger.debug("Failed to unlink stale snapshot %s: %s", p, e)
        if scanned or tmp_orphans or dedupe_drops:
            logger.info(
                "Recovered %d prefix snapshots (%.2f MiB) from %s "
                "(tmp orphans removed: %d, stale duplicates removed: %d)",
                scanned,
                total / (1024 * 1024),
                self._prefix_dir,
                tmp_orphans,
                dedupe_drops,
            )
        # Cap was not enforced while the process was down; disk may already be
        # over budget. Evict now instead of waiting for the first new write.
        self._enforce_prefix_cap()

    def _prefix_writer_loop(self) -> None:
        while not self._prefix_shutdown.is_set():
            try:
                item = self._prefix_write_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if item is None:
                break
            with self._prefix_writer_busy:
                self._process_prefix_write_item(item)

    def _process_prefix_write_item(self, item) -> None:
        prefix_hash, token_count, tensors_raw, metadata, file_path = item
        temp_path = None
        stale_file_to_unlink = None
        try:
            if self._lowrank_gdn_state:
                tensors_raw, metadata = self._factorize_gdn_state_tensors(
                    tensors_raw, metadata
                )
            file_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = file_path.with_name(file_path.stem + "_tmp.safetensors")
            _write_safetensors_no_mx(str(temp_path), tensors_raw, metadata)
            os.rename(str(temp_path), str(file_path))
            try:
                size_bytes = file_path.stat().st_size
            except OSError:
                size_bytes = 0
            now = time.time()
            with self._prefix_lock:
                existing = self._prefix_index.get(prefix_hash)
                if existing is not None:
                    # #1017: unconditionally subtract the old entry's bytes
                    # so _prefix_total_bytes stays honest. When token_count
                    # differs the old file is a separate path on disk
                    # (filename embeds token_count) — collect it for unlink
                    # outside the lock so it does not leak forever and
                    # escape _enforce_prefix_cap. On a same-token_count
                    # overwrite the rename already atomically replaced the
                    # file, so no separate unlink is needed.
                    self._prefix_total_bytes -= existing.size_bytes
                    if (
                        existing.token_count != token_count
                        and existing.file_path != file_path
                    ):
                        stale_file_to_unlink = existing.file_path
                entry = _PrefixEntry(
                    prefix_hash=prefix_hash,
                    token_count=token_count,
                    file_path=file_path,
                    size_bytes=size_bytes,
                    last_access=now,
                )
                self._prefix_index[prefix_hash] = entry
                self._prefix_total_bytes += size_bytes
                self._prefix_stats["writes"] += 1
            if stale_file_to_unlink is not None:
                try:
                    if stale_file_to_unlink.exists():
                        stale_file_to_unlink.unlink()
                except OSError as e:
                    logger.debug(
                        "Prefix snapshot overwrite unlink failed: %s: %s",
                        stale_file_to_unlink,
                        e,
                    )
            self._enforce_prefix_cap()
        except Exception as e:
            logger.debug("Prefix snapshot background write failed: %s", e)
            for p in (temp_path, file_path):
                try:
                    if p is not None and p.exists():
                        p.unlink()
                except Exception as e:
                    # P3 (#811): bare pass swallowed the unlink failure
                    # silently. Log it (best-effort cleanup, not fatal) so a
                    # permissions/disk error is visible, not invisible.
                    logger.debug("prefix snapshot temp cleanup unlink failed: %s", e)
        finally:
            with self._prefix_lock:
                self._prefix_pending.discard((prefix_hash, token_count))

    def _enforce_prefix_cap(self) -> None:
        """LRU-evict prefix snapshots until under the disk cap.

        O(N) scan per eviction (rare - only when over cap). Files unlinked
        outside the lock to avoid holding it during I/O.
        """
        if self._prefix_max_bytes <= 0:
            return
        victims: list[_PrefixEntry] = []
        with self._prefix_lock:
            while (
                self._prefix_total_bytes > self._prefix_max_bytes and self._prefix_index
            ):
                lru_hash = None
                lru_entry = None
                for h, e in self._prefix_index.items():
                    if lru_entry is None or e.last_access < lru_entry.last_access:
                        lru_hash = h
                        lru_entry = e
                if lru_entry is None:
                    break
                self._prefix_index.pop(lru_hash, None)
                self._prefix_total_bytes -= lru_entry.size_bytes
                self._prefix_stats["evictions"] += 1
                victims.append(lru_entry)
        for victim in victims:
            try:
                if victim.file_path.exists():
                    victim.file_path.unlink()
            except Exception as e:
                logger.debug("Failed to unlink evicted prefix snapshot: %s", e)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _is_cancelled(self, request_id: str) -> bool:
        """Thread-safe check for cancellation.

        #1032: entries carry a creation timestamp and auto-expire after
        _CANCELLED_TTL_S. A live writer drains the counter (removing the
        entry) well within that window; a dead/stuck writer never does, so
        without the TTL the key would linger for the process lifetime and
        discard every subsequent save for the rid.
        """
        with self._cancelled_lock:
            entry = self._cancelled_requests.get(request_id)
            if entry is None:
                return False
            _count, created = entry
            if time.monotonic() - created > self._CANCELLED_TTL_S:
                self._cancelled_requests.pop(request_id, None)
                return False
            return True

    def _dec_cancelled(self, request_id: str) -> None:
        """Decrement cancelled counter under lock; remove entry when
        exhausted. Atomic read-modify-write closes the underflow race
        between two writer-thread iterations / cleanup_all clears."""
        with self._cancelled_lock:
            entry = self._cancelled_requests.get(request_id)
            if entry is None:
                return
            count, created = entry
            remaining = count - 1
            if remaining <= 0:
                self._cancelled_requests.pop(request_id, None)
            else:
                self._cancelled_requests[request_id] = (remaining, created)

    def _file_path(self, request_id: str, token_count: int) -> Path:
        return self._snapshot_dir / request_id / f"{token_count}.safetensors"

    def _scan_disk_bytes(self) -> int:
        """Total bytes of snapshot files currently on disk."""
        total = 0
        try:
            for p in self._snapshot_dir.rglob("*.safetensors"):
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        except Exception as e:
            logger.debug("boundary snapshot disk scan failed: %s", e)
        return total

    def _enforce_disk_budget(self) -> None:
        """Evict oldest snapshot files when the dir exceeds the disk budget.

        Called on the writer thread after each successful write. Eviction is
        safe: load() returns None for a missing file and the scheduler treats
        that as a cache miss. Registry entries for evicted files are dropped
        so has() stays truthful.
        """
        if self._disk_bytes <= self._DISK_BUDGET_BYTES:
            return
        try:
            files = [
                p
                for p in self._snapshot_dir.rglob("*.safetensors")
                if not p.name.endswith("_tmp.safetensors")
            ]
            now = time.time()

            # Oldest first; mtime fallback to now so unstat'able files go first.
            def _mtime(p: Path) -> float:
                try:
                    return p.stat().st_mtime
                except OSError:
                    return now

            files.sort(key=_mtime)
            freed = 0
            paths_evicted: set[Path] = set()
            for p in files:
                if self._disk_bytes - freed <= self._DISK_BUDGET_BYTES:
                    break
                try:
                    size = p.stat().st_size
                    p.unlink()
                    freed += size
                    paths_evicted.add(p)
                except OSError as e:
                    logger.debug("boundary snapshot evict failed at %s: %s", p, e)
            if freed:
                self._disk_bytes -= freed
                logger.info(
                    "Boundary snapshot disk budget exceeded: evicted %d files "
                    "(%.1f GB freed, %.1f GB remaining)",
                    len(paths_evicted),
                    freed / 1024**3,
                    self._disk_bytes / 1024**3,
                )
                # Drop registry entries pointing at evicted files.
                with self._registry_lock:
                    for rid in list(self._file_registry):
                        req_files = self._file_registry[rid]
                        for tc, fp in list(req_files.items()):
                            if fp in paths_evicted:
                                req_files.pop(tc, None)
                        if not req_files:
                            self._file_registry.pop(rid, None)
        except Exception as e:
            logger.debug("boundary snapshot disk budget check failed: %s", e)

    def _writer_loop(self) -> None:
        """Background thread that writes safetensors files."""
        while not self._shutdown.is_set():
            try:
                item = self._write_queue.get(timeout=1.0)
                got_item = True
            except queue.Empty:
                got_item = False

            if got_item:
                if item is None:  # Sentinel
                    break

                # Hold _writer_busy for the entire item's lifetime so
                # cleanup_all() can serialize with us — otherwise it can
                # rmtree the snapshot directory while we're mid-write and
                # we'd recreate ``req-X/`` underneath it, leaving an
                # orphaned file after the cleanup returns.
                with self._writer_busy:
                    self._process_write_item(item)
            # Deferred per-request cleanups run between items, under the
            # same _writer_busy serialization as writes.
            self._drain_cleanup_queue()

    def _drain_cleanup_queue(self) -> None:
        while True:
            try:
                request_id = self._cleanup_queue.get_nowait()
            except queue.Empty:
                return
            with self._writer_busy:
                self._rmtree_request_dir(request_id)
                # All writes enqueued before this op already consulted
                # the cancelled counter (FIFO); drop it so a future
                # racing save() can't leave it elevated forever.
                with self._cancelled_lock:
                    self._cancelled_requests.pop(request_id, None)

    def _factorize_gdn_state_tensors(self, tensors_raw, metadata):
        """Replace dense GDN state tensors with low-rank factors (writer thread).

        numpy-only: the writer must not touch the Metal queue. Candidate
        tensors are (1, H, D, D) ArraysCache state slots; every other
        element passes through untouched. Per-head rank is
        max(energy_rank, 8) capped at 32 — the floor matches the smallest
        probe-validated lossless rank (issue #1702). On any failure the
        dense tensor is written unchanged: compression must never break
        snapshot persistence.
        """
        if not self._lowrank_gdn_state:
            return tensors_raw, metadata
        try:
            layer_info = json.loads(metadata["layer_info"])
        except (KeyError, ValueError, json.JSONDecodeError):
            return tensors_raw, metadata
        import numpy as np

        changed = False
        saved_bytes = 0
        for i, info in enumerate(layer_info):
            if info.get("has_state") != "true" or "state_count" not in info:
                continue
            try:
                count = int(info["state_count"])
            except (ValueError, TypeError):
                continue
            for k in range(count):
                key = f"layer_{i}_state_{k}"
                if key not in tensors_raw:
                    continue
                raw, dtype_str, shape = tensors_raw[key]
                if not _lowrank_candidate(shape):
                    continue
                try:
                    heads, dim = shape[1], shape[2]
                    mat = _st_bytes_to_np(raw, dtype_str, shape)[0]
                    u_h, s_h, v_h, ranks = [], [], [], []
                    with np.errstate(all="ignore"):
                        for h in range(heads):
                            u, s, vt = np.linalg.svd(mat[h], full_matrices=False)
                            energy = np.cumsum(s * s)
                            total = float(energy[-1])
                            if total <= 0.0 or not np.isfinite(total):
                                r = 1
                            else:
                                r_energy = int(
                                    np.searchsorted(
                                        energy,
                                        total * (1 - self._lowrank_tail_energy),
                                    )
                                    + 1
                                )
                                r = min(
                                    max(r_energy, _LOWRANK_MIN_RANK),
                                    _LOWRANK_MAX_RANK,
                                    len(s),
                                )
                            ranks.append(r)
                            # Store U transposed to (r, D) so the packed
                            # (H, rmax, D) layout matches the einsum
                            # reconstruction: u[h] @ diag(s) @ v[h] = U S Vt.
                            u_h.append(u[:, :r].T)
                            s_h.append(s[:r])
                            v_h.append(vt[:r, :])
                    rmax = max(ranks)
                    u_p = np.zeros((heads, rmax, dim), dtype=np.float32)
                    s_p = np.zeros((heads, rmax), dtype=np.float32)
                    v_p = np.zeros((heads, rmax, dim), dtype=np.float32)
                    for h, r in enumerate(ranks):
                        u_p[h, :r] = u_h[h]
                        s_p[h, :r] = s_h[h]
                        v_p[h, :r] = v_h[h]
                    # BF16 factors for both BF16- and F32-source states:
                    # halves the dominant snapshot cost (~31MB/request on
                    # Kimi-48B F32 ssm accumulators). Reconstruction
                    # widens back via orig_dtype; bf16-epsilon factor
                    # error is probe9-bounded well below what generation
                    # tolerates.
                    u_raw = _bf16_bytes_from_np_f32(u_p)
                    v_raw = _bf16_bytes_from_np_f32(v_p)
                    s_raw = s_p.tobytes()
                    tensors_raw[key + "_u"] = (u_raw, "BF16", [heads, rmax, dim])
                    tensors_raw[key + "_s"] = (s_raw, "F32", [heads, rmax])
                    tensors_raw[key + "_v"] = (v_raw, "BF16", [heads, rmax, dim])
                    del tensors_raw[key]
                    info[f"lowrank_{k}"] = json.dumps(
                        {
                            "orig_shape": shape,
                            "orig_dtype": dtype_str,
                            "rmax": rmax,
                            "h": heads,
                            "d": dim,
                        }
                    )
                    saved_bytes += max(
                        0, len(raw) - (len(u_raw) + len(v_raw) + len(s_raw))
                    )
                    changed = True
                except Exception as e:
                    logger.debug("lowrank factorization failed for %s: %s", key, e)
        if changed:
            metadata["layer_info"] = json.dumps(layer_info)
            logger.debug("lowrank snapshot compression saved ~%d bytes", saved_bytes)
        return tensors_raw, metadata

    def _process_write_item(self, item) -> None:
        """Process one (pw_key, tensors_raw, metadata, file_path) queue item.

        Extracted from ``_writer_loop`` so the busy-lock can wrap it
        cleanly. Called only on the writer thread.
        """
        pw_key, tensors_raw, metadata, file_path = item

        # If cleanup_all or cleanup_request cleared this key from
        # _pending_writes while the item was in the writer's local hand
        # (i.e. between ``get()`` and entering ``with _writer_busy``),
        # treat the write as cancelled. This closes the late-rename
        # window where cleanup runs entirely between the writer's pull
        # and its busy-lock acquisition.
        with self._pending_lock:
            cleared_by_cleanup = pw_key not in self._pending_writes
        if cleared_by_cleanup:
            # If a timed-out cleanup_request bumped ``_cancelled_requests``
            # before clearing pending_writes, this item is one of the N
            # the counter is waiting on. Without this decrement the
            # counter would never reach zero, leaving the rid pinned in
            # ``_cancelled_requests`` for the process lifetime and
            # causing every subsequent write under that rid (or any
            # later reuse of the same string) to be silently discarded.
            if self._is_cancelled(pw_key[0]):
                self._dec_cancelled(pw_key[0])
            return

        # Skip writes for cancelled/cleaned-up requests.
        if self._is_cancelled(pw_key[0]):
            with self._pending_lock:
                self._pending_writes.pop(pw_key, None)
            try:
                req_dir = file_path.parent
                if req_dir.exists():
                    shutil.rmtree(req_dir)
            except Exception as e:
                # P3 (#811): was a bare pass swallowing the rmtree failure.
                # Log the real error so a disk/permission issue is visible.
                logger.debug(
                    "snapshot cancelled-cleanup rmtree failed at %s: %s",
                    file_path,
                    e,
                )
            self._dec_cancelled(pw_key[0])
            return

        temp_path = None
        try:
            if self._lowrank_gdn_state:
                tensors_raw, metadata = self._factorize_gdn_state_tensors(
                    tensors_raw, metadata
                )
            file_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = file_path.with_name(file_path.stem + "_tmp.safetensors")
            _write_safetensors_no_mx(str(temp_path), tensors_raw, metadata)

            # Request may have been cleaned up while serializing.
            if self._is_cancelled(pw_key[0]):
                try:
                    if temp_path.exists():
                        temp_path.unlink()
                except Exception as e:
                    # P3 (#811): bare pass swallowed the unlink failure.
                    logger.debug(
                        "snapshot cancelled temp unlink failed at %s: %s",
                        temp_path,
                        e,
                    )
                with self._pending_lock:
                    self._pending_writes.pop(pw_key, None)
                self._dec_cancelled(pw_key[0])
                return

            os.rename(str(temp_path), str(file_path))
            try:
                self._disk_bytes += file_path.stat().st_size
                self._enforce_disk_budget()
            except Exception as e:
                logger.debug("snapshot disk-budget enforcement failed: %s", e)

            # Cleanup may race with a queued write; remove any late file.
            if self._is_cancelled(pw_key[0]):
                try:
                    if file_path.exists():
                        file_path.unlink()
                except Exception as e:
                    # P3 (#811): bare pass swallowed the unlink failure.
                    logger.debug(
                        "snapshot cancelled file unlink failed at %s: %s",
                        file_path,
                        e,
                    )
                req_dir = file_path.parent
                try:
                    if req_dir.exists():
                        shutil.rmtree(req_dir)
                except Exception as e:
                    # P3 (#811): bare pass swallowed the rmtree failure.
                    logger.debug(
                        "snapshot cancelled req-dir rmtree failed at %s: %s",
                        req_dir,
                        e,
                    )
                self._dec_cancelled(pw_key[0])
        except Exception as e:
            logger.debug("Background snapshot write failed: %s", e)
            for p in (temp_path, file_path):
                try:
                    if p is not None and p.exists():
                        p.unlink()
                except Exception as e:
                    # P3 (#811): bare pass swallowed the cleanup unlink
                    # failure after a write error. Log it so the disk/
                    # permission cause is visible.
                    logger.debug("snapshot write-fail cleanup unlink failed: %s", e)
            # Same bookkeeping invariant as the early-return path: if
            # cleanup_request bumped the counter and the failure was a
            # side-effect of that cleanup (e.g. its rmtree pulled the
            # parent dir out from under our temp write), we still owe
            # one decrement. The _is_cancelled rescue blocks above all
            # return before this except clause runs, so we cannot
            # double-decrement.
            if self._is_cancelled(pw_key[0]):
                self._dec_cancelled(pw_key[0])
        finally:
            # Remove extracted cache objects from pending writes to free
            # memory, but keep tensors_raw for read-back until file is on
            # disk.
            with self._pending_lock:
                pending = self._pending_writes.get(pw_key)
                if pending is not None:
                    pending.pop("extracted", None)
                # If file was written successfully, remove entirely.
                if file_path.exists():
                    self._pending_writes.pop(pw_key, None)

    def _serialize_extracted(
        self,
        extracted: list[dict[str, Any]],
        request_id: str,
        token_count: int,
    ) -> tuple[dict[str, tuple[bytes, str, list[int]]], dict[str, str]]:
        """Convert extracted cache states to tensors_raw + metadata.

        Must be called on the inference thread (for mx.eval / _extract_tensor_bytes).
        """
        arrays: dict[str, Any] = {}  # name -> mx.array
        layer_info: list[dict[str, str]] = []

        for i, layer_state in enumerate(extracted):
            class_name = layer_state.get("class_name", "KVCache")
            cache_type = layer_state.get("cache_type", "KVCache")
            meta_state = layer_state.get("meta_state", ())
            state = layer_state.get("state", ())

            info: dict[str, str] = {
                "class_name": class_name,
                "cache_type": cache_type,
                "meta_state": json.dumps(list(meta_state) if meta_state else []),
            }
            # Persist the cache write cursor so rebuild can restore it
            # (over-allocated KV arrays would otherwise continue at array
            # length instead of the logical sequence length).
            offset = layer_state.get("offset")
            if offset is not None:
                info["offset"] = str(offset)

            if (
                isinstance(state, list)
                and len(state) >= 1
                and all(isinstance(s, (list, tuple)) for s in state)
            ):
                # CacheList layer: ``state`` is a list of nested sub-state
                # tuples (one per sub-cache, e.g. RotatingKVCache +
                # PoolingCache for DeepSeek V4). Flatten as
                # ``layer_{i}_sub_{j}_state_{k}`` keys so reconstruction
                # can rebuild the nested shape.
                info["has_state"] = "true"
                info["sub_count"] = str(len(state))
                for j, sub_state in enumerate(state):
                    info[f"sub_{j}_count"] = str(len(sub_state))
                    for k, elem in enumerate(sub_state):
                        if not hasattr(elem, "shape"):
                            _serialize_non_tensor_element(
                                info, f"sub_{j}_scalar_{k}", elem
                            )
                            continue
                        if _has_zero_dim(elem.shape):
                            arrays[f"layer_{i}_sub_{j}_state_{k}"] = mx.zeros((1,))
                            info[f"sub_{j}_zero_dim_{k}"] = _encode_shape(elem.shape)
                        else:
                            arrays[f"layer_{i}_sub_{j}_state_{k}"] = elem
            elif isinstance(state, (list, tuple)) and len(state) >= 1:
                # Flat N-tuple state (KVCache, RotatingKVCache, PoolingCache,
                # BatchKVCache). Store every element under
                # ``layer_{i}_state_{k}`` regardless of tuple length.
                has_tensors = any(hasattr(elem, "shape") for elem in state)
                if has_tensors:
                    info["has_state"] = "true"
                    info["state_count"] = str(len(state))
                    for k, elem in enumerate(state):
                        if not hasattr(elem, "shape"):
                            _serialize_non_tensor_element(info, f"scalar_{k}", elem)
                            continue
                        if _has_zero_dim(elem.shape):
                            arrays[f"layer_{i}_state_{k}"] = mx.zeros((1,))
                            info[f"zero_dim_{k}"] = _encode_shape(elem.shape)
                        else:
                            arrays[f"layer_{i}_state_{k}"] = elem
                else:
                    info["has_state"] = "false"
            else:
                info["has_state"] = "false"

            layer_info.append(info)

        # Materialize lazy tensors on inference thread.
        if arrays:
            mx.eval(*arrays.values())
            # Force Metal queue to finish before extracting bytes.
            # Without this the background writer can read un-initialized
            # or garbage buffers — MLX is lazy and eval() only submits
            # to the command queue, it does not wait for completion.
            mx.synchronize()

        # Extract raw bytes (Metal-safe memoryview copy).
        # CRITICAL: use bytes() to create an independent copy.  A bare
        # memoryview would keep the original MLX tensor alive (ref-count
        # anchor) until the writer thread finishes — causing temporary
        # memory spikes under high concurrency.
        tensors_raw = {}
        for name, arr in arrays.items():
            tensors_raw[name] = _extract_tensor_bytes(arr)

        metadata = {
            "request_id": request_id,
            "token_count": str(token_count),
            "num_layers": str(len(extracted)),
            "layer_info": json.dumps(layer_info),
        }

        return tensors_raw, metadata

    def _deserialize(
        self,
        tensors_raw: dict[str, tuple[bytes, str, list[int]]],
        metadata: dict[str, str],
    ) -> list[dict[str, Any]] | None:
        """Reconstruct extracted cache states from raw bytes + metadata."""
        try:
            num_layers = int(metadata["num_layers"])
            layer_info = json.loads(metadata["layer_info"])
        except (KeyError, ValueError, json.JSONDecodeError):
            return None

        result: list[dict[str, Any]] = []
        for i in range(num_layers):
            info = layer_info[i] if i < len(layer_info) else {}
            class_name = info.get("class_name", "KVCache")
            cache_type = info.get("cache_type", "KVCache")
            meta_state_json = info.get("meta_state", "[]")
            try:
                meta_state = tuple(json.loads(meta_state_json))
            except (ValueError, json.JSONDecodeError):
                meta_state = ()

            if info.get("has_state") == "true":
                # V3 path: state_count meta + layer_{i}_state_{k} keys.
                # V2 fallback: legacy layer_{i}_0/1 + zero_dim_0/1 keys
                # for snapshots written before the N-tuple migration.
                state = self._read_state_tuple_raw(tensors_raw, info, i)
                entry = {
                    "state": state,
                    "meta_state": meta_state,
                    "class_name": class_name,
                    "cache_type": cache_type,
                }
                if "offset" in info:
                    try:
                        entry["offset"] = int(info["offset"])
                    except (ValueError, TypeError):
                        pass
                result.append(entry)
            else:
                # Placeholder for skipped sliceable layers.
                result.append(
                    {
                        "state": (),
                        "meta_state": meta_state,
                        "class_name": class_name,
                        "cache_type": cache_type,
                    }
                )

        return result

    def _read_state_tuple_raw(
        self,
        tensors_raw: dict[str, tuple[bytes, str, list[int]]],
        info: dict[str, str],
        layer_idx: int,
    ) -> Any:
        """Read state for one layer from raw tensor bytes.

        Returns:
            - ``list`` of nested sub-state tuples for CacheList layers
                (``sub_count`` in info), or
            - ``tuple`` of N elements for flat layers (``state_count`` in
                info, V3 layout), or
            - 2-tuple from V2 polyfill (``layer_{i}_0`` / ``layer_{i}_1``).

        Missing elements come back as ``None``.
        """
        if "sub_count" in info:
            try:
                sub_count = int(info["sub_count"])
            except (ValueError, TypeError):
                return []
            sub_states: list[tuple[Any, ...]] = []
            for j in range(sub_count):
                count_key = f"sub_{j}_count"
                try:
                    count = int(info.get(count_key, "0"))
                except (ValueError, TypeError):
                    count = 0
                sub_elements: list[Any] = []
                for k in range(count):
                    if f"sub_{j}_scalar_{k}" in info:
                        sub_elements.append(
                            _deserialize_non_tensor_element(info, f"sub_{j}_scalar_{k}")
                        )
                        continue
                    if info.get(f"sub_{j}_missing_{k}") == "1":
                        sub_elements.append(None)
                        continue
                    key = f"layer_{layer_idx}_sub_{j}_state_{k}"
                    if key not in tensors_raw:
                        sub_elements.append(None)
                        continue
                    raw, dtype_str, shape = tensors_raw[key]
                    zd_marker = f"sub_{j}_zero_dim_{k}"
                    if zd_marker in info:
                        zd_shape = tuple(int(d) for d in info[zd_marker].split(","))
                        restored = _restore_tensor_from_bytes(raw, dtype_str, [1])
                        sub_elements.append(mx.zeros(zd_shape, dtype=restored.dtype))
                    else:
                        sub_elements.append(
                            _restore_tensor_from_bytes(raw, dtype_str, shape)
                        )
                sub_states.append(tuple(sub_elements))
            return sub_states

        if "state_count" in info:
            try:
                count = int(info["state_count"])
            except (ValueError, TypeError):
                return ()
            elements: list[Any] = []
            for k in range(count):
                if f"scalar_{k}" in info:
                    elements.append(
                        _deserialize_non_tensor_element(info, f"scalar_{k}")
                    )
                    continue
                if info.get(f"missing_{k}") == "1":
                    elements.append(None)
                    continue
                key = f"layer_{layer_idx}_state_{k}"
                lr_json = info.get(f"lowrank_{k}")
                if lr_json:
                    elements.append(
                        self._lowrank_element_from_bytes(
                            tensors_raw, lr_json, layer_idx, k
                        )
                    )
                    continue
                if key not in tensors_raw:
                    elements.append(None)
                    continue
                raw, dtype_str, shape = tensors_raw[key]
                zd_marker = f"zero_dim_{k}"
                if zd_marker in info:
                    zd_shape = tuple(int(d) for d in info[zd_marker].split(","))
                    restored = _restore_tensor_from_bytes(raw, dtype_str, [1])
                    elements.append(mx.zeros(zd_shape, dtype=restored.dtype))
                else:
                    elements.append(_restore_tensor_from_bytes(raw, dtype_str, shape))
            return tuple(elements)

        # V2 polyfill — legacy 2-tuple snapshot.
        first = None
        second = None
        key_0 = f"layer_{layer_idx}_0"
        key_1 = f"layer_{layer_idx}_1"
        if key_0 in tensors_raw:
            raw, dtype_str, shape = tensors_raw[key_0]
            if "zero_dim_0" in info:
                zd_shape = tuple(int(d) for d in info["zero_dim_0"].split(","))
                first = _restore_tensor_from_bytes(raw, dtype_str, [1])
                first = mx.zeros(zd_shape, dtype=first.dtype)
            else:
                first = _restore_tensor_from_bytes(raw, dtype_str, shape)
        if key_1 in tensors_raw:
            raw, dtype_str, shape = tensors_raw[key_1]
            if "zero_dim_1" in info:
                zd_shape = tuple(int(d) for d in info["zero_dim_1"].split(","))
                second = _restore_tensor_from_bytes(raw, dtype_str, [1])
                second = mx.zeros(zd_shape, dtype=second.dtype)
            else:
                second = _restore_tensor_from_bytes(raw, dtype_str, shape)
        return (first, second) if first is not None else ()

    def _reconstruct_from_safetensors(
        self,
        arrays: dict[str, Any],
        metadata: dict[str, str],
    ) -> list[dict[str, Any]] | None:
        """Reconstruct from mx.load() result (arrays dict + metadata)."""
        try:
            num_layers = int(metadata["num_layers"])
            layer_info = json.loads(metadata["layer_info"])
        except (KeyError, ValueError, json.JSONDecodeError):
            return None

        result: list[dict[str, Any]] = []
        for i in range(num_layers):
            info = layer_info[i] if i < len(layer_info) else {}
            class_name = info.get("class_name", "KVCache")
            cache_type = info.get("cache_type", "KVCache")
            meta_state_json = info.get("meta_state", "[]")
            try:
                meta_state = tuple(json.loads(meta_state_json))
            except (ValueError, json.JSONDecodeError):
                meta_state = ()

            if info.get("has_state") == "true":
                state = self._read_state_tuple_arrays(arrays, info, i)
                entry = {
                    "state": state,
                    "meta_state": meta_state,
                    "class_name": class_name,
                    "cache_type": cache_type,
                }
                if "offset" in info:
                    try:
                        entry["offset"] = int(info["offset"])
                    except (ValueError, TypeError):
                        pass
                result.append(entry)
            else:
                result.append(
                    {
                        "state": (),
                        "meta_state": meta_state,
                        "class_name": class_name,
                        "cache_type": cache_type,
                    }
                )

        return result

    def _read_state_tuple_arrays(
        self,
        arrays: dict[str, Any],
        info: dict[str, str],
        layer_idx: int,
    ) -> Any:
        """N-tuple aware safetensors-loaded variant of
        ``_read_state_tuple_raw`` — sources tensors from a pre-decoded
        ``mx.array`` dict instead of raw bytes. Returns a list of nested
        tuples for CacheList layers (``sub_count`` in info) or a flat
        tuple otherwise.
        """
        if "sub_count" in info:
            try:
                sub_count = int(info["sub_count"])
            except (ValueError, TypeError):
                return []
            sub_states: list[tuple[Any, ...]] = []
            for j in range(sub_count):
                count_key = f"sub_{j}_count"
                try:
                    count = int(info.get(count_key, "0"))
                except (ValueError, TypeError):
                    count = 0
                sub_elements: list[Any] = []
                for k in range(count):
                    if f"sub_{j}_scalar_{k}" in info:
                        sub_elements.append(
                            _deserialize_non_tensor_element(info, f"sub_{j}_scalar_{k}")
                        )
                        continue
                    if info.get(f"sub_{j}_missing_{k}") == "1":
                        sub_elements.append(None)
                        continue
                    key = f"layer_{layer_idx}_sub_{j}_state_{k}"
                    tensor = arrays.get(key)
                    if tensor is None:
                        sub_elements.append(None)
                        continue
                    zd_marker = f"sub_{j}_zero_dim_{k}"
                    if zd_marker in info:
                        zd_shape = tuple(int(d) for d in info[zd_marker].split(","))
                        sub_elements.append(mx.zeros(zd_shape, dtype=tensor.dtype))
                    else:
                        sub_elements.append(tensor)
                sub_states.append(tuple(sub_elements))
            return sub_states

        if "state_count" in info:
            try:
                count = int(info["state_count"])
            except (ValueError, TypeError):
                return ()
            elements: list[Any] = []
            for k in range(count):
                if f"scalar_{k}" in info:
                    elements.append(
                        _deserialize_non_tensor_element(info, f"scalar_{k}")
                    )
                    continue
                if info.get(f"missing_{k}") == "1":
                    elements.append(None)
                    continue
                key = f"layer_{layer_idx}_state_{k}"
                lr_json = info.get(f"lowrank_{k}")
                if lr_json:
                    elements.append(
                        self._lowrank_element_from_arrays(arrays, lr_json, layer_idx, k)
                    )
                    continue
                tensor = arrays.get(key)
                if tensor is None:
                    elements.append(None)
                    continue
                zd_marker = f"zero_dim_{k}"
                if zd_marker in info:
                    zd_shape = tuple(int(d) for d in info[zd_marker].split(","))
                    elements.append(mx.zeros(zd_shape, dtype=tensor.dtype))
                else:
                    elements.append(tensor)
            return tuple(elements)

        # V2 polyfill.
        first = arrays.get(f"layer_{layer_idx}_0")
        second = arrays.get(f"layer_{layer_idx}_1")
        if "zero_dim_0" in info and first is not None:
            zd_shape = tuple(int(d) for d in info["zero_dim_0"].split(","))
            first = mx.zeros(zd_shape, dtype=first.dtype)
        if "zero_dim_1" in info and second is not None:
            zd_shape = tuple(int(d) for d in info["zero_dim_1"].split(","))
            second = mx.zeros(zd_shape, dtype=second.dtype)
        return (first, second) if first is not None else ()

    def _lowrank_element_from_bytes(
        self,
        tensors_raw: dict[str, tuple[bytes, str, list[int]]],
        lr_json: str,
        layer_idx: int,
        k: int,
    ):
        """Rebuild one dense GDN state element from low-rank factor bytes."""
        try:
            spec = json.loads(lr_json)
            parts = []
            for suffix in ("_u", "_s", "_v"):
                raw, dtype_str, shape = tensors_raw[
                    f"layer_{layer_idx}_state_{k}{suffix}"
                ]
                parts.append(_restore_tensor_from_bytes(raw, dtype_str, shape))
            if any(p is None for p in parts):
                return None
            u, s, v = parts
            return _lowrank_reconstruct_state(
                u, s, v, spec["orig_shape"], _spec_out_dtype(spec)
            )
        except Exception as e:
            logger.warning(
                "lowrank snapshot reconstruction failed for layer %d state %d: %s",
                layer_idx,
                k,
                e,
            )
            return None

    def _lowrank_element_from_arrays(
        self,
        arrays: dict[str, Any],
        lr_json: str,
        layer_idx: int,
        k: int,
    ):
        """Rebuild one dense GDN state element from safetensors-loaded arrays."""
        try:
            spec = json.loads(lr_json)
            parts = []
            for suffix in ("_u", "_s", "_v"):
                tensor = arrays.get(f"layer_{layer_idx}_state_{k}{suffix}")
                if tensor is None:
                    return None
                parts.append(tensor)
            u, s, v = parts
            return _lowrank_reconstruct_state(
                u, s, v, spec["orig_shape"], _spec_out_dtype(spec)
            )
        except Exception as e:
            logger.warning(
                "lowrank snapshot reconstruction failed for layer %d state %d: %s",
                layer_idx,
                k,
                e,
            )
            return None
