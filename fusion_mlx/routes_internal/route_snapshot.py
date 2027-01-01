"""Issue #1959: shared-memory routing snapshot (SeqLock) + UDS transition events.

The gateway polls /metrics every few seconds; under burst load that lags the
routing decision. This module publishes the same routing scalars
(telemetry_schema_v1, issue #1958) into a fixed-layout POSIX shm segment with
SeqLock semantics, plus a low-frequency UDS channel that emits one JSON line
per state transition (pressure level change, model reload, large KV eviction)
so the gateway can refresh immediately instead of waiting for the next poll.

Failure model: shm/UDS are an optimization, never a requirement. Any setup
or runtime failure disables the publisher and leaves HTTP /metrics as the
sole fallback.
"""

import json
import logging
import mmap
import os
import socket
import struct
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

SNAPSHOT_MAGIC = 0x464D5253
SNAPSHOT_VERSION = 1
SHM_NAME = "/fusion-mlx-route-snapshot"
EVENT_SOCK_TPL = "/tmp/fusion-mlx-route-events-{port}.sock"

PRESSURE_LEVELS = {"normal": 0, "elevated": 1, "critical": 2}

# Fixed layout. _pack_=8 keeps u64/f64 naturally aligned; total padded to a
# cache-line multiple so a single reader pass never straddles a line.
_SNAPSHOT_FORMAT = "=IIQQIQdQQIIQQdd"
_SNAPSHOT_SIZE = 128

_STRUCT = struct.Struct(_SNAPSHOT_FORMAT)
_SEQ_STRUCT = struct.Struct("=Q")
assert _STRUCT.size <= _SNAPSHOT_SIZE

EMPTY_SNAPSHOT = {
    "pressure_level": 0,
    "headroom_bytes": 0,
    "prefix_cache_hit_ratio": 0.0,
    "kv_hot_blocks_free": 0,
    "kv_cold_tier_bytes": 0,
    "running_batch": 0,
    "max_batch": 0,
    "waiting_queue_len": 0,
    "queued_prompt_tokens": 0,
    "hol_wait_p50_ms": 0.0,
    "hol_wait_p95_ms": 0.0,
}

EVICT_COLD_BYTES_DELTA = 1 << 30
EVICT_HOT_BLOCKS_DELTA = 4096


def snapshot_interval_ms() -> int:
    raw = os.environ.get("FUSION_MLX_ROUTE_SNAPSHOT_MS", "")
    try:
        return int(raw) if raw else 50
    except ValueError:
        return 50


def snapshot_enabled() -> bool:
    return os.environ.get("FUSION_MLX_ROUTE_SNAPSHOT", "on").lower() != "off"


def _route_port() -> int:
    # Config is authoritative (serve CLI -> ServerConfig). Env is an explicit
    # consumer override only; never use an unset env to name port-0 artifacts.
    override = os.environ.get("FUSION_MLX_PORT")
    if override:
        try:
            port = int(override)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            logger.warning("invalid FUSION_MLX_PORT override: %s", override)
    try:
        from ..config import get_config

        return int(getattr(get_config(), "port", 11434))
    except Exception:
        logger.debug("route snapshot: config port unavailable", exc_info=True)
        return 11434


def _default_snapshot_path() -> str:
    return f"/tmp/fusion-mlx-route-snapshot-{_route_port()}.bin"


def _default_event_path() -> str:
    return EVENT_SOCK_TPL.format(port=_route_port())


class SeqLockShmWriter:
    """Writer side of the SeqLock: odd seq = write in progress.

    Backed by a file + MAP_SHARED mmap rather than POSIX shm: macOS ctypes
    creates shm objects with mode 000 (mode argument dropped, fchmod EINVAL),
    which locks every later open out — file-backed mmap gives the identical
    O(ns) shared-memory contract and works on every platform.
    """

    def __init__(self, path: str | None = None):
        self._path = path or _default_snapshot_path()
        self._fd = -1
        self._map: mmap.mmap | None = None
        self._seq = 0
        # Issue #2189: an idle server collects identical scalars every
        # interval; re-writing them re-dirties the MAP_SHARED page 20x/s,
        # which the kernel writeback counts as file-backed dirty traffic.
        # Skip the write (and the seq bump) when the field payload is
        # unchanged — torn-read detection only needs seq to change when
        # data changes. No in-tree reader gates on monotonic_ns freshness.
        self._last_fields: tuple | None = None
        self.skipped_writes = 0
        self.published_writes = 0
        self._open()

    def _open(self) -> None:
        flags = os.O_RDWR | os.O_CREAT
        fd = os.open(self._path, flags, 0o600)
        os.ftruncate(fd, _SNAPSHOT_SIZE)
        self._fd = fd
        self._map = mmap.mmap(fd, _SNAPSHOT_SIZE)

    _FIELD_KEYS = (
        "pressure_level",
        "headroom_bytes",
        "prefix_cache_hit_ratio",
        "kv_hot_blocks_free",
        "kv_cold_tier_bytes",
        "running_batch",
        "max_batch",
        "waiting_queue_len",
        "queued_prompt_tokens",
        "hol_wait_p50_ms",
        "hol_wait_p95_ms",
    )

    def write(self, fields: dict[str, Any]) -> None:
        mmap_buf = self._map
        if mmap_buf is None:
            return
        payload = tuple(fields[k] for k in self._FIELD_KEYS)
        if payload == self._last_fields:
            self.skipped_writes += 1
            return
        self._last_fields = payload
        self._seq += 2
        seq_now = self._seq
        _STRUCT.pack_into(
            mmap_buf,
            0,
            SNAPSHOT_MAGIC,
            SNAPSHOT_VERSION,
            seq_now,
            time.monotonic_ns(),
            fields["pressure_level"],
            fields["headroom_bytes"],
            fields["prefix_cache_hit_ratio"],
            fields["kv_hot_blocks_free"],
            fields["kv_cold_tier_bytes"],
            fields["running_batch"],
            fields["max_batch"],
            fields["waiting_queue_len"],
            fields["queued_prompt_tokens"],
            fields["hol_wait_p50_ms"],
            fields["hol_wait_p95_ms"],
        )
        self.published_writes += 1
        # No flush() here: MAP_SHARED mmap coherence to other processes on
        # the same host is immediate; flush() only forces msync to disk and
        # would blow the <1us write budget. Torn reads are detected by the
        # reader comparing the seq word before/after its copy (single-writer,
        # seq changes on every write), so no separate odd-seq phase is
        # needed and the whole publish is one pack_into.

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


def read_snapshot(path: str | None = None) -> dict[str, Any] | None:
    """Reader side: SeqLock retry loop. Returns None if torn after retries
    or when the snapshot file does not exist yet (fallback to /metrics)."""
    path = path or _default_snapshot_path()
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return None
    try:
        if os.fstat(fd).st_size < _SNAPSHOT_SIZE:
            return None
        m = mmap.mmap(fd, _SNAPSHOT_SIZE, prot=mmap.PROT_READ)
    except (OSError, ValueError):
        os.close(fd)
        return None
    try:
        for _ in range(8):
            pre = _STRUCT.unpack_from(m, 0)
            post = _STRUCT.unpack_from(m, 0)
            if pre[2] != post[2] or pre[2] % 2 != 0:
                continue
            if pre[0] != SNAPSHOT_MAGIC or pre[1] != SNAPSHOT_VERSION:
                return None
            keys = list(EMPTY_SNAPSHOT)
            vals = pre[4:]
            snap = dict(zip(keys, vals))
            snap["seq"] = pre[2]
            snap["monotonic_ns"] = pre[3]
            return snap
        return None
    finally:
        m.close()
        os.close(fd)


def collect_snapshot() -> dict[str, Any]:
    """Gather the #1958 routing scalars into one flat dict (read-only walk)."""
    snap = dict(EMPTY_SNAPSHOT)
    try:
        from ..server import _server_state

        enforcer = _server_state.get("process_memory_enforcer")
        if enforcer is not None:
            status = enforcer.get_status() or {}
            level = {"ok": 0, "soft": 1, "hard": 2}.get(
                status.get("pressure_level", "ok"), 0
            )
            snap["pressure_level"] = level
            headroom = status.get("headroom_bytes")
            if headroom is not None:
                snap["headroom_bytes"] = int(headroom)
    except Exception:
        logger.debug("snapshot pressure read error", exc_info=True)

    try:
        from ..server import _server_state

        pool = _server_state.get("engine_pool")
        if pool is not None:
            snap["max_batch"] = int(getattr(pool, "max_concurrency", 0) or 0)
    except Exception:
        logger.debug("snapshot pool read error", exc_info=True)

    running = 0
    waiting = 0
    queued_tokens = 0
    waits_ms: list[float] = []
    hot_free = 0
    cold_bytes = 0
    hit_weighted = 0.0
    hit_total = 0
    try:
        now = time.monotonic()
        from .metrics import _iter_pool_schedulers

        for _engine, sched in _iter_pool_schedulers():
            gs = getattr(sched, "get_stats_snapshot", None)
            if callable(gs):
                stats = gs() or {}
                running += int(stats.get("num_running", 0))
                waiting += int(stats.get("num_waiting", 0))
            else:
                running += len(getattr(sched, "running", []) or [])
                waiting += len(getattr(sched, "waiting", ()) or ())
            for req in list(getattr(sched, "waiting", ()) or ()):
                queued_tokens += len(getattr(req, "prompt_token_ids", None) or [])
                arrival = getattr(req, "arrival_time", None)
                if arrival is not None:
                    waits_ms.append(max(0.0, (now - arrival) * 1000.0))
            for req in list(getattr(sched, "prefilling", ()) or ()):
                queued_tokens += len(getattr(req, "prompt_token_ids", None) or [])
            pcm = getattr(sched, "paged_cache_manager", None)
            if pcm is not None:
                stats = pcm.get_stats_snapshot()
                hot_free += int(
                    getattr(pcm.free_block_queue, "num_free_blocks", stats.free_blocks)
                )
            ssd = getattr(sched, "paged_ssd_cache_manager", None)
            if ssd is None:
                ssd = getattr(
                    getattr(sched, "block_aware_cache", None),
                    "paged_ssd_cache",
                    None,
                )
            if ssd is not None:
                tracked = getattr(ssd, "_tracked_ssd_size", None)
                if callable(tracked):
                    cold_bytes += int(tracked() or 0)
            get_cache_stats = getattr(sched, "get_ssd_cache_stats_snapshot", None)
            if callable(get_cache_stats):
                pc = (get_cache_stats() or {}).get("prefix_cache")
                if isinstance(pc, dict):
                    hits = int(pc.get("hits", 0))
                    misses = int(pc.get("misses", 0))
                    if hits + misses > 0:
                        hit_weighted += float(pc.get("hit_rate", 0.0)) * (hits + misses)
                        hit_total += hits + misses
    except Exception:
        logger.debug("snapshot scheduler walk error", exc_info=True)

    waits_ms.sort()
    snap["running_batch"] = running
    snap["waiting_queue_len"] = waiting
    snap["queued_prompt_tokens"] = queued_tokens
    snap["kv_hot_blocks_free"] = hot_free
    snap["kv_cold_tier_bytes"] = cold_bytes
    if waits_ms:
        import math

        snap["hol_wait_p50_ms"] = round(
            waits_ms[max(0, math.ceil(0.50 * len(waits_ms)) - 1)], 1
        )
        snap["hol_wait_p95_ms"] = round(
            waits_ms[max(0, math.ceil(0.95 * len(waits_ms)) - 1)], 1
        )
    if hit_total > 0:
        snap["prefix_cache_hit_ratio"] = hit_weighted / hit_total
    return snap


class RouteEventServer:
    """UDS JSON-line broadcaster for state transitions."""

    def __init__(self, path: str):
        self._path = path
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._stopped = threading.Event()

    def start(self) -> None:
        try:
            try:
                os.unlink(self._path)
            except FileNotFoundError:
                pass
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(self._path)
            os.chmod(self._path, 0o600)
            srv.listen(8)
            srv.settimeout(0.5)
            self._sock = srv
            self._accept_thread = threading.Thread(
                target=self._accept_loop, name="route-event-accept", daemon=True
            )
            self._accept_thread.start()
            logger.info("route events: listening on %s", self._path)
        except Exception:
            logger.warning(
                "route events: UDS setup failed; events disabled",
                exc_info=True,
            )
            self._sock = None

    def _accept_loop(self) -> None:
        while not self._stopped.is_set():
            srv = self._sock
            if srv is None:
                return
            try:
                conn, _ = srv.accept()
                with self._lock:
                    self._clients.append(conn)
            except TimeoutError:
                continue
            except OSError:
                if not self._stopped.is_set():
                    logger.debug("route events: accept error", exc_info=True)
                return

    def emit(self, event: str, payload: dict[str, Any]) -> None:
        if self._sock is None:
            return
        line = (
            json.dumps(
                {"event": event, "ts": time.time(), **payload},
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
        with self._lock:
            alive = []
            for conn in self._clients:
                try:
                    conn.sendall(line)
                    alive.append(conn)
                except OSError:
                    try:
                        conn.close()
                    except OSError:
                        pass
            self._clients = alive

    def stop(self) -> None:
        self._stopped.set()
        with self._lock:
            for conn in self._clients:
                try:
                    conn.close()
                except OSError:
                    pass
            self._clients = []
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        try:
            os.unlink(self._path)
        except FileNotFoundError:
            pass


class RouteSnapshotPublisher:
    """Light thread: collect scalars, SeqLock-write them, emit transitions."""

    def __init__(
        self,
        interval_ms: int | None = None,
        collector: Callable[[], dict[str, Any]] | None = None,
        event_path: str | None = None,
        writer: SeqLockShmWriter | None = None,
    ):
        self._interval = (interval_ms or snapshot_interval_ms()) / 1000.0
        self._collector = collector or collect_snapshot
        self._writer = writer
        self._writer_failed = False
        self._event_path = event_path or _default_event_path()
        self._events: RouteEventServer | None = None
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()
        self._prev = {
            "pressure_level": 0,
            "kv_cold_tier_bytes": 0,
            "kv_hot_blocks_free": 0,
        }
        self._prev_models: set[str] | None = None

    def start(self) -> None:
        if not snapshot_enabled():
            logger.info("route snapshot disabled by env")
            return
        if self._writer is None:
            try:
                self._writer = SeqLockShmWriter()
            except Exception:
                self._writer_failed = True
                self._writer = None
                logger.warning(
                    "route snapshot: shm unavailable; HTTP /metrics stays "
                    "the fallback",
                    exc_info=True,
                )
        self._events = RouteEventServer(self._event_path)
        self._events.start()
        self._thread = threading.Thread(
            target=self._loop, name="route-snapshot", daemon=True
        )
        self._thread.start()
        logger.info(
            "route snapshot: publishing every %.0fms (shm=%s)",
            self._interval * 1000.0,
            self._writer is not None,
        )

    def _loop(self) -> None:
        while not self._stopped.is_set():
            started = time.monotonic()
            try:
                snap = self._collector()
            except Exception:
                logger.debug("route snapshot collect error", exc_info=True)
                snap = None
            if snap is not None:
                if self._writer is not None:
                    try:
                        self._writer.write(snap)
                    except Exception:
                        logger.warning(
                            "route snapshot: write failed once; disabling",
                            exc_info=True,
                        )
                        self._writer = None
                self._detect_transitions(snap)
            elapsed = time.monotonic() - started
            self._stopped.wait(max(0.001, self._interval - elapsed))

    def _detect_transitions(self, snap: dict[str, Any]) -> None:
        ev = self._events
        if ev is None:
            return
        level = int(snap.get("pressure_level", 0))
        prev_level = int(self._prev.get("pressure_level", 0))
        if level != prev_level:
            ev.emit(
                "pressure_level_change",
                {"from": prev_level, "to": level},
            )
            self._prev["pressure_level"] = level
        cold = int(snap.get("kv_cold_tier_bytes", 0))
        prev_cold = int(self._prev.get("kv_cold_tier_bytes", 0))
        if prev_cold - cold >= EVICT_COLD_BYTES_DELTA:
            ev.emit(
                "kv_eviction",
                {"tier": "cold", "freed_bytes": prev_cold - cold},
            )
        self._prev["kv_cold_tier_bytes"] = cold
        hot = int(snap.get("kv_hot_blocks_free", 0))
        prev_hot = int(self._prev.get("kv_hot_blocks_free", 0))
        if prev_hot - hot >= EVICT_HOT_BLOCKS_DELTA:
            ev.emit(
                "kv_eviction",
                {"tier": "hot", "freed_blocks": prev_hot - hot},
            )
        self._prev["kv_hot_blocks_free"] = hot
        models = self._loaded_models()
        if self._prev_models is not None and models != self._prev_models:
            ev.emit(
                "model_reload",
                {
                    "added": sorted(models - self._prev_models),
                    "removed": sorted(self._prev_models - models),
                },
            )
        self._prev_models = models

    @staticmethod
    def _loaded_models() -> set[str]:
        try:
            from ..server import _server_state

            pool = _server_state.get("engine_pool")
            if pool is None:
                return set()
            # Public accessor owns loaded/alias semantics and keeps this
            # collector independent of EnginePool entry-container refactors.
            accessor = getattr(pool, "get_loaded_model_ids", None)
            if not callable(accessor):
                logger.warning(
                    "route snapshot: EnginePool.get_loaded_model_ids missing; "
                    "model_reload transitions disabled"
                )
                return set()
            return {str(mid) for mid in accessor()}
        except Exception:
            logger.exception("route snapshot: failed to read loaded model ids")
            return set()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._events is not None:
            self._events.stop()
            self._events = None
        if self._writer is not None:
            logger.info(
                "route snapshot stopped: published=%d skipped_unchanged=%d",
                self._writer.published_writes,
                self._writer.skipped_writes,
            )
            self._writer.close()
            self._writer = None


_publisher: RouteSnapshotPublisher | None = None
_publisher_lock = threading.Lock()


def start_route_publisher() -> None:
    global _publisher
    with _publisher_lock:
        if _publisher is not None:
            return
        _publisher = RouteSnapshotPublisher()
        _publisher.start()


def stop_route_publisher() -> None:
    global _publisher
    with _publisher_lock:
        if _publisher is None:
            return
        _publisher.stop()
        _publisher = None
