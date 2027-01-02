# SPDX-License-Identifier: Apache-2.0
"""
Scheduler for FusionMLX continuous batching.

This module provides a Scheduler class that manages request scheduling
using mlx-lm's BatchGenerator for efficient continuous batching.

The scheduler follows vLLM's design with:
- Waiting queue for pending requests
- Running set for active requests
- Continuous batching via BatchGenerator
"""

import copy
import inspect
import logging

logger = logging.getLogger(__name__)
from typing import Any, Optional

import mlx.core as mx

from ..request import Request
from .helpers import (
    _KNOWN_SLICEABLE_CACHE_TYPES,
    _tenant_cache_kwargs_for,
)

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.
from .types import (
    _BoundarySnapshotProvider,
)

try:
    from ..cache.hybrid_cache import ModelCacheConfig
    from ..cache.type_registry import CacheTypeRegistry

    HAS_CACHE_TYPE_HANDLERS = True
except ImportError:
    CacheTypeRegistry = None
    ModelCacheConfig = None
    HAS_CACHE_TYPE_HANDLERS = False


# Issue #2021: when the SSD snapshot store is unavailable the fallback
# retains deep-copied snapshots in RAM. A hybrid model's full-attention
# layers are CacheList(KVCache, KVCache) — non-sliceable at the top
# level — so each snapshot's size grows with the context length and
# per-boundary retention grows quadratically with the prompt (~21.65GB
# by 88k tokens on Qwen4-35B-A3B-oQ4e-mtp). Keep only the newest
# in-memory snapshots; preemption recovery resumes from a recent
# boundary and older intermediates have no consumer that needs them all.
_MAX_IN_MEMORY_BOUNDARY_SNAPSHOTS = 4

# Issue #2135: tokenizers merge across the boundary between a cached
# prompt and an appended suffix, so blocks whose token span crosses the
# cached-suffix junction never hash-match a prompt that extends a cached
# one. Hybrid per-block entries need a real boundary snapshot at every
# block boundary, but large prefill chunks (#1259) skip interior
# boundaries — so the tail after the last chunk-end snapshot (up to
# block_size-1 tokens... a full 2048-token chunk on default configs) is
# re-prefilled on every extended request. Walk the FINAL prefill chunk
# block-by-block so every tail block stores real recurrent state; exact
# repeats still hit the N-1 terminal partial. Gated to short prompts:
# snapshot retention is memory-bounded (#2021) and grows with context.
#
# Only the LAST few block boundaries are emitted, not every block of the
# walk: an extended request diverges at the previous prompt end, so the
# matcher only ever claims the boundary closest below it. Emitting one
# snapshot per block across the whole final chunk (~40 per request at
# block_size=64) saturates the async boundary write queue under
# concurrent prefills, dropped writes then break every subsequent hit.
_TAIL_WALK_MAX_CTX = 8192
_TAIL_WALK_KEEP_BLOCKS = 4


def _tail_walk_active(total_length: int) -> bool:
    """True when the final-chunk block walk is enabled for this prompt."""
    return 0 < total_length <= _TAIL_WALK_MAX_CTX


def _tail_chain_emit(total_length: int, tc: int, block_size: int) -> bool:
    """True when the boundary at ``tc`` is inside the kept tail window."""
    if not _tail_walk_active(total_length) or block_size <= 0:
        return False
    return total_length - tc <= _TAIL_WALK_KEEP_BLOCKS * block_size


def _evict_in_memory_boundary_snapshots(self, request_id: str) -> None:
    """Bound the in-memory fallback snapshots for one request.

    Keeps the newest ``_MAX_IN_MEMORY_BOUNDARY_SNAPSHOTS`` deep-copied
    entries plus every prompt-end and #2135 tail-chain snapshot (the
    tail walk must stay contiguous or the stored block chain breaks at
    the first evicted boundary). SSD-store markers (None values) are
    not counted and never evicted.
    """
    entries = self._boundary_cache_snapshots.get(request_id)
    if not entries:
        return
    in_memory = sorted(tc for tc, v in entries.items() if v is not None)
    excess = len(in_memory) - _MAX_IN_MEMORY_BOUNDARY_SNAPSHOTS
    if excess <= 0:
        return
    protected = self._boundary_prompt_end_tcs.get(request_id) or set()
    tail_tcs = getattr(self, "_boundary_tail_tcs", None)
    if tail_tcs is not None:
        protected = protected | tail_tcs.get(request_id, set())
    evict = [tc for tc in in_memory if tc not in protected][:excess]
    for tc in evict:
        del entries[tc]
    if evict:
        logger.debug(
            "Evicted %d old in-memory boundary snapshots for %s (kept newest %d): %s",
            len(evict),
            request_id,
            _MAX_IN_MEMORY_BOUNDARY_SNAPSHOTS,
            evict,
        )


def _discard_prefill_boundary_state(self, request_id: str) -> None:
    """Drop all boundary-snapshot state for a failed/aborted request.

    The RuntimeError and PrefillMemoryExceededError chunked-prefill
    handlers release the prefill state and paged blocks but previously
    left _boundary_cache_snapshots entries behind. A long-prefill
    request can hold tens of GB of fallback deepcopy snapshots there;
    without this discard the next request in the same process starts
    from that inflated baseline (issue #2021: 65.58GB residual after a
    90k-token prefill abort). Same semantics as the _do_abort_request
    cleanup at sched_trim.py.
    """
    self._boundary_cache_snapshots.pop(request_id, None)
    self._boundary_prompt_end_tcs.pop(request_id, None)
    tail_tcs = getattr(self, "_boundary_tail_tcs", None)
    if tail_tcs is not None:
        tail_tcs.pop(request_id, None)


def _cache_list_needs_boundary_snapshot(self, cache_list: list[Any]) -> bool:
    """Return True if any layer cache requires boundary snapshots."""
    if not cache_list:
        return False
    return any(
        self._cache_tree_has_stateful_non_sliceable(layer_cache)
        for layer_cache in cache_list
    )


def _boundary_snapshot_skip_short_prompt(self, request: Any) -> bool:
    """Return True when the request-scoped snapshot should be skipped.

    Policy (#1879 follow-up): a request-scoped boundary snapshot costs an
    inference-thread extract plus a ~50MB writer item, and on short requests
    ``cleanup_request`` usually cancels the queued write before the writer
    lands it — pure waste. When the prompt is short enough that a
    post-preemption re-prefill is cheaper than that pipeline, skip the
    snapshot entirely (no SSD write, no in-memory fallback); preemption
    recovery re-prefills. Cross-request value (prefix persist, tail
    snapshots) is unaffected — those paths do not consult this gate.
    """
    threshold = getattr(self.config, "boundary_snapshot_min_prompt_tokens", 0) or 0
    if threshold <= 0 or request is None:
        return False
    prompt_ids = getattr(request, "prompt_token_ids", None)
    if not prompt_ids:
        return False
    if len(prompt_ids) >= threshold:
        return False
    logger.debug(
        "Skipping boundary snapshot for %s: prompt %d tokens < "
        "boundary_snapshot_min_prompt_tokens=%d",
        getattr(request, "request_id", "?"),
        len(prompt_ids),
        threshold,
    )
    return True


def _on_prefill_boundary_snapshot(
    self,
    request_id: str,
    snapshot_cache: list[Any],
    token_count: int,
    require_aligned: bool = True,
    prompt_end: bool = False,
    tail_chain: bool = False,
) -> None:
    """Record boundary snapshots captured during prefill processing.

    Called from ``_emit_prefill_boundary_snapshot`` at each block
    boundary crossed during prefill. Keyed by ``request_id`` rather
    than ``uid`` because the request has not been inserted into
    ``BatchGenerator`` yet and the uid mapping does not exist —
    routing through it dropped every snapshot silently (#TBD).
    """
    if self.block_aware_cache is None:
        return

    block_size = self.config.paged_cache_block_size
    if block_size <= 0 or token_count <= 0:
        return
    if require_aligned and token_count % block_size != 0:
        return

    if not self._cache_list_needs_boundary_snapshot(snapshot_cache):
        return

    if request_id not in self._boundary_cache_snapshots:
        self._boundary_cache_snapshots[request_id] = {}

    # #1532: track prompt-end snapshots so the store override prefers them
    # over decode-phase captures (which hold prompt+generation state).
    if prompt_end:
        self._boundary_prompt_end_tcs.setdefault(request_id, set()).add(token_count)
    # #2135: tail-chain snapshots must survive eviction or the stored
    # block chain breaks at the first evicted tail boundary.
    if tail_chain:
        tail_tcs = getattr(self, "_boundary_tail_tcs", None)
        if tail_tcs is not None:
            tail_tcs.setdefault(request_id, set()).add(token_count)

    # Skip if we already have a snapshot at this token count
    if token_count in self._boundary_cache_snapshots[request_id]:
        return

    # Offload snapshot to SSD if store is available, keeping only a
    # None marker in the dict.  Falls back to in-memory storage when
    # the SSD store is unavailable or the write fails.
    # P2-18 (#0909 audit): deep copy snapshot_cache for in-memory fallback
    # to prevent later prefill chunks from mutating the stored cache objects.
    if self._boundary_snapshot_store is not None:
        saved = self._boundary_snapshot_store.save(
            request_id,
            token_count,
            snapshot_cache,
            self._extract_cache_states,
        )
        if saved:
            self._boundary_cache_snapshots[request_id][token_count] = None
        else:
            self._boundary_cache_snapshots[request_id][token_count] = copy.deepcopy(
                snapshot_cache
            )
    else:
        self._boundary_cache_snapshots[request_id][token_count] = copy.deepcopy(
            snapshot_cache
        )

    _evict_in_memory_boundary_snapshots(self, request_id)
    self._boundary_snapshot_required = True
    logger.debug(
        "Captured prefill boundary cache snapshot for %s at %s tokens",
        request_id,
        token_count,
    )


def _detect_boundary_snapshot_need(self) -> bool:
    """
    Determine whether boundary snapshots are needed for the current model.

    Evaluated lazily by inspecting model.make_cache() output instead of
    the active batch (which no longer exists in the new API).
    """
    if self._boundary_snapshot_required is not None:
        return self._boundary_snapshot_required

    if not hasattr(self.model, "make_cache"):
        self._boundary_snapshot_required = False
        return False

    try:
        cache_list = self.model.make_cache()
    except Exception:
        self._boundary_snapshot_required = False
        return False

    if not cache_list:
        self._boundary_snapshot_required = False
        return False

    self._boundary_snapshot_required = any(
        self._cache_tree_has_stateful_non_sliceable(layer_cache)
        for layer_cache in cache_list
    )

    if self._boundary_snapshot_required:
        logger.info(
            "Enabled boundary cache snapshots for stateful non-sliceable cache layers"
        )
    else:
        logger.debug(
            "Boundary cache snapshots disabled (no stateful non-sliceable "
            "cache layers detected)"
        )

    return self._boundary_snapshot_required


def _extract_boundary_snapshot(self, uid: int) -> list[Any] | None:
    """Extract a per-request prompt cache snapshot via extract_cache().

    Uses BatchGenerator.extract_cache() which returns
    Dict[uid, (cache_list, tokens_list)].
    """
    if self.batch_generator is None:
        return None

    try:
        # Synchronize pending engine stream operations before
        # accessing batch cache tensors.
        with self._phase_timer("boundary_capture_sync"):
            # Direct mx.synchronize on module mx: this path runs on the
            # inference thread that owns self._stream, so the cross-thread
            # "no Stream" guard _safe_sync_stream provides is unnecessary.
            # Using the module-level mx also keeps the call observable to
            # sched_boundary.mx test patches.
            mx.synchronize(self._stream)
        with self._phase_timer("boundary_capture_extract"):
            with mx.stream(self._stream):
                result = self.batch_generator.extract_cache([uid])
                if uid not in result:
                    return None
                cache_list, _tokens = result[uid]
                # Only extract non-sliceable layers to avoid costly
                # deep-copy accumulation (same rationale as prefill path).
                return [
                    (
                        c
                        if type(c).__name__ not in _KNOWN_SLICEABLE_CACHE_TYPES
                        else None
                    )
                    for c in cache_list
                ]
    except Exception as e:
        logger.debug(f"Failed to extract boundary cache snapshot for uid={uid}: {e}")
        return None


def _maybe_capture_boundary_snapshot(self, request: Request, uid: int) -> None:
    """Capture cache snapshot exactly at block boundaries for safe reuse."""
    if self.block_aware_cache is None:
        return

    block_size = self.config.paged_cache_block_size
    if block_size <= 0:
        return

    total_tokens = request.num_tokens
    if total_tokens <= 0 or total_tokens % block_size != 0:
        return

    # #1879 follow-up: short-prompt skip policy — re-prefill is cheaper
    # than the snapshot pipeline for short prompts. Only the request-scoped
    # save is gated: prefix persist (save_prefix) carries cross-request
    # value and its writes are not cancelled by cleanup_request, so when it
    # is enabled we still extract and persist the prefix copy.
    skip_request_scoped = self._boundary_snapshot_skip_short_prompt(request)
    if skip_request_scoped and not getattr(
        self.config, "boundary_prefix_persist", False
    ):
        return

    # #2162: capture runs inline on the inference thread — the
    # mx.synchronize drain plus the extract_cache deep copy monopolize the
    # generation loop for tens of seconds on long prompts, starving
    # concurrent decode streams until clients cancel (fusion-eval#131:
    # boundary_capture_extract=24.7s + boundary_capture_sync=33.5s for one
    # 56k-prompt request while sibling streams idled). Stand down while
    # other requests are active or queued; the next boundary reached
    # without contention captures instead.
    running = getattr(self, "running", None)
    waiting = getattr(self, "waiting", None)
    n_running = len(running) if running else 0
    n_waiting = len(waiting) if waiting else 0
    if n_running > 1 or n_waiting > 0:
        logger.debug(
            "Boundary snapshot deferred for %s at %d tokens: %d running / "
            "%d waiting — inline capture would stall the generation loop "
            "(#2162)",
            request.request_id,
            total_tokens,
            n_running,
            n_waiting,
        )
        return

    if not self._detect_boundary_snapshot_need():
        return

    snapshot_cache = self._extract_boundary_snapshot(uid)
    if not snapshot_cache:
        return

    if request.request_id not in self._boundary_cache_snapshots:
        self._boundary_cache_snapshots[request.request_id] = {}

    # Offload to SSD with in-memory fallback.
    if self._boundary_snapshot_store is not None:
        if skip_request_scoped:
            # Policy skip: no request-scoped entry at all — preemption
            # recovery re-prefills, which is cheaper for short prompts.
            logger.debug(
                "Boundary snapshot request-scoped save skipped for %s "
                "(short-prompt policy) at %d tokens",
                request.request_id,
                total_tokens,
            )
        else:
            with self._phase_timer("boundary_snapshot_save"):
                saved = self._boundary_snapshot_store.save(
                    request.request_id,
                    total_tokens,
                    snapshot_cache,
                    self._extract_cache_states,
                )
            if saved:
                self._boundary_cache_snapshots[request.request_id][total_tokens] = None
            else:
                # P2-18 (#0909 audit): deep copy to prevent mutation by later prefill.
                self._boundary_cache_snapshots[request.request_id][total_tokens] = (
                    copy.deepcopy(snapshot_cache)
                )
        # Cross-restart prefix persistence (issue #257): persist a prefix-keyed
        # snapshot so a future request or a restart with the same prompt prefix
        # can warm-start without re-prefilling. VLM image requests are skipped
        # (vision tokens are absent from prompt_token_ids) and the feature is
        # gated behind config.boundary_prefix_persist to avoid needless hashing.
        if (
            self.config.boundary_prefix_persist
            and request.prompt_token_ids
            and not request.vlm_extra_keys_for_cache
        ):
            _prefix_tokens = request.prompt_token_ids[:total_tokens]
            # CS-4 (#811 audit 0906): pass the content signature, not the raw
            # path, so a re-pull at the same path changes the chain hash and
            # never restores stale KV. getattr fallback keeps bare test fakes
            # (which don't set _model_cache_sig) on the raw model_name.
            _model_sig = getattr(self, "_model_cache_sig", "") or self.config.model_name
            _prefix_hashes = self._boundary_snapshot_store.compute_prefix_chain_hashes(
                _prefix_tokens,
                block_size,
                _model_sig,
                cache_namespace=getattr(request, "cache_namespace", "default"),
            )
            if _prefix_hashes:
                self._boundary_snapshot_store.save_prefix(
                    _prefix_hashes[-1],
                    total_tokens,
                    snapshot_cache,
                    self._extract_cache_states,
                    self.config.model_name,
                )
    else:
        # P2-18 (#0909 audit): deep copy to prevent mutation by later prefill.
        self._boundary_cache_snapshots[request.request_id][total_tokens] = (
            copy.deepcopy(snapshot_cache)
        )

    _evict_in_memory_boundary_snapshots(self, request.request_id)
    logger.debug(
        f"Captured boundary cache snapshot for {request.request_id} at "
        f"{total_tokens} tokens"
    )


def _maybe_capture_tail_snapshot(
    self,
    request: Request,
    prompt_cache: list[Any],
    token_count: int,
) -> None:
    """Persist a full-state tail snapshot for non-block-aligned prompts (#1532).

    Both single-request prefill paths leave the last prompt token for
    insert(), so at prefill completion ``prompt_cache`` holds state valid at
    exactly ``token_count == prompt_len - 1`` — the canonical generation
    kickoff state. For hybrid models the paged cache only persists full
    2048-token blocks, so up to 2047 trailing tokens were discarded and
    re-prefilled on every repeat request. Snapshot the tail here, keyed by a
    domain-separated tail hash of the prompt prefix, so the next identical
    (or prefix-sharing) request can warm-start at prompt_len - 1.

    Gated to stateful non-sliceable models (hybrid ArraysCache) where the
    waste is block_size-sized; sliceable-only models run block_size=64 and
    a full-state snapshot per request would cost more than the re-prefill.
    """
    if self.block_aware_cache is None or self._boundary_snapshot_store is None:
        return
    if not getattr(self.config, "boundary_prefix_persist", False):
        return

    prompt_ids = request.prompt_token_ids
    if not prompt_ids or request.vlm_extra_keys_for_cache:
        return
    prompt_len = len(prompt_ids)
    if token_count != prompt_len - 1 or prompt_len < 2:
        return

    block_size = self.config.paged_cache_block_size
    if block_size <= 0 or prompt_len % block_size == 0:
        return

    if not self._cache_list_needs_boundary_snapshot(prompt_cache):
        return

    _model_sig = getattr(self, "_model_cache_sig", "") or self.config.model_name
    keyed = self._boundary_snapshot_store.compute_tail_prefix_hash(
        prompt_ids[:token_count],
        block_size,
        _model_sig,
        cache_namespace=getattr(request, "cache_namespace", "default"),
    )
    if keyed is None:
        return
    tail_hash, tc = keyed
    saved = self._boundary_snapshot_store.save_prefix(
        tail_hash,
        tc,
        prompt_cache,
        self._extract_cache_states,
        self.config.model_name,
    )
    if saved:
        logger.info(
            "Tail snapshot persisted for %s at %d tokens "
            "(prompt_len=%d, block_size=%d)",
            request.request_id,
            tc,
            prompt_len,
            block_size,
        )


def _build_cache_from_full_states(
    self,
    extracted: list[dict[str, Any]],
    token_count: int,
) -> list[Any] | None:
    """Build live cache objects from a full extracted-state snapshot.

    Unlike the block-chain reconstruct path (which merges per-block states
    and rejects placeholder partial matches), a tail snapshot holds the
    complete state of every layer at exactly ``token_count`` tokens, so
    each layer rebuilds directly from its own state dict.
    """
    if not extracted:
        return None
    if not HAS_CACHE_TYPE_HANDLERS or CacheTypeRegistry is None:
        return None

    caches: list[Any] = []
    for layer_idx, layer_state in enumerate(extracted):
        class_name = layer_state.get("class_name", "")
        cache_type_name = layer_state.get("cache_type", class_name)
        meta = layer_state.get("meta_state", ())
        state = layer_state.get("state", ())
        try:
            handler = CacheTypeRegistry.get_handler_by_class_name(class_name)
        except Exception:
            logger.debug(
                "Tail rebuild layer %d: no handler for %s",
                layer_idx,
                class_name,
            )
            return None
        try:
            if handler.supports_block_slicing:
                axis_names = [info.name for info in handler.get_state_axis_info()]
                state_dict = dict(zip(axis_names, state))
                cache = handler.reconstruct_cache(state_dict, meta)
            elif class_name in ("RotatingKVCache", "BatchRotatingKVCache"):
                cache = handler.reconstruct_cache(
                    {"keys": state[0], "values": state[1], "meta_state": meta},
                    meta,
                )
            else:
                # Composite (CacheList) handlers read sub_states; plain
                # N-tuple handlers read states. token_count is only passed
                # to handlers whose reconstruct_cache accepts it (e.g.
                # SizedArraysCache) — passing it unconditionally raised
                # TypeError and silently disabled every tail/prefix
                # warm-start for hybrid models.
                state_dict = (
                    {"sub_states": list(state)}
                    if (class_name == "CacheList")
                    else {"states": list(state)}
                )
                params = inspect.signature(handler.reconstruct_cache).parameters
                if "token_count" in params:
                    cache = handler.reconstruct_cache(
                        state_dict, meta, token_count=token_count
                    )
                else:
                    cache = handler.reconstruct_cache(state_dict, meta)
            # Restore the persisted write cursor (see the offset note in
            # _extract_cache_states). Without this, KV caches rebuilt from
            # over-allocated arrays continue at array length instead of the
            # logical sequence length.
            offset = layer_state.get("offset")
            if offset is not None:
                target = cache._inner if hasattr(cache, "_inner") else cache
                if hasattr(target, "offset"):
                    try:
                        target.offset = int(offset)
                    except (TypeError, ValueError):
                        logger.debug(
                            "Tail rebuild layer %d: bad offset %r",
                            layer_idx,
                            offset,
                        )
        except Exception as e:
            logger.debug(
                "Tail rebuild layer %d (%s) failed: %s", layer_idx, class_name, e
            )
            return None
        if cache is None:
            return None
        caches.append(cache)

    return caches if len(caches) == len(extracted) else None


def _try_tail_snapshot_warm_start(self, request: Request) -> bool:
    """Warm-start a repeat request from a #1532 tail snapshot.

    On success the request starts prefill with cache state at
    ``prompt_len - 1`` and ``remaining_tokens = prompt[-1:]`` — the same
    shape the single-request prefill paths produce after processing
    ``tokens[:-1]``. Returns False (no side effects) when no snapshot
    matches or the rebuild fails.
    """
    if (
        not getattr(self.config, "boundary_prefix_persist", False)
        or self._boundary_snapshot_store is None
        or self.block_aware_cache is None
        or not request.prompt_token_ids
        or request.vlm_extra_keys_for_cache
    ):
        return False

    prompt_ids = request.prompt_token_ids
    prompt_len = len(prompt_ids)
    block_size = self.config.paged_cache_block_size
    if block_size <= 0 or prompt_len < 2 or prompt_len % block_size == 0:
        return False

    tc = prompt_len - 1
    _model_sig = getattr(self, "_model_cache_sig", "") or self.config.model_name
    keyed = self._boundary_snapshot_store.compute_tail_prefix_hash(
        prompt_ids[:tc],
        block_size,
        _model_sig,
        cache_namespace=getattr(request, "cache_namespace", "default"),
    )
    if keyed is None:
        return False
    tail_hash, tail_tc = keyed
    if not self._boundary_snapshot_store.has_prefix(tail_hash, tail_tc):
        return False

    loaded = self._boundary_snapshot_store.load_prefix(tail_hash, tail_tc)
    if not loaded:
        logger.debug(
            "Tail snapshot hit for %s at %d tokens but load failed; "
            "falling back to block-chain prefill",
            request.request_id,
            tc,
        )
        return False

    caches = _build_cache_from_full_states(self, loaded, tc)
    if not caches:
        logger.debug(
            "Tail snapshot for %s could not be rebuilt into cache objects; "
            "falling back to block-chain prefill",
            request.request_id,
        )
        return False

    request.prompt_cache = caches
    request.block_table = None
    request.cached_tokens = tc
    request.shared_prefix_blocks = 0
    request.remaining_tokens = prompt_ids[tc:]
    # Issue #1543 follow-up: a warm-started request skipped prefill, so its
    # extracted per-block states carry placeholder ArraysCache state. Storing
    # them would poison the block index for later reconstruct attempts.
    request.tail_snapshot_warm_started = True
    logger.info(
        "Tail snapshot warm-start for %s: %d tokens recovered, %d tokens remaining",
        request.request_id,
        tc,
        len(request.remaining_tokens),
    )
    return True


def _try_prefix_snapshot_warm_start(self, request: Request) -> bool:
    # Cross-restart read-hook for issue #257: on a paged-cache miss, look up
    # the prompt prefix in the prefix-snapshot store and, on a hit,
    # materialize the cached blocks via store_cache + reconstruct_cache so
    # prefill can skip the cached prefix. Returns True when the request was
    # warm-started (request.prompt_cache populated), False when no snapshot
    # matched or materialization was incomplete - the caller then falls back
    # to a full prefill. VLM image requests are skipped (vision tokens live
    # outside prompt_token_ids) and the path is gated on
    # config.boundary_prefix_persist to avoid needless hashing.
    if (
        not self.config.boundary_prefix_persist
        or self._boundary_snapshot_store is None
        or self.block_aware_cache is None
        or not request.prompt_token_ids
        or request.vlm_extra_keys_for_cache
    ):
        return False

    block_size = self.config.paged_cache_block_size
    if block_size <= 0:
        return False

    # CS-4 (#811 audit 0906): pass the content signature (see save site).
    _model_sig = getattr(self, "_model_cache_sig", "") or self.config.model_name
    prefix_hashes = self._boundary_snapshot_store.compute_prefix_chain_hashes(
        request.prompt_token_ids,
        block_size,
        _model_sig,
        cache_namespace=getattr(request, "cache_namespace", "default"),
    )
    if not prefix_hashes:
        return False

    found = self._boundary_snapshot_store.find_prefix_snapshot(prefix_hashes)
    if found is None:
        return False

    prefix_hash, matched_tc = found
    loaded = self._boundary_snapshot_store.load_prefix(prefix_hash, matched_tc)
    if not loaded:
        logger.warning(
            "Prefix snapshot hit for %s at %d tokens but load failed; "
            "falling back to full prefill",
            request.request_id,
            matched_tc,
        )
        return False

    prefix_tokens = request.prompt_token_ids[:matched_tc]
    block_table = self.block_aware_cache.store_cache(
        request.request_id,
        prefix_tokens,
        loaded,
        model_cache_config=None,
        boundary_snapshots={matched_tc: loaded},
        cache_namespace=getattr(request, "cache_namespace", "default"),
        **_tenant_cache_kwargs_for(
            self.block_aware_cache, getattr(request, "tenant_id", None)
        ),
    )

    # Require FULL materialization. A partial block_table (non-sliceable or
    # hybrid cache types whose middle blocks cannot be sliced per-block)
    # would reconstruct a cache claiming more tokens than it actually holds
    # and corrupt generation, so release it and fall back to a clean prefill.
    if block_table is None or block_table.num_tokens < matched_tc:
        if block_table is not None and self.block_aware_cache is not None:
            self.block_aware_cache.clear_request_entry(request.request_id)
        logger.debug(
            "Prefix snapshot for %s materialized %s/%d tokens "
            "(non-sliceable or hybrid cache); falling back to full prefill",
            request.request_id,
            block_table.num_tokens if block_table else 0,
            matched_tc,
        )
        return False

    reconstructed = self.block_aware_cache.reconstruct_cache(
        block_table, promote_to_hot_cache=False
    )
    if not reconstructed:
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear_request_entry(request.request_id)
        logger.debug(
            "Prefix snapshot for %s reconstructed to None; "
            "falling back to full prefill",
            request.request_id,
        )
        return False

    request.prompt_cache = reconstructed
    request.block_table = block_table
    request.cached_tokens = block_table.num_tokens
    request.shared_prefix_blocks = len(block_table.block_ids)
    request.remaining_tokens = request.prompt_token_ids[block_table.num_tokens :]
    logger.info(
        "Prefix snapshot warm-start for %s: recovered %d tokens in %d blocks, "
        "%d tokens remaining",
        request.request_id,
        block_table.num_tokens,
        len(block_table.block_ids),
        len(request.remaining_tokens),
    )
    return True


def _get_boundary_store_override(
    self,
    request_id: str,
    full_token_sequence: list[int],
) -> (
    tuple[
        list[int],
        list[dict[str, Any]],
        Optional["ModelCacheConfig"],
        dict[int, list[dict[str, Any]]],
    ]
    | None
):
    """
    Return boundary-aligned cache payload when final request ends on partial block.

    Returns:
        Tuple of (truncated_tokens, extracted_cache, model_cache_config,
        intermediate_snapshots) where intermediate_snapshots maps
        token_count -> extracted cache states for per-block storage.
    """
    snapshots = self._boundary_cache_snapshots.get(request_id)
    if not snapshots:
        return None

    total_tokens = len(full_token_sequence)
    block_size = self.config.paged_cache_block_size

    # Find all valid snapshot token counts. #1532: snapshot tcs are no longer
    # required to be block-aligned — the prompt-end snapshot at N-1 is the
    # tail state a repeated identical prompt reuses, and it is almost never
    # block-aligned. Snapshots are only recorded by the prefill/decode
    # capture paths, so every entry is a real cache state.
    valid_counts = sorted(tc for tc in snapshots if 0 < tc <= total_tokens)
    if not valid_counts:
        return None

    # Find the latest snapshot that leaves trailing partial tokens
    # (or equals total if it's block-aligned).
    # #1532: prefer the prompt-end (N-1) snapshot — decode-phase captures
    # hold prompt+generation state and would poison the stored tail with
    # tokens absent from a repeated prompt.
    prompt_end_tcs = self._boundary_prompt_end_tcs.get(request_id) or set()
    usable_prompt_end = sorted(
        tc for tc in prompt_end_tcs if tc in snapshots and tc < total_tokens
    )
    if usable_prompt_end:
        latest_tc = usable_prompt_end[-1]
    else:
        latest_tc = valid_counts[-1]
    if latest_tc < total_tokens:
        # Trailing partial tokens exist — use this snapshot for truncation
        pass
    elif latest_tc == total_tokens:
        # Exact match — no truncation needed but we still provide
        # intermediate snapshots for per-block storage.
        latest_tc = total_tokens
    else:
        return None

    # Load latest snapshot — may be on SSD (None marker) or in memory.
    latest_snapshot = snapshots[latest_tc]
    if latest_snapshot is None and self._boundary_snapshot_store is not None:
        # Offloaded to SSD — load back.
        extracted_cache = self._boundary_snapshot_store.load(request_id, latest_tc)
        if not extracted_cache:
            return None
        # Build model_cache_config from the main request cache config
        # since the SSD snapshot doesn't carry it.
        model_cache_config = getattr(
            self.requests.get(request_id), "_model_cache_config", None
        )
    elif latest_snapshot is not None:
        extracted_cache, model_cache_config = self._extract_cache_states(
            latest_snapshot
        )
        if not extracted_cache:
            return None
    else:
        return None

    # Eagerly extract in-memory intermediate snapshots here on the inference
    # thread, so the async store-cache worker never touches MLX extraction on
    # its own thread. Snapshots already offloaded to SSD stay lazy: the worker
    # loads pre-extracted state through the store, not raw snapshots. Passing
    # extract_fn=None also means later provider[tc] access returns the
    # already-extracted value without re-invoking _extract_cache_states.
    intermediate_tcs = [tc for tc in valid_counts if tc != latest_tc]
    pre_extracted: dict[int, list[dict[str, Any]]] = {}
    for tc in intermediate_tcs:
        snap = snapshots.get(tc)
        if snap is None:
            continue
        extracted_tc, _ = self._extract_cache_states(snap)
        if extracted_tc:
            pre_extracted[tc] = extracted_tc
    intermediate_snapshots = _BoundarySnapshotProvider(
        store=self._boundary_snapshot_store,
        request_id=request_id,
        valid_tcs=intermediate_tcs,
        in_memory_snapshots=pre_extracted,
        extract_fn=None,
    )

    token_sequence = (
        full_token_sequence[:latest_tc]
        if latest_tc < total_tokens
        else full_token_sequence
    )

    return (
        token_sequence,
        extracted_cache,
        model_cache_config,
        intermediate_snapshots,
    )


@staticmethod
def _merge_boundary_with_full_cache(
    boundary_cache: list[dict[str, Any]],
    full_cache: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fill placeholder layers in boundary cache from full extracted cache.

    Boundary snapshots skip sliceable (KVCache) layers to save memory,
    leaving them as ``{'state': (), ...}`` placeholders.  For block
    storage the KV tensors are needed, so we copy them from the full
    extracted cache (which contains the complete sequence).
    """
    if not full_cache or len(boundary_cache) != len(full_cache):
        return boundary_cache

    merged = []
    for bc, fc in zip(boundary_cache, full_cache):
        state = bc.get("state", ())
        # Placeholder layers have state == () (empty tuple).
        if isinstance(state, tuple) and len(state) == 0:
            # Take full cache layer instead.
            merged.append(fc)
        else:
            merged.append(bc)
    return merged


def _validate_cache(self, cache: Any, expected_tokens: int | None = None) -> bool:
    """
    Validate that a cache object is usable.

    This prevents NoneType errors when mlx-lm's BatchKVCache
    contains invalid/stale references.

    Args:
        cache: The cache object to validate
        expected_tokens: Token count the cache is claimed to cover; when
            given, primary KVCache offsets must match it exactly

    Returns:
        True if cache is valid and usable
    """
    if cache is None:
        return False

    # Offset/buffer consistency: a restored cache whose logical offset
    # exceeds its key buffer (or carries offset with keys=None) makes the
    # next update_and_fetch clamp its destination slice and die with a
    # broadcast shape error. Reject here so the caller falls back to a
    # clean full prefill instead of crashing the engine step.
    from ..cache.validate import validate_restored_cache

    problems = validate_restored_cache(
        cache if isinstance(cache, list) else [cache],
        expected_tokens if expected_tokens is not None else -1,
    )
    if problems:
        logger.warning(
            "Invalid cache rejected (offset/buffer desync): %s",
            "; ".join(problems),
        )
        return False

    # Check if it's a list of cache layers
    if isinstance(cache, list):
        if len(cache) == 0:
            return False
        # Check each layer
        for layer_cache in cache:
            if layer_cache is None:
                return False
            # Check if layer has expected structure
            # RotatingKVCache may have keys=None (legacy) or zero-length
            # keys (hybrid window padding). Both are valid empty states
            # that will be filled during padding reprocessing.
            if hasattr(layer_cache, "keys") and layer_cache.keys is None:
                if hasattr(layer_cache, "max_size"):
                    continue  # Valid empty RotatingKVCache (keys=None)
                return False
            if hasattr(layer_cache, "values") and layer_cache.values is None:
                if hasattr(layer_cache, "max_size"):
                    continue  # Valid empty RotatingKVCache (values=None)
                return False
            # type() is not isinstance(): bool subclasses int, and a
            # restored offset=True would slice as offset 1 — silent
            # wrong-context reuse instead of a clean-prefill fallback.
            if (
                type(layer_cache).__name__ == "KVCache"
                and type(getattr(layer_cache, "offset", None)) is not int
            ):
                return False
            # Any composite layer (.caches holder — CacheList, BatchKVCache,
            # ...) can carry nested KV offsets corrupted the same way.
            sub_caches = getattr(layer_cache, "caches", None)
            if sub_caches:
                for sub_cache in sub_caches:
                    if (
                        type(sub_cache).__name__ == "KVCache"
                        and type(getattr(sub_cache, "offset", None)) is not int
                    ):
                        return False

    # Check BatchKVCache structure
    if hasattr(cache, "caches"):
        if cache.caches is None:
            return False
        for c in cache.caches:
            if c is None:
                return False

    return True


def _normalize_rotating_snapshot_state(
    self,
    layer_cache: Any,
    state: tuple[Any, Any],
    meta_state: Any,
    layer_idx: int | None = None,
) -> tuple[tuple[Any, Any], tuple[str, str, str, str]]:
    """
    Normalize RotatingKVCache state into merge-safe canonical form.

    Boundary snapshots captured mid-prefill can expose oversized rotating
    buffers (e.g., max_size + chunk_size - 1). Those states are valid for
    in-flight prefill but break BatchRotatingKVCache.merge() after SSD
    restore because merge expects per-request rotating buffers capped to
    max_size. This method canonicalizes to the latest max_size tokens.
    """
    if not isinstance(state, (list, tuple)) or len(state) < 2:
        return state, (
            tuple(meta_state) if isinstance(meta_state, (list, tuple)) else ()
        )

    keys = state[0]
    values = state[1]
    if keys is None or values is None or not hasattr(keys, "shape"):
        return state, (
            tuple(meta_state) if isinstance(meta_state, (list, tuple)) else ()
        )

    try:
        keep = (
            int(meta_state[0])
            if meta_state and len(meta_state) >= 1
            else int(getattr(layer_cache, "keep", 0))
        )
        max_size = (
            int(meta_state[1])
            if meta_state and len(meta_state) >= 2
            else int(getattr(layer_cache, "max_size", keys.shape[2]))
        )
        offset = (
            int(meta_state[2])
            if meta_state and len(meta_state) >= 3
            else int(getattr(layer_cache, "offset", keys.shape[2]))
        )
        idx = (
            int(meta_state[3])
            if meta_state and len(meta_state) >= 4
            else int(getattr(layer_cache, "_idx", keys.shape[2]))
        )
    except Exception:
        return state, (
            tuple(meta_state) if isinstance(meta_state, (list, tuple)) else ()
        )

    ordered_keys = keys
    ordered_values = values
    temporal_order = getattr(layer_cache, "_temporal_order", None)
    if callable(temporal_order):
        try:
            ordered_keys = temporal_order(keys)
            ordered_values = temporal_order(values)
        except Exception:
            ordered_keys = keys
            ordered_values = values

    original_len = int(ordered_keys.shape[2]) if len(ordered_keys.shape) >= 3 else 0
    normalized_keys = ordered_keys
    normalized_values = ordered_values

    if max_size > 0 and original_len > max_size:
        if keep > 0 and keep < max_size:
            tail_len = max_size - keep
            normalized_keys = mx.concatenate(
                [
                    ordered_keys[..., :keep, :],
                    ordered_keys[..., -tail_len:, :],
                ],
                axis=2,
            )
            normalized_values = mx.concatenate(
                [
                    ordered_values[..., :keep, :],
                    ordered_values[..., -tail_len:, :],
                ],
                axis=2,
            )
        else:
            normalized_keys = ordered_keys[..., -max_size:, :]
            normalized_values = ordered_values[..., -max_size:, :]

        try:
            normalized_keys = mx.contiguous(normalized_keys)
            normalized_values = mx.contiguous(normalized_values)
        except Exception:
            logger.debug(
                "swallowed exception at fusion_mlx/scheduler/sched_boundary.py:519"
            )

            pass

    normalized_len = (
        int(normalized_keys.shape[2]) if len(normalized_keys.shape) >= 3 else 0
    )
    # Force case 1 of _temporal_order: _idx == keys.shape[2] means the
    # buffer is already in temporal order (which is exactly what the
    # oversized trim above produces — the contiguous tail of the most
    # recent tokens). Anything else lets _temporal_order re-slice the
    # buffer in the rotated branch (case 2), which is wasted work and
    # obscures the merge contract. See cache.py:431-447 for the branches.
    normalized_idx = normalized_len

    normalized_meta = (
        str(keep),
        str(max_size),
        str(offset),
        str(normalized_idx),
    )

    if original_len != normalized_len or idx != normalized_idx:
        layer_tag = f"layer {layer_idx}: " if layer_idx is not None else ""
        logger.debug(
            "%sNormalized RotatingKVCache snapshot: len %s->%s, idx %s->%s, "
            "offset=%s, max_size=%s",
            layer_tag,
            original_len,
            normalized_len,
            idx,
            normalized_idx,
            offset,
            max_size,
        )

    return (normalized_keys, normalized_values), normalized_meta


def _extract_cache_states(
    self,
    raw_cache: list[Any],
) -> tuple[list[dict[str, Any]], Optional["ModelCacheConfig"]]:
    """
    Extract actual tensor state from each layer cache.

    This extracts the real KV data using mlx-lm's cache.state property,
    allowing the data to be stored and reconstructed later even after
    the BatchGenerator is recreated.

    Also creates a ModelCacheConfig with per-layer type information to
    support hybrid cache models (e.g., KVCache + ArraysCache).

    Args:
        raw_cache: List of cache objects from mlx-lm (KVCache, ArraysCache, etc.)

    Returns:
        Tuple of:
        - List of dicts with {state, meta_state, class_name, cache_type}
        - ModelCacheConfig with per-layer type information (or None)
    """
    if not raw_cache:
        return [], None

    # Build ModelCacheConfig for type information.
    # Skip if raw_cache contains None entries (boundary snapshots with
    # sliceable layers replaced by None) — from_cache_list expects real
    # cache objects and would log noisy NoneType warnings.
    model_cache_config = None
    has_none_layers = any(c is None for c in raw_cache)
    if HAS_CACHE_TYPE_HANDLERS and ModelCacheConfig is not None and not has_none_layers:
        try:
            model_cache_config = ModelCacheConfig.from_cache_list(
                raw_cache,
                model_name=self.model_name if hasattr(self, "model_name") else "",
            )
        except Exception as e:
            logger.debug(f"Failed to build ModelCacheConfig: {e}")

    extracted = []
    for layer_idx, layer_cache in enumerate(raw_cache):
        # Boundary snapshots may contain None for sliceable layers
        # (KVCache) that were skipped during capture to save memory.
        # Insert a placeholder to preserve layer index alignment.
        if layer_cache is None:
            extracted.append(
                {
                    "state": (),
                    "meta_state": (),
                    "class_name": "KVCache",
                    "cache_type": "KVCache",
                }
            )
            continue
        try:
            class_name = type(layer_cache).__name__

            # Determine cache type using registry if available
            cache_type_name = class_name
            if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
                try:
                    cache_type = CacheTypeRegistry.detect_cache_type(layer_cache)
                    cache_type_name = cache_type.value
                except Exception:
                    logger.debug(
                        "swallowed exception at fusion_mlx/scheduler/sched_boundary.py:625"
                    )

                    pass

            # CacheList: composite cache with multiple sub-caches
            if cache_type_name == "CacheList" or class_name == "CacheList":
                if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
                    try:
                        handler = CacheTypeRegistry.get_handler_by_class_name(
                            "CacheList"
                        )
                        state_dict = handler.extract_state(layer_cache)
                        extracted.append(
                            {
                                "state": state_dict.get("sub_states", []),
                                "meta_state": (
                                    state_dict.get("sub_class_names", []),
                                    state_dict.get("sub_meta_states", []),
                                ),
                                "class_name": "CacheList",
                                "cache_type": "CacheList",
                            }
                        )
                    except Exception as e:
                        logger.debug(f"CacheList handler extraction failed: {e}")
                        extracted.append(
                            {
                                "state": [],
                                "meta_state": ([], []),
                                "class_name": "CacheList",
                                "cache_type": "CacheList",
                            }
                        )
                else:
                    # Fallback: extract sub-cache state/meta without handlers
                    # MUST append to extracted to prevent layer count mismatch (Issue #1)
                    sub_caches = getattr(layer_cache, "caches", ())
                    sub_states = []
                    sub_class_names = []
                    sub_meta_states = []
                    for sc in sub_caches:
                        sub_states.append(sc.state if hasattr(sc, "state") else ())
                        sub_class_names.append(type(sc).__name__)
                        sub_meta_states.append(getattr(sc, "meta_state", ()))
                    extracted.append(
                        {
                            "state": sub_states,
                            "meta_state": (sub_class_names, sub_meta_states),
                            "class_name": "CacheList",
                            "cache_type": "CacheList",
                        }
                    )
                continue

            if hasattr(layer_cache, "state"):
                state = layer_cache.state
                meta = getattr(layer_cache, "meta_state", ())

                # mlx-lm >= 0.32 ArraysCache.state = (cache, left_padding,
                # lengths) where cache is a plain Python list of arrays.
                # The snapshot serializer only persists shape-bearing
                # tensors, so the raw 3-tuple dropped every GDN/linear
                # state and warm start rebuilt an empty ArraysCache
                # (#1670 follow-up: Qwen3.5-4B IndexError). Normalize to
                # the stored bare-array-list contract; left_padding /
                # lengths are None for the single-sequence serving path.
                if (
                    class_name in ("ArraysCache", "SizedArraysCache")
                    and isinstance(state, tuple)
                    and len(state) == 3
                    and isinstance(state[0], list)
                ):
                    state = list(state[0])

                if class_name in ("RotatingKVCache", "BatchRotatingKVCache"):
                    state, meta = self._normalize_rotating_snapshot_state(
                        layer_cache,
                        state,
                        meta,
                        layer_idx=layer_idx,
                    )

                # Preserve the full state tuple regardless of length.
                # Legacy 2-tuple caches (KVCache, RotatingKVCache, ...)
                # surface as (keys, values); 3-tuple caches like
                # PoolingCache surface as (buf_kv, buf_gate, pooled);
                # 4-tuple caches like BatchKVCache surface with the
                # extra offset/padding metadata. Downstream
                # serialization (paged_ssd_cache, boundary_snapshot)
                # is N-tuple aware after the cache architecture
                # refactor — see Section 6 of the implementation
                # plan.
                if isinstance(state, (list, tuple)) and len(state) >= 1:
                    # Validate non-None for legacy KV-style caches only.
                    # PoolingCache's buf_kv may legitimately be None
                    # (fresh cache before any update), so skip the
                    # null guard for non-KV cache classes.
                    if (
                        class_name in ("KVCache", "RotatingKVCache", "BatchKVCache")
                        and len(state) >= 2
                    ):
                        if state[0] is None or state[1] is None:
                            logger.debug(
                                f"Layer {layer_idx} ({class_name}) has None keys/values, "
                                f"skipping cache extraction"
                            )
                            return [], None  # Return empty - cache is corrupted

                    extracted.append(
                        {
                            "state": tuple(state),
                            "meta_state": meta,
                            "class_name": class_name,
                            "cache_type": cache_type_name,
                            # Persist the write cursor: rebuilt KV caches
                            # otherwise derive offset = array length, and
                            # over-allocated arrays (step-multiple growth)
                            # would point the next token past the logical
                            # sequence end, corrupting warm-start
                            # continuation (dense restore diverged at step 1
                            # before this field existed).
                            "offset": getattr(layer_cache, "offset", None),
                        }
                    )
                else:
                    # Unexpected state format (e.g. a non-tuple scalar).
                    logger.debug(
                        f"Layer {layer_idx} ({class_name}) has unexpected state format"
                    )
                    meta = getattr(layer_cache, "meta_state", ())
                    # Wrap the scalar so downstream code still gets a
                    # tuple-shaped state. This path is essentially dead
                    # in practice — kept defensive only.
                    extracted.append(
                        {
                            "state": (state,),
                            "meta_state": meta,
                            "class_name": class_name,
                            "cache_type": cache_type_name,
                        }
                    )
            elif hasattr(layer_cache, "cache"):
                # ArraysCache style: state stored in .cache list
                cache_list = layer_cache.cache
                if isinstance(cache_list, list) and len(cache_list) >= 2:
                    state = (cache_list[0], cache_list[1])
                    meta = getattr(layer_cache, "meta_state", ())
                    extracted.append(
                        {
                            "state": state,
                            "meta_state": meta,
                            "class_name": class_name,
                            "cache_type": cache_type_name,
                        }
                    )
                else:
                    logger.debug(
                        f"Layer {layer_idx} ({class_name}) has invalid cache list"
                    )
                    continue
            else:
                logger.debug(
                    f"Layer {layer_idx} ({class_name}) has no state or cache attribute"
                )
                continue

        except Exception as e:
            logger.debug(f"Failed to extract state from cache layer {layer_idx}: {e}")
            continue

    if len(extracted) != len(raw_cache):
        logger.debug(
            f"Incomplete cache extraction: {len(extracted)}/{len(raw_cache)} layers"
        )
        return [], None

    return extracted, model_cache_config
