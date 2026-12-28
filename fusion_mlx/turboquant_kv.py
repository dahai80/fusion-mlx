# SPDX-License-Identifier: Apache-2.0
"""TurboQuant KV cache — thin wrapper around mlx_vlm.turboquant.

Core implementation (codecs, Metal kernels, TurboQuantKVCache) lives in
mlx-vlm.  This module re-exports the public API and adds
BatchTurboQuantKVCache (inherits TurboQuantKVCache) for fusion_mlx's
continuous-batching scheduler.
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm.models.cache import (
    create_attention_mask,
    create_causal_mask,
    dynamic_roll,
)
from mlx_vlm.turboquant import (
    TurboQuantKVCache,
    TurboQuantMSEState,
    TurboQuantPolarProdState,
    TurboQuantPolarState,
    TurboQuantProdState,
    TurboQuantSplitState,
    _allocate_state_like,
    _build_codec,
    _concat_state,
    _QuantizedStateProxy,
    _slice_state,
    _slice_state_range,
    _state_length,
    turboquant_enabled,
)

logger = logging.getLogger(__name__)

# mlx-lm >= 0.32 compat: upstream TurboQuantKVCache.from_cache unpacks
# cache.state as a 2-tuple; the new KVCache.state is the raw 3-tuple
# (keys, values, offset). Normalize any input cache exposing
# keys_and_values() (trimmed-to-offset semantics) before handing it
# upstream. Applied at import so every fusion TQ construction path is
# covered. TQ's own instances keep their self-contained 2-tuple state.
from mlx_vlm.turboquant import DEFAULT_TURBOQUANT_SEED

_original_tq_from_cache = TurboQuantKVCache.from_cache


def _compat_tq_from_cache(cache, bits: float, seed: int = DEFAULT_TURBOQUANT_SEED):
    if hasattr(cache, "keys_and_values"):
        try:
            keys, values = cache.keys_and_values()
        except (ValueError, TypeError) as e:
            logger.debug(
                f"TurboQuant from_cache: keys_and_values() unusable ({e}), "
                "falling back to raw state"
            )
            keys, values = cache.state[:2]
        turbo_cache = turboquant_cache_class(bits)(bits=bits, seed=seed)
        if keys is not None:
            turbo_cache.update_and_fetch(keys, values)
        return turbo_cache
    return _original_tq_from_cache(cache, bits, seed)


TurboQuantKVCache.from_cache = _compat_tq_from_cache

# #1230: the vendored mlx_vlm RHT (Hadamard) codec is broken end to end —
# fused Metal kernels dequantize with the dense matrix regardless of
# codec.use_rht (134% roundtrip error at power-of-two head dims, bits=4).
# Force dense rotation codecs; applied at import so every TQ cache
# construction is covered.
from .patches.turboquant_fused_rht_guard import apply_turboquant_dense_codec_guard

try:
    apply_turboquant_dense_codec_guard()
except Exception as e:
    logger.warning("TurboQuant dense-codec guard not applied: %s", e)

# Issue #32: the vendored fused MSE quantize kernels read uninitialized
# threadgroup scratch (sg_norms slots beyond ceil(Dim/32) simdgroups), so
# single-token decode writes flaky NaN norms into the packed KV state.
# Reinstall both kernel builders with the scratch zero-filled.
from .patches.turboquant_fused_norm_guard import apply_turboquant_fused_norm_guard

try:
    apply_turboquant_fused_norm_guard()
except Exception as e:
    logger.warning("TurboQuant fused-norm guard not applied: %s", e)

# A4: TurboQuantKVCache.merge monkey-patch.
# NOTE: applied at END of module (see bottom), not here — calling before
# BatchTurboQuantKVCache (below) is defined triggers a self-referential
# import inside _apply_turboquant_merge_patch that raises ImportError
# (partial module, name not yet bound), silently swallowed by the
# function's `except ImportError: pass` → patch never applied →
# "does not yet support batching with history" crash at runtime.
from .scheduler.monkeypatches import _apply_turboquant_merge_patch

__all__ = [
    "TurboQuantConfig",
    "TurboQuantKVCache",
    "BatchTurboQuantKVCache",
    "K8V4TurboQuantKVCache",
    "auto_select_bits",
    "make_turboquant_kv_cache",
    "turboquant_enabled",
]

TURBOQUANT_MODES: tuple[str, ...] = ("v4", "k8v4")
DEFAULT_TURBOQUANT_MODE = "v4"


@dataclass
class TurboQuantConfig:
    bits: int = 3
    group_size: int = 32
    rotation_seed: int = 42
    mode: str = DEFAULT_TURBOQUANT_MODE

    def __post_init__(self):
        if self.mode not in TURBOQUANT_MODES:
            raise ValueError(
                f"mode must be one of {TURBOQUANT_MODES}, got {self.mode!r}"
            )
        if self.mode == "k8v4" and self.bits != 4:
            raise ValueError(
                f"mode='k8v4' requires bits=4 (got {self.bits}); "
                "K8 path only validated against V4"
            )
        if self.bits not in (3, 4):
            raise ValueError(f"bits must be 3 or 4, got {self.bits}")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")

    @property
    def k_bits(self) -> int | None:
        return 8 if self.mode == "k8v4" else None


def auto_select_bits(head_dim: int) -> int:
    return 3 if head_dim >= 96 else 4


def _gather_dequantize(cache: TurboQuantKVCache, picked: mx.array):
    # Dequantize only the picked rows, reading straight from the packed
    # quantized state. A full fp16 dequantized copy of the cache costs
    # ~4 GB per layer at 1M tokens (K+V, 4 kv heads x 256 dim, fp16) -
    # unusable on the 1M path and a per-step copy burden at any length.
    # Both k8v4 codecs are MSE codecs, whose state carries the time axis
    # on axis 2 (norms [B,H,T], indices [B,H,T,G]) - a take_along_axis
    # gather per component gives exactly the full dequantize's rows.
    from mlx_vlm.turboquant import TurboQuantMSEState

    keys_state, values_state = cache.state
    if keys_state is None or values_state is None:
        return None
    if not isinstance(keys_state, TurboQuantMSEState) or not isinstance(
        values_state, TurboQuantMSEState
    ):
        return None
    idx = picked.astype(mx.int32)
    keys = cache.key_codec.dequantize(
        TurboQuantMSEState(
            mx.take_along_axis(keys_state.norms, idx.reshape(1, 1, -1), axis=2),
            mx.take_along_axis(keys_state.indices, idx.reshape(1, 1, -1, 1), axis=2),
        )
    )
    values = cache.value_codec.dequantize(
        TurboQuantMSEState(
            mx.take_along_axis(values_state.norms, idx.reshape(1, 1, -1), axis=2),
            mx.take_along_axis(values_state.indices, idx.reshape(1, 1, -1, 1), axis=2),
        )
    )
    return keys.astype(mx.float16), values.astype(mx.float16)


class _TQPersistenceMixin:
    # mlx_lm save_prompt_cache persists only type(c).__name__ plus the
    # state tree, and load_prompt_cache resolves
    # globals()[class_name].from_state(state). The packed state shapes
    # alone cannot recover the bit width (head_dim=128/bits=8 and
    # head_dim=256/bits=4 produce identical packed widths), so the bits
    # and seed ride as class attributes on the saved class name.
    _persist_bits = None
    _persist_seed = 0

    @property
    def memory_bytes(self) -> int:
        # Packed working set for prefix-cache memory accounting
        # (memory_cache._cache_memory_bytes reads .memory_bytes on every
        # TQ layer). The trimmed quantized state is what is resident.
        from mlx_vlm.turboquant import _state_nbytes

        return int(_state_nbytes(self.state))

    @classmethod
    def from_kv_cache(cls, cache, config: TurboQuantConfig) -> TurboQuantKVCache:
        # Persistence-entry helper: quantize an fp16 KVCache (or any cache
        # exposing keys_and_values()) into the TQ class matching config.mode.
        # Routes through make_turboquant_kv_cache so k8v4 selects this
        # subclass and the #1712 GPU-stream retry applies.
        #
        # Persistence contract: save_prompt_cache persists only the class
        # name plus the state tree, so a cache meant for the prefix-cache
        # flush must use the default rotation seed (0) — a nonzero seed
        # changes the codec rotation and cannot be recovered at load.
        # Every production construction path (scheduler conversion,
        # memory-cache compression) uses seed=0.
        return make_turboquant_kv_cache(config.bits, config.mode, seed=0, source=cache)

    @classmethod
    def from_state(cls, state):
        # mlx_lm load_prompt_cache contract: globals()[class].from_state(state).
        # The saved state is the trimmed-to-offset packed 2-tuple, so the
        # offset is the time axis of the key norms and the codecs rebuild
        # deterministically from (head_dim, bits, seed) via _rebuild_codecs.
        keys_state, values_state = state
        # tree_unflatten loses the NamedTuple type: a saved MSE state comes
        # back as a plain [norms, indices] list. Re-wrap it so the codec
        # rebuild and _state_length see the state shape they expect.
        from mlx_vlm.turboquant import TurboQuantMSEState

        if isinstance(keys_state, list):
            keys_state = TurboQuantMSEState(*keys_state)
        if isinstance(values_state, list):
            values_state = TurboQuantMSEState(*values_state)
        obj = cls(bits=cls._persist_bits, seed=cls._persist_seed)
        if keys_state is None:
            return obj
        obj.keys = keys_state
        obj.values = values_state
        obj.offset = _state_length(keys_state)
        _rebuild_codecs(obj, keys_state, values_state)
        return obj


class K8V4TurboQuantKVCache(_TQPersistenceMixin, TurboQuantKVCache):
    """k8v4 mode: keys at 8 bits, values at `bits` (4).

    The pinned mlx_vlm TurboQuantKVCache carries a single bits knob and
    quantizes keys and values at the same width. 8-bit keys matter for
    LSA serving: the selection index reads key rows, and the TQ KV probe
    measured top-64 agreement 0.99 at 8-bit keys vs 0.83-0.91 at 4-bit.
    """

    _persist_bits = 4
    _persist_seed = 0

    def __init__(self, bits: float = 4, key_bits: int = 8, seed: int = 0):
        super().__init__(bits=bits, seed=seed)
        self.key_bits = key_bits

    def _ensure_codecs(self, keys: mx.array, values: mx.array):
        if self.key_codec is None:
            self.key_codec = _build_codec(
                keys, self.key_bits, mode="mse", seed=self.seed
            )
        if self.value_codec is None:
            self.value_codec = _build_codec(
                values, self.bits, mode="mse", seed=self.seed + 1
            )

    def gather_dequantize(self, picked: mx.array):
        return _gather_dequantize(self, picked)


def make_turboquant_kv_cache(
    bits: float, mode: str = "v4", seed: int = 0, source=None
) -> TurboQuantKVCache:
    # source: an existing cache whose fp16 state is quantized into the new
    # cache (same contract as TurboQuantKVCache.from_cache)
    cache = (
        K8V4TurboQuantKVCache(bits=bits, seed=seed)
        if mode == "k8v4"
        else turboquant_cache_class(bits)(bits=bits, seed=seed)
    )
    if source is not None:
        # mlx-lm >= 0.32 .state returns the raw buffer plus offset; the
        # quantize-in contract needs the trimmed-to-offset fp16 view.
        if hasattr(source, "keys_and_values"):
            keys, values = source.keys_and_values()
        else:
            keys, values = source.state[:2]
        if keys is not None:
            try:
                cache.update_and_fetch(keys, values)
            except RuntimeError as e:
                # #1712: on a thread whose default GPU stream was never set
                # (e.g. SSD-restore / worker threads), mx.eval inside
                # update_and_fetch raises "There is no Stream(gpu, 0) in
                # current thread". Left unhandled this poisons every
                # subsequent request (the fp16 cache never converts, so the
                # conversion re-runs and re-raises per request). Retry the
                # quantization on an explicit default-GPU-stream context.
                if "no Stream" not in str(e) and "Stream(gpu" not in str(e):
                    raise
                logger.warning(
                    "TurboQuant: source quantization ran on a thread "
                    "without a default GPU stream (%s); retrying on the "
                    "default GPU stream (#1712)",
                    e,
                )
                with mx.stream(mx.default_stream(mx.gpu)):
                    cache.update_and_fetch(keys, values)
    return cache


@functools.lru_cache(maxsize=32)
def turboquant_cache_class(bits: float) -> type:
    # Per-bits subclass of the plain vendored TurboQuantKVCache. The class
    # name is the only channel save_prompt_cache leaves for recovering the
    # bit width at load (see _TQPersistenceMixin), so every plain-TQ cache
    # must be created through this factory — an instance of the bare
    # vendored class saved via save_prompt_cache would reload with the
    # bits default and silently dequantize at the wrong head_dim.
    bits = float(bits)
    name = f"TurboQuantKVCacheB{f'{bits:g}'.replace('.', 'p')}"
    import mlx_lm.models.cache as _mlx_cache

    existing = _mlx_cache.__dict__.get(name)
    if existing is not None:
        return existing
    cls = type(
        name,
        (_TQPersistenceMixin, TurboQuantKVCache),
        {"_persist_bits": bits, "_persist_seed": 0},
    )
    _mlx_cache.__dict__[name] = cls
    return cls


# ---------------------------------------------------------------------------
# Codec rebuild for SSD cache reconstruction
# ---------------------------------------------------------------------------


def _infer_head_dim(state, bits: int) -> int:
    """Infer head_dim from a TQ quantized state's packed tensor width.

    MSEState.indices has shape (..., packed_width) where
    packed_width = ceil(head_dim * bits / 32).
    """
    if isinstance(state, TurboQuantMSEState):
        packed_width = state.indices.shape[-1]
    elif isinstance(state, TurboQuantProdState):
        packed_width = state.mse_indices.shape[-1]
        bits = max(bits - 1, 1)
    else:
        raise TypeError(
            f"Cannot infer head_dim from state type: {type(state).__name__}"
        )
    return packed_width * 32 // bits


def _rebuild_codecs(tq_cache: TurboQuantKVCache, key_state, value_state) -> None:
    """Rebuild TQ codecs deterministically from (head_dim, bits, seed).

    TQ codecs (rotation matrices, codebooks) are fully determined by
    (head_dim, bits, seed) for integer bit-widths — no data dependency.
    This allows rebuilding codecs without the original fp16 tensors,
    which is needed when reconstructing from SSD cache.
    """
    bits = tq_cache.bits
    seed = tq_cache.seed
    fractional = not math.isclose(bits, round(bits), abs_tol=1e-6)
    key_bits = getattr(tq_cache, "key_bits", None)
    if key_bits is None:
        key_bits = math.floor(bits) if fractional else bits
    key_bits = int(key_bits)
    val_bits = int(math.ceil(bits) if fractional else bits)

    head_dim = _infer_head_dim(key_state, key_bits)

    # E1/P1-4 lesson: codec construction costs ~11ms per codec (rotation
    # matrices + codebooks). Rebuilding per (layer, block) during SSD
    # restore was measured at ~900ms for 5 blocks x 8 KV layers. Codecs
    # are pure functions of (head_dim, bits, seed) and read-only after
    # build, so cache them.
    tq_cache.key_codec = _cached_codec(head_dim, key_bits, seed)
    tq_cache.value_codec = _cached_codec(head_dim, val_bits, seed + 1)


@functools.lru_cache(maxsize=16)
def _cached_codec(head_dim: int, bits: int, seed: int):
    dummy = mx.zeros((1, 1, 1, head_dim))
    return _build_codec(dummy, bits, mode="mse", seed=seed)


def rebuild_dequantized_kv(
    cache_type_name: str, key_state, value_state, bits: float, seed: int
):
    """Rebuild TQ codecs for a stored packed state and dequantize to fp16.

    The cache class must match how the state was packed: k8v4 keys are
    stored at 8 bits, so rebuilding through the plain TurboQuantKVCache
    (whose _rebuild_codecs falls back to `bits` for the key width)
    infers head_dim at 2x and dequantizes keys at the wrong width.

    Issue #1957: the pinned mlx_vlm codec dequantize() returns float32
    (an explicit .astype(mx.float32) inside mlx_vlm.turboquant), so every
    caller of this helper got fp32 KV arrays while every comment here and
    in prefix_cache promised fp16. The fp32 working set is 2x the modeled
    restore budget and would be silently promoted again on any later
    op with the live fp16 cache. Cast here so the documented contract
    ("dequantize back to fp16 KVCache") actually holds.
    """
    if cache_type_name == "K8V4TurboQuantKVCache":
        tq = K8V4TurboQuantKVCache(bits=bits, seed=seed)
    else:
        tq = TurboQuantKVCache(bits=bits, seed=seed)
    tq.keys = key_state
    tq.values = value_state
    tq.offset = _state_length(key_state)
    _rebuild_codecs(tq, key_state, value_state)
    keys, values = tq.dequantize()
    return keys.astype(mx.float16), values.astype(mx.float16)


def _concat_state_token_axis(states):
    """Concatenate TurboQuant states along token axis with a low-churn fast path."""
    if not states:
        return None
    if len(states) == 1:
        state = states[0]
        return state._state if isinstance(state, _QuantizedStateProxy) else state

    unwrapped = [
        state._state if isinstance(state, _QuantizedStateProxy) else state
        for state in states
    ]
    first = unwrapped[0]
    if isinstance(first, TurboQuantMSEState) and all(
        isinstance(state, TurboQuantMSEState) for state in unwrapped
    ):
        return TurboQuantMSEState(
            mx.concatenate([state.norms for state in unwrapped], axis=2),
            mx.concatenate([state.indices for state in unwrapped], axis=2),
        )

    result = first
    for state in unwrapped[1:]:
        result = _concat_state(result, state)
    return result


# ---------------------------------------------------------------------------
# Batch-level state helpers (axis-0 operations)
# ---------------------------------------------------------------------------


def _filter_state(state, indices):
    """Index-select along batch dimension (axis 0)."""
    if state is None:
        return None
    if isinstance(state, TurboQuantMSEState):
        return TurboQuantMSEState(state.norms[indices], state.indices[indices])
    if isinstance(state, TurboQuantProdState):
        return TurboQuantProdState(
            state.norms[indices],
            state.mse_indices[indices],
            state.residual_norms[indices],
            state.qjl_signs[indices],
        )
    if isinstance(state, TurboQuantPolarState):
        return TurboQuantPolarState(
            state.radii[indices],
            tuple(level[indices] for level in state.level_indices),
        )
    if isinstance(state, TurboQuantPolarProdState):
        return TurboQuantPolarProdState(
            state.norms[indices],
            _filter_state(state.polar_state, indices),
            state.residual_norms[indices],
            state.qjl_signs[indices],
        )
    if isinstance(state, TurboQuantSplitState):
        return TurboQuantSplitState(
            _filter_state(state.low, indices),
            _filter_state(state.high, indices),
        )
    raise TypeError(f"Unsupported state type: {type(state)!r}")


def _concat_state_batch(states):
    """Concatenate a list of states along batch dimension (axis 0)."""
    if not states:
        return None
    first = states[0]
    if isinstance(first, TurboQuantMSEState):
        return TurboQuantMSEState(
            mx.concatenate([s.norms for s in states], axis=0),
            mx.concatenate([s.indices for s in states], axis=0),
        )
    if isinstance(first, TurboQuantProdState):
        return TurboQuantProdState(
            mx.concatenate([s.norms for s in states], axis=0),
            mx.concatenate([s.mse_indices for s in states], axis=0),
            mx.concatenate([s.residual_norms for s in states], axis=0),
            mx.concatenate([s.qjl_signs for s in states], axis=0),
        )
    if isinstance(first, TurboQuantPolarState):
        return TurboQuantPolarState(
            mx.concatenate([s.radii for s in states], axis=0),
            tuple(
                mx.concatenate(
                    [states[j].level_indices[i] for j in range(len(states))], axis=0
                )
                for i in range(len(first.level_indices))
            ),
        )
    if isinstance(first, TurboQuantPolarProdState):
        return TurboQuantPolarProdState(
            mx.concatenate([s.norms for s in states], axis=0),
            _concat_state_batch([s.polar_state for s in states]),
            mx.concatenate([s.residual_norms for s in states], axis=0),
            mx.concatenate([s.qjl_signs for s in states], axis=0),
        )
    if isinstance(first, TurboQuantSplitState):
        return TurboQuantSplitState(
            _concat_state_batch([s.low for s in states]),
            _concat_state_batch([s.high for s in states]),
        )
    raise TypeError(f"Unsupported state type: {type(first)!r}")


def _pad_state_left(state, pad_length: int):
    """Prepend zeros along the token dimension (axis 2) of a state."""
    if state is None or pad_length <= 0:
        return state
    pad = _allocate_state_like(state, pad_length)
    return _concat_state(pad, state)


def _empty_state_batch_like(state, batch_size: int):
    """Allocate an empty token state with the requested batch size."""
    if state is None:
        return None
    row = _filter_state(_allocate_state_like(state, 0), slice(0, 1))
    if batch_size == 1:
        return row
    return _concat_state_batch([row] * batch_size)


# ---------------------------------------------------------------------------
# BatchTurboQuantKVCache — inherits TurboQuantKVCache
# ---------------------------------------------------------------------------


class BatchTurboQuantKVCache(TurboQuantKVCache):
    """TurboQuantKVCache with batch operations for continuous batching.

    Inherits update_and_fetch, decode_attention, _ensure_codecs, state,
    and all decode logic from TurboQuantKVCache with ZERO overhead.
    Only adds batch-specific methods (merge/extract/extend/filter) and
    overrides make_mask for per-request left_padding support.
    """

    def __init__(self, left_padding: list[int], bits: float = 4.0, seed: int = 0):
        super().__init__(bits=bits, seed=seed)
        self.group_size = 0
        self.left_padding = mx.array(left_padding)
        self._batch_size = len(left_padding)
        # B=1: offset is int (parent-compatible, zero overhead decode)
        # B>1: offset is mx.array (per-request, needs override)
        if self._batch_size > 1:
            self.offset = mx.array([-l for l in left_padding])
        else:
            self.offset = -left_padding[0]
        # #2132: Python-side mirror of the per-request offsets. The device
        # offset needs .max().item() to yield an int (one GPU sync per call),
        # and update_and_fetch/make_mask run once per layer per decode step —
        # with B>1 that serialized the whole batch on a host round-trip every
        # layer every step. The mirror is updated alongside every offset
        # mutation; _offset_max_py() self-heals from external drift.
        self._offset_py: list[int] = (
            [-l for l in left_padding] if self._batch_size > 1 else []
        )
        self._right_padding = None

    # ---- offset mirror helpers (#2132) --------------------------------------

    def _sync_offset_mirror(self):
        # Rebuild from device state (external offset assignment, state
        # restore). Costs one host round-trip, so it is the exception path.
        self._offset_py = [int(v) for v in self.offset.tolist()]

    def _offset_max_py(self) -> int:
        arr = self.offset
        if not isinstance(arr, mx.array):
            return int(arr)
        if arr.shape[0] != len(self._offset_py):
            # Length drift = external offset assignment or state restore
            # the mirror was not told about. One host round-trip to resync.
            self._sync_offset_mirror()
        return max(self._offset_py)

    # ---- update_and_fetch override for B>1 only ----------------------------

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        if isinstance(self.offset, int):
            # B=1: parent's method directly (zero overhead)
            return super().update_and_fetch(keys, values)
        # B>1: track per-request offset separately from state offset
        T_new = keys.shape[2]
        # Use int offset for state management (Python mirror, no GPU sync)
        int_offset = self._offset_max_py()
        self.offset += T_new
        self._offset_py = [o + T_new for o in self._offset_py]
        saved_offset = self.offset
        self.offset = int_offset
        result = super().update_and_fetch(keys, values)
        self.offset = saved_offset
        return result

    # ---- state override for B>1 (offset is mx.array) -----------------------

    @property
    def state(self):
        if isinstance(self.offset, int):
            return super().state
        # B>1: use keys length directly (offset is mx.array, can't compare with int)
        if self.keys is None:
            return None, None
        length = _state_length(self.keys)
        return _slice_state(self.keys, length), _slice_state(self.values, length)

    @state.setter
    def state(self, value):
        TurboQuantKVCache.state.fset(self, value)

    # ---- make_mask override (batch-aware) ----------------------------------

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ):
        offset = self.offset
        if isinstance(offset, int):
            return create_attention_mask(N, offset, return_array, window_size)
        if isinstance(offset, mx.array) and offset.size == 1:
            return create_attention_mask(N, offset.item(), return_array, window_size)
        # B>1: delegate to mlx-lm's create_causal_mask with the physical column
        # count + per-request left_padding, exactly like BatchKVCache. The old
        # hand-rolled term compared each request's sequence length (offset)
        # against the column index, which masked out valid left-padded tokens —
        # so left-padded requests attended to ~nothing and decoded garbage.
        phys = self._offset_max_py()
        return create_causal_mask(
            N, offset=phys, window_size=window_size, left_padding=self.left_padding
        )

    # prefill_attention and dequantize inherited from TurboQuantKVCache

    def gather_dequantize(self, picked: mx.array):
        # LSA decode gathers picked rows from the packed state (B=1 only;
        # batch decode uses the dense path). Same contract as
        # K8V4TurboQuantKVCache.gather_dequantize.
        return _gather_dequantize(self, picked)

    # ---- batch operations --------------------------------------------------

    def _ensure_array_offset(self):
        if isinstance(self.offset, int):
            off = int(self.offset)
            self.offset = mx.array([off])
            self._offset_py = [off]

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchTurboQuantKVCache"
                )
            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            lp = [int(p) for p in left_padding]
            self._offset_py = [o - p for o, p in zip(self._offset_py, lp)]
            self.offset -= (
                left_padding
                if isinstance(self.offset, mx.array)
                else left_padding[0].item()
            )
        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self):
        if self._right_padding is None:
            return
        padding = self._right_padding
        if self.keys is not None:
            k_fp16, v_fp16 = self.dequantize()
            k_rolled = dynamic_roll(k_fp16, padding[:, None], axis=2)
            v_rolled = dynamic_roll(v_fp16, padding[:, None], axis=2)
            self.keys = self.key_codec.quantize(k_rolled)
            self.values = self.value_codec.quantize(v_rolled)
            mx.eval(self.keys, self.values)
        if isinstance(self.offset, mx.array):
            self._offset_py = [
                o - int(p) for o, p in zip(self._offset_py, self._right_padding)
            ]
        self.offset -= (
            padding if isinstance(self.offset, mx.array) else padding[0].item()
        )
        self.left_padding += padding
        self._right_padding = None

    def filter(self, batch_indices):
        self._ensure_array_offset()
        if self.keys is not None:
            self.keys = _filter_state(self.keys, batch_indices)
            self.values = _filter_state(self.values, batch_indices)
        self.offset = self.offset[batch_indices]
        self._offset_py = [self._offset_py[int(i)] for i in batch_indices]
        self.left_padding = self.left_padding[batch_indices]
        self._cached_state = None
        self._cached_state_offset = -1

    def extend(self, other: BatchTurboQuantKVCache):
        if not isinstance(other, BatchTurboQuantKVCache):
            raise TypeError(
                "BatchTurboQuantKVCache.extend expected BatchTurboQuantKVCache, "
                f"got {type(other).__name__}"
            )
        self._ensure_array_offset()
        other._ensure_array_offset()
        max_off = max(self._offset_max_py(), other._offset_max_py())
        # Use the underlying int offset (total tokens) for state operations
        s_idx = _state_length(self.keys) if self.keys is not None else 0
        o_idx = _state_length(other.keys) if other.keys is not None else 0
        max_idx = max(s_idx, o_idx)
        ref_keys = self.keys if self.keys is not None else other.keys
        ref_values = self.values if self.values is not None else other.values

        def _pad_and_trim(c, idx):
            batch_size = int(c.offset.shape[0])
            if c.keys is None:
                if max_idx > 0 and ref_keys is not None:
                    ks = _empty_state_batch_like(ref_keys, batch_size)
                    vs = _empty_state_batch_like(ref_values, batch_size)
                else:
                    ks = None
                    vs = None
            else:
                ks = _slice_state(c.keys, idx)
                vs = _slice_state(c.values, idx)
            left = max_idx - idx
            if left > 0 and ks is not None:
                ks = _pad_state_left(ks, left)
                vs = _pad_state_left(vs, left)
            return ks, vs, c.offset, c.left_padding + left

        s_ks, s_vs, s_off, s_lp = _pad_and_trim(self, s_idx)
        o_ks, o_vs, o_off, o_lp = _pad_and_trim(other, o_idx)

        if s_ks is not None and o_ks is not None:
            self.keys = _concat_state_batch([s_ks, o_ks])
            self.values = _concat_state_batch([s_vs, o_vs])
        elif o_ks is not None:
            self.keys = o_ks
            self.values = o_vs

        self.offset = mx.concatenate([s_off, o_off])
        self._offset_py = list(self._offset_py) + list(other._offset_py)
        self.left_padding = mx.concatenate([s_lp, o_lp])
        # Parent's offset is used for state length — set to max
        # (state property uses self.offset for slicing)
        self._cached_state = None
        self._cached_state_offset = -1

        if self.key_codec is None:
            self.key_codec = other.key_codec
            self.value_codec = other.value_codec

    def extract(self, idx: int) -> TurboQuantKVCache:
        padding = self.left_padding[idx].item()
        if isinstance(self.offset, mx.array) and len(self._offset_py) == (
            self.offset.shape[0]
        ):
            # #2132: mirror read avoids the per-request .item() sync.
            total = int(self._offset_py[idx])
        elif isinstance(self.offset, mx.array):
            total = int(self.offset[idx].item())
        else:
            total = self.offset
        end = padding + total

        # Preserve the concrete subclass: BatchGenerator.extract_cache
        # stores the extracted cache per request, and a base-class return
        # made k8v4 blocks carry "TurboQuantKVCache" metadata, mismatching
        # the K8V4 expected signature on every later prefix-cache lookup.
        # merge() propagates key_bits, so the batch wrapper itself may be
        # the base class while carrying K8V4 per-layer caches.
        is_k8v4 = isinstance(self, K8V4TurboQuantKVCache) or (
            type(self) is BatchTurboQuantKVCache
            and getattr(self, "key_bits", None) == 8
        )
        if is_k8v4:
            tq = K8V4TurboQuantKVCache(
                bits=self.bits, key_bits=getattr(self, "key_bits", 8), seed=self.seed
            )
        else:
            tq = turboquant_cache_class(self.bits)(bits=self.bits, seed=self.seed)
        if self.keys is not None:
            ks = _slice_state_range(self.keys, padding, end)
            vs = _slice_state_range(self.values, padding, end)
            tq.keys = _filter_state(ks, slice(idx, idx + 1))
            tq.values = _filter_state(vs, slice(idx, idx + 1))
            tq.offset = total
        tq.key_codec = self.key_codec
        tq.value_codec = self.value_codec
        return tq

    @classmethod
    def merge(cls, caches: list[TurboQuantKVCache]) -> BatchTurboQuantKVCache:
        for cache in caches:
            if not isinstance(cache, TurboQuantKVCache):
                raise TypeError(
                    "BatchTurboQuantKVCache.merge expected TurboQuantKVCache "
                    f"entries, got {type(cache).__name__}"
                )
        bits = caches[0].bits
        seed = caches[0].seed
        lengths = [c.offset for c in caches]
        max_length = max(lengths)
        padding = [max_length - l for l in lengths]

        batch = cls(padding, bits=bits, seed=seed)
        # Carry the k8v4 marker: any K8V4 source makes the batch K8V4, so
        # extract(idx) can rebuild the right per-request subclass.
        batch.key_bits = getattr(
            next(
                (c for c in caches if isinstance(c, K8V4TurboQuantKVCache)),
                batch,
            ),
            "key_bits",
            4,
        )

        for c in caches:
            if c.key_codec is not None:
                batch.key_codec = c.key_codec
                batch.value_codec = c.value_codec
                break

        key_states = []
        value_states = []
        reference_key_state = None
        reference_value_state = None
        for c in caches:
            ks, vs = c.state
            if ks is not None:
                reference_key_state = (
                    ks._state if isinstance(ks, _QuantizedStateProxy) else ks
                )
                reference_value_state = (
                    vs._state if isinstance(vs, _QuantizedStateProxy) else vs
                )
                break

        for p, c in zip(padding, caches):
            ks, vs = c.state
            if ks is None:
                if max_length > 0 and reference_key_state is not None:
                    key_states.append(
                        _allocate_state_like(reference_key_state, max_length)
                    )
                    value_states.append(
                        _allocate_state_like(reference_value_state, max_length)
                    )
                continue
            ks = ks._state if isinstance(ks, _QuantizedStateProxy) else ks
            vs = vs._state if isinstance(vs, _QuantizedStateProxy) else vs
            if p > 0:
                ks = _pad_state_left(ks, p)
                vs = _pad_state_left(vs, p)
            key_states.append(ks)
            value_states.append(vs)

        if key_states:
            batch.keys = _concat_state_batch(key_states)
            batch.values = _concat_state_batch(value_states)
            mx.eval(batch.keys, batch.values)

        batch.offset += max_length
        # Keep the #2132 Python mirror in lockstep with the device offset.
        batch._offset_py = [o + max_length for o in batch._offset_py]
        return batch


# A4: apply TurboQuantKVCache.merge monkey-patch now that
# BatchTurboQuantKVCache (referenced inside the patch function) is defined.
_apply_turboquant_merge_patch()
logger.debug(
    "turboquant merge patch applied: TurboQuantKVCache.merge=%s",
    hasattr(TurboQuantKVCache, "merge"),
)


# Register the TQ cache classes in mlx_lm.models.cache globals so
# load_prompt_cache can resolve entries saved via save_prompt_cache.
from .turboquant import _register_in_mlx_lm_cache_globals

_register_in_mlx_lm_cache_globals()
