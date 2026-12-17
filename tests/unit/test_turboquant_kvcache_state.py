# SPDX-License-Identifier: Apache-2.0
"""Regression tests for TurboQuant prefix-cache persistence.

Bug: every TurboQuantKVCache layer saved through
``mlx_lm.models.cache.save_prompt_cache`` raised ``KeyError`` at
``load_prompt_cache`` — mlx_lm resolves ``globals()[class_name]`` in its
own module and the vendored TQ classes were never registered there.
With the classes registered, a second defect surfaced: the base
``from_state`` assigned the raw list state into the vendored state
SETTER, which raises ``TypeError: Unsupported TurboQuant state type``.

The pinned mlx_vlm TQ lineage persists only ``type(c).__name__`` plus
the state tree (a 2-tuple of packed NamedTuple states, trimmed to the
cache offset). Two consequences the tests pin down:

1. ``from_state`` must re-wrap the NamedTuple states (``tree_unflatten``
   returns plain lists), recover the offset from the norms time axis,
   and rebuild the codecs from (head_dim, bits, seed).
2. The bit width cannot be recovered from packed shapes alone
   (head_dim=128/bits=8 and head_dim=256/bits=4 pack identically), so
   plain-width caches are created as per-bits carrier subclasses whose
   class name encodes bits (``TurboQuantKVCacheB4`` etc.). Saving an
   instance of the bare vendored class is unsupported.

Classes
-------

1. State shape + in-process ``from_state`` round trip (V4 / K8V4 / empty).
2. End-to-end ``save_prompt_cache`` / ``load_prompt_cache`` — byte-identical
   packed state and decode after the round trip, per-bits classes recover
   their width.
3. ``MemoryAwarePrefixCache.save_to_disk`` / ``load_from_disk`` integration —
   the path the graceful-shutdown flush takes.
4. ``mlx_lm.models.cache`` globals registration — idempotent, does not
   clobber an existing global of the same name.
"""

from __future__ import annotations

import os

import pytest

mx = pytest.importorskip("mlx.core")
mlx_cache = pytest.importorskip("mlx_lm.models.cache")
save_prompt_cache = mlx_cache.save_prompt_cache
load_prompt_cache = mlx_cache.load_prompt_cache
KVCache = mlx_cache.KVCache

import numpy as np  # noqa: E402

from fusion_mlx.memory_cache import (  # noqa: E402
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
)
from fusion_mlx.turboquant import _register_in_mlx_lm_cache_globals  # noqa: E402
from fusion_mlx.turboquant_kv import (  # noqa: E402
    K8V4TurboQuantKVCache,
    TurboQuantConfig,
    turboquant_cache_class,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _flat_state(state):
    # The packed state is a 2-tuple whose parts are NamedTuples (or raw
    # arrays / None); flatten to a list of mx.array leaves for comparison.
    out = []
    for part in state:
        if part is None:
            out.append(None)
        elif hasattr(part, "_fields"):
            out.extend(part)
        else:
            out.append(part)
    return out


def _state_arrays_equal(a, b) -> bool:
    fa, fb = _flat_state(a), _flat_state(b)
    if len(fa) != len(fb):
        return False
    for x, y in zip(fa, fb):
        if x is None or y is None:
            if x is not y:
                return False
        elif not bool(mx.array_equal(x, y)):
            return False
    return True


class _SrcCache:
    # Minimal fp16 source exposing keys_and_values() — the quantize-in
    # contract used by from_kv_cache / make_turboquant_kv_cache.
    def __init__(self, keys, values):
        self._keys = keys
        self._values = values

    def keys_and_values(self):
        return self._keys, self._values


def _populated_kv(head_dim: int = 128, seq_len: int = 32, n_heads: int = 8):
    rng = np.random.RandomState(0)
    keys = mx.array(rng.randn(1, n_heads, seq_len, head_dim).astype(np.float16))
    values = mx.array(rng.randn(1, n_heads, seq_len, head_dim).astype(np.float16))
    return _SrcCache(keys, values)


def _populated_real_kv(head_dim: int = 128, seq_len: int = 32, n_heads: int = 8):
    # Real mlx_lm KVCache — the MemoryAwarePrefixCache store path touches
    # a real cache before any TurboQuant compression.
    rng = np.random.RandomState(0)
    keys = mx.array(rng.randn(1, n_heads, seq_len, head_dim).astype(np.float16))
    values = mx.array(rng.randn(1, n_heads, seq_len, head_dim).astype(np.float16))
    kv = KVCache()
    kv.update_and_fetch(keys, values)
    return kv


# ---------------------------------------------------------------------------
# 1. State shape and in-process from_state round trip
# ---------------------------------------------------------------------------


class TestStateShape:
    def test_v4_state_is_packed_2tuple(self):
        # V4: the state is a 2-tuple of packed (norms, indices) MSE states
        # trimmed to the cache offset — no fp16 slots.
        tq = turboquant_cache_class(4).from_cache(_populated_real_kv(), bits=4)
        state = tq.state
        assert isinstance(state, tuple) and len(state) == 2
        norms, indices = state[0]
        assert norms.ndim == 3 and indices.ndim == 4
        # Offset recoverable from the norms time axis.
        assert norms.shape[2] == tq.offset == 32

    def test_k8v4_state_is_packed_2tuple(self):
        tq = K8V4TurboQuantKVCache.from_kv_cache(
            _populated_kv(), TurboQuantConfig(bits=4, mode="k8v4")
        )
        state = tq.state
        assert isinstance(state, tuple) and len(state) == 2
        k_norms, k_indices = state[0]
        v_norms, v_indices = state[1]
        # k8v4 packs K at 8 bits (wider indices) and V at 4 bits.
        assert k_indices.shape[-1] * 4 == v_indices.shape[-1] * 8
        assert k_norms.shape[2] == v_norms.shape[2] == 32

    def test_from_state_round_trip_in_process(self):
        tq = K8V4TurboQuantKVCache.from_kv_cache(
            _populated_kv(), TurboQuantConfig(bits=4, mode="k8v4")
        )
        tq2 = K8V4TurboQuantKVCache.from_state(tq.state)
        assert tq2.offset == tq.offset
        assert _state_arrays_equal(tq2.state, tq.state)
        k1, v1 = tq.dequantize()
        k2, v2 = tq2.dequantize()
        assert bool(mx.array_equal(k1, k2))
        assert bool(mx.array_equal(v1, v2))

    def test_empty_cache_state_round_trips(self):
        kv = _populated_kv()
        empty_src = _SrcCache(None, None)
        tq = turboquant_cache_class(4).from_cache(empty_src, bits=4)
        assert tq.state[0] is None and tq.state[1] is None
        tq2 = turboquant_cache_class(4).from_state(tq.state)
        assert tq2.keys is None and tq2.values is None
        assert tq2.offset == 0


# ---------------------------------------------------------------------------
# 2. End-to-end through mlx_lm save_prompt_cache / load_prompt_cache
# ---------------------------------------------------------------------------


class TestSavePromptCacheRoundTrip:
    def test_v4_byte_identical_decode_after_safetensors_roundtrip(self, tmp_path):
        tq = turboquant_cache_class(4).from_cache(_populated_real_kv(), bits=4)

        path = str(tmp_path / "v4.safetensors")
        save_prompt_cache(path, [tq], metadata={"num_tokens": "32"})
        loaded = load_prompt_cache(path)

        assert len(loaded) == 1
        tq2 = loaded[0]
        assert type(tq2).__name__ == "TurboQuantKVCacheB4"
        assert tq2.bits == 4
        assert _state_arrays_equal(tq2.state, tq.state)

        k1, v1 = tq.dequantize()
        k2, v2 = tq2.dequantize()
        assert bool(mx.array_equal(k1, k2))
        assert bool(mx.array_equal(v1, v2))

    def test_k8v4_byte_identical_decode_after_safetensors_roundtrip(self, tmp_path):
        tq = K8V4TurboQuantKVCache.from_kv_cache(
            _populated_kv(), TurboQuantConfig(bits=4, mode="k8v4")
        )

        path = str(tmp_path / "k8v4.safetensors")
        save_prompt_cache(path, [tq], metadata={"num_tokens": "32"})
        tq2 = load_prompt_cache(path)[0]

        assert type(tq2).__name__ == "K8V4TurboQuantKVCache"
        assert tq2.key_bits == 8
        assert _state_arrays_equal(tq2.state, tq.state)

        k1, v1 = tq.dequantize()
        k2, v2 = tq2.dequantize()
        assert bool(mx.array_equal(k1, k2))
        assert bool(mx.array_equal(v1, v2))

    def test_bits_width_survives_roundtrip(self, tmp_path):
        # Bits cannot be inferred from packed shapes (128/8 packs the same
        # as 256/4) — the per-bits carrier class name must carry it.
        tq8 = turboquant_cache_class(8).from_cache(_populated_real_kv(), bits=8)
        path = str(tmp_path / "v8.safetensors")
        save_prompt_cache(path, [tq8])
        tq8b = load_prompt_cache(path)[0]
        assert type(tq8b).__name__ == "TurboQuantKVCacheB8"
        assert tq8b.bits == 8
        assert _state_arrays_equal(tq8b.state, tq8.state)

    def test_multi_layer_mixed_widths_round_trip(self, tmp_path):
        kv = _populated_real_kv()
        layers = [
            turboquant_cache_class(4).from_cache(kv, bits=4),
            K8V4TurboQuantKVCache.from_kv_cache(
                kv, TurboQuantConfig(bits=4, mode="k8v4")
            ),
            turboquant_cache_class(3).from_cache(kv, bits=3),
        ]
        path = str(tmp_path / "mixed.safetensors")
        save_prompt_cache(path, layers, metadata={"num_tokens": "32"})
        loaded = load_prompt_cache(path)
        assert [type(c).__name__ for c in loaded] == [
            "TurboQuantKVCacheB4",
            "K8V4TurboQuantKVCache",
            "TurboQuantKVCacheB3",
        ]
        assert [c.bits for c in loaded] == [4, 4, 3]
        for saved, restored in zip(layers, loaded):
            assert _state_arrays_equal(restored.state, saved.state)


# ---------------------------------------------------------------------------
# 3. Integration: MemoryAwarePrefixCache.save_to_disk / load_from_disk
# ---------------------------------------------------------------------------


class TestMemoryAwarePrefixCacheTurboQuant:
    # The graceful-shutdown flush walks _entries and calls
    # save_to_disk / save_prompt_cache; pre-fix a TurboQuant entry either
    # failed to save or raised KeyError on reload.

    def _store_turboquant_entry(self, cache, tokens, mode: str):
        kv = _populated_real_kv()
        if mode == "k8v4":
            tq = K8V4TurboQuantKVCache.from_kv_cache(
                kv, TurboQuantConfig(bits=4, mode="k8v4")
            )
        else:
            tq = turboquant_cache_class(4).from_cache(kv, bits=4)
        cache.store(tokens, [tq])
        return tq

    def _assert_full_round_trip(self, cache2, tokens, original_tq, mode):
        assert tuple(tokens) in cache2._entries
        entry = cache2._entries[tuple(tokens)]
        assert len(entry.cache) == 1
        loaded_layer = entry.cache[0]
        assert isinstance(loaded_layer, type(original_tq))
        assert loaded_layer.offset == original_tq.offset
        assert _state_arrays_equal(loaded_layer.state, original_tq.state)
        k1, v1 = original_tq.dequantize()
        k2, v2 = loaded_layer.dequantize()
        assert bool(mx.array_equal(k1, k2))
        assert bool(mx.array_equal(v1, v2))

    def test_k8v4_entry_survives_save_to_disk_and_reloads(self, tmp_path):
        cache = MemoryAwarePrefixCache(
            model=object(),
            config=MemoryCacheConfig(
                max_memory_mb=64, max_entries=100, kv_turboquant=True
            ),
        )
        tokens = list(range(32))
        original_tq = self._store_turboquant_entry(cache, tokens, mode="k8v4")
        assert len(cache) == 1

        ok = cache.save_to_disk(str(tmp_path))
        assert ok is True

        files = set(os.listdir(tmp_path))
        assert "index.json" in files
        assert "entry_0.safetensors" in files
        assert "entry_0_tokens.bin" in files

        cache2 = MemoryAwarePrefixCache(
            model=object(),
            config=MemoryCacheConfig(
                max_memory_mb=64, max_entries=100, kv_turboquant=True
            ),
        )
        loaded = cache2.load_from_disk(str(tmp_path))
        assert loaded == 1
        self._assert_full_round_trip(cache2, tokens, original_tq, mode="k8v4")

    def test_v4_entry_survives_save_to_disk_and_reloads(self, tmp_path):
        cache = MemoryAwarePrefixCache(
            model=object(),
            config=MemoryCacheConfig(
                max_memory_mb=64, max_entries=100, kv_turboquant=True
            ),
        )
        tokens = list(range(32))
        original_tq = self._store_turboquant_entry(cache, tokens, mode="v4")
        assert cache.save_to_disk(str(tmp_path)) is True

        cache2 = MemoryAwarePrefixCache(
            model=object(),
            config=MemoryCacheConfig(
                max_memory_mb=64, max_entries=100, kv_turboquant=True
            ),
        )
        assert cache2.load_from_disk(str(tmp_path)) == 1
        self._assert_full_round_trip(cache2, tokens, original_tq, mode="v4")


# ---------------------------------------------------------------------------
# 4. Registration in mlx_lm.models.cache globals
# ---------------------------------------------------------------------------


class TestUpstreamGlobalsRegistration:
    def test_class_visible_to_upstream_load(self):
        # load_prompt_cache resolves globals()[type_name] in the upstream
        # module — the import-time hook must make every TQ class name
        # discoverable there, including the per-bits carriers.
        assert mlx_cache.__dict__.get("K8V4TurboQuantKVCache") is K8V4TurboQuantKVCache
        assert mlx_cache.__dict__.get("TurboQuantKVCacheB4") is turboquant_cache_class(
            4
        )
        assert mlx_cache.__dict__.get("TurboQuantKVCacheB3") is turboquant_cache_class(
            3
        )

    def test_registration_does_not_clobber_existing(self):
        # setdefault semantics — if a future upstream adds its own class
        # of the same name, the import-time hook must NOT overwrite it.
        original = mlx_cache.__dict__.get("TurboQuantKVCache")
        sentinel = object()
        try:
            mlx_cache.__dict__["TurboQuantKVCache"] = sentinel
            _register_in_mlx_lm_cache_globals()
            assert mlx_cache.__dict__["TurboQuantKVCache"] is sentinel
        finally:
            # Restore so subsequent tests see the real class.
            if original is None:
                mlx_cache.__dict__.pop("TurboQuantKVCache", None)
            else:
                mlx_cache.__dict__["TurboQuantKVCache"] = original
