"""Issue #2075: bit-suffixed TurboQuant class names break prefix-cache store.

make_turboquant_kv_cache returns per-bits subclasses (TurboQuantKVCacheB4).
The block extraction path only matched the exact names TurboQuantKVCache /
BatchTurboQuantKVCache / K8V4TurboQuantKVCache, so a live TurboQuant layer
fell into the plain-KVCache slicing branch, failed the shape check, and was
dropped from the block. The block was then saved with one layer (the single
fp16 tail), and every later lookup invalidated the hit with
"Cache layer count mismatch: block has 1 layers, expected N".
"""

import pytest


class TestTurboQuantBitsSuffixStoreRoundtrip:
    @pytest.fixture
    def mx(self):
        try:
            import mlx.core as mx

            return mx
        except ImportError:
            pytest.skip("MLX not available")

    def _make_cache(self, tmp_path, num_layers):
        from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager
        from fusion_mlx.cache.prefix_cache import (
            BlockAwarePrefixCache,
            PagedCacheManager,
        )

        class MockModel:
            def __init__(self):
                self.layers = [None] * num_layers
                self.model_type = "llama"

        paged = PagedCacheManager(
            block_size=4,
            max_blocks=100,
            model_name="test-model",
            initial_blocks=100,
        )
        ssd = PagedSSDCacheManager(tmp_path)
        return BlockAwarePrefixCache(
            model=MockModel(),
            paged_cache_manager=paged,
            paged_ssd_cache_manager=ssd,
        )

    def _live_layers(self, mx, num_layers, seq, convert_tail_fp16=True):
        from mlx_lm.models.cache import KVCache

        from fusion_mlx.turboquant_kv import make_turboquant_kv_cache

        layers = []
        for _ in range(num_layers):
            layer = KVCache()
            layer.keys = mx.zeros((1, 2, seq, 64), dtype=mx.bfloat16)
            layer.values = mx.zeros((1, 2, seq, 64), dtype=mx.bfloat16)
            layer.offset = seq
            layers.append(layer)
        skip_last = num_layers - 1 if convert_tail_fp16 else num_layers
        for i in range(skip_last):
            layers[i] = make_turboquant_kv_cache(4.0, "v4", source=layers[i])
        return layers

    def _extract(self, layers):
        return [
            {
                "state": layer.state,
                "meta_state": (),
                "class_name": type(layer).__name__,
                "cache_type": type(layer).__name__,
            }
            for layer in layers
        ]

    def test_store_lookup_roundtrip_bits_suffixed_turboquant(self, mx, tmp_path):

        num_layers, seq = 4, 16
        cache = self._make_cache(tmp_path, num_layers)
        layers = self._live_layers(mx, num_layers, seq)
        tokens = list(range(seq))

        table = cache.store_cache("req-1", tokens, self._extract(layers))
        assert table is not None
        assert table.num_tokens == seq

        got, remaining = cache.fetch_cache("req-2", tokens)
        assert got is not None, "prefix hit must survive bit-suffixed TQ classes"
        assert remaining == []

        restored = cache.reconstruct_cache(got)
        assert restored is not None, "reconstruct must succeed for TQ blocks"
        assert (
            len(restored) == num_layers
        ), f"expected {num_layers} layers, got {len(restored)}"
        tail = restored[-1]
        if isinstance(tail, tuple) and len(tail) == 2:
            keys = tail[0]
        else:
            keys = getattr(tail, "keys", None)
        assert keys is not None, "tail fp16 layer must restore as KVCache state"
        assert (
            "TurboQuantKVCacheB" in type(layers[0]).__name__
        ), "fixture must produce a bit-suffixed TQ class for this test to bind"

    def test_extract_block_tensor_slice_keeps_all_layers_for_bits_suffix(
        self, mx, tmp_path
    ):
        num_layers, seq = 4, 16
        cache = self._make_cache(tmp_path, num_layers)
        layers = self._live_layers(mx, num_layers, seq)

        table = cache.store_cache("req-1", list(range(seq)), self._extract(layers))
        assert table is not None
        saved = cache.paged_ssd_cache
        for block_hash in table.block_hashes:
            loaded = saved.load_block_with_metadata(block_hash)
            block_data, block_metadata = loaded
            assert block_data is not None, f"block {block_hash!r} must be saved to SSD"
            assert block_metadata is not None
            assert block_metadata.get("num_layers") == num_layers, (
                f"expected {num_layers} layers in block metadata, "
                f"got {block_metadata.get('num_layers')}"
            )

    def test_is_turboquant_type_matches_bits_suffixed_names(self):
        from fusion_mlx.cache.prefix_cache import BlockAwarePrefixCache

        assert BlockAwarePrefixCache._is_turboquant_type("TurboQuantKVCacheB4")
        assert BlockAwarePrefixCache._is_turboquant_type("TurboQuantKVCacheB3p5")
        assert BlockAwarePrefixCache._is_turboquant_type("TurboQuantKVCache")
        assert BlockAwarePrefixCache._is_turboquant_type("BatchTurboQuantKVCache")
        assert BlockAwarePrefixCache._is_turboquant_type("K8V4TurboQuantKVCache")
        assert not BlockAwarePrefixCache._is_turboquant_type("KVCache")
        assert not BlockAwarePrefixCache._is_turboquant_type("TurboQuantSomethingElse")
        assert not BlockAwarePrefixCache._is_turboquant_type("MyTurboQuantKVCache")
