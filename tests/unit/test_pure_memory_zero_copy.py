# SPDX-License-Identifier: Apache-2.0
"""Regression tests for #2039: pure-memory hot cache zero-copy restore.

In hot_cache_only=True mode, every cache hit should skip byte deserialization
by keeping MLX arrays directly in the hot cache entry. Before the fix,
_restore_from_pending always called _restore_tensor_from_bytes per tensor
(NumPy frombuffer + mx.array + reshape), which was ~58x slower per token
than cold prefill.
"""

from unittest.mock import patch

import pytest

from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False


def _make_cache_data(num_layers=4, seq_len=16, heads=2, head_dim=8):
    return [
        (
            mx.ones((1, heads, seq_len, head_dim)) * float(i + 1),
            mx.ones((1, heads, seq_len, head_dim)) * float(i + 10),
        )
        for i in range(num_layers)
    ]


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestPureMemoryZeroCopy:
    """#2039: hot_cache_only=True should not serialize/deserialize on hits."""

    @pytest.fixture
    def manager(self):
        mgr = PagedSSDCacheManager(
            cache_dir=None,
            max_size_bytes=100 * 1024**2,
            hot_cache_max_bytes=10 * 1024**2,
            hot_cache_only=True,
            expected_num_layers=4,
            expected_block_size_tokens=64,
        )
        yield mgr
        mgr.close()

    def test_hot_cache_hit_skips_byte_deserialization(self, manager):
        block_hash = b"zero_copy_hit_test_01"
        cache_data = _make_cache_data()
        ok = manager.save_block(
            block_hash=block_hash,
            cache_data=cache_data,
            token_count=16,
            model_name="test-model",
            layer_cache_types=["KVCache"] * 4,
        )
        assert ok is True

        with patch(
            "fusion_mlx.cache.paged_ssd_cache._restore_tensor_from_bytes",
            side_effect=AssertionError(
                "zero-copy hot cache hit must not call _restore_tensor_from_bytes"
            ),
        ) as mock_restore:
            loaded = manager.load_block(block_hash)

        assert loaded is not None, "load_block returned None"
        assert len(loaded) == 4
        assert mock_restore.call_count == 0, (
            f"_restore_tensor_from_bytes was called {mock_restore.call_count} times; "
            "pure-memory hot cache should use MLX arrays directly"
        )

    def test_zero_copy_roundtrip_tensor_equality(self, manager):
        block_hash = b"zero_copy_eq_test_001"
        cache_data = _make_cache_data()
        ok = manager.save_block(
            block_hash=block_hash,
            cache_data=cache_data,
            token_count=16,
            model_name="test-model",
            layer_cache_types=["KVCache"] * 4,
        )
        assert ok is True

        data, meta = manager.load_block_with_metadata(block_hash)
        assert data is not None
        assert meta is not None
        assert len(data) == 4
        for (k_orig, v_orig), (k_rest, v_rest) in zip(cache_data, data):
            assert mx.array_equal(k_orig, k_rest), "key tensor mismatch"
            assert mx.array_equal(v_orig, v_rest), "value tensor mismatch"

    def test_zero_copy_multiple_hits_consistent(self, manager):
        block_hash = b"zero_copy_multi_hit_01"
        cache_data = _make_cache_data()
        manager.save_block(
            block_hash=block_hash,
            cache_data=cache_data,
            token_count=16,
            model_name="test-model",
            layer_cache_types=["KVCache"] * 4,
        )

        first = manager.load_block(block_hash)
        second = manager.load_block(block_hash)
        assert first is not None
        assert second is not None
        for (k1, v1), (k2, v2) in zip(first, second):
            assert mx.array_equal(k1, k2)
            assert mx.array_equal(v1, v2)

    def test_zero_copy_cache_list_layers(self, manager):
        block_hash = b"zero_copy_cache_list_1"
        sub_k1 = mx.ones((1, 4, 16, 8)) * 2.0
        sub_v1 = mx.ones((1, 4, 16, 8)) * 3.0
        sub_k2 = mx.ones((1, 2, 16, 8)) * 4.0
        sub_v2 = mx.ones((1, 2, 16, 8)) * 5.0

        cache_data = [
            ("__cache_list__", [(sub_k1, sub_v1), (sub_k2, sub_v2)]),
            (mx.ones((1, 2, 16, 8)) * 6.0, mx.ones((1, 2, 16, 8)) * 7.0),
            (mx.ones((1, 2, 16, 8)) * 8.0, mx.ones((1, 2, 16, 8)) * 9.0),
            (mx.ones((1, 2, 16, 8)) * 10.0, mx.ones((1, 2, 16, 8)) * 11.0),
        ]
        ok = manager.save_block(
            block_hash=block_hash,
            cache_data=cache_data,
            token_count=16,
            model_name="test-model",
            layer_cache_types=["CacheList", "KVCache", "KVCache", "KVCache"],
        )
        assert ok is True

        with patch(
            "fusion_mlx.cache.paged_ssd_cache._restore_tensor_from_bytes",
            side_effect=AssertionError("zero-copy must not deserialize"),
        ):
            loaded = manager.load_block(block_hash)

        assert loaded is not None
        assert len(loaded) == 4
        assert isinstance(loaded[0], list)
        assert len(loaded[0]) == 2

    def test_zero_copy_byte_accounting_unchanged(self, manager):
        block_hash = b"zero_copy_bytes_test1"
        cache_data = _make_cache_data()
        manager.save_block(
            block_hash=block_hash,
            cache_data=cache_data,
            token_count=16,
            model_name="test-model",
            layer_cache_types=["KVCache"] * 4,
        )

        physical_hash = manager.get_block_metadata(block_hash).block_hash
        entry = manager._hot_cache_get(physical_hash)
        assert entry is not None
        assert "tensors_raw" in entry
        raw_bytes = sum(len(r) for r, _, _ in entry["tensors_raw"].values())
        assert manager._hot_cache_total_bytes == raw_bytes

    def test_ssd_mode_still_uses_bytes(self, tmp_path):
        """Non-hot_cache_only mode must still serialize for SSD durability."""
        mgr = PagedSSDCacheManager(
            cache_dir=tmp_path / "ssd_test",
            max_size_bytes=100 * 1024**2,
            hot_cache_max_bytes=10 * 1024**2,
            hot_cache_only=False,
        )
        try:
            block_hash = b"ssd_still_bytes_001"
            cache_data = _make_cache_data()
            ok = mgr.save_block(
                block_hash=block_hash,
                cache_data=cache_data,
                token_count=16,
                model_name="test-model",
                layer_cache_types=["KVCache"] * 4,
            )
            assert ok is True

            physical_hash = mgr.get_block_metadata(block_hash).block_hash
            entry = mgr._hot_cache_get(physical_hash)
            assert entry is not None
            assert "tensors_raw" in entry
            assert len(entry["tensors_raw"]) > 0

            loaded = mgr.load_block(block_hash)
            assert loaded is not None
            assert len(loaded) == 4
        finally:
            mgr.close()
