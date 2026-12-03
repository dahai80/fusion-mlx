# SPDX-License-Identifier: Apache-2.0
"""Issue #1825: rotating sub-cache states with None meta crash on restore.

inkling2_loop drives its short-conv/ring decode functionally, so the live
rotating sub-cache inside a CacheList exposes
(keys, values, None, None, None, None) at extraction time. Persisted
verbatim, the restored RotatingKVCache ends with offset=None/max_size=None
and the next mlx-lm batch merge raises "'<' not supported between
instances of 'NoneType' and 'NoneType'" inside RotatingKVCache.size().
The CacheList reconstruct path must derive sane values from the physical
buffer instead.
"""

import pytest

from fusion_mlx.cache.type_handlers import (
    CacheListHandler,
    _normalize_rotating_sub_state,
)

mx = pytest.importorskip("mlx.core")


def _keys(buffer_len):
    return mx.zeros((1, 8, buffer_len, 128))


class TestNormalizeRotatingSubState:
    def test_fills_all_none_meta_from_buffer(self):
        state = (_keys(2048), _keys(2048), None, None, None, None)
        fixed = _normalize_rotating_sub_state(state)
        assert fixed[2] == 2048  # offset
        assert fixed[3] == 0  # keep
        assert fixed[4] == 2048  # max_size
        assert fixed[5] == 0  # _idx

    def test_preserves_present_meta(self):
        state = (_keys(64), _keys(64), 32, 2, 128, 5)
        fixed = _normalize_rotating_sub_state(state)
        assert fixed == (state[0], state[1], 32, 2, 128, 5)

    def test_partial_none_meta(self):
        state = (_keys(512), _keys(512), None, 1, None, None)
        fixed = _normalize_rotating_sub_state(state)
        assert fixed[2] == 512
        assert fixed[3] == 1
        assert fixed[4] == 512
        assert fixed[5] == 0

    def test_none_keys_default_to_zero_window(self):
        state = (None, None, None, None, None, None)
        fixed = _normalize_rotating_sub_state(state)
        assert fixed == (None, None, 0, 0, 0, 0)


class TestCacheListRotatingNoneMetaRestore:
    def test_reconstruct_derives_rotating_meta(self):
        handler = CacheListHandler()
        sub_state = (_keys(2048), _keys(2048), None, None, None, None)
        meta_state = (["RotatingKVCache"], [()])

        cache = handler.reconstruct_cache(
            {"sub_states": [sub_state]}, meta_state
        )
        assert cache is not None
        rotating = cache.caches[0]
        assert rotating.offset == 2048
        assert rotating.max_size == 2048
        # The crash signature from #1825: size() compares None to None.
        assert rotating.size() == 2048

    def test_rejects_length_mismatch_unchanged(self):
        handler = CacheListHandler()
        sub_state = (_keys(64), _keys(64), None, None, None, None)
        assert (
            handler.reconstruct_cache(
                {"sub_states": [sub_state]}, (["RotatingKVCache"], [(), ()])
            )
            is None
        )
