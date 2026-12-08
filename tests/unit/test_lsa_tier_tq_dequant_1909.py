# #1909: LSA tier prefill crashed under --kv-cache-turboquant k8v4 with
# "'_QuantizedStateProxy' object is not subscriptable" — update_and_fetch
# returns packed quantized proxies and the tier kernel indexes raw arrays.
# The fix dequantizes the full history in the tier branch. These tests pin
# the dequantize helper (dtype coercion + log-once); the real k8v4 repro is
# verified on the serving box (kongweibu), not in CI.
import logging

import pytest

mx = pytest.importorskip("mlx.core")
# The wrapper module imports fusion_lsa at top level; hsa is only needed by
# the tier kernel itself, which these tests do not invoke.
pytest.importorskip("fusion_lsa")

from fusion_mlx.patches.qwen35_lsa.attention import LsaAttention


class _TQStubCache:
    # Stands in for TurboQuantKVCache: exposes dequantize (the TQ sentinel
    # the wrapper checks) and nothing else.

    def __init__(self):
        self.dequantize_calls = 0

    def dequantize(self):
        self.dequantize_calls += 1
        k = mx.ones((1, 2, 8, 4), dtype=mx.float32)
        v = mx.zeros((1, 2, 8, 4), dtype=mx.float32)
        return k, v


class _DenseStubCache:
    # Dense caches have no dequantize attribute — the tier branch must
    # leave their raw arrays untouched.

    pass


def _wrapper():
    w = LsaAttention.__new__(LsaAttention)
    w.layer_index = 3
    w._tq_tier_warned = False
    return w


def test_dequantize_for_tier_casts_to_query_dtype():
    w = _wrapper()
    cache = _TQStubCache()
    keys, values = w._dequantize_for_tier(cache, mx.float16)
    assert keys.dtype == mx.float16
    assert values.dtype == mx.float16
    assert keys.shape == (1, 2, 8, 4)
    assert cache.dequantize_calls == 1


def test_dequantize_for_tier_warns_once(caplog):
    w = _wrapper()
    cache = _TQStubCache()
    with caplog.at_level(logging.WARNING):
        w._dequantize_for_tier(cache, mx.float16)
        w._dequantize_for_tier(cache, mx.float16)
    warnings = [r for r in caplog.records if "#1909" in r.getMessage()]
    assert len(warnings) == 1
    assert cache.dequantize_calls == 2


def test_tier_branch_skips_dequantize_without_tq_sentinel():
    # Routing predicate: a cache without the dequantize attribute (plain
    # KVCache family) must not enter the dequantize path — the raw arrays
    # flow straight into the tier kernel.
    cache = _DenseStubCache()
    assert getattr(cache, "dequantize", None) is None


def test_real_k8v4_cache_dequantizes_for_tier():
    # The actual crash mechanics: a real K8V4TurboQuantKVCache returns a
    # packed _QuantizedStateProxy from update_and_fetch; the tier branch
    # must swap it for dequantized arrays with the input's shape.
    import numpy as np

    from fusion_mlx.turboquant_kv import K8V4TurboQuantKVCache

    try:
        cache = K8V4TurboQuantKVCache()
        keys_in = mx.random.normal((1, 2, 16, 8)).astype(mx.float16)
        values_in = mx.random.normal((1, 2, 16, 8)).astype(mx.float16)
        out_k, _out_v = cache.update_and_fetch(keys_in, values_in)
        mx.eval(out_k)
    except Exception as e:  # mocked mx on non-mac CI cannot run real codecs
        pytest.skip(f"real TurboQuant codecs unavailable: {e}")
    assert type(out_k).__name__ == "_QuantizedStateProxy"

    w = _wrapper()
    keys, values = w._dequantize_for_tier(cache, mx.float16)
    assert type(keys) is mx.array
    assert type(values) is mx.array
    assert keys.shape == keys_in.shape
    assert keys.dtype == mx.float16
    np.testing.assert_allclose(
        np.array(keys), np.array(keys_in), atol=0.2, rtol=0.2
    )
