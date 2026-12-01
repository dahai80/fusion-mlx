import pytest

mlx = pytest.importorskip("mlx.core")

import mlx.core as mx  # noqa: E402

from fusion_mlx.patches.inkling2 import apply_inkling2_patch  # noqa: E402

apply_inkling2_patch()


def _build_ring(N, S, B, Hq, Hkv, D, R, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((B, Hq, 1, D)).astype(mx.bfloat16)
    slots = mx.arange(N) % S
    k = mx.zeros((B, Hkv, S, D), mx.bfloat16)
    v = mx.zeros((B, Hkv, S, D), mx.bfloat16)
    tok_k = mx.random.normal((B, Hkv, N, D)).astype(mx.bfloat16)
    tok_v = mx.random.normal((B, Hkv, N, D)).astype(mx.bfloat16)
    idx_shape = (B, Hkv, N, 1)
    k = mx.put_along_axis(
        k, mx.broadcast_to(slots.reshape(1, 1, N, 1), idx_shape), tok_k, axis=2
    )
    v = mx.put_along_axis(
        v, mx.broadcast_to(slots.reshape(1, 1, N, 1), idx_shape), tok_v, axis=2
    )
    rel = mx.random.normal((B, 1, Hq, R)).astype(mx.bfloat16)
    sinks = mx.random.normal((B, 1, Hq)).astype(mx.bfloat16)
    return q, k, v, rel, sinks


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")
def test_wrapped_ring_matches_reference():
    from mlx_lm.models.cache import RotatingKVCache
    from mlx_lm.models.inkling2 import layers as ink_layers
    from mlx_lm.models.inkling2.kernels import relative_attention

    Hq, Hkv, D, S, R, B = 24, 8, 128, 256, 256, 1
    N = 400
    q, k, v, rel, sinks = _build_ring(N, S, B, Hq, Hkv, D, R)
    idx = N % S

    cache = RotatingKVCache(max_size=S)
    cache.offset = N
    cache._idx = idx
    cache.keys = k
    cache.values = v

    out_rot = relative_attention(
        q,
        k,
        v,
        rel,
        sinks,
        scale=D**-0.5,
        window=S,
        key_start=mx.broadcast_to(S - N, (B,)),
        key_rot=mx.full((B,), idx, mx.int32),
    )
    out_ref = ink_layers._attention_reference(
        q,
        k,
        v,
        rel,
        sinks,
        scale=D**-0.5,
        window=S,
        query_positions=ink_layers._positions(N - 1, 1),
        key_positions=ink_layers._key_positions(cache, S, 1, N),
    )
    mx.eval(out_rot, out_ref)
    diff = float(mx.abs(out_rot.astype(mx.float32) - out_ref.astype(mx.float32)).max())
    assert diff < 0.05, f"wrapped-ring kernel diverges from reference: {diff}"


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")
def test_ring_zero_rotation_matches_end_aligned():
    from mlx_lm.models.inkling2.kernels import relative_attention

    Hq, Hkv, D, S, R, B = 24, 8, 128, 256, 256, 1
    q, k, v, rel, sinks = _build_ring(S, S, B, Hq, Hkv, D, R)
    out_none = relative_attention(
        q,
        k,
        v,
        rel,
        sinks,
        scale=D**-0.5,
        window=S,
        key_start=mx.broadcast_to(mx.array(0), (B,)),
    )
    out_rot0 = relative_attention(
        q,
        k,
        v,
        rel,
        sinks,
        scale=D**-0.5,
        window=S,
        key_start=mx.broadcast_to(mx.array(0), (B,)),
        key_rot=mx.zeros((B,), mx.int32),
    )
    mx.eval(out_none, out_rot0)
    assert bool(mx.array_equal(out_none, out_rot0))
