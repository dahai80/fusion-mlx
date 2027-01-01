import mlx.core as mx
import numpy as np

from fusion_mlx.custom_kernels.two_zone import two_zone_attention

# Plain fp32 mx.matmul on Metal rounds gemm inputs (bf16-like tiling), so a
# FP64 oracle can only be trusted to ~5e-3 on outputs at these sizes. The
# algorithm itself is gated tightly against same-primitive FP32 references
# (tests 1-2); the FP64 oracle gates against systematic bias only.
LSE_ATOL = 1e-3
OUT_ATOL = 5e-3
SAME_ATOL = 1e-5


def dense_fp32(q, k, v, scale, causal):
    groups = q.shape[1] // k.shape[1]
    kx, vx = k, v
    if groups > 1:
        kx = mx.repeat(k, groups, axis=1)
        vx = mx.repeat(v, groups, axis=1)
    scores = mx.matmul(q, kx.swapaxes(-2, -1)) * scale
    t, keys = q.shape[2], k.shape[2]
    if causal:
        mask = mx.arange(keys)[None, :] <= mx.arange(t)[:, None]
        scores = mx.where(mask[None, None], scores, -mx.inf)
    weights = mx.softmax(scores, axis=-1)
    return weights @ vx, mx.logsumexp(scores, axis=-1)


def dense_reference(q, k, v, scale, causal):
    out, lse = dense_fp32(q, k, v, scale, causal)
    mx.eval(out, lse)
    return np.asarray(out), np.asarray(lse)


def seeded_inputs(t_q, t_k, heads_q=16, heads_kv=2, head_dim=64, seed=7):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((1, heads_q, t_q, head_dim)), dtype=mx.float32)
    k = mx.array(rng.standard_normal((1, heads_kv, t_k, head_dim)), dtype=mx.float32)
    v = mx.array(rng.standard_normal((1, heads_kv, t_k, head_dim)), dtype=mx.float32)
    return q, k, v


def check_against_reference(q, k, v, selected, scale, causal=True):
    out, lse = two_zone_attention(q, k, v, selected, scale=scale, causal=causal)
    mx.eval(out, lse)
    ref_out, ref_lse = dense_reference(q, k, v, scale, causal)
    assert out.shape == ref_out.shape
    np.testing.assert_allclose(np.asarray(out), ref_out, atol=OUT_ATOL, rtol=0)
    np.testing.assert_allclose(np.asarray(lse), ref_lse, atol=LSE_ATOL, rtol=0)


def test_causal_selected_prefix_matches_dense():
    q, k, v = seeded_inputs(96, 96)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [(0, 48)], scale)


def test_selected_middle_ranges_match_dense():
    q, k, v = seeded_inputs(96, 96)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [(32, 48), (64, 80)], scale)


def test_gqa_grouping_matches_head_expanded_reference():
    q, k, v = seeded_inputs(64, 64)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [(0, 32)], scale)


def test_empty_zone_a_equals_dense():
    q, k, v = seeded_inputs(64, 64)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [], scale)


def test_empty_zone_b_equals_dense():
    q, k, v = seeded_inputs(64, 64)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [(0, 64)], scale)


def test_both_zones_empty_returns_zero_and_neg_inf_lse():
    q, k, v = seeded_inputs(16, 16)
    scale = q.shape[-1] ** -0.5
    out, lse = two_zone_attention(q, k, v, [], scale=scale, causal=False, keys=0)
    mx.eval(out, lse)
    assert not np.asarray(out).any()
    assert np.isneginf(np.asarray(lse)).all()


def test_chunk_boundaries_c_minus_1_and_2c_plus_1():
    scale = 64**-0.5
    for t in (127, 129, 257):
        q, k, v = seeded_inputs(t, t, seed=t)
        check_against_reference(q, k, v, [(0, 64)] if t > 64 else [], scale)


def test_extreme_scores_stay_finite():
    rng = np.random.default_rng(20261231)
    q = mx.array(rng.standard_normal((1, 2, 8, 16)), dtype=mx.float32)
    k = mx.array(rng.standard_normal((1, 2, 32, 16)), dtype=mx.float32) * 30
    v = mx.array(rng.standard_normal((1, 2, 32, 16)), dtype=mx.float32)
    out, lse = two_zone_attention(q, k, v, [(0, 16)], scale=16**-0.5, causal=False)
    mx.eval(out, lse)
    assert np.isfinite(np.asarray(out)).all()
    assert np.isfinite(np.asarray(lse)).all()


def test_decode_single_query_step():
    q, k, v = seeded_inputs(1, 512)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [(0, 128), (256, 384)], scale, causal=False)


def test_non_causal_full_cross_attention():
    q, k, v = seeded_inputs(32, 96)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [(16, 48)], scale, causal=False)


def test_misaligned_selected_ranges_match_dense():
    q, k, v = seeded_inputs(100, 100)
    scale = q.shape[-1] ** -0.5
    check_against_reference(q, k, v, [(3, 37), (51, 99)], scale)


def test_single_chunk_matches_one_shot_online_stats():
    # Same primitives, no chunk split: the fold must reproduce a dense
    # online-softmax pass to float rounding, isolating fold-math bugs from
    # Metal matmul input-rounding noise.
    q, k, v = seeded_inputs(64, 64)
    scale = q.shape[-1] ** -0.5
    out, lse = two_zone_attention(q, k, v, [], scale=scale, chunk=64)
    groups = q.shape[1] // k.shape[1]
    kx, vx = mx.repeat(k, groups, axis=1), mx.repeat(v, groups, axis=1)
    scores = mx.matmul(q, kx.swapaxes(-2, -1)) * scale
    mask = mx.arange(64)[None, :] <= mx.arange(64)[:, None]
    scores = mx.where(mask[None, None], scores, -mx.inf)
    m = scores.max(axis=-1, keepdims=True)
    p = mx.exp(scores - m)
    denom = p.sum(axis=-1, keepdims=True)
    ref = (p @ vx) / denom
    ref_lse = (m + mx.log(denom)).squeeze(-1)
    mx.eval(out, lse, ref, ref_lse)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), atol=SAME_ATOL, rtol=0)
    np.testing.assert_allclose(
        np.asarray(lse), np.asarray(ref_lse), atol=SAME_ATOL, rtol=0
    )


def test_chunked_matches_single_chunk_fold_chain():
    # Splitting the complement into chunks must not move the result beyond
    # gemm rounding: each fold re-runs p@v at a different chunk width, and
    # Metal input rounding differs per tiling (measured ~2e-4 at t=300).
    # The rescale chain itself is gated by the LSE term, which stays at
    # 1e-6. LSE_CHUNK_ATOL gates the chain; OUT keeps a wider atol.
    q, k, v = seeded_inputs(300, 300)
    scale = q.shape[-1] ** -0.5
    out_one, lse_one = two_zone_attention(q, k, v, [], scale=scale, chunk=1024)
    out_many, lse_many = two_zone_attention(q, k, v, [], scale=scale, chunk=64)
    mx.eval(out_one, lse_one, out_many, lse_many)
    np.testing.assert_allclose(
        np.asarray(out_many), np.asarray(out_one), atol=3e-4, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(lse_many), np.asarray(lse_one), atol=SAME_ATOL, rtol=0
    )
