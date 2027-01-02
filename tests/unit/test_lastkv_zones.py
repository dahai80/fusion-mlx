import mlx.core as mx
import numpy as np

from fusion_mlx.patches.qwen4.lastkv_blend import (
    LastKVBlendParams,
    combine_donor_out,
    donor_queries,
)
from fusion_mlx.patches.qwen4.lastkv_zones import (
    joint_two_zone_attention,
    zone_masks,
)

H = 16
HKV = 2
D = 256
C = 2048
S = 1024


def zone_masks_ref(q_pos, kv_pos, chunk, sink):
    own = np.zeros((len(q_pos), len(kv_pos)), dtype=bool)
    don = np.zeros((len(q_pos), len(kv_pos)), dtype=bool)
    for a, q in enumerate(q_pos):
        cut = max(q - chunk + 1, 0)
        for b, t in enumerate(kv_pos):
            causal = t <= q
            own[a, b] = causal and (t >= cut or t < sink)
            don[a, b] = causal and (sink <= t <= q - chunk)
    return own, don


def joint_ref(q, k_own, v_own, q_hi0, q_hi1, k_don, v_don, own, don, p, scale):
    q = q.astype(np.float64)
    k_own = k_own.astype(np.float64)
    v_own = v_own.astype(np.float64)
    q_hi0 = q_hi0.astype(np.float64)
    q_hi1 = q_hi1.astype(np.float64)
    k_don = k_don.astype(np.float64)
    v_don = v_don.astype(np.float64)
    T, Hn, Dd = q.shape
    Tk = k_own.shape[0]
    Td = k_don.shape[0]
    ko = k_own[:, np.arange(Hn) // 8]
    vo = v_own[:, np.arange(Hn) // 8]
    s_own = np.einsum("thd,khd->thk", q, ko) * scale
    s_don = (
        np.einsum("thd,sd->ths", q_hi0, k_don[:, 0])
        + np.einsum("thd,sd->ths", q_hi1, k_don[:, 1])
    ) * scale
    neg = -1e30
    s_own = np.where(own[:, None, :Tk], s_own, neg)
    s_don = np.where(don[:, None, Tk:], s_don, neg)
    m = np.maximum(s_own.max(-1, keepdims=True), s_don.max(-1, keepdims=True))
    m = np.where(np.isfinite(m), m, 0.0)
    p_own = np.exp(s_own - m)
    p_don = np.exp(s_don - m)
    denom = p_own.sum(-1, keepdims=True) + p_don.sum(-1, keepdims=True)
    out_own = np.einsum("thk,khd->thd", p_own, vo) / denom
    acc0 = np.einsum("ths,sd->thd", p_don, v_don[:, 0]) / denom
    acc1 = np.einsum("ths,sd->thd", p_don, v_don[:, 1]) / denom
    qn = q[..., 64:]
    comb = np.asarray(
        combine_donor_out(
            mx.array(acc0.astype(np.float32)),
            mx.array(acc1.astype(np.float32)),
            mx.array(out_own.astype(np.float32)),
            mx.array(qn.astype(np.float32)),
            p,
        )
    ).astype(np.float64)
    return comb


def identity_params() -> LastKVBlendParams:
    return LastKVBlendParams(
        mk_nope=mx.array(np.tile(np.eye(192, dtype=np.float32), (2, 2))),
        rope_a=mx.ones((2, 2, 32)),
        rope_b=mx.zeros((2, 2, 32)),
        mv=mx.eye(512),
        dynq_w1=mx.zeros((16, 192, 128)),
        dynq_w2=mx.zeros((16, 128, 384)),
        dynq_w3=mx.zeros((16, 192, 128)),
        dyno_w1=mx.zeros((16, 512, 128)),
        dyno_w2=mx.zeros((16, 128, 256)),
        dyno_wq=mx.zeros((16, 192, 128)),
    )


class TestZoneMasks:
    def test_short_context_all_own(self):
        q_pos = [0, 100, 3071]
        kv_pos = list(range(3072))
        own, don = zone_masks(mx.array(q_pos), mx.array(kv_pos), C, S)
        ro, rd = zone_masks_ref(q_pos, kv_pos, C, S)
        assert np.array_equal(np.array(own), ro)
        assert np.array(rd).sum() == 0

    def test_donor_window_boundaries(self):
        q_pos = [3071, 3072, 3073, 5000]
        kv_pos = [0, 1023, 1024, 2047, 2048, 2952, 2953, 3073]
        own, don = zone_masks(mx.array(q_pos), mx.array(kv_pos), C, S)
        ro, rd = zone_masks_ref(q_pos, kv_pos, C, S)
        assert np.array_equal(np.array(own), ro)
        assert np.array_equal(np.array(don), rd)
        assert np.array(rd)[3, 4]
        assert not np.array(ro)[3, 4]

    def test_sink_stays_own_at_long_ctx(self):
        q_pos = [100000]
        kv_pos = [0, 511, 1023, 1024, 97000, 99999, 100000]
        own, don = zone_masks(mx.array(q_pos), mx.array(kv_pos), C, S)
        ro, rd = zone_masks_ref(q_pos, kv_pos, C, S)
        assert np.array(ro)[0, :3].all()
        assert np.array(rd)[0, 3:5].all()
        assert np.array(ro)[0, 5:].all()


class TestJointTwoZoneAttention:
    def test_matches_independent_reference(self):
        rng = np.random.default_rng(21)
        p = identity_params()
        T, Tk, Td = 5, 20, 12
        q_pos = np.array([2500, 2800, 3100, 3600, 4200])
        kv_pos = np.arange(Tk + Td)
        own, don = zone_masks(mx.array(q_pos), mx.array(kv_pos), C, S)
        own = np.array(own)
        don = np.array(don)
        own[:, Tk:] = False
        don[:, :Tk] = False
        f32 = lambda s: mx.array(rng.standard_normal(s).astype(np.float32))
        q = f32((T, H, D))
        k_own = f32((Tk, HKV, D))
        v_own = f32((Tk, HKV, D))
        q_hi0 = f32((T, H, D))
        q_hi1 = f32((T, H, D))
        k_don = f32((Td, HKV, D))
        v_don = f32((Td, HKV, D))
        out = joint_two_zone_attention(
            q, k_own, v_own, q_hi0, q_hi1, k_don, v_don, own, don, p, D**-0.5
        )
        ref = joint_ref(
            np.array(q),
            np.array(k_own),
            np.array(v_own),
            np.array(q_hi0),
            np.array(q_hi1),
            np.array(k_don),
            np.array(v_don),
            own,
            don,
            p,
            D**-0.5,
        )
        np.testing.assert_allclose(np.array(out), ref, atol=2e-2, rtol=1e-2)

    def test_donor_empty_equals_plain_softmax(self):
        rng = np.random.default_rng(5)
        p = identity_params()
        T, Tk = 3, 30
        q_pos = np.array([10, 50, 100])
        kv_pos = np.arange(Tk)
        own, don = zone_masks(mx.array(q_pos), mx.array(kv_pos), C, S)
        own = np.array(own)
        don = np.array(don)
        f32 = lambda s: mx.array(rng.standard_normal(s).astype(np.float32))
        q = f32((T, H, D))
        k_own = f32((Tk, HKV, D))
        v_own = f32((Tk, HKV, D))
        k_don = f32((0, HKV, D))
        v_don = f32((0, HKV, D))
        out = joint_two_zone_attention(
            q, k_own, v_own, q, q, k_don, v_don, own, don, p, D**-0.5
        )
        qn = np.array(q)[..., 64:].astype(np.float64)
        ko = np.array(k_own).astype(np.float64)[:, np.arange(H) // 8]
        vo = np.array(v_own).astype(np.float64)[:, np.arange(H) // 8]
        s = (
            np.einsum(
                "thd,khd->thk", qn if False else np.array(q).astype(np.float64), ko
            )
            * D**-0.5
        )
        s = np.where(own[:, None, :], s, -1e30)
        p_att = np.exp(s - s.max(-1, keepdims=True))
        p_att /= p_att.sum(-1, keepdims=True)
        plain = np.einsum("thk,khd->thd", p_att, vo)
        np.testing.assert_allclose(np.array(out), plain, atol=2e-2, rtol=1e-2)

    def test_single_query_decode_shape(self):
        p = identity_params()
        q = mx.random.normal((1, H, D))
        k_own = mx.random.normal((3072, HKV, D))
        v_own = mx.random.normal((3072, HKV, D))
        k_don = mx.random.normal((10, HKV, D))
        v_don = mx.random.normal((10, HKV, D))
        kv_pos = mx.concatenate([mx.arange(3072), mx.arange(10) + 50000])
        own, don = zone_masks(mx.array([63000]), kv_pos, C, S)
        out = joint_two_zone_attention(
            q,
            k_own,
            v_own,
            q,
            q,
            k_don,
            v_don,
            np.array(own),
            np.array(don),
            p,
            D**-0.5,
        )
        assert out.shape == (1, H, D)


class TestRoutedAttention:
    def _routed_ref(self, q1, own_k, own_v, don_k, don_v, own, don, p):
        q1 = q1.astype(np.float64)
        hi0 = np.asarray(donor_queries(mx.array(q1.astype(np.float32)), p)).astype(
            np.float64
        )[0]
        hi1 = np.asarray(donor_queries(mx.array(q1.astype(np.float32)), p)).astype(
            np.float64
        )[1]
        return joint_ref(
            q1[None],
            own_k,
            own_v,
            hi0[None],
            hi1[None],
            don_k,
            don_v,
            own,
            don,
            p,
            D**-0.5,
        )[0]

    def test_decode_routes_selection_by_zone(self):
        from fusion_mlx.patches.qwen4.lastkv_zones import routed_attention

        rng = np.random.default_rng(7)
        p = identity_params()
        T = 5000
        tok = np.array([0, 500, 1023, 1024, 3000, 4000, 4999])
        q1 = rng.standard_normal((H, D)).astype(np.float32)
        own_k = rng.standard_normal((T, HKV, D)).astype(np.float32)
        own_v = rng.standard_normal((T, HKV, D)).astype(np.float32)
        don_k = rng.standard_normal((T, HKV, D)).astype(np.float32)
        don_v = rng.standard_normal((T, HKV, D)).astype(np.float32)
        out = routed_attention(
            mx.array(q1)[None, None],
            mx.array(own_k),
            mx.array(own_v),
            mx.array(don_k),
            mx.array(don_v),
            mx.array(tok)[None],
            mx.array(np.ones((1, 1, 7), bool)),
            mx.array([[4999]]),
            p,
            C,
            S,
        )
        k_own_sel = own_k[[0, 500, 1023, 3000, 4000, 4999]]
        v_own_sel = own_v[[0, 500, 1023, 3000, 4000, 4999]]
        k_don_sel = don_k[[1024]]
        v_don_sel = don_v[[1024]]
        own = np.array([[1, 1, 1, 1, 1, 1, 0]], dtype=bool)
        don = np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=bool)
        ref = self._routed_ref(
            q1, k_own_sel, v_own_sel, k_don_sel, v_don_sel, own, don, p
        )
        np.testing.assert_allclose(np.array(out)[0, 0], ref, atol=2e-2, rtol=1e-2)

    def test_inflight_guard_routes_to_own(self):
        from fusion_mlx.patches.qwen4.lastkv_zones import routed_attention

        rng = np.random.default_rng(11)
        p = identity_params()
        q1 = rng.standard_normal((H, D)).astype(np.float32)
        own_k = rng.standard_normal((6000, HKV, D)).astype(np.float32)
        own_v = rng.standard_normal((6000, HKV, D)).astype(np.float32)
        don_k = rng.standard_normal((1500, HKV, D)).astype(np.float32)
        don_v = rng.standard_normal((1500, HKV, D)).astype(np.float32)
        out = routed_attention(
            mx.array(q1)[None, None],
            mx.array(own_k),
            mx.array(own_v),
            mx.array(don_k),
            mx.array(don_v),
            mx.array([[1024, 2000]]),
            mx.array(np.ones((1, 1, 2), bool)),
            mx.array([[5999]]),
            p,
            C,
            S,
            donor_avail=1500,
        )
        own = np.array([[1, 0]], dtype=bool)
        don = np.array([[0, 1]], dtype=bool)
        ref = self._routed_ref(
            q1, own_k[[2000]], own_v[[2000]], don_k[[1024]], don_v[[1024]], own, don, p
        )
        np.testing.assert_allclose(np.array(out)[0, 0], ref, atol=2e-2, rtol=1e-2)

    def test_clamped_invalid_selection_keeps_selected_key(self):
        from fusion_mlx.patches.qwen4.lastkv_zones import routed_attention

        rng = np.random.default_rng(13)
        p = identity_params()
        T = 8
        q1 = rng.standard_normal((H, D)).astype(np.float32)
        own_k = rng.standard_normal((T, HKV, D)).astype(np.float32)
        own_v = rng.standard_normal((T, HKV, D)).astype(np.float32)
        k_don = mx.zeros((0, HKV, D))
        v_don = mx.zeros((0, HKV, D))
        tok = np.array([[7, 7, 7, 7, 7, 7, 7, 3]])
        valid = np.array([[True] + [False] * 6 + [True]])
        out = routed_attention(
            mx.array(q1)[None, None],
            mx.array(own_k),
            mx.array(own_v),
            k_don,
            v_don,
            mx.array(tok),
            mx.array(valid),
            mx.array([[T - 1]]),
            p,
            C,
            S,
        )
        sel = np.array([3, 7])
        q64 = q1.astype(np.float64)
        ko = own_k[sel].astype(np.float64)[:, np.arange(H) // 8]
        vo = own_v[sel].astype(np.float64)[:, np.arange(H) // 8]
        s = np.einsum("hd,khd->hk", q64, ko) * D**-0.5
        p_att = np.exp(s - s.max(-1, keepdims=True))
        p_att /= p_att.sum(-1, keepdims=True)
        ref = np.einsum("hk,khd->hd", p_att, vo)
        np.testing.assert_allclose(np.array(out)[0, 0], ref, atol=2e-2, rtol=1e-2)
