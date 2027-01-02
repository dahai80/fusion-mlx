import mlx.core as mx
import numpy as np
import pytest

from fusion_mlx.patches.qwen4.lastkv_blend import (
    LastKVBlendParams,
    combine_donor_out,
    donor_queries,
    load_blend_params,
)

H = 16
D = 256
NOPE = 192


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


def random_params(seed: int) -> LastKVBlendParams:
    r = np.random.default_rng(seed)
    f32 = lambda s: mx.array(r.standard_normal(s).astype(np.float32))

    def small(s, scale=0.3):
        return mx.array((r.standard_normal(s) * scale).astype(np.float32))

    return LastKVBlendParams(
        mk_nope=small((384, 384)),
        rope_a=small((2, 2, 32), 0.5),
        rope_b=small((2, 2, 32), 0.5),
        mv=small((512, 512)),
        dynq_w1=small((16, 192, 128)),
        dynq_w2=small((16, 128, 384)),
        dynq_w3=small((16, 192, 128)),
        dyno_w1=small((16, 512, 128)),
        dyno_w2=small((16, 128, 256)),
        dyno_wq=small((16, 192, 128)),
    )


def silu(x):
    return x / (1.0 + np.exp(-x))


def rms_np(x, eps=1e-6):
    return np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)


def donor_queries_ref(q, p):
    q = q.astype(np.float64)
    q0, q1, qn = q[..., :32], q[..., 32:64], q[..., 64:]
    a = np.asarray(p.rope_a, dtype=np.float64)
    b = np.asarray(p.rope_b, dtype=np.float64)
    W = np.asarray(p.mk_nope, dtype=np.float64)
    w1 = np.asarray(p.dynq_w1, dtype=np.float64)
    w2 = np.asarray(p.dynq_w2, dtype=np.float64)
    w3 = np.asarray(p.dynq_w3, dtype=np.float64)
    n_tok = q.shape[0]
    nope_all = np.zeros((n_tok, H, 384))
    for d in range(2):
        W_d = W[d * 192 : (d + 1) * 192]
        for i in range(2):
            sel = np.arange(H) // 8 == i
            nope_all[:, sel, d * 192 : (d + 1) * 192] = (
                qn[:, sel, :] @ W_d[:, i * 192 : (i + 1) * 192].T
            )
    qn_u = qn / rms_np(qn)
    h1 = np.squeeze(qn_u[..., None, :] @ w1, -2)
    h3 = np.squeeze(qn_u[..., None, :] @ w3, -2)
    dq = np.squeeze((silu(h1) * h3)[:, :, None, :] @ w2, -2)
    nope_all = nope_all + np.tanh(dq) * rms_np(nope_all)
    out = []
    for d in range(2):
        a_d, b_d = a[d], b[d]
        a_h = a_d[np.arange(H) // 8]
        b_h = b_d[np.arange(H) // 8]
        r0 = a_h * q0 + b_h * q1
        r1 = -b_h * q0 + a_h * q1
        out.append(
            np.concatenate([r0, r1, nope_all[:, :, d * 192 : (d + 1) * 192]], axis=-1)
        )
    return out


def combine_ref(acc0, acc1, out_own, qn, p):
    acc0 = acc0.astype(np.float64)
    acc1 = acc1.astype(np.float64)
    out_own = out_own.astype(np.float64)
    qn = qn.astype(np.float64)
    mv = np.asarray(p.mv, dtype=np.float64)
    oh = np.concatenate([acc0, acc1], axis=-1)
    o_lin = np.empty_like(acc0)
    for i in range(2):
        cols = mv[:, i * 256 : (i + 1) * 256]
        sel = np.arange(H) // 8 == i
        o_lin[:, sel] = oh[:, sel] @ cols
    comb = out_own + o_lin
    w1 = np.asarray(p.dyno_w1, dtype=np.float64)
    w2 = np.asarray(p.dyno_w2, dtype=np.float64)
    wq = np.asarray(p.dyno_wq, dtype=np.float64)
    oh_u = oh / rms_np(oh)
    qn_u = qn / rms_np(qn)
    g1 = silu(np.squeeze(oh_u[..., None, :] @ w1, -2))
    gq = np.squeeze(qn_u[..., None, :] @ wq, -2)
    do = np.squeeze((g1 * gq)[:, :, None, :] @ w2, -2)
    comb = comb + np.tanh(do) * rms_np(o_lin)
    return comb


class TestDonorQueries:
    def test_identity_params_returns_q_twice(self):
        q = mx.random.normal((5, H, D))
        q0, q1 = donor_queries(q, identity_params())
        np.testing.assert_allclose(np.array(q0), np.array(q), atol=5e-3)
        np.testing.assert_allclose(np.array(q1), np.array(q), atol=5e-3)

    def test_rope_rotation_semantics(self):
        p = identity_params()
        p.rope_a = mx.zeros((2, 2, 32))
        p.rope_b = mx.ones((2, 2, 32))
        q = mx.zeros((1, H, D))
        q = q.at[..., 0].add(1.0)
        q = q.at[..., 32].add(1.0)
        q0, _ = donor_queries(q, p)
        out = np.array(q0)[0, 0]
        np.testing.assert_allclose(out[0], 1.0, atol=1e-6)
        np.testing.assert_allclose(out[1:32], 0.0, atol=1e-6)
        np.testing.assert_allclose(out[32], -1.0, atol=1e-6)
        np.testing.assert_allclose(out[33:64], 0.0, atol=1e-6)

    def test_nope_cross_head_mixing_uses_input_group(self):
        p = identity_params()
        w = np.tile(np.eye(192, dtype=np.float32), (2, 2))
        w[0, 192 + 5] += 2.0
        p.mk_nope = mx.array(w)
        q = mx.zeros((1, H, D))
        q = q.at[0, 9, 64 + 5].add(1.0)
        q0, _ = donor_queries(q, p)
        out = np.array(q0)[0, 9]
        np.testing.assert_allclose(out[64 + 5], 1.0, atol=1e-6)
        np.testing.assert_allclose(out[64 + 0], 2.0, atol=1e-6)

    def test_matches_independent_reference(self):
        p = random_params(7)
        q = mx.array(
            np.random.default_rng(3).standard_normal((7, H, D)).astype(np.float32)
        )
        got0, got1 = donor_queries(q, p)
        ref0, ref1 = donor_queries_ref(np.array(q), p)
        np.testing.assert_allclose(np.array(got0), ref0, atol=2e-2, rtol=1e-2)
        np.testing.assert_allclose(np.array(got1), ref1, atol=2e-2, rtol=1e-2)

    def test_batched_shape_preserved(self):
        p = identity_params()
        q = mx.random.normal((2, 3, H, D))
        q0, q1 = donor_queries(q, p)
        assert q0.shape == (2, 3, H, D)
        np.testing.assert_allclose(np.array(q0), np.array(q), atol=5e-3)


class TestCombine:
    def test_identity_moves_donor_mass(self):
        p = identity_params()
        acc0 = mx.random.normal((4, H, D))
        acc1 = mx.random.normal((4, H, D))
        out_own = mx.random.normal((4, H, D))
        qn = mx.random.normal((4, H, NOPE))
        comb = combine_donor_out(acc0, acc1, out_own, qn, p)
        ref = np.array(out_own)
        a0, a1 = np.array(acc0), np.array(acc1)
        for h in range(H):
            i = h // 8
            ref[:, h] += (a0 if i == 0 else a1)[:, h]
        np.testing.assert_allclose(np.array(comb), ref, atol=5e-3)

    def test_matches_independent_reference(self):
        p = random_params(11)
        r = np.random.default_rng(5)
        acc0 = mx.array(r.standard_normal((6, H, D)).astype(np.float32))
        acc1 = mx.array(r.standard_normal((6, H, D)).astype(np.float32))
        out_own = mx.array(r.standard_normal((6, H, D)).astype(np.float32))
        qn = mx.array(r.standard_normal((6, H, NOPE)).astype(np.float32))
        comb = combine_donor_out(acc0, acc1, out_own, qn, p)
        ref = combine_ref(
            np.array(acc0), np.array(acc1), np.array(out_own), np.array(qn), p
        )
        np.testing.assert_allclose(np.array(comb), ref, atol=2e-2, rtol=1e-2)


class TestLoadBlendParams:
    @pytest.fixture
    def alphas_file(self, tmp_path):
        import json

        import numpy as onp
        from safetensors.numpy import save_file

        data = {
            "blend_params.mk_nope_hi": onp.zeros((3, 384, 384), onp.float32),
            "blend_params.mk_rope_a_hi": onp.zeros((3, 2, 2, 32), onp.float32),
            "blend_params.mk_rope_b_hi": onp.zeros((3, 2, 2, 32), onp.float32),
            "blend_params.mv_hi": onp.zeros((3, 512, 512), onp.float32),
            "blend_params.dynq_w1": onp.zeros((3, 16, 192, 128), onp.float32),
            "blend_params.dynq_w2": onp.zeros((3, 16, 128, 384), onp.float32),
            "blend_params.dynq_w3": onp.zeros((3, 16, 192, 128), onp.float32),
            "blend_params.dyno_w1": onp.zeros((3, 16, 512, 128), onp.float32),
            "blend_params.dyno_w2": onp.zeros((3, 16, 128, 256), onp.float32),
            "blend_params.dyno_wq": onp.zeros((3, 16, 192, 128), onp.float32),
        }
        for k in ("blend_params.alpha_idx_logits", "blend_params.alpha_k_logits"):
            data[k] = onp.zeros((3, 1), onp.float32)
        data["blend_params.alpha_v_logits"] = onp.zeros((3, 2), onp.float32)
        path = tmp_path / "alphas.safetensors"
        save_file(data, str(path))
        (tmp_path / "cfg.json").write_text(json.dumps({"consumers": [3, 7, 11]}))
        return path

    def test_row_index_follows_sorted_consumers(self, alphas_file):
        import numpy as onp
        from safetensors.numpy import save_file

        data = {
            "blend_params.mk_nope_hi": onp.tile(
                onp.arange(3, dtype=onp.float32).reshape(3, 1, 1), (1, 384, 384)
            ),
            "blend_params.mk_rope_a_hi": onp.zeros((3, 2, 2, 32), onp.float32),
            "blend_params.mk_rope_b_hi": onp.zeros((3, 2, 2, 32), onp.float32),
            "blend_params.mv_hi": onp.zeros((3, 512, 512), onp.float32),
            "blend_params.dynq_w1": onp.zeros((3, 16, 192, 128), onp.float32),
            "blend_params.dynq_w2": onp.zeros((3, 16, 128, 384), onp.float32),
            "blend_params.dynq_w3": onp.zeros((3, 16, 192, 128), onp.float32),
            "blend_params.dyno_w1": onp.zeros((3, 16, 512, 128), onp.float32),
            "blend_params.dyno_w2": onp.zeros((3, 16, 128, 256), onp.float32),
            "blend_params.dyno_wq": onp.zeros((3, 16, 192, 128), onp.float32),
        }
        save_file(data, str(alphas_file))
        params = load_blend_params(alphas_file, [11, 3, 7])
        assert set(params.keys()) == {3, 7, 11}
        assert float(np.array(params[3].mk_nope[0, 0])) == 0.0
        assert float(np.array(params[7].mk_nope[0, 0])) == 1.0
        assert float(np.array(params[11].mk_nope[0, 0])) == 2.0

    def test_count_mismatch_raises(self, alphas_file):
        with pytest.raises(ValueError, match="consumer"):
            load_blend_params(alphas_file, [3, 7])
