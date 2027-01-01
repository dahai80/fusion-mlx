import logging

import mlx.core as mx

from .lastkv_blend import combine_donor_out

logger = logging.getLogger(__name__)

NEG_INF = -1e30


def zone_masks(q_pos: mx.array, kv_pos: mx.array, chunk: int, sink: int):
    own_cut = mx.maximum(q_pos - chunk + 1, 0)
    qg = q_pos[:, None]
    kg = kv_pos[None, :]
    causal = kg <= qg
    own = causal & ((kg >= own_cut[:, None]) | (kg < sink))
    donor = causal & (kg >= sink) & (kg <= (q_pos - chunk)[:, None])
    return own, donor


def _expand_kv_heads(x: mx.array, heads: int) -> mx.array:
    return mx.repeat(x, heads // x.shape[-2], axis=1)


def joint_two_zone_attention(
    q: mx.array,
    k_own: mx.array,
    v_own: mx.array,
    q_hi0: mx.array,
    q_hi1: mx.array,
    k_don: mx.array,
    v_don: mx.array,
    own_mask,
    donor_mask,
    params,
    scale: float,
) -> mx.array:
    in_shape = q.shape
    flat = q.reshape((-1,) + in_shape[-2:])
    n, h, d = flat.shape
    hkv = k_own.shape[-2]
    k_own_f = k_own.reshape(-1, hkv, d)
    v_own_f = v_own.reshape(-1, hkv, d)
    k_don_f = k_don.reshape(-1, hkv, d)
    v_don_f = v_don.reshape(-1, hkv, d)
    hi0 = q_hi0.reshape((-1,) + in_shape[-2:]).astype(mx.float32)
    hi1 = q_hi1.reshape((-1,) + in_shape[-2:]).astype(mx.float32)
    q32 = flat.astype(mx.float32)
    tk = k_own_f.shape[0]
    td = k_don_f.shape[0]
    own_m = mx.array(own_mask).reshape(n, -1)[:, :tk]
    don_m = mx.array(donor_mask).reshape(n, -1)[:, tk:]
    ko = _expand_kv_heads(k_own_f, h)
    vo = _expand_kv_heads(v_own_f, h)
    s_own = mx.einsum("thd,khd->thk", q32, ko) * scale
    s_own = mx.where(own_m[:, None, :], s_own, NEG_INF)
    k0e = _expand_kv_heads(k_don_f[:, 0:1], h)
    k1e = _expand_kv_heads(k_don_f[:, 1:2], h)
    s_don = (
        mx.einsum("thd,khd->thk", hi0, k0e) + mx.einsum("thd,khd->thk", hi1, k1e)
    ) * scale
    s_don = mx.where(don_m[:, None, :], s_don, NEG_INF)
    if td == 0:
        m = mx.max(s_own, -1, keepdims=True)
    else:
        m = mx.maximum(
            mx.max(s_own, -1, keepdims=True), mx.max(s_don, -1, keepdims=True)
        )
    m = mx.where(mx.isfinite(m), m, 0.0)
    p_own = mx.exp(s_own - m)
    p_don = mx.exp(s_don - m)
    denom = p_own.sum(-1, keepdims=True) + p_don.sum(-1, keepdims=True)
    out_own = mx.einsum("thk,khd->thd", p_own, vo) / denom
    v0e = _expand_kv_heads(v_don_f[:, 0:1], h)
    v1e = _expand_kv_heads(v_don_f[:, 1:2], h)
    acc0 = mx.einsum("thk,khd->thd", p_don, v0e) / denom
    acc1 = mx.einsum("thk,khd->thd", p_don, v1e) / denom
    qn = q32[..., 64:]
    comb = combine_donor_out(acc0, acc1, out_own, qn, params)
    return comb.astype(q.dtype).reshape(in_shape)
