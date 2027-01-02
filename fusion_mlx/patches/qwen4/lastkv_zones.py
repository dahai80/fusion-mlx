import logging

import mlx.core as mx

from .lastkv_blend import combine_donor_out, donor_queries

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


def routed_attention(
    q: mx.array,
    own_k: mx.array,
    own_v: mx.array,
    don_k: mx.array,
    don_v: mx.array,
    tok: mx.array,
    valid: mx.array,
    q_pos: mx.array,
    params,
    chunk: int,
    sink: int,
    donor_avail: int | None = None,
    scale: float | None = None,
) -> mx.array:
    logger.debug(
        "routed_attention: q=%s tok=%s own=%s don=%s donor_avail=%s",
        q.shape,
        tok.shape,
        own_k.shape,
        don_k.shape,
        donor_avail,
    )
    n = q.shape[0] * q.shape[1]
    d = q.shape[-1]
    t_own = own_k.shape[0]
    t_don = don_k.shape[0]
    if donor_avail is None:
        donor_avail = t_don
    tok_f = tok.reshape(n, -1)
    valid_f = mx.array(valid).reshape(n, -1).astype(mx.bool_)
    # Scatter only True entries. Invalid selections share clamped indices, so
    # scattering their False would race with a genuine True at the same column
    # and nondeterministically drop a selected key from the softmax. Unused
    # entries are routed to a dump column instead of writing False.
    dump = t_own + t_don
    own_idx = mx.where(valid_f & (tok_f < t_own), tok_f, dump)
    sel = mx.zeros((n, dump + 1), dtype=mx.bool_)
    sel = mx.put_along_axis(sel, own_idx, mx.ones_like(own_idx), axis=1)
    if t_don > 0:
        # Donor pool only holds rows below t_don; selections beyond it are
        # handled by the own-pool spill path, never by a clamped index.
        valid_d = valid_f & (tok_f < t_don)
        don_idx = mx.where(valid_d, tok_f + t_own, dump)
        sel = mx.put_along_axis(sel, don_idx, mx.ones_like(don_idx), axis=1)
    sel = sel[:, :dump]
    sel_own = sel[:, :t_own]
    sel_don = sel[:, t_own:]
    pos_own = mx.arange(t_own)
    pos_don = mx.arange(t_don)
    own_zo, don_zo = zone_masks(q_pos.reshape(-1), pos_own, chunk, sink)
    own_zd, don_zd = zone_masks(q_pos.reshape(-1), pos_don, chunk, sink)
    spill = sel_own & don_zo & (pos_own >= donor_avail)[None, :]
    own_m = sel_own & own_zo | spill
    don_m = sel_don & don_zd & (pos_don < donor_avail)[None, :]
    mask = mx.concatenate([own_m, don_m], axis=1)
    q_hi0, q_hi1 = donor_queries(q.reshape(n, *q.shape[-2:]), params)
    if scale is None:
        scale = d**-0.5
    return joint_two_zone_attention(
        q,
        own_k,
        own_v,
        q_hi0,
        q_hi1,
        don_k,
        don_v,
        mask,
        mask,
        params,
        scale,
    )
