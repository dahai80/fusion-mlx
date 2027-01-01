# SPDX-License-Identifier: Apache-2.0
# Two-zone attention: dense scores over selected blocks, chunked online
# softmax accumulation over the complement. Neither zone materializes a
# full (T_q x T_k) score matrix; the per-chunk peak is T_q x chunk.

from __future__ import annotations

import logging

import mlx.core as mx

logger = logging.getLogger(__name__)

DEFAULT_CHUNK = 128


def _complement_ranges(selected: list[tuple[int, int]], t_k: int):
    ranges = []
    pos = 0
    for start, end in sorted(selected):
        if start > pos:
            ranges.append((pos, start))
        pos = max(pos, end)
    if pos < t_k:
        ranges.append((pos, t_k))
    return ranges


def _new_stats(t_q: int, kv_heads: int, groups: int, head_dim: int):
    shape = (1, kv_heads, groups, t_q, 1)
    m = mx.full(shape, -mx.inf, dtype=mx.float32)
    l = mx.zeros(shape, dtype=mx.float32)
    acc = mx.zeros((1, kv_heads, groups, t_q, head_dim), dtype=mx.float32)
    return m, l, acc


def _fold(m, l, acc, scores, v, valid):
    # scores: (1, KV, G, T, c); v: (1, KV, c, d); valid broadcasts over KV, G.
    masked = mx.where(valid[None, None, None], scores, -mx.inf)
    m_c = masked.max(axis=-1, keepdims=True)
    m_new = mx.maximum(m, m_c)
    finite = mx.isfinite(m_new)
    alpha = mx.exp(m - m_new)
    alpha = mx.where(finite, alpha, 0.0)
    p = mx.exp(masked - m_new)
    p = mx.where(finite, p, 0.0)
    l_new = l * alpha + p.sum(axis=-1, keepdims=True)
    acc_new = acc * alpha + mx.matmul(p, v[:, :, None, :, :])
    return m_new, l_new, acc_new


def _causal_valid(t_q: int, start: int, end: int, t_k: int) -> mx.array:
    q_pos = mx.arange(t_q)[:, None]
    k_pos = mx.arange(start, end)[None, :]
    valid = k_pos < t_k
    return valid & (k_pos <= q_pos)


def _plain_valid(t_q: int, start: int, end: int, t_k: int) -> mx.array:
    q_pos = mx.zeros((t_q, 1))
    k_pos = mx.arange(start, end)[None, :]
    return k_pos < t_k


def _zone_a_stats(q, k, v, selected, scale, causal, t_k, t_q):
    if not selected:
        return None
    kv_heads, groups = k.shape[1], q.shape[1] // k.shape[1]
    k_sel = mx.concatenate([k[:, :, s:e, :] for s, e in selected], axis=2)
    v_sel = mx.concatenate([v[:, :, s:e, :] for s, e in selected], axis=2)
    pos = mx.concatenate([mx.arange(s, e) for s, e in selected])
    qg = q.reshape(1, kv_heads, groups, t_q, -1)
    scores = mx.matmul(qg, k_sel[:, :, None, :, :].swapaxes(-2, -1)) * scale
    valid = (
        (pos[None, :] <= mx.arange(t_q)[:, None])
        if causal
        else (mx.zeros((t_q, 1), dtype=mx.bool_) | (pos[None, :] < t_k))
    )
    return _fold(*_new_stats(t_q, kv_heads, groups, k.shape[-1]), scores, v_sel, valid)


def two_zone_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    selected: list[tuple[int, int]],
    *,
    scale: float | None = None,
    causal: bool = True,
    chunk: int = DEFAULT_CHUNK,
    keys: int | None = None,
) -> tuple[mx.array, mx.array]:
    # q: (1, H, T_q, D); k, v: (1, KV, T_k, D). selected holds disjoint
    # [start, end) key ranges for zone A; everything else is zone B.
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("two_zone_attention expects 4D q/k/v")
    kv_heads = k.shape[1]
    if q.shape[1] % kv_heads:
        raise ValueError("Q heads must be a multiple of KV heads")
    scale = scale if scale is not None else q.shape[-1] ** -0.5
    t_q = q.shape[2]
    t_k = keys if keys is not None else k.shape[2]

    groups = q.shape[1] // kv_heads
    head_dim = q.shape[-1]
    stats = _zone_a_stats(q, k, v, selected, scale, causal, t_k, t_q)
    m, l, acc = (
        stats if stats is not None else _new_stats(t_q, kv_heads, groups, head_dim)
    )
    qg = q.reshape(1, kv_heads, groups, t_q, head_dim)
    for start, end in _complement_ranges(selected, t_k):
        if causal and start >= t_q:
            break
        for c_start in range(start, end, chunk):
            c_end = min(c_start + chunk, end)
            k_c = k[:, :, c_start:c_end, :]
            v_c = v[:, :, c_start:c_end, :]
            scores = mx.matmul(qg, k_c[:, :, None, :, :].swapaxes(-2, -1)) * scale
            valid = (
                _causal_valid(t_q, c_start, c_end, t_k)
                if causal
                else (_plain_valid(t_q, c_start, c_end, t_k))
            )
            m, l, acc = _fold(m, l, acc, scores, v_c, valid)

    has_rows = l > 0
    out = mx.where(has_rows, acc / mx.maximum(l, 1e-38), 0.0)
    lse = m + mx.log(mx.maximum(l, 1e-38))
    lse = mx.where(has_rows, lse, -mx.inf)
    out = out.reshape(1, kv_heads * groups, t_q, head_dim)
    return out, lse.reshape(1, kv_heads * groups, t_q)
