# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx

from ... import expert_footprint
from ...patches.inkling2.omlx_impl.dspark import (
    Inkling2DSparkModel,
    load_inkling2_dspark_model,
)
from ...patches.inkling2.omlx_impl.qwen35_verify_qmm import set_verify_qmm_armed

logger = logging.getLogger(__name__)

_KEPT_MAX_ENTRIES = 16
_KEPT_QUANT_GROUP_SIZE = 64
_KEPT_QUANT_BITS = 8


@dataclass
class _RowContext:
    pending: list[mx.array] = field(default_factory=list)
    pending_raw: deque[tuple[mx.array, ...]] = field(default_factory=deque)
    pending_len: int = 0
    fed: int = 0
    restored: mx.array | None = None
    history: list[mx.array] = field(default_factory=list)
    history_len: int = 0
    end: int | None = None
    keys: list[mx.array] | None = None
    values: list[mx.array] | None = None
    pos: mx.array | None = None


@dataclass
class _KeptContext:
    tokens: list[int]
    context: mx.array | tuple[mx.array, mx.array, mx.array]
    end: int
    dtype: mx.Dtype


@dataclass
class _Cohort:
    uids: tuple[Any, ...]
    keys: list[mx.array]
    values: list[mx.array]
    pos: mx.array


@dataclass
class _Predraft:
    uids: tuple[Any, ...]
    keys: list[mx.array]
    values: list[mx.array]
    pos: mx.array
    bases: list[int]
    unfed: list[int]
    proposals: list[tuple[list[mx.array], list[mx.array]]]
    contexts: list[mx.array]


class _AdaptiveDepthController:
    def __init__(self, max_depth: int, *, fixed: bool = False):
        self.max_depth = max(1, int(max_depth))
        self.fixed = bool(fixed)
        self.cur = self.max_depth
        self._ema = [0.75] * self.max_depth
        self._costs: dict[int, deque[float]] = {}
        self._cycles = 0

    def observe(self, depth: int, accepted: int, cycle_ms: float | None = None) -> None:
        self._cycles += 1
        d = max(1, min(self.max_depth, int(depth)))
        for pos in range(d):
            hit = 1.0 if accepted > pos else 0.0
            self._ema[pos] = 0.88 * self._ema[pos] + 0.12 * hit
        if cycle_ms is not None and cycle_ms > 0.0:
            self._costs.setdefault(d, deque(maxlen=12)).append(float(cycle_ms))
        if self.fixed or self._cycles < 4:
            return
        # Pick the depth maximizing expected tokens per verify cost.
        # Approximate relative verify cost scaling across rows 2..8.
        base_cost = 1.0
        best_d = self.cur
        best_score = -1.0
        for cand in range(1, self.max_depth + 1):
            exp_tok = 1.0
            reach = 1.0
            for j in range(cand):
                reach *= self._ema[j]
                exp_tok += reach
            costs = self._costs.get(cand)
            if costs:
                cost = sum(costs) / len(costs)
            else:
                cost = self._fallback_cost(cand, base_cost)
            score = exp_tok / max(1e-6, cost)
            if score > best_score:
                best_score = score
                best_d = cand
        self.cur = best_d

    def _fallback_cost(self, cand: int, base_cost: float) -> float:
        # Issue #2117: token-count fallback curves (linear row tax or linear
        # anchor scaling) mis-price MoE verify cost, which scales with
        # distinct activated experts and saturates with depth. With the
        # policy gate on and a footprint hint available, use the saturation
        # shape instead; otherwise keep the historical linear behavior.
        anchor = self._costs.get(self.max_depth)
        if expert_footprint.policy_enabled():
            hint = expert_footprint.get_expert_footprint().policy_hint()
            if hint:
                if anchor:
                    ref = self.max_depth
                    ref_cost = sum(anchor) / len(anchor)
                else:
                    ref = 1
                    ref_cost = base_cost
                ratio = expert_footprint.expert_relative_cost(hint, cand, ref)
                if ratio is not None:
                    return ref_cost * ratio
        if anchor:
            anchor_ms = sum(anchor) / len(anchor)
            return anchor_ms * (0.62 + 0.38 * (cand / self.max_depth))
        return base_cost * (1.0 + 0.12 * cand)


def _pad_ring(array: mx.array, capacity: int, axis: int, fill: int = 0) -> mx.array:
    have = int(array.shape[axis])
    if have >= capacity:
        return array
    pad_shape = list(array.shape)
    pad_shape[axis] = capacity - have
    pad = mx.full(pad_shape, fill, dtype=array.dtype)
    return mx.concatenate([array, pad], axis=axis)


def _write_ring_rows(
    ring: mx.array,
    batch_idx: Sequence[int],
    values: mx.array,
    bases: Sequence[int],
    lengths: Sequence[int],
    capacity: int,
) -> None:
    """Write per-row context blocks into a ring buffer at ``(base + j) % capacity``.

    Uses basic slicing only. An advanced-index target like
    ``ring[idx, :, slots, :]`` reports the advanced dim first, and mlx
    0.33.0 tightened __setitem__ to reject the previously accepted
    (heads, n, dim) RHS, so the write must not go through array indexing.
    Later tokens overwrite earlier ones at the same slot (multi-wrap).
    """
    for idx, base, n in zip(batch_idx, bases, lengths):
        n = int(n)
        if n <= 0:
            continue
        row = values[idx]
        pos_i = int(base) % capacity
        written = 0
        while written < n:
            take = min(n - written, capacity - pos_i)
            if take <= 0:
                raise ValueError(
                    f"ring write stalled: slot {pos_i} capacity {capacity} written {written}/{n}"
                )
            ring[idx, :, pos_i : pos_i + take, :] = row[:, written : written + take, :]
            written += take
            pos_i = 0


def _concat_captured(captured: Sequence[mx.array]) -> mx.array:
    if len(captured) == 1:
        return captured[0]
    return mx.concatenate(list(captured), axis=-1)


class Inkling2BlockDrafter:
    def __init__(
        self,
        model: Inkling2DSparkModel,
        *,
        source_path: str = "",
        depth: int | None = None,
        fixed: bool | None = None,
    ):
        self.model = model
        self.config = model.config
        self.source_path = source_path
        self.block_size = int(self.config.block_size)
        self.max_depth = max(1, self.block_size - 1)
        self.depth = (
            max(1, min(self.max_depth, int(depth))) if depth else self.max_depth
        )
        if fixed is None:
            adaptive_env = os.environ.get("FUSION_INKLING2_ADAPTIVE_DEPTH", "").strip()
            fixed = adaptive_env not in ("1", "true", "yes")
        self.fixed = bool(fixed)
        self.adaptive = not self.fixed
        self.target_layer_ids = [int(i) for i in self.config.target_layer_ids]
        self.window = max(1, int(self.config.sliding_window) - 1)
        self.ring_slots = self.window
        self.capacity = ((self.ring_slots + 127) // 128) * 128
        self.context_copy = True

        self._rows: dict[Any, _RowContext] = {}
        self._cohort: _Cohort | None = None
        self._predraft: _Predraft | None = None
        self._scope_uids: tuple[Any, ...] | None = None

        self._request_seeds: dict[str, list[mx.array]] = {}
        self._request_starts: dict[str, int] = {}
        self._request_restored: dict[str, tuple[mx.array, int]] = {}
        self._request_uids: dict[str, Any] = {}
        self._uid_requests: dict[Any, str] = {}
        self._released: dict[Any, tuple[list[mx.array], int | None]] = {}
        self._kept: OrderedDict[str, _KeptContext] = OrderedDict()

    @property
    def scope_uids(self) -> tuple[Any, ...] | None:
        return self._scope_uids

    @contextmanager
    def decode_scope(self, uids: Iterable[Any]):
        prev = self._scope_uids
        self._scope_uids = tuple(uids) if uids is not None else None
        try:
            yield
        finally:
            self._scope_uids = prev

    def make_depth_controller(self) -> _AdaptiveDepthController:
        return _AdaptiveDepthController(self.depth, fixed=self.fixed)

    def _row(self, uid: Any) -> _RowContext:
        row = self._rows.get(uid)
        if row is None:
            row = _RowContext()
            self._rows[uid] = row
        return row

    @staticmethod
    def _queue(row: _RowContext, context: mx.array) -> None:
        n = int(context.shape[1])
        if n <= 0:
            return
        row.pending.append(context)
        row.pending_len += n

    @staticmethod
    def _flush_raw_pending(row: _RowContext) -> None:
        if not row.pending_raw:
            return
        raw_items = list(row.pending_raw)
        row.pending_raw.clear()
        if len(raw_items) == 1:
            row.pending.append(_concat_captured(raw_items[0]))
            return
        n_taps = len(raw_items[0])
        merged_taps = [
            mx.concatenate([item[t] for item in raw_items], axis=1)
            for t in range(n_taps)
        ]
        row.pending.append(_concat_captured(merged_taps))

    @staticmethod
    def _take_pending(row: _RowContext) -> list[mx.array]:
        Inkling2BlockDrafter._flush_raw_pending(row)
        pending = row.pending
        row.pending = []
        row.pending_len = 0
        return pending

    def _bound_pending(self, row: _RowContext) -> None:
        drop = row.pending_len - self.ring_slots
        if drop <= 0:
            return
        row.fed += drop
        row.pending_len -= drop
        while drop > 0 and row.pending:
            head = row.pending[0]
            hlen = int(head.shape[1])
            if hlen <= drop:
                drop -= hlen
                row.pending.pop(0)
            else:
                row.pending[0] = head[:, drop:]
                drop = 0
        while drop > 0 and row.pending_raw:
            head_t = row.pending_raw[0]
            hlen = int(head_t[0].shape[1])
            if hlen <= drop:
                drop -= hlen
                row.pending_raw.popleft()
            else:
                row.pending_raw[0] = tuple(layer[:, drop:] for layer in head_t)
                drop = 0

    def _remember(self, row: _RowContext, context: mx.array) -> None:
        n = int(context.shape[1])
        if n <= 0:
            return
        row.history.append(context)
        row.history_len += n
        if row.end is not None:
            row.end += n
        excess = row.history_len - self.ring_slots
        while excess > 0 and row.history:
            head = row.history[0]
            hlen = int(head.shape[1])
            if hlen <= excess:
                excess -= hlen
                row.history_len -= hlen
                row.history.pop(0)
            else:
                row.history[0] = head[:, excess:]
                row.history_len -= excess
                excess = 0

    def seed(self, uid: Any, captured: Sequence[mx.array]) -> None:
        if not captured:
            return
        row = self._row(uid)
        self._flush_raw_pending(row)
        self._queue(row, _concat_captured(captured))
        self._bound_pending(row)

    def observe(self, uids: Iterable[Any], captured: Sequence[mx.array] | None) -> None:
        if not captured:
            return
        uid_list = list(uids)
        if len(uid_list) == 1:
            row = self._row(uid_list[0])
            row.pending_raw.append(tuple(captured))
            row.pending_len += int(captured[0].shape[1])
            self._bound_pending(row)
            return
        # Multi-row decode: defer concatenation until (and unless) this row
        # later transitions back to singleton MTP, avoiding per-step Metal
        # concat overhead during pure continuous batching.
        for index, uid in enumerate(uid_list):
            row = self._row(uid)
            row.pending_raw.append(
                tuple(layer[index : index + 1] for layer in captured)
            )
            row.pending_len += int(captured[0].shape[1])
            self._bound_pending(row)

    def seed_request(
        self,
        request_id: str,
        captured: Sequence[mx.array],
        position: int | None = None,
    ) -> None:
        if not captured:
            return
        self._request_seeds.setdefault(request_id, []).append(
            _concat_captured(captured)
        )
        if position is not None:
            self._request_starts.setdefault(request_id, int(position))

    def prepare_request(
        self, request_id: str, prompt_tokens: Sequence[int], cached: int
    ) -> int:
        cached = int(cached)
        if cached <= 0 or request_id in self._request_starts:
            return 0
        self._request_starts[request_id] = cached
        prefix = list(prompt_tokens[:cached])
        for key in reversed(self._kept):
            kept = self._kept[key]
            ctx_len = (
                int(kept.context[0].shape[1])
                if isinstance(kept.context, tuple)
                else int(kept.context.shape[1])
            )
            start = kept.end - ctx_len
            if not (start < cached <= kept.end) or kept.tokens[:cached] != prefix:
                continue
            take = min(self.ring_slots, cached - start)
            offset = cached - start
            if isinstance(kept.context, tuple):
                w, s, b = kept.context
                sl = slice(offset - take, offset)
                restored_ctx = mx.dequantize(
                    w[:, sl],
                    s[:, sl],
                    b[:, sl],
                    group_size=_KEPT_QUANT_GROUP_SIZE,
                    bits=_KEPT_QUANT_BITS,
                    dtype=kept.dtype,
                )
            else:
                restored_ctx = kept.context[:, offset - take : offset]
            self._request_restored[request_id] = (restored_ctx, cached - take)
            self._kept.move_to_end(key)
            return take
        return 0

    def bind_uid(self, request_id: str, uid: Any) -> None:
        self._request_uids[request_id] = uid
        self._uid_requests[uid] = request_id
        restored = self._request_restored.pop(request_id, None)
        start = self._request_starts.pop(request_id, None)
        seeds = self._request_seeds.pop(request_id, None)
        if restored is None and not seeds and start is None:
            return
        row = self._row(uid)
        if restored is not None:
            row.restored, start = restored
            row.end = start + int(row.restored.shape[1])
            row.fed = start
        else:
            row.end = start
            if start:
                row.fed = start
        for seg in seeds or ():
            self._queue(row, seg)
        self._bound_pending(row)

    def release_request(
        self, request_id: str, tokens: Sequence[int] | None = None
    ) -> None:
        self._request_seeds.pop(request_id, None)
        self._request_starts.pop(request_id, None)
        self._request_restored.pop(request_id, None)
        uid = self._request_uids.pop(request_id, None)
        if uid is None:
            return
        self._uid_requests.pop(uid, None)
        released = self._released.pop(uid, None)
        if tokens is None:
            return
        row = self._rows.get(uid)
        if row is not None and row.history:
            released = (list(row.history), row.end)
        if released is None:
            return
        history, end = released
        if not history or end is None or end > len(tokens):
            return
        context = history[0] if len(history) == 1 else mx.concatenate(history, axis=1)
        if int(context.shape[1]) > self.ring_slots:
            context = mx.contiguous(context[:, -self.ring_slots :])
        ctx_dtype = context.dtype
        if int(context.shape[-1]) % _KEPT_QUANT_GROUP_SIZE == 0:
            stored: mx.array | tuple[mx.array, mx.array, mx.array] = tuple(
                mx.quantize(
                    context,
                    group_size=_KEPT_QUANT_GROUP_SIZE,
                    bits=_KEPT_QUANT_BITS,
                )
            )
            mx.async_eval(*stored)
        else:
            stored = context
            mx.async_eval(stored)
        self._kept[request_id] = _KeptContext(
            tokens=list(tokens),
            context=stored,
            end=int(end),
            dtype=ctx_dtype,
        )
        self._kept.move_to_end(request_id)
        while len(self._kept) > _KEPT_MAX_ENTRIES:
            self._kept.popitem(last=False)

    def release(self, uids: Iterable[Any]) -> None:
        uid_list = list(uids)
        if not uid_list:
            return
        if self._predraft is not None and any(
            u in self._predraft.uids for u in uid_list
        ):
            self._predraft = None
        if self._cohort is not None and any(u in self._cohort.uids for u in uid_list):
            self._detach_cohort()
        self.model.markov_head.forget(uid_list)
        for uid in uid_list:
            row = self._rows.pop(uid, None)
            if row is not None and row.history and uid in self._uid_requests:
                self._released[uid] = (list(row.history), row.end)

    def clear(self) -> None:
        self._predraft = None
        self._cohort = None
        self._rows.clear()
        self._request_seeds.clear()
        self._request_starts.clear()
        self._request_restored.clear()
        self._request_uids.clear()
        self._uid_requests.clear()
        self._released.clear()
        self._kept.clear()
        if getattr(self.model, "markov_head", None) is not None:
            self.model.markov_head._f_rnn.clear()
            self.model.markov_head._hidden = None
            self.model.markov_head._rows_f = None
            self.model.markov_head._state = None

    def has_context(self, uid: Any) -> bool:
        row = self._rows.get(uid)
        if row is None:
            return False
        return bool(
            row.pending or row.pending_raw or row.restored is not None or row.fed > 0
        )

    def _detach_cohort(self) -> None:
        cohort = self._cohort
        if cohort is None:
            return
        self._cohort = None
        for idx, uid in enumerate(cohort.uids):
            row = self._rows.get(uid)
            if row is None:
                continue
            row.keys = [k[idx] for k in cohort.keys]
            row.values = [v[idx] for v in cohort.values]
            row.pos = cohort.pos[idx]

    def _assemble_cohort(
        self, uids: Sequence[Any], dtype: mx.Dtype, capacity: int
    ) -> _Cohort:
        uid_tuple = tuple(uids)
        if self._cohort is not None and self._cohort.uids == uid_tuple:
            if int(self._cohort.pos.shape[-1]) >= capacity:
                return self._cohort
            self._detach_cohort()
        elif self._cohort is not None:
            self._detach_cohort()

        rows = [self._row(u) for u in uid_tuple]
        n_layers = len(self.model.layers)
        attn0 = self.model.layers[0].self_attn
        n_kv = attn0.n_kv_heads
        hd = attn0.head_dim

        keys_by_layer: list[mx.array] = []
        values_by_layer: list[mx.array] = []
        for li in range(n_layers):
            k_rows, v_rows = [], []
            for row in rows:
                if row.keys is not None:
                    k_rows.append(_pad_ring(row.keys[li], capacity, axis=1))
                    v_rows.append(_pad_ring(row.values[li], capacity, axis=1))
                else:
                    k_rows.append(mx.zeros((n_kv, capacity, hd), dtype=dtype))
                    v_rows.append(mx.zeros((n_kv, capacity, hd), dtype=dtype))
            keys_by_layer.append(mx.stack(k_rows, axis=0))
            values_by_layer.append(mx.stack(v_rows, axis=0))

        empty_pos = mx.full((capacity,), -1, dtype=mx.int32)
        pos = mx.stack(
            [
                (
                    _pad_ring(row.pos, capacity, axis=-1, fill=-1)
                    if row.pos is not None
                    else empty_pos
                )
                for row in rows
            ],
            axis=0,
        )
        for row in rows:
            row.keys = None
            row.values = None
            row.pos = None
        self._cohort = _Cohort(
            uids=uid_tuple, keys=keys_by_layer, values=values_by_layer, pos=pos
        )
        return self._cohort

    def _draft_forward(
        self,
        rows: Sequence[tuple[Any, _RowContext, mx.array, mx.array, Any]],
        *,
        counts: Sequence[mx.array] | None = None,
        commit: bool = True,
        sample_fn=None,
    ) -> list[tuple[list[mx.array], list[mx.array]]]:
        model = self.model
        uids = [uid for uid, *_ in rows]
        slots = self.ring_slots
        capacity = self.capacity
        batch = len(rows)
        block = self.block_size
        dtype = getattr(model, "context_dtype", mx.bfloat16)

        segments: list[mx.array] = []
        restored_list: list[mx.array | None] = []
        lengths: list[int] = []
        bases: list[int] = []
        for _uid, row, context, _anchor, _sampler in rows:
            prior = row.restored if commit else None
            if commit:
                row.restored = None
            held = 0 if prior is None else int(prior.shape[1])
            ctx_len = int(context.shape[1])
            skip = max(0, held + ctx_len - slots)
            if skip >= held:
                prior = None
                context = context[:, skip - held :]
            elif skip > 0:
                prior = prior[:, skip:]
            segments.append(context)
            restored_list.append(prior)
            lengths.append(
                int(context.shape[1]) + (0 if prior is None else int(prior.shape[1]))
            )
            bases.append(row.fed + skip)

        width = max(1, max(lengths))
        parts = []
        for prior, seg in zip(restored_list, segments):
            part = seg
            if prior is not None:
                part = mx.concatenate([prior.astype(part.dtype), part], axis=1)
            plen = int(part.shape[1])
            if plen < width:
                pad = mx.zeros((1, width - plen, part.shape[2]), dtype=part.dtype)
                part = mx.concatenate([part, pad], axis=1)
            parts.append(part)
        h_ctx = mx.concatenate(parts, axis=0)

        anchors = mx.concatenate(
            [anchor.reshape(1) for _, _, _, anchor, _ in rows]
        ).astype(mx.int32)
        masks = mx.full(
            (batch, block - 1), int(self.config.mask_token_id), dtype=mx.int32
        )
        inputs = mx.concatenate([anchors[:, None], masks], axis=1)
        h = model._embed_input_tokens(inputs)
        fill = model.mask_embed.astype(h.dtype)
        h = mx.concatenate(
            [h[:, :1], mx.broadcast_to(fill, (batch, block - 1, h.shape[-1]))],
            axis=1,
        )

        cohort = self._assemble_cohort(uids, dtype, capacity)
        capacity = int(cohort.pos.shape[-1])
        base_arr = mx.array(bases, dtype=mx.int32)
        if counts is None:
            totals = mx.array([b + n for b, n in zip(bases, lengths)], dtype=mx.int32)
        else:
            totals = base_arr + mx.concatenate([c.reshape(1) for c in counts]).astype(
                mx.int32
            )
        query_offsets = totals
        write_slots = [
            mx.array([(b + j) % capacity for j in range(n)], dtype=mx.int32)
            for b, n in zip(bases, lengths)
        ]

        pos = mx.stop_gradient(cohort.pos)
        for idx, (b, n, slots_b) in enumerate(zip(bases, lengths, write_slots)):
            if n:
                pos[idx, slots_b] = mx.arange(b, b + n, dtype=mx.int32)

        ring_valid = (
            (pos >= 0) & (pos >= (totals - slots)[:, None]) & (pos < totals[:, None])
        )
        mask = mx.concatenate(
            [ring_valid, mx.ones((batch, block), dtype=mx.bool_)], axis=1
        )[:, None, None, :]

        new_keys: list[mx.array] = []
        new_values: list[mx.array] = []
        for li, layer in enumerate(model.layers):
            attn = layer.self_attn
            residual = h
            x = layer.input_layernorm(h)

            ctx_k, ctx_v = attn.project_context_kv(h_ctx)
            ctx_k = attn.k_norm_ctx(
                ctx_k.reshape(batch, width, attn.n_kv_heads, attn.head_dim)
            ).transpose(0, 2, 1, 3)
            ctx_v = ctx_v.reshape(
                batch, width, attn.n_kv_heads, attn.head_dim
            ).transpose(0, 2, 1, 3)
            ctx_k = model.rope(ctx_k, offset=base_arr)

            ring_k = mx.stop_gradient(cohort.keys[li])
            ring_v = mx.stop_gradient(cohort.values[li])
            _write_ring_rows(
                ring_k,
                range(batch),
                ctx_k,
                bases,
                lengths,
                capacity,
            )
            _write_ring_rows(
                ring_v,
                range(batch),
                ctx_v,
                bases,
                lengths,
                capacity,
            )
            new_keys.append(ring_k)
            new_values.append(ring_v)

            q = attn.q_norm(
                attn.q_proj(x).reshape(batch, block, attn.n_heads, attn.head_dim)
            ).transpose(0, 2, 1, 3)
            pk = attn.k_norm(
                attn.k_proj(x).reshape(batch, block, attn.n_kv_heads, attn.head_dim)
            ).transpose(0, 2, 1, 3)
            pv = (
                attn.v_proj(x)
                .reshape(batch, block, attn.n_kv_heads, attn.head_dim)
                .transpose(0, 2, 1, 3)
            )
            q = model.rope(q, offset=query_offsets)
            pk = model.rope(pk, offset=query_offsets)

            k_all = mx.concatenate([ring_k, pk], axis=2)
            v_all = mx.concatenate([ring_v, pv], axis=2)
            attended = mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=attn.scale, mask=mask
            )
            attended = attended.transpose(0, 2, 1, 3).reshape(batch, block, -1)
            h = residual + attn.o_proj(attended)
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        if commit:
            cohort.keys = new_keys
            cohort.values = new_values
            cohort.pos = pos
            for idx, ((_uid, row, *_), b, n) in enumerate(zip(rows, bases, lengths)):
                row.fed = b + n
                self._remember(row, h_ctx[idx : idx + 1, :n])

        draft_hidden = model.norm(h)[:, 1:]
        base_logits = model._logits(draft_hidden)
        samplers = [sampler for *_, sampler in rows]

        markov = model.markov_head
        newest, held = h_ctx, lengths
        if counts is not None:
            last = mx.concatenate([c.reshape(1) for c in counts]).astype(mx.int32) - 1
            newest = mx.take_along_axis(h_ctx, last[:, None, None], axis=1)
            held = [1] * batch
        markov.prepare_block(draft_hidden, newest, held, uids)

        prev = anchors.reshape(-1)
        step_tokens: list[mx.array] = []
        accepts: list[list[mx.array]] = [[] for _ in range(batch)]
        n_steps = int(base_logits.shape[1])
        for step in range(n_steps):
            step_logits = markov.apply_step_logits(base_logits[:, step], prev)
            if all(s is None for s in samplers):
                prev = mx.argmax(step_logits, axis=-1)
            else:
                lp = step_logits - mx.logsumexp(step_logits, axis=-1, keepdims=True)
                picks = []
                for idx, sampler in enumerate(samplers):
                    if sampler is None:
                        picks.append(mx.argmax(step_logits[idx : idx + 1], axis=-1))
                    else:
                        tok, accept_lp = sample_fn(sampler, lp[idx : idx + 1])
                        picks.append(tok.reshape(1))
                        accepts[idx].append(accept_lp.reshape(-1))
                prev = mx.concatenate(picks)
            step_tokens.append(prev)

        proposals = [
            ([tok[idx : idx + 1] for tok in step_tokens], accepts[idx])
            for idx in range(batch)
        ]

        if not commit:
            self._predraft = _Predraft(
                uids=tuple(uids),
                keys=new_keys,
                values=new_values,
                pos=pos,
                bases=bases,
                unfed=[],
                proposals=proposals,
                contexts=[h_ctx[i : i + 1, :n] for i, n in enumerate(lengths)],
            )
        return proposals

    def draft_one(
        self,
        uid: Any,
        captured: Sequence[mx.array] | None,
        anchor: mx.array,
        *,
        sampler=None,
        sample_fn=None,
        depth: int | None = None,
    ) -> tuple[mx.array, list[mx.array], float]:
        row = self._row(uid)
        self._flush_raw_pending(row)
        if captured:
            self._queue(row, _concat_captured(captured))
        if not row.pending:
            if row.restored is not None:
                context = mx.zeros(
                    (1, 0, int(row.restored.shape[2])), dtype=row.restored.dtype
                )
            else:
                raise RuntimeError(
                    f"Inkling2BlockDrafter has no context for uid={uid!r}"
                )
        else:
            pending = self._take_pending(row)
            context = (
                pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
            )
        t0 = time.perf_counter()
        set_verify_qmm_armed(True)
        try:
            proposals = self._draft_forward(
                [(uid, row, context, anchor.reshape(1).astype(mx.int32), sampler)],
                commit=True,
                sample_fn=sample_fn,
            )
        finally:
            set_verify_qmm_armed(False)
        tokens, accept_lps = proposals[0]
        use_depth = max(1, min(len(tokens), int(depth or self.depth)))
        drafts = mx.concatenate(tokens[:use_depth]).astype(mx.uint32)
        accept_slice = accept_lps[:use_depth]
        mx.async_eval(drafts, *accept_slice)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return drafts, accept_slice, elapsed_ms

    def predraft_one(
        self,
        uid: Any,
        captured: Sequence[mx.array],
        count_arr: mx.array,
        anchor_arr: mx.array,
        *,
        sampler=None,
        sample_fn=None,
        depth: int | None = None,
    ) -> bool:
        if not captured:
            return False
        row = self._row(uid)
        if row.restored is not None:
            return False
        self._flush_raw_pending(row)
        unfed = row.pending_len
        context = mx.concatenate([*row.pending, _concat_captured(captured)], axis=1)
        if int(context.shape[1]) > self.ring_slots:
            return False
        set_verify_qmm_armed(True)
        try:
            proposals = self._draft_forward(
                [(uid, row, context, anchor_arr.reshape(1).astype(mx.int32), sampler)],
                counts=[count_arr.reshape(1) + unfed],
                commit=False,
                sample_fn=sample_fn,
            )
        finally:
            set_verify_qmm_armed(False)
        if self._predraft is None:
            return False
        self._predraft.unfed = [unfed]
        tokens, accept_lps = proposals[0]
        use_depth = max(1, min(len(tokens), int(depth or self.depth)))
        to_eval = list(tokens[:use_depth]) + list(accept_lps[:use_depth])
        if to_eval:
            mx.async_eval(*to_eval)
        return True

    def adopt_predraft_one(
        self, uid: Any, count: int, *, depth: int | None = None
    ) -> tuple[mx.array, list[mx.array]]:
        pre = self._predraft
        self._predraft = None
        cohort = self._cohort
        if (
            pre is None
            or cohort is None
            or cohort.uids != pre.uids
            or pre.uids != (uid,)
        ):
            raise RuntimeError("Inkling2 predraft does not match drafting cohort")
        cohort.keys, cohort.values, cohort.pos = pre.keys, pre.values, pre.pos
        row = self._row(uid)
        row.fed = pre.bases[0] + pre.unfed[0] + int(count)
        self._take_pending(row)
        self._remember(row, pre.contexts[0][:, : pre.unfed[0] + int(count)])
        tokens, accept_lps = pre.proposals[0]
        use_depth = max(1, min(len(tokens), int(depth or self.depth)))
        drafts = mx.concatenate(tokens[:use_depth]).astype(mx.uint32)
        return drafts, accept_lps[:use_depth]

    def discard_predraft(self) -> None:
        self._predraft = None

    def warmup(self) -> None:
        try:
            uid = "__warmup__"
            h = self.config.hidden_size
            taps = len(self.target_layer_ids)
            dummy_cap = [mx.zeros((1, 2, h), dtype=mx.bfloat16) for _ in range(taps)]
            anchor = mx.array([1], dtype=mx.int32)
            drafts, _, _ = self.draft_one(uid, dummy_cap, anchor)
            mx.eval(drafts)
            self.release([uid])
            logger.info("Inkling2BlockDrafter warmed up (depth=%d)", self.depth)
        except Exception as exc:
            logger.warning("Inkling2BlockDrafter warmup skipped: %s", exc)


def load_inkling2_dspark_drafter(
    model_path: str | Path,
    target_model: Any,
    *,
    depth: int | None = None,
    fixed: bool | None = None,
) -> Inkling2BlockDrafter:
    draft_model = load_inkling2_dspark_model(model_path).bind(target_model)
    drafter = Inkling2BlockDrafter(
        draft_model,
        source_path=str(model_path),
        depth=depth,
        fixed=fixed,
    )
    logger.info(
        "Inkling2 DSpark block drafter loaded: path=%s block=%d depth=%d "
        "window=%d target_layers=%s",
        model_path,
        drafter.block_size,
        drafter.depth,
        drafter.window,
        drafter.target_layer_ids,
    )
    return drafter


def _default_max_batch_size() -> int:
    raw = os.environ.get("FUSION_INKLING2_MTP_MAX_BATCH", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    # Batch == 1 uses DSpark MTP (~50 tok/s); batch >= 2 dynamically switches
    # to pure continuous batching (~70-90 tok/s) with zero recompute.
    return 1


def attach_inkling2_drafter(
    model: Any,
    drafter: Inkling2BlockDrafter,
    *,
    max_batch_size: int | None = None,
) -> None:
    limit = (
        _default_max_batch_size()
        if max_batch_size is None
        else max(1, int(max_batch_size))
    )
    model._omlx_drafter = drafter
    model._fusion_mlx_mtp_decode_enabled = True
    model._fusion_mlx_mtp_chain = True
    model._fusion_mlx_mtp_depth = drafter.depth
    model._fusion_mlx_mtp_max_batch_size = limit
    logger.info(
        "Attached Inkling2 DSpark drafter to BatchGenerator path "
        "(depth=%d, max_batch_size=%d)",
        drafter.depth,
        limit,
    )


def detach_inkling2_drafter(model: Any) -> Inkling2BlockDrafter | None:
    if model is None:
        return None
    drafter = getattr(model, "_omlx_drafter", None)
    if drafter is None:
        return None
    try:
        drafter.clear()
    except Exception:
        logger.debug("Error clearing Inkling2BlockDrafter on detach", exc_info=True)
    model._omlx_drafter = None
    model._fusion_mlx_mtp_decode_enabled = False
    model._fusion_mlx_mtp_max_batch_size = None
    return drafter
