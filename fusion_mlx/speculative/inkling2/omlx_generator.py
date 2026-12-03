# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 DSpark speculative decode on the oMLX backend (#1782).

Same propose-verify contract as speculative.inkling2.generator, but the
target model is the row-exact oMLX port (patches.inkling2.omlx_impl) and
the drafter is its Inkling2DSparkModel. Differences from the vendored
generator:

1. Taps come from the model's native capture path: forward(...,
   capture_layer_ids=visit_ids, return_hidden=True) returns the visit
   taps plus the final-norm output; no layer patches are installed.
2. Cache is the model's own make_cache(); rejected verify rows roll back
   through the model's mtp_partial_rollback, which re-cuts the conv
   windows from the states the verify forward saved.
3. Verify logits come straight from the forward (softcap and vocab bias
   already applied by the model's logit tail).
"""

from __future__ import annotations

import logging
import time

import mlx.core as mx

from ...patches.inkling2.omlx_impl.dspark import mix_rmsnorm
from ...patches.inkling2.omlx_impl.qwen35_verify_qmm import set_verify_qmm_armed

logger = logging.getLogger(__name__)


def _mix_ctx(attn, rows):
    return mix_rmsnorm(rows, attn._alpha, attn._mix_weight, attn._eps).astype(
        rows.dtype
    )


class Inkling2OmlxGenerator:
    """Single-stream propose-verify generator for Inkling-2 + DSpark draft
    on the oMLX row-exact backend."""

    def __init__(self, target_model, tokenizer, draft_model):
        self.model = target_model
        self.tokenizer = tokenizer
        self.draft = draft_model
        self.softcap = float(target_model.args.text.final_logit_softcapping or 0)
        ids = [int(i) for i in draft_model.config.target_layer_ids]
        # The last target id is the final-norm capture; the rest are the
        # partial block sums entering their layer visits.
        self._capture_ids = ids[:-1]
        self.dtype = mx.float16
        self._caches = None
        self._taps = None
        self._ctx_k = None
        self._ctx_v = None
        self._pos0 = 0
        self.cycle_accepts: list[int] = []
        logger.info(
            "Inkling2OmlxGenerator ready: softcap=%s captures=%s block=%d",
            self.softcap,
            self._capture_ids,
            draft_model.config.block_size,
        )

    # ---------- target forward ----------

    def _target_forward(self, tokens, caches, row_exact: bool = False):
        # Verify rows must equal serial decode rows: the multi-row forward
        # runs one-row decode arithmetic per row only while row-exact is
        # armed; the plain prefill and single-token forwards stay unarmed.
        set_verify_qmm_armed(row_exact, row_exact=row_exact)
        try:
            out = self.model.forward(
                tokens,
                caches,
                capture_layer_ids=list(self._capture_ids),
                return_hidden=True,
            )
        finally:
            set_verify_qmm_armed(False)
        hidden = out.hidden_states
        return hidden[:-1], hidden[-1], out.logits

    # ---------- drafter context ----------

    def _build_kv(self, rows, offset):
        outs_k, outs_v = [], []
        for i, layer in enumerate(self.draft.layers):
            attn = layer.self_attn
            mixed = _mix_ctx(attn, rows)
            k = attn.k_proj_ctx(mixed).reshape(1, -1, attn.n_kv_heads, attn.head_dim)
            k = attn.k_norm_ctx(k)
            k = k.transpose(0, 2, 1, 3)
            k = self.draft.rope(k, offset=offset)
            v = attn.v_proj_ctx(mixed).reshape(1, -1, attn.n_kv_heads, attn.head_dim)
            v = v.transpose(0, 2, 1, 3)
            outs_k.append(k.astype(self.dtype))
            outs_v.append(v.astype(self.dtype))
        return outs_k, outs_v

    def _init_from_prefill(self, visit_taps, final_tap):
        draft = self.draft
        window = draft.config.sliding_window - 1
        row = mx.concatenate(visit_taps + [final_tap], axis=-1).astype(self.dtype)
        length = row.shape[1]
        if length > window:
            row = row[:, -window:]
            offset = length - window
        else:
            offset = 0
        self._taps = row
        self._pos0 = offset
        self._ctx_k, self._ctx_v = self._build_kv(row, offset)

    def _add_rows(self, visit_taps, final_tap, count):
        draft = self.draft
        window = draft.config.sliding_window - 1
        row = mx.concatenate([v[:, -count:] for v in visit_taps], axis=-1)
        row = mx.concatenate([row, final_tap[:, -count:]], axis=-1)
        row = row.astype(self.dtype)
        offset = self._pos0 + self._taps.shape[1]
        self._taps = mx.concatenate([self._taps, row], axis=1)
        ks, vs = self._build_kv(row, offset)
        self._ctx_k = [mx.concatenate([a, b], axis=2) for a, b in zip(self._ctx_k, ks)]
        self._ctx_v = [mx.concatenate([a, b], axis=2) for a, b in zip(self._ctx_v, vs)]
        if self._taps.shape[1] > window:
            self._taps = self._taps[:, -window:]
            self._ctx_k = [k[:, :, -window:] for k in self._ctx_k]
            self._ctx_v = [v[:, :, -window:] for v in self._ctx_v]
            self._pos0 = offset + count - window

    # ---------- draft block ----------

    def _block_hidden(self, anchor, rope_off):
        d = self.draft
        h_dim = d.config.hidden_size
        h = d._embed_fn(anchor.reshape(1, 1))
        mask_rows = mx.broadcast_to(
            d.mask_embed.reshape(1, 1, h_dim), (1, d.config.block_size - 1, h_dim)
        )
        h = mx.concatenate([h, mask_rows], axis=1).astype(mx.float32)
        for i, layer in enumerate(d.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(h).astype(mx.float16)
            q = attn.q_proj(x).reshape(
                1, d.config.block_size, attn.n_heads, attn.head_dim
            )
            q = attn.q_norm(q)
            q = q.transpose(0, 2, 1, 3)
            q = d.rope(q, offset=rope_off)
            pk = attn.k_proj(x).reshape(
                1, d.config.block_size, attn.n_kv_heads, attn.head_dim
            )
            pk = attn.k_norm(pk)
            pk = pk.transpose(0, 2, 1, 3)
            pk = d.rope(pk, offset=rope_off)
            pv = attn.v_proj(x).reshape(
                1, d.config.block_size, attn.n_kv_heads, attn.head_dim
            )
            pv = pv.transpose(0, 2, 1, 3)
            keys = mx.concatenate([self._ctx_k[i], pk], axis=2)
            vals = mx.concatenate([self._ctx_v[i], pv], axis=2)
            q = q.astype(mx.float16)
            mask = mx.ones((1, 1, d.config.block_size, keys.shape[2]), dtype=mx.float16)
            o = mx.fast.scaled_dot_product_attention(
                q, keys, vals, scale=attn.scale, mask=mask
            )
            o = attn.o_proj(o.transpose(0, 2, 1, 3).reshape(1, d.config.block_size, -1))
            h = h + o
            h = h + layer.mlp(layer.post_attention_layernorm(h).astype(mx.float16))
        return d.norm(h)[:, 1:].astype(mx.float16)

    def _draft_tokens(self, anchor):
        d = self.draft
        n = self._taps.shape[1]
        rope_off = self._pos0 + n
        # The block-sized draft projections take the batched verify qmm
        # kernels (sg8/mma routes), like the oMLX drafter does.
        set_verify_qmm_armed(True, row_exact=False)
        try:
            dh = self._block_hidden(anchor, rope_off)
        finally:
            set_verify_qmm_armed(False)
        logits = d._logits(dh)
        mk = d.markov_head
        mk.prepare_block(dh, self._taps, [self._taps.shape[1]], [0])
        prev = mx.array([anchor])
        steps = []
        for _ in range(d.config.block_size - 1):
            step_logits = mk.apply_step_logits(logits[:, mk._step], prev)
            prev = mx.argmax(step_logits, axis=-1)
            steps.append(prev)
        # One host sync for the whole block: the markov chain stays lazy.
        props = mx.concatenate(steps)
        mx.eval(props)
        return [int(t) for t in props.tolist()]

    # ---------- verify ----------

    def spec_cycle(self, anchor: int):
        props = self._draft_tokens(mx.array(anchor, dtype=mx.int32))
        return self._verify_cycle(props, anchor)

    def _verify_cycle(self, props, anchor):
        caches = self._caches
        v_visits, v_final, v_logits = self._target_forward(
            mx.array([anchor] + props)[None], caches, row_exact=True
        )
        # One host sync for the whole accept chain.
        am = mx.argmax(v_logits[0], axis=-1)
        mx.eval(am)
        picks = am.tolist()
        m = 0
        while m < len(props) and picks[m] == props[m]:
            m += 1
        self.cycle_accepts.append(m)
        bonus = picks[m]
        trim = len(props) - m
        if trim:
            if not self.model.mtp_partial_rollback(caches, [m], len(props)):
                raise RuntimeError("inkling2 omlx verify rollback failed")
        self._add_rows([v[:, : m + 1] for v in v_visits], v_final[:, : m + 1], m + 1)
        return props[:m] + [bonus], m, bonus

    # ---------- public API ----------

    def stream_from_tokens(
        self,
        prompt_tokens,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        yield_per_step: bool = False,
        spec: bool | None = None,
    ):
        """Greedy (temperature==0) speculative decode; yields token lists."""
        use_spec = (temperature == 0.0) if spec is None else spec
        prompt_tokens = list(prompt_tokens)
        self._caches = self.model.make_cache()
        visit_taps, final, logits = self._target_forward(
            mx.array([prompt_tokens]), self._caches
        )
        self._init_from_prefill(visit_taps, final)
        anchor = int(mx.argmax(logits[0, -1]).item())
        tokens = [anchor]
        yield [anchor]
        accept_hist = []
        t_draft = 0.0
        t_verify = 0.0
        while len(tokens) < max_new_tokens:
            if not use_spec:
                chunk = self._plain_step(tokens, temperature)
                tokens.extend(chunk)
                yield chunk
                continue
            t0 = time.perf_counter()
            props = self._draft_tokens(mx.array(anchor, dtype=mx.int32))
            t1 = time.perf_counter()
            out, m, bonus = self._verify_cycle(props, anchor)
            t2 = time.perf_counter()
            t_draft += t1 - t0
            t_verify += t2 - t1
            accept_hist.append(m)
            tokens.extend(out)
            anchor = bonus
            yield out
        logger.info(
            "inkling2 omlx dspark: tokens=%d mean_accept=%.2f/%d t_draft=%.1fms"
            " t_verify=%.1fms",
            len(tokens),
            sum(accept_hist) / max(1, len(accept_hist)),
            self.draft.config.block_size - 1,
            t_draft * 1000,
            t_verify * 1000,
        )

    def _plain_step(self, tokens, temperature):
        _, final, logits = self._target_forward(
            mx.array([tokens[-1]])[None], self._caches
        )
        if temperature <= 0:
            nxt = int(mx.argmax(logits[0, -1]).item())
        else:
            probs = mx.softmax(logits[0, -1] / temperature)
            nxt = int(mx.random.categorical(mx.log(probs)[None]).item())
        return [nxt]
