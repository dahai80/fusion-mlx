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
import os
import time

import mlx.core as mx

from ...patches.inkling2.omlx_impl.dspark import mix_rmsnorm
from ...patches.inkling2.omlx_impl.qwen35_verify_qmm import set_verify_qmm_armed
from .context_copy import ContextCopy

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
        # Adaptive verify width (same policy as the vendored generator): the
        # chain is sequential, so a shorter proposal both verifies fewer rows
        # and drafts fewer steps. Anchors are rough scale for the omlx
        # backend; the EMAs self-correct online.
        self.adaptive_depth = (
            os.environ.get("FUSION_INKLING2_ADAPTIVE_DEPTH", "1") == "1"
        )
        self._depth_attempts = [0, 4, 4, 4, 4, 4, 4, 4]
        self._depth_accepts = [0, 3, 3, 3, 3, 3, 3, 3]
        self._depth_cycles = 0
        self._t2_ms = 35.0
        self._t8_ms = 80.0
        self._draft_ms = 4.0
        self.cycle_depths: list[int] = []
        self._copier: ContextCopy | None = None
        # Realized spec economics: accumulated cycle wall time and emitted
        # tokens (first two cycles discarded — lazy compile inflation).
        self._t_spec_s = 0.0
        self._n_spec_tokens = 0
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

    def _choose_depth(self):
        # Same policy as the vendored generator (k14x/k14y rig): pick k
        # maximizing E[tokens]/cost from a Laplace-smoothed acceptance
        # curve; two-EMA verify cost model (fixed + marginal) identified
        # from k=1 and k=7 exploration cycles.
        self._depth_cycles += 1
        interval = 8 if self._depth_cycles > 32 else 4
        if self._depth_cycles % interval == 0:
            return len(self._depth_attempts) - 1
        margin = max((self._t8_ms - self._t2_ms) / 6.0, 2.0)
        fixed = max(self._t2_ms - 2.0 * margin, 5.0)
        e = 1.0
        best_k, best_r = 1, 0.0
        for i in range(1, len(self._depth_attempts)):
            p = (self._depth_accepts[i] + 1) / (self._depth_attempts[i] + 2)
            e += p
            cost = fixed + i * (margin + self._draft_ms)
            r = e / cost
            if r > best_r:
                best_r, best_k = r, i
        return best_k

    def _update_depth_stats(self, k, m, t_draft_ms, t_verify_ms):
        for i in range(1, k + 1):
            self._depth_attempts[i] += 1
            if m >= i:
                self._depth_accepts[i] += 1
        if k > 0:
            self._draft_ms = 0.9 * self._draft_ms + 0.1 * (t_draft_ms / k)
        rows = k + 1
        if rows == 2:
            self._t2_ms = 0.9 * self._t2_ms + 0.1 * t_verify_ms
        elif rows >= 8:
            self._t8_ms = 0.9 * self._t8_ms + 0.1 * t_verify_ms

    def _draft_tokens(self, anchor, depth=None):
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
        # Always run the full-width compiled chain: the chain prefix is
        # deterministic, so slicing to depth is output-identical, and one
        # single compiled graph avoids per-depth JIT traces (a first-use
        # trace stalled a live request for 5.4s).
        full = d.config.block_size - 1
        fn = self._step_chain_fn(mk, full)
        # One host sync for the whole block: the compiled chain stays lazy.
        _, props_full = fn(mk._state, mx.array([anchor]), dh, mk._rows_f, logits)
        mx.eval(props_full)
        toks = [int(t) for t in props_full.tolist()]
        if depth is None:
            return toks
        return toks[: int(depth)]

    def warmup_compile(self):
        # Trace + compile the markov chain once at load time so no request
        # ever pays the JIT cost mid-stream.
        d = self.draft
        mk = d.markov_head
        if mk._fold_weight is None:
            logger.warning("inkling2 omlx dspark: fold weights missing, skip chain warmup")
            return
        try:
            fn = self._step_chain_fn(mk, d.config.block_size - 1)
            h = d.config.hidden_size
            vocab = int(mk.markov_w1.weight.shape[0])
            dh0 = mx.zeros((1, d.config.block_size - 1, h), dtype=mx.float16)
            lg0 = mx.zeros((1, d.config.block_size - 1, vocab), dtype=mx.float32)
            rf0 = mx.zeros((1, h), dtype=mx.float16)
            st0 = mx.zeros((1, mk.rank), dtype=mx.float16)
            pv0 = mx.zeros((1,), dtype=mx.int32)
            _, p = fn(st0, pv0, dh0, rf0, lg0)
            mx.eval(p)
            logger.info("inkling2 omlx dspark: markov chain compiled and warmed")
        except Exception as exc:
            logger.warning("inkling2 omlx dspark: chain warmup failed: %s", exc)

    def _step_chain_fn(self, mk, depth):
        # mx.compile the markov chain for a fixed depth: the eager path
        # builds ~15 small ops per step on the host (~5-6ms/step), the
        # compiled chain is one dispatch per step. State is chain-local —
        # prepare_block resets it every block, so bypassing mk._state is
        # safe. Compile preserves op order, so proposals stay bit-exact.
        cache = getattr(self, "_step_fns", None)
        if cache is None:
            cache = {}
            self._step_fns = cache
        fn = cache.get(depth)
        if fn is not None:
            return fn
        r = mk.rank
        softcap = mk._softcap
        vb = mk._vocab_bias

        def step(state, prev, hcol, base, rows_f):
            inputs = mx.concatenate(
                [
                    state,
                    mk.markov_w1(prev.reshape(-1)).astype(state.dtype),
                    hcol.astype(state.dtype),
                    rows_f.astype(state.dtype),
                ],
                axis=-1,
            )
            proj = mk.rnn_proj(inputs).astype(mx.float32)
            gate = mx.sigmoid(proj[:, :r]).astype(state.dtype)
            kept = (gate * state).astype(state.dtype)
            blend = ((1.0 - gate) * mx.tanh(proj[:, r : 2 * r]).astype(state.dtype)).astype(state.dtype)
            state = kept + blend
            latent = mx.tanh(proj[:, 2 * r :]).astype(state.dtype)
            bias = latent @ mk._fold_weight.T + mk._fold_bias
            logits = base.astype(mx.float32) + bias.astype(mx.float32)
            if softcap:
                logits = mx.tanh(logits / softcap) * softcap
            if vb is not None:
                logits = logits + vb
            return state, mx.argmax(logits, axis=-1)

        def chain(state, prev, dh, rows_f, logits):
            toks = []
            for i in range(depth):
                state, tok = step(state, prev, dh[:, i], logits[:, i], rows_f)
                toks.append(tok)
                prev = tok
            return state, mx.concatenate(toks, axis=-1)

        fn = mx.compile(chain)
        cache[depth] = fn
        return fn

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
        self.cycle_depths.append(len(props))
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
        self.use_spec = use_spec
        prompt_tokens = list(prompt_tokens)
        self._caches = self.model.make_cache()
        visit_taps, final, logits = self._target_forward(
            mx.array([prompt_tokens]), self._caches
        )
        self._init_from_prefill(visit_taps, final)
        anchor = int(mx.argmax(logits[0, -1]).item())
        tokens = [anchor]
        yield [anchor]
        self._copier = ContextCopy()
        self._copier.extend(tokens, [])
        accept_hist = []
        t_draft = 0.0
        t_verify = 0.0
        while len(tokens) < max_new_tokens:
            if not self.use_spec:
                chunk = self._plain_step(tokens, temperature)
                tokens.extend(chunk)
                yield chunk
                continue
            t0 = time.perf_counter()
            # Context-copy channel (oMLX parity): when the committed tail
            # repeats the request's own context, the tokens that followed
            # the earlier occurrence beat the markov drafter on noisy
            # repetition. Verify is unchanged, so greedy output stays
            # bit-identical either way.
            k = self._choose_depth() if self.adaptive_depth else (
                self.draft.config.block_size - 1
            )
            # The copier gates its own quality through observe(); the depth
            # policy must not starve it — propose(limit<k MIN) would return
            # nothing on every depth-1 cycle. Verify rows stay within the
            # compiled window because the copier caps at MAX_COPY.
            copied_props = self._copier.propose(
                self.draft.config.block_size - 1,
                wide_limit=self.draft.config.block_size - 1,
            )
            copied = bool(copied_props)
            if copied:
                props = copied_props
            else:
                props = self._draft_tokens(mx.array(anchor, dtype=mx.int32), depth=k)
            t1 = time.perf_counter()
            out, m, bonus = self._verify_cycle(props, anchor)
            t2 = time.perf_counter()
            if not copied:
                t_draft += t1 - t0
                self._update_depth_stats(k, m, (t1 - t0) * 1000, (t2 - t1) * 1000)
            t_verify += t2 - t1
            if self._depth_cycles > 2:
                self._t_spec_s += t2 - t0
                self._n_spec_tokens += len(out)
            self._copier.observe(m, int(len(props)))
            accept_hist.append(m)
            history = tokens[:]
            tokens.extend(out)
            self._copier.extend(history, out)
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

    def disable_spec(self):
        # In-place breaker landing: keep the session and its KV cache, emit
        # the held greedy tokens, and finish the request with plain steps.
        self.use_spec = False

    @property
    def realized_ms_per_tok(self):
        """Wall ms per emitted token over measured spec cycles."""
        if self._n_spec_tokens <= 0:
            return None
        return self._t_spec_s * 1000.0 / self._n_spec_tokens

    @property
    def plain_ms_per_tok_est(self):
        """Plain single-token step estimate from the verify EMA."""
        return 0.8 * self._t2_ms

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
