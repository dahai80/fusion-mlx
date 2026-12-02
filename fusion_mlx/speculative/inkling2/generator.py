# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 DSpark speculative decode generator (#1782).

Port of the fusion-research validated PoC loop
(docs/tmp/inkling2/test_dspark_poc.py, accept 6.56/7, greedy-equivalent,
2.49x unfused) into a self-contained single-stream generator following
the dspark engine contract (propose-verify loop inside; the caller only
pulls tokens).

Engine-parity facts implemented here (issue #1782):
1. No observe step in the steady loop; drafter context grows m+1 rows
   per cycle from verify-forward captures.
2. Verify block = [anchor, 7 proposals] (8 rows); taps captured from the
   8-row structure.
3. Accept chain m while argmax(verify_logits[0, m]) == props[m]; bonus =
   argmax(verify_logits[0, m]); rollback kv.trim(7-m) + conv slot
   w[:, m+1:m+4]; add_rows(v_visits[:, :m+1], v_final[:, :m+1]).
4. Plain KVCache (not rotating) for the verify path; physically compact
   keys/values to offset after every forward.
5. All 4 conv slots per visit captured and rolled back.
6. Attention paths unified: every target forward (prefill, verify, and
   plain single-row) goes through the same TextModel.__call__ on the
   same cache layout, so there is no separate L==1 fused path.
"""

from __future__ import annotations

import logging
import os
import time

import mlx.core as mx

from .context_copy import ContextCopy
from .dspark_drafter import Inkling2DSparkModel, mix_rmsnorm

logger = logging.getLogger(__name__)

# Single active capture context. The capture wrappers are installed on the
# vendored layer classes once per process and read this dict; the generator
# is single-stream so one active slot is enough.
_CAP: dict = {
    "active": False,
    "visits": set(),
    "buf": [],
    "conv_buf": [],
    "idx": 0,
}

_INSTALLED = False
_MOE_ROWLOOP = False
_VERIFY_EXPERTS = False

# DSpark verify block = [anchor, 7 proposals] (drafter block=8, oMLX
# contract). MoE row-loop applies only to these block-sized forwards.
VERIFY_BLOCK = 8


def install_moe_rowloop() -> None:
    # The MoE grouped GEMM is not bit-stable across batch composition
    # (~6e-8 fp32 accumulation noise on expert tiles): a verify row and
    # the same row decoded alone round to different bf16 outputs and the
    # perturbation reaches an argmax flip within 64 tokens (E2E: spec vs
    # plain diverges without the loop, matches with it). Route verify-
    # sized multi-row MoE calls through per-row 1-row calls — the exact
    # grouping the plain path sees. Prefill (L > VERIFY_BLOCK) keeps the
    # grouped GEMM: its rows are never compared against a plain per-row
    # decode, both spec and plain prefill run the identical grouped call,
    # and the per-row loop on a 430-row prompt costs ~21x (measured
    # 8.0 s vs 0.37 s for 430 tokens — the serve-path TTFT pathology).
    # Opt out via FUSION_INKLING2_MOE_ROWLOOP=0 for throughput-only runs.
    import os

    if os.environ.get("FUSION_INKLING2_MOE_ROWLOOP", "1") != "1":
        return
    global _MOE_ROWLOOP
    if _MOE_ROWLOOP:
        return
    from mlx_lm.models.inkling2 import layers as ink_layers

    orig = ink_layers.SparseMoeBlock.__call__

    def moe_call(self, hidden_states):
        L = hidden_states.shape[1]
        if L <= 1 or L > VERIFY_BLOCK:
            return orig(self, hidden_states)
        outs = [orig(self, hidden_states[:, j : j + 1]) for j in range(L)]
        return mx.concatenate(outs, axis=1)

    ink_layers.SparseMoeBlock.__call__ = moe_call
    _MOE_ROWLOOP = True
    logger.info(
        "Inkling2 MoE per-row loop installed (verify blocks L<=%d only)",
        VERIFY_BLOCK,
    )


def install_verify_experts() -> bool:
    # oMLX 0.8.4 verify_experts Metal kernel (Apache-2.0, ported under
    # patches.inkling2.inkling2.verify_experts): routed-expert projection
    # for short verify blocks, one threadgroup per (row, expert) pair with
    # pairs grouped by expert for weight-cache reuse. Bit-exact vs the
    # per-pair gather_qmm arithmetic the rowloop produces, so it replaces
    # the per-row MoE loop (the grouped-GEMM bit-stability workaround) for
    # verify-sized calls. Prefill (rows > MAX_ROWS) and single-row plain
    # decode keep the stock paths, so the greedy-equivalence contract is
    # kernel(8 rows) == gather_qmm(1 row), validated on the rig before
    # this lands. Opt out via FUSION_INKLING2_VERIFY_EXPERTS=0, which
    # restores install_moe_rowloop.
    global _VERIFY_EXPERTS
    if _VERIFY_EXPERTS:
        return True
    import os

    if os.environ.get("FUSION_INKLING2_VERIFY_EXPERTS", "1") != "1":
        return False
    try:
        from mlx_lm.models.inkling2 import layers as ink_layers

        from fusion_mlx.patches.inkling2.inkling2 import (
            verify_experts as ve,
        )
    except ImportError:
        logger.warning("verify_experts port unavailable; keeping MoE rowloop")
        return False

    orig = ink_layers.Experts.__call__
    fused_stats = {"kernel": 0, "orig": 0, "dtypes": set()}
    ink_layers._fused_experts_stats = fused_stats

    def fused_call(self, x, indices):
        rows = int(indices.size // max(1, indices.shape[-1]))
        if (
            rows < 2
            or rows > ve.MAX_ROWS
            or x.dtype not in (mx.float16, mx.bfloat16)
            or not ve.supported(self.gate_up_proj, x.dtype)
            or not ve.supported(self.down_proj, x.dtype)
        ):
            fused_stats["orig"] += 1
            fused_stats["dtypes"].add(str(x.dtype))
            return orig(self, x, indices)
        fused_stats["kernel"] += 1
        top_k = indices.shape[-1]
        pairs = indices.reshape(-1)
        order = ve.pair_order(pairs) if rows > 1 else None
        y = ve.gather(self.gate_up_proj, x.reshape(rows, -1), pairs, top_k, order)
        act = self.act_fn(y[..., 0::2], y[..., 1::2])
        z = ve.gather(self.down_proj, act, pairs, 1, order)
        return z.reshape(*indices.shape, -1)

    ink_layers.Experts.__call__ = fused_call
    _VERIFY_EXPERTS = True
    logger.info(
        "Inkling2 verify-experts Metal kernel installed (verify blocks"
        " 2<=rows<=%d, MoE rowloop retired)",
        ve.MAX_ROWS,
    )
    return True


def install_kernel_unify() -> None:
    # Moved to the vendored patch (patches.inkling2.install_attention_unify)
    # so it applies at model registration time in every process — a
    # drafter-less plain server must decode L==1 through the same kernel
    # as the spec verify rows or T=0 greedy diverges (bug #1789 rig).
    # Kept as a delegate for API compatibility with probes and tests.
    from fusion_mlx.patches.inkling2 import install_attention_unify

    install_attention_unify()


def _capture_layer_call(orig):
    def wrapper(self, hidden_states, block_states, **kw):
        if not _CAP["active"]:
            return orig(self, hidden_states, block_states, **kw)
        idx = _CAP["idx"]
        _CAP["idx"] += 1
        if idx in _CAP["visits"]:
            _CAP["buf"].append(hidden_states)
        return orig(self, hidden_states, block_states, **kw)

    return wrapper


def _capture_conv_call(orig):
    def conv_call(self, *args, **kw):
        out, window = orig(self, *args, **kw)
        if _CAP.get("active"):
            _CAP.setdefault("conv_buf", []).append(window)
        return out, window

    return conv_call


def install_capture_patches() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from mlx_lm.models.inkling2 import layers as ink_layers
    from mlx_lm.models.inkling2.model import TextModel

    for cls in (ink_layers.SlidingDecoderLayer, ink_layers.FullDecoderLayer):
        if not getattr(cls, "_cap_patched", False):
            cls.__call__ = _capture_layer_call(cls.__call__)
            cls._cap_patched = True
    for cls in (ink_layers.ShortConvolution, ink_layers.DynamicShortConvolution):
        if not getattr(cls, "_conv_cap_patched", False):
            cls.__call__ = _capture_conv_call(cls.__call__)
            cls._conv_cap_patched = True
    if not getattr(TextModel, "_cap_out_patched", False):
        orig = TextModel.__call__

        def text_call(self, inputs, cache=None, input_embeddings=None):
            out = orig(self, inputs, cache=cache, input_embeddings=input_embeddings)
            if _CAP["active"]:
                _CAP["buf"].append(out)
            return out

        TextModel.__call__ = text_call
        TextModel._cap_out_patched = True
    _INSTALLED = True
    logger.info("Inkling2 capture patches installed (visits + conv windows)")


def compact_caches(cache) -> None:
    # The PR position math derives key positions as (end - S + k) with
    # S = buffer length; KVCache grows in 256-step slack so buffer length
    # drifts above offset and every position shifts. Full layers are
    # shift-invariant, but the sliding-window cut lands on wrong slots.
    # Keep buffer length == offset.
    for c in cache:
        if c[0].keys is not None and c[0].keys.shape[2] != c[0].offset:
            c[0].keys = c[0].keys[..., : c[0].offset, :]
            c[0].values = c[0].values[..., : c[0].offset, :]


def make_engine_cache(model):
    # Plain KVCache per layer visit: the rotating cache's verify path
    # (concat update) leaves rejected proposals inside the sliding-window
    # read region and desyncs buffer length from offset (parity fact 4).
    return [_VisitCache() for _ in model.model.language_model.layer_visits]


class _VisitCache:
    """CacheList(KVCache(), ArraysCache(4)) with the conv slots exposed."""

    def __init__(self):
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

        self.inner = CacheList(KVCache(), ArraysCache(4))

    def __getitem__(self, i):
        return self.inner[i]

    def trim(self, n):
        self.inner[0].trim(n)

    @property
    def kv(self):
        return self.inner[0]

    @property
    def conv(self):
        return self.inner[1]


def mix_ctx(attn, rows):
    return mix_rmsnorm(rows, attn._alpha, attn._mix_weight, attn._eps).astype(
        rows.dtype
    )


class Inkling2DSparkGenerator:
    """Single-stream propose-verify generator for Inkling-2 + DSpark draft."""

    def __init__(self, target_model, tokenizer, draft_model: Inkling2DSparkModel):
        self.model = target_model
        self.text_model = target_model.model.language_model
        self.tokenizer = tokenizer
        self.draft = draft_model
        self.softcap = float(target_model.args.text.final_logit_softcapping or 0)
        self.conv_counts = [4 for _ in self.text_model.layer_visits]
        self.dtype = mx.float16
        self._caches = None
        # Per-cycle accepted depth (m) for the whole generator lifetime.
        # The scheduler pull loop consumes yielded chunks, so pulled-token
        # counts cannot recover the true propose-verify cycle count —
        # telemetry and the low-acceptance circuit breaker both read this.
        self.cycle_accepts: list[int] = []
        # Adaptive verify width (k14x rig): the 8-row verify costs ~14ms
        # per row while the marginal acceptance of the markov drafter on
        # chat traffic collapses after depth 1 (~55% at depth 1, ~24%
        # overall). The chain is sequential, so a shorter proposal both
        # verifies fewer rows AND drafts fewer steps. Depth policy: pick
        # k maximizing E[tokens]/cost from an online acceptance curve;
        # p_hat(i) = P(m >= i) estimated with Laplace smoothing, which is
        # optimistic early and self-corrects as attempts accumulate.
        self.adaptive_depth = (
            os.environ.get("FUSION_INKLING2_ADAPTIVE_DEPTH", "1") == "1"
        )
        # Priors lean optimistic toward deep proposals (3/4): raw-repetitive
        # traffic — where the full chain wins big — converges from cycle 1,
        # while diverse chat traffic pulls the deep tail down within ~16
        # cycles (k14x/k14y rig; flat 0.5 prior converged too slowly and
        # regressed raw spec from 61 to 38 tok/s).
        self._depth_attempts = [0, 4, 4, 4, 4, 4, 4, 4]
        self._depth_accepts = [0, 3, 3, 3, 3, 3, 3, 3]
        self._depth_cycles = 0
        # Anchors from k14y rig: 2-row verify ~50ms, 8-row ~110ms.
        self._t2_ms = 50.0
        self._t8_ms = 110.0
        self._draft_ms = 12.0
        self._t_forward_ms = 0.0
        install_capture_patches()
        install_kernel_unify()
        if not install_verify_experts():
            install_moe_rowloop()
        from fusion_mlx.patches.inkling2.compiled_verify import (
            install_verify_compile,
        )

        install_verify_compile()
        logger.info(
            "Inkling2DSparkGenerator ready: softcap=%s visits=%d taps=%s",
            self.softcap,
            len(self.text_model.layer_visits),
            draft_model.config.target_layer_ids,
        )

    # ---------- capture ----------

    def _target_forward(self, tokens, caches):
        visits = set(self.draft.config.target_layer_ids[:-1])
        _CAP["active"] = True
        _CAP["visits"] = visits
        _CAP["buf"] = []
        _CAP["conv_buf"] = []
        _CAP["idx"] = 0
        try:
            out = self.text_model(tokens, cache=[c.inner for c in caches])
        finally:
            _CAP["active"] = False
        compact_caches([c.inner for c in caches])
        expected = 1 + len(visits)
        if len(_CAP["buf"]) != expected:
            raise RuntimeError(
                f"capture expected {expected} taps, got {len(_CAP['buf'])}"
            )
        visit_taps = _CAP["buf"][: len(visits)]
        final = _CAP["buf"][-1]
        return visit_taps, final, list(_CAP["conv_buf"])

    # ---------- drafter context ----------

    def _build_kv(self, rows, offset):
        outs_k, outs_v = [], []
        for i, layer in enumerate(self.draft.layers):
            attn = layer.self_attn
            mixed = mix_ctx(attn, rows)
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

    def _draft_tokens(self, anchor, depth=None):
        d = self.draft
        n = self._taps.shape[1]
        rope_off = self._pos0 + n
        dh = self._block_hidden(anchor, rope_off)
        logits = d._logits(dh)
        mk = d.markov_head
        mk.prepare_block(dh, self._taps, [self._taps.shape[1]], [0])
        prev = anchor.reshape(1)
        # The markov chain is sequential on the GPU; keep the argmax chain
        # symbolic and materialize once. A per-step .item() here costs a
        # full-stream sync each and broke the propose/verify pipeline
        # (k14w rig: 7 syncs/cycle, ~10-20ms of pure drain).
        steps = d.config.block_size - 1 if depth is None else int(depth)
        props = []
        for _ in range(steps):
            step_logits = mk.apply_step_logits(logits[:, mk._step], prev)
            prev = mx.argmax(step_logits, axis=-1)
            props.append(prev.reshape(1))
        return mx.concatenate(props)

    def _choose_depth(self):
        # E[k] = 1 + sum_i P(m >= i); p_hat from Laplace-smoothed counts.
        # Verify cost is two-parameter: fixed per-cycle dispatch overhead
        # plus marginal per-row cost. A single amortized per-row figure is
        # self-reinforcing: the policy picks k=1, the fixed overhead then
        # inflates the per-row EMA, and k=1 looks even better (k14y rig).
        # The two EMA anchors come from k=1 cycles and k=7 exploration
        # cycles, so fixed/margin stay identified under any policy.
        # Exploration: every 4th (early) / 8th cycle probes the full chain
        # to refresh both the accept-curve tail and the t8 anchor.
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

    # ---------- verify ----------

    def _softmax_cap_logits(self, hidden):
        logits = self.model.lm_head(hidden)
        logits = mx.tanh(logits.astype(mx.float32) / self.softcap) * self.softcap
        return logits

    def spec_cycle(self, anchor: int):
        """One propose-verify cycle. Returns (tokens, m, bonus)."""
        props = self._draft_tokens(mx.array(anchor, dtype=mx.int32))
        return self._verify_cycle(props, anchor)

    # ---------- public API ----------

    def stream_from_tokens(
        self,
        prompt_tokens,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        yield_per_step: bool = False,
        spec: bool | None = None,
    ):
        """Greedy (temperature==0) speculative decode; yields token lists.

        spec=None routes temperature==0 to the DSpark loop and nonzero
        temperature to plain sampled decode. Pass spec explicitly to get
        plain greedy (spec=False, temperature=0) for equivalence tests.
        """
        use_spec = (temperature == 0.0) if spec is None else spec
        prompt_tokens = list(prompt_tokens)
        self._caches = make_engine_cache(self.model)
        visit_taps, final, _ = self._target_forward(
            mx.array([prompt_tokens]), self._caches
        )
        self._init_from_prefill(visit_taps, final)
        if os.environ.get("FUSION_INKLING2_VERIFY_COMPILE") == "1":
            from fusion_mlx.patches.inkling2.compiled_verify import (
                seed_rotating_caches,
            )

            seed_rotating_caches(self)
        anchor = int(mx.argmax(self.model.lm_head(final[:, -1:]), axis=-1).item())
        tokens = [anchor]
        yield [anchor]
        self._copier = ContextCopy()
        self._copier.extend(tokens, [])
        accept_hist = []
        t_draft = 0.0
        t_verify = 0.0
        # Per-phase wall split (FUSION_INKLING2_PHASE_TIMING=1): propose
        # (depth pick + copier + draft chain), verify (target forward +
        # accept), bookkeep (copier observe/extend + trim accounting).
        # k14z rig: realized serve cycle exceeded the t2/t8 cost model by
        # ~25ms; this split locates the unmodeled slice.
        phase = os.environ.get("FUSION_INKLING2_PHASE_TIMING", "0") == "1"
        t_propose = t_book = 0.0
        t_mark = time.perf_counter()
        while len(tokens) < max_new_tokens:
            if not use_spec:
                chunk = self._plain_step(tokens, temperature)
                tokens.extend(chunk)
                yield chunk
                continue
            t0 = time.perf_counter()
            if phase:
                t_book += t0 - t_mark
            # Context-copy channel (oMLX parity): when the committed tail
            # repeats the request's own context, the tokens that followed the
            # earlier occurrence beat the markov drafter on noisy repetition
            # (serve A/B 1201/1202: chat accept 2/7 markov-only vs oMLX 68%
            # with copy). Verify is unchanged, so greedy output stays
            # bit-identical either way.
            if self.adaptive_depth:
                k = self._choose_depth()
            else:
                k = self.draft.config.block_size - 1
            copied_props = self._copier.propose(k)
            copied = bool(copied_props)
            if copied:
                props_arr = mx.array(copied_props, dtype=mx.int32)
            else:
                props_arr = self._draft_tokens(
                    mx.array(anchor, dtype=mx.int32), depth=k
                )
            t1 = time.perf_counter()
            out, m, bonus = self._verify_cycle(props_arr, anchor)
            t2 = time.perf_counter()
            if phase:
                t_propose += t1 - t0
            if not copied:
                t_draft += t1 - t0
                self._update_depth_stats(k, m, (t1 - t0) * 1000, (t2 - t1) * 1000)
            t_verify += t2 - t1
            self._copier.observe(m, int(props_arr.shape[0]))
            accept_hist.append(m)
            history = tokens[:]
            tokens.extend(out)
            self._copier.extend(history, out)
            anchor = bonus
            yield out
            t_mark = time.perf_counter()
        logger.info(
            "inkling2 dspark: tokens=%d mean_accept=%.2f/%d t_draft=%.1fms"
            " t_verify=%.1fms",
            len(tokens),
            sum(accept_hist) / max(1, len(accept_hist)),
            self.draft.config.block_size - 1,
            t_draft * 1000,
            t_verify * 1000,
        )
        if self.adaptive_depth:
            logger.info(
                "inkling2 dspark depth stats: attempts=%s accepts=%s"
                " t2_ms=%.1f t8_ms=%.1f draft_ms=%.1f",
                self._depth_attempts[1:],
                self._depth_accepts[1:],
                self._t2_ms,
                self._t8_ms,
                self._draft_ms,
            )
        if phase:
            logger.info(
                "inkling2 dspark phase split: propose=%.1fms verify=%.1fms"
                " (forward=%.1fms) bookkeep=%.1fms cycles=%d",
                t_propose * 1000,
                t_verify * 1000,
                self._t_forward_ms,
                t_book * 1000,
                len(accept_hist),
            )
            self._t_forward_ms = 0.0
        prof_stats = getattr(self, "_cycle_prof", None)
        if prof_stats and prof_stats["n"]:
            n = prof_stats["n"]
            logger.info(
                "inkling2 cycle prof: draft=%.1fms forward=%.1fms"
                " book=%.1fms per-cycle over %d cycles",
                prof_stats["draft"] / n,
                prof_stats["forward"] / n,
                prof_stats["book"] / n,
                n,
            )
            self._cycle_prof = None

    def _verify_cycle(self, props, anchor):
        caches = self._caches
        if not isinstance(props, mx.array):
            props = mx.array(props, dtype=mx.int32)
        else:
            props = props.astype(mx.int32)
        k = int(props.shape[0])
        # Cycle GPU-cost bisect (FUSION_INKLING2_CYCLE_PROF=1): the phase
        # split showed verify wall >> forward enqueue, so the drafter chain
        # drains inside the verify sync. Sync at each boundary to price the
        # queued slices: draft chain, verify forward, accept, rollback.
        prof = os.environ.get("FUSION_INKLING2_CYCLE_PROF") == "1"
        t0 = time.perf_counter()
        if prof:
            mx.eval(props)
        t1 = time.perf_counter()
        t_fw0 = time.perf_counter()
        v_visits, v_final, windows = self._target_forward(
            mx.concatenate([mx.array([anchor], dtype=mx.int32), props])[None],
            caches,
        )
        self._t_forward_ms += (time.perf_counter() - t_fw0) * 1000
        v_logits = self._softmax_cap_logits(v_final)
        # Leading accepted-prefix length in one GPU pass. The old
        # per-position .item() loop cost a full-stream sync per drafted
        # token (k14w rig) and broke the propose/verify pipeline.
        preds = mx.argmax(v_logits[0, :k], axis=-1)
        matches = preds == props
        m = int(mx.min(mx.where(matches, k, mx.arange(k))).item())
        if prof:
            mx.eval([v[:, : m + 1] for v in v_visits])
        t2 = time.perf_counter()
        self.cycle_accepts.append(m)
        if not hasattr(self, "cycle_depths"):
            self.cycle_depths: list[int] = []
        self.cycle_depths.append(k)
        bonus = int(mx.argmax(v_logits[0, m]).item())
        trim = k - m
        if trim:
            for v, c in enumerate(caches):
                c.trim(trim)
                c.kv.keys = c.kv.keys[..., : c.kv.offset, :]
                c.kv.values = c.kv.values[..., : c.kv.offset, :]
                for off in range(self.conv_counts[v]):
                    w = windows.pop(0)
                    c.conv.cache[off] = w[:, m + 1 : m + 4] * 1.0
        self._add_rows([v[:, : m + 1] for v in v_visits], v_final[:, : m + 1], m + 1)
        if prof:
            t3 = time.perf_counter()
            stats = getattr(self, "_cycle_prof", None)
            if stats is None:
                stats = self._cycle_prof = {
                    "draft": 0.0,
                    "forward": 0.0,
                    "accept": 0.0,
                    "book": 0.0,
                    "n": 0,
                }
            stats["draft"] += (t1 - t0) * 1000
            stats["forward"] += (t2 - t1) * 1000
            stats["book"] += (t3 - t2) * 1000
            stats["n"] += 1
        return props[:m].tolist() + [bonus], m, bonus

    def _plain_step(self, tokens, temperature):
        caches = self._caches
        visit_taps, final, _ = self._target_forward(
            mx.array([tokens[-1]])[None], caches
        )
        logits = self._softmax_cap_logits(final)
        if temperature <= 0:
            nxt = int(mx.argmax(logits[0, -1]).item())
        else:
            probs = mx.softmax(logits[0, -1] / temperature)
            nxt = int(mx.random.categorical(mx.log(probs)[None]).item())
        return [nxt]
