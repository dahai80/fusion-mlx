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
import time

import mlx.core as mx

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
_KERNEL_UNIFY = False
_MOE_ROWLOOP = False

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


def install_kernel_unify() -> None:
    # Parity fact 6: the vendored _attention dispatches L>1 to the
    # relative_attention Metal kernel but L==1 to fused sdpa. The two
    # reductions round differently and T=0 greedy diverges. The kernel
    # reduces each query row over its own visible key range (key_start),
    # so a 1-row decode step through the same kernel follows the exact
    # reduction order of the matching verify row. Route every bf16/GPU
    # forward through the kernel regardless of L.
    global _KERNEL_UNIFY
    if _KERNEL_UNIFY:
        return
    from mlx_lm.models.inkling2 import layers as ink_layers
    from mlx_lm.models.inkling2.kernels import relative_attention

    _use_kernels = ink_layers._use_kernels

    def _attention(self, query, key, value, position_bias, sinks, cache):
        B, _, L, _ = query.shape
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        bf16 = query.dtype == key.dtype == value.dtype == mx.bfloat16
        if not (_use_kernels() and bf16):
            return self._attention_reference_fallback(
                query, key, value, position_bias, sinks, cache
            )
        key_start = mx.broadcast_to(S - end, (B,))
        return relative_attention(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            key_start=key_start,
        )

    orig = ink_layers.Attention._attention

    def _fallback(self, query, key, value, position_bias, sinks, cache):
        from mlx_lm.models.inkling2.layers import (
            _attention_reference,
            _key_positions,
            _positions,
        )

        B, _, L, _ = query.shape
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        return _attention_reference(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            query_positions=_positions(end - L, L),
            key_positions=_key_positions(cache, S, L, end),
        )

    ink_layers.Attention._attention_reference_fallback = _fallback
    ink_layers.Attention._attention = _attention
    _KERNEL_UNIFY = True
    logger.info("Inkling2 attention unified on relative_attention kernel (all L)")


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
        install_capture_patches()
        install_kernel_unify()
        install_moe_rowloop()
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

    def _draft_tokens(self, anchor):
        d = self.draft
        n = self._taps.shape[1]
        rope_off = self._pos0 + n
        dh = self._block_hidden(anchor, rope_off)
        logits = d._logits(dh)
        mk = d.markov_head
        mk.prepare_block(dh, self._taps, [self._taps.shape[1]], [0])
        prev = anchor.reshape(1)
        props = []
        for _ in range(d.config.block_size - 1):
            step_logits = mk.apply_step_logits(logits[:, mk._step], prev)
            prev = mx.argmax(step_logits, axis=-1)
            props.append(int(prev.item()))
        return props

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
        anchor = int(mx.argmax(self.model.lm_head(final[:, -1:]), axis=-1).item())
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
            "inkling2 dspark: tokens=%d mean_accept=%.2f/%d t_draft=%.1fms"
            " t_verify=%.1fms",
            len(tokens),
            sum(accept_hist) / max(1, len(accept_hist)),
            self.draft.config.block_size - 1,
            t_draft * 1000,
            t_verify * 1000,
        )

    def _verify_cycle(self, props, anchor):
        caches = self._caches
        v_visits, v_final, windows = self._target_forward(
            mx.array([anchor] + props)[None], caches
        )
        v_logits = self._softmax_cap_logits(v_final)
        m = 0
        while m < len(props) and int(mx.argmax(v_logits[0, m]).item()) == props[m]:
            m += 1
        bonus = int(mx.argmax(v_logits[0, m]).item())
        trim = len(props) - m
        if trim:
            for v, c in enumerate(caches):
                c.trim(trim)
                c.kv.keys = c.kv.keys[..., : c.kv.offset, :]
                c.kv.values = c.kv.values[..., : c.kv.offset, :]
                for off in range(self.conv_counts[v]):
                    w = windows.pop(0)
                    c.conv.cache[off] = w[:, m + 1 : m + 4] * 1.0
        self._add_rows([v[:, : m + 1] for v in v_visits], v_final[:, : m + 1], m + 1)
        return props[:m] + [bonus], m, bonus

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
