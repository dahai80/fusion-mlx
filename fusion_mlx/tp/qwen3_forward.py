# SPDX-License-Identifier: Apache-2.0
"""Qwen3 per-rank TP forward (dense math over dequantized local shards).

The teacher-forcing oracle path: tp1 reference and tpN sharded runs use
the SAME math code — parity therefore validates the SLICING (plan §八
evidence chain #2: 模拟 rank 求和 ≡ 全量计算). Quantized local shards are
dequantized with mx.dequantize (same primitive mlx-lm uses), so bf16/f32
rounding is identical between reference and shards.

reduce() is injected: real group -> mx.distributed.all_sum; emulated
single-process -> sum over the precomputed per-rank partials. Embedding
uses clip-before-gather + mask (Metal OOB guard, embedding.py contract).
"""

from __future__ import annotations

import logging

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)


def dequantize_shard(params, prefix, group_size, bits):
    # prefix e.g. "model.layers.0.self_attn.q_proj" -> dense (out, in).
    w = params[f"{prefix}.weight"]
    if f"{prefix}.scales" in params:
        s = params[f"{prefix}.scales"]
        b = params[f"{prefix}.biases"]
        dense = mx.dequantize(w, s, b, group_size=group_size, bits=bits)
    else:
        dense = w
    return dense


def rmsnorm(x, w, eps):
    dt = x.dtype
    v = x.astype(mx.float32)
    v = v / mx.sqrt(mx.mean(v * v, axis=-1, keepdims=True) + eps)
    return (v * w.astype(mx.float32)).astype(dt)


def rope_cos_sin(cfg, positions):
    # positions: [S] ints. Llama-style rotate-half convention.
    half = cfg.head_dim // 2
    inv = mx.power(
        cfg.rope_theta, -mx.arange(0, half, dtype=mx.float32) * 2 / cfg.head_dim
    )
    ang = positions.astype(mx.float32)[:, None] * inv[None, :]
    return mx.cos(ang), mx.sin(ang)


def apply_rope(x, cos, sin):
    # x: [B, H, S, D]; cos/sin: [S, D/2]
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    c = cos[None, None]
    s = sin[None, None]
    return mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


class TPKeyValueCache:
    # Per-rank KV cache over LOCAL kv heads, one slot per transformer block.
    # K is stored POST-rope at absolute write positions (mlx-lm convention),
    # so a cached entry is valid at any later step regardless of rope offset.
    def __init__(self, num_layers, dtype=mx.float32):
        self.keys = [None] * num_layers
        self.values = [None] * num_layers
        self.offset = 0
        self._dtype = dtype

    def append(self, layer_idx, k, v):
        # k/v: [B, H_local, S, D] post-rope.
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = mx.concatenate([self.keys[layer_idx], k], axis=2)
            self.values[layer_idx] = mx.concatenate([self.values[layer_idx], v], axis=2)

    def reset(self):
        self.keys = [None] * len(self.keys)
        self.values = [None] * len(self.values)
        self.offset = 0


class Qwen3TPShard:
    # One rank's view: dequantized local projections + replicated norms.
    def __init__(self, cfg, params, tp_rank, tp_size):
        self.cfg = cfg
        self.rank = tp_rank
        self.tp_size = tp_size
        gs, bits = cfg.group_size, cfg.bits
        self.embed = dequantize_shard(params, "model.embed_tokens", gs, bits)
        self.local_vocab = self.embed.shape[0]
        self.vocab_start = tp_rank * self.local_vocab
        p = params
        self.blocks = []
        for i in range(cfg.layers):
            lk = f"model.layers.{i}"
            attn = f"{lk}.self_attn"
            blk = {
                "q": dequantize_shard(p, f"{attn}.q_proj", gs, bits),
                "k": dequantize_shard(p, f"{attn}.k_proj", gs, bits),
                "v": dequantize_shard(p, f"{attn}.v_proj", gs, bits),
                "o": dequantize_shard(p, f"{attn}.o_proj", gs, bits),
                "gate": dequantize_shard(p, f"{lk}.mlp.gate_proj", gs, bits),
                "up": dequantize_shard(p, f"{lk}.mlp.up_proj", gs, bits),
                "down": dequantize_shard(p, f"{lk}.mlp.down_proj", gs, bits),
                "ln1": p[f"{lk}.input_layernorm.weight"],
                "ln2": p[f"{lk}.post_attention_layernorm.weight"],
                "qn": p[f"{attn}.q_norm.weight"],
                "kn": p[f"{attn}.k_norm.weight"],
            }
            self.blocks.append(blk)
        self.norm_w = p["model.norm.weight"]
        self.q_heads_local = cfg.num_heads // tp_size
        self.kv_heads_local = cfg.num_kv_heads // tp_size

    def embed_lookup(self, ids, reduce):
        # clip-before-gather + mask (never fault on other ranks' tokens).
        local_ids = mx.clip(ids - self.vocab_start, 0, self.local_vocab - 1)
        out = self.embed[local_ids]
        in_range = (ids >= self.vocab_start) & (
            ids < self.vocab_start + self.local_vocab
        )
        out = out * in_range[..., None].astype(out.dtype)
        return reduce(out)

    def logits(self, hidden):
        # LOCAL vocab columns only [B, S, local_vocab]. NEVER reduce here:
        # vocab-parallel logits are CONCAT across ranks (all_gather in the
        # sampler / emulated_step_logits), never all_sum — all_sum over
        # disjoint column ranges leaves every rank an identical view of
        # only its own shard (rank r's columns are zeros on the others),
        # silently halving the sampling vocab on tp>1.
        return hidden @ self.embed.T

    def attention(self, blk, x, cos, sin, reduce, cache=None, layer_idx=0):
        cfg = self.cfg
        B, S, _ = x.shape
        start_pos = cache.offset if cache is not None else 0
        q = (x @ blk["q"].T).reshape(B, S, self.q_heads_local, cfg.head_dim)
        k = (x @ blk["k"].T).reshape(B, S, self.kv_heads_local, cfg.head_dim)
        v = (x @ blk["v"].T).reshape(B, S, self.kv_heads_local, cfg.head_dim)
        q = rmsnorm(q, blk["qn"], cfg.rms_norm_eps)
        k = rmsnorm(k, blk["kn"], cfg.rms_norm_eps)
        q = apply_rope(q.transpose(0, 2, 1, 3), cos, sin)
        k = apply_rope(k.transpose(0, 2, 1, 3), cos, sin)
        v = v.transpose(0, 2, 1, 3)
        rep = self.q_heads_local // self.kv_heads_local
        if cache is not None:
            # Append LOCAL kv heads (pre-repeat); read back full history.
            cache.append(layer_idx, k, v)
            k = cache.keys[layer_idx]
            v = cache.values[layer_idx]
        k = mx.repeat(k, rep, axis=1)
        v = mx.repeat(v, rep, axis=1)
        scores = (q @ k.transpose(0, 1, 3, 2)) * (cfg.head_dim**-0.5)
        total = k.shape[2]
        if cache is None:
            mask = mx.tril(mx.ones((S, S), mx.float32)).astype(mx.bool_)
        else:
            # Query at global pos start_pos+i attends keys [0, start_pos+i].
            q_pos = mx.arange(start_pos, start_pos + S)[:, None]
            k_pos = mx.arange(total)[None, :]
            mask = (k_pos <= q_pos).astype(mx.bool_)
        scores = mx.where(mask, scores, mx.array(-mx.inf))
        out = (mx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3)
        out = out.reshape(B, S, self.q_heads_local * cfg.head_dim)
        return reduce(out @ blk["o"].T)

    def mlp(self, blk, x, reduce):
        h = nn.silu(x @ blk["gate"].T) * (x @ blk["up"].T)
        return reduce(h @ blk["down"].T)

    def forward_hidden(self, ids, reduce, start_pos=0, cache=None):
        # Full hidden path; logits/next-token handled by the caller.
        # cache: TPKeyValueCache — when given, K/V append per block and
        # attention runs against the full history (prefill AND decode both
        # go through this entry; decode is just S == 1).
        cfg = self.cfg
        B, S = ids.shape
        x = self.embed_lookup(ids, reduce)
        positions = mx.arange(start_pos, start_pos + S)
        cos, sin = rope_cos_sin(cfg, positions)
        for i, blk in enumerate(self.blocks):
            h = rmsnorm(x, blk["ln1"], cfg.rms_norm_eps)
            x = x + self.attention(blk, h, cos, sin, reduce, cache=cache, layer_idx=i)
            h = rmsnorm(x, blk["ln2"], cfg.rms_norm_eps)
            x = x + self.mlp(blk, h, reduce)
        if cache is not None:
            cache.offset = start_pos + S
        return rmsnorm(x, self.norm_w, cfg.rms_norm_eps)

    def step_logits(self, ids, reduce, cache):
        # Decode step: S == 1 (or a small chunk), full history from cache.
        # Returns the LOCAL logit shard [B, S, local_vocab].
        hidden = self.forward_hidden(ids, reduce, start_pos=cache.offset, cache=cache)
        return self.logits(hidden)


def emulated_forward_hidden(shards, ids, caches, start_pos=0):
    # Single-process emulation of the distributed hidden path. Unlike
    # summing per-rank forward_hidden outputs (which double-counts the
    # residual stream once per rank), this keeps ONE shared residual and
    # sums only the per-block partials — exactly what all_sum does inside
    # real attention/mlp (plan §八 evidence chain #2).
    cfg = shards[0].cfg
    ident = lambda o: o
    x = None
    for s in shards:
        p = s.embed_lookup(ids, ident)
        x = p if x is None else x + p
    positions = mx.arange(start_pos, start_pos + ids.shape[1])
    cos, sin = rope_cos_sin(cfg, positions)
    n_layers = len(shards[0].blocks)
    for i in range(n_layers):
        h = rmsnorm(x, shards[0].blocks[i]["ln1"], cfg.rms_norm_eps)
        a = None
        for s, c in zip(shards, caches):
            p = s.attention(s.blocks[i], h, cos, sin, ident, cache=c, layer_idx=i)
            a = p if a is None else a + p
        x = x + a
        h = rmsnorm(x, shards[0].blocks[i]["ln2"], cfg.rms_norm_eps)
        m = None
        for s in shards:
            p = s.mlp(s.blocks[i], h, ident)
            m = p if m is None else m + p
        x = x + m
    if caches[0] is not None:
        for c in caches:
            c.offset = start_pos + ids.shape[1]
    return rmsnorm(x, shards[0].norm_w, cfg.rms_norm_eps)


def emulated_step_logits(shards, ids, caches):
    # Emulated decode entry: shared-residual hidden + vocab-parallel logits.
    # Vocab-parallel logits CONCAT in rank order (contiguous ascending vocab
    # ranges) — never a plain sum, which would collide column ranges.
    hidden = emulated_forward_hidden(shards, ids, caches, start_pos=caches[0].offset)
    ident = lambda o: o
    return mx.concatenate([s.logits(hidden) for s in shards], axis=-1)
