# SPDX-License-Identifier: Apache-2.0
# Qwen4 (qwen4_moe) vendored port for the pinned mlx-lm.
#
# Source: ml-explore/mlx-lm main, mlx_lm/models/qwen4_exp/{config,layers,
# model,checkpoint}.py (Apache-2.0, Apple Inc.). Adapted to the pinned
# mlx-lm layout: relative imports resolve against mlx_lm.models because the
# module is registered as mlx_lm.models.qwen4_moe (step3p7 pattern). The
# upstream indexed_attention Metal kernel (mlx_lm.kernels.sparse_attention)
# does not exist in the pinned build, so QSA selection always drives the
# gather (decode) and masked-SDPA (prefill) paths.
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from fusion_mlx.patches.qwen4.lastkv_blend import load_blend_params
from fusion_mlx.patches.qwen4.lastkv_zones import routed_attention

from .base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from .cache import ArraysCache, CacheList, KVCache
from .gated_delta import gated_delta_update, normalize_qk
from .switch_layers import SwitchGLU

logger = logging.getLogger(__name__)

__all__ = ["Model", "ModelArgs", "TextArgs"]

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1, _M2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
_PRIME_1 = 10007
_TOPK_KEY_BLOCK = 4096
_QUERY_BLOCK = 128


@dataclass
class TextArgs(BaseModelArgs):
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_parameters: dict[str, Any]
    eos_token_id: int | list[int]
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    hc_count: int
    hc_lowrank: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ple_embed_dim: int
    ple_layer_ids: list[int]
    ple_conv_kernel_size: int = 4
    seed: int = 1234
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4
    output_gate_type: str | None = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    sparse_attention: bool = True
    sparse_prefill_min_context: int = 32768
    sparse_prefill_fused: bool = False
    lastkv_chunk_size: int = 0
    lastkv_sink_tokens: int = 0
    lastkv_donor_layers: list[int] = field(default_factory=list)
    lastkv_alphas_path: str | None = None
    lastkv_use_cross_head_dual_donor: bool = False
    lastkv_use_dyn_adapter: bool = False
    lastkv_dyn_adapter_rank: int = 0
    lastkv_use_kv_adapter: bool = False
    lastkv_use_prev_chunk_blend: bool = False
    mtp: dict[str, Any] = field(default_factory=dict)
    mtp_num_hidden_layers: int = 0
    rope_theta: float = field(init=False)
    partial_rotary_factor: float = field(init=False)

    def __post_init__(self) -> None:
        self.rope_theta = float(self.rope_parameters["rope_theta"])
        self.partial_rotary_factor = float(
            self.rope_parameters.get("partial_rotary_factor", 1.0)
        )
        self.output_gate_type = self.output_gate_type or self.hidden_act
        if not self.layer_types:
            k = self.full_attention_interval
            self.layer_types = [
                "full_attention" if (i + 1) % k == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict[str, Any]
    text: TextArgs = field(init=False)

    def __post_init__(self) -> None:
        self.text = TextArgs.from_dict(self.text_config)


def _keep_last(x: mx.array, *, n: int, lengths: mx.array | None) -> mx.array:
    """The last `n` steps of `x`; a right padded row ends at its length."""
    if lengths is None:
        return mx.contiguous(x[:, -n:])
    positions = mx.clip(lengths, 0, x.shape[1] - n)[:, None] + mx.arange(n)
    if x.ndim == 3:
        positions = positions[..., None]
    return mx.take_along_axis(x, positions, axis=1)


class RMSNorm(nn.Module):
    """RMSNorm, optionally per `group_size` slice; `weight` holds the folded `1 + w`."""

    def __init__(self, dim: int, *, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones(dim)
        self.eps = eps
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        if self.group_size is None:
            return mx.fast.rms_norm(x, self.weight, eps=self.eps)
        shape = x.shape
        x = x.reshape(*shape[:-1], -1, self.group_size)
        x = mx.fast.rms_norm(x, None, eps=self.eps).reshape(shape)
        return x * self.weight


class RMSNormGated(nn.Module):
    """Gated RMSNorm; the checkpoint stores `weight` as is."""

    def __init__(self, dim: int, *, activation: str, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones(dim)
        self.eps = eps
        self.activation = activation

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        out = mx.fast.rms_norm(x, self.weight, eps=self.eps)
        return (out * act(gate.astype(mx.float32))).astype(x.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_v = args.linear_num_value_heads
        self.n_k = args.linear_num_key_heads
        self.dk = args.linear_key_head_dim
        self.dv = args.linear_value_head_dim
        self.key_dim = self.dk * self.n_k
        self.value_dim = self.dv * self.n_v
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        d = args.hidden_size

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv = nn.Linear(d, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(d, self.n_v, bias=False)
        self.in_proj_a = nn.Linear(d, self.n_v, bias=False)
        self.dt_bias = mx.ones(self.n_v)
        self.A_log = mx.zeros(self.n_v)
        self.norm = RMSNormGated(
            self.dv, activation=args.output_gate_type, eps=args.rms_norm_eps
        )
        self.out_proj = nn.Linear(self.value_dim, d, bias=False)

    def _process_chunk(
        self,
        qkv_chunk: mx.array,
        a_chunk: mx.array,
        b_chunk: mx.array,
        conv_state: mx.array,
        ssm_state: mx.array | None,
        mask: mx.array | None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        B, S_chunk = qkv_chunk.shape[:2]
        conv_in = mx.concatenate([conv_state, qkv_chunk], axis=1)
        new_conv_state = mx.contiguous(conv_in[:, -(self.conv_kernel_size - 1) :])
        conv_out = nn.silu(self.conv1d(conv_in))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S_chunk, self.n_k, self.dk)
        k = k.reshape(B, S_chunk, self.n_k, self.dk)
        v = v.reshape(B, S_chunk, self.n_v, self.dv)
        q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)

        out, new_ssm_state = gated_delta_update(
            q,
            k,
            v,
            a=a_chunk,
            b=b_chunk,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state=ssm_state,
            mask=mask,
            use_kernel=not self.training,
        )
        return out, new_conv_state, new_ssm_state

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        n_confirmed: int = 0,
    ) -> mx.array:
        B, S, _ = x.shape
        mixed_qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        conv_state = (
            cache[0]
            if (cache is not None and cache[0] is not None)
            else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
        )
        ssm_state = cache[1] if cache is not None else None

        if isinstance(mask, str):
            mask = None
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        if n_confirmed > 0 and n_confirmed < S:
            mask_c = mask[:, :n_confirmed] if mask is not None else None
            out_c, conv_c, ssm_c = self._process_chunk(
                mixed_qkv[:, :n_confirmed],
                a[:, :n_confirmed],
                b[:, :n_confirmed],
                conv_state,
                ssm_state,
                mask_c,
            )
            D = S - n_confirmed
            if cache is not None:
                cache.rollback_state = (conv_c, ssm_c)
            if D > 1:
                # Chain-of-K: per-position snapshots so a mid-chain reject
                # can restore the state after any accepted prefix.
                out_d_list = []
                cur_conv, cur_ssm = conv_c, ssm_c
                snap_list = []
                for i in range(D):
                    p = n_confirmed + i
                    mask_i = mask[:, p : p + 1] if mask is not None else None
                    out_i, cur_conv, cur_ssm = self._process_chunk(
                        mixed_qkv[:, p : p + 1],
                        a[:, p : p + 1],
                        b[:, p : p + 1],
                        cur_conv,
                        cur_ssm,
                        mask_i,
                    )
                    out_d_list.append(out_i)
                    if i < D - 1:
                        snap_list.append((cur_conv, cur_ssm))
                out_d = mx.concatenate(out_d_list, axis=1)
                conv_f, ssm_f = cur_conv, cur_ssm
                if cache is not None:
                    cache.rollback_state_list = snap_list
            else:
                mask_d = mask[:, n_confirmed:] if mask is not None else None
                out_d, conv_f, ssm_f = self._process_chunk(
                    mixed_qkv[:, n_confirmed:],
                    a[:, n_confirmed:],
                    b[:, n_confirmed:],
                    conv_c,
                    ssm_c,
                    mask_d,
                )
            out = mx.concatenate([out_c, out_d], axis=1)
        else:
            lengths = cache.lengths if cache is not None else None
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            conv_f = None
            if cache is not None:
                conv_f = _keep_last(
                    conv_input, n=self.conv_kernel_size - 1, lengths=lengths
                )
            conv_out = nn.silu(self.conv1d(conv_input))

            q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
            q = q.reshape(B, S, self.n_k, self.dk)
            k = k.reshape(B, S, self.n_k, self.dk)
            v = v.reshape(B, S, self.n_v, self.dv)

            q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)

            out, ssm_f = gated_delta_update(
                q,
                k,
                v,
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state=ssm_state,
                mask=mask,
                use_kernel=not self.training,
            )

        if cache is not None:
            cache[0] = conv_f
            cache[1] = ssm_f
            cache.advance(S)

        return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))


class QSAIndexer(nn.Module):
    """Select, per query, a budget of compressed key blocks."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.head_dim = args.indexer_head_dim
        self.token_budget = args.indexer_budget
        self.compress_ratio = args.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(
            args.hidden_size,
            (self.n_heads + args.indexer_kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        rotary_dim = int(args.head_dim * args.partial_rotary_factor)
        self.rope = nn.RoPE(rotary_dim, base=args.rope_theta)
        self.block_rope = nn.RoPE(
            rotary_dim, base=args.rope_theta, scale=self.compress_ratio
        )

    def _update_cache(self, raw_k: mx.array, cache: Any, pad: mx.array | None) -> int:
        S = raw_k.shape[1]
        r = self.compress_ratio
        prev = cache.size()
        start = prev - (r - 1)
        rows = raw_k
        if prev:
            if cache.keys.shape[-1] != self.head_dim or cache.values.shape[-1] != 0:
                raise ValueError(
                    "Incompatible Qwen4 QSA index cache; rebuild the prefix"
                )
            tail = slice(max(start, 0), prev)
            rows = mx.concatenate([cache.keys[:, 0, tail], rows], axis=1)
        if start < 0:
            rows = mx.pad(rows, [(0, 0), (-start, 0), (0, 0)])
        B, m, d = rows.shape
        windows = mx.as_strided(rows, (B, S, r, d), (m * d, d, d, 1))
        pooled = windows.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
        offset = start if pad is None else start - pad
        block_keys = self.rope(self.k_layernorm(pooled), offset=offset)
        # Only aligned windows are read. After any trim, an unfinished block
        # contains raw keys only, so pooling never consumes a previous block end.
        ends = mx.arange(prev + 1, prev + S + 1)
        if pad is not None:
            ends = ends - pad[:, None]
        packed = mx.where((ends % r == 0)[..., None], block_keys, raw_k)
        cache.update_and_fetch(packed[:, None], packed[:, None, :, :0])
        return prev + S

    def __call__(
        self, x: mx.array, cache: Any | None = None
    ) -> tuple[mx.array, mx.array] | None:
        B, S, _ = x.shape
        r = self.compress_ratio
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.head_dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
        raw_k = qk[..., split:].reshape(B, S, self.head_dim)

        offset = cache.offset if cache is not None else 0
        pad = getattr(cache, "left_padding", None)
        kv_len = (
            raw_k.shape[1] if cache is None else self._update_cache(raw_k, cache, pad)
        )

        if kv_len <= self.token_budget:
            return None

        n_blocks = kv_len // r
        if cache is None:
            blocks = raw_k[:, : n_blocks * r].reshape(B, n_blocks, r, self.head_dim)
            block_keys = blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
            block_keys = self.block_rope(self.k_layernorm(block_keys))
        else:
            if pad is None:
                block_keys = cache.keys[:, 0, r - 1 : n_blocks * r : r]
            else:
                ends = pad[:, None] + mx.arange(r - 1, n_blocks * r, r)
                ends = mx.minimum(ends, kv_len - 1)[..., None]
                block_keys = mx.take_along_axis(cache.keys[:, 0], ends, axis=1)

        q = self.q_layernorm(q).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset).astype(mx.float32)

        if isinstance(offset, int):
            n_complete = (offset + 1 + mx.arange(S)) // r
            all_visible = offset + 1 >= n_blocks * r
        else:
            q_pos = offset.reshape(-1, 1) + mx.arange(S)
            n_complete = mx.maximum(q_pos + 1, 0) // r
            all_visible = False
        n_complete = mx.broadcast_to(n_complete, (B, S))

        k = min(self.block_topk, n_blocks)
        step = n_blocks if S <= 16 else max(_TOPK_KEY_BLOCK, k)
        best = ids = None
        for s0 in range(0, n_blocks, step):
            kb = block_keys[:, s0 : s0 + step]
            if best is not None:
                kb = mx.depends(kb, best)
            scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
            scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)
            cols = mx.arange(s0, s0 + kb.shape[1])
            if not all_visible:
                scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
            cols = mx.broadcast_to(cols, scores.shape)
            if best is not None:
                scores = mx.concatenate([best, scores], axis=-1)
                cols = mx.concatenate([ids, cols], axis=-1)
            top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
            top = mx.stop_gradient(top)
            best = mx.take_along_axis(scores, top, axis=-1)
            ids = mx.take_along_axis(cols, top, axis=-1)

        ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
        if pad is not None:
            tok = tok + pad[:, None, None]
        picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (
            tok <= mx.arange(kv_len - S, kv_len)[:, None]
        )
        return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)


def _key_mask(tok: mx.array, valid: mx.array, kv_len: int) -> mx.array:
    B, S, _ = tok.shape
    tok = mx.where(valid, tok, kv_len)
    keep = mx.zeros((B, S, kv_len + 1), dtype=mx.bool_)
    return mx.put_along_axis(keep, tok, mx.array(True), axis=-1)[:, None, :, :kv_len]


class Attention(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        d = args.hidden_size
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(
            int(args.head_dim * args.partial_rotary_factor), base=args.rope_theta
        )
        self.indexer = QSAIndexer(args)
        self.sparse_attention = args.sparse_attention
        self.sparse_prefill_min_context = args.sparse_prefill_min_context
        # LastKV routed attention state; donor cache and per-consumer blend
        # params are wired by Model.make_cache for indexed_attention layers.
        self.lastkv_chunk = int(getattr(args, "lastkv_chunk_size", 0) or 0)
        self.lastkv_sink = int(getattr(args, "lastkv_sink_tokens", 0) or 0)
        self.lastkv_donor_kv = None
        self.lastkv_params = None

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        B, S, _ = x.shape
        kv_cache, idx_cache = (
            (cache[0], cache[1]) if cache is not None else (None, None)
        )
        offset = kv_cache.offset if kv_cache is not None else 0

        q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)

        if kv_cache is not None:
            k, v = kv_cache.update_and_fetch(k, v)

        selection = self.indexer(x, idx_cache)
        kv_len = k.shape[2]
        # Vendored port: no indexed_attention kernel. Sparse decode reads only
        # the picked keys via gather; sparse prefill uses the masked path.
        sparse = (
            selection is not None
            and self.sparse_attention
            and not self.training
            and S == 1
        )

        donor_kv = self.lastkv_donor_kv
        if donor_kv is not None and selection is not None:
            # LastKV routed attention: selected tokens are split by the
            # sliding_1c zone rule between this consumer's own KV (full
            # horizon in the correctness configuration) and the shared
            # donor-layer KV read through the blend adapter.
            if B != 1:
                raise ValueError("LastKV routed attention requires batch size 1")
            if self.lastkv_params is None:
                raise ValueError("LastKV consumer has no blend params loaded")
            q_r = q.transpose(0, 2, 1, 3)
            own_k = kv_cache.keys[0].transpose(1, 0, 2)
            own_v = kv_cache.values[0].transpose(1, 0, 2)
            if donor_kv.keys is None:
                # Donor layer has not run yet in this sequence's first step;
                # the empty pool spills every donor-zone token back to own.
                don_k = mx.zeros(
                    (0, own_k.shape[1], own_k.shape[-1]), dtype=own_k.dtype
                )
                don_v = mx.zeros_like(don_k)
            else:
                don_k = donor_kv.keys[0].transpose(1, 0, 2)
                don_v = donor_kv.values[0].transpose(1, 0, 2)
            # offset may be a python int (plain KVCache) or an mx.array
            # (engine cache wrappers); array arithmetic avoids a scalar
            # sync per layer per step in the engine path.
            end = kv_cache.offset
            q_pos = (mx.arange(S) + (end - S))[None, :]
            tok, valid = selection
            out = routed_attention(
                q_r,
                own_k,
                own_v,
                don_k,
                don_v,
                tok,
                valid,
                q_pos,
                self.lastkv_params,
                self.lastkv_chunk,
                self.lastkv_sink,
                donor_avail=don_k.shape[0],
            )
            kv_cache.keys = mx.depends(
                kv_cache.keys, (idx_cache.keys, idx_cache.values)
            )
            # routed_attention already returns (B, S, H, D): reshape only.
            out = out.reshape(B, S, -1)
            return self.o_proj(out * mx.sigmoid(gate))

        if sparse:
            keys, values = (
                (kv_cache.keys, kv_cache.values) if kv_cache is not None else (k, v)
            )
            out = self._sparse_attention(q, keys, values, *selection)
        else:
            if selection is not None:
                mask = _key_mask(*selection, kv_len)
            elif kv_cache is not None:
                kv_cache.keys = mx.depends(
                    kv_cache.keys, (idx_cache.keys, idx_cache.values)
                )
            out = scaled_dot_product_attention(
                q, k, v, cache=kv_cache, scale=self.scale, mask=mask
            )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _sparse_attention(
        self,
        q: mx.array,
        keys: mx.array,
        values: mx.array,
        tok: mx.array,
        valid: mx.array,
    ) -> mx.array:
        B, H, S, _ = q.shape
        if S == 1:
            T = keys.shape[2]
            first = mx.arange(0, B * self.n_kv_heads * T, T).reshape(B, -1, 1)
            rows = first + tok[:, :1]
            k = mx.take(keys.reshape(-1, keys.shape[-1]), rows, axis=0)
            v = mx.take(values.reshape(-1, values.shape[-1]), rows, axis=0)
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=valid[:, None]
            )
        G = H // self.n_kv_heads
        outs = []
        for s0 in range(0, S, _QUERY_BLOCK):
            s1 = min(S, s0 + _QUERY_BLOCK)
            idx = tok[0, s0:s1]
            if outs:
                idx = mx.depends(idx, outs[-1])
            mask = valid[0, s0:s1, None, None]
            out = []
            for g in range(self.n_kv_heads):
                k = mx.take(keys[0, g], idx, axis=0)[:, None]
                v = mx.take(values[0, g], idx, axis=0)[:, None]
                qg = q[0, g * G : (g + 1) * G, s0:s1].transpose(1, 0, 2)[:, None]
                out.append(
                    mx.fast.scaled_dot_product_attention(
                        qg, k, v, scale=self.scale, mask=mask
                    )
                )
            outs.append(mx.concatenate(out, axis=2)[:, 0])
        return mx.concatenate(outs, axis=0).transpose(1, 0, 2)[None]


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(
            input_dims=args.hidden_size,
            hidden_dims=args.moe_intermediate_size,
            num_experts=args.num_experts,
        )
        self.shared_expert = MLP(args.hidden_size, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(args.hidden_size, 1, bias=False)
        # #2106: footprint telemetry handle; layer_idx attached by
        # DecoderLayer. -1 until then (accumulate is skipped). Absolute
        # import: this vendored file is loaded via spec_from_file_location
        # with __package__="mlx_lm.models", so a relative import escapes
        # fusion_mlx and silently disables telemetry on every real load.
        self.layer_idx = -1
        try:
            from fusion_mlx.expert_footprint import get_expert_footprint

            self._footprint = get_expert_footprint()
            self._footprint.register_layer(args.num_experts)
        except Exception:
            self._footprint = None

    def __call__(self, x: mx.array) -> mx.array:
        logits = self.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        idx = mx.stop_gradient(idx)
        # #2106: GPU-side expert histogram for verify cycles only; no host
        # sync here. layer_idx is attached by DecoderLayer after init.
        if getattr(self, "_footprint", None) is not None and self.layer_idx >= 0:
            self._footprint.accumulate(self.layer_idx, idx)
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
        return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, *, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _ngram_multipliers(*, vocab_size: int, ngram_size: int, seed: int) -> list[int]:
    half = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    return [
        2 * (_splitmix64((seed + _GAMMA * (i + 1)) & _MASK64) % half) + 1
        for i in range(ngram_size)
    ]


class NGramEmbedding(nn.Module):
    """N-gram hash tables, one per head (~51B parameters)."""

    def __init__(self, args: TextArgs, *, ple_layer_index: int):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = (
            args.eos_token_id[0]
            if isinstance(args.eos_token_id, list)
            else args.eos_token_id
        )
        head_dim = args.ple_embed_dim // self.ngram_heads

        sizes, offsets, total = [], [], 0
        for h in range(self.ngram_heads):
            g = ple_layer_index * self.ngram_heads + h
            s = _nth_prime_after(args.ngram_vocab_size_base - 1, count=g + 1)
            sizes.append(s)
            offsets.append(total)
            total += s
        self.head_vocab_sizes = sizes
        self.ngram_embedding = [nn.Embedding(s, head_dim) for s in sizes]

        mults = _ngram_multipliers(
            vocab_size=args.vocab_size,
            ngram_size=self.ngram_size,
            seed=args.seed + _PRIME_1 * ple_layer_index,
        )
        self._mults = mx.array(mults, dtype=mx.int64)
        self._sizes = mx.array(sizes, dtype=mx.int64)
        self._offsets = mx.array(offsets, dtype=mx.int64)

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        n, eos = self.ngram_size, self.eos_token_id
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos

        tokens = self._ngram_tokens(history.astype(mx.int64))

        mixed = tokens[0] * self._mults[0]
        rows = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            lo = (s - 1) * self.heads_per_ngram
            rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        rows = mx.concatenate(rows, axis=-1)

        return mx.concatenate(
            [table(rows[..., h]) for h, table in enumerate(self.ngram_embedding)],
            axis=-1,
        )

    def _ngram_tokens(self, history: mx.array) -> list[mx.array]:
        n, eos = self.ngram_size, self.eos_token_id
        new = history.shape[1] - (n - 1)
        tokens = [history[:, n - 1 :], history[:, n - 2 : n - 2 + new]]
        for s in range(2, n):
            older = history[:, n - 1 - s : n - 1 - s + new]
            tokens.append(mx.where(tokens[-1] == eos, eos, older))
        return tokens


class PLELayer(nn.Module):
    def __init__(self, args: TextArgs, *, ple_layer_index: int):
        super().__init__()
        self.d = args.hidden_size
        self.hc = args.hc_count
        hc_dim = self.d * self.hc
        self.ple_embedding = NGramEmbedding(args, ple_layer_index=ple_layer_index)
        k = args.ple_conv_kernel_size
        dilation = args.ngram_size
        self.short_conv_state_len = (k - 1) * dilation
        self.key_proj = nn.Linear(args.ple_embed_dim, hc_dim, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, self.d, bias=False)
        self.norm_key = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.norm_query = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_dim,
            hc_dim,
            kernel_size=k,
            groups=hc_dim,
            dilation=dilation,
            bias=False,
        )

    def __call__(
        self,
        hidden: mx.array,
        ids: mx.array,
        cache: Any | None = None,
        *,
        mask: mx.array | None = None,
    ) -> mx.array:
        if mask is not None:
            ids = mx.where(mask, ids, self.ple_embedding.eos_token_id)
        emb = self.ple_embedding(ids, cache)

        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(*key.shape[:-1], self.hc, self.d)
        value = self.value_proj(emb)
        query = self.norm_query(hidden)
        query = query.reshape(*query.shape[:-1], self.hc, self.d)

        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = mx.sigmoid(gate) * value[..., None, :]
        gated = gated.reshape(*gated.shape[:-2], -1)
        if mask is not None:
            gated = mx.where(mask[..., None], gated, 0)

        return gated + self._short_conv(self.norm_conv(gated), cache)

    def _short_conv(self, x: mx.array, cache: Any | None) -> mx.array:
        n = self.short_conv_state_len
        state = (
            cache[2]
            if (cache is not None and cache[2] is not None)
            else mx.zeros((x.shape[0], n, x.shape[-1]), dtype=x.dtype)
        )
        full = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[2] = _keep_last(full, n=n, lengths=cache.lengths)
        return nn.silu(self.conv1d(full))

    def forward_split(
        self,
        hidden: mx.array,
        ids: mx.array,
        cache: Any | None,
        mask: mx.array | None,
        n_confirmed: int,
    ) -> tuple[mx.array, list | None, list | None]:
        # MTP verify path: process the confirmed chunk, snapshot the
        # mutable slots (2 = short-conv context, 3 = ngram history), then
        # run draft positions one by one with a snapshot after each, so a
        # mid-chain reject can restore PLE state after any accepted
        # prefix. Slot snapshots are safe to keep: cache slots are
        # replaced, never mutated in place.
        S = hidden.shape[1]
        D = S - n_confirmed

        def _run(start: int, end: int) -> mx.array:
            m = mask[:, start:end] if mask is not None else None
            return self(hidden[:, start:end], ids[:, start:end], cache, mask=m)

        out_c = _run(0, n_confirmed)
        conf_snap = [(2, cache[2]), (3, cache[3])] if cache is not None else None
        if D == 1:
            out_d = _run(n_confirmed, S)
            return mx.concatenate([out_c, out_d], axis=1), conf_snap, None

        outs = []
        snaps = []
        for i in range(D):
            p = n_confirmed + i
            outs.append(_run(p, p + 1))
            if i < D - 1 and cache is not None:
                snaps.append([(2, cache[2]), (3, cache[3])])
        return mx.concatenate([out_c] + outs, axis=1), conf_snap, snaps


class GatedResidual(nn.Module):
    def __init__(self, args: TextArgs, *, use_combine: bool = True):
        super().__init__()
        self.hc = args.hc_count
        self.d = args.hidden_size
        self.lowrank = args.hc_lowrank
        self.use_combine = use_combine
        hc_dim = self.hc * self.d
        self.hc_norm = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        down = self.lowrank + (self.hc if use_combine else 0)
        self.input_mix_weight_down = nn.Linear(hc_dim, down, bias=False)
        self.input_mix_weight_up = nn.Linear(self.lowrank, hc_dim, bias=False)

    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w = nn.silu(down[..., : self.lowrank] / self.hc)
        w = mx.sigmoid(self.input_mix_weight_up(w))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
        if not self.use_combine:
            return mixed
        inject = 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc)
        return mixed, inject


def _inject(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, *, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = SparseMoeBlock(args)
        self.mlp.layer_idx = layer_idx
        if layer_idx + 1 in args.ple_layer_ids:
            ple_index = args.ple_layer_ids.index(layer_idx + 1)
            self.ple = PLELayer(args, ple_layer_index=ple_index)
        else:
            self.ple = None
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)

    def __call__(
        self,
        h: mx.array,
        *,
        mask: mx.array | str | None,
        conv_mask: mx.array | None,
        cache: Any | None,
        ids: mx.array,
        n_confirmed: int = 0,
    ) -> mx.array:
        if self.ple is not None:
            if n_confirmed > 0 and n_confirmed < h.shape[1]:
                ple_out, ple_conf_snap, ple_snaps = self.ple.forward_split(
                    h, ids, cache, conv_mask, n_confirmed
                )
                if cache is not None:
                    cache.rollback_ple_state = ple_conf_snap
                    cache.rollback_ple_state_list = ple_snaps
                h = h + ple_out
            else:
                h = h + self.ple(h, ids, cache, mask=conv_mask)

        x, inject = self.attn_hyper_connection(h)
        if self.layer_type == "linear_attention":
            if n_confirmed:
                x = self.linear_attn(x, conv_mask, cache, n_confirmed=n_confirmed)
            else:
                x = self.linear_attn(x, conv_mask, cache)
        else:
            x = self.self_attn(x, mask, cache)
        h = _inject(h, x, inject)

        x, inject = self.mlp_hyper_connection(h)
        return _inject(h, self.mlp(x), inject)


# --- checkpoint sanitize (from mlx_lm/models/qwen4_exp/checkpoint.py) ---

_FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)

_NGRAM_CONSTANTS = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.")


def _check_ngram_constant(model, key: str, value: mx.array) -> None:
    layer = int(key.split(".layers.")[1].split(".")[0])
    table = model.model.layers[layer].ple.ple_embedding
    rebuilt = {
        "layer_multipliers": table._mults,
        "ngram_heads_vocab_sizes": table._sizes,
        "ngram_heads_offsets": table._offsets,
    }[key.rsplit(".", 1)[1]]
    if not mx.array_equal(rebuilt, value.astype(rebuilt.dtype)):
        raise ValueError(
            f"{key}: the n-gram hash constants rebuilt from the config do "
            f"not match the checkpoint ({rebuilt.tolist()} vs "
            f"{value.tolist()}); check `seed` and the hash parameters"
        )


def _merge_linears(
    weights: dict[str, mx.array], parts: list[str], *, target: str
) -> None:
    for name in ("weight", "scales", "biases"):
        keys = [f"{p}.{name}" for p in parts]
        if all(k in weights for k in keys):
            weights[f"{target}.{name}"] = mx.concatenate(
                [weights.pop(k) for k in keys], axis=-2
            )


def _split_rows(shards: list[mx.array], sizes: list[int]) -> list[mx.array]:
    rows = shards[0].shape[0]
    tables, start = [], 0
    for size in sizes:
        end = start + size
        first, last = start // rows, (end - 1) // rows
        pieces = [
            s[max(start - i * rows, 0) : min(end - i * rows, rows)]
            for i, s in enumerate(shards[first : last + 1], first)
        ]
        tables.append(mx.concatenate(pieces))
        start = end
    return tables


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    fold = any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in weights
    )

    # The n-gram tables carry a single scalar semantic scale. The tables
    # stay quantized, so fold it into the affine factors instead:
    # (x * s + b) * ws == x * (s * ws) + b * ws.
    weights = dict(weights)
    for k in [k for k in weights if k.endswith("ngram_embedding.weight_scale")]:
        ws = weights.pop(k)
        p = k[: -len("weight_scale")]
        # Only the affine factors scale; the packed U32 weight stays raw
        # (x * s + b) * ws == x * (s * ws) + b * ws.
        for q in [q for q in weights if q.startswith(p)]:
            if q.endswith(("scales", "biases")):
                weights[q] = weights[q] * ws

    out = {}
    text_args = getattr(getattr(model, "args", None), "text", None)
    mtp_layers = int(getattr(text_args, "mtp_num_hidden_layers", 0) or 0) or len(
        getattr(text_args, "mtp", None) or {}
    )
    for k, v in weights.items():
        # The vision tower is not part of this text-only port (P4 cancelled:
        # upstream qwen4_exp is text-only too). The MTP head tensors ship
        # natively under the mtp.* prefix and match the MTPHead tree path,
        # so they pass through untouched (fold-one / block_inject merge
        # below apply to them exactly as to the backbone). When the config
        # declares no MTP head (the Preview checkpoint omits the mtp block
        # and the engine load path never injects one), the tensors have no
        # module to land in and strict load_weights would reject them —
        # drop them instead.
        if k.startswith(("model.visual.", "visual.", "vision_tower.")):
            continue
        if mtp_layers < 1 and k.startswith("mtp."):
            continue

        if k.startswith("model.language_model."):
            k = "model." + k[len("model.language_model.") :]
        elif k.startswith("language_model."):
            k = k[len("language_model.") :]

        if k.endswith(_NGRAM_CONSTANTS):
            _check_ngram_constant(model, k, v)
            continue

        k = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1.", k)

        if k.endswith("mlp.experts.gate_up_proj"):
            base = k[: -len("experts.gate_up_proj")]
            mid = v.shape[-2] // 2
            out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if k.endswith("mlp.experts.down_proj"):
            base = k[: -len("experts.down_proj")]
            out[base + "switch_mlp.down_proj.weight"] = v
            continue

        if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        if fold and k.endswith(_FOLD_ONE):
            v = 1.0 + v
        out[k] = v

    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down"
        _merge_linears(out, [down, p + "block_inject_weight"], target=down)

    for k in [k for k in out if k.endswith("ngram_embedding.shards.0.weight")]:
        p = k[: -len("shards.0.weight")]
        n = sum(q.startswith(p + "shards.") and q.endswith(".weight") for q in out)
        layer = int(k.split(".layers.")[1].split(".")[0])
        sizes = model.model.layers[layer].ple.ple_embedding.head_vocab_sizes
        for name in ("weight", "scales", "biases"):
            if f"{p}shards.0.{name}" in out:
                shards = [out.pop(f"{p}shards.{i}.{name}") for i in range(n)]
                for h, table in enumerate(_split_rows(shards, sizes)):
                    out[f"{p}{h}.{name}"] = table

    return out


# --- model (from mlx_lm/models/qwen4_exp/model.py) ---


class Qwen4MoeModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        if "full_attention" in args.layer_types:
            self.first_attention = args.layer_types.index("full_attention")
        elif "indexed_attention" in args.layer_types:
            # LastKV Preview: no full_attention layers; the first
            # indexed_attention consumer drives causal mask creation.
            self.first_attention = args.layer_types.index("indexed_attention")
        else:
            raise ValueError("no attention layers in layer_types")
        self.first_linear = args.layer_types.index("linear_attention")
        self._lastkv_donor_layers = list(getattr(args, "lastkv_donor_layers", []) or [])
        self._lastkv_alphas_path = getattr(args, "lastkv_alphas_path", None)

    def __call__(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        return_hidden: bool = False,
        n_confirmed: int = 0,
    ) -> mx.array:
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)

        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])

        h = mx.tile(h, (1, 1, self.hc))
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(
                h,
                mask=mask,
                conv_mask=conv_mask,
                cache=c,
                ids=ids,
                n_confirmed=n_confirmed,
            )
        # The MTP draft head re-enters at full hc-bundle width, so it needs
        # the pre-mixer state; the mixer output is the lm_head input.
        pre_mixer = h
        out = self.hyper_connection_mixer(h)
        if return_hidden:
            return out, pre_mixer
        return out


class Model(nn.Module):
    _fusion_kv_layout = "qsa-packed-v2"

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4MoeModel(args.text)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )
        # Native MTP head: the checkpoint ships mtp.* tensors inline, so the
        # head is part of the module tree and the standard load path
        # (sanitize -> per-path quantize -> load_weights) fills it. No
        # sidecar file is involved.
        mtp_cfg = getattr(args.text, "mtp", None) or {}
        mtp_layers = int(mtp_cfg.get("num_hidden_layers", 0) or 0) or int(
            getattr(args.text, "mtp_num_hidden_layers", 0) or 0
        )
        if mtp_layers >= 1:
            self.mtp = MTPHead(_build_mtp_text_args(args.text))

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        return_hidden: bool = False,
        n_confirmed: int = 0,
    ) -> mx.array:
        out, pre_mixer = self.model(
            inputs,
            cache,
            input_embeddings,
            return_hidden=True,
            n_confirmed=n_confirmed,
        )
        if self.args.text.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(out)
        else:
            logits = self.lm_head(out)
        if return_hidden:
            return logits, pre_mixer
        return logits

    def mtp_forward(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        mtp_cache: list[Any] | None = None,
        return_hidden: bool = False,
    ) -> Any:
        head = getattr(self, "mtp", None)
        if head is None:
            raise ValueError("MTP head not attached; run inject_qwen4_mtp first")
        out = head(
            hidden_states,
            next_token_ids,
            self.model.embed_tokens,
            mtp_cache,
            return_hidden=return_hidden,
        )
        if return_hidden:
            out, head_hidden = out
        else:
            head_hidden = None
        if self.args.text.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(out)
        else:
            logits = self.lm_head(out)
        if return_hidden:
            return logits, head_hidden
        return logits

    def make_mtp_cache(self) -> list[Any]:
        head = getattr(self, "mtp", None)
        if head is None:
            raise ValueError("MTP head not attached; run inject_qwen4_mtp first")
        caches = []
        for layer in head.layers:
            if layer.layer_type == "full_attention":
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                caches.append(ArraysCache(2))
        return caches

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return sanitize(self, weights)

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool]:
        def predicate(path: str, _: nn.Module) -> bool:
            return not path.endswith("mlp.gate")

        return predicate

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def _fusion_checkpoint_cache(self, cache, *, to_disk, expected_tokens=None):
        # Disconnect snapshots have no paged namespace. Keep both lanes full
        # width on disk for rollback. Legacy readers use only raw non-ends
        # and pooled ends, so the same vector serves both lanes there.
        result = list(cache)
        d = self.args.text.indexer_head_dim
        r = self.args.text.indexer_compress_ratio
        if len(result) != len(self.layers):
            raise ValueError("Unexpected Qwen4 checkpoint layer count")
        if expected_tokens is not None and (
            type(expected_tokens) is not int or expected_tokens < 0
        ):
            raise ValueError("Invalid Qwen4 checkpoint token offset")
        for i, layer in enumerate(self.layers):
            if layer.layer_type != "full_attention":
                continue
            main, index = result[i][0], result[i][1]
            if (
                type(index.offset) is not int
                or index.offset < 0
                or type(main.offset) is not int
                or main.offset != index.offset
                or (expected_tokens is not None and index.offset != expected_tokens)
            ):
                raise ValueError("Inconsistent Qwen4 checkpoint token offsets")
            main_keys, main_values = main.keys_and_values()
            if (
                main_keys.ndim != 4
                or main_values.ndim != 4
                or main_keys.shape != main_values.shape
                or main_keys.shape[0] != 1
                or main_keys.shape[2] != index.offset
            ):
                raise ValueError("Inconsistent Qwen4 main checkpoint tensors")
            keys, values = index.keys_and_values()
            if (
                keys.ndim != 4
                or values.ndim != 4
                or keys.shape[:3] != (1, 1, index.offset)
                or values.shape[:3] != (1, 1, index.offset)
            ):
                raise ValueError("Inconsistent Qwen4 index checkpoint tensors")
            widths = (keys.shape[-1], values.shape[-1])
            if widths == (d, 0):
                if not to_disk:
                    continue
                values = keys
            elif widths == (d, d) and not to_disk:
                ends = (mx.arange(index.offset) % r == r - 1)[:, None]
                keys = mx.where(ends, values, keys)
                values = values[..., :0]
            else:
                raise ValueError(
                    f"Incompatible Qwen4 checkpoint index widths: {widths}"
                )
            result[i] = CacheList(
                main, KVCache.from_state((keys, values, index.offset))
            )
        return result

    def make_cache(self) -> list[Any]:
        inner = getattr(self, "model", self)
        donor_layers = list(getattr(inner, "_lastkv_donor_layers", []) or [])
        lastkv_on = False
        for layer in self.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and attn.lastkv_chunk > 0:
                lastkv_on = True
        if not lastkv_on:
            caches = []
            for layer in self.layers:
                if layer.layer_type == "full_attention":
                    caches.append(CacheList(KVCache(), KVCache()))
                else:
                    caches.append(ArraysCache(2 if layer.ple is None else 4))
            return caches
        # LastKV Preview layout: indexed_attention layers get a real KV pair;
        # the donor layer's KV cache is shared read-only with the consumers.
        caches: list[Any] = []
        donor_kv = None
        alphas_path = getattr(inner, "_lastkv_alphas_path", None)
        consumers = [
            i
            for i, layer in enumerate(self.layers)
            if layer.layer_type == "indexed_attention" and i not in donor_layers
        ]
        params = load_blend_params(alphas_path, consumers) if alphas_path else None
        for i, layer in enumerate(self.layers):
            if layer.layer_type == "linear_attention":
                caches.append(ArraysCache(2 if layer.ple is None else 4))
                continue
            caches.append(CacheList(KVCache(), KVCache()))
            if i in donor_layers:
                donor_kv = caches[i][0]
        for i, layer in enumerate(self.layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None and i not in donor_layers:
                attn.lastkv_donor_kv = donor_kv
                attn.lastkv_params = params[i] if params else None
                logger.info("wired LastKV consumer layer %d to donor cache", i)
        return caches


# --- MTP head (native mtp.* tensors in the checkpoint; P3) ---


def _build_mtp_text_args(args: TextArgs) -> TextArgs:
    import dataclasses

    mtp_cfg = getattr(args, "mtp", None) or {}
    layer_types = list(mtp_cfg.get("layer_types") or ["full_attention"])
    out = dataclasses.replace(
        args,
        layer_types=layer_types,
        num_hidden_layers=len(layer_types),
        ple_layer_ids=[],
    )
    # rope_theta is init=False (derived from rope_parameters), assign directly
    out.rope_theta = mtp_cfg.get("rope_theta", args.rope_theta)
    return out


class MTPHead(nn.Module):
    """Single-layer draft head mirroring the backbone block structure.

    fc_embedding / fc_hidden project the embedding and the backbone hidden
    state into the draft residual stream; the merged streams then run one
    full-attention DecoderLayer (same class as the backbone) and the
    top-level mixer, and the backbone lm_head produces the draft logits.
    """

    def __init__(self, args: TextArgs):
        super().__init__()
        d = args.hidden_size
        self.hc = args.hc_count
        hc_dim = self.hc * d
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        # Checkpoint shapes (not symmetric): the embedding-side norm runs
        # over raw hidden_size before fc, the hidden-side norm over the
        # hc-expanded bundle (hc_count * hidden_size) with per-stream groups.
        self.pre_fc_norm_embedding = RMSNorm(d, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(hc_dim, group_size=d, eps=args.rms_norm_eps)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)

    def __call__(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        embed_tokens: Any,
        mtp_cache: list[Any] | None = None,
        return_hidden: bool = False,
    ) -> Any:
        # hidden_states is the backbone PRE-mixer hc-expanded state
        # (B, S, hc_count * hidden_size): the mixer collapses the streams,
        # the draft head must re-enter the layer at full bundle width.
        e = embed_tokens(next_token_ids)
        embedding = self.fc_embedding(self.pre_fc_norm_embedding(e))
        shape = hidden_states.shape
        branches = self.pre_fc_norm_hidden(hidden_states).reshape(
            *shape[:-1], self.hc, shape[-1] // self.hc
        )
        branches = self.fc_hidden(branches)
        h = (branches + embedding[..., None, :]).reshape(*shape[:-1], -1)
        caches = mtp_cache if mtp_cache is not None else [None] * len(self.layers)
        for layer, c in zip(self.layers, caches):
            # Draft path is decode-only (S == 1): the causal constraint is
            # trivially satisfied, no mask needed.
            h = layer(h, mask=None, conv_mask=None, cache=c, ids=next_token_ids)
        out = self.hyper_connection_mixer(h)
        if return_hidden:
            # Chain-of-K re-enters the head at bundle width, so the hidden
            # handed back must be the PRE-mixer state — same contract as
            # the backbone's return_hidden. The mixer output (post-mixer,
            # hidden_size) is logits-side only; feeding it back crashes on
            # the (1,1,hidden) vs (hc*hidden,) norm broadcast.
            return out, h
        return out


def _resolve_text_args(model: Any) -> TextArgs:
    args = getattr(model, "args", None)
    text = getattr(args, "text", None)
    if text is not None:
        return text
    inner = getattr(model, "model", None)
    inner_args = getattr(inner, "args", None)
    if inner_args is not None:
        return inner_args
    raise ValueError("cannot resolve TextArgs from model for MTP injection")


def inject_qwen4_mtp(
    model: Any,
    mtp_sidecar: str | Path | None = None,
    *,
    allow_random_init: bool = False,
) -> bool:
    """Attach the native qwen4 MTP head to a loaded Model.

    The MTP tensors ship inside the main checkpoint (``mtp.*`` prefix), so
    the head is built by ``Model.__init__`` and filled by the standard load
    path. This hook therefore only verifies the native head is present; it
    falls back to a random-init head solely for unit-test wiring probes.
    """
    if mtp_sidecar is not None:
        logger.warning(
            "[qwen4-mtp] mtp_sidecar ignored: qwen4 MTP weights ship in the "
            "main checkpoint"
        )
    text_args = _resolve_text_args(model)
    mtp_cfg = getattr(text_args, "mtp", None) or {}
    num_layers = int(mtp_cfg.get("num_hidden_layers", 0) or 0) or int(
        getattr(text_args, "mtp_num_hidden_layers", 0) or 0
    )
    if num_layers < 1:
        logger.info("[qwen4-mtp] config has no MTP layers; skipping injection")
        return False
    if getattr(model, "mtp", None) is not None:
        logger.info("[qwen4-mtp] native MTP head present with checkpoint weights")
        # BatchGenerator and the scheduler's per-request router gate MTP
        # decode on this per-instance marker (same contract as the qwen3.5
        # vendored model); without it the router downgrades qwen4 to n-gram
        # suffix even after a successful dispatch injection.
        model._fusion_mlx_mtp_decode_enabled = True
        return True
    if not allow_random_init:
        logger.warning(
            "[qwen4-mtp] no native MTP head on the loaded model and "
            "allow_random_init=False; refusing to ship a random-init head"
        )
        return False

    model.mtp = MTPHead(_build_mtp_text_args(text_args))
    mx.eval(model.mtp.parameters())
    model._fusion_mlx_mtp_decode_enabled = True
    logger.warning("[qwen4-mtp] RANDOM-init MTP head (accept ~0%%); test-only path")
    return True


def validate_qwen4_mtp(model: Any) -> bool:
    text_args = _resolve_text_args(model)
    mtp_cfg = getattr(text_args, "mtp", None) or {}
    num = int(mtp_cfg.get("num_hidden_layers", 0) or 0) or int(
        getattr(text_args, "mtp_num_hidden_layers", 0) or 0
    )
    return num >= 1
