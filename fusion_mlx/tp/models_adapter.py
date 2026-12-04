# SPDX-License-Identifier: Apache-2.0
"""Model adapter: weave TP primitives into transformer blocks.

Minimal M1 wiring for Attention / MLP / Embedding over the column/row
parallel layers — the integration seam the scheduler will call into at M2.
Model-specific traps are locked here (review rounds 3-4):

- Qwen3 per-head q_norm/k_norm: replicated (head_dim,) vectors, never split.
- Qwen2.5 q/k/v_proj bias: column-parallel (splits axis 0); o/down bias is
  added post-all_sum by the native row layer (replicated full size).
- GQA with n_kv_heads < tp_size: k/v_proj stay REPLICATED (full width,
  tp-1 semantics) and only q_proj splits — every rank then computes the
  same K/V, zero extra comm, correct attention over the q-head shard.
- Quantized embed_tokens + tie_word_embeddings: lm_head goes through
  embed.as_linear() with the SAME shard widths the manifest recorded; the
  vocab-parallel consumer reads exactly local_vocab logit columns per rank.

tp_size == 1 (group None or singleton) builds plain dense layers — the
zero-overhead original path; forward reduces to standard math.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TPModelConfig:
    num_layers: int
    hidden: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    inter: int
    vocab: int
    tie_word_embeddings: bool = False
    quant_mode: str | None = None
    group_size: int | None = None
    bits: int | None = None


@dataclass(frozen=True)
class BlockGeometry:
    # Per-rank geometry for one transformer block at a given tp_size.
    q_heads_local: int
    kv_heads_local: int
    kv_sharded: bool  # False => k/v_proj replicated full width
    q_out_local: int
    kv_out_local: int  # full kv_out when replicated
    inter_local: int


def block_geometry(cfg: TPModelConfig, tp_size: int) -> BlockGeometry:
    if cfg.num_heads % tp_size != 0:
        raise ValueError(
            f"num_heads {cfg.num_heads} not divisible by tp_size {tp_size}"
        )
    q_out_local = (cfg.num_heads // tp_size) * cfg.head_dim
    inter_local = cfg.inter // tp_size
    if cfg.inter % tp_size != 0:
        raise ValueError(f"inter {cfg.inter} not divisible by tp_size {tp_size}")
    if cfg.num_kv_heads % tp_size == 0:
        # Shard k/v heads alongside q heads.
        return BlockGeometry(
            q_heads_local=cfg.num_heads // tp_size,
            kv_heads_local=cfg.num_kv_heads // tp_size,
            kv_sharded=True,
            q_out_local=q_out_local,
            kv_out_local=(cfg.num_kv_heads // tp_size) * cfg.head_dim,
            inter_local=inter_local,
        )
    # GQA fallback: replicate k/v, shard only q (n_kv_heads < tp_size).
    if cfg.num_kv_heads < 1:
        raise ValueError(f"invalid num_kv_heads {cfg.num_kv_heads}")
    logger.info(
        "tp: n_kv_heads %d < tp %d -> k/v_proj replicated, only q_proj sharded",
        cfg.num_kv_heads,
        tp_size,
    )
    return BlockGeometry(
        q_heads_local=cfg.num_heads // tp_size,
        kv_heads_local=cfg.num_kv_heads,
        kv_sharded=False,
        q_out_local=q_out_local,
        kv_out_local=cfg.num_kv_heads * cfg.head_dim,
        inter_local=inter_local,
    )


class TPAttention:
    # Column q (and k/v when sharded), Row o. q_norm/k_norm live OUTSIDE
    # this class — they are replicated per-head vectors owned by the caller.
    def __init__(self, cfg: TPModelConfig, tp_rank: int, tp_size: int, group=None):
        from .parallel_linear import ColumnParallelLinear, RowParallelLinear

        geo = block_geometry(cfg, tp_size)
        self.geo = geo
        self.tp_size = tp_size
        kv_kwargs = dict(
            quant_mode=cfg.quant_mode, bits=cfg.bits, group_size=cfg.group_size
        )
        self.q_proj = ColumnParallelLinear(
            cfg.hidden, cfg.num_heads * cfg.head_dim, tp_rank, tp_size, **kv_kwargs
        )
        if geo.kv_sharded:
            self.k_proj = ColumnParallelLinear(
                cfg.hidden,
                cfg.num_kv_heads * cfg.head_dim,
                tp_rank,
                tp_size,
                **kv_kwargs,
            )
            self.v_proj = ColumnParallelLinear(
                cfg.hidden,
                cfg.num_kv_heads * cfg.head_dim,
                tp_rank,
                tp_size,
                **kv_kwargs,
            )
        else:
            # Replicated full-width dense/quantized k/v (tp=1 semantics).
            self.k_proj = None
            self.v_proj = None
        self.o_proj = RowParallelLinear(
            cfg.num_heads * cfg.head_dim, cfg.hidden, tp_rank, tp_size, **kv_kwargs
        )
        self._group = group
        self._kv_kwargs = kv_kwargs

    def make_layers(self):
        import mlx.nn as nn

        layers = {
            "q_proj": self.q_proj.make_layer(self._group),
            "o_proj": self.o_proj.make_layer(self._group),
        }
        if self.geo.kv_sharded:
            layers["k_proj"] = self.k_proj.make_layer(self._group)
            layers["v_proj"] = self.v_proj.make_layer(self._group)
        else:
            hidden = layers["q_proj"]
            in_dim = hidden.weight.shape[-1] if not hasattr(hidden, "scales") else None
            # Dense fallback only: replicated k/v use plain Linear sized off
            # the q layer's input dims; quantized replicated k/v are wired
            # by the loader with the model's quant config.
            layers["k_proj"] = nn.Linear(in_dim, self.geo.kv_out_local, bias=False)
            layers["v_proj"] = nn.Linear(in_dim, self.geo.kv_out_local, bias=False)
        return layers

    @staticmethod
    def forward(
        layers,
        x,
        num_q_heads_local: int,
        num_kv_heads_local: int,
        head_dim: int,
        scale: float | None = None,
    ):
        # Causal SDPA over the LOCAL q heads (k/v may be replicated full
        # width under GQA fallback). Rotary and per-head q/k norms stay
        # with the caller — applied to x/q BEFORE this point on the local
        # shard, so this math is rank-generic.
        import mlx.core as mx

        b, s, _ = x.shape
        q = (
            layers["q_proj"](x)
            .reshape(b, s, num_q_heads_local, head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            layers["k_proj"](x)
            .reshape(b, s, num_kv_heads_local, head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            layers["v_proj"](x)
            .reshape(b, s, num_kv_heads_local, head_dim)
            .transpose(0, 2, 1, 3)
        )
        if num_q_heads_local != num_kv_heads_local:
            rep = num_q_heads_local // num_kv_heads_local
            k = mx.repeat(k, rep, axis=1)
            v = mx.repeat(v, rep, axis=1)
        sc = scale if scale is not None else head_dim**-0.5
        scores = (q @ k.transpose(0, 1, 3, 2)) * sc
        mask = mx.tril(mx.ones((s, s), mx.float32))
        scores = mx.where(mask.astype(mx.bool_), scores, mx.array(-mx.inf))
        out = mx.softmax(scores, axis=-1) @ v
        out = out.transpose(0, 2, 1, 3).reshape(b, s, num_q_heads_local * head_dim)
        return layers["o_proj"](out)


class TPMLP:
    # SwiGLU: gate/up column-parallel, down row-parallel -> exactly ONE
    # all_sum per MLP (inside down_proj's row layer).
    def __init__(self, cfg: TPModelConfig, tp_rank: int, tp_size: int, group=None):
        from .parallel_linear import ColumnParallelLinear, RowParallelLinear

        if cfg.inter % tp_size != 0:
            raise ValueError(f"inter {cfg.inter} not divisible by tp_size {tp_size}")
        kwargs = dict(
            quant_mode=cfg.quant_mode, bits=cfg.bits, group_size=cfg.group_size
        )
        self.gate_proj = ColumnParallelLinear(
            cfg.hidden, cfg.inter, tp_rank, tp_size, **kwargs
        )
        self.up_proj = ColumnParallelLinear(
            cfg.hidden, cfg.inter, tp_rank, tp_size, **kwargs
        )
        self.down_proj = RowParallelLinear(
            cfg.inter, cfg.hidden, tp_rank, tp_size, **kwargs
        )
        self._group = group

    def make_layers(self):
        return {
            "gate_proj": self.gate_proj.make_layer(self._group),
            "up_proj": self.up_proj.make_layer(self._group),
            "down_proj": self.down_proj.make_layer(self._group),
        }

    @staticmethod
    def forward(layers, x):
        # SwiGLU; down_proj is the single all_sum point on real groups.
        import mlx.nn as nn

        return layers["down_proj"](
            nn.silu(layers["gate_proj"](x)) * layers["up_proj"](x)
        )


class TPEmbedding:
    # Vocab-sharded embed (+ tied lm_head through as_linear). Untied models
    # get a column-parallel lm_head with identical shard widths.
    def __init__(self, cfg: TPModelConfig, tp_rank: int, tp_size: int, group=None):
        from .embedding import validate_vocab_shard

        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.local_vocab = cfg.vocab // tp_size
        self.padding = validate_vocab_shard(cfg.vocab, tp_size, cfg.tie_word_embeddings)
        self.vocab_start = tp_rank * self.local_vocab
        self.tie = cfg.tie_word_embeddings
        self._group = group

    def lookup(self, embed_shard, ids):
        from .embedding import sharded_embed_lookup

        return sharded_embed_lookup(embed_shard, ids, self.vocab_start, self._group)

    def logits(self, embed_or_lm_head, x):
        # x: hidden states [*, hidden]; returns vocab-LOCAL logits columns
        # [*, local_vocab (+ padding)]. Padding columns (untied, indivisible
        # vocab) are zero weights; sampling masks them via validate warning.
        if self.tie:
            return embed_or_lm_head.as_linear(x)
        return embed_or_lm_head(x)
