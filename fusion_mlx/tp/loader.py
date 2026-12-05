# SPDX-License-Identifier: Apache-2.0
"""Qwen3 checkpoint -> per-rank TP shards (mlx-lm layout, affine/mxfp4 quant).

Slicing rules (mirroring sharder.py semantics, executed with mx only):
- embed_tokens (quantized, packed last axis = hidden): split axis 0
  (vocab) — weight/scales/biases all axis-0 rows.
- Column-parallel projections (q/k/v, gate/up): weight packed along LAST
  axis (in_features) — column split is axis 0 (out_features), packing
  untouched. scales/biases split axis 0 too.
- Row-parallel projections (o, down): in_features is the packed axis;
  the feature range [r*in/tp, (r+1)*in/tp) maps to packed columns
  [r*in/tp/pack, ...) in weight and [r*in/tp/gs, ...) in scales/biases.
- Norms (input/post_attention/norm/q_norm/k_norm): replicated.
- Tied models: no lm_head; logits come from the local embed shard via
  as_linear (vocab-parallel columns).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import mlx.core as mx

logger = logging.getLogger(__name__)

from .parallel_linear import pack_factor


@dataclass(frozen=True)
class TPShardConfig:
    hidden: int
    layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    inter: int
    vocab: int
    tie_word_embeddings: bool
    group_size: int
    bits: int
    rope_theta: float
    rms_norm_eps: float


def load_config(model_dir: str, tp_size: int) -> TPShardConfig:
    cfg = json.load(open(f"{model_dir}/config.json"))
    q = cfg.get("quantization") or {}
    vocab = cfg["vocab_size"]
    if vocab % tp_size != 0:
        raise ValueError(f"vocab {vocab} not divisible by tp {tp_size}")
    heads = cfg["num_attention_heads"]
    kv = cfg["num_key_value_heads"]
    if heads % tp_size != 0:
        raise ValueError(f"heads {heads} not divisible by tp {tp_size}")
    if kv % tp_size != 0:
        raise ValueError(f"kv heads {kv} not divisible by tp {tp_size}")
    return TPShardConfig(
        hidden=cfg["hidden_size"],
        layers=cfg["num_hidden_layers"],
        num_heads=heads,
        num_kv_heads=kv,
        head_dim=cfg.get("head_dim") or cfg["hidden_size"] // heads,
        inter=cfg["intermediate_size"],
        vocab=vocab,
        tie_word_embeddings=cfg.get("tie_word_embeddings", False),
        group_size=q.get("group_size", 64),
        bits=q.get("bits", 4),
        rope_theta=cfg.get("rope_theta", 1000000.0),
        rms_norm_eps=cfg.get("rms_norm_eps", 1e-6),
    )


def _proj(names, layer_key, name, tensors, rank, tp, cfg, mode):
    # mode "column": split axis 0 of weight/scales/biases.
    # mode "row": split packed in_features axis 1.
    pf = pack_factor(cfg.bits)
    gs = cfg.group_size
    out = {}
    w = tensors[f"{layer_key}.{name}.weight"]
    if mode == "column":
        n0 = w.shape[0] // tp
        sl = slice(rank * n0, (rank + 1) * n0)
        out[f"{layer_key}.{name}.weight"] = w[sl]
        for extra in ("scales", "biases"):
            k = f"{layer_key}.{name}.{extra}"
            if k in tensors:
                t = tensors[k]
                out[k] = t[sl]
        return out
    # row: in_features known from scales/gs (packed) or the dense width
    packed = f"{layer_key}.{name}.scales" in tensors
    in_feats = w.shape[1] * pf if packed else w.shape[1]
    local_in = in_feats // tp
    if packed:
        out[f"{layer_key}.{name}.weight"] = w[
            :, rank * (local_in // pf) : (rank + 1) * (local_in // pf)
        ]
    else:
        out[f"{layer_key}.{name}.weight"] = w[
            :, rank * local_in : (rank + 1) * local_in
        ]
    for extra in ("scales", "biases"):
        k = f"{layer_key}.{name}.{extra}"
        if k in tensors:
            t = tensors[k]
            out[k] = t[:, rank * (local_in // gs) : (rank + 1) * (local_in // gs)]
    return out


def shard_qwen3(model_dir: str, tp_rank: int, tp_size: int):
    # Returns (cfg, params dict with rank-local tensors). Dense tensors
    # stay dense; quantized stay packed uint32. Names preserved.
    cfg = load_config(model_dir, tp_size)
    tensors = mx.load(f"{model_dir}/model.safetensors")
    pf = pack_factor(cfg.bits)
    gs = cfg.group_size
    out = {}
    # embed_tokens: quantized (has scales) or dense
    ek = "model.embed_tokens"
    if f"{ek}.scales" in tensors:
        n0 = cfg.vocab // tp_size
        sl = slice(tp_rank * n0, (tp_rank + 1) * n0)
        out[f"{ek}.weight"] = tensors[f"{ek}.weight"][sl]
        out[f"{ek}.scales"] = tensors[f"{ek}.scales"][sl]
        out[f"{ek}.biases"] = tensors[f"{ek}.biases"][sl]
    else:
        n0 = cfg.vocab // tp_size
        out[f"{ek}.weight"] = tensors[f"{ek}.weight"][tp_rank * n0 : (tp_rank + 1) * n0]
    for i in range(cfg.layers):
        lk = f"model.layers.{i}"
        attn = f"{lk}.self_attn"
        for name in ("q_proj", "k_proj", "v_proj"):
            out.update(
                _proj(None, attn, name, tensors, tp_rank, tp_size, cfg, "column")
            )
        out.update(_proj(None, attn, "o_proj", tensors, tp_rank, tp_size, cfg, "row"))
        for name in ("gate_proj", "up_proj"):
            out.update(
                _proj(None, f"{lk}.mlp", name, tensors, tp_rank, tp_size, cfg, "column")
            )
        out.update(
            _proj(None, f"{lk}.mlp", "down_proj", tensors, tp_rank, tp_size, cfg, "row")
        )
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ):
            k = f"{lk}.{name}.weight"
            if k in tensors:
                out[k] = tensors[k]
    out["model.norm.weight"] = tensors["model.norm.weight"]
    logger.info("tp: sharded qwen3 rank %d/%d: %d tensors", tp_rank, tp_size, len(out))
    return cfg, out
