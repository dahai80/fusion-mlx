# SPDX-License-Identifier: Apache-2.0
"""oQ-layout Inkling-2 checkpoint converter (#1782).

The published ``*-oQ4e-mtp`` checkpoints store weights in the oQ runtime
layout (``model.layers.N.attn.in_proj`` concatenated projections,
``model.embed``, ``loop_down``/``loop_gain_forget`` stacked loop
controllers, ``loop_message.query`` per core layer). The vendored mlx-lm
Inkling-2 model (patches/inkling2, mlx-lm PR 2086) expects the HF-style
layout (``model.language_model.layers.N.self_attn.{q,k,v,r,gate,sink}_proj``,
``model.language_model.message_input.query``, per-gate message gates).

This module converts an oQ-layout checkpoint to the vendored layout once
and caches the result on disk, so the engine can serve oQ checkpoints
through the same mlx-lm load path as the Mini-4bit checkpoint.

Split layouts (verified by row-matching against the Mini-4bit checkpoint
of the same base model, cosine sim >= 0.99 per row):

* compact/sliding layers ``attn.in_proj`` rows:
  ``q | k | v | r | gate | sink``
* full layers ``attn.q_proj`` rows: ``q | r | gate | sink``
* full layers ``attn.k_proj`` / ``attn.v_proj`` rows: ``kv | conv_taps``
  (taps feed ``k_sconv.weight_proj`` / ``v_sconv.weight_proj``)
* ``loop_down`` [4, 2, H, rank] -> per input ``down_proj.weight`` [rank, 2H]
* ``loop_gain_forget`` [4, H, 2rank] -> per input gain/forget projections
* ``loop_message.query`` per core layer [4, dims] -> stacked
  ``model.language_model.message_input.query`` [n_core, 4, dims]

The vision tower is dropped (text-only serving, matches the vendored
sanitize behavior when ``args.vision`` is None).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil

import mlx.core as mx

logger = logging.getLogger(__name__)

# loop_down / loop_gain_forget row order over the loop message inputs.
_LOOP_INPUTS = ("q", "k", "v", "mlp")

# compact/sliding in_proj row order (oMLX Inkling2Attention splits).
_COMPACT_SPLITS = ("q", "k", "v", "r", "gate", "sink")
# full-layer q_proj row order.
_FULL_Q_SPLITS = ("q", "r", "gate", "sink")
# full-layer k/v_proj row order: the plain projection then the dynamic
# short-conv taps.
_FULL_KV_SPLITS = ("kv", "taps")

_QUANT_NAME = {
    "q": "q_proj",
    "k": "k_proj",
    "v": "v_proj",
    "r": "r_proj",
    "gate": "gate_proj",
    "sink": "sink_proj",
}


def _text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def _attn_dims(cfg: dict) -> dict:
    text = _text_config(cfg)
    sliding = {
        "heads": text.get("swa_num_attention_heads", text["num_attention_heads"]),
        "kv": text.get("swa_num_key_value_heads", text["num_key_value_heads"]),
        "head_dim": text.get("swa_head_dim", text["head_dim"]),
    }
    full = {
        "heads": text["num_attention_heads"],
        "kv": text["num_key_value_heads"],
        "head_dim": text["head_dim"],
    }
    d_rel = text["d_rel"]
    kernel = text.get("sconv_kernel_size", 4)
    dims = {}
    for name, d in (("sliding", sliding), ("full", full)):
        dims[name] = {
            "q": d["heads"] * d["head_dim"],
            "k": d["kv"] * d["head_dim"],
            "v": d["kv"] * d["head_dim"],
            "r": d["heads"] * d_rel,
            "gate": d["heads"] * d["head_dim"],
            "sink": d["heads"],
            "taps": d["kv"] * kernel,
        }
    dims["hidden"] = text["hidden_size"]
    dims["kernel"] = kernel
    dims["gate_rank"] = text.get("loop_config", {}).get("gate_rank")
    dims["core"] = list(
        range(
            text.get("loop_config", {}).get("core_start", 0),
            text.get("loop_config", {}).get("core_end", 0),
        )
    )
    return dims


def is_oq_layout(model_path: str) -> bool:
    """True when the checkpoint stores oQ runtime-layout weights.

    Discriminator: the compact attention projections are stored under
    ``model.layers.N.attn.in_proj`` (the vendored layout has per-projection
    keys under ``model.language_model.layers.N.self_attn.*``).
    """
    path = os.fspath(model_path)
    index = os.path.join(path, "model.safetensors.index.json")
    try:
        if os.path.isfile(index):
            with open(index) as fid:
                weight_map = json.load(fid).get("weight_map", {})
            return "model.layers.0.attn.in_proj.weight" in weight_map
        # Single-shard checkpoint: scan the shard header.
        for name in sorted(os.listdir(path)):
            if not name.endswith(".safetensors"):
                continue
            header = _safetensors_header(os.path.join(path, name))
            return any(
                key.startswith("model.layers.") and ".attn.in_proj." in key
                for key in header
            )
    except (OSError, ValueError) as exc:
        logger.warning("oQ-layout probe failed for %s: %s", path, exc)
        return False
    return False


def _safetensors_header(path: str) -> dict:
    import struct

    with open(path, "rb") as fid:
        (size,) = struct.unpack("<Q", fid.read(8))
        return json.loads(fid.read(size))


def _split_rows(tensor, sizes: list[int]) -> list:
    parts = []
    start = 0
    for size in sizes:
        parts.append(tensor[start : start + size])
        start += size
    n_rows = tensor.shape[0] if hasattr(tensor, "shape") else len(tensor)
    if start < n_rows:
        parts.append(tensor[start:])
    return parts


def convert_oq_checkpoint(source: str, dest: str) -> None:
    """Convert the oQ-layout checkpoint at ``source`` into ``dest``.

    Writes the vendored-layout safetensors shards + index, a rewritten
    config.json (quantization paths re-keyed to the vendored module tree),
    copies tokenizer/support files and the bundled mtp.safetensors drafter.
    """
    source = os.fspath(source)
    dest = os.fspath(dest)
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(source, "config.json")) as fid:
        cfg = json.load(fid)
    dims = _attn_dims(cfg)
    kernel = dims["kernel"]
    hidden = dims["hidden"]
    core = dims["core"]
    rank = dims["gate_rank"]

    index_path = os.path.join(source, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as fid:
            index = json.load(fid)
        shard_map = {}
        for key, shard in index["weight_map"].items():
            shard_map.setdefault(shard, []).append(key)
    else:
        shards = sorted(
            name for name in os.listdir(source) if name.endswith(".safetensors")
        )
        shard_map = {name: [] for name in shards}
        for name in shards:
            shard_map[name] = sorted(_safetensors_header(os.path.join(source, name)))
        index = None

    full_layers = set()
    loop_queries: dict[int, mx.array] = {}
    new_index: dict[str, str] = {}
    total_written = 0

    for shard in sorted(shard_map):
        weights = dict(mx.load(os.path.join(source, shard)))
        converted = _convert_weights(
            weights, dims, full_layers, loop_queries, rank, hidden, kernel
        )
        out_path = os.path.join(dest, shard)
        mx.save_safetensors(out_path, converted)
        total_written += len(converted)
        for key in converted:
            new_index[key] = shard
        logger.info(
            "oQ convert: %s -> %s (%d tensors)", shard, out_path, len(converted)
        )

    if loop_queries:
        stacked = mx.stack([loop_queries[idx] for idx in core])
        final_shard = "model-convert-message.safetensors"
        mx.save_safetensors(
            os.path.join(dest, final_shard),
            {"model.language_model.message_input.query": stacked},
        )
        new_index["model.language_model.message_input.query"] = final_shard
        total_written += 1

    if index is not None:
        index["weight_map"] = new_index
        total_size = sum(
            os.path.getsize(os.path.join(dest, name))
            for name in os.listdir(dest)
            if name.endswith(".safetensors")
        )
        index.setdefault("metadata", {})["total_size"] = total_size
        with open(os.path.join(dest, "model.safetensors.index.json"), "w") as fid:
            json.dump(index, fid, indent=2)

    full_sorted = sorted(full_layers)
    _write_config(source, dest, cfg, full_sorted)
    _copy_support_files(source, dest)
    logger.info(
        "oQ convert done: %d tensors, full layers %s, dest %s",
        total_written,
        full_sorted,
        dest,
    )


def _convert_weights(
    weights: dict,
    dims: dict,
    full_layers: set,
    loop_queries: dict,
    rank: int | None,
    hidden: int,
    kernel: int,
) -> dict:
    out: dict = {}
    for key in sorted(weights):
        value = weights[key]
        if key.startswith("vision_tower."):
            continue
        if key.startswith("lm_head."):
            out[key] = value
            continue
        if key == "model.norm.weight":
            out["model.language_model.norm.weight"] = value
            continue
        if key == "model.embed_norm.weight":
            out["model.language_model.embed_norm.weight"] = value
            continue
        if key == "model.final_input.query":
            out["model.language_model.final_input.query"] = value.reshape(hidden)
            continue
        if key.startswith("model.embed."):
            out["model.language_model.embed_tokens." + key[len("model.embed.") :]] = (
                value
            )
            continue
        match = re.match(r"model\.layers\.(\d+)\.(.+)", key)
        if not match:
            raise ValueError(f"Unmapped oQ tensor: {key}")
        idx = int(match.group(1))
        rest = match.group(2)
        pre = f"model.language_model.layers.{idx}."
        if ".attn.q_proj." in key or rest.startswith("attn.k_static"):
            full_layers.add(idx)
        if rest == "attn_norm.weight":
            out[pre + "input_layernorm.weight"] = value
        elif rest == "mlp_norm.weight":
            out[pre + "post_attention_layernorm.weight"] = value
        elif rest in (
            "q_input_norm.weight",
            "k_input_norm.weight",
            "v_input_norm.weight",
        ):
            out[pre + rest.replace("_norm.", "_layernorm.")] = value
        elif rest == "mlp_input.query":
            out[pre + "mlp_input.query"] = value.reshape(hidden)
        elif rest == "attn_input.query":
            # Full layers carry num_queries=3 rows; single-query layers may
            # store a leading size-1 axis the vendored param does not have.
            if value.size == hidden:
                value = value.reshape(hidden)
            out[pre + "attention_input.query"] = value
        elif rest.startswith("attn.o_proj."):
            out[pre + "self_attn." + rest[len("attn.") :]] = value
        elif rest == "attn.q_scale":
            out[pre + "self_attn.q_l2_clip.scale"] = value
        elif rest == "attn.r_scale":
            out[pre + "self_attn.rel_l2_clip.scale"] = value
        elif rest == "attn.rel_proj":
            out[pre + "self_attn.rel_logits_proj.proj"] = value
        elif rest == "attn_conv":
            out[pre + "post_attention_convolution.conv1d.weight"] = value.reshape(
                hidden, kernel, 1
            )
        elif rest == "mlp_conv":
            out[pre + "post_mlp_convolution.conv1d.weight"] = value.reshape(
                hidden, kernel, 1
            )
        elif rest == "mlp.router_weight":
            out[pre + "mlp.gate.weight"] = value
        elif rest == "mlp.router_bias":
            out[pre + "mlp.gate.e_score_correction_bias"] = value
        elif rest.startswith("mlp.experts.w13."):
            out[pre + "mlp.experts.gate_up_proj." + rest[len("mlp.experts.w13.") :]] = (
                value
            )
        elif rest.startswith("mlp.experts.w2."):
            out[pre + "mlp.experts.down_proj." + rest[len("mlp.experts.w2.") :]] = value
        elif rest.startswith("attn.in_proj."):
            suffix = rest[len("attn.in_proj.") :]
            sizes = [dims["sliding"][n] for n in _COMPACT_SPLITS]
            names = [_QUANT_NAME[n] for n in _COMPACT_SPLITS]
            _emit_split(out, pre, f"{pre}attn.in_proj", suffix, value, sizes, names)
        elif rest.startswith("attn.q_proj."):
            suffix = rest[len("attn.q_proj.") :]
            sizes = [dims["full"][n] for n in _FULL_Q_SPLITS]
            names = [_QUANT_NAME[n] for n in _FULL_Q_SPLITS]
            _emit_split(out, pre, f"{pre}attn.q_proj", suffix, value, sizes, names)
        elif rest.startswith(("attn.k_proj.", "attn.v_proj.")):
            which = "k" if rest.startswith("attn.k_proj.") else "v"
            suffix = rest[len(f"attn.{which}_proj.") :]
            sizes = [dims["full"]["k"], dims["full"]["taps"]]
            names = [f"{which}_proj", f"{which}_sconv.weight_proj"]
            _emit_split(
                out, pre, f"{pre}attn.{which}_proj", suffix, value, sizes, names
            )
        elif rest == "attn.k_static":
            out[pre + "self_attn.k_sconv.static_weight"] = value
        elif rest == "attn.v_static":
            out[pre + "self_attn.v_sconv.static_weight"] = value
        elif rest == "attn.k_conv":
            out[pre + "self_attn.k_sconv.conv1d.weight"] = value.reshape(
                dims["sliding"]["k"], kernel, 1
            )
        elif rest == "attn.v_conv":
            out[pre + "self_attn.v_sconv.conv1d.weight"] = value.reshape(
                dims["sliding"]["v"], kernel, 1
            )
        elif rest == "loop_down":
            for i, name in enumerate(_LOOP_INPUTS):
                down = value[i].transpose(2, 0, 1).reshape(rank, 2 * hidden)
                out[pre + f"{name}_message_gate.down_proj.weight"] = down
        elif rest == "loop_gain_forget":
            for i, name in enumerate(_LOOP_INPUTS):
                out[pre + f"{name}_message_gate.message_gate_proj.weight"] = value[
                    i, :, :hidden
                ].T
                out[pre + f"{name}_message_gate.forget_gate_proj.weight"] = value[
                    i, :, hidden:
                ].T
        elif rest == "loop_message.query":
            loop_queries[idx] = value
        else:
            raise ValueError(f"Unmapped oQ tensor: {key}")
    return out


def _emit_split(out, pre, base, suffix, value, sizes, names):
    for name, part in zip(names, _split_rows(value, sizes)):
        out[pre + "self_attn." + f"{name}.{suffix}"] = part


def _write_config(source: str, dest: str, cfg: dict, full_layers: list[int]) -> None:
    cfg = json.loads(json.dumps(cfg))
    # Text-only serving (#1782): drop the vision tower entirely — the oQ
    # runtime vision layout needs its own mapping (upstream follow-up) and
    # fusion-mlx classifies inkling2_loop as a text LLM.
    cfg.pop("vision_config", None)
    quant = cfg.get("quantization")
    if isinstance(quant, dict):
        new_quant = {}
        for key, params in quant.items():
            if not isinstance(params, dict):
                new_quant[key] = params
                continue
            match = re.match(r"model\.layers\.(\d+)\.(.+)", key)
            if match:
                idx, rest = int(match.group(1)), match.group(2)
                pre = f"model.language_model.layers.{idx}."
                if rest == "attn.in_proj":
                    for name in _COMPACT_SPLITS:
                        new_quant[pre + f"self_attn.{_QUANT_NAME[name]}"] = dict(params)
                elif rest == "attn.q_proj":
                    for name in _FULL_Q_SPLITS:
                        new_quant[pre + f"self_attn.{_QUANT_NAME[name]}"] = dict(params)
                elif rest in ("attn.k_proj", "attn.v_proj"):
                    which = rest[-4]
                    new_quant[pre + f"self_attn.{which}_proj"] = dict(params)
                    new_quant[pre + f"self_attn.{which}_sconv.weight_proj"] = dict(
                        params
                    )
                elif rest == "attn.o_proj":
                    new_quant[pre + "self_attn.o_proj"] = dict(params)
                elif rest == "mlp.experts.w13":
                    entry = dict(params)
                    if entry.get("mode") == "nvfp4":
                        entry["global_scale"] = True
                    new_quant[pre + "mlp.experts.gate_up_proj"] = entry
                elif rest == "mlp.experts.w2":
                    entry = dict(params)
                    if entry.get("mode") == "nvfp4":
                        entry["global_scale"] = True
                    new_quant[pre + "mlp.experts.down_proj"] = entry
                else:
                    raise ValueError(f"Unmapped oQ quantization entry: {key}")
            elif key == "model.embed":
                new_quant["model.language_model.embed_tokens"] = dict(params)
            else:
                new_quant[key] = params
        # Full layers' dynamic short-conv taps are quantized with the k/v
        # projections; the checkpoint stores them inside attn.{k,v}_proj, so
        # add explicit entries for the split-out weight_proj modules.
        for idx in full_layers:
            pre = f"model.language_model.layers.{idx}.self_attn."
            for which in ("k", "v"):
                new_quant.setdefault(
                    pre + f"{which}_sconv.weight_proj",
                    {"bits": 8, "group_size": 64, "mode": "affine"},
                )
        cfg["quantization"] = new_quant
    with open(os.path.join(dest, "config.json"), "w") as fid:
        json.dump(cfg, fid, indent=2)
        fid.write("\n")


_SUPPORT_PATTERNS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "mtp.safetensors",
)


def _copy_support_files(source: str, dest: str) -> None:
    for name in _SUPPORT_PATTERNS:
        path = os.path.join(source, name)
        if os.path.isfile(path):
            shutil.copy2(path, os.path.join(dest, name))


# Bump when the conversion layout changes so stale caches are never served.
CONVERTER_VERSION = 2


def cache_dir_for(source: str) -> str:
    stat = os.stat(source)
    fingerprint = f"v{CONVERTER_VERSION}:{os.path.abspath(source)}:{stat.st_mtime_ns}:{stat.st_size}"
    digest = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
    base = os.path.join(
        os.path.expanduser("~"), ".fusion-mlx", "converted-inkling2", digest
    )
    return base


def _is_cache_complete(cache: str) -> bool:
    return os.path.isfile(os.path.join(cache, "config.json")) and (
        os.path.isfile(os.path.join(cache, "model.safetensors.index.json"))
        or any(
            name.endswith(".safetensors") and name != "mtp.safetensors"
            for name in os.listdir(cache)
        )
    )


def resolve_oq_target(model_path: str) -> str:
    """Return a servable path for an oQ-layout Inkling-2 checkpoint.

    Converts once into ``~/.fusion-mlx/converted-inkling2/<hash>`` and
    returns the cache path; later loads reuse the cache. Non-oQ checkpoints
    are returned unchanged.
    """
    local = os.path.expanduser(model_path)
    if not os.path.isdir(local):
        return model_path
    try:
        if not is_oq_layout(local):
            return model_path
    except Exception:
        logger.error(
            "oQ-layout detection failed for %s; serving without conversion",
            local,
            exc_info=True,
        )
        return model_path
    cache = cache_dir_for(local)
    if _is_cache_complete(cache):
        logger.info("oQ layout: using cached conversion %s", cache)
        return cache
    logger.info("oQ layout detected: converting %s -> %s", local, cache)
    convert_oq_checkpoint(local, cache)
    logger.info("oQ layout: conversion complete at %s", cache)
    return cache
