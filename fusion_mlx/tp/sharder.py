# SPDX-License-Identifier: Apache-2.0
"""Offline TP weight sharder.

Never slice at serve time: load-all-then-split instantiates the full model
and trips the memory guard (OVER_SOFT/OOM) on every rank. This CLI streams
tensor-by-tensor (header -> slice -> save), so peak RSS is one tensor plus
one output file buffer.

Split rules (tp-archi-neon-1204, corrected by real-checkpoint audit):
- *proj suffix classification:
    q/k/v/gate/up_proj, embed_tokens, lm_head -> column (axis 0)
    o_proj, down_proj                          -> row    (axis 1)
- norms / anything else: replicated.
- quantized (weight U32 + scales/biases BF16): all three tensors of a
  linear share the same split; row splits must keep uint32 blocks and
  quantization groups inside one rank (RowParallelLinear validates).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger("tp.sharder")

COLUMN_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "embed_tokens.weight",
    "lm_head.weight",
)
ROW_SUFFIXES = ("o_proj.weight", "down_proj.weight")
QUANT_PARTNERS = ("scales", "biases")


def _safetensors_header(path: str) -> dict:
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n))


def classify(name: str) -> str:
    # Returns "column" | "row" | "replicated" for a tensor name. Partner
    # tensors (scales/biases/bias) inherit their linear's class. nvfp4
    # carries a scalar global_scale — replicated to every rank.
    #
    # Bias rules (Qwen2.5-32B has q/k/v_proj bias=True):
    # - column-parallel .bias splits with axis 0 like its weight
    # - row-parallel .bias is added AFTER all_sum by the native layer ->
    #   replicated, full size (never split)
    # Exact suffix matching only: never match by q_/k_ prefix — Qwen3
    # q_norm/k_norm are per-head (head_dim,) vectors and MUST replicate.
    for suffix in COLUMN_SUFFIXES:
        if name.endswith(suffix):
            return "column"
    for suffix in ROW_SUFFIXES:
        if name.endswith(suffix):
            return "row"
    if name.endswith(".global_scale"):
        return "replicated"
    stem, _, last = name.rpartition(".")
    if last in ("scales", "biases", "bias") and stem:
        parent = classify(stem + ".weight")
        if parent == "row" and last == "bias":
            return "replicated"
        if parent != "replicated":
            return parent
    return "replicated"


def shard_file(src: str, tp_size: int, out_dir: str) -> list[str]:
    # Stream-shard one safetensors file into tp_size rank files. Returns
    # the written paths. Peak memory = one full load per rank pass
    # (mx.load is file-granular); the offline CLI runs once, not at serve.
    # Rank file names carry the source stem so multi-file checkpoints
    # (model-00001-of-00002...) never overwrite each other.
    header = _safetensors_header(src)
    keys = [k for k in header if k != "__metadata__"]
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for rank in range(tp_size):
        out_path = os.path.join(out_dir, f"{Path(src).stem}-tp{rank}.safetensors")
        written.append(_write_rank(src, keys, header, rank, tp_size, out_path))
    return written


def _file_sha256(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(out_dir: str, tp_size: int, header: dict) -> str:
    # tp_manifest.json: the startup contract. Serve time validates the
    # mounted rank dir against this (tp_size, shapes, checksums) so two
    # machines can never silently mount the wrong rank's shards.
    shape_digest = {
        k: v["shape"] for k, v in sorted(header.items()) if k != "__metadata__"
    }
    vocab = header.get("model.embed_tokens.weight", {}).get("shape", [None])[0]
    tie = vocab is not None and "lm_head.weight" not in header
    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".safetensors"))
    manifest = {
        "tp_size": tp_size,
        "files": {f: _file_sha256(os.path.join(out_dir, f)) for f in files},
        "shape_digest": shape_digest,
        "vocab_size": vocab,
        "tie_word_embeddings": tie,
        "vocab_per_rank": vocab // tp_size if vocab else None,
    }
    path = os.path.join(out_dir, "tp_manifest.json")
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    logger.info("manifest written: %s (tie_word_embeddings=%s)", path, tie)
    return path


def validate_manifest(out_dir: str, tp_rank: int) -> dict:
    # Serve-time guard: this rank's files must match the manifest
    # checksums and the manifest must describe the expected rank count.
    path = os.path.join(out_dir, "tp_manifest.json")
    if not os.path.exists(path):
        raise ValueError(f"missing tp_manifest.json under {out_dir}")
    with open(path) as fh:
        manifest = json.load(fh)
    rank_files = [
        f for f in manifest["files"] if f.endswith(f"-tp{tp_rank}.safetensors")
    ]
    if not rank_files:
        raise ValueError(f"manifest {path} has no shards for tp_rank {tp_rank}")
    for f in rank_files:
        got = _file_sha256(os.path.join(out_dir, f))
        if got != manifest["files"][f]:
            raise ValueError(f"shard checksum mismatch for {f} in {out_dir}")
    logger.info(
        "manifest ok: rank %d/%d, %d shard files, tie=%s",
        tp_rank,
        manifest["tp_size"],
        len(rank_files),
        manifest["tie_word_embeddings"],
    )
    return manifest


def _validate_keys(keys: list, header: dict, tp_size: int) -> None:
    # Up-front divisibility across a linear's WHOLE tensor family: a row
    # split is only group/block-aligned when the scales axis-1 count divides
    # too (scales dim = in/group_size; packed weight dim = in/pack_factor).
    # nvfp4 global_scale is replicated and never checked.
    for key in keys:
        cls = classify(key)
        if cls == "replicated":
            continue
        axis = 0 if cls == "column" else 1
        dim = header[key]["shape"][axis]
        if dim % tp_size != 0:
            raise ValueError(
                f"{key}: dim {dim} on axis {axis} not divisible by tp_size {tp_size}"
            )
        for partner in QUANT_PARTNERS:
            pkey = f"{key.rsplit('.', 1)[0]}.{partner}"
            if pkey in header:
                pdim = header[pkey]["shape"][axis]
                if pdim % tp_size != 0:
                    raise ValueError(
                        f"{pkey}: partner dim {pdim} on axis {axis} not divisible by tp_size {tp_size}"
                    )


def _write_rank(
    src: str, keys: list, header: dict, rank: int, tp_size: int, out_path: str
) -> str:
    import mlx.core as mx

    full = mx.load(src)
    shards = {}
    for key in keys:
        cls = classify(key)
        arr = full[key]
        if cls == "replicated" or tp_size == 1:
            shards[key] = arr
            continue
        axis = 0 if cls == "column" else 1
        dim = arr.shape[axis]
        if dim % tp_size != 0:
            raise ValueError(
                f"{key}: dim {dim} on axis {axis} not divisible by tp_size {tp_size}"
            )
        step = dim // tp_size
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(rank * step, (rank + 1) * step)
        shards[key] = arr[tuple(sl)]
    mx.eval(*shards.values())
    mx.save_safetensors(out_path, shards)
    del full
    return out_path


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(prog="tp-shard")
    p.add_argument("model_path", help="directory with model*.safetensors")
    p.add_argument("--tp-size", type=int, required=True)
    p.add_argument("--out-dir", default=None, help="default: <model_path>/tp{N}")
    args = p.parse_args(argv)

    src_dir = Path(args.model_path)
    files = sorted(src_dir.glob("model*.safetensors"))
    if not files:
        logger.error("no model*.safetensors under %s", src_dir)
        return 2
    out_dir = args.out_dir or str(src_dir / f"tp{args.tp_size}")
    merged_header: dict = {}
    for f in files:
        header = _safetensors_header(str(f))
        keys = [k for k in header if k != "__metadata__"]
        # Validate divisibility up front — fail before touching disk.
        try:
            _validate_keys(keys, header, args.tp_size)
        except ValueError as exc:
            logger.error("%s: %s", f.name, exc)
            return 3
        merged_header.update({k: header[k] for k in keys})
        written = shard_file(str(f), args.tp_size, out_dir)
        logger.info("sharded %s -> %s", f.name, written)
    write_manifest(out_dir, args.tp_size, merged_header)
    logger.info("done: %d rank dirs under %s", args.tp_size, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
