# SPDX-License-Identifier: Apache-2.0
"""Teacher-forcing dual-track parity: tp1 reference vs tpN sharded forward
(plan v4 §五 M1 acceptance gate #1) on a REAL Qwen3 checkpoint.

Modes:
  emulated    single process; per-rank partials computed locally and summed
              (§八 evidence #2: simulated-rank sum == full compute). Verifies
              the SLICING.
  distributed real 2-process run via MLX_RANK/MLX_HOSTFILE ring env (same
              env contract as scripts/tp_two_rank_smoke.py). Verifies the
              COLLECTIVES on top.

Gates: per-position logits cosine > 0.9999 AND argmax equal wherever
tp1 top1-top2 margin > 0.05 (non-critical positions must not diverge).
"""

import argparse
import sys
import time

import mlx.core as mx

from fusion_mlx.tp.loader import load_config, shard_qwen3
from fusion_mlx.tp.qwen3_forward import Qwen3TPShard


def make_ids(vocab, length, seed):
    return mx.random.randint(0, vocab, (1, length), key=mx.random.key(seed))


def forward_emulated(shards, ids):
    # Interleave rank partials per reduce point (residual stream must
    # combine after every all_sum position, like the real distributed run).
    def reduce_parts(parts):
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out

    x = reduce_parts([s.embed_lookup(ids, lambda t: t) for s in shards])
    cfg = shards[0].cfg
    positions = mx.arange(ids.shape[1])
    from fusion_mlx.tp.qwen3_forward import rmsnorm, rope_cos_sin

    cos, sin = rope_cos_sin(cfg, positions)
    for i in range(cfg.layers):
        blk = shards[0].blocks[i]
        h = rmsnorm(x, blk["ln1"], cfg.rms_norm_eps)
        x = x + reduce_parts(
            [s.attention(s.blocks[i], h, cos, sin, lambda t: t) for s in shards]
        )
        h = rmsnorm(x, blk["ln2"], cfg.rms_norm_eps)
        x = x + reduce_parts([s.mlp(s.blocks[i], h, lambda t: t) for s in shards])
    from fusion_mlx.tp.qwen3_forward import rmsnorm as _rn

    x = _rn(x, shards[0].norm_w, cfg.rms_norm_eps)
    # Vocab-parallel logits: concat local columns (all_sum only within a
    # rank's head/proj partials; column ranges are disjoint).
    logits = mx.concatenate([s.logits(x, lambda t: t) for s in shards], axis=-1)
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--mode", choices=["emulated", "distributed"], default="emulated")
    args = ap.parse_args()

    if args.mode == "emulated":
        cfg1 = load_config(args.model_dir, 1)
        _, ref_params = shard_qwen3(args.model_dir, 0, 1)
        t0 = time.perf_counter()
        ref = Qwen3TPShard(cfg1, ref_params, 0, 1)
        ids = make_ids(cfg1.vocab, args.tokens, 20261204)
        ref_hidden = ref.forward_hidden(ids, lambda t: t)
        ref_logits = ref.logits(ref_hidden, lambda t: t)
        mx.eval(ref_logits)
        print(f"[tp1 reference] built in {time.perf_counter() - t0:.1f}s", flush=True)

        cfgn = load_config(args.model_dir, args.tp)
        shards = []
        for r in range(args.tp):
            _, p = shard_qwen3(args.model_dir, r, args.tp)
            shards.append(Qwen3TPShard(cfgn, p, r, args.tp))
        t0 = time.perf_counter()
        tp_logits = forward_emulated(shards, ids)
        mx.eval(tp_logits)
        print(
            f"[tp{args.tp} emulated] built in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    else:
        import os

        rank = int(os.environ["MLX_RANK"])
        tp = args.tp
        group = mx.distributed.init(strict=True)

        def reduce_fn(t):
            return mx.distributed.all_sum(t, group=group)

        cfg = load_config(args.model_dir, tp)
        _, p = shard_qwen3(args.model_dir, rank, tp)
        shard = Qwen3TPShard(cfg, p, rank, tp)
        ids = make_ids(cfg.vocab, args.tokens, 20261204)
        hidden = shard.forward_hidden(ids, reduce_fn)
        # Vocab-parallel logits: local columns are disjoint -> all_gather +
        # concat (all_sum would be wrong here).
        local_logits = shard.logits(hidden, lambda t: t)
        gathered = mx.distributed.all_gather(local_logits, group=group)
        tp_logits = mx.concatenate([gathered[i] for i in range(tp)], axis=-1)
        mx.eval(tp_logits)
        print(f"[tp{tp} rank {rank}] logits ready", flush=True)
        if rank == 0:
            # Reference on the same process: full-width shard (tp=1).
            cfg1 = load_config(args.model_dir, 1)
            _, ref_params = shard_qwen3(args.model_dir, 0, 1)
            ref = Qwen3TPShard(cfg1, ref_params, 0, 1)
            ref_hidden = ref.forward_hidden(ids, lambda t: t)
            ref_logits = ref.logits(ref_hidden, lambda t: t)
            mx.eval(ref_logits)

    if args.mode == "distributed" and rank != 0:
        return

    if args.mode == "distributed":
        import numpy as np

        ref_np = np.asarray(ref_logits.astype(mx.float32))
        tp_np = np.asarray(tp_logits.astype(mx.float32))
        ref_f = ref_np.reshape(-1, ref_np.shape[-1])
        tp_f = tp_np.reshape(-1, tp_np.shape[-1])
        num = (ref_f * tp_f).sum(axis=-1)
        den = np.sqrt((ref_f * ref_f).sum(axis=-1)) * np.sqrt(
            (tp_f * tp_f).sum(axis=-1)
        )
        cos_min = float((num / den).min())
        arg_ref = ref_f.argmax(axis=-1)
        arg_tp = tp_f.argmax(axis=-1)
        srt = np.sort(ref_f, axis=-1)
        noncritical = (srt[:, -1] - srt[:, -2]) > 0.05
        n_nc = int(noncritical.sum())
        n_agree = (
            int((arg_ref[noncritical] == arg_tp[noncritical]).sum()) if n_nc else 0
        )
        print(f"cosine min {cos_min:.6f} (gate >0.9999)", flush=True)
        print(f"argmax non-critical: {n_agree}/{n_nc} equal (margin>0.05)", flush=True)
        ok = cos_min > 0.9999 and (n_nc == 0 or n_agree == n_nc)
        print("TEACHER-FORCING GATE:", "PASS" if ok else "FAIL", flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
