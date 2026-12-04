# SPDX-License-Identifier: Apache-2.0
"""Real 2-rank TP smoke: run via `mlx.launch -n 2 --backend ring -- python scripts/tp_two_rank_smoke.py`
(or --hostfile for cross-machine). Validates with a REAL mx.distributed group:
1. all_sum parity vs local reference
2. column->row sharded linear chain == dense linear (native layers)
3. TPMLP make_layers+forward with real group
4. StepPlan broadcast via transport unicast adapter
5. vocab-sharded embedding lookup sum parity
Exits non-zero on any mismatch; prints PASS lines per check.
"""

import sys

import mlx.core as mx
import mlx.nn as nn

from fusion_mlx.tp.embedding import sharded_embed_lookup
from fusion_mlx.tp.models_adapter import TPMLP, TPModelConfig
from fusion_mlx.tp.step_plan import Admission, BatchEntry, SamplingParams, StepPlan
from fusion_mlx.tp.topology import TPContext, make_tp_group
from fusion_mlx.tp.transport import broadcast_step_plan


def main():
    world = mx.distributed.init()
    rank, size = world.rank(), world.size()
    if size != 2:
        print(f"FAIL: expected world size 2, got {size}", flush=True)
        sys.exit(1)
    ctx = TPContext(rank=rank, size=size, group=make_tp_group(world, 2))
    print(f"[rank {rank}] group ok size={ctx.group.size()}", flush=True)

    # 1. all_sum parity
    x = mx.full((4,), float(rank + 1))
    total = mx.distributed.all_sum(x, group=ctx.group)
    mx.eval(total)
    assert total.tolist() == [3.0] * 4, f"all_sum mismatch {total.tolist()}"
    print(f"[rank {rank}] PASS all_sum parity", flush=True)

    # 2. column->row chain == dense. Same full weights on both ranks
    # (deterministic), each rank takes its contiguous shard.
    H, O = 16, 32
    w1 = mx.random.normal((O, H), key=mx.random.key(7)) * 0.1
    w2 = mx.random.normal((H, O), key=mx.random.key(8)) * 0.1
    # Native layers take FULL dims and store the local shard:
    # AllToShardedLinear weight (out//N, in); ShardedToAllLinear (out, in//N).
    col = nn.AllToShardedLinear(H, O, bias=False, group=ctx.group)
    col.weight = w1[rank * 16 : (rank + 1) * 16]
    row = nn.ShardedToAllLinear(O, H, bias=False, group=ctx.group)
    row.weight = w2[:, rank * 16 : (rank + 1) * 16]
    xin = mx.random.normal((1, 4, H), key=mx.random.key(9))
    out = row(col(xin))
    ref = xin @ (w2 @ w1).T
    mx.eval(out, ref)
    assert mx.allclose(
        out, ref, atol=1e-3
    ).item(), f"chain mismatch maxdiff {mx.abs(out - ref).max().item()}"
    print(f"[rank {rank}] PASS column->row chain parity", flush=True)

    # 3. TPMLP.make_layers + forward with real group
    cfg = TPModelConfig(
        num_layers=1,
        hidden=16,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        inter=32,
        vocab=64,
    )
    mlp = TPMLP(cfg, rank, 2, group=ctx.group)
    layers = mlp.make_layers()
    gate_full = mx.random.normal((32, 16), key=mx.random.key(10)) * 0.1
    up_full = mx.random.normal((32, 16), key=mx.random.key(11)) * 0.1
    down_full = mx.random.normal((16, 32), key=mx.random.key(12)) * 0.1
    glo, ghi = rank * 16, (rank + 1) * 16
    layers["gate_proj"].weight = gate_full[glo:ghi]
    layers["up_proj"].weight = up_full[glo:ghi]
    layers["down_proj"].weight = down_full[:, glo:ghi]
    mout = TPMLP.forward(layers, xin)
    mref = (nn.silu(xin @ gate_full.T) * (xin @ up_full.T)) @ down_full.T
    mx.eval(mout, mref)
    assert mx.allclose(
        mout, mref, atol=1e-3
    ).item(), f"mlp mismatch maxdiff {mx.abs(mout - mref).max().item()}"
    print(f"[rank {rank}] PASS TPMLP real-group parity", flush=True)

    # 4. StepPlan broadcast (root unicast, peers recv; both sides get plan)
    plan = StepPlan(
        step_id=42,
        rng_seed=7,
        is_prefill=True,
        admitted=(Admission(3, (5, 6, 7), SamplingParams(temperature=0.7)),),
        batch=(BatchEntry(3, 0, 3, 3),),
        batch_slots=(3,),
        alloc_blocks=((3, 11),),
    )
    got = broadcast_step_plan(plan, ctx)
    assert got.step_id == 42 and got.admitted[0].slot_id == 3, f"plan mismatch {got}"
    assert got.batch_slots == (3,) and got.alloc_blocks == ((3, 11),)
    print(f"[rank {rank}] PASS StepPlan broadcast", flush=True)

    # 5. vocab-sharded embedding sum parity
    V, D = 64, 8
    table = mx.random.normal((V, D), key=mx.random.key(13))
    local = table[rank * 32 : (rank + 1) * 32]
    ids = mx.array([[0, 33, 63, 5]])
    emb_sum = sharded_embed_lookup(local, ids, vocab_start=rank * 32, group=ctx.group)
    ref_rows = table[ids]
    mx.eval(emb_sum, ref_rows)
    assert mx.allclose(
        emb_sum, ref_rows, atol=1e-6
    ).item(), f"embed mismatch maxdiff {mx.abs(emb_sum - ref_rows).max().item()}"
    print(f"[rank {rank}] PASS sharded embedding parity", flush=True)

    if rank == 0:
        print("TP 2-RANK SMOKE: ALL PASS", flush=True)


if __name__ == "__main__":
    main()
