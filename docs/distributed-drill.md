# Distributed Fine-Tune Drill (#1765)

Physical 2-Mac validation of the #1566 distributed fine-tune ring, closing
the CL-013 loopback caveat. The drill drives the production path — the
`/admin/api/fine-tune/distributed/jobs` submitter fan-out, MLX ring
rendezvous (`MLX_RANK` / `MLX_WORLD_SIZE` / `MLX_HOSTFILE`), per-rank loss
parity via the SSE job stream, submitter-side adapter artifact, and a
mid-run kill + checkpoint resume leg.

Tool: `scripts/distributed_drill.py` (self-contained, stdlib-only).

## Preconditions

1. **Two Macs on the intranet, ssh reachable both ways** (key-based, no
   password prompts): `ssh user@worker-ip true` must succeed silently.
2. **Same fusion-mlx commit on every node** (the drill preflight compares
   `git rev-parse HEAD` over ssh and fails loudly on drift).
3. **fusion-mlx server running on every node** (any port; the training
   subprocess runs next to it, the server only orchestrates):
   `~/fusion/fusion-mlx/start.sh start --port 11434`
4. **The training model present on every node** and loadable by the pool
   (the drill submits `model_id` that must resolve on all ranks).
5. **Ring ports free**: `--ring-port` .. `+16` (default 45100-45116) must
   be unused on every node; preflight probes and fails otherwise.
6. **Admin credentials**: the server's `auth.api_key` (from
   `~/.fusion-mlx/settings.json`), passed via `--api-key` or
   `FUSION_MLX_API_KEY`.

## Run (2 Macs)

```bash
python scripts/distributed_drill.py \
    --node 127.0.0.1:11434 \
    --node 192.168.43.24:11434 \
    --ssh-target "" \
    --ssh-target kongweibu@192.168.43.24 \
    --model Qwen3-0.6B-4bit-fused \
    --dataset /tmp/drill-train.jsonl \
    --iters 6 --batch-size 1 --max-seq-length 512 \
    --kill-rank 1 --kill-after-step 2 \
    --api-key "$FUSION_MLX_API_KEY" \
    --out-dir /tmp/distributed-drill -v
```

Legs:

- **main** — fan-out, N-rank ring rendezvous, per-step loss parity across
  ranks (max abs diff <= `--parity-tol`, default exact), adapter artifact
  materialized on the submitter.
- **kill-resume** (when `--kill-rank` set) — SIGKILL the rank-K training
  subprocess one step after the `--kill-after-step` checkpoint save, watch
  the ring fail on every rank (by design), then re-submit with
  `init_adapter_path` pointing at the symmetric checkpoint dir
  (`~/.fusion-mlx/adapters/<model>/<adapter>/`) and assert parity again.

Report: `drill-report.json` in `--out-dir` (preflight checks, job ids,
per-rank losses, parity diffs, checkpoint path, result).

Dataset: a `train.jsonl` (`{"text": ...}` rows). The drill stages the SAME
file on every node — loss parity needs identical shards; production
per-node sharding is out of drill scope.

## Adding a third node

Append `--node host:port` (and a matching `--ssh-target`). The submitter
fans out to every listed worker; ranks, hostfile entries and ports are
derived automatically (`_ring_hostfile` increments the port per rank from
`--ring-port`). Nothing else changes.

## Failure modes seen in practice

- **Metal command-buffer timeout on the first training step** (CL-025
  family): the training process competes with the serving engine for the
  GPU right after boot. The server settles for ~30s before accepting
  training jobs; if the drill fails with a command-buffer timeout, re-run.
- **mlx_lm needs a dataset directory** (`train.jsonl` inside), not a bare
  file path — the drill's `fanout_dataset` handles this layout.
- **Ring break = all ranks fail.** Killing one rank fails every rank; that
  is the designed behavior, asserted (not worked around) in the kill leg.
- **Commit drift between nodes** fails preflight — pull both nodes to the
  same revision before re-running.
