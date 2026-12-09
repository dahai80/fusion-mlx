---
doc_id: fusion-mlx/guide/distributed-drill
product: fusion-mlx
class: core
entry: service
doc_type: guide
title: { zh: "分布式微调双 Mac 演习 (#1765)", en: "Distributed fine-tune 2-Mac drill (#1765)" }
audience: engineer
status: draft
version: 0.10.81
updated: 2026-11-30
owner: "@dahai"
source_of_truth:
  - docs/distributed-drill.md
---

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

## Loopback iron law + ssh tunnels

The #1492 loopback iron law makes every fusion-mlx server AND every MLX
ring rank bind `127.0.0.1` only — direct LAN binding is refused
(`LoopbackBindError`, no env escape). Cross-machine rings therefore run
over bidirectional ssh tunnels, so every bind stays on loopback. The same
topology is the sanctioned transport for pipeline-parallel activation
transfer between engines — see "Cross-node activation transport" in
`docs/distributed-pipeline.md` (#1827):

```bash
# from the submitter Mac (tunnel lives here)
ssh -N -o BatchMode=yes -o ServerAliveInterval=30 \
    -L 12500:127.0.0.1:11500 \
    -L 45101:127.0.0.1:45101 \
    -R 45100:127.0.0.1:45100 \
    kongweibu@<worker-mac-lan>
```

Topology for 2 Macs (`--ring-port 45100`):

| path | carried by |
|---|---|
| submitter API -> mac2 API | `-L 12500 -> mac2:11500` |
| rank0 ring connect -> rank1 bind (45101) | `-L 45101 -> mac2:45101` |
| rank1 ring connect -> rank0 bind (45100) | `-R 45100` (remote forward) |

Each rank binds only its OWN port locally; the preflight probes exactly
that port per node (probing the full reserved range locally would hit the
ssh forwards themselves and false-positive BUSY).

Auth: the submitter fans out to workers forwarding its own `Authorization`
header, so every node's server must accept the SAME api key. Set it per
drill server via the internal transport env tier:
`FUSION_MLX_API_KEY=<submitter key> fusion-mlx serve ... --port 11500`.

Run command under tunnels (both nodes addressed as loopback):

```bash
python scripts/distributed_drill.py \
    --node 127.0.0.1:11795 \
    --node 127.0.0.1:12500 \
    --ssh-target "" \
    --ssh-target kongweibu@<worker-mac-lan> \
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
- **`batch_size` must be divisible by the worker count** (mlx_lm
  distributed loader requirement): 2 Macs need `--batch-size 2` or more.
- **Ring dial is one-shot across ssh forwards.** mlx's ring rendezvous
  does not retry a refused connect, and an ssh port-forward channel closes
  immediately when the far-end listener is not up yet. If a rank dials
  before its peer's training child binds, both ranks deadlock (dialer
  closed, accepter waiting forever). Mitigation used on the worker side: a
  retry proxy in front of the forwarded ring port
  (`ring_retry_proxy.py <listen> <target> <seconds>`, liveness-probes the
  forward and retries until the peer's child binds).
- **Ring break = all ranks fail.** Killing one rank fails every rank; that
  is the designed behavior, asserted (not worked around) in the kill leg.
- **Commit drift between nodes** fails preflight — pull both nodes to the
  same revision before re-running.
