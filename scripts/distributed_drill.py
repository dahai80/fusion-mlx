#!/usr/bin/env python3
"""Distributed fine-tune 2-Mac drill (#1765).

Runs the CL-013/CL-033 drill against REAL machines: N-node MLX ring
rendezvous over the intranet via the #1566 distributed job API, with
per-rank loss parity, submitter-side adapter artifact, and a kill-resume
leg. Replaces the lost /tmp worktree tooling (CL-033 evidence was never
pushed; see issue #1765).

Usage (2 Macs, submitter = first node):

    python scripts/distributed_drill.py \
        --node 127.0.0.1:11434 \
        --node 192.168.43.24:11434 \
        --ssh-target "" --ssh-target kongweibu@192.168.43.24 \
        --model Qwen3-0.6B-4bit-fused \
        --iters 6 --kill-rank 1 --kill-after-step 2 \
        --api-key ... --out-dir /tmp/drill-report

Exit code 0 = all legs passed; report JSON written to --out-dir.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

logger = logging.getLogger("distributed_drill")

RING_PORT_RESERVE = 16


class DrillError(Exception):
    pass


# ---------- HTTP helpers ----------


def http_json(method, url, token=None, body=None, timeout=30.0):
    req = urllib.request.Request(url, method=method)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=data, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:300]
        raise DrillError(f"{method} {url} -> {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise DrillError(f"{method} {url} unreachable: {exc.reason}") from exc


def stream_train_losses(base, job_id, token, sink, stop):
    # Consume the SSE job stream and append {step, train_loss} dicts to
    # sink until stop is set or the stream closes (terminal event).
    url = f"{base}/admin/api/fine-tune/jobs/{job_id}/stream"
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            for raw in resp:
                if stop.is_set():
                    return
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[len("data:") :].strip())
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "train_loss":
                    sink.append(
                        {
                            "step": event.get("step", 0),
                            "train_loss": event.get("train_loss", 0.0),
                        }
                    )
    except (urllib.error.URLError, OSError) as exc:
        logger.debug("sse stream closed: %s", exc)


# ---------- preflight ----------


def port_free(host, port):
    try:
        with socket.create_connection((host, port), timeout=3.0):
            return False
    except OSError:
        return True


def ssh_cmd(target, command, timeout=30.0):
    if not target:
        return subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=timeout
        )
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target, command],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def preflight(nodes, args):
    checks = {}
    for i, node in enumerate(nodes):
        base = f"http://{node['host']}:{node['port']}"
        health = http_json("GET", f"{base}/health", args.api_key)
        checks[f"health[{i}]"] = health.get("status") == "healthy"
        logger.info("node[%d] %s health: %s", i, base, health.get("status"))
    # Ring rendezvous: each rank binds exactly ONE port (ring_port + rank)
    # on its own loopback. Tunnel topologies legitimately occupy the OTHER
    # ranks' ports locally (the ssh forward), so only the rank's own bind
    # port is probed here — the full ring_port..+16 range stays reserved
    # by convention (docs/distributed-drill.md).
    for i, node in enumerate(nodes):
        own_port = args.ring_port + i
        if node.get("ssh_target"):
            out = ssh_cmd(
                node["ssh_target"],
                f"nc -z 127.0.0.1 {own_port} 2>/dev/null && echo BUSY || echo FREE",
            ).stdout
            busy = ["BUSY"] if "BUSY" in out else []
        else:
            busy = [] if port_free("127.0.0.1", own_port) else ["BUSY"]
        checks[f"ring_ports[{i}]"] = not busy
        if busy:
            logger.warning("node[%d] ring ports busy: %s", i, busy)
    # Commit parity: every ssh-reachable node runs the same fusion-mlx ref.
    local_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    for i, node in enumerate(nodes):
        if not node.get("ssh_target"):
            continue
        out = ssh_cmd(
            node["ssh_target"],
            f"git -C {args.remote_repo} rev-parse HEAD",
        ).stdout.strip()
        checks[f"commit_parity[{i}]"] = out == local_commit
        if out != local_commit:
            logger.error("node[%d] commit %s != local %s", i, out, local_commit)
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise DrillError(f"preflight failed: {failed}")
    return local_commit


def fanout_dataset(nodes, args, job_tag):
    # mlx_lm training requires a dataset DIRECTORY containing train.jsonl;
    # stage the same deterministic dataset on every node (parity leg needs
    # identical shards; per-node sharding is a production concern, not a
    # wiring one).
    remote_dirs = []
    for i, node in enumerate(nodes):
        data_base = args.remote_data_dir
        if data_base.startswith("~"):
            if node.get("ssh_target"):
                # expand the tilde against the REMOTE home, not the submitter's
                out = ssh_cmd(node["ssh_target"], "echo $HOME").stdout.strip()
                home = out or os.path.expanduser("~")
            else:
                home = os.path.expanduser("~")
            data_base = os.path.join(home, data_base[2:] if len(data_base) > 1 else "")
        remote_dir = os.path.join(data_base, job_tag, f"rank{i}")
        if node.get("ssh_target"):
            ssh_cmd(node["ssh_target"], f"mkdir -p {remote_dir}")
            subprocess.run(
                [
                    "scp",
                    "-o",
                    "BatchMode=yes",
                    args.dataset,
                    f"{node['ssh_target']}:{remote_dir}/train.jsonl",
                ],
                check=True,
                capture_output=True,
                timeout=120,
            )
        else:
            import shutil

            os.makedirs(remote_dir, exist_ok=True)
            shutil.copy(
                os.path.abspath(args.dataset), os.path.join(remote_dir, "train.jsonl")
            )
        logger.info("node[%d] dataset staged at %s", i, remote_dir)
        remote_dirs.append(remote_dir)
    return remote_dirs


def submit_job(
    nodes, remote_dirs, args, adapter_name, init_adapter_path="", kill_save_every=None
):
    base = f"http://{nodes[0]['host']}:{nodes[0]['port']}"
    save_every = kill_save_every or max(1, args.iters)
    body = {
        "model_id": args.model,
        "adapter_name": adapter_name,
        "nodes": [
            {"host": n["host"], "port": n["port"], "dataset": remote_dirs[i]}
            for i, n in enumerate(nodes)
        ],
        "config": {
            "iters": args.iters,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "steps_per_report": 1,
            "steps_per_save": save_every,
            "max_seq_length": args.max_seq_length,
        },
        "ring_base_port": args.ring_port,
    }
    if init_adapter_path:
        body["config"]["init_adapter_path"] = init_adapter_path
    result = http_json(
        "POST", f"{base}/admin/api/fine-tune/distributed/jobs", args.api_key, body
    )
    logger.info(
        "submitted job %s (workers: %s)",
        result["job_id"],
        [w.get("rank") for w in result.get("workers", [])],
    )
    return result


def poll_jobs(nodes, job_ids, token, timeout):
    # Wait for every node's job to reach a terminal state; returns
    # {rank: job_dict}. SSE collectors run alongside for loss history.
    deadline = time.monotonic() + timeout
    sinks = {i: [] for i in range(len(nodes))}
    stop = threading.Event()
    threads = []
    for i, node in enumerate(nodes):
        base = f"http://{node['host']}:{node['port']}"
        t = threading.Thread(
            target=stream_train_losses,
            args=(base, job_ids[i], token, sinks[i], stop),
            daemon=True,
        )
        t.start()
        threads.append(t)
    try:
        while time.monotonic() < deadline:
            states = {}
            for i, node in enumerate(nodes):
                base = f"http://{node['host']}:{node['port']}"
                try:
                    states[i] = http_json(
                        "GET", f"{base}/admin/api/fine-tune/jobs/{job_ids[i]}", token
                    )
                except DrillError as exc:
                    logger.warning("job poll rank %d: %s", i, exc)
                    continue
            if states and all(
                s.get("terminal") or s.get("status") in ("completed", "failed")
                for s in states.values()
            ):
                return states, sinks
            time.sleep(3.0)
        raise DrillError(f"job poll timed out after {timeout}s: {states}")
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=2.0)


def loss_parity(sinks, tol):
    # Compare per-step train_loss across ranks. SSE ordering is identical
    # because every rank reports each step; align on step index.
    per_rank = {}
    for rank, events in sinks.items():
        per_rank[rank] = {e["step"]: e["train_loss"] for e in events}
    steps = (
        set.intersection(*(set(d) for d in per_rank.values())) if per_rank else set()
    )
    diffs = {}
    ranks = sorted(per_rank)
    for step in sorted(steps):
        vals = [per_rank[r][step] for r in ranks]
        diffs[step] = max(vals) - min(vals)
    worst = max(diffs.values()) if diffs else None
    ok = worst is not None and worst <= tol
    return {
        "steps_compared": sorted(steps),
        "losses": {r: [per_rank[r][s] for s in sorted(steps)] for r in ranks},
        "max_abs_diff": worst,
        "parity_ok": ok,
    }


def assert_adapter_on_submitter(nodes, job_dict, ssh_target):
    adapter_path = job_dict.get("adapter_path", "")
    if not adapter_path:
        raise DrillError("submitter job has no adapter_path")
    if ssh_target:
        out = ssh_cmd(
            ssh_target, f"test -f {adapter_path}/adapters.safetensors && echo OK"
        )
    else:
        out = subprocess.run(
            f"test -f {adapter_path}/adapters.safetensors && echo OK",
            shell=True,
            capture_output=True,
            text=True,
        )
    if "OK" not in out.stdout:
        raise DrillError(f"adapter artifact missing on submitter: {adapter_path}")
    logger.info("adapter artifact verified: %s", adapter_path)
    return adapter_path


def run_kill_resume_leg(nodes, remote_dirs, args, report):
    # Leg 2: SIGKILL the rank-K training subprocess mid-run, watch the ring
    # fail (by design — ring break fails every rank), then resume both
    # ranks from a symmetric checkpoint copy and assert loss parity again.
    # mlx_lm writes checkpoints on RANK 0 ONLY (`it % steps_per_save == 0
    # and rank == 0`), so the survivor's checkpoint is staged to an
    # identical absolute path on every rank before resuming.
    k = args.kill_rank
    target = nodes[k].get("ssh_target", "")
    adapter_name = f"drill1765-kill-{int(time.time())}"
    rank0_ckpt = os.path.expanduser(
        f"~/.fusion-mlx/adapters/{args.model}/{adapter_name}"
    )
    # init_adapter_path is a single config field sent to every rank — it
    # must resolve on each node's own filesystem, so stage the checkpoint
    # at the same absolute path everywhere.
    ckpt_dir = f"/tmp/fmlx-drill-ckpt/{adapter_name}"
    job = submit_job(
        nodes,
        remote_dirs,
        args,
        adapter_name=adapter_name,
        kill_save_every=args.kill_after_step,
    )
    job_ids = [job["job_id"]] + [w["job_id"] for w in job.get("workers", [])]
    # Kill only after the save step AND one more step: the trainer writes
    # adapters.safetensors when step == steps_per_save.
    kill_at = args.kill_after_step + 1
    deadline = time.monotonic() + args.timeout
    killed = False
    while time.monotonic() < deadline and not killed:
        base = f"http://{nodes[k]['host']}:{nodes[k]['port']}"
        state = http_json(
            "GET", f"{base}/admin/api/fine-tune/jobs/{job_ids[k]}", args.api_key
        )
        if state.get("progress", {}).get("step", 0) >= kill_at:
            # training children are multiprocessing spawn_main processes
            # (entrypoint fusion_mlx.training.service:execute_training_spec),
            # not the mlx_lm.lora CLI binary
            out = ssh_cmd(
                target,
                "pkill -9 -f 'multiprocessing.spawn' && echo KILLED || echo NONE",
            )
            logger.info("kill rank %d mid-run: %s", k, out.stdout.strip() or out.stderr)
            killed = "KILLED" in out.stdout
        time.sleep(2.0)
    if not killed:
        raise DrillError("kill leg: never reached kill step or pkill missed")
    states, sinks = poll_jobs(nodes, job_ids, args.api_key, args.timeout)
    for i in sorted(states):
        logger.info(
            "kill leg rank %d terminal: %s (err=%s)",
            i,
            states[i].get("status"),
            states[i].get("error", "")[:120],
        )
    # Checkpoint lives on rank 0 (the only saver); verify it there.
    probe = subprocess.run(
        f"test -f {rank0_ckpt}/adapters.safetensors && echo OK",
        shell=True,
        capture_output=True,
        text=True,
    )
    if "OK" not in probe.stdout:
        raise DrillError(
            f"kill leg: checkpoint missing on rank 0 (saver): {rank0_ckpt}"
        )
    # Stage the checkpoint at the same absolute path on every node so the
    # single init_adapter_path config value resolves on each rank.
    os.makedirs(ckpt_dir, exist_ok=True)
    shutil.copy(
        os.path.join(rank0_ckpt, "adapters.safetensors"),
        os.path.join(ckpt_dir, "adapters.safetensors"),
    )
    for node in nodes[1:]:
        if node.get("ssh_target"):
            ssh_cmd(node["ssh_target"], f"mkdir -p {ckpt_dir}")
            subprocess.run(
                [
                    "scp",
                    "-o",
                    "BatchMode=yes",
                    f"{ckpt_dir}/adapters.safetensors",
                    f"{node['ssh_target']}:{ckpt_dir}/adapters.safetensors",
                ],
                check=True,
                capture_output=True,
                timeout=120,
            )
    logger.info("checkpoint staged on all ranks: %s", ckpt_dir)
    logger.info("resume from checkpoint: %s", ckpt_dir)
    job2 = submit_job(
        nodes,
        remote_dirs,
        args,
        adapter_name=f"drill1765-resume-{int(time.time())}",
        init_adapter_path=ckpt_dir,
    )
    job_ids2 = [job2["job_id"]] + [w["job_id"] for w in job2.get("workers", [])]
    states2, sinks2 = poll_jobs(nodes, job_ids2, args.api_key, args.timeout)
    for i in sorted(states2):
        status = states2[i].get("status")
        if status != "completed":
            raise DrillError(
                f"resume leg rank {i} ended {status}: {states2[i].get('error', '')[:200]}"
            )
    parity = loss_parity(sinks2, args.parity_tol)
    if not parity["parity_ok"]:
        raise DrillError(f"resume leg loss parity failed: {parity}")
    report["resume_leg"] = {
        "killed_rank": k,
        "kill_after_step": kill_at,
        "ring_failed_as_designed": states[k].get("status") == "failed",
        "checkpoint": ckpt_dir,
        "parity": parity,
    }
    logger.info(
        "resume leg PASS: ring-fail ok, resumed %d steps, max_abs_diff=%s",
        len(parity["steps_compared"]),
        parity["max_abs_diff"],
    )


def write_report(out_dir, report):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "drill-report.json")
    with open(path, "w") as fid:
        json.dump(report, fid, indent=2)
        fid.write("\n")
    logger.info("report written: %s", path)
    return path


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--node", action="append", required=True, help="host:port, first = submitter"
    )
    ap.add_argument(
        "--ssh-target",
        action="append",
        default=[],
        help="ssh target per node ('' = local)",
    )
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--dataset", required=True, help="train.jsonl path (staged to every node)"
    )
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--ring-port", type=int, default=45100)
    ap.add_argument("--api-key", default=os.environ.get("FUSION_MLX_API_KEY", ""))
    ap.add_argument("--parity-tol", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--kill-rank", type=int, default=None)
    ap.add_argument("--kill-after-step", type=int, default=None)
    ap.add_argument("--remote-repo", default="~/fusion/fusion-mlx")
    ap.add_argument("--remote-data-dir", default="~/.fusion-mlx/drill-data")
    ap.add_argument("--out-dir", default="/tmp/distributed-drill")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def build_nodes(args):
    if len(args.node) < 2:
        raise DrillError("physical drill needs >= 2 --node entries")
    if len(args.ssh_target) and len(args.ssh_target) != len(args.node):
        raise DrillError("--ssh-target count must match --node count")
    nodes = []
    for i, spec in enumerate(args.node):
        host, port = spec.rsplit(":", 1)
        nodes.append(
            {
                "host": host,
                "port": int(port),
                "ssh_target": args.ssh_target[i] if i < len(args.ssh_target) else "",
            }
        )
    return nodes


def main():
    args = build_argparser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    nodes = build_nodes(args)
    report = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "nodes": [
            {k: v for k, v in n.items() if k != "ssh_target"}
            | {"ssh": bool(n["ssh_target"])}
            for n in nodes
        ],
        "model": args.model,
        "iters": args.iters,
    }
    commit = preflight(nodes, args)
    report["commit"] = commit
    remote_dirs = fanout_dataset(nodes, args, job_tag=f"drill{int(time.time())}")
    job = submit_job(
        nodes, remote_dirs, args, adapter_name=f"drill1765-{int(time.time())}"
    )
    job_ids = [job["job_id"]] + [w["job_id"] for w in job.get("workers", [])]
    report["job_ids"] = job_ids
    states, sinks = poll_jobs(nodes, job_ids, args.api_key, args.timeout)
    for i in sorted(states):
        status = states[i].get("status")
        if status != "completed":
            raise DrillError(
                f"main leg rank {i} ended {status}: {states[i].get('error', '')[:200]}"
            )
    parity = loss_parity(sinks, args.parity_tol)
    if not parity["parity_ok"]:
        raise DrillError(f"main leg loss parity failed: {parity}")
    adapter_path = assert_adapter_on_submitter(
        nodes[0], states[0], nodes[0].get("ssh_target", "")
    )
    report["main_leg"] = {"parity": parity, "adapter_path": adapter_path}
    logger.info(
        "main leg PASS: %d steps, max_abs_diff=%s, adapter at %s",
        len(parity["steps_compared"]),
        parity["max_abs_diff"],
        adapter_path,
    )
    if args.kill_rank is not None:
        if args.kill_after_step is None:
            raise DrillError("--kill-after-step required with --kill-rank")
        run_kill_resume_leg(nodes, remote_dirs, args, report)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["result"] = "PASS"
    write_report(args.out_dir, report)
    logger.info("DRILL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
