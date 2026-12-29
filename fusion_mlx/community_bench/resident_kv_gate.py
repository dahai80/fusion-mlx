# SPDX-License-Identifier: Apache-2.0
"""#2172: pre-registered bench gate for flipping the resident_kv_budget_bytes
default.

Runs the same workload suite against two live servers (config A = legacy
unbounded budget, config B = bounded candidate) and emits a JSONL record the
default-flip PR must attach. Phases map 1:1 to the gates in issue #2172:

  memory   - phys_footprint after warm + N distinct long prompts (gate 1)
  ttft_cold- fresh-prefix TTFT p50 at 1k/5k tokens (gate 2)
  ttft_warm- repeat + suffix-extended prompt TTFT p50 (gate 3)
  hitrate  - prefix-cache hits/misses from admin stats (gate 4)
  decode   - single-stream fixed-length decode tps (gate 5a)
  burst    - 4-way concurrent aggregate tok/s (gate 5b)

Usage (servers already running, one per config):
  python -m fusion_mlx.community_bench.resident_kv_gate \
      --label legacy --port 11446 --admin-key $KEY [--out gate.jsonl]
"""

import argparse
import json
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

VOCAB = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    "nu xi omicron pi rho sigma tau upsilon phi chi psi omega "
)
MARGIN = 0.10


def _fp_gb(pid: int) -> float:
    out = subprocess.run(
        ["footprint", "--pid", str(pid), "-f", "bytes"], capture_output=True, text=True
    ).stdout
    m = re.search(r"Footprint:\s*([0-9]+) B", out)
    return int(m.group(1)) / 1e9 if m else 0.0


def _median(vals):
    xs = sorted(v for v in vals if v is not None)
    return xs[len(xs) // 2] if xs else None


class Gate:
    def __init__(self, port: int, model: str, key: str, pid: int):
        self.base = f"http://127.0.0.1:{port}"
        self.model = model
        self.headers = {"Authorization": f"Bearer {key}"}
        self.pid = pid
        self.client = httpx.Client(timeout=600, trust_env=False)

    def chat(self, prompt: str, max_tokens: int, want_ttft: bool = False):
        t0 = time.time()
        ttft = None
        usage = None
        with self.client.stream(
            "POST",
            f"{self.base}/v1/chat/completions",
            headers=self.headers,
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.startswith("data: ") and ttft is None and "[DONE]" not in line:
                    obj = json.loads(line[6:])
                    if obj.get("choices"):
                        ttft = time.time() - t0
                elif line.startswith("data: [DONE]"):
                    break
                elif line.startswith("data: ") and '"usage"' in line:
                    usage = json.loads(line[6:]).get("usage")
        return {
            "ttft": ttft if want_ttft else None,
            "wall": time.time() - t0,
            "ct": (usage or {}).get("completion_tokens", 0),
        }

    def hit_rate(self) -> dict:
        r = self.client.get(f"{self.base}/admin/api/stats", headers=self.headers)
        pc = r.json().get("prefix_cache", {})
        return {
            "hits": pc.get("hits", 0),
            "misses": pc.get("misses", 0),
            "hit_rate": pc.get("hit_rate", 0.0),
        }

    def run_suite(self, distinct_prompt_factory, perf_only=False) -> dict:
        res = {}
        rng = random.Random(1234)
        # gate 1: memory bound under distinct long prompts
        distinct = [distinct_prompt_factory(i, rng) for i in range(10)]
        if perf_only:
            self.chat("Warm up.", 8)
            time.sleep(1)
        else:
            res["fp_warm"] = _fp_gb(self.pid)
            for i, p in enumerate(distinct):
                self.chat(p, 24)
                time.sleep(0.5)
                if i in (0, 2, 5, 8):
                    res[f"fp_after_{i}"] = _fp_gb(self.pid)
            res["fp_final"] = _fp_gb(self.pid)
            res["hr_after_memory"] = self.hit_rate()
        # gate 2: fresh-prefix TTFT (unique bodies, 1k and 5k)
        t1k, t5k = [], []
        for j in range(5):
            words = " ".join(rng.choice(VOCAB.split()) for _ in range(64))
            t1k.append(
                self.chat(
                    f"F{j}. " + words * 16 + " List 1 to 10.", 16, want_ttft=True
                )["ttft"]
            )
        for j in range(3):
            words = " ".join(rng.choice(VOCAB.split()) for _ in range(320))
            t5k.append(
                self.chat(
                    f"G{j}. " + words * 16 + " List 1 to 10.", 16, want_ttft=True
                )["ttft"]
            )
        res["ttft_cold_1k_p50"] = _median(t1k)
        res["ttft_cold_5k_p50"] = _median(t5k)
        # gate 3: warm repeat then suffix-extended
        base_words = " ".join(rng.choice(VOCAB.split()) for _ in range(64))
        repeat = f"W. " + base_words * 16 + " List 1 to 10."
        for _ in range(2):
            self.chat(repeat, 16)
        wt = [self.chat(repeat, 16, want_ttft=True)["ttft"] for _ in range(3)]
        suffix = "W. " + base_words * 16 + f" extra {rng.random()}. " "List 1 to 10."
        for _ in range(2):
            self.chat(suffix, 16)
        et = [self.chat(suffix, 16, want_ttft=True)["ttft"] for _ in range(3)]
        res["ttft_warm_repeat_p50"] = _median(wt)
        res["ttft_warm_extended_p50"] = _median(et)
        res["hr_after_warm"] = self.hit_rate()
        # gate 5a: single-stream decode, fixed-length
        dec = " ".join(rng.choice(VOCAB.split()) for _ in range(10000))
        tpss = []
        for _ in range(3):
            r = self.chat(f"D. {dec} end. " + VOCAB * 10 + "Count from 1 to 100.", 256)
            if r["ct"] == 256 and r["wall"] > 0:
                tpss.append(256 / r["wall"])
        res["decode_tps_med"] = _median(tpss)
        # gate 5b: 4-way concurrent burst
        aggs = []
        for rep in range(2):
            prompts = [
                f"B{rep}{k}. " + distinct_prompt_factory(k, rng) for k in range(4)
            ]
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=4) as ex:
                cts = [
                    f.result()["ct"]
                    for f in [ex.submit(self.chat, p, 64) for p in prompts]
                ]
            wall = time.time() - t0
            if all(cts):
                aggs.append(sum(cts) / wall)
        res["burst_agg_med"] = _median(aggs)
        return res


def distinct_factory(i: int, rng: random.Random) -> str:
    words = " ".join(rng.choice(VOCAB.split()) for _ in range(500))
    return f"T{i}. " + (words + " ") * 16 + f" end {rng.random()}."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="qwen3.5-4b-4bit")
    ap.add_argument("--admin-key", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--out", default="/tmp/resident_kv_gate.jsonl")
    ap.add_argument("--perf-only", action="store_true")
    args = ap.parse_args()

    g = Gate(args.port, args.model, args.admin_key, args.pid)
    data = g.run_suite(distinct_factory, perf_only=args.perf_only)
    record = {"label": args.label, "pid": args.pid, "data": data, "ts": time.time()}
    with open(args.out, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
