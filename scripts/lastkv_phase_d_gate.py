#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""LastKV Phase D reference gate for the vendored qwen4_exp port.

Runs the LastKV-Qwen4-Preview BF16 checkpoint through the vendored MLX model
and compares boundary top-10 logprobs and 16-token greedy continuations
against the official vLLM golden traces (offline, no vLLM needed):

  tests/golden_parity/qwen4_preview_vllm_boundary_traces.json

Usage (from a fusion-mlx worktree, production venv python):
  PYTHONPATH=<worktree> python scripts/lastkv_phase_d_gate.py \
      --model ~/.fusion-mlx/models/LastKV-Qwen4-Preview \
      --trace <LastKV-repo>/tests/golden_parity/qwen4_preview_vllm_boundary_traces.json \
      --out <evidence-dir>/phase_d_gate.json [--smoke]

Serial GPU use only; no other GPU process may run concurrently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

logger = logging.getLogger("lastkv_phase_d")

BOUNDARY_QS = [3070, 3071, 3072, 3073, 3074, 3075, 5118, 5119, 5120, 5121, 5316, 6143]
RUN_A_LEN = 6144
RUN_B_LEN = 5317
GEN_TOKENS = 16
TOPK = 10


def build_prompt_ids(tok, trace: dict) -> list[int]:
    # Single source of truth for the deterministic prompt: the official dump
    # script (stdlib-only top level, safe to import).
    sys.path.insert(0, "/private/tmp/mlxlm-probe/LastKV/scripts")
    from dump_qwen4_preview_boundary_trace import build_deterministic_prompt_ids

    ids = build_deterministic_prompt_ids(tok, total_len=trace["prompt_spec"]["total_len"])
    sha = hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()
    expected = trace["prompt_spec"]["sha256_json_ids"]
    if sha != expected:
        raise ValueError(f"prompt sha mismatch: got {sha}, want {expected}")
    logger.info("prompt ids verified: len=%d sha=%s", len(ids), sha[:12])
    return ids


def load_model(model_path: str) -> tuple:
    from fusion_mlx.patches.qwen4 import apply_qwen4_patch

    apply_qwen4_patch()
    import mlx_lm

    cfg = json.loads((Path(model_path) / "config.json").read_text())
    text_cfg = cfg.get("text_config", {})
    alphas = text_cfg.get("lastkv_alphas_path")
    if not alphas:
        raise ValueError("config has no lastkv_alphas_path; not a LastKV checkpoint")
    abs_alphas = Path(model_path) / alphas
    if not abs_alphas.is_file():
        raise ValueError(f"alphas file missing: {abs_alphas}")
    # The Preview checkpoint ships native mtp.* tensors but omits the mtp
    # config block; mlx_lm.load is strict, so the head must be built. Same
    # block shape as the local oQ4e-mtp checkpoint (rope_theta matches the
    # backbone's 1e7).
    model_config = {
        "text_config": {
            **text_cfg,
            "mtp": {
                "hybrid": True,
                "layer_types": ["full_attention"],
                "num_hidden_layers": 1,
                "rope_theta": text_cfg.get("rope_parameters", {}).get(
                    "rope_theta", 10000000.0
                ),
            },
            "mtp_num_hidden_layers": 1,
        }
    }
    model, tok = mlx_lm.load(model_path, model_config=model_config, trust_remote_code=True)
    # Probe hook: activation dtype. Q8 weights stay packed; only fp16 params
    # (norms, biases, alphas) are cast so the whole compute graph runs bf16.
    act_dtype = os.environ.get("GATE_ACT_DTYPE", "").strip().lower()
    if act_dtype == "bf16":
        model.apply(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float16 else a)
        logger.info("activation dtype forced to bf16")
    # Probe hook: requantize every QuantizedLinear at a different group size.
    # Same Q8 magnitude, different rounding detail; if boundary logits change
    # materially the outputs are hypersensitive to weight-rounding detail.
    requant_gs = int(os.environ.get("GATE_REQUANT_GS", "0"))
    if requant_gs:
        from mlx.nn.layers.quantized import QuantizedLinear, QuantizedEmbedding

        changed = 0

        def _rt(a):
            nonlocal changed
            return a

        for name, mod in model.named_modules():
            if isinstance(mod, QuantizedLinear) or isinstance(mod, QuantizedEmbedding):
                w = mx.dequantize(
                    mod.weight, mod.scales, mod.biases, group_size=mod.group_size, bits=mod.bits
                )
                q, s, b = mx.quantize(w, bits=mod.bits, group_size=requant_gs)
                mod.weight = q
                mod.scales = s
                mod.biases = b
                mod.group_size = requant_gs
                changed += 1
        mx.eval(model.parameters())
        logger.info("requantized %d layers at group_size=%d", changed, requant_gs)
    inner = getattr(model, "model", model)
    inner._lastkv_alphas_path = str(abs_alphas)
    # The strict BF16 load leaves ~16 GiB in the Metal allocator cache, which
    # pushed a 128 GiB machine into memory thrash; release it eagerly.
    mx.metal.clear_cache()
    logger.info("model loaded; alphas=%s", abs_alphas)
    return model, tok


def top10_from_logits(logits_row: mx.array) -> dict:
    l32 = logits_row.astype(mx.float32)
    lp = l32 - mx.logsumexp(l32)
    top = mx.argpartition(-lp, TOPK - 1)[:TOPK]
    top = top[mx.argsort(-lp[top])]
    lps = lp[top]
    return {
        "argmax_token_id": int(top[0].item()),
        "top_token_ids": [int(t) for t in top.tolist()],
        "top_logprobs": [round(float(v), 6) for v in lps.tolist()],
    }


def chunked_prefill(model, cache, ids: list[int], chunk: int, capture_qs: list[int]):
    """Prefill ids in chunks; capture top-10 logprobs for the given query positions.

    Query q's distribution = logits row produced when token position q is fed
    (row q - chunk_start of that chunk's output).
    """
    captures: dict[int, dict] = {}
    want = sorted(q for q in capture_qs if q < len(ids))
    t0 = time.time()
    last_out = None
    for s0 in range(0, len(ids), chunk):
        s1 = min(s0 + chunk, len(ids))
        hit = [q for q in want if s0 <= q < s1]
        out = model(mx.array([ids[s0:s1]]), cache)
        if s1 == len(ids):
            last_out = out[0, -1]
            mx.eval(last_out)
        if hit:
            rows = [q - s0 for q in hit]
            sel = out[0, rows]
            mx.eval(sel)
            for i, q in enumerate(hit):
                captures[q] = top10_from_logits(sel[i])
            want = [q for q in want if q >= s1]
        if s1 % (chunk * 4) == 0 or s1 == len(ids):
            logger.info("prefill %d/%d (%.1fs)", s1, len(ids), time.time() - t0)
    if want:
        raise ValueError(f"capture missed query positions: {want}")
    if last_out is None:
        raise ValueError("empty prefill")
    # First greedy token comes from the last prefill row; do not re-feed the
    # final prompt token (the golden harness emits from this distribution).
    return captures, top10_from_logits(last_out)


def run_and_generate(model, tok, ids: list[int], chunk: int, capture_qs: list[int]):
    cache = model.make_cache()
    captures, first = chunked_prefill(model, cache, ids, chunk, capture_qs)
    nxt = int(first["argmax_token_id"])
    gen = [nxt]
    last = nxt
    logits = None
    for _ in range(GEN_TOKENS - 1):
        logits = model(mx.array([[last]]), cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        gen.append(nxt)
        last = nxt
    if logits is not None:
        mx.eval(logits)
    return captures, first, gen


def compare(name: str, got_top: dict, want_top: dict, got_gen=None, want_gen=None):
    res = {"name": name}
    res["argmax_match"] = got_top["argmax_token_id"] == want_top["argmax_token_id"]
    got_lp1 = got_top["top_logprobs"][0]
    want_lp1 = want_top["top_logprobs"][0]
    res["top1_lp_delta"] = round(abs(got_lp1 - want_lp1), 6)
    overlap = len(set(got_top["top_token_ids"]) & set(want_top["top_token_ids"]))
    res["top10_overlap"] = overlap
    if got_gen is not None:
        res["gen_match"] = got_gen == want_gen
        res["gen_first_mismatch_idx"] = next(
            (i for i, (a, b) in enumerate(zip(got_gen, want_gen)) if a != b), None
        )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    trace = json.loads(Path(args.trace).read_text())
    golden = trace["lastkv_preview_1kv_bf16"]

    t0 = time.time()
    model, tok = load_model(args.model)
    logger.info("load wall %.1fs", time.time() - t0)
    ids = build_prompt_ids(tok, trace)

    if args.smoke:
        cache = model.make_cache()
        t1 = time.time()
        out = model(mx.array([ids[:512]]), cache)
        mx.eval(out)
        logger.info("smoke prefill 512 wall %.1fs finite=%s", time.time() - t1,
                    bool(mx.isfinite(out).all().item()))
        t2 = time.time()
        for i in range(8):
            out = model(mx.array([[int(mx.argmax(out[0, -1]).item())]]), cache)
            mx.eval(out)
        logger.info("smoke decode 8 wall %.1fs", time.time() - t2)
        print(json.dumps({"smoke": "ok"}))
        return 0

    if args.profile:
        # Small prefill + a few decode steps with per-step wall + Metal
        # allocator stats to locate the wall-time hotspot.
        import mlx.core as _mx

        def gpu_stat() -> str:
            return (
                f"active={_mx.metal.get_active_memory() / 2**30:.2f}GiB "
                f"cache={_mx.metal.get_cache_memory() / 2**30:.2f}GiB "
                f"peak={_mx.metal.get_peak_memory() / 2**30:.2f}GiB"
            )

        cache = model.make_cache()
        _mx.metal.clear_cache()
        _mx.metal.reset_peak_memory()

        def sys_free() -> float:
            import subprocess

            out_s = subprocess.run(
                ["memory_pressure", "-Q"], capture_output=True, text=True
            ).stdout
            for line in out_s.splitlines():
                if "free percentage" in line:
                    return float(line.split(":")[1].strip().rstrip("%"))
            return -1.0

        t1 = time.time()
        out = model(mx.array([ids[:128]]), cache)
        mx.eval(out)
        logger.info(
            "prefill 128 wall %.1fs %s sysfree=%.0f%%",
            time.time() - t1,
            gpu_stat(),
            sys_free(),
        )
        last = int(mx.argmax(out[0, -1]).item())
        for i in range(3):
            t2 = time.time()
            out = model(mx.array([[last]]), cache)
            mx.eval(out)
            last = int(mx.argmax(out[0, -1]).item())
            logger.info(
                "decode %d wall %.1fs %s sysfree=%.0f%%",
                i,
                time.time() - t2,
                gpu_stat(),
                sys_free(),
            )
        return 0

    evidence: dict = {
        "schema": "lastkv_phase_d_gate_v1",
        "model": args.model,
        "chunk": args.chunk,
        "runs": {},
        "comparisons": {},
    }

    # Run A: aligned prefill 6144 -> all boundary captures + 16-token greedy.
    tA = time.time()
    capA, firstA, genA = run_and_generate(
        model, tok, ids[:RUN_A_LEN], args.chunk, BOUNDARY_QS
    )
    evidence["runs"]["S6144_aligned"] = {
        "wall_s": round(time.time() - tA, 1),
        "first_step_top10": firstA,
        "generated": genA,
        "boundary_captures": {str(q): capA[q] for q in sorted(capA)},
    }
    logger.info("run A wall %.1fs", time.time() - tA)

    # Run B: unaligned prefill 5317 -> 16-token greedy (fresh cache).
    tB = time.time()
    capB, firstB, genB = run_and_generate(
        model, tok, ids[:RUN_B_LEN], args.chunk, [5316]
    )
    evidence["runs"]["S5317_unaligned"] = {
        "wall_s": round(time.time() - tB, 1),
        "first_step_top10": firstB,
        "generated": genB,
    }
    logger.info("run B wall %.1fs", time.time() - tB)

    # Comparisons against the vLLM golden traces.
    comps = []
    for q in BOUNDARY_QS:
        want = golden["boundary_traces"][f"q={q}"]
        comps.append(compare(f"boundary_q{q}", capA[q], want))
    for run_name, gen, first in (
        ("S6144_aligned", genA, firstA),
        ("S5317_unaligned", genB, firstB),
    ):
        want = golden["continuations"][run_name]
        comps.append(
            compare(
                f"continuation_{run_name}",
                first,
                want["first_step_top10"],
                got_gen=gen,
                want_gen=want["generated_token_ids"],
            )
        )
    evidence["comparisons"] = comps

    boundary_ok = sum(1 for c in comps if c["name"].startswith("boundary") and c["argmax_match"])
    gen_ok = all(c.get("gen_match") for c in comps if "gen_match" in c)
    evidence["summary"] = {
        "argmax_matches": f"{boundary_ok}/{len(BOUNDARY_QS)}",
        "greedy_exact": gen_ok,
        "max_top1_lp_delta": max(c["top1_lp_delta"] for c in comps),
    }
    verdict = boundary_ok >= 11 and gen_ok
    evidence["summary"]["pass"] = bool(verdict)

    out = Path(args.out)
    out.write_text(json.dumps(evidence, indent=1))
    logger.info("evidence written to %s; verdict=%s", out, verdict)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
