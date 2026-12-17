# SPDX-License-Identifier: Apache-2.0
"""#1898: per-request usage audit log (JSONL) for third-party token accounting.

One append-only line per completed generation request, written at the
scheduler layer so every API surface (OpenAI / Anthropic / Ollama) is
covered uniformly. Purpose: independent server-side evidence for token
budgets — client self-reports have proven unreliable (agent-studio #866:
23k reported vs 400k+ real).

Best-effort by contract: an audit write failure must never fail the
inference request. Disable with FUSION_MLX_USAGE_AUDIT=0.
"""

import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_USAGE_DIR = Path.home() / ".fusion-mlx" / "usage"


def usage_audit_enabled() -> bool:
    return os.environ.get("FUSION_MLX_USAGE_AUDIT", "1") != "0"


def append_usage_record(
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    duration_s: float,
    finish_reason: str,
    request_id: str = "",
    provenance: str = "final",
    cache_source: str = "",
    gpu_timing_s: float | None = None,
    gpu_timing_basis: str = "unknown",
) -> None:
    """Append one JSONL line to ~/.fusion-mlx/usage/usage-YYYYMMDD.jsonl.

    Never raises: audit failures are logged once per call site context and
    swallowed so the serving path is untouched.
    """
    if not usage_audit_enabled():
        return
    try:
        now = datetime.now(UTC)
        # #1939 reopen: token counts are nonnegative after every mutation —
        # an upper-bound-only clamp still let negative probes reach JSONL.
        _prompt = max(0, int(prompt_tokens))
        _completion = max(0, int(completion_tokens))
        # #1939: serving-side sanity clamps — cached is a split of the
        # prompt; the audit line must never carry an impossible pair.
        _cached = max(0, min(int(cached_tokens), _prompt))
        record = {
            "ts": now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "model": model,
            "prompt_tokens": _prompt,
            "completion_tokens": _completion,
            "cached_tokens": _cached,
            "total_tokens": _prompt + _completion,
            # #1939: labeled wall-clock basis — duration_s is arrival-to-
            # finish wall time, never presented as GPU time.
            "duration_basis": "arrival_wall",
            "duration_s": round(float(duration_s), 3),
            # #1939: explicit GPU timing leg — None = not instrumented,
            # distinguishable from a measured zero. gpu_timing_basis names
            # what the value actually measured (never claimed GPU-exclusive).
            "gpu_timing_s": (
                round(float(gpu_timing_s), 3) if gpu_timing_s is not None else None
            ),
            "gpu_timing_basis": gpu_timing_basis,
            "finish_reason": finish_reason,
            "request_id": request_id,
            "provenance": provenance,
            # RFC-012 stage 1a (#1915): warm/cold provenance for the prompt
            # cache; "" = cold start or unknown mechanism.
            "cache_source": cache_source,
        }
        _USAGE_DIR.mkdir(parents=True, exist_ok=True)
        path = _USAGE_DIR / f"usage-{now.strftime('%Y%m%d')}.jsonl"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=True) + "\n")
    except Exception:
        logger.warning(
            "usage audit append failed (best-effort, request unaffected)",
            exc_info=True,
        )


def audit_from_completion_summary(request, output, model_name: str) -> None:
    """Scheduler-hook adapter: pull the audit fields off a finished
    RequestOutput + Request pair (same source _log_completion_summary
    reads, so audit and log can never disagree)."""
    try:
        now = time.monotonic()
        total_time = (now - request.arrival_time) if request.arrival_time else 0.0
        append_usage_record(
            model=model_name,
            prompt_tokens=getattr(output, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(output, "completion_tokens", 0) or 0,
            cached_tokens=getattr(output, "cached_tokens", 0) or 0,
            duration_s=total_time,
            finish_reason=str(getattr(output, "finish_reason", "") or "unknown"),
            request_id=str(getattr(output, "request_id", "") or ""),
            cache_source=str(getattr(output, "cache_source", "") or ""),
            # #1939: labeled decode wall-clock leg when the scheduler
            # stamped it; None = not instrumented (explicit marker).
            gpu_timing_s=getattr(output, "generation_duration_s", None),
            gpu_timing_basis=(
                "generation_loop_wall"
                if getattr(output, "generation_duration_s", None) is not None
                else "unknown"
            ),
        )
    except Exception:
        logger.warning("usage audit adapter failed (best-effort)", exc_info=True)


def audit_cancelled_request(request, model_name: str, request_id: str = "") -> None:
    """#1915 RFC-012 stage 1a: record a cancelled/aborted request with its
    known lower bound — tokens actually generated before the abort — so a
    cancelled task is never billed as zero. Called from the scheduler abort
    paths (decode-phase abort + mid-prefill cleanup), the single chokepoint
    covering client disconnects, timeouts and engine-level cancels for
    every API surface."""
    try:
        arrival = getattr(request, "arrival_time", None)
        total_time = (time.monotonic() - arrival) if arrival else 0.0
        prompt_ids = getattr(request, "prompt_token_ids", None) or []
        output_ids = getattr(request, "output_token_ids", None) or []
        prompt_tokens = len(prompt_ids) or int(
            getattr(request, "num_prompt_tokens", 0) or 0
        )
        completion_tokens = len(output_ids) or int(
            getattr(request, "num_output_tokens", 0) or 0
        )
        append_usage_record(
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=max(0, int(getattr(request, "cached_tokens", 0) or 0)),
            duration_s=total_time,
            finish_reason="cancelled",
            request_id=str(request_id or getattr(request, "request_id", "") or ""),
            provenance="partial",
            cache_source=str(getattr(request, "cache_source", "") or ""),
        )
    except Exception:
        logger.warning("usage audit cancel adapter failed (best-effort)", exc_info=True)
