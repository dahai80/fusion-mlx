# SPDX-License-Identifier: Apache-2.0
# #1981: per-request prefix/radix cache hit telemetry for shared role prefixes.
# Logging stays at the existing terminal usage boundary; no token/text logging.
import logging
import threading
import time
from collections import deque
from typing import Any

logger = logging.getLogger(__name__)

_REQUEST_EVIDENCE: deque[dict[str, Any]] = deque(maxlen=256)
_EVIDENCE_LOCK = threading.Lock()


def prompt_cache_usage_fields(
    prompt_tokens: int, cached_tokens: int
) -> dict[str, int | bool | None]:
    # A zero-hit response explicitly reports miss for this request. Null
    # fields are reserved for paths where prompt accounting is unavailable.
    prompt = max(0, int(prompt_tokens or 0))
    cached = min(prompt, max(0, int(cached_tokens or 0)))
    return {
        "prompt_cache_hit": cached > 0,
        "prompt_cache_hit_tokens": cached,
        "prompt_cache_miss_tokens": prompt - cached,
        "prefix_cache_hit": cached > 0,
        "cached_prefix_tokens": cached,
    }


def log_prompt_cache_usage(
    *,
    request_id: str,
    model: str,
    prompt_tokens: int,
    cached_tokens: int,
    cache_source: str | None = None,
    stream: bool = False,
    completion_tokens: int = 0,
    cache_namespace: str = "default",
    finish_reason: str | None = None,
    **ignored: Any,
) -> dict[str, int | bool | None]:
    fields = prompt_cache_usage_fields(prompt_tokens, cached_tokens)
    prompt = max(0, int(prompt_tokens or 0))
    hit = int(fields["prompt_cache_hit_tokens"] or 0)
    hit_ratio = hit / prompt if prompt > 0 else 0.0
    logger.info(
        "request-cache: request_id=%s model=%s stream=%s prompt_tokens=%d "
        "prompt_cache_hit_tokens=%d prompt_cache_miss_tokens=%d hit_ratio=%.4f "
        "cache_source=%s",
        request_id,
        model,
        stream,
        prompt,
        hit,
        int(fields["prompt_cache_miss_tokens"] or 0),
        hit_ratio,
        cache_source or "none",
    )
    aborted = str(finish_reason or "").lower() == "abort"
    record = {
        "request_id": str(request_id)[:256],
        "model": str(model)[:256],
        "cached_tokens": hit,
        "prompt_cache_hit_tokens": hit,
        "prompt_cache_miss_tokens": int(fields["prompt_cache_miss_tokens"] or 0),
        "prompt_tokens": prompt,
        "completion_tokens": max(0, int(completion_tokens or 0)),
        "status": "aborted" if aborted else "succeeded",
        "aborted": aborted,
        "partial": aborted,
        "cache_namespace": str(cache_namespace or "default")[:128],
        "timestamp": time.time(),
    }
    with _EVIDENCE_LOCK:
        _REQUEST_EVIDENCE.append(record)
    return fields


def request_evidence_snapshot(limit: int = 100) -> list[dict[str, Any]]:
    bounded = max(0, min(int(limit), 256))
    with _EVIDENCE_LOCK:
        if bounded == 0:
            return []
        return [dict(record) for record in list(_REQUEST_EVIDENCE)[-bounded:]]


def reset_request_evidence() -> None:
    with _EVIDENCE_LOCK:
        _REQUEST_EVIDENCE.clear()
