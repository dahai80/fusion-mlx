# SPDX-License-Identifier: Apache-2.0
#
# Per-request spec-decode method selection. Bridges SpecAutoRouter (a pure
# decision function designed for request-time signals) to the scheduler's
# dispatch point: given which methods are actually loaded at boot + the
# previous request's acceptance rate + prompt length, pick the active method
# for THIS request. Returns None when no method is loaded (spec disabled).
#
# This is a SETUP-time per-request choice, not mid-decode hot-swap: the active
# method is fixed for the lifetime of one request (decided when the request
# first enters pure-decode), so no KV cache rebuild or draft reload happens
# mid-generation. Methods not loaded at boot are never recommended - per-request
# cross-method routing to an UNLOADED method would need lazy draft load (seconds
# of latency, unacceptable); resident multi-method is the operator's choice via
# --enable-dflash --suffix-decoding etc.
from __future__ import annotations

import logging

from .auto_router import (
    METHOD_DFLASH,
    METHOD_DFLASH2,
    METHOD_DSPARK,
    METHOD_DSPINE,
    METHOD_EAGLE3,
    METHOD_MEDUSA,
    METHOD_MTP,
    METHOD_NGRAM,
    RouteSignals,
    SpecAutoRouter,
)

logger = logging.getLogger(__name__)

_DEFAULT_ROUTER = SpecAutoRouter()


def loaded_methods(
    *,
    suffix: bool = False,
    eagle3: bool = False,
    dflash: bool = False,
    dflash2: bool = False,
    dspark: bool = False,
    dspine: bool = False,
    mtp: bool = False,
    medusa: bool = False,
) -> dict[str, bool]:
    return {
        METHOD_NGRAM: suffix,
        METHOD_EAGLE3: eagle3,
        METHOD_DFLASH: dflash,
        METHOD_DFLASH2: dflash2,
        METHOD_DSPARK: dspark,
        METHOD_DSPINE: dspine,
        METHOD_MTP: mtp,
        METHOD_MEDUSA: medusa,
    }


def prompt_repeat_ratio(token_ids, ngram: int = 8) -> float | None:
    """Fraction of 8-gram positions repeating an earlier 8-gram.

    Deterministic prompt-only signal (no model call). None when the prompt
    cannot yield at least two n-gram windows.
    """
    tokens = list(token_ids or [])
    if len(tokens) < 2 * ngram:
        return None
    seen: set[tuple] = set()
    repeats = 0
    total = 0
    for i in range(len(tokens) - ngram + 1):
        gram = tuple(tokens[i : i + ngram])
        total += 1
        if gram in seen:
            repeats += 1
        else:
            seen.add(gram)
    return repeats / total if total else None


def select_active_method(
    prompt_token_count: int,
    loaded: dict[str, bool],
    *,
    max_tokens: int | None = None,
    recent_accept_rate: float | None = None,
    current_method: str | None = None,
    has_mtp: bool = False,
    model_family: str | None = None,
    is_recurrent: bool = False,
    bucket_accept_rate: float | None = None,
    output_bucket: int | None = None,
    prompt_repeat_ratio: float | None = None,
    router: SpecAutoRouter | None = None,
) -> str | None:
    active_router = _DEFAULT_ROUTER if router is None else router
    available = frozenset(m for m, ok in loaded.items() if ok)
    if not available:
        logger.debug(
            "spec-route: no spec method loaded -> spec disabled for this request"
        )
        return None
    signals = RouteSignals(
        prompt_token_count=prompt_token_count,
        max_tokens=max_tokens,
        has_mtp=has_mtp and METHOD_MTP in available,
        recent_accept_rate=recent_accept_rate,
        current_method=current_method if current_method in available else None,
        available=available,
        model_family=model_family,
        is_recurrent=is_recurrent,
        bucket_accept_rate=bucket_accept_rate,
        output_bucket=output_bucket,
        prompt_repeat_ratio=prompt_repeat_ratio,
    )
    method = active_router.decide(signals)
    # Degenerate fallback (e.g. the only loaded method was abandoned and
    # excluded) can yield a method not in available - disable spec rather
    # than dispatch an unloaded method.
    if method not in available:
        logger.info(
            "spec-route: decided %s not in loaded %s -> spec disabled",
            method,
            sorted(available),
        )
        return None
    logger.info(
        "spec-route: prompt_tokens=%d loaded=%s recent_accept=%s current=%s "
        "family=%s max_tokens=%s -> %s",
        prompt_token_count,
        sorted(available),
        f"{recent_accept_rate:.2f}" if recent_accept_rate is not None else "None",
        current_method,
        signals.model_family,
        signals.max_tokens,
        method,
    )
    return method
