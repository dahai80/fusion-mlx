# SPDX-License-Identifier: Apache-2.0
"""#2111: execution-plane pause-and-partial-recompute.

Between "keep everything" and "fail the request" there was no third
option: eviction paths require ref_count == 0, so an allocation failure
inside a live request (decode extension, COW, prefill OOM beyond its
single mx.clear_cache retry) killed it. This module adds the pause
alternative: when an allocation failure would kill a request, pause a
running victim instead — tear its batch row down through the abort
machinery while keeping the request registered and unfinished — and
auto-resume it by re-admission when the pressure signal clears.

Resume reuses the existing warm-start machinery: the victim's blocks
stay in the prefix block index after the abort-path release (blocks go
to ref 0 but remain hash-indexed), so the re-admitted prefill matches
the surviving prefix and recomputes only the tail beyond it. The
victim's already-delivered output tokens are appended to its prompt on
resume so generation continues from where the client stream stopped
(output_token_ids is kept for finish accounting; the engine only emits
new decode tokens).

Zero host sync: victim ranking reads only materialized scheduler state
(len of output_token_ids lists), never .item()/tolist() on MLX arrays.

Env gate: FUSION_MLX_PAUSE_RESUME=1 (config knob enable_pause_resume,
default off until pause-vs-fail telemetry justifies enabling).
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict

from ..request import RequestStatus

logger = logging.getLogger(__name__)

ENV_PAUSE_RESUME = "FUSION_MLX_PAUSE_RESUME"


def _pause_resume_enabled(self) -> bool:
    if bool(getattr(self.config, "enable_pause_resume", False)):
        return True
    raw = os.environ.get(ENV_PAUSE_RESUME, "").strip().lower()
    return raw in ("1", "on", "true", "yes")


def _paused_requests_default(self) -> OrderedDict[str, bool]:
    paused = getattr(self, "_paused_requests", None)
    if paused is None:
        paused = OrderedDict()
        self._paused_requests = paused
    return paused


def _pause_victim_for_pressure(self, failing_request_id: str) -> bool:
    """Pause one running victim so a failing allocation can succeed.

    Never pauses the failing request itself. Victims are ranked by the
    cheapest recompute tail (fewest already-delivered output tokens).
    Returns True when a victim was paused; the caller should retry the
    failed allocation before giving up.
    """
    if not _pause_resume_enabled(self):
        return False
    paused = _paused_requests_default(self)
    candidates: list[tuple[int, str]] = []
    for rid in list(self.running):
        if rid == failing_request_id:
            continue
        req = self.requests.get(rid)
        if req is None:
            continue
        if getattr(req, "vlm_extra_keys_for_cache", None):
            continue
        if getattr(req, "status", None) != RequestStatus.RUNNING:
            continue
        gen_count = len(getattr(req, "output_token_ids", []) or [])
        candidates.append((gen_count, rid))
    if not candidates:
        logger.debug(
            "pause-resume: no victim candidate while %s failed allocation",
            failing_request_id,
        )
        return False
    candidates.sort()
    _, victim_id = candidates[0]
    ok = _do_pause_request(self, victim_id)
    if ok:
        from ..server_metrics import get_server_metrics

        try:
            get_server_metrics().record_request_paused()
        except Exception:
            logger.debug("pause telemetry failed", exc_info=True)
    return ok


def _do_pause_request(self, request_id: str) -> bool:
    """Tear a running request's batch row down, keeping it resumable.

    Shares the abort teardown (batch removal, block release, spec-state
    cleanup) via _do_abort_request(pause=True) but keeps the request in
    the registry with status PREEMPTED and never marks it finished — the
    client stream stalls until the auto-resume re-admits it.
    """
    request = self.requests.get(request_id)
    if request is None:
        return False
    if request_id in getattr(self, "_paused_requests", {}):
        return True
    ok = self._do_abort_request(request_id, pause=True)
    if not ok:
        return False
    _paused_requests_default(self)[request_id] = True
    gen_count = len(getattr(request, "output_token_ids", []) or [])
    logger.info(
        "paused request %s for #2111 pause-resume (%d generated tokens "
        "will recompute on resume)",
        request_id,
        gen_count,
    )
    return True


def _resume_paused_requests(self, max_resume: int = 1) -> int:
    """Re-admit paused victims, oldest first, when pressure has cleared.

    Returns the number of requests resumed. Re-admission reuses the
    normal prefill warm-start paths: the victim's prompt blocks survived
    in the prefix block index, so only the generated tail (plus the
    extending output tokens) recomputes.
    """
    paused = _paused_requests_default(self)
    if not paused:
        return 0
    if getattr(self, "_admission_paused", False):
        return 0
    gate = getattr(self, "_kv_demand_gate", None)
    if gate is not None and getattr(gate, "_latched", False):
        logger.debug(
            "pause-resume: KV demand gate latched, holding %d paused",
            len(paused),
        )
        return 0
    resumed = 0
    recomputed = 0
    for request_id in list(paused):
        if resumed >= max_resume:
            break
        paused.pop(request_id, None)
        request = self.requests.get(request_id)
        if request is None:
            continue
        gen = list(getattr(request, "output_token_ids", []) or [])
        if gen:
            request.prompt_token_ids = list(request.prompt_token_ids) + gen
            request.num_prompt_tokens = len(request.prompt_token_ids)
            recomputed += len(gen)
        request.status = RequestStatus.WAITING
        self.waiting.append(request)
        resumed += 1
        logger.info(
            "resumed paused request %s (prompt extended to %d tokens, "
            "%d tail tokens recompute)",
            request_id,
            request.num_prompt_tokens,
            len(gen),
        )
    if resumed:
        from ..server_metrics import get_server_metrics

        try:
            get_server_metrics().record_request_resumed(resumed, recomputed)
        except Exception:
            logger.debug("resume telemetry failed", exc_info=True)
    return resumed
