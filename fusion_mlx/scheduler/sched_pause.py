import logging

from ..request import RequestStatus
from .pause_gate import PauseCandidate, PauseGate

logger = logging.getLogger(__name__)


def _gather_pause_candidates(sched) -> list[PauseCandidate]:
    # #2111: a pause victim must have a rebuildable boundary snapshot —
    # without one, resuming means a full re-prefill (no better than dying).
    # Snapshot availability comes from the request-scoped boundary snapshot
    # index ({request_id: {tc: None-or-cached-states}}); tc=None marks
    # states offloaded to SSD, which the resume path reloads.
    candidates: list[PauseCandidate] = []
    for rid, request in getattr(sched, "running", {}).items():
        snap = getattr(sched, "_boundary_cache_snapshots", {}).get(rid) or {}
        tcs = [tc for tc in snap if tc and tc > 0]
        if not tcs:
            continue
        uid = getattr(sched, "request_id_to_uid", {}).get(rid)
        if uid is None:
            continue
        cache_tokens = int(getattr(request, "num_computed_tokens", 0) or 0)
        if cache_tokens <= 0:
            continue
        candidates.append(
            PauseCandidate(
                uid=uid,
                cache_tokens=cache_tokens,
                last_snapshot_tc=max(tcs),
                remaining_output=0,
            )
        )
    return candidates


def _do_pause_request(sched, request_id: str) -> bool:
    """Pause a running sequence: capture nothing new, drop the row, free KV.

    Must be called from the step() context. The request object stays in
    sched.requests (streaming clients keep waiting; outputs stall until
    resume). The boundary snapshot taken earlier is the resume point.
    """
    gate = PauseGate.get()
    if not gate.enabled():
        return False
    request = sched.requests.get(request_id)
    if request is None:
        return False
    rid_snap = getattr(sched, "_boundary_cache_snapshots", {}).get(request_id) or {}
    if not [tc for tc in rid_snap if tc and tc > 0]:
        logger.debug(
            "pause refused for %s: no boundary snapshot to resume from",
            request_id,
        )
        return False
    uid = getattr(sched, "request_id_to_uid", {}).get(request_id)
    if uid is None:
        return False

    # Abort-style teardown (mirrors _do_abort_request): sync in-flight GPU
    # work before batch state mutation — batch_generator.remove() triggers
    # lazy KV cache array slicing whose backing buffers are still referenced
    # by in-flight Metal command buffers.
    from .sched_trim import _safe_sync_stream

    _safe_sync_stream(sched._stream)
    try:
        sched.batch_generator.remove([uid], return_prompt_caches=False)
    except Exception:
        logger.warning("pause: batch remove failed for uid=%d", uid, exc_info=True)
        return False
    sched._remove_uid_from_active_batch(uid)
    if hasattr(sched.model, "unregister_rope_delta"):
        sched.model.unregister_rope_delta(uid)
    from .sched_trim import _unregister_uid_row

    _unregister_uid_row(sched.model, uid)
    sched.uid_to_request_id.pop(uid, None)
    sched.request_id_to_uid.pop(request_id, None)
    if request_id in sched.running:
        del sched.running[request_id]
    sched._cleanup_detokenizer(request_id)

    sched._paused_requests[request_id] = request
    from ..server_metrics import get_server_metrics

    get_server_metrics().record_pause_event(paused=1)
    logger.info(
        "pause: request %s paused (uid=%d, snapshot tc=%d) — KV freed",
        request_id,
        uid,
        max(tc for tc in rid_snap if tc and tc > 0),
    )
    return True


def _pause_victim_for_pressure(sched) -> str | None:
    """Select and pause a victim row under allocation pressure.

    Returns the paused request_id, or None when the gate is off or no
    viable victim exists. Callers retry their failed allocation after a
    successful pause.
    """
    gate = PauseGate.get()
    if not gate.enabled():
        return None
    candidates = _gather_pause_candidates(sched)
    victim = gate.select_victim(candidates)
    if victim is None:
        return None
    rid = sched.uid_to_request_id.get(victim.uid)
    if rid is None:
        return None
    if _do_pause_request(sched, rid):
        return rid
    return None


def _resume_paused_requests(sched) -> int:
    """Re-admit paused rows from their boundary snapshots.

    Called from the step() context. Re-enqueue is admission-safe: if
    pressure is still high the KV demand gate defers the request again,
    so probing every step is safe. Returns the number of rows resumed.
    """
    paused = getattr(sched, "_paused_requests", None)
    if not paused:
        return 0
    store = getattr(sched, "_boundary_snapshot_store", None)
    resumed = 0
    for rid in list(paused):
        request = paused.get(rid)
        if request is None or rid not in sched.requests:
            paused.pop(rid, None)
            continue
        snap = getattr(sched, "_boundary_cache_snapshots", {}).get(rid) or {}
        tcs = [tc for tc in snap if tc and tc > 0]
        if not tcs:
            continue
        tc = max(tcs)
        states = snap[tc]
        if states is None:
            if store is None:
                continue
            states = store.load(rid, tc)
            if not states:
                continue
        try:
            caches = sched._build_cache_from_full_states(states, tc)
        except Exception:
            logger.warning(
                "pause-resume: cache rebuild failed for %s", rid, exc_info=True
            )
            caches = None
        if not caches:
            continue

        extended_prompt = list(request.prompt_token_ids or []) + list(
            request.output_token_ids or []
        )
        request.prompt_token_ids = extended_prompt
        request.prompt_cache = caches
        request.block_table = None
        request.shared_prefix_blocks = 0
        request.cached_tokens = tc
        request.remaining_tokens = extended_prompt[tc:]
        request.num_computed_tokens = tc
        request.status = RequestStatus.WAITING
        sched.waiting.append(request)
        paused.pop(rid, None)
        resumed += 1
        from ..server_metrics import get_server_metrics

        get_server_metrics().record_pause_event(
            resumed=1, tokens_recomputed=len(request.remaining_tokens)
        )
        logger.info(
            "pause-resume: request %s re-enqueued (tc=%d, %d tokens to recompute)",
            rid,
            tc,
            len(request.remaining_tokens),
        )
    return resumed
