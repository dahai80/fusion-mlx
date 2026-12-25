# SPDX-License-Identifier: Apache-2.0
# #1480 item 2b: cooperative training-job abort. When the memory enforcer
# is under sustained pressure, has already evicted (or cannot find) any
# inference victim, and an in-process training job is the dominant memory
# consumer, evicting models cannot relieve the pressure — the training job
# itself must stop before the host dies (the #1473 panic class).
#
# Mechanics: each training service registers its active job before the
# train loop and deregisters in a finally. The loop calls check_abort()
# between iterations — Python cannot cancel a running thread, so the abort
# is cooperative and bounds the blast radius to one train step. The
# enforcer calls abort_all_active() (via request_abort_all) when its soft
# pressure persists past the #1473 hard-tier threshold with no victim at
# all. Opt-out knob: FUSION_MLX_ENFORCER_ABORT_TRAINING=0.

# #1483 item 2b: check_abort() also enforces the training-side RSS hard
# stop. The enforcer abort reacts to pool-level pressure, but the training
# process itself can balloon (activation headroom underestimate, co-resident
# growth after admission) faster than the enforcer's poll cadence — the
# #1473 panic class died mid-flight with admission passed. Knob
# FUSION_MLX_TRAIN_HARD_STOP_RSS_GB: when process RSS stays above it for
# _RSS_STRIKES consecutive between-iteration checks, the job is aborted
# (FAILED with reason) before the enforcer's process-level fatal-exit and
# long before the host watchdog. An explicit value overrides; an explicit 0
# opts out; since #1716 an UNSET knob no longer disables — the process-mode
# child watcher then falls back to a safe derived default (see
# proc.default_hard_stop_limit_gb) so every training child is enforced.

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()
# job_id -> {"service": <label>, "reason": <str | None>}
_active: dict[str, dict] = {}

# #1483: consecutive over-limit observations required before the hard stop
# fires. One train step apart each — a single noisy reading must not kill a
# healthy job.
_RSS_STRIKES = 3
# job_id -> consecutive over-limit count
_rss_strikes: dict[str, int] = {}


class TrainingAbortedError(RuntimeError):
    # Raised by check_abort() inside the train loop. Subclasses RuntimeError
    # so the services' generic `except Exception` in _run_job records it as
    # a FAILED job with the reason as the message.
    pass


def abort_enabled() -> bool:
    raw = os.environ.get("FUSION_MLX_ENFORCER_ABORT_TRAINING", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no")


def register_job(job_id: str, service: str) -> None:
    with _lock:
        _active[job_id] = {"service": service, "reason": None}
    logger.debug(
        "training abort registry: +%s (%s), active=%d", job_id, service, len(_active)
    )


def deregister_job(job_id: str) -> None:
    with _lock:
        entry = _active.pop(job_id, None)
        _rss_strikes.pop(job_id, None)
    if entry is not None:
        logger.debug(
            "training abort registry: -%s (%s), active=%d",
            job_id,
            entry["service"],
            len(_active),
        )


def request_abort(job_id: str, reason: str) -> bool:
    with _lock:
        entry = _active.get(job_id)
        if entry is None or entry["reason"] is not None:
            return False
        entry["reason"] = reason
    logger.warning(
        "training job %s (%s) abort requested: %s",
        job_id,
        _active_label(job_id),
        reason,
    )
    return True


def abort_all_active(reason: str) -> int:
    with _lock:
        pending = [jid for jid, e in _active.items() if e["reason"] is None]
        for jid in pending:
            _active[jid]["reason"] = reason
        total = len(_active)
    if pending:
        logger.warning(
            "training abort: requested for %d job(s) %s (%d registered) — reason: %s",
            len(pending),
            pending,
            total,
            reason,
        )
    return len(pending)


def abort_reason(job_id: str) -> str | None:
    with _lock:
        entry = _active.get(job_id)
        return entry["reason"] if entry is not None else None


def active_jobs() -> list[tuple[str, str]]:
    with _lock:
        return [(jid, e["service"]) for jid, e in _active.items()]


def check_abort(job_id: str) -> None:
    # Called between train iterations. Raises TrainingAbortedError when an
    # abort was requested for this job, or when the #1483 RSS hard stop
    # trips; no-op otherwise (including when the job is not registered).
    check_rss_hard_stop(job_id)
    with _lock:
        entry = _active.get(job_id)
        reason = entry["reason"] if entry is not None else None
    if reason is not None:
        raise TrainingAbortedError(reason)


def hard_stop_limit_gb() -> float:
    # #1483: FUSION_MLX_TRAIN_HARD_STOP_RSS_GB, parsed per call (cheap) so
    # tests and ops can flip it without an import-cycle dance. 0/unset =
    # disabled. Invalid values fail loudly and disable — a mis-typed knob
    # must never kill every job on the box.
    raw = os.environ.get("FUSION_MLX_TRAIN_HARD_STOP_RSS_GB")
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        logger.warning(
            "Invalid FUSION_MLX_TRAIN_HARD_STOP_RSS_GB=%r — RSS hard stop "
            "disabled (#1483)",
            raw,
        )
        return 0.0
    if val <= 0:
        return 0.0
    return val


def hard_stop_disabled_explicitly() -> bool:
    # #1716: distinguish "knob set to <=0" (operator opted out) and "knob
    # unset" (fall back to the safe default in the process-mode child
    # watcher). Invalid values count as explicitly disabled — they already
    # disable in hard_stop_limit_gb() with a warning.
    raw = os.environ.get("FUSION_MLX_TRAIN_HARD_STOP_RSS_GB")
    if not raw:
        return False
    try:
        return float(raw) <= 0
    except ValueError:
        return True


def _current_rss_gb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (2**30)
    except Exception:
        logger.debug("RSS read unavailable — hard-stop check skipped (#1483)")
        return None


def check_rss_hard_stop(job_id: str) -> None:
    # #1483: sustained-RSS gate. Called from check_abort between train
    # iterations. Requires _RSS_STRIKES consecutive over-limit readings so a
    # transient spike (one big prefill on a co-resident engine) cannot kill
    # a healthy job; resets to zero the first time RSS drops back under.
    limit = hard_stop_limit_gb()
    if limit <= 0:
        with _lock:
            _rss_strikes.pop(job_id, None)
        return
    rss = _current_rss_gb()
    if rss is None:
        return
    if rss < limit:
        with _lock:
            _rss_strikes[job_id] = 0
        return
    with _lock:
        strikes = _rss_strikes.get(job_id, 0) + 1
        _rss_strikes[job_id] = strikes
    logger.warning(
        "training RSS %.1fGB over hard-stop limit %.1fGB (job %s, %d/%d "
        "consecutive, #1483)",
        rss,
        limit,
        job_id,
        strikes,
        _RSS_STRIKES,
    )
    if strikes >= _RSS_STRIKES:
        raise TrainingAbortedError(
            f"RSS hard stop (#1483): process RSS {rss:.1f}GB exceeded "
            f"FUSION_MLX_TRAIN_HARD_STOP_RSS_GB={limit:.1f}GB for "
            f"{strikes} consecutive checks — job aborted before host-level "
            f"damage. Partial adapter state (if saved) is resumable."
        )


# #1877: probe cadence for the in-iteration generation check — one cheap
# host-memory read every N sampled tokens (~1us each, negligible next to a
# decode step). Bounds the unmonitored window inside a rollout to 64 tokens
# instead of a whole group_size * max_completion_len generation block.
GENERATION_PROBE_EVERY_TOKENS = 64


def _auto_generation_floor_gb() -> float:
    # Auto floor: min(4GB, max(1GB, 30% of physical)) (#2071). Keeps the
    # host out of the swap-thrash regime the #1877 GRPO job drove it to
    # (0% free mid-iteration). On a workstation-class host the cap wins
    # and this is the unchanged 4GB; on a small CI runner (7GB) it scales
    # down to ~2.1GB so a tiny-model GRPO job is not structurally
    # inadmissible at the first train step. Never below 1GB — below that
    # the protection is gone.
    try:
        import psutil

        total = psutil.virtual_memory().total / (2**30)
        return min(4.0, max(1.0, 0.30 * total))
    except Exception:
        logger.debug("physical memory read unavailable — using 4GB floor (#1877)")
        return 4.0


def generation_free_floor_gb(configured_gb: float = 0.0) -> float:
    # #1877: host free-memory floor enforced DURING rollout generation, not
    # just between iterations. Resolution order: explicit per-job config
    # value > 0 wins; otherwise FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB
    # (explicit value overrides, explicit 0 opts out, invalid fails open
    # with a warning — a mis-typed knob must never kill every job);
    # otherwise the auto default above. Returns 0 = disabled.
    if configured_gb > 0:
        return configured_gb
    raw = os.environ.get("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB")
    if raw:
        try:
            val = float(raw)
        except ValueError:
            logger.warning(
                "Invalid FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB=%r — "
                "generation memory floor disabled (#1877)",
                raw,
            )
            return 0.0
        if val <= 0:
            return 0.0
        return val
    return _auto_generation_floor_gb()


def check_generation_memory(job_id: str, floor_gb: float = 0.0) -> None:
    # #1877: in-iteration pressure probe, called from inside the GRPO token
    # loop every GENERATION_PROBE_EVERY_TOKENS tokens. Raises
    # TrainingAbortedError when host free memory drops below the floor —
    # at that point the host is already at the edge of swap thrash, so a
    # single reading is acted on (no strike accumulation). Also runs
    # check_abort so a cancel/abort request lands mid-generation instead of
    # waiting for the next iteration boundary.
    check_abort(job_id)
    floor = generation_free_floor_gb(floor_gb)
    if floor <= 0:
        return
    try:
        import psutil

        free_gb = psutil.virtual_memory().available / (2**30)
    except Exception:
        logger.debug("host free-memory read unavailable — probe skipped (#1877)")
        return
    if free_gb >= floor:
        return
    logger.warning(
        "generation memory floor trip: host free %.2fGB < floor %.2fGB "
        "(job %s, #1877) — aborting before host-level damage",
        free_gb,
        floor,
        job_id,
    )
    raise TrainingAbortedError(
        f"Generation memory floor (#1877): host free memory {free_gb:.2f}GB "
        f"fell below the floor {floor:.2f}GB during rollout sampling — job "
        f"aborted before swap thrash. Partial adapter state (if saved) is "
        f"resumable. Tune GRPOConfig.generation_free_floor_gb or "
        f"FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB."
    )


def _active_label(job_id: str) -> str:
    with _lock:
        entry = _active.get(job_id)
        return entry["service"] if entry is not None else "?"
