# SPDX-License-Identifier: Apache-2.0
# Opt-in token-trajectory harvest for drafter co-train (M-S1 dataflow,
# step 1 of 4: harvest -> trajectories -> hard-example weighting ->
# bucketed packing). Disabled unless FUSION_MLX_SPEC_HARVEST_PATH points
# at a directory. Trajectory content stays on this machine by design —
# same local-first retention contract as the warm list.
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_HARVEST_PATH_ENV = "FUSION_MLX_SPEC_HARVEST_PATH"
_FILE_NAME = "trajectories.jsonl"
_MAX_RECORD_BYTES = 8 * 1024 * 1024
_write_lock = threading.Lock()


def harvest_dir() -> Path | None:
    raw = os.environ.get(_HARVEST_PATH_ENV, "").strip()
    if not raw:
        return None
    return Path(raw)


def build_harvest_record(
    prompt_ids: list[int],
    output_ids: list[int],
    cycles: list[dict],
) -> dict:
    """Pure record builder: one JSONL row per completed stream.

    cycles entries carry proposed token ids, accepted count and whether
    the proposal came from the context copier (not the markov drafter) —
    co-train weights drafter cycles; copier cycles are telemetry only.
    """
    draught_cycles = [c for c in cycles if not c.get("copied")]
    proposed_total = sum(len(c["proposed"]) for c in draught_cycles)
    accepted_total = sum(c["accepted"] for c in draught_cycles)
    return {
        "ts": time.time(),
        "prompt_ids": prompt_ids,
        "output_ids": output_ids,
        "n_cycles": len(cycles),
        "drafter_cycles": len(draught_cycles),
        "proposed_total": proposed_total,
        "accepted_total": accepted_total,
        "cycles": cycles,
    }


def append_harvest_record(record: dict) -> bool:
    """Append one record to <dir>/trajectories.jsonl. Non-fatal on any
    failure: harvesting must never break serving."""
    directory = harvest_dir()
    if directory is None:
        return False
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / _FILE_NAME
        line = json.dumps(record, separators=(",", ":"))
        if len(line) > _MAX_RECORD_BYTES:
            logger.debug("spec harvest record too large (%d bytes), dropped", len(line))
            return False
        with _write_lock:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return True
    except Exception:
        logger.debug("spec harvest append failed", exc_info=True)
        return False
