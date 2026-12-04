# SPDX-License-Identifier: Apache-2.0
"""Single-host multi-rank memory quota.

Unified memory is shared by every rank on the box: TP=2 as two processes
each sized for the full model would oversell RAM and trigger swap/jetsam
(M1 trap, plan v4 §五). Each process must size its wired/pinned budget as
physical / procs_on_this_host (plus the OVER_SOFT one-chunk reserve handled
by the memory enforcer).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def procs_on_host(ranks_hosts: list[str], this_host: str) -> int:
    # ranks_hosts: one entry per rank, e.g. "localhost" / "node0" / IP.
    # Duplicates are legal (single host, N ranks) and are the whole point.
    # Empty list => single process.
    if not ranks_hosts:
        return 1
    mine = [h for h in ranks_hosts if _same_host(h, this_host)]
    return len(mine)


def _same_host(a: str, b: str) -> bool:
    return a.split("@")[-1].split(":")[0] == b.split("@")[-1].split(":")[0]


def recommended_mem_fraction(procs_on_this_host: int) -> float:
    # Floor 0.25: a rank still needs a usable fraction even if someone
    # packs 4+ ranks on one box; the enforcer's soft tiers do the rest.
    if procs_on_this_host < 1:
        raise ValueError(f"procs_on_this_host must be >= 1, got {procs_on_this_host}")
    frac = 1.0 / procs_on_this_host
    frac = max(frac, 0.25)
    if procs_on_this_host > 1:
        logger.info(
            "tp: %d ranks share this host -> mem fraction %.2f",
            procs_on_this_host,
            frac,
        )
    return frac
