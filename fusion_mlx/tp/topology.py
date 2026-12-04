# SPDX-License-Identifier: Apache-2.0
"""TP topology resolution over the mx.distributed world group.

v2 (post expert review): subgroup discipline for Group.split — jaccl binds
Queue Pairs per physical link and a size-1 subgroup init is a known weak
spot, so split() is only called when 1 < size < world. size == 1 returns a
local no-op placeholder; size == world reuses the world group with zero
extra RDMA context.

M1 scope: TP spans the entire launched world (mlx.launch -n 2). The full
3-D (DP x PP x TP) orthogonal split is deferred, but make_tp_group already
encodes the discipline so M2 extension changes no call sites.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


class _LocalSingletonGroup:
    # Avoids calling split() for a size-1 subgroup (jaccl RDMA null-context
    # risk). Duck-types the two Group members the TP code uses.
    def rank(self) -> int:
        return 0

    def size(self) -> int:
        return 1

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return "_LocalSingletonGroup()"


class TPContext:
    # Rank bookkeeping for one process's place in the TP group. The group
    # object itself is opaque (mlx Group or the singleton placeholder).
    def __init__(self, rank: int, size: int, group):
        self.rank = rank
        self.size = size
        self.group = group

    def is_primary(self) -> bool:
        return self.rank == 0

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"TPContext(rank={self.rank}, size={self.size})"


def make_tp_group(world, tp_size: int):
    # Subgroup discipline: only call world.split when strictly necessary.
    if tp_size == 1:
        return _LocalSingletonGroup()
    if tp_size == world.size():
        return world
    return world.split(color=0, key=world.rank() % max(tp_size, 1))


def resolve_tp_context(requested_tp_size: int | None = None) -> TPContext:
    # Resolve the TP context from the launched world. mlx.launch sets the
    # distributed env (RANK/WORLD_SIZE/MASTER_ADDR...) that mx.distributed.init
    # consumes; without a launch the world is 1x1 on rank 0.
    import mlx.core as mx

    if not mx.distributed.is_available():
        logger.info("tp: mx.distributed unavailable, tp_size=1 fallback")
        return TPContext(rank=0, size=1, group=_LocalSingletonGroup())

    world = mx.distributed.init()
    world_size = world.size()
    tp_size = requested_tp_size or int(
        os.environ.get("FUSION_TP_SIZE", 0) or world_size
    )
    if tp_size != world_size:
        # M1: TP == world. A partial-world split is milestone-2 work.
        raise ValueError(
            f"tp_size={tp_size} must equal world size {world_size} (M1 spans the whole launch)"
        )
    if world_size > 1:
        # Light barrier after jaccl init: first-communication state warmup.
        mx.eval(mx.distributed.all_sum(mx.zeros((1,), mx.int32), group=world))
    logger.info("tp: resolved rank=%d size=%d", world.rank(), world_size)
    return TPContext(
        rank=world.rank(), size=world_size, group=make_tp_group(world, tp_size)
    )
