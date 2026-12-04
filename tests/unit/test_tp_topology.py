# SPDX-License-Identifier: Apache-2.0
"""TPContext + subgroup discipline: world-1 fallback (CI default),
tp_size != world rejection, and make_tp_group split avoidance rules.
Real multi-rank behavior is gated behind FUSION_TP_REAL_DIST.
"""

from __future__ import annotations

import pytest

mlx = pytest.importorskip("mlx.core")

from fusion_mlx.tp.topology import (
    TPContext,
    _LocalSingletonGroup,
    make_tp_group,
    resolve_tp_context,
)


def test_world1_fallback():
    # No launch on CI: mx.distributed world is 1x1 (or unavailable) —
    # resolve must yield tp_size=1 either way.
    ctx = resolve_tp_context()
    assert ctx.size == 1
    assert ctx.rank == 0
    assert ctx.is_primary()


def test_tp_size_mismatch_rejected():
    if resolve_tp_context().size != 1:
        pytest.skip("needs a 1x1 world")
    with pytest.raises(ValueError, match="must equal world size"):
        resolve_tp_context(requested_tp_size=2)


def test_context_helpers():
    ctx = TPContext(rank=1, size=2, group=object())
    assert not ctx.is_primary()
    assert "rank=1" in repr(ctx)


def test_singleton_group_placeholder():
    g = _LocalSingletonGroup()
    assert g.rank() == 0 and g.size() == 1


def test_make_tp_group_discipline():
    # size==1 -> singleton placeholder (no split call, jaccl-safe).
    assert isinstance(make_tp_group(_FakeWorld(4), 1), _LocalSingletonGroup)
    # size==world -> reuse world group, zero extra RDMA context.
    world = _FakeWorld(2)
    assert make_tp_group(world, 2) is world
    # strictly between -> split called exactly once.
    world3 = _FakeWorld(6)
    grp = make_tp_group(world3, 3)
    assert grp == "split" and world3.split_calls == 1


class _FakeWorld:
    def __init__(self, size):
        self.size_val = size
        self.split_calls = 0

    def rank(self):
        return 0

    def size(self):
        return self.size_val

    def split(self, color=0, key=0):
        self.split_calls += 1
        return "split"
