# SPDX-License-Identifier: Apache-2.0
"""mem_quota: per-host rank counting and fraction halving (single-host
oversell guard, plan v4 M1)."""

from __future__ import annotations

import pytest

from fusion_mlx.tp.mem_quota import procs_on_host, recommended_mem_fraction


def test_procs_on_host():
    assert procs_on_host([], "localhost") == 1
    assert procs_on_host(["localhost", "localhost"], "localhost") == 2
    hosts = ["node0", "node1", "node0"]
    assert procs_on_host(hosts, "node0") == 2
    assert procs_on_host(hosts, "node1") == 1
    hosts = ["dahai@192.168.43.24", "dahai@192.168.43.10"]
    assert procs_on_host(hosts, "192.168.43.24") == 1
    # user@host / host:port forms normalize
    assert procs_on_host(["dahai@node0:2222", "node0"], "node0") == 2


def test_recommended_mem_fraction():
    assert recommended_mem_fraction(1) == 1.0
    assert recommended_mem_fraction(2) == 0.5
    assert recommended_mem_fraction(4) == 0.25
    # Floor: 8 packed ranks still get 0.25 minimum
    assert recommended_mem_fraction(8) == 0.25
    with pytest.raises(ValueError, match=">= 1"):
        recommended_mem_fraction(0)
