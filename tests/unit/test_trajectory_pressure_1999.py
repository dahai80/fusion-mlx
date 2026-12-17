# SPDX-License-Identifier: Apache-2.0
"""Trajectory-aware KV pressure signal (issue #1999, serving slice 1).

Per-session trajectory accounting so long-horizon agent sessions are
visible to pressure accounting: trajectory output tokens, tool-turn
share, and per-session peaks, surfaced the way the #1911 lease plane
surfaces training jobs.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class TestRegistry:
    def test_record_accumulates_per_session(self):
        from fusion_mlx.service.trajectory_pressure import TrajectoryPressureRegistry

        reg = TrajectoryPressureRegistry()
        reg.record("sess-a", prompt_tokens=100, completion_tokens=500, tool_turn=False)
        reg.record("sess-a", prompt_tokens=200, completion_tokens=300, tool_turn=True)
        reg.record("sess-b", prompt_tokens=50, completion_tokens=120, tool_turn=True)
        snap = reg.snapshot()
        assert snap["sessions"] == 2
        assert snap["output_tokens_total"] == 500 + 300 + 120
        assert snap["tool_turn_tokens_total"] == 300 + 120
        assert snap["tool_turns_total"] == 2
        by = {s["session_key"]: s for s in snap["top_sessions"]}
        assert by["sess-a"]["turns"] == 2
        assert by["sess-a"]["output_tokens"] == 800

    def test_empty_snapshot_is_zeroed(self):
        from fusion_mlx.service.trajectory_pressure import TrajectoryPressureRegistry

        snap = TrajectoryPressureRegistry().snapshot()
        assert snap["sessions"] == 0
        assert snap["output_tokens_total"] == 0
        assert snap["tool_turn_tokens_total"] == 0
        assert snap["tool_share"] == 0.0
        assert snap["top_sessions"] == []

    def test_tool_share_fraction(self):
        from fusion_mlx.service.trajectory_pressure import TrajectoryPressureRegistry

        reg = TrajectoryPressureRegistry()
        reg.record("a", prompt_tokens=0, completion_tokens=100, tool_turn=False)
        reg.record("a", prompt_tokens=0, completion_tokens=300, tool_turn=True)
        snap = reg.snapshot()
        assert abs(snap["tool_share"] - 0.75) < 1e-9

    def test_top_sessions_bounded_and_sorted(self):
        from fusion_mlx.service.trajectory_pressure import (
            TRAJECTORY_TOP_SESSIONS,
            TrajectoryPressureRegistry,
        )

        reg = TrajectoryPressureRegistry()
        for i in range(TRAJECTORY_TOP_SESSIONS + 5):
            reg.record(
                f"s{i}", prompt_tokens=0, completion_tokens=10 + i, tool_turn=False
            )
        snap = reg.snapshot()
        assert len(snap["top_sessions"]) == TRAJECTORY_TOP_SESSIONS
        outs = [s["output_tokens"] for s in snap["top_sessions"]]
        assert outs == sorted(outs, reverse=True)

    def test_ttl_prune_drops_stale_sessions(self, monkeypatch):
        from fusion_mlx.service import trajectory_pressure as tp

        reg = tp.TrajectoryPressureRegistry(ttl_seconds=60)
        reg.record("old", prompt_tokens=0, completion_tokens=10, tool_turn=False)
        # Age the session past the TTL by rewinding its last_active stamp.
        with reg._lock:
            for st in reg._sessions.values():
                st.last_active -= 120
        reg.record("new", prompt_tokens=0, completion_tokens=10, tool_turn=False)
        snap = reg.snapshot()
        keys = {s["session_key"] for s in snap["top_sessions"]}
        assert keys == {"new"}

    def test_module_level_helper_uses_global_registry(self):
        from fusion_mlx.service import trajectory_pressure as tp

        tp.REGISTRY.reset()
        tp.record_trajectory_turn(
            session_key="g1", prompt_tokens=5, completion_tokens=7, tool_turn=True
        )
        snap = tp.REGISTRY.snapshot()
        assert snap["sessions"] == 1
        assert snap["tool_turns_total"] == 1

    def test_blank_session_key_ignored(self):
        from fusion_mlx.service.trajectory_pressure import TrajectoryPressureRegistry

        reg = TrajectoryPressureRegistry()
        reg.record(None, prompt_tokens=1, completion_tokens=1, tool_turn=False)
        reg.record("", prompt_tokens=1, completion_tokens=1, tool_turn=False)
        assert reg.snapshot()["sessions"] == 0


class TestMetricsRendering:
    def _render(self) -> str:
        from tests.unit.test_prometheus_metric_expansion import _render

        return _render()

    def test_gauges_render_zero_without_sessions(self):
        from fusion_mlx.service import trajectory_pressure as tp

        tp.REGISTRY.reset()
        body = self._render()
        assert "# TYPE fusion_mlx_agent_trajectory_sessions gauge" in body
        assert "fusion_mlx_agent_trajectory_sessions 0" in body
        assert "fusion_mlx_agent_trajectory_output_tokens_total 0" in body
        assert "fusion_mlx_agent_trajectory_tool_tokens_total 0" in body

    def test_gauges_render_registry_values(self):
        from fusion_mlx.service import trajectory_pressure as tp

        original = tp.REGISTRY
        tp.REGISTRY = tp.TrajectoryPressureRegistry()
        try:
            tp.REGISTRY.record(
                "s1", prompt_tokens=10, completion_tokens=400, tool_turn=True
            )
            body = self._render()
        finally:
            tp.REGISTRY = original
        assert "fusion_mlx_agent_trajectory_sessions 1" in body
        assert "fusion_mlx_agent_trajectory_output_tokens_total 400" in body
        assert "fusion_mlx_agent_trajectory_tool_tokens_total 400" in body
