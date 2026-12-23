# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

from fusion_mlx.config import SchedulerConfig
from fusion_mlx.request import RequestStatus
from fusion_mlx.scheduler.sched_step import _stale_reschedule_zero_output


def _make_self(max_attempts: int) -> SimpleNamespace:
    return SimpleNamespace(
        _stale_reschedule_counts={},
        config=SimpleNamespace(stale_reschedule_max_attempts=max_attempts),
        _step_counter=0,
        _prefix_cache_prepared=set(),
        finished_req_ids=set(),
        requests={},
        waiting=deque(),
    )


def _make_req(rid: str) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=rid,
        output_token_ids=[],
        output_text="",
        num_computed_tokens=0,
        prompt_cache=None,
        cached_tokens=0,
        remaining_tokens=[1, 2, 3],
        prompt_token_ids=[1, 2, 3],
        think_prefix_sent=False,
        status=RequestStatus.RUNNING,
        batch_uid="uid-1",
        max_tokens=16,
    )


def test_under_budget_reschedules_and_tracks_attempts() -> None:
    s = _make_self(max_attempts=3)
    req = _make_req("r1")
    s.requests["r1"] = req
    out = SimpleNamespace(outputs=[])
    for i in range(1, 3):
        _stale_reschedule_zero_output(s, "r1", req, out)
        assert s._stale_reschedule_counts["r1"] == i
        assert req.status == RequestStatus.WAITING
        assert req.batch_uid is None
        assert s.waiting[0] is req
        assert out.outputs[-1].finished is False
        assert out.outputs[-1].finish_reason is None
        assert "r1" not in s.finished_req_ids
        s.waiting.clear()
        out.outputs.clear()


def test_reschedule_resets_tagged_prefix_accounting() -> None:
    s = _make_self(max_attempts=3)
    req = _make_req("r1")
    req.prefix_id = "spec-hash"
    req.cached_prefix_tokens = 96
    s.requests["r1"] = req
    s._prefix_cache_prepared.add("r1")
    out = SimpleNamespace(outputs=[])

    _stale_reschedule_zero_output(s, "r1", req, out)
    assert req.cached_prefix_tokens == 0
    assert "r1" not in s._prefix_cache_prepared


def test_at_budget_fails_visibly_with_abort() -> None:
    s = _make_self(max_attempts=3)
    req = _make_req("r1")
    s.requests["r1"] = req
    out = SimpleNamespace(outputs=[])
    for _ in range(2):
        _stale_reschedule_zero_output(s, "r1", req, out)
        s.waiting.clear()
        out.outputs.clear()
    _stale_reschedule_zero_output(s, "r1", req, out)
    assert req.status == RequestStatus.FINISHED_ABORTED
    assert "r1" in s.finished_req_ids
    assert "r1" not in s.requests
    assert "r1" not in s._stale_reschedule_counts
    assert not s.waiting
    final = out.outputs[-1]
    assert final.finished is True
    assert final.finish_reason == "abort"
    assert final.output_token_ids == []
    assert final.output_text == ""


def test_zero_disables_breaker() -> None:
    s = _make_self(max_attempts=0)
    req = _make_req("r1")
    s.requests["r1"] = req
    out = SimpleNamespace(outputs=[])
    for _ in range(50):
        _stale_reschedule_zero_output(s, "r1", req, out)
        s.waiting.clear()
        out.outputs.clear()
    assert "r1" in s.requests
    assert "r1" not in s.finished_req_ids
    assert s._stale_reschedule_counts["r1"] == 50


def test_env_override_and_invalid(monkeypatch) -> None:
    monkeypatch.setenv("FUSION_MLX_STALE_RESCHEDULE_MAX_ATTEMPTS", "9")
    assert SchedulerConfig().stale_reschedule_max_attempts == 9
    monkeypatch.setenv("FUSION_MLX_STALE_RESCHEDULE_MAX_ATTEMPTS", "bogus")
    assert SchedulerConfig().stale_reschedule_max_attempts == 5
    monkeypatch.setenv("FUSION_MLX_STALE_RESCHEDULE_MAX_ATTEMPTS", "0")
    assert SchedulerConfig().stale_reschedule_max_attempts == 0
    monkeypatch.delenv("FUSION_MLX_STALE_RESCHEDULE_MAX_ATTEMPTS")
    assert SchedulerConfig().stale_reschedule_max_attempts == 5


def test_explicit_constructor_value_wins_over_env(monkeypatch) -> None:
    monkeypatch.setenv("FUSION_MLX_STALE_RESCHEDULE_MAX_ATTEMPTS", "9")
    assert (
        SchedulerConfig(stale_reschedule_max_attempts=2).stale_reschedule_max_attempts
        == 2
    )
