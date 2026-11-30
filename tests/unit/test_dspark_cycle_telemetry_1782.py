# SPDX-License-Identifier: Apache-2.0
# Gate-3 telemetry tests (#1782): per-step accept histogram + per-request
# spec-token accounting on the self-contained DSpark spec path.

import logging

import pytest

from fusion_mlx.scheduler.spec_decode import DSparkSpecState


class _FakeRuntime:
    pass


def test_record_result_accumulates_per_step_and_histogram():
    state = DSparkSpecState(_FakeRuntime())
    state.set_session("req-1", object())
    state.record_result("req-1", 7, 7)
    state.record_result("req-1", 5, 7)
    state.record_result("req-1", 7, 7)
    stats = state.get_stats()
    assert stats["spec_steps"] == 3
    assert stats["draft_proposed"] == 21
    assert stats["draft_accepted"] == 19
    assert stats["spec_tokens"] == 19
    assert stats["accept_histogram"] == {7: 2, 5: 1}
    assert abs(stats["acceptance_rate"] - 19 / 21) < 1e-9


def test_session_summary_logged_on_close(caplog):
    state = DSparkSpecState(_FakeRuntime())
    state.set_session("req-abcdef12", object())
    state.record_result("req-abcdef12", 7, 7)
    state.record_result("req-abcdef12", 6, 7)
    with caplog.at_level(logging.INFO, logger="fusion_mlx.scheduler.spec_decode"):
        state.remove_session("req-abcdef12")
    summaries = [r for r in caplog.records if "spec_session_summary" in r.getMessage()]
    assert len(summaries) == 1
    msg = summaries[0].getMessage()
    assert "cycles=2" in msg
    assert "accepted=13" in msg
    assert "proposed=14" in msg


def test_close_without_cycles_emits_no_summary(caplog):
    state = DSparkSpecState(_FakeRuntime())
    state.set_session("req-1", object())
    with caplog.at_level(logging.INFO, logger="fusion_mlx.scheduler.spec_decode"):
        state.remove_session("req-1")
    assert not [r for r in caplog.records if "spec_session_summary" in r.getMessage()]


def test_unknown_request_record_keeps_global_counters():
    state = DSparkSpecState(_FakeRuntime())
    state.record_result("no-session", 3, 8)
    stats = state.get_stats()
    assert stats["spec_steps"] == 1
    assert stats["spec_tokens"] == 3
    assert stats["accept_histogram"] == {3: 1}


def test_evicted_session_summary_not_double_counted():
    state = DSparkSpecState(_FakeRuntime())
    state.set_session("req-1", object())
    state.record_result("req-1", 7, 7)
    state.set_session("req-1", object())  # eviction path closes the old one
    assert (
        "req-1" not in state._session_stats
        or state._session_stats["req-1"]["cycles"] == 0
    )


@pytest.mark.parametrize(
    "histogram,expected_series",
    [({7: 2, 5: 1}, {"5", "7"}), ({}, set())],
)
def test_metrics_render_histogram_labels(histogram, expected_series):
    import fusion_mlx.routes_internal.metrics as metrics_mod

    state = DSparkSpecState(_FakeRuntime())
    state.total_spec_steps = 3
    state.total_draft_proposed = 21
    state.total_draft_accepted = 19
    state.total_spec_tokens = 19
    state.accept_histogram = dict(histogram)

    class _Entry:
        class engine:
            class engine:
                scheduler = None

    entry = _Entry()
    entry.engine.engine.scheduler = type("_S", (), {})()
    entry.engine.engine.scheduler._dspark_spec_state = state

    class _Pool:
        _entries = {"m": entry}

    class _FakeServerState(dict):
        pass

    server_state = _FakeServerState(engine_pool=_Pool())

    import importlib
    from unittest.mock import patch

    server_mod = importlib.import_module("fusion_mlx.server")
    with (
        patch.object(server_mod, "_server_state", server_state),
        patch.object(metrics_mod, "_fmt_metric", side_effect=metrics_mod._fmt_metric),
    ):
        lines = metrics_mod._render_spec_decode_metrics()
    hist_lines = [
        ln
        for ln in lines
        if "fusion_mlx_spec_decode_step_histogram" in ln
        and 'strategy="dspark_serve"' in ln
    ]
    labels = {
        part.split('"')[1]
        for ln in hist_lines
        for part in ln.split("{")[1].split(",")
        if "accepted=" in part
    }
    assert labels == expected_series
    assert any("fusion_mlx_spec_decode_cycles_total" in ln for ln in lines)
