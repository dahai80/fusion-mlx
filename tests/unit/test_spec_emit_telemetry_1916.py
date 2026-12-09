# SPDX-License-Identifier: Apache-2.0
# Tests for the #1916 telemetry regression: spec-decode emission bypasses
# _process_batch_responses, so first-token/TTFT tracking, the "completed"
# summary line and the #1898 usage audit must be applied by the emit hook
# (_finalize_spec_outputs) instead.
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fusion_mlx.request import Request, SamplingParams
from fusion_mlx.scheduler import Scheduler, SchedulerConfig
from fusion_mlx.scheduler.spec_decode import _emit_spec_tokens


def _make_scheduler(mock_model, mock_tokenizer):
    scheduler = Scheduler(
        model=mock_model, tokenizer=mock_tokenizer, config=SchedulerConfig()
    )
    return scheduler


def _req(rid="r1"):
    req = Request(
        request_id=rid,
        prompt="Hello world",
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.prompt_token_ids = [1, 2, 3]
    req.num_prompt_tokens = 3
    req.remaining_tokens = []
    req.arrival_time = 100.0
    req.generation_started_at = 105.0
    return req


def test_finalize_sets_first_token_and_ttft(mock_model, mock_tokenizer):
    scheduler = _make_scheduler(mock_model, mock_tokenizer)
    req = _req()
    req.output_token_ids = [1, 2, 3, 4]
    out_mid = SimpleNamespace(
        finished=False, time_to_first_token=None, completion_tokens=3
    )
    out_fin = SimpleNamespace(
        finished=True,
        time_to_first_token=None,
        completion_tokens=4,
        prompt_tokens=3,
        cached_tokens=0,
        finish_reason="stop",
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "fusion_mlx.scheduler.sched_response.time",
            SimpleNamespace(monotonic=lambda: 189.0),
        )
        scheduler._finalize_spec_outputs(req, [out_mid, out_fin])

    assert req.first_token_at == 189.0
    assert out_mid.time_to_first_token == 84.0
    assert out_fin.time_to_first_token == 84.0


def test_finalize_logs_completed_summary_and_usage_audit(
    mock_model, mock_tokenizer, caplog
):
    scheduler = _make_scheduler(mock_model, mock_tokenizer)
    req = _req()
    req.output_token_ids = [1, 2, 3, 4]
    out_fin = SimpleNamespace(
        finished=True,
        time_to_first_token=None,
        completion_tokens=4,
        prompt_tokens=3,
        cached_tokens=0,
        finish_reason="stop",
    )
    audit = MagicMock()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "fusion_mlx.scheduler.sched_response.time",
            SimpleNamespace(monotonic=lambda: 189.0),
        )
        mp.setattr("fusion_mlx.usage_audit.audit_from_completion_summary", audit)
        with caplog.at_level(
            logging.INFO, logger="fusion_mlx.scheduler.sched_response"
        ):
            scheduler._finalize_spec_outputs(req, [out_fin])

    assert any("completed" in r.getMessage() for r in caplog.records)
    audit.assert_called_once()


def test_emit_hook_applies_telemetry(mock_model, mock_tokenizer, caplog):
    scheduler = _make_scheduler(mock_model, mock_tokenizer)
    scheduler.batch_generator = SimpleNamespace(
        _generation_batch=SimpleNamespace(uids=[], tokens=[], _next_tokens=None)
    )
    req = _req()
    req.batch_uid = 7
    req.sampling_params.max_tokens = 2
    scheduler.running[req.request_id] = req
    scheduler.requests[req.request_id] = req

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "fusion_mlx.scheduler.sched_response.time",
            SimpleNamespace(monotonic=lambda: 189.0),
        )
        with caplog.at_level(
            logging.INFO, logger="fusion_mlx.scheduler.sched_response"
        ):
            outputs = _emit_spec_tokens(scheduler, req.request_id, [10, 11])

    assert outputs[-1].finished
    assert req.first_token_at == 189.0
    assert outputs[-1].time_to_first_token == 84.0
    assert any("completed" in r.getMessage() for r in caplog.records)
