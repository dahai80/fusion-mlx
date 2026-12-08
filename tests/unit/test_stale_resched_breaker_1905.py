# SPDX-License-Identifier: Apache-2.0
# #1905: concurrent dspark-routed requests were admitted with deferred
# prefill (no scheduler KV, no batch-generator row), but the self-contained
# spec session only starts on the pure-decode path (exactly one running
# request) — with several running, every step returned an empty batch
# response and the stale branch rescheduled the same requests indefinitely.
# The breaker itself is covered by test_stale_reschedule_breaker_1905.py
# (#1907); these tests cover the recovery layers on top of it:
# 1. a zero-output stale reschedule clears _spec_prefill_deferred so the
#    next admission runs the normal prefill path instead of deferring again;
# 2. admission defers dspark prefill only when nothing else is in flight.
from unittest.mock import MagicMock

from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler import Scheduler, SchedulerConfig


def _make_scheduler(mock_model, mock_tokenizer, max_attempts=0):
    config = SchedulerConfig(max_num_seqs=4, stale_reschedule_max_attempts=max_attempts)
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
    bg = MagicMock()
    bg.next.return_value = []
    scheduler.batch_generator = bg
    return scheduler


def _running_request(rid, deferred=False):
    req = Request(
        request_id=rid,
        prompt="Hello world",
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.prompt_token_ids = [1, 2, 3]
    req.num_prompt_tokens = 3
    req.remaining_tokens = []
    req.status = RequestStatus.RUNNING
    req._spec_prefill_deferred = deferred
    return req


class TestStaleReschedRecovery1905:
    def test_stale_reschedule_clears_dspark_deferral(self, mock_model, mock_tokenizer):
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        reqs = [
            _running_request("r1", deferred=True),
            _running_request("r2", deferred=True),
        ]
        for req in reqs:
            scheduler.running[req.request_id] = req
            scheduler.requests[req.request_id] = req

        scheduler.step()

        assert scheduler.get_num_running() == 0
        for req in reqs:
            assert req._spec_prefill_deferred is False
            assert req.status == RequestStatus.WAITING

    def test_admission_defers_only_when_idle(self, mock_model, mock_tokenizer):
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        req = _waiting_request = Request(
            request_id="w1",
            prompt="Hello world",
            sampling_params=SamplingParams(max_tokens=8),
        )
        req.prompt_token_ids = [1, 2, 3]
        req.num_prompt_tokens = 3
        req.remaining_tokens = []
        req.status = RequestStatus.WAITING
        req._spec_prefill_deferred = None
        req._active_spec_method = "dspark"
        scheduler.waiting.append(req)
        scheduler.requests[req.request_id] = req

        # Running request in flight: admission must NOT defer — the
        # self-contained spec session never starts while running > 1.
        other = _running_request("r0")
        scheduler.running[other.request_id] = other
        scheduler.requests[other.request_id] = other

        scheduler.step()

        assert req._spec_prefill_deferred is False
