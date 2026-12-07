# SPDX-License-Identifier: Apache-2.0
# #1905: the stale-reschedule branch could spin forever on zero-output
# requests. Reproduced with concurrent dspark-routed requests: admission
# defers their prefill, the self-contained spec session only starts on the
# pure-decode path (single running request), so with several running the
# batch generator returns nothing every step and the branch rescheduled the
# same requests indefinitely (~3k steps/s observed on the rig).
#
# Fix under test:
# 1. a zero-output stale reschedule clears _spec_prefill_deferred so the
#    next admission runs the normal prefill path;
# 2. a per-request circuit breaker (config.max_stale_reschedules) fails the
#    request visibly with finish_reason="error" past the cap.
from unittest.mock import MagicMock

from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler import Scheduler, SchedulerConfig


def _make_scheduler(mock_model, mock_tokenizer, max_stale=8):
    config = SchedulerConfig(max_num_seqs=4, max_stale_reschedules=max_stale)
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


class TestStaleReschedBreaker1905:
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

    def test_circuit_breaker_fails_zero_output_request(
        self, mock_model, mock_tokenizer
    ):
        scheduler = _make_scheduler(mock_model, mock_tokenizer, max_stale=3)
        reqs = [
            _running_request("r1"),
            _running_request("r2"),
        ]
        for req in reqs:
            scheduler.running[req.request_id] = req
            scheduler.requests[req.request_id] = req

        def fake_schedule_waiting():
            scheduler.waiting.clear()
            for req in reqs:
                if req.request_id not in scheduler.requests:
                    continue
                req.status = RequestStatus.RUNNING
                scheduler.running[req.request_id] = req
            return [], []

        scheduler._schedule_waiting = fake_schedule_waiting

        failed = []
        for _ in range(10):
            out = scheduler.step()
            for ro in out.outputs:
                if getattr(ro, "finished", False):
                    failed.append(ro)
            if not scheduler.has_requests():
                break

        assert len(failed) == 2
        for ro in failed:
            assert ro.finish_reason == "error"
            assert "stale" in ro.error
        # has_requests() may stay True via deferred async cleanup for the
        # finished requests; the loop is bounded once running/waiting drain.
        assert not scheduler.running
        assert not scheduler.waiting

    def test_breaker_disabled_with_zero(self, mock_model, mock_tokenizer):
        scheduler = _make_scheduler(mock_model, mock_tokenizer, max_stale=0)
        reqs = [_running_request("r1"), _running_request("r2")]
        for req in reqs:
            scheduler.running[req.request_id] = req
            scheduler.requests[req.request_id] = req

        def fake_schedule_waiting():
            for req in reqs:
                req.status = RequestStatus.RUNNING
                scheduler.running[req.request_id] = req
            return [], []

        scheduler._schedule_waiting = fake_schedule_waiting

        for _ in range(12):
            scheduler.step()
        for req in reqs:
            assert not req.is_finished()
