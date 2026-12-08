# SPDX-License-Identifier: Apache-2.0
# #1265 follow-up: ttft was reported from generation_started_at, but every
# assignment of that timestamp sat AFTER prefill (at batch insert), so the
# completion log hid the whole admission-to-insert window — a 28s prefill
# showed as ttft=0.11s with prompt_eval=0.0ms/token. Fix: admission stamps
# generation_started_at when the request leaves the waiting queue
# (first-touch), and the insert-time sites only fill it in when unset.
from unittest.mock import MagicMock

from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler import Scheduler, SchedulerConfig


def _make_scheduler(mock_model, mock_tokenizer):
    config = SchedulerConfig(max_num_seqs=4)
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
    bg = MagicMock()
    bg.next.return_value = []
    scheduler.batch_generator = bg
    return scheduler


def _waiting_request(rid, deferred):
    req = Request(
        request_id=rid,
        prompt="Hello world",
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.prompt_token_ids = [1, 2, 3]
    req.num_prompt_tokens = 3
    req.remaining_tokens = []
    req.status = RequestStatus.WAITING
    req._spec_prefill_deferred = deferred
    return req


class TestTtftGenStartBaseline:
    def test_first_touch_not_clobbered_at_admission(self, mock_model, mock_tokenizer):
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        req = _waiting_request("r1", deferred=True)
        req.generation_started_at = 123.0
        scheduler.waiting.append(req)
        scheduler.requests[req.request_id] = req

        scheduler._schedule_waiting()

        assert req.status == RequestStatus.RUNNING
        # Admission must keep the earliest timestamp; the deferred branch
        # used to overwrite it with the post-pop time, hiding the queue and
        # prefill window from ttft.
        assert req.generation_started_at == 123.0

    def test_gen_start_set_when_leaving_waiting(self, mock_model, mock_tokenizer):
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        req = _waiting_request("r2", deferred=True)
        assert req.generation_started_at is None
        scheduler.waiting.append(req)
        scheduler.requests[req.request_id] = req

        scheduler._schedule_waiting()

        assert req.status == RequestStatus.RUNNING
        assert req.generation_started_at is not None
