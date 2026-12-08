# SPDX-License-Identifier: Apache-2.0
# P2 mixed mode: a live self-contained DSpark session must coexist with
# batch rows instead of blocking admission (#1926). Before this change
# _schedule_waiting returned early while a deferred session was the sole
# running request, so concurrent arrivals serialized behind the session,
# and the step loop had no way to drive session cycles once running > 1.
from unittest.mock import MagicMock

from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler import Scheduler, SchedulerConfig


def _make_scheduler(mock_model, mock_tokenizer):
    config = SchedulerConfig(max_num_seqs=4)
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
    bg = MagicMock()
    bg._prompt_batch = None
    bg._unprocessed_sequences = None
    bg._next.return_value = ([], [])
    bg.next_generated.return_value = []
    bg.next.return_value = []
    scheduler.batch_generator = bg
    return scheduler


def _req(rid, deferred=False, status=RequestStatus.RUNNING):
    req = Request(
        request_id=rid,
        prompt="Hello world",
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.prompt_token_ids = [1, 2, 3]
    req.num_prompt_tokens = 3
    req.remaining_tokens = []
    req.status = status
    req._spec_prefill_deferred = deferred
    return req


class TestSessionBatchCoexist:
    def test_mixed_step_drives_session_cycle(self, mock_model, mock_tokenizer):
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        session = _req("s1", deferred=True)
        batch = _req("b1")
        for req in (session, batch):
            scheduler.running[req.request_id] = req
            scheduler.requests[req.request_id] = req
        driven = []
        scheduler._selfcontained_spec_step = lambda out, req: (
            driven.append(req.request_id) or [object()]
        )

        scheduler.step()

        assert driven == ["s1"]
        assert "s1" in scheduler.running

    def test_bg_empty_response_spares_deferred_session(
        self, mock_model, mock_tokenizer
    ):
        # bg returns nothing (batch row between tokens): the stale branch
        # must not pop the session request — it is driven by its own
        # session cycle, not by the batch generator.
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        session = _req("s1", deferred=True)
        batch = _req("b1")
        for req in (session, batch):
            scheduler.running[req.request_id] = req
            scheduler.requests[req.request_id] = req
        scheduler._selfcontained_spec_step = MagicMock(return_value=[object()])

        scheduler.step()

        assert "s1" in scheduler.running
        assert scheduler.running["s1"]._spec_prefill_deferred is True
        assert "b1" not in scheduler.running

    def test_admission_admits_batch_request_while_session_live(
        self, mock_model, mock_tokenizer
    ):
        # No early return: a waiting request is admitted to the batch path
        # while a deferred session is the sole running request.
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        session = _req("s1", deferred=True)
        scheduler.running["s1"] = session
        scheduler.requests["s1"] = session
        waiting_req = _req("w1", status=RequestStatus.WAITING)
        waiting_req._spec_prefill_deferred = None
        scheduler.waiting.append(waiting_req)
        scheduler.requests["w1"] = waiting_req
        scheduler._selfcontained_spec_step = MagicMock(return_value=[object()])

        scheduler.step()

        assert "s1" in scheduler.running
        assert waiting_req not in scheduler.waiting
        assert waiting_req._spec_prefill_deferred is False

    def test_mixed_step_fails_dead_session_visibly(self, mock_model, mock_tokenizer):
        scheduler = _make_scheduler(mock_model, mock_tokenizer)
        session = _req("s1", deferred=True)
        batch = _req("b1")
        for req in (session, batch):
            scheduler.running[req.request_id] = req
            scheduler.requests[req.request_id] = req
        scheduler._selfcontained_spec_step = MagicMock(return_value=[])

        output = scheduler.step()

        assert "s1" not in scheduler.running
        errors = [
            o
            for o in output.outputs
            if o.finished and o.finish_reason == "error" and o.request_id == "s1"
        ]
        assert errors
