# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest

from fusion_mlx.request import Request, SamplingParams
from fusion_mlx.scheduler import Scheduler, SchedulerConfig
from fusion_mlx.scheduler.spec_decode import DSparkSpecState, _emit_spec_tokens
from fusion_mlx.speculative.auto_router import METHOD_DSPARK


class _Generator:
    adaptive_depth = True
    draft = SimpleNamespace(config=SimpleNamespace(block_size=8))

    def __init__(self):
        self.cycle_accepts = []
        self.prefills = []
        self.closed = 0

    def stream_from_tokens(self, prompt, **kwargs):
        self.prefills.append(len(prompt))
        self.cycle_accepts.clear()
        try:
            for token in range(10, 30, 2):
                self.cycle_accepts.append(1)
                yield [token, token + 1]
        finally:
            self.closed += 1


@pytest.fixture
def rig(mock_model, mock_tokenizer):
    scheduler = Scheduler(mock_model, mock_tokenizer, SchedulerConfig(max_num_seqs=4))
    scheduler._decide_spec_method = Mock(return_value=METHOD_DSPARK)
    scheduler._get_detokenizer = Mock(return_value=None)
    scheduler._do_external_prefill = Mock(return_value=([], [5]))
    scheduler._admission_guard_should_shed = Mock(return_value=False)
    scheduler.batch_generator = SimpleNamespace(
        _generation_batch=SimpleNamespace(uids=[], tokens=[], _next_tokens=None),
        insert=Mock(side_effect=[[1], [2]]),
        remove=Mock(),
        _next=Mock(return_value=([], [])),
    )
    runtime = Mock()
    runtime.generator = _Generator()
    scheduler._inkling2_dspark_runtime = runtime
    return scheduler, runtime


def _queue(scheduler, rid, prompt_size=3, max_tokens=8):
    request = Request(rid, [5] * prompt_size, SamplingParams(max_tokens=max_tokens))
    request.prompt_token_ids = request.prompt
    request.num_prompt_tokens = prompt_size
    scheduler.requests[rid] = request
    scheduler.waiting.append(request)
    return request


@pytest.mark.parametrize("uids", [[], [7]])
def test_selfcontained_tokens_do_not_change_unowned_batch(rig, uids):
    scheduler, _ = rig
    req = _queue(scheduler, "solo", max_tokens=2)
    scheduler._schedule_waiting()
    gen = scheduler.batch_generator._generation_batch
    gen.uids = uids
    gen.tokens = [[5]] if uids else []
    prior_tokens = gen.tokens[:]
    prior_next = gen._next_tokens = object()

    outputs = _emit_spec_tokens(scheduler, req.request_id, [10, 11])

    assert [t for output in outputs for t in output.new_token_ids] == [10, 11]
    assert outputs[-1].finished
    assert gen._next_tokens is prior_next
    assert gen.tokens == prior_tokens


def test_second_session_does_not_prime_against_old_cycles(rig):
    scheduler, runtime = rig
    _queue(scheduler, "first")
    assert scheduler.step().outputs[0].new_token_ids == [10, 11]
    assert scheduler.step().finished_request_ids == {"first"}
    assert len(runtime.generator.cycle_accepts) > 1
    _queue(scheduler, "second")

    output = scheduler.step()

    assert output.outputs[0].new_token_ids == [10, 11]
    assert not output.outputs[0].finished
    assert runtime.generator.cycle_accepts == [1]
    assert runtime.generator.prefills == [3, 3]


@pytest.mark.parametrize("prompt_size,async_cleanup", [(4097, False), (3, True)])
def test_singleton_prefills_once_including_full_step(rig, prompt_size, async_cleanup):
    scheduler, runtime = rig
    if async_cleanup:
        future = Future()
        scheduler._pending_async_removes.append((7, "previous", future))
        scheduler.batch_generator._generation_batch.uids = [7]
    req = _queue(scheduler, "solo", prompt_size)

    first = scheduler.step()
    last = scheduler.step()

    assert first.outputs[0].new_token_ids == [10, 11]
    assert last.finished_request_ids == {req.request_id}
    assert runtime.generator.prefills == [prompt_size]
    assert not scheduler.waiting and not scheduler.running
    assert not scheduler._prefill_states
    scheduler._do_external_prefill.assert_not_called()
    scheduler.batch_generator.insert.assert_not_called()
    scheduler.batch_generator._next.assert_not_called()
    if async_cleanup:
        assert not future.done()
        assert len(scheduler._pending_async_removes) == 1


def test_queued_together_keep_batch_prefill_and_decode(rig):
    scheduler, runtime = rig
    first = _queue(scheduler, "first")
    last = _queue(scheduler, "last")

    scheduled, errors = scheduler._schedule_waiting()

    assert scheduled == [first, last]
    assert errors == []
    assert scheduler._do_external_prefill.call_count == 2
    assert scheduler.batch_generator.insert.call_count == 2
    assert all(req._spec_prefill_deferred is False for req in scheduled)
    scheduler._do_abort_request(first.request_id)
    scheduler.batch_generator._next = Mock(return_value=([], []))
    scheduler.step()
    scheduler.batch_generator._next.assert_called_once()
    assert runtime.generator.prefills == []


def test_late_arrival_admitted_beside_live_session(rig):
    # P2 mixed mode (#1926): the late request is admitted to the batch
    # path immediately instead of parking in waiting behind the live
    # self-contained session, and the session keeps producing tokens.
    scheduler, runtime = rig
    _queue(scheduler, "solo")
    assert scheduler.step().outputs[0].new_token_ids == [10, 11]
    _queue(scheduler, "late")

    output = scheduler.step()

    assert not scheduler.waiting
    assert "late" in scheduler.running
    assert scheduler.running["late"]._spec_prefill_deferred is False
    finished = [o for o in output.outputs if o.request_id == "solo" and o.finished]
    assert finished and finished[0].finish_reason == "length"
    assert runtime.generator.prefills == [3]


def test_dead_session_releases_admission_slot(rig):
    scheduler, runtime = rig
    runtime.generator.stream_from_tokens = Mock(return_value=iter(()))
    _queue(scheduler, "dead")

    output = scheduler.step()

    assert output.has_work
    assert output.finished_request_ids == {"dead"}
    assert output.outputs[0].finish_reason == "error"
    assert not scheduler.running and not scheduler.requests


def test_unload_closes_sessions_and_releases_runtime(rig):
    scheduler, runtime = rig
    state = DSparkSpecState(runtime)
    scheduler._inkling2_dspark_state = state
    # A session without a request-table entry must also be closed on unload.
    session = Mock()
    state.set_session("orphan", session)
    scheduler.deep_reset()

    session.close.assert_called_once()
    assert scheduler._inkling2_dspark_state is None
    assert scheduler._inkling2_dspark_runtime is None
    assert state.get_session("orphan") is None


def test_unload_drops_last_runtime_reference(rig):
    scheduler, _ = rig
    # Use a separate runtime: the fixture tuple still owns its original one.
    scheduler._inkling2_dspark_runtime = Mock()
    scheduler._inkling2_dspark_state = DSparkSpecState(
        scheduler._inkling2_dspark_runtime
    )
    runtime_ref = ref(scheduler._inkling2_dspark_runtime)

    scheduler.deep_reset()

    assert runtime_ref() is None


def test_abort_releases_inkling2_session(rig):
    scheduler, runtime = rig
    req = _queue(scheduler, "cancelled")
    scheduler.step()
    assert scheduler._do_abort_request(req.request_id)
    assert runtime.generator.closed == 1
    assert scheduler._inkling2_dspark_runtime is runtime
