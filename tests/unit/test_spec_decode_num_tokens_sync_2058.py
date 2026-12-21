# SPDX-License-Identifier: Apache-2.0
# Issue #2058: spec-decode emission appends accepted tokens to gen.tokens[0]
# without advancing gen._num_tokens[0], so the batch generator's per-row
# length-cap check lags behind the request's real output count and the row
# keeps emitting past max_tokens (measured completion_tokens=129 against
# max_tokens=128). Mirrors the #1792 n-gram fix in ngram_spec.py.
from types import SimpleNamespace

from fusion_mlx.request import Request, SamplingParams
from fusion_mlx.scheduler import Scheduler, SchedulerConfig
from fusion_mlx.scheduler.spec_decode import _commit_gen_tokens, _emit_spec_tokens


def _make_scheduler(mock_model, mock_tokenizer):
    scheduler = Scheduler(
        model=mock_model, tokenizer=mock_tokenizer, config=SchedulerConfig()
    )
    return scheduler


def _req(rid="r1", max_tokens=8):
    req = Request(
        request_id=rid,
        prompt="Hello world",
        sampling_params=SamplingParams(max_tokens=max_tokens),
    )
    req.prompt_token_ids = [1, 2, 3]
    req.num_prompt_tokens = 3
    req.remaining_tokens = []
    req.arrival_time = 100.0
    req.generation_started_at = 105.0
    return req


def _attach_batch(scheduler, req):
    gen = SimpleNamespace(uids=[7], tokens=[[]], _num_tokens=[0], _next_tokens=None)
    scheduler.batch_generator = SimpleNamespace(_generation_batch=gen)
    req.batch_uid = 7
    scheduler.running[req.request_id] = req
    scheduler.requests[req.request_id] = req
    return gen


def test_emit_spec_tokens_advances_gen_num_tokens(mock_model, mock_tokenizer):
    scheduler = _make_scheduler(mock_model, mock_tokenizer)
    req = _req(max_tokens=8)
    gen = _attach_batch(scheduler, req)

    _emit_spec_tokens(scheduler, req.request_id, [10, 11])

    assert gen._num_tokens[0] == 1


def test_emit_spec_tokens_length_cap_syncs_gen_num_tokens(mock_model, mock_tokenizer):
    scheduler = _make_scheduler(mock_model, mock_tokenizer)
    req = _req(max_tokens=2)
    gen = _attach_batch(scheduler, req)

    outputs = _emit_spec_tokens(scheduler, req.request_id, [10, 11])

    assert outputs[-1].finish_reason == "length"
    assert outputs[-1].finished
    assert gen._num_tokens[0] == 1


def test_commit_gen_tokens_noop_on_empty_tokens():
    gen = SimpleNamespace(tokens=[[]], _num_tokens=[5])
    _commit_gen_tokens(gen, [])
    assert gen._num_tokens[0] == 5
    assert gen.tokens[0] == []


def test_commit_gen_tokens_appends_and_advances_counter():
    gen = SimpleNamespace(tokens=[[10]], _num_tokens=[1])
    _commit_gen_tokens(gen, [11, 12])
    assert gen.tokens[0] == [10, 11, 12]
    assert gen._num_tokens[0] == 3
