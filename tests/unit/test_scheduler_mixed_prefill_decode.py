# SPDX-License-Identifier: Apache-2.0

from collections import deque
from unittest.mock import MagicMock

import mlx.core as mx
import pytest
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
)
from mlx_lm.models.qwen3 import Model, ModelArgs

from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _PrefillAbortedError,
    _PrefillState,
    sched_batch,
)
from fusion_mlx.scheduler.monkeypatches import _optimized_generation_batch_step
from fusion_mlx.scheduler.sched_batch import (
    _commit_mixed_decode_rows,
    _mixed_decode_rows,
    _mixed_prefill_decode_forward,
    _mixed_prefill_plan,
    _run_mixed_prefill_step,
    _step_prefill_chunk,
)
from fusion_mlx.scheduler.sched_step import _step_impl


def _tiny_model():
    args = ModelArgs(
        model_type="qwen3",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        vocab_size=128,
        rope_theta=10000.0,
        rope_scaling=None,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
    )
    return Model(args)


def _cache_from_tokens(model, tokens):
    cache = [KVCache() for _ in model.layers]
    model(mx.array([tokens]), cache=cache)
    mx.eval([c.state for c in cache])
    return cache


def _cache_values(cache):
    mx.eval([c.state for c in cache])
    return [
        (c.keys[..., : c.offset, :], c.values[..., : c.offset, :], c.offset)
        for c in cache
    ]


def test_generation_step_uses_precomputed_mixed_logits_without_second_forward():
    mx.random.seed(19)
    model = _tiny_model()
    model.eval()
    cache = _cache_from_tokens(model, [2, 4, 6, 8])
    from mlx_lm.generate import GenerationBatch
    from mlx_lm.models.cache import TokenBuffer
    from mlx_lm.sample_utils import greedy_sampler

    batch = GenerationBatch.__new__(GenerationBatch)
    batch.model = model
    batch.uids = [11]
    batch.prompt_cache = BatchKVCache.merge(cache)
    batch.tokens = [[]]
    batch.current_tokens = mx.array([8])
    batch._current_tokens = None
    batch._current_logprobs = []
    batch._next_tokens = batch.current_tokens
    batch._next_logprobs = []
    batch.samplers = [greedy_sampler]
    batch.fallback_sampler = greedy_sampler
    batch.logits_processors = [[]]
    batch.max_tokens = [8]
    batch.stop_sequences = [MagicMock()]
    batch._matchers = [MagicMock()]
    batch._num_tokens = [0]
    batch._token_context = [TokenBuffer([2, 4, 6, 8])]
    calls = []
    original_model = model.__class__.__call__

    def counted_forward(self, inputs, cache=None):
        calls.append(inputs.shape)
        return original_model(self, inputs, cache=cache)

    model.__class__.__call__ = counted_forward
    try:
        supplied = model(mx.array([[16]]), cache=None)[:, -1, :]
        call_count = len(calls)
        _optimized_generation_batch_step(batch, precomputed_logits=supplied)
        assert len(calls) == call_count
        assert batch._next_tokens.shape == (1,)
        assert batch._next_tokens is not None
        assert batch._current_tokens.tolist() == [8]
        assert batch._deferred_tokens == batch.tokens
    finally:
        model.__class__.__call__ = original_model


def test_generation_next_consumes_mixed_logits_once_and_filters_stopped_rows():
    mx.random.seed(20)
    model = _tiny_model()
    model.eval()
    from mlx_lm.generate import GenerationBatch, StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    prompts = [[2, 4, 6, 8], [3, 5, 7, 9]]
    inputs = [8, 9]
    batch = GenerationBatch(
        model=model,
        uids=[11, 12],
        inputs=mx.array(inputs),
        prompt_cache=[
            BatchKVCache.merge(
                [
                    _cache_from_tokens(model, prompts[0])[layer],
                    _cache_from_tokens(model, prompts[1])[layer],
                ]
            )
            for layer in range(len(model.layers))
        ],
        tokens=[prompt.copy() for prompt in prompts],
        samplers=[greedy_sampler, greedy_sampler],
        fallback_sampler=greedy_sampler,
        logits_processors=[[], []],
        stop_sequences=[StopSequences([8]), StopSequences([])],
        max_tokens=[8, 8],
    )
    supplied = mx.zeros((2, model.args.vocab_size))
    supplied[:, inputs] = 1.0
    batch._fusion_mixed_precomputed_logits = supplied
    batch._num_tokens = [0, 0]
    original_next = batch.next
    steps = []
    real_step = batch._step
    input_history = [list(tokens) for tokens in batch.tokens]

    def counted_step(precomputed_logits=None):
        if precomputed_logits is None:
            precomputed_logits = batch._fusion_mixed_precomputed_logits
        input_rows = [
            history + [token]
            for history, token in zip(input_history, batch._next_tokens.tolist())
        ]
        steps.append(
            (
                precomputed_logits is not None,
                input_rows,
                list(batch._num_tokens),
            )
        )
        return real_step(precomputed_logits=precomputed_logits)

    batch._step = counted_step

    responses = original_next()

    assert steps == [
        (
            True,
            [prompt + [token] for prompt, token in zip(prompts, inputs)],
            [0, 0],
        )
    ]
    assert [response.token for response in responses] == inputs
    assert responses[0].finish_reason == "stop"
    assert responses[1].finish_reason is None
    assert batch.uids == [12]
    assert batch._num_tokens == [1]
    assert batch._current_tokens.tolist() == [9]
    assert batch.tokens == [[3, 5, 7, 9, 9]]
    assert batch._fusion_mixed_precomputed_logits is None
    assert batch._next_tokens.shape == (1,)
    assert batch.prompt_cache[0].offset.tolist() == [5]


def test_generation_next_filters_current_tokens_when_all_rows_finish():
    mx.random.seed(21)
    model = _tiny_model()
    model.eval()
    from mlx_lm.generate import GenerationBatch, StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    batch = GenerationBatch(
        model=model,
        uids=[11],
        inputs=mx.array([8]),
        prompt_cache=[
            BatchKVCache.merge([cache])
            for cache in _cache_from_tokens(model, [2, 4, 6, 8])
        ],
        tokens=[[2, 4, 6, 8]],
        samplers=[greedy_sampler],
        fallback_sampler=greedy_sampler,
        logits_processors=[[]],
        stop_sequences=[StopSequences([])],
        max_tokens=[1],
    )
    batch._num_tokens = [0]
    batch._fusion_mixed_precomputed_logits = mx.zeros((1, model.args.vocab_size))

    responses = batch.next()

    assert len(responses) == 1
    assert responses[0].finish_reason == "length"
    assert batch.uids == []
    assert batch._current_tokens is None
    assert batch._current_logprobs == []


def test_scheduler_combines_resume_and_first_chunk_and_commits_decode_once():
    mx.random.seed(23)
    model = _tiny_model()
    scheduler = MagicMock()
    scheduler._commit_mixed_decode_rows = lambda: _commit_mixed_decode_rows(scheduler)
    scheduler.model = model
    scheduler.config.max_num_batched_tokens = 12
    scheduler.config.prefill_step_size = 3
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler.config.kv_disk_checkpoint_interval = 256
    scheduler._fusion_mixed_fallback = False
    scheduler._vlm_mtp_active = False
    scheduler._memory_limit_bytes = 0
    scheduler.config.model_name = "tiny-test"
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: n
    scheduler._stream = mx.default_stream(mx.default_device())
    from mlx_lm.generate import GenerationBatch, StopSequences
    from mlx_lm.models.cache import TokenBuffer
    from mlx_lm.sample_utils import greedy_sampler

    generation = GenerationBatch.__new__(GenerationBatch)
    generation.model = model
    generation.uids = [21, 22]
    generation.prompt_cache = [
        BatchKVCache.merge(
            [
                _cache_from_tokens(model, [2, 4, 6, 8])[layer],
                _cache_from_tokens(model, [3, 5, 7])[layer],
            ]
        )
        for layer in range(len(model.layers))
    ]
    generation.tokens = [[], []]
    generation._current_tokens = None
    generation._current_logprobs = []
    generation._next_tokens = mx.array([13, 17])
    generation._next_logprobs = []
    generation.samplers = [greedy_sampler, greedy_sampler]
    generation.fallback_sampler = greedy_sampler
    generation.logits_processors = [[], []]
    generation.stop_sequences = [StopSequences([]), StopSequences([])]
    generation.max_tokens = [32, 32]
    generation._token_context = [TokenBuffer([8]), TokenBuffer([7])]
    generation._num_tokens = [0, 0]
    generation._matchers = [s.matcher() for s in generation.stop_sequences]
    scheduler.batch_generator._generation_batch = generation

    resumed = MagicMock()
    resumed.request.request_id = "resumed"
    resumed.request.cached_tokens = 0
    resumed.request.prefill_oom_retries = 0
    resumed.cache = _cache_from_tokens(model, [1, 3, 5])
    resumed.tokens_remaining = mx.array([[7, 9, 11]])
    resumed.tokens_processed = 0
    resumed.base_size = 3
    resumed.total_length = 7
    resumed.boundary_enabled = False
    first = MagicMock()
    first.request.request_id = "first"
    first.request.cached_tokens = 0
    first.request.prefill_oom_retries = 0
    first.cache = _cache_from_tokens(model, [6, 8, 10, 12])
    first.tokens_remaining = mx.array([[14, 16]])
    first.tokens_processed = 0
    first.base_size = 4
    first.total_length = 7
    first.boundary_enabled = False

    def execute():
        assert _step_prefill_chunk(
            scheduler, resumed, n=3, mixed_forward=lambda n: None
        )
        assert _step_prefill_chunk(scheduler, first, n=2, mixed_forward=lambda n: None)

    assert _run_mixed_prefill_step(scheduler, execute)
    assert scheduler._fusion_mixed_prefill_tokens == 5
    assert scheduler._fusion_mixed_decode_tokens == 2
    assert resumed.tokens_processed == 3
    assert first.tokens_processed == 2
    assert generation._fusion_mixed_precomputed_logits.shape == (2, 128)
    assert generation.prompt_cache[0].offset.tolist() == [5, 4]
    assert generation.prompt_cache[0].left_padding.tolist() == [0, 1]
    assert resumed.cache[0].offset == 6
    assert first.cache[0].offset == 6
    generation._fusion_mixed_precomputed_logits = None


def test_mixed_forward_failure_does_not_commit_advanced_decode_cache(monkeypatch):
    mx.random.seed(28)
    model = _tiny_model()
    scheduler = MagicMock()
    scheduler.model = model
    scheduler.config.max_num_batched_tokens = 8
    scheduler.config.prefill_step_size = 1
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler.config.kv_disk_checkpoint_interval = 256
    scheduler._fusion_mixed_fallback = False
    scheduler._turboquant_kv_bits = None
    scheduler._kv_quant_bits = None
    scheduler._spec_width = 0
    scheduler._vlm_mtp_active = False
    scheduler._memory_limit_bytes = 0
    scheduler._max_chunked_prefill_cache_bytes.return_value = None
    scheduler._has_checkpointed_prefills.return_value = False
    scheduler._vlm_uses_mrope.return_value = False
    scheduler._paged_cache_enabled.return_value = False
    scheduler._uses_quantized_kv_cache.return_value = False
    scheduler._is_quantized_cache.return_value = False
    scheduler._has_heterogeneous_layers.return_value = False
    scheduler._unsupported_rope_cache.return_value = False
    scheduler._memory_turboquant_active.return_value = False
    scheduler._uses_turboquant_kv.return_value = False
    scheduler.config.model_name = "tiny-test"
    scheduler._stream = mx.default_stream(mx.default_device())
    monkeypatch.setattr(
        sched_batch,
        "_mixed_decode_rows",
        lambda _scheduler: _mixed_decode_rows(scheduler),
    )
    scheduler._max_chunked_prefill_cache_bytes.return_value = None
    scheduler._has_checkpointed_prefills.return_value = False
    scheduler._vlm_uses_mrope.return_value = False
    generation = MagicMock()
    generation.uids = [21]
    generation.model = model
    generation.logits_processors = [[]]
    generation.samplers = [None]
    generation._next_tokens = mx.array([4])
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    scheduler.batch_generator._generation_batch = generation
    original_caches = [
        (cache.keys, cache.values, cache.offset, cache._idx)
        for cache in generation.prompt_cache
    ]
    generation._fusion_mixed_precomputed_logits = mx.zeros((1, 128))
    scheduler._commit_mixed_decode_rows = lambda: _commit_mixed_decode_rows(scheduler)
    real_forward = sched_batch._mixed_prefill_decode_forward

    def fail_forward(*args, **kwargs):
        real_forward(*args, **kwargs)
        raise RuntimeError("injected mixed forward failure")

    monkeypatch.setattr(sched_batch, "_mixed_prefill_decode_forward", fail_forward)
    executed = []
    prefill_cache = _cache_from_tokens(model, [1, 3, 5])

    def execute():
        executed.append(True)
        scheduler._fusion_mixed_state["prefill_rows"].append(
            (prefill_cache, mx.array([[7]]))
        )
        scheduler._fusion_mixed_state["prefill_tokens"] = 1

    with pytest.raises(RuntimeError, match="injected mixed forward failure"):
        _run_mixed_prefill_step(scheduler, execute)
    assert executed == [True]
    assert generation._fusion_mixed_precomputed_logits is None
    assert scheduler._fusion_mixed_state is None
    for cache, original in zip(generation.prompt_cache, original_caches):
        assert cache.keys is original[0]
        assert cache.values is original[1]
        assert cache.offset is original[2]
        assert cache._idx == original[3]


def test_mixed_logits_fail_visibly_when_generation_batch_is_replaced():
    mx.random.seed(29)
    model = _tiny_model()
    scheduler = MagicMock()
    scheduler.model = model
    scheduler.config.max_num_batched_tokens = 8
    scheduler.config.prefill_step_size = 1
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler.config.kv_disk_checkpoint_interval = 256
    scheduler._fusion_mixed_fallback = False
    scheduler._vlm_mtp_active = False
    scheduler._memory_limit_bytes = 0
    scheduler.config.model_name = "tiny-test"
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: n
    scheduler._stream = mx.default_stream(mx.default_device())
    from mlx_lm.generate import GenerationBatch
    from mlx_lm.sample_utils import greedy_sampler

    generation = GenerationBatch.__new__(GenerationBatch)
    generation.model = model
    generation.uids = [21]
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    generation._next_tokens = mx.array([13])
    generation._next_logprobs = []
    generation.logits_processors = [[]]
    generation.samplers = [greedy_sampler]
    scheduler.batch_generator._generation_batch = generation
    resumed = MagicMock()
    resumed.request.request_id = "resumed"
    resumed.request.cached_tokens = 0
    resumed.request.prefill_oom_retries = 0
    resumed.cache = _cache_from_tokens(model, [1, 3, 5])
    resumed.tokens_remaining = mx.array([[7]])
    resumed.tokens_processed = 0
    resumed.base_size = 3
    resumed.total_length = 5
    resumed.boundary_enabled = False

    def execute():
        assert _step_prefill_chunk(
            scheduler, resumed, n=1, mixed_forward=lambda n: None
        )
        scheduler.batch_generator._generation_batch = GenerationBatch.__new__(
            GenerationBatch
        )
        scheduler.batch_generator._generation_batch.uids = [99]

    scheduler._commit_mixed_decode_rows = lambda: _commit_mixed_decode_rows(scheduler)
    with pytest.raises(RuntimeError, match="generation batch changed"):
        _run_mixed_prefill_step(scheduler, execute)
    assert not hasattr(
        scheduler.batch_generator._generation_batch,
        "_fusion_mixed_precomputed_logits",
    )


def test_scheduler_step_routes_real_resumed_prefill_through_mixed_forward():
    mx.random.seed(31)
    model = _tiny_model()
    model.eval()
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=8,
        prefill_step_size=2,
        chunked_prefill=True,
        chunked_prefill_tokens=2,
        paged_cache_block_size=0,
        model_name="tiny-test",
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    sampling = SamplingParams(max_tokens=8, temperature=0.0)
    scheduler._ensure_batch_generator(sampling)
    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    decode_request = Request(
        request_id="decode",
        prompt=[2, 4, 6, 8],
        sampling_params=sampling,
    )
    decode_request.prompt_token_ids = decode_request.prompt
    decode_request.num_prompt_tokens = len(decode_request.prompt)
    decode_request.remaining_tokens = []
    decode_request.status = RequestStatus.RUNNING
    uids = scheduler.batch_generator.insert(
        [[8]],
        max_tokens=[8],
        caches=[_cache_from_tokens(model, [2, 4, 6])],
        all_tokens=[[2, 4, 6]],
        samplers=[greedy_sampler],
        logits_processors=[[]],
        stop_sequences=[StopSequences([])],
    )
    scheduler.batch_generator._next()
    generation = scheduler.batch_generator._generation_batch
    assert generation.uids == uids
    decode_request.batch_uid = uids[0]
    scheduler.running[decode_request.request_id] = decode_request
    scheduler.requests[decode_request.request_id] = decode_request
    scheduler.request_id_to_uid[decode_request.request_id] = uids[0]
    scheduler.uid_to_request_id[uids[0]] = decode_request.request_id

    prefill_request = Request(
        request_id="resumed-real",
        prompt=[1, 3, 5, 7, 9, 11, 13],
        sampling_params=sampling,
    )
    prefill_request.prompt_token_ids = prefill_request.prompt
    prefill_request.num_prompt_tokens = len(prefill_request.prompt)
    prefill_request.remaining_tokens = []
    prefill_request.status = RequestStatus.WAITING
    state = _PrefillState(
        request=prefill_request,
        cache=_cache_from_tokens(model, [1, 3, 5]),
        tokens_remaining=mx.array([[7, 9, 11]]),
        last_token=[13],
        tokens_processed=0,
        base_size=3,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=7,
        sampler=greedy_sampler,
        sm=StopSequences([]),
        per_row_lps=[],
    )
    scheduler.prefilling = deque([prefill_request])
    scheduler._prefill_states[prefill_request.request_id] = state
    scheduler.requests[prefill_request.request_id] = prefill_request
    model.__class__._fusion_test_forward_calls = []
    original_forward = model.__class__.__call__

    def counted_forward(self, inputs, cache=None):
        self._fusion_test_forward_calls.append(inputs.shape)
        return original_forward(self, inputs, cache=cache)

    model.__class__.__call__ = counted_forward
    original_next = generation.next
    generation_calls = []

    def traced_next():
        generation_calls.append(
            getattr(generation, "_fusion_mixed_precomputed_logits", None) is not None
        )
        result = original_next()
        generation_calls.append(
            getattr(generation, "_fusion_mixed_precomputed_logits", None) is not None
        )
        return result

    generation.next = traced_next
    try:
        output = scheduler.step()
        calls = list(model._fusion_test_forward_calls)
    finally:
        model.__class__.__call__ = original_forward
        del model.__class__._fusion_test_forward_calls

    assert len(calls) == 1
    assert generation_calls == [True, False]
    assert len(output.outputs) == 1
    assert output.outputs[0].request_id == "decode"
    assert decode_request.num_output_tokens == 1
    assert state.tokens_processed == 2
    assert scheduler._step_profile["mixed_steps"] == 1
    assert scheduler._step_profile["decode_steps"] == 0


def test_scheduler_step_counts_mixed_merges_for_real_merged_forward():
    mx.random.seed(31)
    model = _tiny_model()
    model.eval()
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=8,
        prefill_step_size=2,
        chunked_prefill=True,
        chunked_prefill_tokens=2,
        paged_cache_block_size=0,
        model_name="tiny-test",
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    sampling = SamplingParams(max_tokens=8, temperature=0.0)
    scheduler._ensure_batch_generator(sampling)
    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    decode_request = Request(
        request_id="decode",
        prompt=[2, 4, 6, 8],
        sampling_params=sampling,
    )
    decode_request.prompt_token_ids = decode_request.prompt
    decode_request.num_prompt_tokens = len(decode_request.prompt)
    decode_request.remaining_tokens = []
    decode_request.status = RequestStatus.RUNNING
    uids = scheduler.batch_generator.insert(
        [[8]],
        max_tokens=[8],
        caches=[_cache_from_tokens(model, [2, 4, 6])],
        all_tokens=[[2, 4, 6]],
        samplers=[greedy_sampler],
        logits_processors=[[]],
        stop_sequences=[StopSequences([])],
    )
    scheduler.batch_generator._next()
    generation = scheduler.batch_generator._generation_batch
    decode_request.batch_uid = uids[0]
    scheduler.running[decode_request.request_id] = decode_request
    scheduler.requests[decode_request.request_id] = decode_request
    scheduler.request_id_to_uid[decode_request.request_id] = uids[0]
    scheduler.uid_to_request_id[uids[0]] = decode_request.request_id

    prefill_request = Request(
        request_id="resumed-real",
        prompt=[1, 3, 5, 7, 9, 11, 13],
        sampling_params=sampling,
    )
    prefill_request.prompt_token_ids = prefill_request.prompt
    prefill_request.num_prompt_tokens = len(prefill_request.prompt)
    prefill_request.remaining_tokens = []
    prefill_request.status = RequestStatus.WAITING
    state = _PrefillState(
        request=prefill_request,
        cache=_cache_from_tokens(model, [1, 3, 5]),
        tokens_remaining=mx.array([[7, 9, 11]]),
        last_token=[13],
        tokens_processed=0,
        base_size=3,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=7,
        sampler=greedy_sampler,
        sm=StopSequences([]),
        per_row_lps=[],
    )
    scheduler.prefilling = deque([prefill_request])
    scheduler._prefill_states[prefill_request.request_id] = state
    scheduler.requests[prefill_request.request_id] = prefill_request

    output = scheduler.step()

    assert len(output.outputs) == 1
    assert scheduler._step_profile["mixed_steps"] == 1
    assert scheduler._step_profile["mixed_merges"] == 1
    assert scheduler._fusion_mixed_step_count == 1


def test_scheduler_step_accumulates_mixed_merges_across_steps():
    mx.random.seed(31)
    model = _tiny_model()
    model.eval()
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=8,
        prefill_step_size=2,
        chunked_prefill=True,
        chunked_prefill_tokens=2,
        paged_cache_block_size=0,
        model_name="tiny-test",
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    sampling = SamplingParams(max_tokens=8, temperature=0.0)
    scheduler._ensure_batch_generator(sampling)
    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    decode_request = Request(
        request_id="decode",
        prompt=[2, 4, 6, 8],
        sampling_params=sampling,
    )
    decode_request.prompt_token_ids = decode_request.prompt
    decode_request.num_prompt_tokens = len(decode_request.prompt)
    decode_request.remaining_tokens = []
    decode_request.status = RequestStatus.RUNNING
    uids = scheduler.batch_generator.insert(
        [[8]],
        max_tokens=[8],
        caches=[_cache_from_tokens(model, [2, 4, 6])],
        all_tokens=[[2, 4, 6]],
        samplers=[greedy_sampler],
        logits_processors=[[]],
        stop_sequences=[StopSequences([])],
    )
    scheduler.batch_generator._next()
    generation = scheduler.batch_generator._generation_batch
    decode_request.batch_uid = uids[0]
    scheduler.running[decode_request.request_id] = decode_request
    scheduler.requests[decode_request.request_id] = decode_request
    scheduler.request_id_to_uid[decode_request.request_id] = uids[0]
    scheduler.uid_to_request_id[uids[0]] = decode_request.request_id

    prefill_request = Request(
        request_id="resumed-real",
        prompt=[1, 3, 5, 7, 9, 11, 13],
        sampling_params=sampling,
    )
    prefill_request.prompt_token_ids = prefill_request.prompt
    prefill_request.num_prompt_tokens = len(prefill_request.prompt)
    prefill_request.remaining_tokens = []
    prefill_request.status = RequestStatus.WAITING
    state = _PrefillState(
        request=prefill_request,
        cache=_cache_from_tokens(model, [1, 3, 5]),
        tokens_remaining=mx.array([[7, 9, 11]]),
        last_token=[13],
        tokens_processed=0,
        base_size=3,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=7,
        sampler=greedy_sampler,
        sm=StopSequences([]),
        per_row_lps=[],
    )
    scheduler.prefilling = deque([prefill_request])
    scheduler._prefill_states[prefill_request.request_id] = state
    scheduler.requests[prefill_request.request_id] = prefill_request

    merges = 0
    for _ in range(3):
        output = scheduler.step()
        assert len(output.outputs) >= 1
        merges += scheduler._step_profile["mixed_merges"] - merges

    snapshot = scheduler.get_ssd_cache_stats_snapshot()
    prof = snapshot["step_profile"]
    assert prof["mixed_merges"] == 2, prof
    assert prof["prefill_chunks"] == 2, prof


def test_mixed_existing_decode_matches_sequential_while_prefill_resumes():
    mx.random.seed(39)
    model = _tiny_model()
    model.eval()
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=4,
        prefill_step_size=2,
        chunked_prefill=True,
        chunked_prefill_tokens=2,
        paged_cache_block_size=0,
        model_name="tiny-test",
    )

    def advance(mixed):
        scheduler = Scheduler(model=model, tokenizer=MagicMock(), config=config)
        scheduler.tokenizer.eos_token_id = 2
        sampling = SamplingParams(max_tokens=8, temperature=0.0)
        scheduler._ensure_batch_generator(sampling)
        from mlx_lm.generate import StopSequences
        from mlx_lm.sample_utils import greedy_sampler

        request = Request(
            request_id="rescheduled",
            prompt=[2, 4, 6, 8],
            sampling_params=sampling,
        )
        request.prompt_token_ids = request.prompt
        request.num_prompt_tokens = len(request.prompt)
        request.remaining_tokens = []
        request.status = RequestStatus.RUNNING
        uids = scheduler.batch_generator.insert(
            [[8]],
            max_tokens=[8],
            caches=[_cache_from_tokens(model, [2, 4, 6])],
            all_tokens=[[2, 4, 6]],
            samplers=[greedy_sampler],
            logits_processors=[[]],
            stop_sequences=[StopSequences([])],
        )
        scheduler.batch_generator._next()
        request.batch_uid = uids[0]
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.request_id_to_uid[request.request_id] = uids[0]
        scheduler.uid_to_request_id[uids[0]] = request.request_id
        prefill_request = Request(
            request_id="resumed",
            prompt=[1, 3, 5, 7, 9, 11, 13],
            sampling_params=sampling,
        )
        prefill_request.prompt_token_ids = prefill_request.prompt
        prefill_request.num_prompt_tokens = len(prefill_request.prompt)
        prefill_request.remaining_tokens = []
        prefill_request.status = RequestStatus.WAITING
        state = _PrefillState(
            request=prefill_request,
            cache=_cache_from_tokens(model, [1, 3, 5]),
            tokens_remaining=mx.array([[7, 9, 11]]),
            last_token=[13],
            tokens_processed=0,
            base_size=3,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=7,
            sampler=greedy_sampler,
            sm=StopSequences([]),
            per_row_lps=[],
        )
        scheduler.prefilling = deque([prefill_request])
        scheduler._prefill_states[prefill_request.request_id] = state
        scheduler.requests[prefill_request.request_id] = prefill_request
        if not mixed:
            scheduler._fusion_mixed_fallback = True
        scheduler.step()
        return (
            request.output_token_ids,
            state.tokens_processed,
            _cache_values(
                [
                    cache.extract(0)
                    for cache in scheduler.batch_generator._generation_batch.prompt_cache
                ]
            ),
            _cache_values(state.cache),
        )

    mixed_output = advance(True)
    sequential_output = advance(False)
    assert mixed_output[0] == sequential_output[0]
    assert mixed_output[1] == sequential_output[1] == 2
    for mixed_layer, sequential_layer in zip(mixed_output[2:], sequential_output[2:]):
        for mixed_cache, sequential_cache in zip(mixed_layer, sequential_layer):
            for actual, expected in zip(mixed_cache, sequential_cache):
                if isinstance(actual, int):
                    assert actual == expected
                else:
                    assert mx.allclose(actual, expected, rtol=1e-2, atol=1e-2).item()


@pytest.mark.parametrize(
    "unsupported",
    [
        "fallback",
        "mrope",
        "paged",
        "mtp",
        "drafter",
        "drafter_model",
        "mtp_chain",
        "vlm_mtp",
        "spec_decode",
        "turboquant",
        "rotating",
        "quantized",
        "heterogeneous",
    ],
)
def test_mixed_decode_selection_declines_unsupported_paths(unsupported):
    mx.random.seed(41)
    model = _tiny_model()
    scheduler = MagicMock()
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler._fusion_mixed_fallback = False
    scheduler._vlm_mtp_active = False
    generation = MagicMock()
    generation.model = model
    generation.uids = [21]
    generation.logits_processors = [[]]
    generation.samplers = [None]
    generation._next_tokens = mx.array([13])
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    if unsupported == "rotating":
        generation.prompt_cache[0] = BatchRotatingKVCache(max_size=4, left_padding=[0])
    if unsupported == "quantized":
        generation.prompt_cache[0] = QuantizedKVCache()
    if unsupported == "heterogeneous":
        generation.prompt_cache.append(RotatingKVCache(max_size=4))
    if unsupported == "fallback":
        scheduler._fusion_mixed_fallback = True
    if unsupported == "mrope":
        model._uses_mrope = True
    if unsupported == "paged":
        model._fusion_paged_pool = MagicMock()
    if unsupported == "mtp":
        model._fusion_mlx_mtp_decode_enabled = True
    if unsupported == "drafter":
        model._drafter = MagicMock()
    if unsupported == "drafter_model":
        model._drafter_model = MagicMock()
    if unsupported == "mtp_chain":
        model._fusion_mlx_mtp_chain_k = 1
    if unsupported == "vlm_mtp":
        scheduler._vlm_mtp_active = True
    if unsupported == "spec_decode":
        scheduler.config.spec_decode = "mtp"
    if unsupported == "turboquant":
        scheduler.config.kv_cache_turboquant = True
    scheduler.batch_generator._generation_batch = generation

    assert _mixed_decode_rows(scheduler) is None
    assert generation._next_tokens.tolist() == [13]
    if unsupported not in {"rotating", "quantized", "heterogeneous"}:
        assert all(isinstance(cache, BatchKVCache) for cache in generation.prompt_cache)


@pytest.mark.parametrize("cache", [RotatingKVCache(max_size=4), QuantizedKVCache()])
def test_mixed_step_declines_unsupported_prefill_cache(cache):
    mx.random.seed(43)
    model = _tiny_model()
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 2
    scheduler.config.max_num_batched_tokens = 4
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler._fusion_mixed_fallback = False
    scheduler._vlm_mtp_active = False
    scheduler.waiting = deque()
    request = MagicMock()
    request.request_id = "unsupported-prefill"
    state = MagicMock()
    state.cache = [cache, cache]
    state.tokens_remaining = mx.array([[5, 7]])
    scheduler.prefilling = deque([request])
    scheduler._prefill_states = {request.request_id: state}
    generation = MagicMock()
    generation.model = model
    generation.uids = [21]
    generation.logits_processors = [[]]
    generation.samplers = [None]
    generation._next_tokens = mx.array([13])
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    scheduler.batch_generator._generation_batch = generation
    calls = []

    assert _run_mixed_prefill_step(scheduler, lambda: calls.append(1)) is False
    assert calls == []
    assert state.tokens_remaining.tolist() == [[5, 7]]


def test_mixed_prefill_rescheduling_recovers_with_clean_re_prefill():
    mx.random.seed(47)
    model = _tiny_model()
    model.eval()
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=8,
        prefill_step_size=2,
        chunked_prefill=True,
        chunked_prefill_tokens=2,
        paged_cache_block_size=0,
        model_name="tiny-test",
    )
    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    def start_request(scheduler, request_id, prompt, initial_cache=None):
        sampling = SamplingParams(max_tokens=20, temperature=0.0)
        scheduler._ensure_batch_generator(sampling)
        request = Request(
            request_id=request_id,
            prompt=prompt,
            sampling_params=sampling,
        )
        request.prompt_token_ids = request.prompt
        request.num_prompt_tokens = len(request.prompt)
        request.remaining_tokens = []
        request.status = RequestStatus.RUNNING
        uids = scheduler.batch_generator.insert(
            [prompt[-1:]],
            max_tokens=[20],
            caches=[initial_cache],
            all_tokens=[prompt[:-1]],
            samplers=[greedy_sampler],
            logits_processors=[[]],
            stop_sequences=[StopSequences([])],
        )
        scheduler.batch_generator._next()
        request.batch_uid = uids[0]
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.request_id_to_uid[request.request_id] = uids[0]
        scheduler.uid_to_request_id[uids[0]] = request.request_id
        return request

    def run(mixed):
        scheduler = Scheduler(model=model, tokenizer=MagicMock(), config=config)
        scheduler.tokenizer.eos_token_id = 2
        survivor = start_request(
            scheduler,
            "survivor",
            [3, 5, 7, 9],
            _cache_from_tokens(model, [3, 5, 7]),
        )
        request = start_request(
            scheduler,
            "recover",
            [2, 4, 6, 8],
            _cache_from_tokens(model, [2, 4, 6]),
        )
        prefill_request = Request(
            request_id="other-prefill",
            prompt=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23],
            sampling_params=survivor.sampling_params,
        )
        prefill_request.prompt_token_ids = prefill_request.prompt
        prefill_request.num_prompt_tokens = len(prefill_request.prompt)
        prefill_request.remaining_tokens = []
        state = _PrefillState(
            request=prefill_request,
            cache=_cache_from_tokens(model, [1, 3, 5]),
            tokens_remaining=mx.array([[7, 9, 11, 13, 15, 17, 19, 21, 23]]),
            last_token=[23],
            tokens_processed=0,
            base_size=3,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=12,
            sampler=greedy_sampler,
            sm=StopSequences([]),
            per_row_lps=[],
        )
        scheduler.prefilling = deque([prefill_request])
        scheduler._prefill_states[prefill_request.request_id] = state
        scheduler.requests[prefill_request.request_id] = prefill_request
        if not mixed:
            scheduler._fusion_mixed_fallback = True
        scheduler.step()
        stale_generation = scheduler.batch_generator._generation_batch
        stale_cache = stale_generation.prompt_cache
        scheduler._recover_from_cache_error()
        assert scheduler._reschedule_running_requests() == []
        assert request.status == RequestStatus.WAITING
        assert request.prompt_cache is None
        assert request.output_token_ids == []
        assert request.remaining_tokens == request.prompt_token_ids
        assert set(scheduler.waiting) == {request, survivor}
        assert not scheduler.running
        assert not scheduler.request_id_to_uid
        assert not scheduler.uid_to_request_id
        assert not scheduler.batch_generator
        assert prefill_request in scheduler.prefilling
        for _ in range(2):
            scheduler.step()
        assert len(scheduler.batch_generator._generation_batch.uids) == 2
        clean_generation = scheduler.batch_generator._generation_batch
        clean_cache = [
            cache.extract(row)
            for row in range(len(clean_generation.uids))
            for cache in clean_generation.prompt_cache
        ]
        assert {
            scheduler.uid_to_request_id[uid]: (
                clean_generation.prompt_cache[0].extract(row).offset
            )
            for row, uid in enumerate(clean_generation.uids)
        } == {
            "recover": 5,
            "survivor": 5,
        }
        mixed_counts = []
        outputs = []
        for _ in range(8):
            outputs.append(scheduler.step())
            mixed_counts.append(scheduler._fusion_mixed_step_count)
            if "other-prefill" in scheduler.running:
                break
        assert mixed_counts
        assert sum(mixed_counts) == (2 if mixed else 0)
        final_generation = scheduler.batch_generator._generation_batch
        final_cache = [
            cache.extract(row)
            for row in range(len(final_generation.uids))
            for cache in final_generation.prompt_cache
        ]
        return (
            [scheduler.uid_to_request_id[uid] for uid in clean_generation.uids],
            _cache_values(clean_cache),
            [scheduler.uid_to_request_id[uid] for uid in final_generation.uids],
            _cache_values(final_cache),
            stale_generation,
            outputs,
        )

    mixed_output = run(True)
    sequential_output = run(False)
    for actual, expected in zip(mixed_output[1], sequential_output[1]):
        assert actual[2] == expected[2]
        assert mx.array_equal(actual[0], expected[0])
        assert mx.array_equal(actual[1], expected[1])
    assert mixed_output[0] == sequential_output[0]
    assert mixed_output[2] == sequential_output[2]
    for actual, expected in zip(mixed_output[3], sequential_output[3]):
        assert actual[2] == expected[2]
        assert mx.allclose(actual[0], expected[0], rtol=1e-2, atol=1e-2)
        assert mx.allclose(actual[1], expected[1], rtol=1e-2, atol=1e-2)
    assert mixed_output[4].uids == [0, 1]
    assert mixed_output[2] == ["recover", "survivor", "other-prefill"]
    assert [
        (output.request_id, output.new_token_ids)
        for step in mixed_output[5]
        for output in step.outputs
    ] == [
        (output.request_id, output.new_token_ids)
        for step in sequential_output[5]
        for output in step.outputs
    ]


def test_scheduler_step_combines_resumed_and_new_prefill_in_one_forward():
    mx.random.seed(37)
    model = _tiny_model()
    model.eval()
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=6,
        prefill_step_size=2,
        chunked_prefill=True,
        chunked_prefill_tokens=2,
        paged_cache_block_size=0,
        model_name="tiny-test",
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    sampling = SamplingParams(max_tokens=8, temperature=0.0)
    scheduler._ensure_batch_generator(sampling)
    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    decode_request = Request(
        request_id="decode",
        prompt=[2, 4, 6, 8],
        sampling_params=sampling,
    )
    decode_request.prompt_token_ids = decode_request.prompt
    decode_request.num_prompt_tokens = len(decode_request.prompt)
    decode_request.remaining_tokens = []
    decode_request.status = RequestStatus.RUNNING
    uids = scheduler.batch_generator.insert(
        [[8]],
        max_tokens=[8],
        caches=[_cache_from_tokens(model, [2, 4, 6])],
        all_tokens=[[2, 4, 6]],
        samplers=[greedy_sampler],
        logits_processors=[[]],
        stop_sequences=[StopSequences([])],
    )
    scheduler.batch_generator._next()
    generation = scheduler.batch_generator._generation_batch
    decode_request.batch_uid = uids[0]
    scheduler.running[decode_request.request_id] = decode_request
    scheduler.requests[decode_request.request_id] = decode_request
    scheduler.request_id_to_uid[decode_request.request_id] = uids[0]
    scheduler.uid_to_request_id[uids[0]] = decode_request.request_id

    resumed_request = Request(
        request_id="resumed-real",
        prompt=[1, 3, 5, 7, 9, 11, 13],
        sampling_params=sampling,
    )
    resumed_request.prompt_token_ids = resumed_request.prompt
    resumed_request.num_prompt_tokens = len(resumed_request.prompt)
    resumed_request.remaining_tokens = []
    resumed_request.status = RequestStatus.WAITING
    resumed_state = _PrefillState(
        request=resumed_request,
        cache=_cache_from_tokens(model, [1, 3, 5]),
        tokens_remaining=mx.array([[7, 9, 11]]),
        last_token=[13],
        tokens_processed=0,
        base_size=3,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=7,
        sampler=greedy_sampler,
        sm=StopSequences([]),
        per_row_lps=[],
    )
    scheduler.prefilling = deque([resumed_request])
    scheduler._prefill_states[resumed_request.request_id] = resumed_state
    scheduler.requests[resumed_request.request_id] = resumed_request

    waiting_request = Request(
        request_id="waiting-real",
        prompt=[15, 17, 19, 21, 23, 25, 27],
        sampling_params=sampling,
    )
    waiting_request.prompt_token_ids = waiting_request.prompt
    waiting_request.num_prompt_tokens = len(waiting_request.prompt)
    waiting_request.remaining_tokens = list(waiting_request.prompt)
    waiting_request.status = RequestStatus.WAITING
    scheduler.waiting.append(waiting_request)
    scheduler.requests[waiting_request.request_id] = waiting_request

    forward_shapes = []
    original_forward = model.__class__.__call__

    def counted_forward(self, inputs, cache=None):
        forward_shapes.append(inputs.shape)
        return original_forward(self, inputs, cache=cache)

    model.__class__.__call__ = counted_forward
    generation_states = []
    original_next = generation.next

    def traced_next():
        generation_states.append(
            (
                generation.prompt_cache[0].offset.tolist(),
                getattr(generation, "_fusion_mixed_precomputed_logits", None)
                is not None,
            )
        )
        return original_next()

    generation.next = traced_next
    try:
        output = scheduler.step()
    finally:
        model.__class__.__call__ = original_forward

    assert len(forward_shapes) == 1
    assert forward_shapes[0][0] == 3
    assert generation_states == [([5], True)]
    assert len(output.outputs) == 1
    assert output.outputs[0].request_id == "decode"
    assert decode_request.num_output_tokens == 1
    assert resumed_state.tokens_processed == 2
    waiting_state = scheduler._prefill_states[waiting_request.request_id]
    assert waiting_state.tokens_processed == 2
    assert 1 + resumed_state.tokens_processed + waiting_state.tokens_processed <= 6
    assert scheduler._step_profile["mixed_steps"] == 1
    assert scheduler._step_profile["decode_steps"] == 0


def test_scheduler_step_routes_resumed_prefill_through_mixed_forward():
    scheduler = MagicMock()
    scheduler.running = ["decode"]
    scheduler.waiting = []
    scheduler.batch_generator.has_pending_prompts.return_value = False
    scheduler.batch_generator._next.return_value = (0, [])
    scheduler.running = {}
    scheduler.uid_to_request_id = {}
    scheduler._step_counter = 0
    scheduler._deferred_clear_at = 1
    scheduler._deferred_clear_pending = False
    observed = []

    def advance(scheduled, rejected, mixed_forward=None):
        observed.append(mixed_forward)

    def decline_mixed(execute):
        execute()
        return None

    scheduler._run_mixed_prefill_step.side_effect = decline_mixed
    scheduler._advance_chunked_prefills.side_effect = advance
    scheduler._schedule_waiting.return_value = ([], [])
    output = _step_impl(scheduler)
    assert len(observed) == 1
    assert observed[0] is not None
    assert output is not None


def test_scheduler_step_routes_first_chunk_through_mixed_forward():
    scheduler = MagicMock()
    scheduler.running = {}
    scheduler.waiting = []
    scheduler.batch_generator.has_pending_prompts.return_value = False
    scheduler.batch_generator._next.return_value = (0, [])
    scheduler.uid_to_request_id = {}
    scheduler._step_counter = 0
    scheduler._deferred_clear_at = 1
    scheduler._deferred_clear_pending = False
    observed = []

    def schedule(mixed_forward=None):
        observed.append(mixed_forward)
        return [], []

    def decline_mixed(execute):
        execute()
        return None

    scheduler._run_mixed_prefill_step.side_effect = decline_mixed
    scheduler._schedule_waiting.side_effect = schedule
    assert _step_impl(scheduler) is not None
    assert len(observed) == 1
    assert observed[0] is not None


def test_scheduler_step_records_mixed_wall_time_not_decode_time(monkeypatch):
    scheduler = MagicMock()
    scheduler.running = {}
    scheduler.waiting = []
    scheduler.batch_generator = None
    scheduler.uid_to_request_id = {}
    scheduler._step_counter = 0
    scheduler._deferred_clear_at = 1
    scheduler._deferred_clear_pending = False
    scheduler._step_profile = {
        "mixed_merges": 0,
        "mixed_steps": 0,
        "mixed_wall_s": 0.0,
        "mixed_prefill_tokens": 0,
    }
    scheduler._fusion_mixed_wall_s = 0.0
    clock = iter([10.0, 11.0])
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_step.time.perf_counter", lambda: next(clock)
    )

    def execute_mixed(callback):
        callback()
        scheduler._fusion_mixed_step_count = 1
        scheduler._fusion_mixed_prefill_tokens = 3
        return True

    scheduler._run_mixed_prefill_step.side_effect = execute_mixed
    scheduler._schedule_waiting.return_value = ([], [])
    _step_impl(scheduler)

    assert scheduler._step_profile["mixed_wall_s"] == 1.0
    assert scheduler._step_profile["mixed_prefill_tokens"] == 3


def test_mixed_forward_matches_batched_decode_and_restores_rows():
    mx.random.seed(7)
    model = _tiny_model()
    prompts = [[2, 4, 6, 8], [3, 5, 7, 9]]
    inputs = [13, 15]
    expected = []
    for prompt, token in zip(prompts, inputs):
        cache = _cache_from_tokens(model, prompt)
        expected.append(model(mx.array([[token]]), cache=cache)[:, -1, :])
    expected = mx.concatenate(expected)
    decode_caches = [_cache_from_tokens(model, prompt) for prompt in prompts]
    prefill_cache = _cache_from_tokens(model, [1, 3, 5, 7])

    actual = _mixed_prefill_decode_forward(
        model,
        mx.array(inputs),
        decode_caches,
        [(prefill_cache, mx.array([[11]]))],
    )

    assert actual.shape == expected.shape
    assert mx.argmax(actual, axis=-1).tolist() == mx.argmax(expected, axis=-1).tolist()
    assert len(decode_caches) == 2
    for cache in decode_caches:
        assert all(isinstance(layer, KVCache) for layer in cache)
        assert cache[0].offset == 5
    assert prefill_cache[0].offset == 5


def test_mixed_forward_matches_batched_reference_and_kv():
    mx.random.seed(7)
    model = _tiny_model()
    prompts = [[2, 4, 6, 8], [1, 3, 5, 7]]
    expected_caches = []
    expected_decode = None
    for prompt, token in zip(prompts, [13, 11]):
        cache = _cache_from_tokens(model, prompt)
        logits = model(mx.array([[token]]), cache=cache)[:, -1, :]
        if expected_decode is None:
            expected_decode = logits
        expected_caches.extend(_cache_values(cache))
    decode_cache = _cache_from_tokens(model, prompts[0])
    prefill_cache = _cache_from_tokens(model, prompts[1])

    actual_decode = _mixed_prefill_decode_forward(
        model,
        mx.array([13]),
        decode_cache,
        [(prefill_cache, mx.array([[11]]))],
    )

    assert mx.allclose(actual_decode, expected_decode, rtol=5e-3, atol=5e-3).item()
    assert (
        mx.argmax(actual_decode, axis=-1).item()
        == mx.argmax(expected_decode, axis=-1).item()
    )
    for actual_layer, expected_layer in zip(
        _cache_values(decode_cache + prefill_cache), expected_caches
    ):
        for actual, wanted in zip(actual_layer, expected_layer):
            if isinstance(actual, int):
                assert actual == wanted
            else:
                assert mx.allclose(actual, wanted, rtol=5e-3, atol=5e-3).item()


def test_mixed_forward_gathers_decode_logit_before_right_padding():
    mx.random.seed(7)
    model = _tiny_model()
    decode_prompt = [2, 4, 6, 8]
    prefill_prompt = [1, 3, 5, 7, 17]
    decode_cache = _cache_from_tokens(model, decode_prompt)
    prefill_cache = _cache_from_tokens(model, prefill_prompt[:-1])
    reference_cache = _cache_from_tokens(model, decode_prompt)
    expected = model(mx.array([[13]]), cache=reference_cache)[:, -1, :]

    actual = _mixed_prefill_decode_forward(
        model,
        mx.array([13]),
        decode_cache,
        [(prefill_cache, mx.array([[prefill_prompt[-2], prefill_prompt[-1], 23]]))],
    )

    assert actual.shape == (1, model.args.vocab_size)
    assert mx.allclose(actual, expected, rtol=5e-3, atol=5e-3).item()
    assert mx.argmax(actual, axis=-1).tolist() == mx.argmax(expected, axis=-1).tolist()


def test_mixed_forward_matches_sequential_after_prefix_cache_hit():
    mx.random.seed(17)
    model = _tiny_model()
    prompt = [2, 4, 6, 8, 10, 12, 14, 16, 18]
    shared_prefix = prompt[:5]
    tail = prompt[5:-1]
    decode_prompt = [1, 3, 5, 7]
    decode_token = 13
    mixed_prefill_cache = _cache_from_tokens(model, shared_prefix)
    expected_prefill_cache = _cache_from_tokens(model, shared_prefix)
    mixed_decode_cache = _cache_from_tokens(model, decode_prompt)
    expected_decode_cache = _cache_from_tokens(model, decode_prompt)

    mixed_logits = _mixed_prefill_decode_forward(
        model,
        mx.array([decode_token]),
        mixed_decode_cache,
        [(mixed_prefill_cache, mx.array([tail]))],
    )
    expected_decode_logits = model(
        mx.array([[decode_token]]), cache=expected_decode_cache
    )[:, -1, :]
    model(mx.array([tail]), cache=expected_prefill_cache)
    mx.eval(
        _cache_values(mixed_decode_cache)
        + _cache_values(mixed_prefill_cache)
        + _cache_values(expected_decode_cache)
        + _cache_values(expected_prefill_cache)
    )

    assert mx.allclose(mixed_logits, expected_decode_logits, rtol=1e-2, atol=1e-2)
    assert mixed_decode_cache[0].offset == len(decode_prompt) + 1
    assert mixed_prefill_cache[0].offset == len(prompt) - 1
    for mixed_cache, expected_cache in (
        (mixed_decode_cache, expected_decode_cache),
        (mixed_prefill_cache, expected_prefill_cache),
    ):
        for actual_layer, expected_layer in zip(
            _cache_values(mixed_cache), _cache_values(expected_cache)
        ):
            for actual, expected in zip(actual_layer, expected_layer):
                if isinstance(actual, int):
                    assert actual == expected
                else:
                    assert mx.allclose(actual, expected, rtol=1e-2, atol=1e-2)


def test_mixed_greedy_sequence_matches_sequential_with_chunk_boundaries():
    mx.random.seed(7)
    model = _tiny_model()
    history = [2, 4, 6, 8, 10, 12, 14, 16]
    prefill_tokens = [1, 3, 5, 7, 9, 11, 15, 17]

    def generate(mixed):
        decode_cache = _cache_from_tokens(model, history)
        prefill_cache = _cache_from_tokens(model, prefill_tokens[:-1])
        token = 19
        output = []
        for _ in range(32):
            if mixed:
                logits = _mixed_prefill_decode_forward(
                    model,
                    mx.array([token]),
                    decode_cache,
                    [(prefill_cache, mx.array([[21]]))],
                )[0]
            else:
                logits = model(mx.array([[token]]), cache=decode_cache)[:, -1, :][0]
            token = mx.argmax(logits, axis=-1).item()
            output.append(token)
        return output

    assert generate(True) == generate(False)


def test_mixed_forward_supports_unequal_histories_with_row_rope_offsets():
    mx.random.seed(7)
    model = _tiny_model()
    decode_cache = _cache_from_tokens(model, [2, 4, 6, 8, 10, 12])
    prefill_cache = _cache_from_tokens(model, [1, 3])
    expected_cache = _cache_from_tokens(model, [2, 4, 6, 8, 10, 12])
    expected = model(mx.array([[13]]), cache=expected_cache)[:, -1, :]

    actual = _mixed_prefill_decode_forward(
        model,
        mx.array([13]),
        decode_cache,
        [(prefill_cache, mx.array([[5, 7, 11]]))],
    )

    assert mx.allclose(actual, expected, rtol=1e-2, atol=1e-2).item()
    assert mx.argmax(actual, axis=-1).tolist() == mx.argmax(expected, axis=-1).tolist()
    assert decode_cache[0].offset == 7
    assert prefill_cache[0].offset == 5


def test_mixed_forward_rejects_empty_noop():
    model = _tiny_model()
    decode_cache = [KVCache() for _ in model.layers]

    try:
        _mixed_prefill_decode_forward(model, mx.array([13]), decode_cache, [])
    except ValueError as exc:
        assert "non-empty prefill" in str(exc)
    else:
        raise AssertionError("mixed forward must include a prefill chunk")


def test_decode_budget_is_reserved_before_prefill_chunks():
    scheduler = MagicMock()
    scheduler.config.max_num_batched_tokens = 6
    scheduler.config.prefill_step_size = 4

    plan = _mixed_prefill_plan(scheduler, 2, [10, 1])

    assert plan == [4, 0]
    assert 2 + sum(plan) <= scheduler.config.max_num_batched_tokens


def test_prefill_chunk_falls_back_to_sequential_without_mixed_forward():
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 2
    scheduler.config.max_num_batched_tokens = 8
    scheduler.config.model_name = "tiny-test"
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: n
    state = MagicMock()
    state.request.request_id = "request-test"
    state.request.cached_tokens = 0
    state.tokens_remaining = mx.array([[11, 17]])
    state.tokens_processed = 0
    state.cache = [KVCache(), KVCache()]
    state.cache[0].offset = 2
    state.base_size = 0
    state.total_length = 3
    state.boundary_enabled = False
    state.request.prefill_oom_retries = 0
    scheduler._memory_limit_bytes = 0
    scheduler._stream = mx.default_stream(mx.default_device())
    scheduler._mixed_decode_rows.return_value = None
    scheduler._fusion_mixed_state = None
    calls = []

    def forward(n):
        calls.append(n)
        return False

    _step_prefill_chunk(scheduler, state, n=2, mixed_forward=forward)

    assert calls == []
    assert state.tokens_remaining.shape[1] == 0
    assert state.tokens_processed == 2
    scheduler.model.assert_called_once()


def test_prefill_chunk_uses_mixed_forward_and_commits_chunk_once():
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 2
    scheduler.config.max_num_batched_tokens = 8
    scheduler.config.model_name = "tiny-test"
    scheduler._memory_limit_bytes = 0
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: n
    scheduler._stream = mx.default_stream(mx.default_device())
    state = MagicMock()
    state.request.request_id = "request-test"
    state.request.cached_tokens = 0
    state.tokens_remaining = mx.array([[11, 17]])
    state.tokens_processed = 0
    state.boundary_enabled = False
    state.total_length = 3
    state.base_size = 0
    state.cache = [KVCache(), KVCache()]
    state.cache[0].offset = 4
    state.cache[1].offset = 4
    scheduler._mixed_decode_rows.return_value = (mx.array([13]), [state.cache])
    scheduler._fusion_mixed_state = {
        "decode_rows": 1,
        "prefill_rows": [],
        "prefill_tokens": 0,
        "prefill_work": [],
    }
    calls = []

    def forward(n):
        calls.append(n)
        return False

    _step_prefill_chunk(scheduler, state, n=2, mixed_forward=forward)

    assert calls == []
    assert len(scheduler._fusion_mixed_state["prefill_rows"]) == 1
    assert len(scheduler._fusion_mixed_state["prefill_work"]) == 1
    assert scheduler._fusion_mixed_state["prefill_work"][0]["state"] is state
    assert scheduler._fusion_mixed_state["prefill_work"][0]["n"] == 2
    assert scheduler._fusion_mixed_state["prefill_tokens"] == 2
    assert state.tokens_remaining.shape[1] == 0
    assert state.tokens_processed == 2
    scheduler.model.assert_not_called()


def test_scheduler_step_aborts_prefill_before_mixed_selection(monkeypatch):
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    scheduler = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            prefill_step_size=4,
            chunked_prefill=True,
            paged_cache_block_size=0,
        ),
    )
    request = Request(
        request_id="aborted-prefill",
        prompt=list(range(20)),
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = list(range(20))
    request.num_prompt_tokens = 20
    request.remaining_tokens = list(range(20))
    scheduler.requests[request.request_id] = request
    assert scheduler.abort_request(request.request_id)
    scheduler.prefilling.append(request)
    scheduler._prefill_states[request.request_id] = _PrefillState(
        request=request,
        cache=[],
        tokens_remaining=mx.zeros((1, 19), dtype=mx.int32),
        last_token=[19],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=20,
    )
    selected = []
    monkeypatch.setattr(
        sched_batch,
        "_mixed_decode_rows",
        lambda current: selected.append(current) or None,
    )

    output = _step_impl(scheduler)

    assert output.scheduled_request_ids == []
    assert request.request_id not in scheduler.requests
    assert request.request_id not in scheduler._prefill_states
    assert list(scheduler.prefilling) == []
    assert selected == []


def test_mixed_prefill_chunk_raises_for_pending_abort():
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 4
    scheduler.config.max_num_batched_tokens = 8
    scheduler._pending_abort_ids = {"aborted"}
    scheduler.uid_to_request_id = {7: "aborted"}
    scheduler._check_pending_aborts_for_uids = lambda uids: [
        uid
        for uid in uids
        if scheduler.uid_to_request_id.get(uid) in scheduler._pending_abort_ids
    ]
    scheduler._adaptive_chunk_size = lambda n, **kwargs: n
    scheduler._fusion_mixed_state = {
        "decode_rows": 1,
        "prefill_rows": [],
        "prefill_tokens": 0,
        "prefill_work": [],
    }
    state = MagicMock()
    state.request.request_id = "aborted"
    state.request.batch_uid = 7
    state.boundary_enabled = False
    state.block_size = 0
    state._adaptive_chunk_size = lambda n, **kwargs: n
    state.tokens_remaining = mx.array([[11, 17, 19, 23]])
    state.tokens_processed = 2

    with pytest.raises(_PrefillAbortedError) as exc_info:
        _step_prefill_chunk(scheduler, state, n=2, mixed_forward=lambda n: None)

    assert exc_info.value.aborted_uids == [7]
    assert exc_info.value.processed_tokens == 2
    assert scheduler._fusion_mixed_state["prefill_rows"] == []
    assert state.tokens_processed == 2
    assert state.tokens_remaining.shape[1] == 4
    scheduler.model.assert_not_called()


def test_mixed_prefill_boundary_snapshot_runs_after_forward():
    mx.random.seed(41)
    model = _tiny_model()
    model.eval()
    scheduler = MagicMock()
    scheduler.model = model
    scheduler.config.prefill_step_size = 4
    scheduler.config.max_num_batched_tokens = 8
    scheduler.config.model_name = "tiny-test"
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler.config.kv_disk_checkpoint_interval = 256
    scheduler._fusion_mixed_fallback = False
    scheduler._turboquant_kv_bits = None
    scheduler._vlm_mtp_active = False
    scheduler._memory_limit_bytes = 0
    scheduler._max_chunked_prefill_cache_bytes.return_value = None
    scheduler._has_checkpointed_prefills.return_value = False
    scheduler._vlm_uses_mrope.return_value = False
    scheduler._paged_cache_enabled.return_value = False
    scheduler._uses_quantized_kv_cache.return_value = False
    scheduler._is_quantized_cache.return_value = False
    scheduler._has_heterogeneous_layers.return_value = False
    scheduler._unsupported_rope_cache.return_value = False
    scheduler._memory_turboquant_active.return_value = False
    scheduler._uses_turboquant_kv.return_value = False
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: n
    scheduler._stream = mx.default_stream(mx.default_device())
    scheduler._commit_mixed_decode_rows = lambda: _commit_mixed_decode_rows(scheduler)
    generation = MagicMock()
    generation.uids = [21]
    generation.model = model
    generation.logits_processors = [[]]
    generation.samplers = [None]
    generation._next_tokens = mx.array([13])
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    scheduler.batch_generator._generation_batch = generation
    state = MagicMock()
    state.request.request_id = "boundary"
    state.request.cached_tokens = 0
    state.request.prefill_oom_retries = 0
    state.cache = _cache_from_tokens(model, [1, 3])
    state.tokens_remaining = mx.array([[5, 7]])
    state.tokens_processed = 0
    state.base_size = 2
    state.total_length = 5
    state.boundary_enabled = True
    state.block_size = 2
    state.emitted_boundaries = {}
    snapshots = []

    def record_snapshot(request, cache, total_tokens, **kwargs):
        snapshots.append((cache[0].offset, total_tokens))

    scheduler._emit_prefill_boundary_snapshot.side_effect = record_snapshot

    def execute():
        assert _step_prefill_chunk(scheduler, state, n=2, mixed_forward=lambda n: None)

    assert _run_mixed_prefill_step(scheduler, execute)
    assert state.tokens_processed == 2
    assert state.cache[0].offset == 4
    assert snapshots == [(4, 4)]


def test_mixed_resumed_completion_runs_after_forward(monkeypatch):
    mx.random.seed(43)
    model = _tiny_model()
    model.eval()
    scheduler = MagicMock()
    scheduler.model = model
    scheduler.config.prefill_step_size = 4
    scheduler.config.max_num_batched_tokens = 8
    scheduler.config.model_name = "tiny-test"
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler.config.kv_disk_checkpoint_interval = 256
    scheduler._fusion_mixed_fallback = False
    scheduler._turboquant_kv_bits = None
    scheduler._vlm_mtp_active = False
    scheduler._memory_limit_bytes = 0
    scheduler._max_chunked_prefill_cache_bytes.return_value = None
    scheduler._has_checkpointed_prefills.return_value = False
    scheduler._vlm_uses_mrope.return_value = False
    scheduler._paged_cache_enabled.return_value = False
    scheduler._uses_quantized_kv_cache.return_value = False
    scheduler._is_quantized_cache.return_value = False
    scheduler._has_heterogeneous_layers.return_value = False
    scheduler._unsupported_rope_cache.return_value = False
    scheduler._memory_turboquant_active.return_value = False
    scheduler._uses_turboquant_kv.return_value = False
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: n
    scheduler._stream = mx.default_stream(mx.default_device())
    scheduler._commit_mixed_decode_rows = lambda: _commit_mixed_decode_rows(scheduler)
    scheduler._advance_chunked_prefills = (
        lambda current_scheduled, rejected, mixed_forward=None: (
            sched_batch._advance_chunked_prefills(
                scheduler, current_scheduled, rejected, mixed_forward=mixed_forward
            )
        )
    )
    scheduler._step_prefill_chunk = lambda current, mixed_forward=None: (
        _step_prefill_chunk(scheduler, current, mixed_forward=mixed_forward)
    )
    generation = MagicMock()
    generation.uids = [21]
    generation.model = model
    generation.logits_processors = [[]]
    generation.samplers = [None]
    generation._next_tokens = mx.array([13])
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    scheduler.batch_generator._generation_batch = generation
    request = MagicMock()
    request.request_id = "resumed-final"
    request.cached_tokens = 0
    request.prefill_oom_retries = 0
    request.priority = 0
    state = MagicMock()
    state.request = request
    state.cache = _cache_from_tokens(model, [1, 3])
    state.tokens_remaining = mx.array([[5, 7]])
    state.tokens_processed = 0
    state.base_size = 2
    state.total_length = 5
    state.boundary_enabled = False
    state.block_size = 0
    state.emitted_boundaries = {}
    scheduler.waiting = deque()
    scheduler.prefilling = deque([request])
    scheduler.running = {}
    scheduler._prefill_states = {request.request_id: state}
    scheduled = []
    events = []
    real_forward = sched_batch._mixed_prefill_decode_forward

    def record_forward(*args, **kwargs):
        result = real_forward(*args, **kwargs)
        events.append(("forward", state.cache[0].offset))
        return result

    monkeypatch.setattr(sched_batch, "_mixed_prefill_decode_forward", record_forward)
    scheduler._emit_final_boundary_if_needed.side_effect = lambda current: (
        events.append(("final", current.cache[0].offset))
    )
    scheduler._insert_prefilled_request.side_effect = (
        lambda current_request, current, current_scheduled: (
            current_scheduled.append(current_request),
            events.append(("insert", current.cache[0].offset)),
        )
    )

    def execute():
        scheduler._advance_chunked_prefills(scheduled, [], mixed_forward=lambda n: None)

    assert _run_mixed_prefill_step(scheduler, execute)
    assert events == [("forward", 4), ("final", 4), ("insert", 4)]
    assert scheduled == [request]
    assert request.request_id not in scheduler._prefill_states


def test_mixed_prefill_chunk_reclamps_after_boundary_and_adaptive_sizing():
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 8
    scheduler.config.max_num_batched_tokens = 6
    scheduler.config.model_name = "tiny-test"
    scheduler._memory_limit_bytes = 0
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: 8
    scheduler._stream = mx.default_stream(mx.default_device())
    state = MagicMock()
    state.request.request_id = "request-test"
    state.request.cached_tokens = 0
    state.request.prefill_oom_retries = 0
    state.tokens_remaining = mx.array([[11, 17, 19, 23, 29, 31]])
    state.tokens_processed = 0
    state.emitted_boundaries = {}
    state.boundary_enabled = True
    state.block_size = 4
    state.total_length = 6
    state.base_size = 0
    state.cache = [KVCache(), KVCache()]
    state.cache[0].offset = 4
    state.cache[1].offset = 4
    scheduler._fusion_mixed_state = {
        "decode_rows": 2,
        "prefill_rows": [],
        "prefill_tokens": 1,
        "prefill_work": [],
    }
    calls = []

    _step_prefill_chunk(scheduler, state, n=4, mixed_forward=calls.append)

    assert calls == []
    assert len(scheduler._fusion_mixed_state["prefill_rows"]) == 1
    assert state.tokens_processed == 3
    assert state.tokens_remaining.shape[1] == 3
    assert 2 + scheduler._fusion_mixed_state["prefill_tokens"] == 6
    scheduler.model.assert_not_called()


def test_mixed_prefill_chunk_defers_when_decode_uses_whole_budget():
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 4
    scheduler.config.max_num_batched_tokens = 2
    scheduler._fusion_mixed_state = {
        "decode_rows": 2,
        "prefill_rows": [],
        "prefill_tokens": 0,
    }
    state = MagicMock()
    state.tokens_remaining = mx.array([[11, 17, 19, 23]])
    state.tokens_processed = 0
    calls = []

    done = _step_prefill_chunk(scheduler, state, n=4, mixed_forward=calls.append)

    assert done is False
    assert calls == []
    assert state.tokens_processed == 0
    assert state.tokens_remaining.shape[1] == 4


def test_mixed_new_prefill_completion_runs_after_forward(monkeypatch):
    from fusion_mlx.scheduler.sched_schedule import _schedule_waiting

    mx.random.seed(53)
    model = _tiny_model()
    model.eval()
    scheduler = MagicMock()
    scheduler.model = model
    scheduler.config.prefill_step_size = 4
    scheduler.config.max_num_batched_tokens = 8
    scheduler.config.model_name = "tiny-test"
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler.config.kv_disk_checkpoint_interval = 256
    scheduler._fusion_mixed_fallback = False
    scheduler._turboquant_kv_bits = None
    scheduler._vlm_mtp_active = False
    scheduler._memory_limit_bytes = 0
    scheduler._max_chunked_prefill_cache_bytes.return_value = None
    scheduler._has_checkpointed_prefills.return_value = False
    scheduler._vlm_uses_mrope.return_value = False
    scheduler._paged_cache_enabled.return_value = False
    scheduler._uses_quantized_kv_cache.return_value = False
    scheduler._is_quantized_cache.return_value = False
    scheduler._has_heterogeneous_layers.return_value = False
    scheduler._unsupported_rope_cache.return_value = False
    scheduler._memory_turboquant_active.return_value = False
    scheduler._uses_turboquant_kv.return_value = False
    scheduler._adaptive_chunk_size.side_effect = lambda n, **kwargs: n
    scheduler._stream = mx.default_stream(mx.default_device())
    scheduler._commit_mixed_decode_rows = lambda: _commit_mixed_decode_rows(scheduler)
    scheduler.config.chunked_prefill = True
    scheduler.prefilling = []
    scheduler.running = {}
    scheduler._prefill_states = {}
    scheduler._num_admitted_requests.return_value = 0
    scheduler._effective_max_num_seqs.return_value = 1
    scheduler._admission_paused = False
    scheduler._store_cache_gate = None
    scheduler._pending_async_removes = []
    scheduler._prefill_memory_guard = False
    scheduler._admission_guard_should_shed.return_value = False
    scheduler._should_defer_for_cache_freshness.return_value = False
    scheduler.config.policy = "fcfs"
    scheduler._specprefill_active_request_id = None
    scheduler._is_harmony_model = False
    scheduler._detect_needs_think_prefix.return_value = False
    scheduler._preflight_memory_check.return_value = None
    scheduler._build_sampler_and_processors.return_value = (None, [])
    scheduler._validate_cache.return_value = True
    scheduler._try_specprefill_scoring.side_effect = lambda current: None
    request = MagicMock()
    request.request_id = "new"
    request.prompt_token_ids = list(range(9000))
    request.num_prompt_tokens = 9000
    request.remaining_tokens = list(range(9000))
    request.prompt_cache = None
    request.kv_resume_seeded = False
    request.cached_tokens = 0
    request.vlm_inputs_embeds = None
    request.specprefill_indices = None
    request.generation_started_at = None
    request._spec_prefill_deferred = False
    request.sampling_params = MagicMock()
    scheduler._decide_spec_method.return_value = None
    scheduler.waiting = deque([request])
    scheduler._sched_tick_last = 0.0
    scheduler._prepare_prefix_cache_for_request.side_effect = lambda current: None
    generation = MagicMock()
    generation.uids = [21]
    generation.model = model
    generation.logits_processors = [[]]
    generation.samplers = [None]
    generation._next_tokens = mx.array([13])
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    scheduler.batch_generator._generation_batch = generation
    scheduler._ensure_batch_generator.side_effect = lambda sampling: None
    scheduler._ensure_batch_generator = lambda sampling: None
    events = []
    state = MagicMock()
    state.request = request
    state.cache = _cache_from_tokens(model, [1, 3])
    state.tokens_remaining = mx.array([[5, 7]])
    state.tokens_processed = 0
    state.base_size = 2
    state.total_length = 4
    state.boundary_enabled = False
    state.block_size = 2
    state.emitted_boundaries = {}
    scheduler._begin_prefill.side_effect = lambda current_request, tokens, cache: state

    real_forward = sched_batch._mixed_prefill_decode_forward

    def record_forward(*args, **kwargs):
        result = real_forward(*args, **kwargs)
        events.append(("forward", state.cache[0].offset))
        return result

    monkeypatch.setattr(sched_batch, "_mixed_prefill_decode_forward", record_forward)
    scheduler._emit_final_boundary_if_needed.side_effect = lambda current: (
        events.append(("final", current.cache[0].offset))
    )
    scheduler._insert_prefilled_request.side_effect = (
        lambda current_request, current, current_scheduled: (
            current_scheduled.append(current_request),
            events.append(("insert", current.cache[0].offset)),
        )
    )
    scheduler._step_prefill_chunk = lambda current, mixed_forward=None: (
        _step_prefill_chunk(scheduler, current, mixed_forward=mixed_forward)
    )
    scheduler._schedule_waiting = lambda mixed_forward=None: _schedule_waiting(
        scheduler, mixed_forward=mixed_forward
    )

    def execute():
        scheduler._schedule_waiting(mixed_forward=lambda n: None)

    assert _run_mixed_prefill_step(scheduler, execute)
    assert events == [("forward", 4), ("final", 4), ("insert", 4)]
    assert request.request_id not in scheduler._prefill_states


def _cost_gate_scheduler(model, remaining_tokens, prefill_step_size=2048):
    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    scheduler = MagicMock()
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler.config.prefill_step_size = prefill_step_size
    scheduler._fusion_mixed_fallback = False
    scheduler._vlm_mtp_active = False
    generation = MagicMock()
    generation.model = model
    generation.uids = [21]
    generation.logits_processors = [[]]
    generation.samplers = [None]
    generation._next_tokens = mx.array([13])
    generation.prompt_cache = [
        BatchKVCache.merge([_cache_from_tokens(model, [2, 4])[layer]])
        for layer in range(len(model.layers))
    ]
    scheduler.batch_generator._generation_batch = generation
    prefill_request = Request(
        request_id="costgate",
        prompt=[1, 3, 5],
        sampling_params=SamplingParams(max_tokens=8, temperature=0.0),
    )
    prefill_request.prompt_token_ids = prefill_request.prompt
    prefill_request.num_prompt_tokens = len(prefill_request.prompt)
    prefill_request.remaining_tokens = []
    prefill_request.status = RequestStatus.WAITING
    state = _PrefillState(
        request=prefill_request,
        cache=_cache_from_tokens(model, [1, 3]),
        tokens_remaining=mx.array([list(range(remaining_tokens))]),
        last_token=[5],
        tokens_processed=0,
        base_size=2,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=remaining_tokens + 3,
        sampler=greedy_sampler,
        sm=StopSequences([]),
        per_row_lps=[],
    )
    scheduler.prefilling = deque([prefill_request])
    scheduler._prefill_states = {prefill_request.request_id: state}
    scheduler.requests[prefill_request.request_id] = prefill_request
    return scheduler


def test_mixed_decode_selection_declines_large_chunk_padding_waste():
    mx.random.seed(41)
    model = _tiny_model()
    scheduler = _cost_gate_scheduler(model, remaining_tokens=2048)
    assert _mixed_decode_rows(scheduler) is None


def test_mixed_decode_selection_merges_small_chunk_within_waste_budget():
    mx.random.seed(41)
    model = _tiny_model()
    scheduler = _cost_gate_scheduler(model, remaining_tokens=64)
    selected = _mixed_decode_rows(scheduler)
    assert selected is not None
    assert selected[1] and len(selected[1]) == 1


def test_padding_waste_includes_uneven_prefill_row_padding():
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 2048
    requests = []
    for rid, remaining in (("r1", 2048), ("r2", 100)):
        request = Request(
            request_id=rid,
            prompt=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
        )
        request.prompt_token_ids = request.prompt
        state = _PrefillState(
            request=request,
            cache=[KVCache()],
            tokens_remaining=mx.array([list(range(remaining))]),
            last_token=[3],
            tokens_processed=0,
            base_size=0,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=remaining + 3,
            sampler=None,
            sm=None,
            per_row_lps=[],
        )
        requests.append((request, state))
    scheduler._prefill_states = {r.request_id: s for r, s in requests}
    scheduler.prefilling = deque(r for r, _ in requests)
    scheduler.waiting = deque()

    waste = sched_batch._mixed_padding_waste_positions(scheduler, 1)
    assert waste == (2048 - 1) + (2048 - 2048) + (2048 - 100)


def test_padding_waste_fails_visible_on_invalid_step_size():
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = "2048"
    scheduler.prefilling = deque()
    scheduler.waiting = deque()
    assert sched_batch._mixed_padding_waste_positions(scheduler, 2) is None


def test_run_mixed_prefill_step_abort_does_not_latch_fallback(monkeypatch):
    from mlx_lm.models.cache import KVCache

    scheduler = MagicMock()
    scheduler.config.spec_decode = "none"
    scheduler.config.kv_cache_turboquant = False
    scheduler._fusion_mixed_fallback = False
    scheduler._vlm_mtp_active = False
    scheduler._fusion_mixed_state = None
    scheduler._fusion_mixed_generation = None
    request = Request(
        request_id="abort-race",
        prompt=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
    )
    request.prompt_token_ids = request.prompt
    state = _PrefillState(
        request=request,
        cache=[KVCache()],
        tokens_remaining=mx.array([[1, 2, 3]]),
        last_token=[3],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=6,
        sampler=None,
        sm=None,
        per_row_lps=[],
    )
    scheduler.prefilling = deque([request])
    scheduler._prefill_states = {request.request_id: state}
    monkeypatch.setattr(
        sched_batch,
        "_mixed_decode_rows",
        lambda self: (mx.array([[1]]), [KVCache()]),
    )
    monkeypatch.setattr(sched_batch, "_mixed_prefill_plan", lambda *a, **k: [])

    def aborted_execute():
        raise _PrefillAbortedError([], 0)

    with pytest.raises(_PrefillAbortedError):
        _run_mixed_prefill_step(scheduler, aborted_execute)
    assert scheduler._fusion_mixed_fallback is False


def test_admitted_prefill_with_unsupported_cache_declines_step(monkeypatch):
    class FakeCache(KVCache):
        pass

    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    mx.random.seed(43)
    model = _tiny_model()
    real = _cache_from_tokens(model, [1, 3])
    fake = []
    for cache in real:
        replica = FakeCache()
        replica.keys = cache.keys
        replica.values = cache.values
        replica.offset = cache.offset
        fake.append(replica)
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 2048
    scheduler.config.max_num_batched_tokens = 65536
    scheduler.model = MagicMock(return_value=MagicMock())
    request = Request(
        request_id="admitted",
        prompt=[1, 3, 5],
        sampling_params=SamplingParams(max_tokens=8, temperature=0.0),
    )
    request.prompt_token_ids = request.prompt
    state = _PrefillState(
        request=request,
        cache=fake,
        tokens_remaining=mx.array([[7, 9, 11]]),
        last_token=[5],
        tokens_processed=0,
        base_size=2,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=6,
        sampler=greedy_sampler,
        sm=StopSequences([]),
        per_row_lps=[],
    )
    mixed_state = {
        "decode_rows": 1,
        "prefill_tokens": 0,
        "prefill_rows": [],
        "prefill_work": [],
        "completed": [],
        "scheduled": [],
    }
    scheduler._fusion_mixed_state = mixed_state
    scheduler._prefill_states = {request.request_id: state}
    scheduler._adaptive_chunk_size = lambda n, **kwargs: n
    scheduler._memory_limit_bytes = 0
    monkeypatch.setattr(sched_batch, "_block_drafter_for", lambda model: None)
    monkeypatch.setattr(sched_batch, "_finish_prefill_chunk", lambda *a, **k: True)
    scheduler._fusion_mixed_decline_counts = {}
    scheduler._log_mixed_decline = MagicMock(
        side_effect=lambda reason, **kw: sched_batch._log_mixed_decline(
            scheduler, reason, **kw
        )
    )

    assert _step_prefill_chunk(scheduler, state, mixed_forward=lambda n: None)
    assert mixed_state["prefill_rows"] == []
    assert any(
        key.startswith("unsupported admitted prefill cache")
        for key in scheduler._fusion_mixed_decline_counts
    )


def test_mixed_chunk_clamp_keeps_block_alignment(monkeypatch):
    from mlx_lm.generate import StopSequences
    from mlx_lm.sample_utils import greedy_sampler

    mx.random.seed(43)
    model = _tiny_model()
    cache = _cache_from_tokens(model, [1, 3])
    scheduler = MagicMock()
    scheduler.config.prefill_step_size = 2048
    scheduler.config.max_num_batched_tokens = 65536
    request = Request(
        request_id="aligned",
        prompt=[1, 3, 5],
        sampling_params=SamplingParams(max_tokens=8, temperature=0.0),
    )
    request.prompt_token_ids = request.prompt
    state = _PrefillState(
        request=request,
        cache=cache,
        tokens_remaining=mx.array([list(range(2048))]),
        last_token=[5],
        tokens_processed=0,
        base_size=2,
        emitted_boundaries={},
        boundary_enabled=True,
        block_size=64,
        total_length=2051,
        sampler=greedy_sampler,
        sm=StopSequences([]),
        per_row_lps=[],
    )
    mixed_state = {
        "decode_rows": 1,
        "prefill_tokens": 64000,
        "prefill_rows": [],
        "prefill_work": [],
        "completed": [],
        "scheduled": [],
    }
    scheduler._fusion_mixed_state = mixed_state
    scheduler._adaptive_chunk_size = lambda n, **kwargs: n
    scheduler._memory_limit_bytes = 0
    monkeypatch.setattr(sched_batch, "_block_drafter_for", lambda model: None)

    result = _step_prefill_chunk(scheduler, state, mixed_forward=lambda n: None)
    assert state.tokens_processed == 1472
    assert state.tokens_processed % 64 == 0
    assert mixed_state["prefill_tokens"] == 64000 + 1472
    assert len(mixed_state["prefill_rows"]) == 1
    assert result is (state.tokens_remaining.shape[1] == 0)


def test_make_mask_guard_rejects_window_and_mismatched_length():
    mask = object()
    make_mask = sched_batch._mixed_make_mask_factory(mask, 16)
    assert make_mask(16) is mask
    with pytest.raises(RuntimeError):
        make_mask(8)
    with pytest.raises(RuntimeError):
        make_mask(16, window_size=4)


def test_kill_switch_env_disables_mixed_decode_rows(monkeypatch):
    scheduler = MagicMock()
    scheduler._fusion_mixed_fallback = False
    scheduler._log_mixed_decline = MagicMock()
    monkeypatch.setenv("FUSION_MLX_MIXED_PREFILL_DECODE", "0")
    assert _mixed_decode_rows(scheduler) is None
    assert any(
        "FUSION_MLX_MIXED_PREFILL_DECODE" in str(call.args)
        for call in scheduler._log_mixed_decline.call_args_list
    )


def test_decline_without_merge_possible_is_not_counted():
    scheduler = MagicMock()
    scheduler._step_profile = {"mixed_declines": 0}
    scheduler._fusion_mixed_decline_counts = {}
    sched_batch._log_mixed_decline(
        scheduler,
        "no eligible prefill (prefilling=0 waiting=3)",
        merge_possible=False,
    )
    assert scheduler._step_profile["mixed_declines"] == 0
    sched_batch._log_mixed_decline(scheduler, "merge cost gate: padding waste")
    assert scheduler._step_profile["mixed_declines"] == 1
