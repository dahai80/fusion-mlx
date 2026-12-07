# #1890: mid-generation TurboQuant KV conversion silently changed
# generation precision (matched-subset eval 0.812 -> 0.625). These tests
# pin the per-request signal: scheduler flags the request at conversion
# time, the response layer surfaces it (field + x-fusion-kv-quantized
# header), and the FUSION_MLX_KV_TQ_DISABLE escape hatch is registered.
import types

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from fusion_mlx.api.adapters.base import StreamChunk
from fusion_mlx.api.adapters.openai import OpenAIAdapter
from fusion_mlx.api.openai.chat import _attach_kv_quant_signal
from fusion_mlx.api.openai_models import ChatCompletionChunk, ChatCompletionRequest
from fusion_mlx.scheduler.sched_token import _TQ_KV_OUTLIER_KEY_MAX
from fusion_mlx.turboquant_kv import K8V4TurboQuantKVCache


def _stub_scheduler(bits=4.0, mode="k8v4", skip_last=True):
    from fusion_mlx.scheduler.sched_cache import _turboquant_eligible
    from fusion_mlx.scheduler.sched_token import (
        _apply_turboquant_kv_convert,
        _sync_expected_layer_signature,
        _turboquant_kv_outlier_layers,
    )

    s = types.SimpleNamespace()
    s._turboquant_kv_bits = bits
    s._turboquant_kv_mode = mode
    s._turboquant_skip_last = skip_last
    s._model_uses_mla = lambda: False
    s._model_uses_attention_sinks = lambda: False
    s._stream = None
    s._tq_quantized_requests = {}
    s._turboquant_eligible = _turboquant_eligible.__get__(s)
    s._apply_turboquant_kv_convert = _apply_turboquant_kv_convert.__get__(s)
    s._turboquant_kv_outlier_layers = _turboquant_kv_outlier_layers.__get__(s)
    s._sync_expected_layer_signature = _sync_expected_layer_signature.__get__(s)
    return s


def _stub_state(cache, req_id="sig-req"):
    return types.SimpleNamespace(
        cache=cache,
        request=types.SimpleNamespace(
            request_id=req_id,
            kv_cache_quantized_bits=None,
        ),
    )


def _kv_cache(tokens, heads=2, head_dim=8, scale=1.0):
    c = KVCache()
    keys = mx.random.normal((1, heads, tokens, head_dim)) * scale
    values = mx.random.normal((1, heads, tokens, head_dim))
    c.update_and_fetch(keys, values)
    mx.eval(c.state)
    return c


def test_convert_returns_layer_count():
    from fusion_mlx.scheduler.sched_batch import _maybe_early_tq_convert

    s = _stub_scheduler()
    state = _stub_state([_kv_cache(64), _kv_cache(64), _kv_cache(64)])
    _maybe_early_tq_convert(s, state)
    # skip_last keeps the final layer fp16 -> 2 of 3 converted
    assert isinstance(state.cache[0], K8V4TurboQuantKVCache)
    assert isinstance(state.cache[1], K8V4TurboQuantKVCache)
    assert type(state.cache[2]) is KVCache


def test_flag_set_on_early_convert_site():
    from fusion_mlx.scheduler.sched_batch import _maybe_early_tq_convert

    s = _stub_scheduler()
    state = _stub_state([_kv_cache(64)])
    _maybe_early_tq_convert(s, state)
    assert isinstance(state.cache[0], K8V4TurboQuantKVCache)
    assert state.request.kv_cache_quantized_bits == 4.0
    assert s._tq_quantized_requests.get("sig-req") == 4.0


def test_outlier_gate_leaves_request_unflagged():
    from fusion_mlx.scheduler.sched_batch import _maybe_early_tq_convert

    s = _stub_scheduler()
    hot = _kv_cache(64, scale=(_TQ_KV_OUTLIER_KEY_MAX * 10))
    state = _stub_state([hot, _kv_cache(64)])
    _maybe_early_tq_convert(s, state)
    assert type(state.cache[0]) is KVCache
    assert state.request.kv_cache_quantized_bits is None
    assert s._tq_quantized_requests == {}


def test_no_bits_leaves_request_unflagged():
    from fusion_mlx.scheduler.sched_batch import _maybe_early_tq_convert

    s = _stub_scheduler(bits=None)
    state = _stub_state([_kv_cache(64)])
    _maybe_early_tq_convert(s, state)
    assert state.request.kv_cache_quantized_bits is None
    assert s._tq_quantized_requests == {}


def test_request_output_field_default():
    from fusion_mlx.request import Request, RequestOutput

    r = Request(request_id="r1", prompt=[1], sampling_params=None)
    assert r.kv_cache_quantized_bits is None
    ro = RequestOutput(request_id="r1")
    assert ro.kv_cache_quantized_bits is None


def test_attach_kv_quant_signal_nonstreaming():
    gen = types.SimpleNamespace(kv_cache_quantized_bits=4.0)
    resp = {"id": "x"}
    headers = {}
    _attach_kv_quant_signal(resp, headers, gen)
    assert resp["kv_cache_quantized_bits"] == 4.0
    assert headers["x-fusion-kv-quantized"] == "4.0"


def test_attach_kv_quant_signal_noop_when_none():
    gen = types.SimpleNamespace(kv_cache_quantized_bits=None)
    resp = {"id": "x"}
    headers = {}
    _attach_kv_quant_signal(resp, headers, gen)
    assert "kv_cache_quantized_bits" not in resp
    assert "x-fusion-kv-quantized" not in headers


def test_stream_chunk_field_default():
    c = StreamChunk()
    assert c.kv_cache_quantized_bits is None


def _req():
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )


def test_final_chunk_serializes_kv_bits():
    adapter = OpenAIAdapter()
    chunk = StreamChunk(is_last=True, finish_reason="stop", kv_cache_quantized_bits=4.0)
    raw = adapter.format_stream_chunk(chunk, _req())
    assert '"kv_cache_quantized_bits":4.0' in raw


def test_final_chunk_omits_kv_bits_when_none():
    adapter = OpenAIAdapter()
    chunk = StreamChunk(is_last=True, finish_reason="stop")
    raw = adapter.format_stream_chunk(chunk, _req())
    assert "kv_cache_quantized_bits" not in raw


def test_chunk_model_has_field():
    c = ChatCompletionChunk(id="x", model="m", choices=[])
    assert c.kv_cache_quantized_bits is None
