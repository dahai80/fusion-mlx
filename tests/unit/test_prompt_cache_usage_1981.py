# SPDX-License-Identifier: Apache-2.0
import json

from fusion_mlx.api.adapters.base import InternalResponse, StreamChunk
from fusion_mlx.api.adapters.openai import OpenAIAdapter
from fusion_mlx.api.cache_usage import (
    log_prompt_cache_usage,
    prompt_cache_usage_fields,
)
from fusion_mlx.api.openai_models import ChatCompletionRequest


def _request():
    return ChatCompletionRequest(
        model="test-model", messages=[{"role": "user", "content": "hello"}]
    )


def test_usage_fields_split_hit_and_miss_without_double_counting():
    fields = prompt_cache_usage_fields(1000, 750)
    assert fields["prompt_cache_hit"] is True
    assert fields["prefix_cache_hit"] is True
    assert fields["prompt_cache_hit_tokens"] == 750
    assert fields["cached_prefix_tokens"] == 750
    assert fields["prompt_cache_miss_tokens"] == 250
    assert (
        fields["prompt_cache_hit_tokens"] + fields["prompt_cache_miss_tokens"] == 1000
    )


def test_usage_fields_clamp_cached_subset():
    fields = prompt_cache_usage_fields(100, 140)
    assert fields["prompt_cache_hit_tokens"] == 100
    assert fields["prompt_cache_miss_tokens"] == 0


def test_cold_request_has_explicit_zero_hit():
    fields = prompt_cache_usage_fields(1000, 0)
    assert fields["prompt_cache_hit"] is False
    assert fields["prefix_cache_hit"] is False
    assert fields["prompt_cache_hit_tokens"] == 0
    assert fields["prompt_cache_miss_tokens"] == 1000


def test_nonstream_response_exposes_cache_fields(caplog):
    response = InternalResponse(
        text="ok",
        request_id="chatcmpl-cache-test",
        prompt_tokens=1000,
        cached_tokens=750,
        completion_tokens=12,
    )
    with caplog.at_level("INFO"):
        payload = (
            OpenAIAdapter()
            .format_response(response, _request())
            .model_dump(exclude_none=True)
        )
    usage = payload["usage"]
    assert usage["prompt_cache_hit_tokens"] == 750
    assert usage["prompt_cache_miss_tokens"] == 250
    assert usage["prefix_cache_hit"] is True
    assert usage["cached_prefix_tokens"] == 750
    assert usage["prompt_tokens_details"]["cached_tokens"] == 750
    assert usage["total_tokens"] == 1012
    assert "request-cache:" in caplog.text
    assert "request_id=chatcmpl-cache-test" in caplog.text
    assert "hit_ratio=0.7500" in caplog.text


def test_stream_final_usage_exposes_cache_fields(caplog):
    chunk = StreamChunk(
        text="",
        is_last=True,
        prompt_tokens=1000,
        cached_tokens=750,
        completion_tokens=12,
        cache_source="paged_prefix",
    )
    with caplog.at_level("INFO"):
        wire = OpenAIAdapter().format_stream_chunk(chunk, _request())
    payload = json.loads(wire.removeprefix("data: ").strip())
    usage = payload["usage"]
    assert usage["prompt_cache_hit"] is True
    assert usage["prompt_cache_hit_tokens"] == 750
    assert usage["prompt_cache_miss_tokens"] == 250
    assert usage["prompt_tokens_details"]["cache_source"] == "paged_prefix"
    assert "stream=True" in caplog.text
    assert "cache_source=paged_prefix" in caplog.text


def test_cache_log_contains_no_prompt_or_completion(caplog):
    with caplog.at_level("INFO"):
        log_prompt_cache_usage(
            request_id="cache-log-test",
            model="test-model",
            prompt_tokens=10,
            cached_tokens=0,
        )
    assert "prompt_cache_hit_tokens=0" in caplog.text
    assert "prompt_cache_miss_tokens=10" in caplog.text
    assert "text=" not in caplog.text
