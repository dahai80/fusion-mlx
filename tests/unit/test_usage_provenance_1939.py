# RFC-012 follow-up (#1939): provenance threading, GPU-timing audit leg,
# explicit streaming null marker, serving-side usage clamps.

import json
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from fusion_mlx.api.adapters.base import InternalResponse, StreamChunk
from fusion_mlx.api.adapters.openai import OpenAIAdapter
from fusion_mlx.api.openai_models import ChatCompletionRequest, Usage
from fusion_mlx.usage_audit import append_usage_record, audit_from_completion_summary


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test", messages=[{"role": "user", "content": "hi"}]
    )


class TestAbortProvenance:
    def test_non_stream_abort_reports_partial(self):
        adapter = OpenAIAdapter()
        response = InternalResponse(
            text="partial answer",
            finish_reason="abort",
            prompt_tokens=100,
            completion_tokens=7,
        )
        out = adapter.format_response(response, _request())
        assert out.usage is not None
        assert out.usage.provenance == "partial"

    def test_non_stream_stop_reports_final(self):
        adapter = OpenAIAdapter()
        response = InternalResponse(
            text="done", finish_reason="stop", prompt_tokens=100, completion_tokens=5
        )
        out = adapter.format_response(response, _request())
        assert out.usage is not None
        assert out.usage.provenance == "final"

    def test_stream_abort_usage_reports_partial(self):
        adapter = OpenAIAdapter()
        chunk = StreamChunk(
            text="",
            finish_reason="abort",
            is_last=True,
            prompt_tokens=100,
            completion_tokens=3,
        )
        raw = adapter.format_stream_chunk(chunk, _request())
        payload = json.loads(raw.removeprefix("data: ").strip())
        assert payload["usage"]["provenance"] == "partial"

    def test_stream_stop_usage_reports_final(self):
        adapter = OpenAIAdapter()
        chunk = StreamChunk(
            text="",
            finish_reason="stop",
            is_last=True,
            prompt_tokens=100,
            completion_tokens=3,
        )
        raw = adapter.format_stream_chunk(chunk, _request())
        payload = json.loads(raw.removeprefix("data: ").strip())
        assert payload["usage"]["provenance"] == "final"


class TestStreamingExplicitNull:
    def test_final_usage_keeps_gpu_wall_null_marker(self):
        # exclude_none must not erase the explicit missing marker: the wire
        # carries gpu_wall_seconds: null, not field absence.
        adapter = OpenAIAdapter()
        chunk = StreamChunk(
            text="",
            finish_reason="stop",
            is_last=True,
            prompt_tokens=100,
            completion_tokens=3,
        )
        raw = adapter.format_stream_chunk(chunk, _request())
        payload = json.loads(raw.removeprefix("data: ").strip())
        assert "usage" in payload
        assert payload["usage"]["gpu_wall_seconds"] is None

    def test_non_final_chunk_has_no_usage(self):
        adapter = OpenAIAdapter()
        chunk = StreamChunk(text="hello", is_first=True)
        raw = adapter.format_stream_chunk(chunk, _request())
        payload = json.loads(raw.removeprefix("data: ").strip())
        assert "usage" not in payload


class TestServingClamps:
    def test_non_stream_cached_tokens_clamped(self):
        adapter = OpenAIAdapter()
        response = InternalResponse(
            text="done",
            finish_reason="stop",
            prompt_tokens=50,
            completion_tokens=5,
            cached_tokens=999,
        )
        out = adapter.format_response(response, _request())
        assert out.usage.prompt_tokens_details.cached_tokens <= 50

    def test_stream_cached_tokens_clamped(self):
        adapter = OpenAIAdapter()
        chunk = StreamChunk(
            text="",
            finish_reason="stop",
            is_last=True,
            prompt_tokens=50,
            completion_tokens=5,
            cached_tokens=999,
        )
        raw = adapter.format_stream_chunk(chunk, _request())
        payload = json.loads(raw.removeprefix("data: ").strip())
        assert payload["usage"]["prompt_tokens_details"]["cached_tokens"] <= 50


@dataclass
class _FakeOutput:
    request_id: str = "req-1"
    prompt_tokens: int = 100
    completion_tokens: int = 10
    cached_tokens: int = 40
    finish_reason: str = "stop"
    cache_source: str = "paged_prefix"
    generation_duration_s: float = 1.25


class TestAuditGpuTiming:
    def test_audit_record_carries_gpu_leg_and_basis(self, tmp_path, monkeypatch):
        monkeypatch.setattr("fusion_mlx.usage_audit._USAGE_DIR", tmp_path)
        import time as _t

        with patch("fusion_mlx.usage_audit.time") as fake_time:
            fake_time.monotonic.return_value = 12.0
            fake_time.time = _t.time
            req = _FakeOutput()
            req.arrival_time = 10.0
            audit_from_completion_summary(req, _FakeOutput(), "test-model")
        rec = json.loads(next(iter(tmp_path.glob("usage-*.jsonl"))).read_text().strip())
        assert rec["gpu_timing_s"] == 1.25
        assert rec["gpu_timing_basis"] == "generation_loop_wall"
        assert rec["duration_basis"] == "arrival_wall"

    def test_audit_gpu_marker_null_when_not_instrumented(self, tmp_path, monkeypatch):
        monkeypatch.setattr("fusion_mlx.usage_audit._USAGE_DIR", tmp_path)
        append_usage_record(
            model="m",
            prompt_tokens=10,
            completion_tokens=2,
            cached_tokens=0,
            duration_s=0.5,
            finish_reason="stop",
        )
        rec = json.loads(next(iter(tmp_path.glob("usage-*.jsonl"))).read_text().strip())
        assert rec["gpu_timing_s"] is None
        assert rec["gpu_timing_basis"] == "unknown"

    def test_audit_cached_tokens_clamped(self, tmp_path, monkeypatch):
        monkeypatch.setattr("fusion_mlx.usage_audit._USAGE_DIR", tmp_path)
        append_usage_record(
            model="m",
            prompt_tokens=10,
            completion_tokens=2,
            cached_tokens=500,
            duration_s=0.5,
            finish_reason="stop",
        )
        rec = json.loads(next(iter(tmp_path.glob("usage-*.jsonl"))).read_text().strip())
        assert rec["cached_tokens"] == 10


class TestReopenedBounds:
    # 2026-12-15 audit: reasoning/completion upper clamp and nonnegative
    # bounds were still missing at the final serving boundary.

    def test_stream_reasoning_clamped_to_completion(self):
        adapter = OpenAIAdapter()
        chunk = StreamChunk(
            text="",
            finish_reason="stop",
            is_last=True,
            prompt_tokens=100,
            completion_tokens=4,
            reasoning_tokens=1000,
        )
        raw = adapter.format_stream_chunk(chunk, _request())
        payload = json.loads(raw.removeprefix("data: ").strip())
        details = payload["usage"]["completion_tokens_details"]
        assert details["reasoning_tokens"] == 4

    def test_stream_negative_reasoning_clamped_to_zero(self):
        adapter = OpenAIAdapter()
        chunk = StreamChunk(
            text="",
            finish_reason="stop",
            is_last=True,
            prompt_tokens=100,
            completion_tokens=4,
            reasoning_tokens=-3,
        )
        raw = adapter.format_stream_chunk(chunk, _request())
        payload = json.loads(raw.removeprefix("data: ").strip())
        # RFC-012 convention: absent split is omitted, never reported as 0.
        assert "completion_tokens_details" not in payload["usage"]

    def test_stamp_reasoning_split_clamps_tokenizer_overwrite(self):
        # The chat.py post-adapter overwrite with the exact tokenizer count
        # must stay inside 0..completion_tokens.
        from fusion_mlx.api.openai.chat import _stamp_reasoning_split

        class _Tok:
            def encode(self, text):
                return [0] * 1000

        adapter = OpenAIAdapter()
        response = InternalResponse(
            text="done",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=4,
        )
        resp = adapter.format_response(response, _request())
        internal = SimpleNamespace(reasoning_content="thinking text")
        engine = SimpleNamespace(_tokenizer=_Tok())
        _stamp_reasoning_split(resp, internal, engine)
        assert resp.usage.completion_tokens_details.reasoning_tokens == 4

    def test_stamp_reasoning_split_leaves_existing_details_without_text(self):
        from fusion_mlx.api.openai.chat import _stamp_reasoning_split
        from fusion_mlx.api.openai_models import CompletionTokensDetails

        adapter = OpenAIAdapter()
        response = InternalResponse(
            text="done",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=4,
        )
        resp = adapter.format_response(response, _request())
        resp.usage.completion_tokens_details = CompletionTokensDetails(
            reasoning_tokens=2
        )
        internal = SimpleNamespace(reasoning_content=None)
        engine = SimpleNamespace(_tokenizer=None)
        _stamp_reasoning_split(resp, internal, engine)
        assert resp.usage.completion_tokens_details.reasoning_tokens == 2

    def test_usage_negative_tokens_clamped(self):
        u = Usage(prompt_tokens=-1, completion_tokens=4)
        assert u.prompt_tokens == 0
        assert u.completion_tokens == 4
        assert u.total_tokens == 4

    def test_usage_negative_completion_clamped(self):
        u = Usage(prompt_tokens=10, completion_tokens=-2)
        assert u.completion_tokens == 0
        assert u.total_tokens == 10

    def test_audit_negative_tokens_clamped(self, tmp_path, monkeypatch):
        monkeypatch.setattr("fusion_mlx.usage_audit._USAGE_DIR", tmp_path)
        append_usage_record(
            model="m",
            prompt_tokens=-1,
            completion_tokens=-5,
            cached_tokens=-5,
            duration_s=0.5,
            finish_reason="stop",
        )
        rec = json.loads(next(iter(tmp_path.glob("usage-*.jsonl"))).read_text().strip())
        assert rec["prompt_tokens"] == 0
        assert rec["completion_tokens"] == 0
        assert rec["cached_tokens"] == 0
        assert rec["total_tokens"] == 0
