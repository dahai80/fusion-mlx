# #1915 RFC-012 stage 1a: per-request compute evidence — reasoning token
# split, generation-loop wall seconds with timing basis, gpu_wall_seconds
# missing marker, provenance (final/partial), and the cancelled-request
# usage-audit lower bound.
import json

from fusion_mlx.api.adapters.base import StreamChunk
from fusion_mlx.api.adapters.openai import OpenAIAdapter
from fusion_mlx.api.openai.streaming import _reasoning_token_count
from fusion_mlx.api.openai_models import CompletionTokensDetails, Usage
from fusion_mlx.usage_audit import append_usage_record, audit_cancelled_request


class _StubTokenizer:
    def encode(self, text):
        return text.split()


class _StubEngine:
    _tokenizer = _StubTokenizer()


def test_usage_model_accepts_new_evidence_fields():
    u = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details={"cached_tokens": 80},
        completion_tokens_details=CompletionTokensDetails(reasoning_tokens=30),
        gpu_wall_seconds=None,
        timing_basis="generation_loop_wall",
        provenance="final",
    )
    d = u.model_dump(exclude_none=True)
    assert d["prompt_tokens_details"]["cached_tokens"] == 80
    assert d["completion_tokens_details"]["reasoning_tokens"] == 30
    # explicit missing marker stays in the payload as null
    assert "gpu_wall_seconds" in u.model_dump()
    assert u.model_dump()["gpu_wall_seconds"] is None


def test_usage_model_backward_compatible_with_old_payloads():
    u = Usage.model_validate(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    )
    assert u.completion_tokens_details is None
    assert u.gpu_wall_seconds is None
    assert u.provenance is None


def test_stream_final_chunk_stamps_reasoning_split_and_timing():
    adapter = OpenAIAdapter()
    chunk = StreamChunk(
        text="",
        is_last=True,
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=50,
        cached_tokens=80,
        reasoning_tokens=30,
        generation_duration=1.25,
    )
    frame = adapter.format_stream_chunk(
        chunk, type("R", (), {"model": "m", "logprobs": None})()
    )
    payload = json.loads(frame.removeprefix("data: ").strip())
    usage = payload["usage"]
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 30
    assert usage["generation_duration"] == 1.25
    assert usage["timing_basis"] == "generation_loop_wall"
    assert usage["provenance"] == "final"
    # warm/cold prompt split reported separately; uncached = remainder
    assert usage["prompt_tokens_details"]["cached_tokens"] == 80
    assert (
        usage["prompt_tokens"] - usage["prompt_tokens_details"]["cached_tokens"] == 20
    )


def test_stream_zero_reasoning_tokens_leaves_details_absent():
    adapter = OpenAIAdapter()
    chunk = StreamChunk(
        text="",
        is_last=True,
        finish_reason="stop",
        prompt_tokens=10,
        completion_tokens=5,
        reasoning_tokens=0,
    )
    frame = adapter.format_stream_chunk(
        chunk, type("R", (), {"model": "m", "logprobs": None})()
    )
    payload = json.loads(frame.removeprefix("data: ").strip())
    assert "completion_tokens_details" not in payload["usage"]


def test_reasoning_token_count_uses_engine_tokenizer():
    assert _reasoning_token_count("alpha beta gamma", None, _StubEngine()) == 3
    assert _reasoning_token_count("", None, _StubEngine()) == 0
    # no tokenizer: uncountable split reads as zero and the field is omitted
    assert _reasoning_token_count("alpha beta", None, object()) == 0


class _CancelledRequest:
    arrival_time = 1000.0
    prompt_token_ids = [1, 2, 3, 4, 5]
    output_token_ids = [6, 7]
    cached_tokens = 3


def test_cancelled_request_audits_known_lower_bound(tmp_path, monkeypatch):
    import time as _time

    import fusion_mlx.usage_audit as ua

    monkeypatch.setattr(ua, "_USAGE_DIR", tmp_path)
    monkeypatch.setattr(_time, "monotonic", lambda: 1000.0 + 2.5, raising=False)
    audit_cancelled_request(_CancelledRequest(), "org/model", "req-cancel-1")
    files = list(tmp_path.glob("usage-*.jsonl"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text().splitlines()[0])
    assert rec["finish_reason"] == "cancelled"
    assert rec["provenance"] == "partial"
    # lower bound: tokens generated before the abort, never a silent zero
    assert rec["prompt_tokens"] == 5
    assert rec["completion_tokens"] == 2
    assert rec["cached_tokens"] == 3
    assert rec["total_tokens"] == 7


def test_completed_audit_records_default_to_final_provenance(tmp_path, monkeypatch):
    import fusion_mlx.usage_audit as ua

    monkeypatch.setattr(ua, "_USAGE_DIR", tmp_path)
    append_usage_record(
        model="m",
        prompt_tokens=10,
        completion_tokens=4,
        cached_tokens=0,
        duration_s=1.0,
        finish_reason="stop",
        request_id="r1",
    )
    rec = json.loads(list(tmp_path.glob("usage-*.jsonl"))[0].read_text())
    assert rec["provenance"] == "final"
