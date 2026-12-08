# RFC-012 stage 1a (#1915): per-request usage provenance.
# Contract: docs/contracts (fusion-harness) — every request path yields
# provenance or an explicit missing marker, never a silent zero.

import json
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from fusion_mlx.api.openai.streaming import _split_reasoning_tokens
from fusion_mlx.usage_audit import append_usage_record, audit_cancelled_request


@dataclass
class FakeAbortedRequest:
    request_id: str = "req-x"
    num_prompt_tokens: int = 4000
    num_output_tokens: int = 120
    cached_tokens: int = 1000
    arrival_time: float = 1.0
    cache_source: str = "paged_prefix"


def test_aborted_request_leaves_lower_bound_audit(tmp_path, monkeypatch):
    # Cancel path must produce usage evidence with finish_reason=cancelled —
    # the known lower bound, never a silent zero.
    monkeypatch.setattr("fusion_mlx.usage_audit._USAGE_DIR", tmp_path)
    import time as _t

    with patch("fusion_mlx.usage_audit.time") as fake_time:
        fake_time.monotonic.return_value = 11.0
        fake_time.time = _t.time
        audit_cancelled_request(FakeAbortedRequest(), "test-model")
    files = list(tmp_path.glob("usage-*.jsonl"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text().strip())
    assert rec["finish_reason"] == "cancelled"
    assert rec["provenance"] == "partial"
    assert rec["prompt_tokens"] == 4000
    assert rec["completion_tokens"] == 120
    assert rec["cached_tokens"] == 1000
    assert rec["cache_source"] == "paged_prefix"
    assert rec["duration_s"] == pytest.approx(10.0, abs=0.01)


def test_aborted_audit_never_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("fusion_mlx.usage_audit._USAGE_DIR", tmp_path)
    broken = FakeAbortedRequest()
    broken.arrival_time = None  # type: ignore[assignment]
    audit_cancelled_request(broken, "m")  # must not raise
    recs = [json.loads(f.read_text().strip()) for f in tmp_path.glob("usage-*.jsonl")]
    assert len(recs) == 1
    assert recs[0]["completion_tokens"] == 120


def test_audit_record_carries_cache_source(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.usage_audit._USAGE_DIR", tmp_path)
    append_usage_record(
        model="m",
        prompt_tokens=100,
        completion_tokens=10,
        cached_tokens=50,
        duration_s=1.0,
        finish_reason="stop",
        request_id="r1",
        cache_source="content_warm_start",
    )
    rec = json.loads(next(tmp_path.glob("usage-*.jsonl")).read_text().strip())
    assert rec["cache_source"] == "content_warm_start"


def test_split_reasoning_tokens_no_double_count():
    # R + O always equals completion: O = completion - R by construction.
    for completion in (0, 1, 500, 10000):
        for r_chars, c_chars in ((0, 0), (300, 200), (5000, 10), (1, 9999)):
            r = _split_reasoning_tokens(completion, r_chars, c_chars)
            if completion <= 0:
                assert r is None
            else:
                assert 0 <= r <= completion


def test_split_reasoning_tokens_zero_when_no_reasoning():
    assert _split_reasoning_tokens(500, 0, 800) == 0


def test_request_output_usage_includes_cached():
    from fusion_mlx.request import RequestOutput

    out = RequestOutput(
        request_id="r",
        prompt_tokens=1000,
        completion_tokens=100,
        cached_tokens=800,
    )
    usage = out.usage
    assert usage["cached_tokens"] == 800
    assert usage["prompt_tokens"] - usage["cached_tokens"] == 200


def test_openai_usage_details_roundtrip():
    # Additive 1.1 fields survive a model_dump round-trip and stay absent
    # (exclude_none) when unset — backward compatible for old clients.
    from fusion_mlx.api.openai_models import (
        CompletionTokensDetails,
        PromptTokensDetails,
        Usage,
    )

    u = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        prompt_tokens_details=PromptTokensDetails(
            cached_tokens=80, cache_source="kv_resume_disk"
        ),
        completion_tokens_details=CompletionTokensDetails(
            reasoning_tokens=20, reasoning_tokens_estimated=True
        ),
    )
    d = u.model_dump(exclude_none=True)
    assert d["prompt_tokens_details"]["cache_source"] == "kv_resume_disk"
    assert d["completion_tokens_details"]["reasoning_tokens"] == 20
    assert d["completion_tokens_details"]["reasoning_tokens_estimated"] is True

    plain = Usage(prompt_tokens=10, completion_tokens=5).model_dump(exclude_none=True)
    assert "prompt_tokens_details" not in plain
    assert "completion_tokens_details" not in plain


def test_stream_chunk_provenance_fields_default_unset():
    from fusion_mlx.api.adapters.base import StreamChunk

    c = StreamChunk()
    # 0 = no separable reasoning / uncountable — omitted on the wire, not a
    # silent zero claim. cache_source/generation_duration None = not measured.
    assert c.reasoning_tokens == 0
    assert c.cache_source is None
    assert c.generation_duration is None


def test_request_carries_cache_source_default_cold():
    from fusion_mlx.request import Request

    r = Request(request_id="r", prompt="hi", sampling_params=None)  # type: ignore[arg-type]
    assert r.cache_source == ""
