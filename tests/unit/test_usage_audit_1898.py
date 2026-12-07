# Issue #1898: per-request usage audit JSONL — server-side third-party
# token accounting. Client self-reports proved unreliable (agent-studio
# #866: 23k reported vs 400k+ real).
import json

import pytest

from fusion_mlx import usage_audit


@pytest.fixture
def audit_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(usage_audit, "_USAGE_DIR", tmp_path / "usage")
    return tmp_path / "usage"


def test_append_writes_one_jsonl_line_per_call(audit_dir):
    usage_audit.append_usage_record(
        model="org/model",
        prompt_tokens=21290,
        completion_tokens=300,
        cached_tokens=18735,
        duration_s=9.4,
        finish_reason="stop",
        request_id="r1",
    )
    files = list(audit_dir.glob("usage-*.jsonl"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text().splitlines()[0])
    assert rec["prompt_tokens"] == 21290
    assert rec["cached_tokens"] == 18735
    assert rec["total_tokens"] == 21590
    assert rec["finish_reason"] == "stop"


def test_append_cumulative_lines(audit_dir):
    for i in range(3):
        usage_audit.append_usage_record(
            model="m",
            prompt_tokens=i,
            completion_tokens=1,
            cached_tokens=0,
            duration_s=0.1,
            finish_reason="stop",
        )
    lines = list(audit_dir.glob("usage-*.jsonl"))[0].read_text().splitlines()
    assert len(lines) == 3


def test_disabled_via_env(audit_dir, monkeypatch):
    monkeypatch.setenv("FUSION_MLX_USAGE_AUDIT", "0")
    usage_audit.append_usage_record(
        model="m",
        prompt_tokens=1,
        completion_tokens=1,
        cached_tokens=0,
        duration_s=0.1,
        finish_reason="stop",
    )
    assert not audit_dir.exists()


def test_append_never_raises(audit_dir, monkeypatch):
    # Best-effort contract: audit failure must not fail the request.
    monkeypatch.setattr(usage_audit, "_USAGE_DIR", "/proc/nonexistent-dir/usage")
    usage_audit.append_usage_record(
        model="m",
        prompt_tokens=1,
        completion_tokens=1,
        cached_tokens=0,
        duration_s=0.1,
        finish_reason="stop",
    )


def test_adapter_pulls_fields_off_request_output(audit_dir):
    class _Req:
        arrival_time = 0.0

    class _Out:
        request_id = "r9"
        prompt_tokens = 100
        completion_tokens = 10
        cached_tokens = 80
        finish_reason = "length"

    usage_audit.audit_from_completion_summary(_Req(), _Out(), "org/m")
    rec = json.loads(list(audit_dir.glob("usage-*.jsonl"))[0].read_text())
    assert rec["cached_tokens"] == 80
    assert rec["finish_reason"] == "length"
    assert rec["request_id"] == "r9"
