# SPDX-License-Identifier: Apache-2.0
import time
from types import SimpleNamespace

from fusion_mlx.engine_core import EngineCore
from fusion_mlx.terminal_usage import TerminalUsageRegistry


def _output(prompt=100, completion=12, cached=64, finish="stop"):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_tokens=cached,
        finish_reason=finish,
    )


def test_normal_terminal_usage_and_idempotent_repeat():
    registry = TerminalUsageRegistry()
    registry.start("r1")
    first = registry.finalize("r1", state="completed", output=_output())
    assert first["usage_completeness"] == "exact"
    assert first["total_tokens"] == 112
    assert first["cached_prompt_tokens"] == 64
    again = registry.finalize(
        "r1", state="failed", output=_output(prompt=0, completion=0)
    )
    assert again["usage_sequence"] == first["usage_sequence"]
    assert again["total_tokens"] == 112


def test_length_stop_and_empty_output():
    registry = TerminalUsageRegistry()
    result = registry.finalize(
        "r2", state="length_stopped", output=_output(completion=0, finish="length")
    )
    assert result["usage_completeness"] == "exact"
    assert result["prompt_tokens"] == 100


def test_cancel_before_first_token_is_partial_not_exact_zero():
    registry = TerminalUsageRegistry()
    registry.start("r3")
    result = registry.finalize(
        "r3", state="cancelled", output=_output(completion=0, finish="abort")
    )
    assert result["usage_completeness"] == "partial"
    assert result["state"] == "cancelled"
    assert result["total_tokens"] == 100


def test_scheduler_counts_override_abort_defaults():
    scheduler = SimpleNamespace(
        requests={
            "r4": SimpleNamespace(
                num_prompt_tokens=1000, num_output_tokens=25, cached_tokens=256
            )
        }
    )
    registry = TerminalUsageRegistry(scheduler=scheduler)
    result = registry.finalize(
        "r4", state="cancelled", output=_output(prompt=0, completion=0, cached=0)
    )
    assert result["prompt_tokens"] == 1000
    assert result["completion_tokens"] == 25
    assert result["cached_prompt_tokens"] == 256
    assert result["total_tokens"] == 1025


def test_count_clamps_and_missing_usage_is_unknown():
    registry = TerminalUsageRegistry()
    record = registry.finalize(
        "r5", state="failed", output=_output(prompt=10, completion=2, cached=50)
    )
    assert record["cached_prompt_tokens"] == 10
    unknown = registry.finalize(
        "r6", state="failed", output=SimpleNamespace(finish_reason="error")
    )
    assert unknown["usage_completeness"] == "unknown"
    assert unknown["total_tokens"] is None


def test_pending_expired_and_instance_identity(monkeypatch):
    # Pin the registry's clock: a real 1ms TTL races on a loaded CI host
    # (lookup after finalize can already be past expiry -> KeyError).
    import fusion_mlx.terminal_usage as tu

    class _Clock:
        now = 1_000_000_000.0

        def monotonic(self):
            return _Clock.now

        def time(self):
            return _Clock.now

    clock = _Clock()
    monkeypatch.setattr(tu, "time", clock)
    registry = TerminalUsageRegistry(max_entries=1, ttl_s=0.001)
    registry.start("running")
    assert registry.lookup("running")["status"] == "pending"
    first = registry.finalize("running", state="completed", output=_output())
    assert first["terminal_at"] > 1_000_000_000
    assert first["engine_instance_id"]
    assert registry.lookup("running")["record"]["terminal_at"] == first["terminal_at"]
    clock.now += 0.01
    result = registry.lookup("running")
    assert result["status"] == "expired"
    assert registry.evictions_total == 1
    assert registry.lookup("unknown")["status"] == "not_found"


async def test_engine_abort_persists_disconnect_provenance_for_relookup():
    engine = object.__new__(EngineCore)
    registry = TerminalUsageRegistry()
    engine._terminal_usage = registry
    engine._active_contexts = {}
    engine._closed = False
    engine.scheduler = SimpleNamespace(
        requests={
            "r-disconnect": SimpleNamespace(
                num_prompt_tokens=100,
                num_output_tokens=7,
                cached_tokens=40,
            )
        },
        abort_request=lambda request_id: True,
    )
    engine._terminal_usage.finalize(
        "r-disconnect", state="cancelled", output=_output(completion=7, cached=40)
    )

    assert await engine.abort_request("r-disconnect") is True

    terminal = registry.lookup("r-disconnect")
    assert terminal["status"] == "terminal"
    record = terminal["record"]
    assert record["state"] == "disconnected"
    assert record["incomplete_reason"] == "downstream_disconnect_abort"
    assert record["prompt_tokens"] == 100
    assert record["completion_tokens"] == 7
    assert record["cached_prompt_tokens"] == 40
    assert record["total_tokens"] == 107
    unchanged = registry.lookup("r-disconnect", after_sequence=record["usage_sequence"])
    assert unchanged["status"] == "unchanged"
    assert unchanged["record"] == record
