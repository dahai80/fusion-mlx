"""GW-003 (audit 2026-12-20): per-request deadline for prefill and
decode_with_handoff.

generate() computes a per-request deadline (FUSION_MLX_GENERATE_TIMEOUT_S,
scaled by max_tokens/5) and aborts + cleans up on timeout and cancellation.
prefill() awaited executor work with no deadline at all, and
decode_with_handoff() awaited finished_event with only a CancelledError
handler — a missing terminal event retained request/KV resources
indefinitely.
"""

import asyncio

import pytest

from fusion_mlx.exceptions import GenerationTimeoutError
from fusion_mlx.request import SamplingParams


class HangingExecutor:
    # Stand-in for the MLX executor whose futures never resolve — models a
    # stalled executor worker (the audit's "await executor work without
    # deadline" scenario). asyncio's loop.run_in_executor drives this through
    # submit(); the returned concurrent.futures.Future never completes.

    def submit(self, fn, *args, **kwargs):
        fut = __import__("concurrent").futures.Future()
        return fut


def gw003_core(monkeypatch, timeout_s="0.05"):
    from fusion_mlx.engine_core import EngineCore

    core = EngineCore.__new__(EngineCore)
    core.abort_calls = []
    core.cleaned = []

    async def fake_abort(rid):
        core.abort_calls.append(rid)

    def fake_cleanup(rid):
        core.cleaned.append(rid)

    core.abort_request = fake_abort
    core._cleanup_request = fake_cleanup
    monkeypatch.setenv("FUSION_MLX_GENERATE_TIMEOUT_S", timeout_s)
    return core


@pytest.mark.asyncio
async def test_gw003_prefill_timeout_aborts_and_cleans(monkeypatch):

    core = gw003_core(monkeypatch)
    core._mlx_executor = HangingExecutor()

    class FakeSched:
        requests = {}
        aborted = []

        def step(self):
            pass

        def abort_request(self, rid):
            FakeSched.aborted.append(rid)

    core.scheduler = FakeSched()

    async def fake_add(**kwargs):
        return "req-prefill"

    core.add_request = fake_add

    loop = asyncio.get_running_loop()
    with pytest.raises(GenerationTimeoutError) as exc_info:
        await asyncio.wait_for(
            core.prefill("hi", SamplingParams(max_tokens=16)), timeout=5.0
        )
    assert exc_info.value.request_id == "req-prefill"
    assert FakeSched.aborted == ["req-prefill"], (
        "timeout must abort the scheduler request (release KV blocks)"
    )
    assert core.cleaned == ["req-prefill"], "cleanup must drop the request entry"


@pytest.mark.asyncio
async def test_gw003_prefill_cancel_releases_request(monkeypatch):

    core = gw003_core(monkeypatch, timeout_s="0")  # 0 = unbounded; cancel instead
    core._mlx_executor = HangingExecutor()

    class FakeSched:
        requests = {}
        aborted = []

        def step(self):
            pass

        def abort_request(self, rid):
            FakeSched.aborted.append(rid)

    core.scheduler = FakeSched()

    async def fake_add(**kwargs):
        return "req-cancel"

    core.add_request = fake_add

    task = asyncio.ensure_future(core.prefill("hi", SamplingParams(max_tokens=16)))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Prefill aborts at the scheduler level (the scheduler owns the queued
    # request and its KV references); cleanup drops the engine-side entry.
    assert FakeSched.aborted == ["req-cancel"], (
        "cancellation must abort the scheduler request (release KV references)"
    )
    assert core.cleaned == ["req-cancel"], "cancellation must clean the request entry"


@pytest.mark.asyncio
async def test_gw003_handoff_timeout_aborts_and_cleans(monkeypatch):

    core = gw003_core(monkeypatch)
    ctx = type("Ctx", (), {})()
    ctx.finished_event = asyncio.Event()  # never set
    ctx.collector = None
    core._active_contexts = {"req-handoff": ctx}

    class FakeSched:
        def import_kv_state(self, rid, kv):
            pass

        def abort_request(self, rid):
            pass

    core.scheduler = FakeSched()

    async def fake_add(**kwargs):
        # The real add_request registers the request context under the
        # generated id; the stub must mirror that or the handler sees no ctx.
        core._active_contexts[kwargs["request_id"]] = ctx

    core.add_request = fake_add

    with pytest.raises(GenerationTimeoutError) as exc_info:
        await asyncio.wait_for(
            core.decode_with_handoff(
                [1, 2, 3], SamplingParams(max_tokens=16), {"kv": True}
            ),
            timeout=5.0,
        )
    assert exc_info.value.request_id.startswith("req") or exc_info.value.request_id
    assert len(core.abort_calls) == 1, "abort must release imported KV references"
    assert len(core.cleaned) == 1, "cleanup must drop the request entry"
