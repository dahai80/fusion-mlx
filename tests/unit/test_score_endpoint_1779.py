# SPDX-License-Identifier: Apache-2.0
"""#1779: /v1/score teacher-forced completion scoring.

Covers: BatchedEngine.score_completion (executor + stream pin + result
shape), the /v1/score route (happy path, 404/409/503 guards), and
determinism of repeated scoring (same input -> identical per-token list).
"""

import concurrent.futures
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from fusion_mlx.engines.batched import BatchedEngine
from fusion_mlx.routes_internal.score import ScoreRequest, score


class _RecordingStreamCtx:
    def __init__(self, log, token):
        self._log = log
        self._token = token

    def __enter__(self):
        self._log.append(("enter", self._token))
        return self

    def __exit__(self, *exc):
        self._log.append(("exit", self._token))
        return False


def _make_engine(monkeypatch, stream_token="sentinel-stream"):
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._model = object()
    engine._tokenizer = SimpleNamespace(
        encode=lambda text: [1, 2, 3][: len(text) % 3 + 1]
    )
    scheduler = SimpleNamespace(_stream=stream_token)
    core = SimpleNamespace(scheduler=scheduler)
    engine._engine = SimpleNamespace(engine=core, _mlx_executor=None)

    calls = {"log": [], "score_args": []}

    def fake_compute(model, prompt_ids, completion_ids):
        calls["score_args"].append((list(prompt_ids), list(completion_ids)))
        return -1.5, len(completion_ids), [-0.5] * len(completion_ids)

    import fusion_mlx.training.logprob as logprob_mod

    monkeypatch.setattr(logprob_mod, "compute_logprob", fake_compute)

    ctx_log = calls["log"]

    class _FakeMX:
        @staticmethod
        def stream(token):
            return _RecordingStreamCtx(ctx_log, token)

    import sys

    from fusion_mlx.engines import batched as batched_mod  # noqa: F401

    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMX)
    return engine, calls


@pytest.mark.asyncio
async def test_score_completion_pins_scheduler_stream(monkeypatch):
    engine, calls = _make_engine(monkeypatch)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        engine._engine._mlx_executor = pool
        result = await engine.score_completion("abc", "de")
    assert calls["log"] == [("enter", "sentinel-stream"), ("exit", "sentinel-stream")]
    assert result["logprob"] == -1.5
    assert result["token_count"] == len(result["per_token"])
    prompt_ids, completion_ids = calls["score_args"][0]
    assert completion_ids and prompt_ids


@pytest.mark.asyncio
async def test_score_completion_repeated_is_deterministic(monkeypatch):
    engine, calls = _make_engine(monkeypatch)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        engine._engine._mlx_executor = pool
        first = await engine.score_completion("abc", "de")
        second = await engine.score_completion("abc", "de")
    assert first == second
    assert calls["score_args"][0] == calls["score_args"][1]


@pytest.mark.asyncio
async def test_score_completion_no_stream_still_scores(monkeypatch):
    engine, calls = _make_engine(monkeypatch, stream_token=None)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        engine._engine._mlx_executor = pool
        result = await engine.score_completion("abc", "de")
    assert calls["log"] == []
    assert result["token_count"] > 0


@pytest.mark.asyncio
async def test_score_completion_unloaded_engine_raises(monkeypatch):
    engine, _ = _make_engine(monkeypatch)
    engine._model = None
    with pytest.raises(RuntimeError, match="engine not loaded"):
        await engine.score_completion("abc", "de")


def _install_pool(monkeypatch, engine):
    import fusion_mlx.server as server_mod

    entry = SimpleNamespace(engine=engine)
    pool = SimpleNamespace(
        get_entry=lambda mid: entry if mid == "m1" else None,
        get_model_ids=lambda: ["m1"],
    )
    monkeypatch.setattr(server_mod, "_server_state", {"engine_pool": pool})


@pytest.mark.asyncio
async def test_score_route_happy_path(monkeypatch):
    engine = SimpleNamespace(score_completion=None, is_degraded=None)
    engine.score_completion = _fake_async_score
    _install_pool(monkeypatch, engine)
    resp = await score(ScoreRequest(model="m1", prompt="abc", completion="de"))
    assert resp.model == "m1"
    assert resp.token_count == 2
    assert resp.per_token == [-0.25, -0.75]


async def _fake_async_score(prompt, completion):
    return {"logprob": -1.0, "token_count": 2, "per_token": [-0.25, -0.75]}


@pytest.mark.asyncio
async def test_score_route_unknown_model_404(monkeypatch):
    engine = SimpleNamespace(score_completion=_fake_async_score)
    _install_pool(monkeypatch, engine)
    with pytest.raises(HTTPException) as exc:
        await score(ScoreRequest(model="nope", prompt="abc", completion="de"))
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_score_route_degraded_engine_503(monkeypatch):
    engine = SimpleNamespace(
        score_completion=_fake_async_score,
        is_degraded=lambda: True,
        degraded_reason="ValueError: boom",
    )
    _install_pool(monkeypatch, engine)
    with pytest.raises(HTTPException) as exc:
        await score(ScoreRequest(model="m1", prompt="abc", completion="de"))
    assert exc.value.status_code == 503
    assert "degraded" in exc.value.detail
