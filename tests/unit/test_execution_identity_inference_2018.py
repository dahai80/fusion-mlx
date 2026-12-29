# SPDX-License-Identifier: Apache-2.0
"""Tests for inference execution identity contract (#2018)."""

import json

import pytest

from fusion_mlx.api.openai_models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
)


def _chat_kwargs(**overrides):
    kwargs = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
    }
    kwargs.update(overrides)
    return kwargs


def test_chat_request_accepts_all_expectation_fields():
    request = ChatCompletionRequest(
        **_chat_kwargs(
            expected_model_path="/models/m",
            expected_snapshot_revision="rev1",
            expected_engine_generation="gen1",
            expected_adapter_sha256="a" * 64,
        )
    )
    assert request.expected_model_path == "/models/m"
    assert request.expected_snapshot_revision == "rev1"
    assert request.expected_engine_generation == "gen1"
    assert request.expected_adapter_sha256 == "a" * 64


def test_completion_request_accepts_all_expectation_fields():
    request = CompletionRequest(
        model="test-model",
        prompt="hi",
        expected_engine_generation="gen2",
    )
    assert request.expected_engine_generation == "gen2"
    assert request.expected_adapter_sha256 is None


def test_response_models_carry_execution_identity():
    identity = {
        "model_id": "m",
        "model_path": "/p",
        "snapshot_revision": None,
        "engine_generation": "g",
        "base_engine_generation": None,
        "adapter_path": None,
        "adapter_sha256": None,
    }
    response = ChatCompletionResponse(
        model="m", choices=[], execution_identity=identity
    )
    assert response.execution_identity == identity
    completion = CompletionResponse(model="m", choices=[], execution_identity=identity)
    assert completion.execution_identity == identity
    chunk = ChatCompletionChunk(model="m", choices=[], execution_identity=identity)
    assert chunk.execution_identity == identity


def test_identity_round_trips_json():
    identity = {
        "model_id": "m",
        "model_path": "/p",
        "snapshot_revision": "r",
        "engine_generation": "g",
        "base_engine_generation": "b",
        "adapter_path": "/a",
        "adapter_sha256": "b" * 64,
    }
    response = ChatCompletionResponse(
        model="m", choices=[], execution_identity=identity
    )
    dumped = json.loads(response.model_dump_json())
    assert dumped["execution_identity"] == identity


IDENTITY = {
    "model_id": "test-model",
    "model_path": "/models/test",
    "snapshot_revision": "rev1",
    "engine_generation": "gen-1",
    "base_engine_generation": None,
    "adapter_path": None,
    "adapter_sha256": None,
}


class _IdentityPool:
    def __init__(self, engine, identity=None, error=None):
        self.engine = engine
        self.identity = identity
        self.error = error
        self.identity_calls = 0
        self.released = []

    async def get_engine(self, model_name, _lease=False, adapter_path=None):
        return self.engine

    async def get_engine_with_identity(
        self, model_name, adapter_path=None, expected=None
    ):
        self.identity_calls += 1
        if self.error is not None:
            raise self.error
        return self.engine, self.identity

    async def release_engine(self, model_name, adapter_path=None):
        self.released.append((model_name, adapter_path))


class _ChatEngine:
    preserve_native_tool_format = False
    is_mllm = False
    supports_guided_generation = False
    tokenizer = None

    def __init__(self):
        self.chat_calls = 0

    async def chat(self, messages, **kwargs):
        self.chat_calls += 1
        from fusion_mlx.engine.base import GenerationOutput

        return GenerationOutput(
            text="ok",
            prompt_tokens=2,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    async def abort_request(self, request_id):
        return None


def _identity_client(monkeypatch, pool):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fusion_mlx.api.openai import router as openai_router
    from fusion_mlx.api.openai import set_openai_context

    set_openai_context(pool, None)
    app = FastAPI()
    app.include_router(openai_router)
    return TestClient(app)


def teardown_function():
    from fusion_mlx.api.openai import set_openai_context

    set_openai_context(None, None)


def _post(client, **overrides):
    payload = {
        "model": "test-model",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
    }
    payload.update(overrides)
    return client.post("/v1/chat/completions", json=payload)


def test_pinned_chat_returns_identity_from_leased_engine(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentity

    engine = _ChatEngine()
    identity = ExecutionIdentity(**IDENTITY)
    pool = _IdentityPool(engine, identity=identity)
    client = _identity_client(monkeypatch, pool)
    response = _post(client, expected_engine_generation="gen-1")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["execution_identity"]["engine_generation"] == "gen-1"
    assert engine.chat_calls == 1
    assert pool.identity_calls == 1
    assert pool.released == [("test-model", None)]


def test_mismatch_before_generation_returns_409(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentityMismatch

    engine = _ChatEngine()
    pool = _IdentityPool(
        engine,
        error=ExecutionIdentityMismatch(
            field="engine_generation", reason="stale generation"
        ),
    )
    client = _identity_client(monkeypatch, pool)
    response = _post(client, expected_engine_generation="stale")
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["error"]["code"] == "execution_identity_mismatch"
    assert detail["error"]["field"] == "engine_generation"
    assert engine.chat_calls == 0


def test_bare_model_pinned_identity_has_null_adapter_fields(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentity

    engine = _ChatEngine()
    identity = ExecutionIdentity(**IDENTITY)
    pool = _IdentityPool(engine, identity=identity)
    client = _identity_client(monkeypatch, pool)
    response = _post(client, expected_engine_generation="gen-1")
    body = response.json()
    assert body["execution_identity"]["adapter_path"] is None
    assert body["execution_identity"]["adapter_sha256"] is None


def test_adapter_bearing_identity_without_expectations(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentity

    engine = _ChatEngine()
    identity = ExecutionIdentity(
        model_id="test-model",
        model_path="/models/test",
        snapshot_revision="rev1",
        engine_generation="gen-1",
        adapter_path="/adapters/lora",
        adapter_sha256="c" * 64,
    )
    pool = _IdentityPool(engine, identity=identity)
    client = _identity_client(monkeypatch, pool)
    response = _post(client, adapters="/adapters/lora")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["execution_identity"]["adapter_sha256"] == "c" * 64


def test_legacy_bare_request_has_no_identity(monkeypatch):
    engine = _ChatEngine()
    pool = _IdentityPool(engine, identity=None)
    client = _identity_client(monkeypatch, pool)
    response = _post(client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("execution_identity") is None
    assert pool.identity_calls == 0


def test_adapter_digest_requires_adapter_selector(monkeypatch):
    engine = _ChatEngine()
    pool = _IdentityPool(engine, identity=None)
    client = _identity_client(monkeypatch, pool)
    response = _post(client, expected_adapter_sha256="d" * 64)
    assert response.status_code == 409
    assert engine.chat_calls == 0


def test_adapter_bearing_request_bypasses_response_cache(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentity

    engine = _ChatEngine()
    identity = ExecutionIdentity(
        model_id="test-model",
        model_path="/models/test",
        snapshot_revision=None,
        engine_generation="gen-1",
        adapter_path="/adapters/lora",
        adapter_sha256="c" * 64,
    )
    pool = _IdentityPool(engine, identity=identity)
    client = _identity_client(monkeypatch, pool)
    poisoned = {
        "id": "poisoned",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "CACHED-POISON"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    calls = {"get": 0, "put": 0}

    class _PoisonCache:
        def resolve_policy(self, temperature, headers):
            from fusion_mlx.cache.response_cache import CachePolicy

            return CachePolicy.FORCE

        def fingerprint(self, **kwargs):
            return "poison-key"

        def get(self, key):
            calls["get"] += 1
            return poisoned

        def put(self, key, value, model=""):
            calls["put"] += 1

    import fusion_mlx.cache.response_cache as cache_mod

    monkeypatch.setattr(cache_mod, "get_response_cache", lambda: _PoisonCache())
    response = _post(client, adapters="/adapters/lora")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] != "CACHED-POISON"
    assert calls["get"] == 0
    assert calls["put"] == 0
    assert body["execution_identity"]["adapter_sha256"] == "c" * 64


def test_pinned_only_if_cached_fails_explicitly(monkeypatch):
    engine = _ChatEngine()
    pool = _IdentityPool(engine, identity=None)
    client = _identity_client(monkeypatch, pool)
    import fusion_mlx.cache.response_cache as cache_mod
    from fusion_mlx.cache.response_cache import CachePolicy

    class _OnlyIfCached:
        def resolve_policy(self, temperature, headers):
            return CachePolicy.ONLY_IF_CACHED

    monkeypatch.setattr(cache_mod, "get_response_cache", lambda: _OnlyIfCached())
    response = _post(client, expected_engine_generation="gen-1")
    assert response.status_code == 504
    response = _post(client, n=2, kv_branch={"id": "a", "version": 2, "end": True})
    assert response.status_code == 504
    response = _post(client, kv_branch={"id": "a", "version": 1})
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "kv_branch_uncacheable"
    assert engine.chat_calls == 0


def test_n_fanout_rejects_different_execution_identities(monkeypatch):
    import asyncio

    from fastapi.testclient import TestClient  # noqa: F401
    from starlette.responses import JSONResponse

    from fusion_mlx.api.openai.chat import _fan_out_chat_choices
    from fusion_mlx.api.openai_models import (
        AssistantMessage,
        ChatCompletionChoice,
        Usage,
    )

    def _resp(content, identity):
        r = ChatCompletionResponse(
            model="m",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        r.execution_identity = identity
        return JSONResponse(content=r.model_dump())

    id_a = dict(IDENTITY, engine_generation="gen-A")
    id_b = dict(IDENTITY, engine_generation="gen-B")

    calls = {"n": 0}

    async def fake_run(request, **kwargs):
        calls["n"] += 1
        return _resp("x", id_a if calls["n"] == 1 else id_b)

    import fusion_mlx.api.openai.chat as chat_mod

    monkeypatch.setattr(chat_mod, "_run_chat", fake_run)
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], n=2
    )
    with pytest.raises(Exception) as exc:
        asyncio.run(_fan_out_chat_choices(req, principal=None, headers={}, n=2))
    assert (
        "409" in str(getattr(exc.value, "status_code", ""))
        or getattr(exc.value, "status_code", None) == 409
    )


def test_n_fanout_equal_identities_merge(monkeypatch):
    import asyncio

    from starlette.responses import JSONResponse

    from fusion_mlx.api.openai.chat import _fan_out_chat_choices
    from fusion_mlx.api.openai_models import (
        AssistantMessage,
        ChatCompletionChoice,
        Usage,
    )

    def _resp(content):
        r = ChatCompletionResponse(
            model="m",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        r.execution_identity = dict(IDENTITY)
        return JSONResponse(content=r.model_dump())

    async def fake_run(request, **kwargs):
        return _resp("x")

    monkeypatch.setattr("fusion_mlx.api.openai.chat._run_chat", fake_run)
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], n=2
    )
    out = asyncio.run(_fan_out_chat_choices(req, principal=None, headers={}, n=2))
    body = json.loads(out.body)
    assert len(body["choices"]) == 2
    assert body["execution_identity"]["engine_generation"] == "gen-1"


class _StreamEngine(_ChatEngine):
    async def stream_chat(self, **kwargs):
        from fusion_mlx.engine.base import GenerationOutput

        yield GenerationOutput(
            text="",
            new_text="ok",
            prompt_tokens=2,
            completion_tokens=1,
            finished=False,
            finish_reason=None,
        )
        yield GenerationOutput(
            text="ok",
            new_text="",
            prompt_tokens=2,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )


def test_pinned_stream_header_and_terminal_chunk(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentity

    engine = _StreamEngine()
    identity = ExecutionIdentity(**IDENTITY)
    pool = _IdentityPool(engine, identity=identity)
    client = _identity_client(monkeypatch, pool)
    response = _post(client, stream=True, expected_engine_generation="gen-1")
    assert response.status_code == 200, response.text
    hdr = json.loads(response.headers["x-fusion-execution-identity"])
    assert hdr["engine_generation"] == "gen-1"
    frames = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    chunks = [json.loads(f) for f in frames if f.strip() != "[DONE]"]
    final = [
        c for c in chunks if c.get("choices") and c["choices"][0].get("finish_reason")
    ]
    assert final, response.text
    assert final[-1]["execution_identity"]["engine_generation"] == "gen-1"


def test_stream_mismatch_fails_before_stream(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentityMismatch

    engine = _StreamEngine()
    pool = _IdentityPool(
        engine,
        error=ExecutionIdentityMismatch(field="engine_generation", reason="stale"),
    )
    client = _identity_client(monkeypatch, pool)
    response = _post(client, stream=True, expected_engine_generation="stale")
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["error"]["code"] == "execution_identity_mismatch"


def test_completion_conversion_preserves_identity(monkeypatch):
    from fusion_mlx.pool.execution_identity import ExecutionIdentity

    engine = _ChatEngine()
    identity = ExecutionIdentity(
        model_id="test-model",
        model_path="/models/test",
        snapshot_revision="rev1",
        engine_generation="gen-1",
        adapter_path="/adapters/lora",
        adapter_sha256="c" * 64,
    )
    pool = _IdentityPool(engine, identity=identity)
    client = _identity_client(monkeypatch, pool)
    response = client.post(
        "/v1/completions",
        json={
            "model": "test-model",
            "prompt": "hi",
            "max_tokens": 8,
            "adapters": "/adapters/lora",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["execution_identity"]["adapter_sha256"] == "c" * 64
