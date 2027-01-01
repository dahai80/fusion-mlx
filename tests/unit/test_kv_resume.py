# SPDX-License-Identifier: Apache-2.0
"""Unit tests for disconnect KV two-end sync (kv_resume)."""

from __future__ import annotations

import os

import pytest

from fusion_mlx.service import kv_resume


class _FakeKVLayer:
    pass


def _fake_cache(n_layers: int = 2):
    return [_FakeKVLayer() for _ in range(n_layers)]


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_KV_CHECKPOINT_INTERVAL", "256")
    yield
    monkeypatch.delenv("FUSION_MLX_KV_CHECKPOINT_INTERVAL", raising=False)


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.delenv("FUSION_MLX_KV_CHECKPOINT_INTERVAL", raising=False)


@pytest.fixture
def temp_root(monkeypatch, tmp_path):
    root = str(tmp_path / "kv_checkpoints")
    monkeypatch.setattr(
        "fusion_mlx.runtime.disk_kv_checkpoint.get_default_root", lambda: root
    )
    return root


class TestInterval:
    def test_disabled_when_unset(self, disabled):
        assert kv_resume._interval() == 0

    def test_disabled_when_zero(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_KV_CHECKPOINT_INTERVAL", "0")
        assert kv_resume._interval() == 0

    def test_enabled_positive(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_KV_CHECKPOINT_INTERVAL", "128")
        assert kv_resume._interval() == 128

    def test_bad_value_disables(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_KV_CHECKPOINT_INTERVAL", "notanint")
        assert kv_resume._interval() == 0


class TestPersistDisabled:
    def test_noop_when_interval_zero(self, disabled):
        path = kv_resume.persist_request_kv("req-1", _fake_cache(), 100, model_name="m")
        assert path is None

    def test_noop_when_no_cache(self, enabled, temp_root):
        path = kv_resume.persist_request_kv("req-1", None, 100, model_name="m")
        assert path is None

    def test_noop_when_zero_tokens(self, enabled, temp_root):
        path = kv_resume.persist_request_kv("req-1", _fake_cache(), 0, model_name="m")
        assert path is None


class TestPersistLoadCleanup:
    def test_persist_writes_checkpoint_and_load_roundtrips(
        self, enabled, temp_root, monkeypatch
    ):
        written: dict[str, list] = {}

        def _fake_write(cache, *, root, req_hash, token_offset, **kwargs):
            import os

            dst_dir = os.path.join(root, req_hash)
            os.makedirs(dst_dir, exist_ok=True)
            body = os.path.join(dst_dir, f"checkpoint-{token_offset}.safetensors")
            meta = os.path.join(dst_dir, f"checkpoint-{token_offset}.json")
            import json

            with open(body, "wb"):
                pass
            with open(meta, "w") as fh:
                json.dump(
                    {
                        "token_offset": token_offset,
                        "kv_dtype": "bf16",
                        **kwargs.get("extra_metadata", {}),
                    },
                    fh,
                )
            written["cache"] = list(cache)
            return body

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.write_checkpoint",
            _fake_write,
        )
        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.model_requires_full_checkpoint",
            lambda m: False,
        )

        cache = _fake_cache(3)
        path = kv_resume.persist_request_kv("req-42", cache, 512, model_name="llama")
        assert path is not None
        assert os.path.isfile(path)
        assert written["cache"] == cache

        from fusion_mlx.runtime.disk_kv_checkpoint import LoadedCheckpoint

        def _fake_load(p):
            return LoadedCheckpoint(
                cache=_fake_cache(3),
                token_offset=512,
                kv_dtype="bf16",
                requires_full_checkpoint=False,
                metadata={"source": "disconnect_persist"},
                path=p,
            )

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.load_checkpoint", _fake_load
        )
        loaded = kv_resume.load_resumable_kv("req-42", model_name="llama")
        assert loaded is not None
        assert loaded.token_offset == 512

    def test_find_by_prompt_matches_retry_with_new_request_id(
        self, enabled, temp_root, monkeypatch
    ):
        from fusion_mlx.runtime.disk_kv_checkpoint import LoadedCheckpoint

        prompt = list(range(1000, 1200))

        def _fake_write(cache, *, root, req_hash, token_offset, **kwargs):
            import json

            dst_dir = os.path.join(root, req_hash)
            os.makedirs(dst_dir, exist_ok=True)
            body = os.path.join(dst_dir, f"checkpoint-{token_offset}.safetensors")
            meta = os.path.join(dst_dir, f"checkpoint-{token_offset}.json")
            with open(body, "wb"):
                pass
            with open(meta, "w") as fh:
                json.dump(
                    {
                        "token_offset": token_offset,
                        "kv_dtype": "bf16",
                        "model_name": kwargs.get("model_name"),
                        **kwargs.get("extra_metadata", {}),
                    },
                    fh,
                )
            return body

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.write_checkpoint",
            _fake_write,
        )
        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.model_requires_full_checkpoint",
            lambda m: False,
        )

        path = kv_resume.persist_request_kv(
            "orig-req",
            _fake_cache(2),
            128,
            model_name="llama",
            prompt_token_ids=prompt,
        )
        assert path is not None

        def _fake_load(p):
            return LoadedCheckpoint(
                cache=_fake_cache(2),
                token_offset=128,
                kv_dtype="bf16",
                requires_full_checkpoint=False,
                metadata={"source": "disconnect_persist"},
                path=p,
            )

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.load_checkpoint", _fake_load
        )

        # A retry arrives with a NEW request_id but the same prompt.
        loaded = kv_resume.find_resumable_kv_for_prompt(prompt, model_name="llama")
        assert loaded is not None
        assert loaded.token_offset == 128

        # A different prompt must NOT match.
        assert (
            kv_resume.find_resumable_kv_for_prompt(
                list(range(9000, 9200)), model_name="llama"
            )
            is None
        )
        # A different model must NOT match.
        assert kv_resume.find_resumable_kv_for_prompt(prompt, model_name="qwen") is None

    def test_find_by_prompt_disabled(self, disabled, temp_root):
        assert kv_resume.find_resumable_kv_for_prompt(list(range(10))) is None

    def test_find_by_prompt_prefers_largest_matching_offset(
        self, enabled, temp_root, monkeypatch
    ):
        from fusion_mlx.runtime.disk_kv_checkpoint import LoadedCheckpoint

        prompt = list(range(1000, 1300))

        def _fake_write(cache, *, root, req_hash, token_offset, **kwargs):
            import json

            dst_dir = os.path.join(root, req_hash)
            os.makedirs(dst_dir, exist_ok=True)
            body = os.path.join(dst_dir, f"checkpoint-{token_offset}.safetensors")
            meta = os.path.join(dst_dir, f"checkpoint-{token_offset}.json")
            with open(body, "wb"):
                pass
            with open(meta, "w") as fh:
                json.dump(
                    {
                        "token_offset": token_offset,
                        "kv_dtype": "bf16",
                        "model_name": kwargs.get("model_name"),
                        **kwargs.get("extra_metadata", {}),
                    },
                    fh,
                )
            return body

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.write_checkpoint",
            _fake_write,
        )
        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.model_requires_full_checkpoint",
            lambda m: False,
        )

        # Larger checkpoint written first, smaller one written last — the
        # newest mtime must not win over the larger reusable prefix.
        assert (
            kv_resume.persist_request_kv(
                "req-big",
                _fake_cache(2),
                256,
                model_name="llama",
                prompt_token_ids=prompt,
            )
            is not None
        )
        assert (
            kv_resume.persist_request_kv(
                "req-small",
                _fake_cache(2),
                128,
                model_name="llama",
                prompt_token_ids=prompt,
            )
            is not None
        )

        def _fake_load(path):
            offset = int(path.rsplit("checkpoint-", 1)[1].split(".")[0])
            return LoadedCheckpoint(
                cache=_fake_cache(2),
                token_offset=offset,
                kv_dtype="bf16",
                requires_full_checkpoint=False,
                metadata={"source": "disconnect_persist"},
                path=path,
            )

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.load_checkpoint", _fake_load
        )
        loaded = kv_resume.find_resumable_kv_for_prompt(prompt, model_name="llama")
        assert loaded is not None
        assert loaded.token_offset == 256

    def test_load_returns_none_when_no_checkpoint(self, enabled, temp_root):
        loaded = kv_resume.load_resumable_kv("missing", model_name="m")
        assert loaded is None

    def test_load_returns_none_when_disabled(self, disabled, temp_root):
        loaded = kv_resume.load_resumable_kv("anything", model_name="m")
        assert loaded is None

    def test_cleanup_removes_checkpoint_dir(self, enabled, temp_root, monkeypatch):
        from fusion_mlx.runtime import disk_kv_checkpoint

        req_hash = disk_kv_checkpoint.request_hash("req-7", "llama")
        dst_dir = os.path.join(temp_root, req_hash)
        os.makedirs(dst_dir, exist_ok=True)
        body = os.path.join(dst_dir, "checkpoint-300.safetensors")
        meta = os.path.join(dst_dir, "checkpoint-300.json")
        with open(body, "wb"):
            pass
        with open(meta, "w") as fh:
            fh.write("{}")
        assert os.path.isdir(dst_dir)

        kv_resume.cleanup_resumable_kv("req-7", model_name="llama")
        assert not os.path.isdir(dst_dir)

    def test_cleanup_noop_when_disabled(self, disabled, temp_root):
        kv_resume.cleanup_resumable_kv("req-7", model_name="llama")


class TestNeverRaises:
    def test_persist_swallows_write_failure(self, enabled, temp_root, monkeypatch):
        def _boom(*a, **k):
            raise RuntimeError("disk full")

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.write_checkpoint", _boom
        )
        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.model_requires_full_checkpoint",
            lambda m: False,
        )
        path = kv_resume.persist_request_kv("req-1", _fake_cache(), 100, model_name="m")
        assert path is None

    def test_load_swallows_scan_failure(self, enabled, monkeypatch):
        def _boom(root):
            raise RuntimeError("scan io error")

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.scan_checkpoints", _boom
        )
        loaded = kv_resume.load_resumable_kv("req-1", model_name="m")
        assert loaded is None

    def test_cleanup_swallows_failure(self, enabled, temp_root, monkeypatch):
        def _boom(root, req_hash):
            raise RuntimeError("cleanup io error")

        monkeypatch.setattr(
            "fusion_mlx.runtime.disk_kv_checkpoint.cleanup_request", _boom
        )
        kv_resume.cleanup_resumable_kv("req-1", model_name="m")


async def test_resume_route_resolves_path_backed_checkpoint(monkeypatch):
    from types import SimpleNamespace

    from fusion_mlx.api.openai import resume as resume_route

    loaded = SimpleNamespace(cache=_fake_cache(2), token_offset=128)
    lookups = []
    releases = []
    streamed = {}

    def fake_load(request_id, model_name):
        lookups.append((request_id, model_name))
        return loaded if model_name == "/models/qwen" else None

    async def fake_resolve(model_name):
        assert model_name == "qwen"
        return SimpleNamespace(model_name="/models/qwen")

    async def fake_release(model_name):
        releases.append(model_name)

    async def fake_stream(request, **kwargs):
        streamed.update(kwargs)
        return "resumed"

    monkeypatch.setattr(kv_resume, "load_resumable_kv", fake_load)
    monkeypatch.setattr("fusion_mlx.api.openai._common._resolve_engine", fake_resolve)
    monkeypatch.setattr("fusion_mlx.api.openai._common._release_engine", fake_release)
    monkeypatch.setattr(resume_route, "_stream_chat", fake_stream)
    request = resume_route.ResumeRequest(
        previous_request_id="req-alias",
        model="qwen",
        messages=[{"role": "user", "content": "continue"}],
        temperature=0,
    )
    assert await resume_route.resume_completion(request) == "resumed"
    assert lookups == [("req-alias", "qwen"), ("req-alias", "/models/qwen")]
    assert releases == ["qwen"]
    assert streamed["resume_cached_tokens"] == 128
    assert len(streamed["resume_prompt_cache"]) == 2


async def test_resume_route_loads_checkpoint_on_engine_executor_thread(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from fusion_mlx.api.openai import resume as resume_route

    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-step")
    engine = SimpleNamespace(model_name="qwen", _mlx_executor=ex)
    seen = {}
    releases = []
    streamed = {}

    def fake_load(request_id, model_name):
        seen["load_thread"] = threading.get_ident()
        seen["model_name"] = model_name
        return SimpleNamespace(cache=_fake_cache(2), token_offset=128)

    async def fake_resolve(model_name):
        assert model_name == "qwen"
        return engine

    async def fake_release(model_name):
        releases.append(model_name)

    async def fake_stream(request, **kwargs):
        streamed.update(kwargs)
        return "resumed"

    monkeypatch.setattr(kv_resume, "load_resumable_kv", fake_load)
    monkeypatch.setattr("fusion_mlx.api.openai._common._resolve_engine", fake_resolve)
    monkeypatch.setattr("fusion_mlx.api.openai._common._release_engine", fake_release)
    monkeypatch.setattr(resume_route, "_stream_chat", fake_stream)
    request = resume_route.ResumeRequest(
        previous_request_id="req-42",
        model="qwen",
        messages=[{"role": "user", "content": "continue"}],
        temperature=0,
    )
    try:
        assert await resume_route.resume_completion(request) == "resumed"
        ex.submit(
            lambda: seen.setdefault("exec_thread", threading.get_ident())
        ).result()
    finally:
        ex.shutdown()
    assert seen["load_thread"] == seen["exec_thread"]
    assert seen["model_name"] == "qwen"
    assert releases == ["qwen"]
    assert streamed["resume_cached_tokens"] == 128


async def test_resume_route_returns_409_when_engine_checkpoint_missing(monkeypatch):
    import pytest

    from fusion_mlx.api.openai import resume as resume_route

    async def fake_resolve(model_name):
        return None

    monkeypatch.setattr(kv_resume, "load_resumable_kv", lambda *a, **k: None)
    monkeypatch.setattr("fusion_mlx.api.openai._common._resolve_engine", fake_resolve)
    request = resume_route.ResumeRequest(
        previous_request_id="req-missing",
        model="qwen",
        messages=[{"role": "user", "content": "continue"}],
        temperature=0,
    )
    with pytest.raises(Exception) as excinfo:
        await resume_route.resume_completion(request)
    assert getattr(excinfo.value, "status_code", None) == 409
