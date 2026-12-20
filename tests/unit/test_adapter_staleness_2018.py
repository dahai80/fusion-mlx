# Issue #2018: resident LoRA-delta cache must refuse stale path-only hits.
# Rewriting adapters.safetensors in place evicts the resident entry and the
# next acquire reloads the NEW bytes.
import asyncio
import hashlib
import os
import time
from pathlib import Path
from types import SimpleNamespace


def _fake_weight(payload: bytes) -> SimpleNamespace:
    return SimpleNamespace(nbytes=len(payload))


from fusion_mlx.adapter.pool import AdapterPool


def _make_adapter(tmp_path: Path, payload: bytes) -> Path:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir(exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text("{}")
    (adapter_dir / "adapters.safetensors").write_bytes(payload)
    return adapter_dir


class _FakeMx:
    pass


def test_resident_entry_reloaded_after_inplace_rewrite(tmp_path, monkeypatch):
    adapter_dir = _make_adapter(tmp_path, b"v1")

    loaded_payloads = []

    def fake_load(path):
        payload = Path(path).read_bytes()
        loaded_payloads.append(payload)
        return {"w": _fake_weight(payload)}

    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.load", fake_load)
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.eval", lambda *a, **k: None)

    pool = AdapterPool()
    base = "base-model"
    first = asyncio.run(pool.get_adapter(base, str(adapter_dir)))
    assert loaded_payloads == [b"v1"]
    assert first.sha256 == hashlib.sha256(b"v1").hexdigest()

    stamp = time.time() + 20
    os.utime(adapter_dir / "adapters.safetensors", (stamp, stamp))
    (adapter_dir / "adapters.safetensors").write_bytes(b"v2-bytes!")

    second = asyncio.run(pool.get_adapter(base, str(adapter_dir)))
    assert loaded_payloads == [b"v1", b"v2-bytes!"]
    assert second.sha256 == hashlib.sha256(b"v2-bytes!").hexdigest()


def test_unchanged_entry_served_from_cache(tmp_path, monkeypatch):
    adapter_dir = _make_adapter(tmp_path, b"stable")

    calls = []

    def fake_load(path):
        calls.append(path)
        return {"w": _fake_weight(Path(path).read_bytes())}

    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.load", fake_load)
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.eval", lambda *a, **k: None)

    pool = AdapterPool()
    base = "base-model"
    asyncio.run(pool.get_adapter(base, str(adapter_dir)))
    again = asyncio.run(pool.get_adapter(base, str(adapter_dir)))
    assert len(calls) == 1
    assert again.sha256 == hashlib.sha256(b"stable").hexdigest()
