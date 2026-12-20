# Issue #2018: adapter content identity (SHA-256 of adapters.safetensors)
# with a signature-keyed cache so changed bytes never serve under the old hash.
import hashlib
import os
import time
from pathlib import Path

import pytest

from fusion_mlx.adapter import identity as adapter_identity
from fusion_mlx.exceptions import AdapterIdentityMismatchError


def _make_adapter(tmp_path: Path, payload: bytes) -> Path:
    adapter_dir = tmp_path / "adapter-a"
    adapter_dir.mkdir(exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text("{}")
    (adapter_dir / "adapters.safetensors").write_bytes(payload)
    return adapter_dir


def _force_new_signature(path: Path) -> None:
    stamp = time.time() + 10
    os.utime(path / "adapters.safetensors", (stamp, stamp))


def test_sha256_file_matches_hashlib_reference(tmp_path):
    payload = b"x" * (1024 * 1024 + 77)
    weight = tmp_path / "adapters.safetensors"
    weight.write_bytes(payload)
    assert adapter_identity.sha256_file(str(weight)) == hashlib.sha256(
        payload
    ).hexdigest()


def test_content_identity_returns_sha256(tmp_path):
    adapter_dir = _make_adapter(tmp_path, b"weights-v1")
    info = adapter_identity.adapter_content_identity(str(adapter_dir))
    assert info is not None
    assert info["sha256"] == hashlib.sha256(b"weights-v1").hexdigest()
    assert info["weight_bytes"] == len(b"weights-v1")
    assert info["signature"]


def test_identity_changes_when_bytes_change(tmp_path):
    adapter_dir = _make_adapter(tmp_path, b"weights-v1")
    first = adapter_identity.adapter_content_identity(str(adapter_dir))
    _force_new_signature(adapter_dir)
    (adapter_dir / "adapters.safetensors").write_bytes(b"weights-v2")
    second = adapter_identity.adapter_content_identity(str(adapter_dir))
    assert second is not None
    assert second["sha256"] != first["sha256"]


def test_identity_cached_by_signature(tmp_path):
    adapter_dir = _make_adapter(tmp_path, b"stable")
    calls = []
    original = adapter_identity.sha256_file

    def counting(path):
        calls.append(path)
        return original(path)

    adapter_identity.sha256_file = counting
    try:
        one = adapter_identity.adapter_content_identity(str(adapter_dir))
        two = adapter_identity.adapter_content_identity(str(adapter_dir))
    finally:
        adapter_identity.sha256_file = original
    assert one["sha256"] == two["sha256"]
    assert len(calls) == 1


def test_missing_weight_file_returns_none(tmp_path):
    empty = tmp_path / "empty-adapter"
    empty.mkdir()
    (empty / "adapter_config.json").write_text("{}")
    assert adapter_identity.adapter_content_identity(str(empty)) is None


def test_verify_accepts_matching_sha256(tmp_path):
    adapter_dir = _make_adapter(tmp_path, b"exact")
    info = adapter_identity.verify_adapter_sha256(
        str(adapter_dir), hashlib.sha256(b"exact").hexdigest()
    )
    assert info["sha256"] == hashlib.sha256(b"exact").hexdigest()


def test_verify_rejects_mismatched_sha256(tmp_path):
    adapter_dir = _make_adapter(tmp_path, b"real")
    with pytest.raises(AdapterIdentityMismatchError) as exc:
        adapter_identity.verify_adapter_sha256(
            str(adapter_dir), "0" * 64
        )
    assert str(adapter_dir) in str(exc.value)


def test_verify_rejects_missing_weight_file(tmp_path):
    empty = tmp_path / "no-weights"
    empty.mkdir()
    with pytest.raises(AdapterIdentityMismatchError):
        adapter_identity.verify_adapter_sha256(str(empty), "0" * 64)
