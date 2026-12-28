# SPDX-License-Identifier: Apache-2.0
"""Training-manifest provenance checks at adapter load (P49 consume side)."""

import hashlib
import json

import pytest

from fusion_mlx.pool.adapter_provenance import (
    AdapterProvenanceError,
    check_adapter_provenance,
    classify_manifest,
    load_training_manifest,
    verify_manifest,
)


def _make_adapter(tmp_path, weights=b"weights", manifest=None, tamper=False):
    (tmp_path / "adapters.safetensors").write_bytes(weights)
    if manifest is None:
        manifest = {
            "schema_version": 1,
            "adapter_sha256": hashlib.sha256(weights).hexdigest(),
            "base_model_id": "qwen-0.8b",
            "trainer_commit": "deadbeef",
            "training_data_sources": [
                {
                    "source_id": "sft/dataset",
                    "origin": "static",
                    "content_sha256": "a" * 64,
                }
            ],
        }
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    manifest = dict(manifest)
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if tamper:
        manifest["base_model_id"] = "tampered-model"
    (tmp_path / "training_manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_load_training_manifest_roundtrip(tmp_path):
    _make_adapter(tmp_path)
    m = load_training_manifest(tmp_path)
    assert m is not None
    assert m["base_model_id"] == "qwen-0.8b"


def test_load_training_manifest_missing_returns_none(tmp_path):
    assert load_training_manifest(tmp_path) is None


def test_verify_manifest_ok(tmp_path):
    _make_adapter(tmp_path)
    m = load_training_manifest(tmp_path)
    assert verify_manifest(tmp_path, m) == m["adapter_sha256"]


def test_verify_manifest_tamper_detected(tmp_path):
    _make_adapter(tmp_path, tamper=True)
    m = load_training_manifest(tmp_path)
    with pytest.raises(AdapterProvenanceError) as ei:
        verify_manifest(tmp_path, m)
    assert ei.value.reason.startswith("manifest body hash mismatch")


def test_verify_manifest_weights_mismatch(tmp_path):
    _make_adapter(tmp_path)
    m = load_training_manifest(tmp_path)
    (tmp_path / "adapters.safetensors").write_bytes(b"rewritten")
    with pytest.raises(AdapterProvenanceError) as ei:
        verify_manifest(tmp_path, m)
    assert "weights hash mismatch" in ei.value.reason


def test_classify_static_is_t0(tmp_path):
    _make_adapter(tmp_path)
    assert classify_manifest(load_training_manifest(tmp_path)) == "T0"


def test_classify_live_traffic_is_t1(tmp_path):
    _make_adapter(
        tmp_path,
        manifest={
            "schema_version": 1,
            "adapter_sha256": hashlib.sha256(b"weights").hexdigest(),
            "training_data_sources": [
                {"source_id": "live/session", "origin": "live_traffic"}
            ],
        },
    )
    assert classify_manifest(load_training_manifest(tmp_path)) == "T1"


def test_classify_unknown_origin_is_t1(tmp_path):
    _make_adapter(
        tmp_path,
        manifest={
            "schema_version": 1,
            "adapter_sha256": hashlib.sha256(b"weights").hexdigest(),
            "training_data_sources": [{"source_id": "sft/x"}],
        },
    )
    assert classify_manifest(load_training_manifest(tmp_path)) == "T1"


def test_check_ok_t0(tmp_path):
    _make_adapter(tmp_path)
    summary = check_adapter_provenance(tmp_path)
    assert summary["tier"] == "T0"
    assert summary["verified"] is True


def test_check_t1_without_confirmation_refused(tmp_path):
    _make_adapter(
        tmp_path,
        manifest={
            "schema_version": 1,
            "adapter_sha256": hashlib.sha256(b"weights").hexdigest(),
            "training_data_sources": [
                {"source_id": "live/s", "origin": "live_traffic"}
            ],
        },
    )
    with pytest.raises(AdapterProvenanceError) as ei:
        check_adapter_provenance(tmp_path)
    assert ei.value.field == "data_sources"
    summary = check_adapter_provenance(tmp_path, confirmed=True)
    assert summary["tier"] == "T1"
    assert summary["confirmed"] is True


def test_check_missing_manifest_allowed_by_default(tmp_path):
    (tmp_path / "adapters.safetensors").write_bytes(b"w")
    summary = check_adapter_provenance(tmp_path)
    assert summary["tier"] == "T2"
    assert summary["verified"] is False


def test_check_missing_manifest_required_refused(tmp_path):
    (tmp_path / "adapters.safetensors").write_bytes(b"w")
    with pytest.raises(AdapterProvenanceError) as ei:
        check_adapter_provenance(tmp_path, require_manifest=True)
    assert ei.value.field == "manifest"
