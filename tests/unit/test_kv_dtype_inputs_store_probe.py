# SPDX-License-Identifier: Apache-2.0
# Aliased model names resolve to the local model store at serve time;
# the KV dtype safelist must read their config.json (issue: Inkling-2
# served int4 instead of bf16 when launched by alias name).

import json
import os

import pytest

from fusion_mlx.cli_serve.preflight import _gather_kv_cache_dtype_inputs


@pytest.fixture
def store_model(tmp_path, monkeypatch):
    store = tmp_path / "models"
    name = "Inkling-2-Mini-oQ4e-mtp"
    model_dir = store / name
    model_dir.mkdir(parents=True)
    model_dir.joinpath("config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "sliding_window": None})
    )
    orig = os.path.expanduser

    def fake_expanduser(p):
        if p.startswith("~/.fusion-mlx"):
            return os.path.join(str(tmp_path), p[len("~/.fusion-mlx") :].lstrip("/"))
        return orig(p)

    monkeypatch.setattr(os.path, "expanduser", fake_expanduser)
    return name


def test_store_probe_reads_config_for_alias_name(store_model):
    hf_cfg, alias_meta = _gather_kv_cache_dtype_inputs(store_model)
    assert hf_cfg is not None
    assert hf_cfg.get("model_type") == "inkling2_loop"


def test_store_probe_fires_only_when_hf_cache_misses(store_model):
    # No HF hub cache entry exists in this tmp home; the store probe is
    # the only path that can supply the config.
    hf_cfg, _ = _gather_kv_cache_dtype_inputs(store_model)
    assert hf_cfg is not None


def test_missing_model_returns_none(tmp_path, monkeypatch):
    orig = os.path.expanduser

    def fake_expanduser(p):
        if p.startswith("~/.fusion-mlx"):
            return os.path.join(str(tmp_path), p[len("~/.fusion-mlx") :].lstrip("/"))
        return orig(p)

    monkeypatch.setattr(os.path, "expanduser", fake_expanduser)
    hf_cfg, _ = _gather_kv_cache_dtype_inputs("no-such-model-xyz")
    assert hf_cfg is None
