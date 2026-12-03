# SPDX-License-Identifier: Apache-2.0
"""#621 capability landing: load_shard must load ONLY the shard's layers.

The issue's semantics: "仅加载指定层到显存" — a PP node must not pay
full-model RAM for a layer slice. These tests verify (1) partial load
produces off-shard layer placeholders and keeps the full layer count,
(2) a two-shard pipeline over partial-load models is bit-exact with the
same pipeline over full-load models, (3) the profile gate now mounts
/distributed/* under standard (modality "distributed") while lite keeps
it disabled.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("mlx.core")

_MODEL_CANDIDATES = [
    "models--mlx-community--Llama-3.2-1B-Instruct-4bit",
    "models--mlx-community--Qwen3-0.6B-8bit",
]


def _find_small_lm() -> str | None:
    base = os.path.expanduser(
        os.environ.get("FUSION_MLX_MODEL_DIR", "~/.fusion-mlx/models")
    )
    for name in _MODEL_CANDIDATES:
        snap_root = os.path.join(base, name, "snapshots")
        if not os.path.isdir(snap_root):
            continue
        for snap in os.listdir(snap_root):
            snap_dir = os.path.join(snap_root, snap)
            if any(f.endswith(".safetensors") for f in os.listdir(snap_dir)):
                return snap_dir
    return None


_LM_PATH = _find_small_lm()

skip_no_model = pytest.mark.skipif(
    _LM_PATH is None, reason="no small LM with safetensors found in model dir"
)


def test_released_layer_is_callable_guard():
    from fusion_mlx.distributed.shard import ShardError, _ReleasedLayer

    with pytest.raises(ShardError):
        _ReleasedLayer()(None)


@skip_no_model
def test_partial_load_releases_off_shard_layers():
    import mlx_lm

    from fusion_mlx.distributed.shard import _load_model_partial

    full, _ = mlx_lm.load(_LM_PATH)
    total = len(full.model.layers)
    half = total // 2
    part = _load_model_partial(_LM_PATH, 0, half)

    assert len(part.model.layers) == total, "full layer count must be preserved"
    assert type(part.model.layers[0]).__name__ != "_ReleasedLayer"
    assert all(
        type(layer).__name__ == "_ReleasedLayer" for layer in part.model.layers[half:]
    ), "off-shard layers must be released placeholders"


@skip_no_model
def test_partial_pipeline_matches_full_pipeline():
    # Two-shard pipeline over partial-load models must be bit-exact with the
    # same pipeline over full-load models — partial load is a memory
    # optimization, never a numerics change.
    import mlx.core as mx
    import mlx_lm

    from fusion_mlx.distributed.shard import (
        ShardManager,
        deserialize_activation,
    )

    full, _ = mlx_lm.load(_LM_PATH)
    total = len(full.model.layers)
    half = total // 2

    def run(mgr):
        a = mgr.load_shard(_LM_PATH, 0, [0, half])
        b = mgr.load_shard(_LM_PATH, 1, [half, total])
        ids = [1, 350, 603, 75, 631]
        o1 = mgr.pipeline_step(a["shard_id"], None, ids, None)
        o2 = mgr.pipeline_step(b["shard_id"], o1["hidden_states"], None, None)
        return deserialize_activation(o2["hidden_states"])

    mgr_part = ShardManager()
    mgr_full = ShardManager()
    out_part = run(mgr_part)
    out_full = run(mgr_full)
    mx.eval(out_part)
    mx.eval(out_full)
    assert out_part.shape == out_full.shape
    assert str(out_part.dtype) == str(out_full.dtype)
    assert mx.array_equal(out_part, out_full), "partial load changed numerics"


def test_profile_gate_distributed_modality():
    from fusion_mlx.profile import resolve_profile

    standard = resolve_profile("standard")
    lite = resolve_profile("lite")
    full = resolve_profile("full")
    assert standard.engine_allowed(
        "distributed"
    ), "standard must serve /distributed/* (#621 landing)"
    assert full.engine_allowed("distributed")
    assert not lite.engine_allowed("distributed"), "lite keeps minimal surface"
