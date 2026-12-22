# SPDX-License-Identifier: Apache-2.0
"""Issue #2056: save_native/load_native promoted into fusion_mlx.public_api."""

from __future__ import annotations

import mlx.core as mx
import pytest

import fusion_mlx.public_api as public_api

mx = pytest.importorskip("mlx.core")


class _TinyModel:
    def parameters(self):
        return {"layers.0.weight": mx.ones((2, 2))}

    def load_weights(self, path):
        from mlx.utils import tree_unflatten

        weights = mx.load(str(path))
        self._loaded = tree_unflatten(list(weights.items()))
        return self

    def update(self, params):
        self._params = params


def test_save_native_in_public_all():
    assert "save_native" in public_api.__all__
    assert "load_native" in public_api.__all__


def test_save_native_reexports_match_internal():
    from fusion_mlx.video.musetalk_mlx.utils.weights import load_native, save_native

    assert public_api.save_native is save_native
    assert public_api.load_native is load_native


def test_native_round_trip(tmp_path):
    model = _TinyModel()
    path = tmp_path / "native.safetensors"
    public_api.save_native(model, path)
    assert path.exists()
    loaded = public_api.load_native(_TinyModel(), path)
    from mlx.utils import tree_flatten

    weights = dict(tree_flatten(loaded._loaded))
    assert "layers.0.weight" in weights
    assert mx.allclose(weights["layers.0.weight"], mx.ones((2, 2))).item()
