# SPDX-License-Identifier: Apache-2.0
# Tests for per-sample loss weighting (#1787). Numeric cases gate on real
# mlx: the weighted CE path builds real mx arrays and a real nn.Module.

import inspect
import json

import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn

    _HAS_REAL_MLX = inspect.isclass(nn.Module)
except Exception:  # noqa: BLE001
    _HAS_REAL_MLX = False


def _write_train_jsonl(tmp_path, rows):
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_read_sample_weights_happy(tmp_path):
    from fusion_mlx.training.weights import read_sample_weights

    _write_train_jsonl(
        tmp_path,
        [{"messages": [], "weight": 1.0}, {"messages": [], "weight": 0.25}],
    )
    assert read_sample_weights(tmp_path, "weight") == [1.0, 0.25]


def test_read_sample_weights_missing_field_fails(tmp_path):
    from fusion_mlx.training.weights import read_sample_weights

    _write_train_jsonl(tmp_path, [{"messages": [], "weight": 1.0}, {"messages": []}])
    with pytest.raises(ValueError, match="missing on train.jsonl"):
        read_sample_weights(tmp_path, "weight")


def test_read_sample_weights_non_numeric_fails(tmp_path):
    from fusion_mlx.training.weights import read_sample_weights

    _write_train_jsonl(tmp_path, [{"messages": [], "weight": "high"}])
    with pytest.raises(ValueError, match="not a number"):
        read_sample_weights(tmp_path, "weight")


def test_read_sample_weights_negative_fails(tmp_path):
    from fusion_mlx.training.weights import read_sample_weights

    _write_train_jsonl(tmp_path, [{"messages": [], "weight": -0.5}])
    with pytest.raises(ValueError, match="negative"):
        read_sample_weights(tmp_path, "weight")


def test_read_sample_weights_empty_fails(tmp_path):
    from fusion_mlx.training.weights import read_sample_weights

    _write_train_jsonl(tmp_path, [])
    with pytest.raises(ValueError, match="No rows"):
        read_sample_weights(tmp_path, "weight")


def test_config_rejects_weight_with_packing():
    from fusion_mlx.training.service import FineTuneConfig

    cfg = FineTuneConfig(sample_weight_key="weight", pack_sequences=True)
    with pytest.raises(ValueError, match="sample_weight_key is incompatible"):
        cfg.validate()


def test_config_rejects_weight_with_chunked_ce():
    from fusion_mlx.training.service import FineTuneConfig

    cfg = FineTuneConfig(sample_weight_key="weight", chunked_ce_loss=True)
    with pytest.raises(ValueError, match="sample_weight_key is incompatible"):
        cfg.validate()


def test_config_weight_plumbed_to_mlx_args():
    from fusion_mlx.training.service import FineTuneConfig

    cfg = FineTuneConfig(sample_weight_key="weight")
    args = cfg.to_mlx_args(
        adapter_path="/tmp/adapter", data_path="/tmp/data", model_path="/tmp/model"
    )
    assert args_dict_get(args, "sample_weight_key") == "weight"
    plain = FineTuneConfig().to_mlx_args(
        adapter_path="/tmp/adapter", data_path="/tmp/data", model_path="/tmp/model"
    )
    assert args_dict_get(plain, "sample_weight_key") == ""


def args_dict_get(args, key):
    return args[key] if isinstance(args, dict) else getattr(args, key)


def test_weight_key_default_backward_compatible():
    from dataclasses import fields

    from fusion_mlx.training.service import FineTuneConfig

    names = {f.name for f in fields(FineTuneConfig)}
    assert "sample_weight_key" in names
    assert FineTuneConfig().sample_weight_key == ""


@pytest.mark.skipif(not _HAS_REAL_MLX, reason="needs real mlx")
def test_weighted_loss_matches_manual_computation():
    from fusion_mlx.training.weights import make_loss_and_iterator

    class TinyModel(nn.Module):
        def __init__(self, vocab=16):
            super().__init__()
            self.head = nn.Linear(4, vocab)

        def __call__(self, tokens):
            b, t = tokens.shape
            feats = mx.zeros((b, t, 4))
            return self.head(feats)

    rows = [
        (list(range(1, 9)), 0),
        (list(range(10, 18)), 0),
    ]
    weights = [1.0, 0.5]

    class _DS:
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            return rows[i]

    loss_fn, iter_fn = make_loss_and_iterator({1: weights})
    batches = list(iter_fn(_DS(), batch_size=2, max_seq_length=32))
    assert len(batches) == 1
    batch = batches[0]
    model = TinyModel()
    # Eval mode not needed: no dropout; compute loss through the weighted path.

    from fusion_mlx.training.weights import _batch_rows

    token = _batch_rows.set((1, [0, 1]))
    try:
        value, ntoks = loss_fn(model, batch[0], batch[1])
    finally:
        _batch_rows.reset(token)
    mx.eval(value, ntoks)

    inputs = batch[0][:, :-1]
    targets = batch[0][:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= batch[1][:, 0:1], steps <= batch[1][:, 1:])
    w = mx.array(weights)[:, None]
    wmat = w * mask.astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, targets) * wmat
    expected = ce.astype(mx.float32).sum() / wmat.sum()
    mx.eval(expected)
    assert ntoks.item() == int(mask.sum().item())
    assert abs(value.item() - expected.item()) < 1e-5


@pytest.mark.skipif(not _HAS_REAL_MLX, reason="needs real mlx")
def test_unknown_dataset_falls_back_to_default_loss():
    import mlx_lm.tuner.trainer as mlx_trainer

    from fusion_mlx.training.weights import _batch_rows, make_loss_and_iterator

    class TinyModel(nn.Module):
        def __init__(self, vocab=16):
            super().__init__()
            self.head = nn.Linear(4, vocab)

        def __call__(self, tokens):
            b, t = tokens.shape
            return self.head(mx.zeros((b, t, 4)))

    loss_fn, _ = make_loss_and_iterator({})  # no dataset registered
    batch = mx.array([[1, 2, 3, 4, 0], [5, 6, 7, 8, 0]])
    lengths = mx.array([(0, 4), (0, 4)])
    model = TinyModel()
    token = _batch_rows.set((999, [0, 1]))
    try:
        value, ntoks = loss_fn(model, batch, lengths)
        expected, exp_ntoks = mlx_trainer.default_loss(model, batch, lengths)
    finally:
        _batch_rows.reset(token)
    mx.eval(value, expected)
    assert abs(value.item() - expected.item()) < 1e-6
    assert ntoks.item() == exp_ntoks.item()
