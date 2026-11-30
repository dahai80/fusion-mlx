# SPDX-License-Identifier: Apache-2.0
"""Tests for the Inkling-2 DSpark drafter port (#1782).

Synthetic tiny drafter — no checkpoint on disk needed. Real-mlx gate:
nn.Module subclasses fail on the CI MagicMock stub.
"""

import inspect
import json

import mlx.core as mx
import mlx.nn as nn
import pytest

try:
    from mlx_lm.models.cache import KVCache as _KVC

    _HAS_REAL_MLX = inspect.isclass(_KVC)
except Exception:  # noqa: BLE001
    _HAS_REAL_MLX = False

pytestmark = pytest.mark.skipif(
    not _HAS_REAL_MLX,
    reason="needs real mlx (drafter nn.Module subclasses fail on mock)",
)

_TINY_MTP = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "local_layer_ids": [0],
    "sliding_window_size": 64,
    "block_size": 8,
    "markov_rank": 8,
    "markov_head_type": "rnn_hidden",
    "target_layer_ids": [1, 3],
    "q_bias": False,
    "o_bias": False,
}


def _tiny_config(vocab=256, unpadded=250):
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "vocab_size": vocab,
            "unpadded_vocab_size": unpadded,
            "final_logit_softcapping": 30.0,
        },
        "mtp_config": dict(_TINY_MTP),
    }


def _write_checkpoint(tmp_path, vocab=256, unpadded=250):
    config = _tiny_config(vocab, unpadded)
    (tmp_path / "config.json").write_text(json.dumps(config))
    return config


def test_config_from_target_config(tmp_path):
    from fusion_mlx.speculative.inkling2.dspark_drafter import (
        Inkling2DSparkConfig,
    )

    config = _write_checkpoint(tmp_path)
    parsed = Inkling2DSparkConfig.from_target_config(config)
    assert parsed.block_size == 8
    assert parsed.markov_rank == 8
    assert parsed.target_layer_ids == [1, 3]
    assert parsed.unpadded_vocab_size == 250


def test_config_rejects_projection_biases():
    from fusion_mlx.speculative.inkling2.dspark_drafter import (
        Inkling2DSparkConfig,
    )

    config = _tiny_config()
    config["mtp_config"]["q_bias"] = True
    with pytest.raises(ValueError, match="projection biases"):
        Inkling2DSparkConfig.from_target_config(config)


def test_bundled_path_gate(tmp_path):
    from fusion_mlx.speculative.inkling2.dspark_drafter import (
        bundled_inkling2_dspark_path,
    )

    # No config at all.
    assert bundled_inkling2_dspark_path(tmp_path) is None
    # Config without mtp_config.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))
    assert bundled_inkling2_dspark_path(tmp_path) is None
    # mtp_config present but weights missing.
    config = _write_checkpoint(tmp_path)
    assert bundled_inkling2_dspark_path(tmp_path) is None
    # Wrong markov head type.
    config["mtp_config"]["markov_head_type"] = "other"
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "mtp.safetensors").write_bytes(b"x")
    assert bundled_inkling2_dspark_path(tmp_path) is None
    # All conditions met.
    config["mtp_config"]["markov_head_type"] = "rnn_hidden"
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert bundled_inkling2_dspark_path(tmp_path) is not None


def test_markov_head_fold_and_steps():
    import mlx.core as mx
    import mlx.nn as nn

    from fusion_mlx.speculative.inkling2.dspark_drafter import (
        Inkling2DSparkConfig,
        Inkling2DSparkModel,
    )

    config = Inkling2DSparkConfig.from_target_config(_tiny_config())
    model = Inkling2DSparkModel(config)
    lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    model.bind(_FakeTarget(lm_head))
    assert model.markov_head._fold_weight.shape == (config.vocab_size, 8)

    context = mx.random.normal((1, 4, 2 * config.hidden_size)).astype(mx.bfloat16)
    draft_hidden = mx.random.normal((1, 7, config.hidden_size)).astype(mx.bfloat16)
    model.markov_head.prepare_block(draft_hidden, context, [4], [0])
    base = mx.zeros((1, config.vocab_size), mx.float32)
    logits = model.markov_head.apply_step_logits(base, mx.array([[10]]))
    head = logits[..., : config.unpadded_vocab_size]
    assert bool(mx.isfinite(head).all())
    for _ in range(3):
        logits = model.markov_head.apply_step_logits(
            mx.zeros((1, config.vocab_size), mx.float32),
            mx.argmax(head, axis=-1),
        )
        head = logits[..., : config.unpadded_vocab_size]
        assert bool(mx.isfinite(head).all())


def test_target_vocab_mask_wins_over_drafter_vocab(tmp_path, monkeypatch):
    # The Markov head must mask the SERVED target's vocabulary: conversions
    # pad the vocab differently (oQ4e 200058 vs mlx-lm-format 200960).

    drafter_dir = tmp_path / "drafter"
    target_dir = tmp_path / "target"
    drafter_dir.mkdir()
    target_dir.mkdir()
    _write_checkpoint(drafter_dir, unpadded=200)
    target_config = _write_checkpoint(target_dir, unpadded=240)

    import fusion_mlx.speculative.inkling2.dspark_drafter as dspark_mod

    monkeypatch.setattr(
        dspark_mod.Inkling2DSparkModel,
        "load_weights",
        lambda self, items, strict=True: None,
    )
    monkeypatch.setattr(dspark_mod.mx, "load", lambda _path: {})
    model = dspark_mod.load_inkling2_dspark_model(
        drafter_dir, target_config_path=target_dir
    )
    assert model.config.unpadded_vocab_size == 240
    assert model.config.block_size == target_config["mtp_config"]["block_size"]


class _FakeTarget(nn.Module):
    def __init__(self, lm_head):
        super().__init__()
        self.lm_head = lm_head

        class _LM:
            pass

        lm = _LM()

        def embed(tokens):
            return mx.zeros((tokens.shape[0], 64))

        lm.embed = embed
        lm.embed_norm = nn.RMSNorm(64, eps=1e-6)

        class _Text:
            pass

        text = _Text()
        text.language_model = lm
        self.model = text
