# SPDX-License-Identifier: Apache-2.0
# #1768: CISPO objective for the GRPO trainer (MiniMax-M1, arXiv 2506.10985).
# Token-level loss with a stop-gradient IS weight clamped from above;
# "grpo" default keeps the pre-#1768 PPO-clipped behavior bit-identical.

import mlx.core as mx
import mlx.nn as nn
import pytest

from fusion_mlx.training.grpo import (
    GRPOConfig,
    GRPOTrainer,
    _seq_logprob_differentiable,
)


class GradModel(nn.Module):
    # Tiny differentiable model: embedding + head so trainable params exist
    # and gradients flow. vocab=16, dim=8.
    def __init__(self, vocab=16, dim=8):
        super().__init__()
        self.vocab = vocab
        self.embed = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def __call__(self, inputs, cache=None):
        ids = inputs.reshape(-1)
        x = self.embed(ids)
        logits = self.head(x)[None, :]
        return logits


class FakeTokenizer:
    def __init__(self, vocab=16):
        self.vocab = vocab
        self.eos_token_id = 15

    def encode(self, text):
        return [ord(c) % self.vocab for c in text]

    def decode(self, ids):
        return "x" * len(ids)


def _cispo_batch():
    return [
        {
            "prompt_ids": [1, 2],
            "completion_ids": [3, 4],
            "ref_logprob": -1.5,
            "ref_logprobs": [-0.7, -0.8],
            "advantage": 1.0,
        },
        {
            "prompt_ids": [1],
            "completion_ids": [5],
            "ref_logprob": -2.0,
            "ref_logprobs": [-2.0],
            "advantage": -1.0,
        },
    ]


class TestConfigValidation:
    def test_default_objective_is_grpo(self):
        cfg = GRPOConfig()
        assert cfg.objective == "grpo"
        assert cfg.cispo_epsilon == 1.0

    def test_unknown_objective_fails_visibly(self):
        with pytest.raises(ValueError, match="objective"):
            GRPOConfig(objective="reinforce")

    def test_cispo_objective_accepted(self):
        assert GRPOConfig(objective="cispo").objective == "cispo"

    def test_nonpositive_epsilon_fails(self):
        with pytest.raises(ValueError, match="cispo_epsilon"):
            GRPOConfig(cispo_epsilon=0.0)

    def test_to_dict_includes_new_keys(self):
        d = GRPOConfig(objective="cispo", cispo_epsilon=0.5).to_dict()
        assert d["objective"] == "cispo"
        assert d["cispo_epsilon"] == 0.5


class TestCispoLoss:
    def test_loss_finite_and_positive_ratio(self):
        model = GradModel(vocab=16, dim=8)
        trainer = GRPOTrainer(
            model, FakeTokenizer(), "fake-path", GRPOConfig(objective="cispo")
        )
        loss, mean_ratio = trainer._cispo_loss(model, _cispo_batch())
        assert mx.isfinite(loss).item()
        assert mx.isfinite(mean_ratio).item()
        assert float(mean_ratio) > 0

    def test_gradient_flows_through_policy_logprob(self):
        model = GradModel(vocab=16, dim=8)
        trainer = GRPOTrainer(
            model, FakeTokenizer(), "fake-path", GRPOConfig(objective="cispo")
        )

        lvg = nn.value_and_grad(model, trainer._cispo_loss)
        _, grad = lvg(model, _cispo_batch())
        from mlx.utils import tree_flatten

        flat = tree_flatten(grad)
        assert len(flat) > 0
        assert any(
            g is not None and float(mx.abs(g).max()) > 0 for _, g in flat
        ), "CISPO gradient starved: IS weight must not cut the policy logprob path"

    def test_epsilon_clamps_is_weight_from_above(self):
        # Build a sample whose ratio far exceeds 1+eps: policy logprob >> ref.
        model = GradModel(vocab=16, dim=8)
        cfg = GRPOConfig(objective="cispo", cispo_epsilon=0.5)
        trainer = GRPOTrainer(model, FakeTokenizer(), "fake-path", cfg)
        per_token, _ = _seq_logprob_differentiable(
            model, mx.array([1, 2]), mx.array([3])
        )
        # ref far below policy -> ratio = exp(policy - ref) >> 2.0
        batch = [
            {
                "prompt_ids": [1, 2],
                "completion_ids": [3],
                "ref_logprob": float(per_token) - 10.0,
                "ref_logprobs": [float(per_token) - 10.0],
                "advantage": 1.0,
            }
        ]
        loss, _ = trainer._cispo_loss(model, batch)
        # With w clamped at 1.5 (stop-grad), loss = -1.5 * mean(per_token),
        # so d(loss)/d(params) matches 1.5 * d(mean per_token)/d(params).
        lvg_cispo = nn.value_and_grad(model, trainer._cispo_loss)
        _, grad_cispo = lvg_cispo(model, batch)

        def scaled_lp(m, _b):
            _, s = _seq_logprob_differentiable(m, mx.array([1, 2]), mx.array([3]))
            return -1.5 * s

        lvg_scaled = nn.value_and_grad(model, scaled_lp)
        _, grad_scaled = lvg_scaled(model, None)

        from mlx.utils import tree_flatten

        a = dict(tree_flatten(grad_cispo))
        b = dict(tree_flatten(grad_scaled))
        assert set(a) == set(b)
        for k in a:
            assert mx.allclose(a[k], b[k], rtol=1e-4, atol=1e-6), k

    def test_empty_completion_skipped(self):
        model = GradModel(vocab=16, dim=8)
        trainer = GRPOTrainer(
            model, FakeTokenizer(), "fake-path", GRPOConfig(objective="cispo")
        )
        batch = [
            {
                "prompt_ids": [1],
                "completion_ids": [],
                "ref_logprob": 0.0,
                "ref_logprobs": [],
                "advantage": 1.0,
            }
        ]
        loss, mean_ratio = trainer._cispo_loss(model, batch)
        assert float(loss) == 0.0
        assert float(mean_ratio) == 0.0

    def test_all_empty_batch_zero(self):
        model = GradModel(vocab=16, dim=8)
        trainer = GRPOTrainer(
            model, FakeTokenizer(), "fake-path", GRPOConfig(objective="cispo")
        )
        loss, mean_ratio = trainer._cispo_loss(model, [])
        assert float(loss) == 0.0
        assert float(mean_ratio) == 0.0


class TestBackcompat:
    def test_grpo_loss_unchanged_without_objective_key(self):
        model = GradModel(vocab=16, dim=8)
        trainer = GRPOTrainer(model, FakeTokenizer(), "fake-path", GRPOConfig())
        batch = [
            {
                "prompt_ids": [1, 2],
                "completion_ids": [3],
                "ref_logprob": -1.0,
                "advantage": 1.0,
            }
        ]
        loss, mean_ratio = trainer._grpo_loss(model, batch)
        assert mx.isfinite(loss).item()
        assert float(mean_ratio) > 0

    def test_ref_logprob_returns_sequence_sum(self):
        trainer = GRPOTrainer(
            GradModel(), FakeTokenizer(), "fake-path", GRPOConfig()
        )
        calls = {}

        def fake_detail(prompt_ids, completion_ids):
            calls["n"] = calls.get("n", 0) + 1
            return -1.25, [-0.5, -0.75]

        trainer._ref_logprob_detail = fake_detail
        assert trainer._ref_logprob([1], [2, 3]) == -1.25
        assert calls["n"] == 1
