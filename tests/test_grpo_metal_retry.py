# Whole-step retry for macOS Metal "ImpactingInteractivity" command-buffer
# kills in the GRPO train step (GPU contention with WindowServer).
#
# A killed buffer leaves the step's output arrays marked evaluated with
# whatever the buffer wrote, and optimizer.update has already replaced the
# model's trainable params and the optimizer state with them. The kill is
# simulated faithfully: the step's eval really runs, then the new params and
# optimizer state are overwritten with NaNs before the Metal error is raised.
# A retry that merely re-evaluates would keep the NaNs; a correct retry
# restores the pre-step state and recomputes, matching one clean step.

from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_map

from fusion_mlx.training.grpo import GRPOConfig, GRPOTrainer

_KILL = (
    "[METAL] Command buffer execution failed: Impacting Interactivity "
    "(0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)"
)
_real_eval = mx.eval


class _Model(nn.Module):
    def __init__(self, vocab=16, dim=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def __call__(self, inputs, cache=None):
        return self.head(self.embed(inputs.reshape(-1)))[None, :]


class _Tok:
    eos_token_id = 15

    def encode(self, text):
        return [ord(c) % 16 for c in text]

    def decode(self, ids):
        return "x" * len(ids)


def _trainer(objective="grpo"):
    mx.random.seed(0)
    model = _Model()
    mx.eval(model.parameters())
    cfg = GRPOConfig(group_size=2, objective=objective)
    t = GRPOTrainer(model, _Tok(), "fake-path", cfg)
    t._sample_completions = lambda prompt_ids, n: [[3, 4], [5]][:n]
    t._compute_rewards = lambda prompt, comps: [1.0, 0.0][: len(comps)]
    t._ref_logprob_detail = lambda p, c: (-1.5, [-0.7] * len(c))
    return t


def _flat(t):
    return tree_flatten((t.model.trainable_parameters(), t.optimizer.state))


def _kill_first_steps(trainer, n_kills):
    # Wrap mx.eval: the step's eval (the one covering the live optimizer
    # state) runs for real, then the model's trainable params and the
    # optimizer state are poisoned and a Metal kill is raised.
    kills = []

    def nan(x):
        return x * mx.nan if isinstance(x, mx.array) else x

    def fake_eval(*args):
        state = trainer.optimizer.state
        if any(a is state for a in args) and len(kills) < n_kills:
            _real_eval(*args)
            trainer.model.update(tree_map(nan, trainer.model.trainable_parameters()))
            state.update(tree_map(nan, state))
            kills.append(1)
            raise RuntimeError(_KILL)
        return _real_eval(*args)

    return kills, fake_eval


@pytest.mark.parametrize("objective", ["grpo", "cispo"])
def test_kill_restores_and_recomputes_whole_step(objective):
    ref = _trainer(objective)
    ref_result = ref.train_step(["ab"])
    expected = _flat(ref)

    t = _trainer(objective)
    kills, fake_eval = _kill_first_steps(t, 1)
    with (
        patch.object(mx, "eval", side_effect=fake_eval),
        patch("fusion_mlx.training.grpo.time.sleep") as slept,
    ):
        result = t.train_step(["ab"])

    assert len(kills) == 1
    assert slept.call_count == 1
    got = _flat(t)
    assert [k for k, _ in got] == [k for k, _ in expected]
    for (k, a), (_, b) in zip(got, expected):
        assert mx.all(mx.isfinite(a)).item(), k
        assert mx.allclose(a, b).item(), k
    assert int(t.optimizer.state["step"]) == 1
    assert result.loss == pytest.approx(ref_result.loss)
    assert result.mean_ratio == pytest.approx(ref_result.mean_ratio)


def test_persistent_kill_raises_with_pre_step_state():
    t = _trainer()
    before = tree_flatten(t.model.trainable_parameters())
    kills, fake_eval = _kill_first_steps(t, 99)
    with (
        patch.object(mx, "eval", side_effect=fake_eval),
        patch("fusion_mlx.training.grpo.time.sleep") as slept,
    ):
        with pytest.raises(RuntimeError, match="ImpactingInteractivity"):
            t.train_step(["ab"])
    assert len(kills) == 3
    assert slept.call_count == 2
    after = tree_flatten(t.model.trainable_parameters())
    for (k, a), (_, b) in zip(after, before):
        assert mx.array_equal(a, b).item(), k
    assert int(t.optimizer.state["step"]) == 0


def test_non_metal_error_raises_without_retry():
    t = _trainer()

    def boom(*args):
        if any(a is t.optimizer.state for a in args):
            raise RuntimeError("boom")
        return _real_eval(*args)

    with (
        patch.object(mx, "eval", side_effect=boom),
        patch("fusion_mlx.training.grpo.time.sleep") as slept,
    ):
        with pytest.raises(RuntimeError, match="boom"):
            t.train_step(["ab"])
    assert slept.call_count == 0


def test_clean_step_has_no_retry():
    t = _trainer()
    with patch("fusion_mlx.training.grpo.time.sleep") as slept:
        t.train_step(["ab"])
    assert slept.call_count == 0
    assert int(t.optimizer.state["step"]) == 1
