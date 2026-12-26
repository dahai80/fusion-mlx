# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mlx.core as mx

from fusion_mlx.patches.mlx_lm_mtp import batch_generator as bg


class _Sampler:
    def __init__(self, temp):
        self.temp = temp

    def __call__(self, lp):
        return mx.argmax(lp, axis=-1)


def _cycle_batch(monkeypatch, greedy, accepted):
    calls = {"reductions": 0}
    sampler = _Sampler(0.0 if greedy else 0.7)
    monkeypatch.setattr(bg, "_resolve_sampler", lambda batch: sampler)
    monkeypatch.setattr(bg, "_proc_list", lambda batch: None)
    monkeypatch.setattr(bg, "_clear_rollback", lambda cache: None)
    monkeypatch.setattr(bg, "_rollback_after_reject", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        bg,
        "_accept_lp_for",
        lambda sampler, lp: (_ for _ in ()).throw(
            AssertionError("greedy must not compute acceptance probabilities")
        ),
    )
    monkeypatch.setattr(
        bg,
        "_step_mtp",
        lambda *args, **kwargs: (
            mx.array([accepted], dtype=mx.uint32),
            mx.array([0.0]),
            mx.zeros((1, 1, 4)),
        ),
    )
    logits = mx.array(
        [
            [[0.0, 8.0, 0.0], [0.0, 8.0, 0.0], [0.0, 8.0, 0.0]],
            [[0.0, 8.0, 0.0], [0.0, 8.0, 0.0], [0.0, 8.0, 0.0]],
        ]
    )
    monkeypatch.setattr(
        bg,
        "_call_backbone",
        lambda *args, **kwargs: (logits, mx.zeros((1, 3, 4)), None),
    )
    original = mx.logsumexp

    def tracked(*args, **kwargs):
        calls["reductions"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mx, "logsumexp", tracked)
    state = SimpleNamespace(
        chain_k=2,
        next_main=mx.array([0], dtype=mx.uint32),
        draft_tok=mx.array([accepted], dtype=mx.uint32),
        draft_lp=mx.zeros(3),
        # Production keeps draft_accept_lp vocab-shaped (2d.squeeze(0)); the
        # acceptance compare indexes it by draft token id. A (1,)-shaped stub
        # makes that index out-of-bounds, which MLX reads silently as garbage
        # and turned this test into a CI-only flake (assert 1 == 3).
        draft_accept_lp=mx.zeros(3),
        draft_id=accepted,
        draft_head_hidden=mx.zeros((1, 1, 4)),
        queue=[],
        stats=SimpleNamespace(
            backbone_ms=0.0,
            sample_ms=0.0,
            cache_ops_ms=0.0,
            mtp_head_ms=0.0,
            cycles=0,
            accepts=0,
            rejects=0,
            accept_depth=[],
        ),
    )
    batch = SimpleNamespace(model=object(), prompt_cache=[])
    return batch, state, calls


def test_greedy_chain_skips_log_softmax_and_acceptance_probabilities(monkeypatch):
    batch, state, calls = _cycle_batch(monkeypatch, True, 1)
    bg._run_verify_cycle_chain(batch, state)
    assert calls["reductions"] == 0
    assert [entry[0] for entry in state.queue] == [1, 1, 1]
    assert state.stats.accept_depth == [2]


def test_sampled_chain_keeps_acceptance_probability_path(monkeypatch):
    batch, state, calls = _cycle_batch(monkeypatch, False, 1)
    monkeypatch.setattr(bg, "_accept_lp_for", lambda sampler, lp: mx.zeros((1, 2)))
    bg._run_verify_cycle_chain(batch, state)
    assert calls["reductions"] == 1
    assert len(state.queue) == 3
