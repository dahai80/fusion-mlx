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


def _quota_laws():
    # p0 puts mass on token 2; q0 uniform. r = p/q = [0.4, 0.4, 2.8, 0.4].
    # Solved thresholds (b=2): D = [1.75, 0.75, 0], x = 0.2625. Check 1 on
    # d0 (id 1, r=0.4 < D_2=0.75) always rejects; check 2 on the sibling
    # (id 2, r=2.8 > D_2) always accepts.
    import numpy as np

    p0 = np.array([0.1, 0.1, 0.7, 0.1])
    q0 = np.array([0.25, 0.25, 0.25, 0.25])
    return p0, q0


def _quota_cycle_batch(monkeypatch, draft_id=1, pos1=None):
    import mlx.core as mx
    import numpy as np

    batch, state, calls = _cycle_batch(monkeypatch, False, draft_id)
    p0, q0 = _quota_laws()
    # _cycle_batch stubs draft_accept_lp with a (3,)-shaped zeros row; the
    # quota laws here are vocab-4. Give the state the real draft law row.
    import mlx.core as mx

    state.draft_accept_lp = mx.log(mx.array(q0))
    # Position-1 verify law: mass on the mock's drafted token (draft_id) so
    # the standard chain test at position 1 is deterministic when needed.
    p1 = np.array([0.05, 0.1, 0.8, 0.05]) if pos1 is None else pos1
    log = lambda v: mx.log(mx.array(v))
    # Identity: verify lps arrive as log-softmax of the crafted logits
    # (= log p0 rows); the draft law is state.draft_accept_lp (= log q0).
    monkeypatch.setattr(bg, "_accept_lp_for", lambda sampler, lp: lp)
    logits = mx.stack([log(p0), log(p1), log(p0)]).reshape(1, 3, 4)
    monkeypatch.setattr(
        bg,
        "_call_backbone",
        lambda *args, **kwargs: (logits, mx.zeros((1, 3, 4)), None),
    )
    # Deterministic sibling draw: candidate 2.
    monkeypatch.setattr(
        bg, "_quota_draw_siblings", lambda law, n: [mx.array([2], dtype=mx.uint32)]
    )
    # Deterministic host RNG (u=0.5 < 1 accepts whenever a=1; the check-1
    # accept prob is exactly 0 so the value never matters there).
    monkeypatch.setattr(bg, "_quota_rng", lambda: np.random.default_rng(7))
    return batch, state, calls


def test_quota_position0_emits_sibling_and_rolls_back_chain(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_QUOTA_ACCEPT", "1")
    monkeypatch.setenv("FUSION_MLX_QUOTA_BRANCHES", "2")
    batch, state, calls = _quota_cycle_batch(monkeypatch, draft_id=1)
    bg._run_verify_cycle_chain(batch, state)
    # Quota check 1 rejected d0 (id 1), check 2 accepted the sibling (id 2).
    assert [entry[0] for entry in state.queue] == [2]
    assert state.queue[0][2] == "verify"
    assert state.stats.rejects == 1
    assert state.stats.accept_depth == [0]
    # Next cycle seeded off the position-0 hidden with the emitted token.
    assert state.next_main.tolist() == [2]


def test_quota_disabled_keeps_standard_chain(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_QUOTA_ACCEPT", "0")
    # d0 = 2 (r=2.8 -> standard-accept), d1 = 1 (pos-1 law mass on 1).
    batch, state, calls = _quota_cycle_batch(monkeypatch, draft_id=2)
    bg._run_verify_cycle_chain(batch, state)
    # Standard path: both positions accepted -> drafts + bonus emitted.
    assert len(state.queue) == 3
    assert state.stats.accept_depth == [2]


def test_quota_greedy_path_untouched(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_QUOTA_ACCEPT", "1")
    monkeypatch.setenv("FUSION_MLX_QUOTA_BRANCHES", "2")
    batch, state, calls = _cycle_batch(monkeypatch, True, 1)
    # Greedy must never reach the quota decision (no host RNG, no siblings).
    monkeypatch.setattr(
        bg,
        "_quota_rng",
        lambda: (_ for _ in ()).throw(AssertionError("greedy must not use quota")),
    )
    bg._run_verify_cycle_chain(batch, state)
    assert calls["reductions"] == 0
    assert [entry[0] for entry in state.queue] == [1, 1, 1]
    assert state.stats.accept_depth == [2]
