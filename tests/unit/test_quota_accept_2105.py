# Issue #2105: multi-candidate sequential verification with a shared-quota
# acceptance rule (QuotaAccept algorithm sketch). Pure-rule module: given the
# target law p and drafter law q (float64), solve the quota thresholds
# (phi(D_j) = x + D_{j+1}, D_{b+1} = 0, D_1 - D_2 = 1), run the b-check
# acceptance with fallback draw from (p - D_1 q)_+, and verify the emitted
# law is exactly p (TVD at float64 tolerance).

import numpy as np
import pytest

from fusion_mlx.speculative.quota_accept import (
    accept_prob,
    accept_probs_from_r,
    fallback_law,
    quota_accept_decide,
    quota_accept_decide_sorted,
    quota_accept_sample,
    solve_thresholds,
    solve_thresholds_sorted,
)


def _random_laws(rng, vocab=64):
    p = rng.dirichlet(np.ones(vocab) * 0.6)
    q = rng.dirichlet(np.ones(vocab) * 0.6)
    return p, q


def test_b1_degenerates_to_standard_rejection():
    rng = np.random.default_rng(0)
    p, q = _random_laws(rng)
    D, x = solve_thresholds(p, q, 1)
    # b=1: D_2 = 0 and D_1 - D_2 = 1 -> D_1 == 1; x = sum(p - q)_+.
    assert D[0] == pytest.approx(1.0, abs=1e-9)
    assert x == pytest.approx(float(np.sum(np.maximum(p - q, 0.0))), abs=1e-9)


def test_thresholds_monotone_decreasing_and_nonneg():
    rng = np.random.default_rng(1)
    for _ in range(5):
        p, q = _random_laws(rng)
        D, x = solve_thresholds(p, q, 4)
        assert x >= 0.0
        for j in range(3):
            assert D[j] > D[j + 1] or (D[j] == 0.0 and D[j + 1] == 0.0)
        assert D[-1] >= 0.0


def test_fallback_mass_equals_all_reject_probability():
    rng = np.random.default_rng(2)
    p, q = _random_laws(rng)
    D, x = solve_thresholds(p, q, 3)
    # Raw (unnormalized) fallback mass must equal the all-reject probability.
    raw_mass = float(np.sum(np.maximum(p - D[0] * q, 0.0)))
    assert raw_mass == pytest.approx(x, abs=1e-9)
    # fallback_law returns the normalized draw law.
    fb = fallback_law(p, q, D[0])
    assert fb.sum() == pytest.approx(1.0, abs=1e-9)


def test_p_equals_q_zero_quota_always_accepts_first():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(32))
    D, x = solve_thresholds(p, p, 3)
    # p == q: no deficit to repair, fallback never drawn. Threshold family
    # is non-unique here (any t in [1,2) gives D_{b+1}=0, x=0) — exactness
    # of the emitted law is the invariant, not a specific D_1.
    assert x == pytest.approx(0.0, abs=1e-12)
    counts = np.zeros_like(p)
    for _ in range(20_000):
        tok, src = quota_accept_sample(p, p, 3, rng)
        counts[tok] += 1
        assert src == "quota"
    tvd = 0.5 * np.abs(counts / 20_000 - p).sum()
    assert tvd < 0.02


def test_emitted_law_exact_tvd_small():
    rng = np.random.default_rng(4)
    p, q = _random_laws(rng, vocab=32)
    counts = np.zeros_like(p)
    n = 120_000
    for _ in range(n):
        tok, _source = quota_accept_sample(p, q, 3, rng)
        counts[tok] += 1
    tvd = 0.5 * np.abs(counts / n - p).sum()
    assert tvd < 0.005


def test_emitted_law_exact_tvd_peaked_laws():
    # Peaked / near-deterministic laws are the degenerate case the naive
    # multi-candidate rule gets wrong; the quota rule must stay exact.
    rng = np.random.default_rng(5)
    vocab = 64
    p = np.zeros(vocab)
    p[:4] = [0.55, 0.25, 0.15, 0.05]
    q = np.zeros(vocab)
    q[2:8] = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04]
    counts = np.zeros(vocab)
    n = 150_000
    for _ in range(n):
        tok, _source = quota_accept_sample(p, q, 4, rng)
        counts[tok] += 1
    tvd = 0.5 * np.abs(counts / n - p).sum()
    assert tvd < 0.005


def test_more_candidates_shrink_fallback_mass():
    rng = np.random.default_rng(6)
    p, q = _random_laws(rng)
    xs = []
    for b in (1, 2, 4):
        _D, x = solve_thresholds(p, q, b)
        xs.append(x)
    assert xs[0] >= xs[1] >= xs[2]


def test_solve_thresholds_sorted_matches_full():
    # The wiring's hot path feeds pre-sorted (r, q) arrays off the device
    # argsort; the sorted entry point must reproduce the full-law chain.
    rng = np.random.default_rng(7)
    for _ in range(8):
        p, q = _random_laws(rng)
        b = int(rng.integers(2, 6))
        D_full, x_full = solve_thresholds(p, q, b)
        r = np.divide(p, q, out=np.full_like(p, np.inf), where=q > 0)
        order = np.argsort(r)
        D_sorted, x_sorted = solve_thresholds_sorted(r[order], q[order], b, p[order])
        np.testing.assert_allclose(D_sorted, D_full, atol=2e-6)
        assert x_sorted == pytest.approx(x_full, abs=2e-6)
        # p implied by q * r must give the same chain too (wiring path).
        D_impl, _x = solve_thresholds_sorted(r[order], q[order], b)
        np.testing.assert_allclose(D_impl, D_full, atol=2e-6)


def test_accept_probs_from_r_matches_full_vector():
    rng = np.random.default_rng(8)
    for _ in range(8):
        p, q = _random_laws(rng)
        b = int(rng.integers(2, 6))
        D, _x = solve_thresholds(p, q, b)
        cands = rng.choice(len(p), size=b, p=q / q.sum())
        r = np.divide(p, q, out=np.full_like(p, np.inf), where=q > 0)
        fast = accept_probs_from_r(r[cands], D)
        for j, y in enumerate(cands):
            d_next = D[j + 1] if j + 1 < len(D) else 0.0
            full = accept_prob(r, D[j], d_next)[y]
            assert fast[j] == pytest.approx(float(full), abs=1e-12)


def test_decide_sorted_matches_decide_distribution():
    # The sorted fast path must reproduce the full-law decide's threshold
    # chain and per-candidate acceptance probabilities. Decisions
    # themselves are u < a[j] rolls — with chains agreeing only to the
    # bisection tolerance, a u within 1e-6 of a prob legitimately flips,
    # so probabilities (not decisions) are the asserted invariant.
    rng = np.random.default_rng(9)
    for _ in range(20):
        p, q = _random_laws(rng)
        cands = list(rng.choice(len(p), size=3, p=q / q.sum()))
        _w, D_full, _x = quota_accept_decide(p, q, cands, rng)
        pn, qn = p / p.sum(), q / q.sum()
        r = np.divide(pn, qn, out=np.full_like(p, np.inf), where=qn > 0)
        order = np.argsort(r)
        _w, D_sorted, _x = quota_accept_decide_sorted(r[order], q[order], r[cands], rng)
        np.testing.assert_allclose(D_sorted, D_full, atol=2e-6)
        a_full = accept_probs_from_r(r[cands], D_full)
        a_sorted = accept_probs_from_r(r[cands], D_sorted)
        np.testing.assert_allclose(a_sorted, a_full, atol=1e-5)
