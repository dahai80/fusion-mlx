import numpy as np
import pytest

from fusion_mlx.speculative.mtp.quota_accept import (
    accept_probs_per_token,
    fallback_law,
    fit_thresholds,
    fit_thresholds_sorted,
    quota_accept_prob,
    quota_accept_probs_from_r,
    sample_multi_candidate,
)


def _random_laws(rng: np.random.Generator, vocab: int):
    p = rng.dirichlet(np.ones(vocab) * 0.6)
    q = rng.dirichlet(np.ones(vocab) * 0.9)
    return p, q


def test_b1_reduces_to_standard_rejection():
    # With b=1 the quota rule must coincide with the classic Leviathan
    # rule: accept prob min(1, p/q), fallback (p - q)_+ normalized.
    rng = np.random.default_rng(0)
    p, q = _random_laws(rng, 16)
    d = fit_thresholds(p, q, 1)
    assert d.shape == (1,)
    assert d[0] == pytest.approx(1.0, abs=1e-5)
    a = accept_probs_per_token(p, q, d)[0]
    np.testing.assert_allclose(a, np.minimum(1.0, p / q), atol=1e-5)
    fb = fallback_law(p, q, d)
    x = np.maximum(p - q, 0.0).sum()
    np.testing.assert_allclose(fb, np.maximum(p - q, 0.0) / x, atol=1e-5)


def test_thresholds_monotone_positive():
    rng = np.random.default_rng(1)
    for _ in range(8):
        p, q = _random_laws(rng, 12)
        b = int(rng.integers(2, 6))
        d = fit_thresholds(p, q, b)
        assert d.shape == (b,)
        assert np.all(d > 0)
        assert np.all(np.diff(d) < 0)
        assert d[0] - d[1] == pytest.approx(1.0, abs=1e-6)


def test_fallback_normalization_matches_reject_mass():
    rng = np.random.default_rng(2)
    p, q = _random_laws(rng, 16)
    b = 3
    d = fit_thresholds(p, q, b)
    fb = fallback_law(p, q, d)
    assert np.all(fb >= 0)
    assert fb.sum() == pytest.approx(1.0, abs=1e-9)
    # Fallback mass must equal the total all-reject probability.
    matrix = accept_probs_per_token(p, q, d)
    # All-reject probability: product of per-check reject masses under q.
    rho = 1.0 - np.sum(q[None, :] * matrix, axis=1)
    reject_mass = float(np.prod(rho))
    # x (all-reject prob) is the unnormalized fallback mass — the
    # distribution-exactness identity of the quota rule.
    unnorm = np.maximum(p - d[0] * q, 0.0)
    x_fit = unnorm.sum()
    assert x_fit == pytest.approx(reject_mass, rel=1e-6)


def test_output_law_exact_b2_empirical():
    # Empirical output law vs p: total variation bounded at float64
    # sampling noise for a seeded run (issue #2105 acceptance gate).
    rng = np.random.default_rng(3)
    vocab = 8
    p, q = _random_laws(rng, vocab)
    b = 2
    d = fit_thresholds(p, q, b)
    n = 400_000
    counts = np.zeros(vocab)
    for _ in range(n):
        cands = rng.choice(vocab, size=b, p=q)
        tok = sample_multi_candidate(p, q, d, cands, rng)
        counts[tok] += 1
    emp = counts / n
    tvd = 0.5 * np.abs(emp - p).sum()
    # 400k multinomial draws over 8 bins: expected TVD noise ~0.003.
    assert tvd < 0.01, f"TVD {tvd:.4f} exceeds gate"


def test_accept_prob_bounds():
    rng = np.random.default_rng(4)
    p, q = _random_laws(rng, 16)
    d = fit_thresholds(p, q, 4)
    cands = rng.choice(16, size=4, p=q)
    a = quota_accept_prob(p, q, d, cands)
    assert np.all(a >= 0.0)
    assert np.all(a <= 1.0)


def test_fit_thresholds_sorted_matches_full():
    # The wiring's hot path feeds pre-sorted (r, q) arrays; the sorted
    # entry point must produce the same threshold chain as the full one.
    rng = np.random.default_rng(5)
    for _ in range(8):
        p, q = _random_laws(rng, 24)
        b = int(rng.integers(2, 6))
        r = np.where(q > 0.0, p / np.where(q > 0.0, q, 1.0), np.inf)
        order = np.argsort(r)
        d_full = fit_thresholds(p, q, b)
        d_sorted = fit_thresholds_sorted(r[order], q[order], b)
        np.testing.assert_allclose(d_full, d_sorted, atol=1e-9)


def test_probs_from_r_matches_matrix_lookup():
    rng = np.random.default_rng(6)
    for _ in range(8):
        p, q = _random_laws(rng, 20)
        b = int(rng.integers(2, 6))
        d = fit_thresholds(p, q, b)
        cands = rng.choice(20, size=b, p=q)
        a_full = quota_accept_prob(p, q, d, cands)
        r = np.where(q > 0.0, p / np.where(q > 0.0, q, 1.0), np.inf)
        a_fast = quota_accept_probs_from_r(r[cands], d)
        np.testing.assert_allclose(a_full, a_fast, atol=1e-12)
