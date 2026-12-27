# SPDX-License-Identifier: Apache-2.0
"""QuotaAccept-style multi-candidate sequential acceptance (issue #2105).

Optimal verifier for b i.i.d. draft candidates drawn from the drafter law
q against the target law p, distribution-exact by construction:

- r = p/q, phi(D) = sum_y (D q(y) - p(y))_+
- thresholds D_j solve phi(D_j) = x + D_{j+1}, D_{b+1} = 0, D_1 - D_2 = 1
  (x = all-reject probability, found by 1-D root finding)
- check j accepts its candidate y with probability
  min(1, (r(y) - D_{j+1})_+ / (D_j - D_{j+1}))
- on total rejection the emitted token comes from (p - D_1 q)_+

Implemented from the algorithm sketch in issue #2105; exactness is
enforced by the TVD acceptance test rather than by consulting the
reference implementation. Host-side numpy: the laws are materialized
once per verify cycle in the gated serve path.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _phi(D: float, q_sorted: np.ndarray, r_sorted: np.ndarray) -> float:
    # phi(D) = sum_y q(y) * max(D - r(y), 0) over the q>0 support.
    # q_sorted / r_sorted are ascending in r; vectorized via searchsorted.
    if r_sorted[0] >= D:
        return 0.0
    k = int(np.searchsorted(r_sorted, D, side="left"))
    return float(D * q_sorted[:k].sum() - (q_sorted[:k] * r_sorted[:k]).sum())


def fit_thresholds(p: np.ndarray, q: np.ndarray, b: int) -> np.ndarray:
    """Solve the threshold chain D_1..D_b for the given laws.

    Parametrized by D_1 (bisection): x = phi(D_1) - (D_1 - 1),
    D_{j+1} = phi(D_j) - x, closure phi(D_b) - x = 0 (i.e. D_{b+1} = 0).
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if b < 1:
        raise ValueError(f"b must be >= 1, got {b}")
    support = q > 0.0
    if not support.any():
        raise ValueError("drafter law q has no support")
    r = np.where(support, p / np.where(support, q, 1.0), np.inf)
    order = np.argsort(r[support])
    r_sorted = r[support][order]
    q_sorted = q[support][order]

    def chain(D1: float) -> tuple[np.ndarray, float]:
        x = _phi(D1, q_sorted, r_sorted) - (D1 - 1.0)
        d = [D1]
        for _ in range(b - 1):
            nxt = _phi(d[-1], q_sorted, r_sorted) - x
            d.append(nxt)
        return np.array(d), x

    def closure(D1: float) -> float:
        d, x = chain(D1)
        if np.any(d[1:] <= 0.0):
            return -1.0
        return _phi(d[-1], q_sorted, r_sorted) - x

    lo = 1.0
    hi = 2.0
    for _ in range(200):
        if closure(hi) > 0.0:
            break
        hi *= 2.0
        if hi > 1e9:
            raise ValueError("threshold bracketing failed (degenerate laws?)")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if closure(mid) > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-12:
            break
    d, _ = chain(0.5 * (lo + hi))
    return d


def accept_probs_per_token(
    p: np.ndarray, q: np.ndarray, thresholds: np.ndarray
) -> np.ndarray:
    """Acceptance probability matrix, shape (b, vocab).

    Row j is check j's acceptance probability over the whole vocabulary
    (candidate y at check j is accepted with prob ``matrix[j, y]``).
    """
    b = len(thresholds)
    r = np.where(q > 0.0, p / np.where(q > 0.0, q, 1.0), np.inf)
    matrix = np.zeros((b, len(p)), dtype=np.float64)
    for j in range(b):
        d_next = thresholds[j + 1] if j + 1 < b else 0.0
        delta = thresholds[j] - d_next
        matrix[j] = np.minimum(1.0, np.maximum(r - d_next, 0.0) / delta)
    return matrix


def quota_accept_prob(
    p: np.ndarray, q: np.ndarray, thresholds: np.ndarray, token_ids
) -> np.ndarray:
    """Acceptance probability of each candidate token at its check index.

    ``token_ids`` are the b candidate token ids; candidate j uses
    (D_j, D_{j+1}) with D_{b+1} = 0.
    """
    matrix = accept_probs_per_token(p, q, thresholds)
    ids = np.asarray(token_ids, dtype=np.int64)
    return matrix[np.arange(len(ids)), ids]


def fallback_law(p: np.ndarray, q: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Normalized (p - D_1 q)_+ — the all-reject emission law."""
    unnorm = np.maximum(p - thresholds[0] * q, 0.0)
    total = unnorm.sum()
    if total <= 0.0:
        return p / p.sum()
    return unnorm / total


def sample_multi_candidate(
    p: np.ndarray,
    q: np.ndarray,
    thresholds: np.ndarray,
    candidate_ids,
    rng: np.random.Generator,
) -> int:
    """Run the b sequential checks; on total rejection draw the fallback.

    Returns the emitted token id. Output law is exactly p.
    """
    probs = quota_accept_prob(p, q, thresholds, candidate_ids)
    for j, tok in enumerate(candidate_ids):
        if rng.random() < probs[j]:
            return int(tok)
    g = fallback_law(p, q, thresholds)
    return int(rng.choice(len(p), p=g))
