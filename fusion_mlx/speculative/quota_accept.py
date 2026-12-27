# Issue #2105: shared-quota acceptance rule for multi-candidate speculative
# verification (algorithm sketch from the issue — QuotaAccept, arXiv
# 2612.31275; implemented from the sketch, no reference code consulted).
#
# Given target law p, drafter law q, and b i.i.d. candidates from q at one
# position, the rule accepts check j's candidate y with probability
#   min{1, (r(y) - D_{j+1})_+ / (D_j - D_{j+1})},   r = p/q
# where the thresholds D_1 > D_2 > ... > D_b >= D_{b+1} = 0 solve
#   phi(D_j) = x + D_{j+1},   phi(D) = sum_y (D q(y) - p(y))_+ ,
#   D_1 - D_2 = 1,
# and on all-reject the emitted token is drawn from (p - D_1 q)_+ (total
# mass x = all-reject probability). The emitted law is exactly p.
#
# All math is host-side float64 numpy — the rule decides, it does not
# compute on-device.

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)


def _solve_with_phi(phi, b: int, x_at_one: float) -> tuple[list[float], float]:
    # Shared root-find for (D_1..D_b, x). Parametrized by D_1 = t:
    # D_2 = t - 1 (from D_1 - D_2 = 1), x = phi(D_1) - D_2, then recurse
    # D_{j+1} = phi(D_j) - x for j >= 2 and root-find t so that
    # D_{b+1} = 0.
    def chain(t: float) -> tuple[list[float], float]:
        d2 = t - 1.0
        x = phi(t) - d2
        ds = [t, d2]
        for _ in range(b - 1):
            ds.append(phi(ds[-1]) - x)
        return ds, x

    def gap(t: float) -> float:
        # D_{b+1} must be 0; increasing t increases the tail (phi is
        # nondecreasing in D and x grows slower), so gap is monotone-ish.
        ds, _x = chain(t)
        return ds[-1]

    lo = 1.0
    ds, x = chain(lo)
    if b == 1:
        # D_2 = D_{b+1} = 0 directly.
        return [1.0], x

    # Bracket: expand hi until gap(hi) >= 0.
    hi = 2.0
    for _ in range(60):
        if gap(hi) >= 0.0:
            break
        hi *= 2.0
    else:
        logger.warning(
            "quota thresholds: no bracket found (gap unbounded negative), "
            "falling back to b=1 semantics"
        )
        return [1.0], x_at_one

    # Bisect on gap(lo) <= 0 <= gap(hi).
    flo, fhi = gap(lo), gap(hi)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        fm = gap(mid)
        if fm < 0.0:
            lo, flo = mid, fm
        else:
            hi, fhi = mid, fm
        if hi - lo < 1e-6:
            break
    t = 0.5 * (lo + hi)
    ds, x = chain(t)
    # Clamp: thresholds must be non-increasing and non-negative.
    ds = [max(0.0, d) for d in ds]
    for j in range(1, len(ds)):
        if ds[j] > ds[j - 1]:
            ds[j] = ds[j - 1]
    return ds[:b], max(0.0, x)


def solve_thresholds(p: np.ndarray, q: np.ndarray, b: int) -> tuple[list[float], float]:
    # phi(D) = sum_y (D q(y) - p(y))_+ = sum over the r = p/q < D prefix of
    # (D q - p). Sorting once by r turns each phi eval into two prefix
    # cumsum lookups + one searchsorted — O(log n) per bisection step
    # instead of O(n) (hot path: called every verify cycle).
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    r = np.divide(p, q, out=np.full_like(p, math.inf), where=q > 0)
    order = np.argsort(r)
    return solve_thresholds_sorted(r[order], q[order], b, p[order])


def solve_thresholds_sorted(
    r_sorted: np.ndarray,
    q_sorted: np.ndarray,
    b: int,
    p_sorted: np.ndarray | None = None,
) -> tuple[list[float], float]:
    # solve_thresholds over arrays pre-sorted by ascending r — the wiring's
    # hot path receives them straight off the device argsort. p_sorted
    # defaults to q_sorted * r_sorted (identical math; the caller passes
    # r already scaled so the product is finite).
    r_sorted = np.asarray(r_sorted, dtype=np.float64)
    q_sorted = np.asarray(q_sorted, dtype=np.float64)
    if p_sorted is None:
        p_sorted = q_sorted * r_sorted
    cum_q = np.cumsum(q_sorted)
    cum_p = np.cumsum(np.asarray(p_sorted, dtype=np.float64))

    def phi(D: float) -> float:
        k = int(np.searchsorted(r_sorted, D, side="left"))
        if k == 0:
            return 0.0
        return float(D * cum_q[k - 1] - cum_p[k - 1])

    return _solve_with_phi(phi, b, phi(1.0))


def accept_prob(r: np.ndarray, D_j: float, D_next: float) -> np.ndarray:
    if D_j - D_next <= 0.0:
        # Degenerate level (zero-width quota): check accepts everything in
        # its support (min{1, +inf}) — matches the p == q fixed point.
        return np.ones_like(r)
    num = np.maximum(r - D_next, 0.0)
    return np.minimum(1.0, num / (D_j - D_next))


def accept_probs_from_r(r_vals: np.ndarray, thresholds: list[float]) -> np.ndarray:
    # Per-candidate acceptance probabilities from pre-computed r = p/q —
    # the hot path pulls r only at the b candidate ids instead of
    # materializing the full-vocabulary ratio. Candidate j uses
    # (D_j, D_{j+1}) with D_{b+1} = 0; degenerate zero-width levels keep
    # the ones semantics of accept_prob.
    r = np.asarray(r_vals, dtype=np.float64)
    b = len(thresholds)
    out = np.empty(b, dtype=np.float64)
    for j in range(b):
        d_next = thresholds[j + 1] if j + 1 < b else 0.0
        delta = thresholds[j] - d_next
        if delta <= 0.0:
            out[j] = 1.0
        else:
            out[j] = min(1.0, max(float(r[j]) - d_next, 0.0) / delta)
    return out


def fallback_law(p: np.ndarray, q: np.ndarray, D1: float) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    fb = np.maximum(p - D1 * q, 0.0)
    total = float(fb.sum())
    if total <= 0.0:
        # x == 0 -> fallback never drawn; return zeros (caller guards).
        return fb
    return fb / total


def quota_accept_decide(
    p: np.ndarray,
    q: np.ndarray,
    candidates: list[int],
    rng,
) -> tuple[int | None, list[float], float]:
    # Run the quota checks in order over a pre-supplied candidate list
    # (candidate j is checked by check j). Returns (winner_index_or_None,
    # thresholds, x). The caller owns the fallback draw — the production
    # verify path draws it on-device from (p - D_1 q)_+ to stay in-graph.
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    D, x = solve_thresholds(p, q, len(candidates))
    r = np.divide(p, q, out=np.full_like(p, math.inf), where=q > 0)
    a = accept_probs_from_r(r[np.asarray(candidates, dtype=np.int64)], D)
    for j in range(len(candidates)):
        u = rng.random() if hasattr(rng, "random") else rng.rand()
        if u < a[j]:
            return j, D, x
    return None, D, x


def quota_accept_decide_sorted(
    r_sorted: np.ndarray,
    q_sorted: np.ndarray,
    r_cands: np.ndarray,
    rng,
) -> tuple[int | None, list[float], float]:
    # quota_accept_decide over pre-sorted (r, q) arrays plus r already
    # pulled at the candidate ids — the wiring's single-sync hot path.
    # Candidate j is checked by check j, in order, first accept wins.
    D, x = solve_thresholds_sorted(r_sorted, q_sorted, len(r_cands))
    a = accept_probs_from_r(np.asarray(r_cands, dtype=np.float64), D)
    for j in range(len(a)):
        u = rng.random() if hasattr(rng, "random") else rng.rand()
        if u < a[j]:
            return j, D, x
    return None, D, x


def quota_accept_sample(
    p: np.ndarray,
    q: np.ndarray,
    b: int,
    rng: np.random.RandomState | np.random.Generator,
) -> tuple[int, str]:
    # Draw b i.i.d. candidates from q, run the b quota checks in order,
    # fall back to (p - D_1 q)_+ on all-reject. Returns (token_id, source)
    # with source in {"quota", "fallback"}.
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    candidates = _draw(q, b, rng)
    winner, D, _x = quota_accept_decide(p, q, candidates, rng)
    if winner is not None:
        return int(candidates[winner]), "quota"
    fb = fallback_law(p, q, D[0])
    if fb.sum() <= 0.0:
        # x == 0 but all checks rejected (float edge): emit from p.
        return int(_draw(p, 1, rng)[0]), "fallback"
    return int(_draw(fb, 1, rng)[0]), "fallback"


def _draw(law: np.ndarray, n: int, rng) -> list[int]:
    cdf = np.cumsum(law)
    cdf /= cdf[-1]
    if hasattr(rng, "random"):
        us = rng.random(n)
    else:
        us = rng.rand(n)
    return [int(np.searchsorted(cdf, u, side="right")) for u in us]
