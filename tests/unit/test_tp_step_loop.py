# SPDX-License-Identifier: Apache-2.0
"""M2 step-loop glue: tp1 short-circuit correctness, seeded sampling
determinism, EOS 1-step-lag releases end-to-end, mixed-traffic 1000-step
simulation (plan v4 §六 acceptance, control-plane level)."""

from __future__ import annotations

import random

import mlx.core as mx
import pytest

from fusion_mlx.tp.driver import TPDriver
from fusion_mlx.tp.step_loop import run_tp_step
from fusion_mlx.tp.step_plan import Admission, BatchEntry, SamplingParams, StepPlan

mlx = pytest.importorskip("mlx.core")

VOCAB = 128


def _driver(tp_size=1, vocab=VOCAB, max_slots=64):
    per = vocab // tp_size
    rank = 0
    return TPDriver(
        tp_rank=rank,
        tp_size=tp_size,
        group=None,
        max_slots=max_slots,
        vocab_start=rank * per,
        vocab_end=(rank + 1) * per if rank < tp_size - 1 else vocab,
        eos_token_id=vocab - 1,
    )


def _plan(step_id, batch_slots, sample_indices=None, finished=(), admitted=(), seed=42):
    batch = tuple(BatchEntry(s, 0, s * 4, 1) for s in batch_slots)
    if sample_indices is None:
        sample_indices = tuple(range(len(batch_slots)))
    return StepPlan(
        step_id=step_id,
        rng_seed=seed,
        is_prefill=False,
        admitted=admitted,
        batch=batch,
        batch_slots=tuple(batch_slots),
        finished_slots=tuple(finished),
        sample_indices=tuple(sample_indices),
    )


def _fake_logits(plan, vocab=VOCAB):
    # Deterministic per (slot, step): strong peak at a rotating token so
    # greedy/sampled results are assertable.
    import mlx.core as mx

    rows = []
    for e in plan.batch:
        peak = (e.slot_id * 7 + plan.step_id) % (vocab - 1)
        rows.append(
            mx.array(
                [
                    8.0 if i == peak else 0.5 * ((i * 13 + plan.step_id) % 3)
                    for i in range(vocab)
                ]
            )
        )
    return mx.stack(rows, axis=0)


def test_tp1_greedy_matches_plain_argmax():
    driver = _driver()
    plan = _plan(
        0,
        (1, 2),
        admitted=(
            Admission(1, (5,), SamplingParams(temperature=0.0)),
            Admission(2, (6,), SamplingParams(temperature=0.0)),
        ),
    )
    driver.admit(plan)
    result = run_tp_step(driver, plan, _fake_logits)
    logits = _fake_logits(plan)
    for pos, i in enumerate(plan.sample_indices):
        expected = int(mx.argmax(logits[i], axis=-1).item())
        assert result.tokens[pos] == expected
    got = driver.table.gather([1, 2])
    assert int(got[0].item()) == int(mx.argmax(logits[0], axis=-1).item())
    assert int(got[1].item()) == int(mx.argmax(logits[1], axis=-1).item())


def test_tp1_sampled_seeded_deterministic():
    driver = _driver()
    results = []
    for _ in range(2):
        driver2 = _driver()
        plan = _plan(
            3, (4,), admitted=(Admission(4, (9,), SamplingParams(temperature=0.7)),)
        )
        driver2.admit(plan)
        res = run_tp_step(driver2, plan, _fake_logits)
        results.append(int(res.tokens[0]))
    assert results[0] == results[1], "seeded per-request PRNG must be deterministic"
    assert 0 <= results[0] < VOCAB


def test_empty_sample_indices_skips_sampling():
    driver = _driver()
    plan = _plan(
        1, (3,), sample_indices=(), admitted=(Admission(3, (1,), SamplingParams()),)
    )
    driver.admit(plan)
    result = run_tp_step(driver, plan, _fake_logits)
    assert result.slots == ()
    assert result.tokens == []


def test_eos_release_lag_end_to_end():
    driver = _driver()
    admit = (Admission(5, (1,), SamplingParams(temperature=0.0)),)
    p1 = _plan(0, (5,), finished=(), admitted=admit)
    driver.admit(p1)
    run_tp_step(driver, p1, _fake_logits)
    # finished at t=1 -> released at t=3 (lag 2)
    p2 = _plan(1, (5,), finished=(5,))
    run_tp_step(driver, p2, _fake_logits)
    p3 = _plan(2, (5,))
    r3 = run_tp_step(driver, p3, _fake_logits)
    assert r3.released == ()
    p4 = _plan(3, ())
    r4 = run_tp_step(driver, p4, _fake_logits)
    assert r4.released == (5,)


def test_sampled_count_mismatch_raises():
    driver = _driver()
    plan = _plan(0, (1,), admitted=(Admission(1, (2,), SamplingParams()),))
    driver.admit(plan)
    with pytest.raises(ValueError):
        driver.record_sampled(plan, [1, 2])


def test_mixed_traffic_1000_steps_no_deadlock():
    # Plan §六 acceptance, control-plane level: 8 slots, random
    # admissions/finishes each step, 1000+ steps must complete with the
    # release bookkeeping consistent (no double-admit, no double-finish,
    # table reads stay in-vocab).
    rng = random.Random(7)
    driver = _driver(max_slots=32)
    live = set()
    # slots finished but not yet released (1-step lag) cannot re-admit
    pending_release: dict[int, int] = {}
    total_admitted = 0
    for step in range(1000):
        finished = tuple(
            rng.sample(sorted(live), k=min(len(live), rng.choice([0, 0, 1, 2])))
        )
        for s in finished:
            live.discard(s)
            pending_release[s] = step
        due = [s for s, t in pending_release.items() if step >= t + 3]
        for s in due:
            del pending_release[s]
        admissions = []
        if rng.random() < 0.6:
            for _ in range(rng.choice([1, 1, 2])):
                free = [
                    s for s in range(32) if s not in live and s not in pending_release
                ]
                if not free:
                    break
                slot = rng.choice(free)
                live.add(slot)
                total_admitted += 1
                admissions.append(
                    Admission(
                        slot,
                        (rng.randrange(VOCAB),),
                        SamplingParams(temperature=rng.choice([0.0, 0.7])),
                    )
                )
        batch_slots = tuple(live)
        plan = _plan(
            step,
            batch_slots,
            finished=finished,
            admitted=tuple(admissions),
            seed=rng.randrange(1 << 30),
        )
        if admissions:
            driver.admit(plan)
        result = run_tp_step(driver, plan, _fake_logits)
        assert len(result.tokens) == len(plan.sample_indices)
    assert total_admitted >= 8, "simulation must have admitted traffic"


def test_reduce_greedy_pairs_local_to_global():
    # Gathered pairs are [tp, 2] (max, LOCAL argmax). The winning rank's
    # vocab_start must be added to resolve the global token id — regression
    # for the serve smoke crash (shape) and missing-offset bug.
    import mlx.core as mx

    from fusion_mlx.tp.step_loop import _reduce_greedy_pairs

    class _Drv:
        vocab_starts = (0, 64)

    # Rank 1 holds the global max (local argmax 5 -> global 69).
    pairs = mx.array([[0.9, 3.0, 0.5], [1.7, 5.0, 1.2]])
    tok, margin = _reduce_greedy_pairs(pairs, _Drv())
    assert int(tok) == 69
    # Global top1 = 1.7 (rank1), global top2 = 1.2 (rank1 second).
    assert abs(float(margin) - 0.5) < 1e-6
    # [1, tp, 2] keepdims variant resolves identically (margin None).
    tok2, m2 = _reduce_greedy_pairs(pairs[None, :, :2], _Drv())
    assert int(tok2) == 69 and m2 is None
    # Rank 0 wins -> global id == local id.
    pairs0 = mx.array([[2.5, 7.0, 2.1], [1.7, 5.0, 1.2]])
    tok0, _ = _reduce_greedy_pairs(pairs0, _Drv())
    assert int(tok0) == 7


def test_reduce_greedy_pairs_requires_vocab_starts():
    from fusion_mlx.tp.step_loop import _reduce_greedy_pairs

    class _Drv:
        vocab_starts = None

    pairs = mx.array([[0.9, 3.0], [1.7, 5.0]])
    with pytest.raises(RuntimeError, match="vocab_starts"):
        _reduce_greedy_pairs(pairs, _Drv())


def test_token_counts_local_range_shifts_to_local_indices():
    # History keys are GLOBAL ids; the local-range projection must shift
    # to local indices — regression for rank1 silently applying zero
    # penalties (global ids never passed the local-width check).
    from fusion_mlx.tp.driver import TPDriver

    d = TPDriver(
        tp_rank=1,
        tp_size=2,
        group=None,
        max_slots=8,
        vocab_start=64,
        vocab_end=128,
        eos_token_id=127,
        vocab_starts=(0, 64),
    )
    from fusion_mlx.tp.step_plan import Admission, SamplingParams, StepPlan

    plan = StepPlan(
        step_id=0,
        rng_seed=1,
        is_prefill=True,
        admitted=(
            Admission(slot_id=0, tokens=(70, 130, 5), sampling=SamplingParams()),
        ),
    )
    d.admit(plan)
    local = d.token_counts_in_local_range(0)
    # 70 in rank1 range -> local 6; 130 and 5 belong to rank0 -> dropped.
    assert local == {6: 1}
