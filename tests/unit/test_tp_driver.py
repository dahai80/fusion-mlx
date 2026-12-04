# SPDX-License-Identifier: Apache-2.0
"""M2 driver state machine: EOS 1-step-lag release, slot-keyed sampling
state, PRNG derivation, local penalties, sample_indices codec."""

from __future__ import annotations

import pytest

from fusion_mlx.tp.driver import TPDriver
from fusion_mlx.tp.penalties import slot_rng_key
from fusion_mlx.tp.step_plan import Admission, BatchEntry, SamplingParams, StepPlan

mlx = pytest.importorskip("mlx.core")


def _plan(step_id, batch_slots, sample_indices=(), finished=(), admitted=()):
    batch = tuple(BatchEntry(s, 0, s * 4, 1) for s in batch_slots)
    return StepPlan(
        step_id=step_id,
        rng_seed=42,
        is_prefill=False,
        admitted=admitted,
        batch=batch,
        batch_slots=tuple(batch_slots),
        finished_slots=tuple(finished),
        sample_indices=tuple(sample_indices),
    )


def test_slot_rng_key_deterministic_and_distinct():
    # Same inputs -> same key on every rank (pure int math).
    assert slot_rng_key(7, 100, 5) == slot_rng_key(7, 100, 5)
    keys = {slot_rng_key(7, step, slot) for step in range(50) for slot in range(8)}
    assert len(keys) == 400, "PRNG keys collide across (step, slot)"
    assert slot_rng_key(7, 1, 1) != slot_rng_key(8, 1, 1)


def test_sample_indices_roundtrip_and_guards():
    plan = _plan(1, (3, 5, 9), sample_indices=(0, 2))
    got = StepPlan.unpack(plan.pack())
    assert got.sample_indices == (0, 2)
    with pytest.raises(ValueError, match="out of batch range"):
        _plan(1, (3,), sample_indices=(1,))


def test_eos_optimistic_release_lag():
    drv = TPDriver(
        0, 1, None, max_slots=64, vocab_start=0, vocab_end=64, eos_token_id=3
    )
    assert drv.optimistic_releases(_plan(5, (1,), finished=(1,))) == ()
    # step t+1: still held (optimistic garbage token discarded, not committed)
    assert drv.optimistic_releases(_plan(6, (1,))) == ()
    # step t+2: released
    assert drv.optimistic_releases(_plan(7, (1,))) == (1,)
    assert 1 not in drv._sampling and 1 not in drv._token_counts
    # double-finish while STILL pending is a protocol bug
    drv2 = TPDriver(
        0, 1, None, max_slots=64, vocab_start=0, vocab_end=64, eos_token_id=3
    )
    drv2.optimistic_releases(_plan(5, (1,), finished=(1,)))
    with pytest.raises(ValueError, match="finished twice"):
        drv2.optimistic_releases(_plan(6, (1,), finished=(1,)))


def test_admit_and_penalties_math():
    # vocab_local = 8; history token 2 (local) seen twice, token 20 (other
    # rank's shard) must be invisible locally.
    drv = TPDriver(0, 1, None, max_slots=64, vocab_start=0, vocab_end=8, eos_token_id=3)
    sp = SamplingParams(
        temperature=2.0,
        repetition_penalty=2.0,
        frequency_penalty=0.5,
        presence_penalty=0.25,
    )
    drv.admit(_plan(1, (), admitted=(Admission(4, (2, 2, 20), sp),)))
    logits = mlx.array([[1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    out = drv.penalties_for(_plan(2, (4,)), 0, logits, use_sampling=True)
    # token 2: positive 4 -> 4/2 = 2 (rep), freq -0.5*2=-1, presence -0.25
    # token 2 final: (4/2 - 1 - 0.25) / 2 = 0.375
    # untouched token 0: 1 / 2 = 0.5
    # token 20 out of local range: position 4 stays 0.5
    assert out.shape == logits.shape
    assert out[0, 0].item() == pytest.approx(0.5)
    assert out[0, 2].item() == pytest.approx(0.375)
    assert out[0, 4].item() == pytest.approx(0.5)
    # sampled token feeds penalty history incrementally
    drv.record_sampled(_plan(2, (4,), sample_indices=(0,)), [2])
    assert drv.token_counts_in_local_range(4)[2] == 3


def test_greedy_path_penalties_no_temperature():
    drv = TPDriver(0, 1, None, max_slots=64, vocab_start=0, vocab_end=8, eos_token_id=3)
    sp = SamplingParams(temperature=0.0, repetition_penalty=2.0)
    drv.admit(_plan(1, (), admitted=(Admission(4, (2,), sp),)))
    logits = mlx.array([[1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    out = drv.penalties_for(_plan(2, (4,)), 0, logits, use_sampling=False)
    # rep penalty flips argmax: token 2 (3.0 -> 1.5), token 1 wins at 2.0
    assert int(mlx.argmax(out[0]).item()) == 1


def test_record_sampled_mismatch_rejected():
    drv = TPDriver(0, 1, None, max_slots=8, vocab_start=0, vocab_end=8, eos_token_id=3)
    with pytest.raises(ValueError, match="sample_indices"):
        drv.record_sampled(_plan(1, (2,), sample_indices=(0,)), [1, 2])
