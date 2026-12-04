# SPDX-License-Identifier: Apache-2.0
"""StepPlan protocol v2: pack/unpack roundtrip property tests + corruption
rejection. Pure stdlib — no mlx needed, runs on any CI shard.
"""

from __future__ import annotations

import random

import pytest

from fusion_mlx.tp.step_plan import Admission, BatchEntry, SamplingParams, StepPlan


def _f32(x: float) -> float:
    # Wire fields are f32; expectations must be f32-quantized before compare.
    import struct

    return struct.unpack("!f", struct.pack("!f", x))[0]


def _random_plan(rng: random.Random) -> StepPlan:
    admitted = tuple(
        Admission(
            slot_id=rng.randint(0, 256),
            tokens=tuple(rng.randint(0, 2**32 - 1) for _ in range(rng.randint(1, 8))),
            sampling=SamplingParams(
                temperature=_f32(rng.uniform(0.1, 2.0)),
                top_p=_f32(rng.uniform(0.5, 1.0)),
                top_k=rng.randint(0, 1024),
                repetition_penalty=_f32(rng.uniform(1.0, 2.0)),
                frequency_penalty=_f32(rng.uniform(0.0, 2.0)),
                presence_penalty=_f32(rng.uniform(0.0, 2.0)),
            ),
        )
        for _ in range(rng.randint(0, 8))
    )
    slots = rng.sample(range(256), rng.randint(0, 16))
    batch = tuple(
        BatchEntry(
            slot_id=s,
            token_id=rng.randint(0, 2**32 - 1),
            seq_offset=rng.randint(0, 65536),
            chunk_len=rng.randint(1, 4096),
        )
        for s in slots
    )
    return StepPlan(
        step_id=rng.getrandbits(64),
        rng_seed=rng.getrandbits(64),
        is_prefill=rng.random() < 0.5,
        admitted=admitted,
        batch=batch,
        batch_slots=tuple(slots),
        finished_slots=tuple(rng.randint(0, 256) for _ in range(rng.randint(0, 8))),
        alloc_blocks=tuple(
            (rng.randint(0, 256), rng.randint(0, 2**32 - 1))
            for _ in range(rng.randint(0, 8))
        ),
        ssd_swap_in=tuple(rng.randint(0, 2**32 - 1) for _ in range(rng.randint(0, 8))),
        evict_blocks=tuple(rng.randint(0, 2**32 - 1) for _ in range(rng.randint(0, 8))),
        sample_indices=(
            tuple(rng.randrange(len(batch)) for _ in range(rng.randint(0, len(batch))))
            if batch
            else ()
        ),
    )


def test_roundtrip_random_plans():
    rng = random.Random(20261204)
    for _ in range(200):
        plan = _random_plan(rng)
        assert StepPlan.unpack(plan.pack()) == plan


def test_empty_plan_roundtrip():
    plan = StepPlan(step_id=0, rng_seed=0, is_prefill=False)
    assert StepPlan.unpack(plan.pack()) == plan


def test_batch_slots_mismatch_rejected():
    with pytest.raises(ValueError, match="batch_slots"):
        StepPlan(
            step_id=1,
            rng_seed=1,
            is_prefill=False,
            batch=(BatchEntry(5, 0, 0, 1),),
            batch_slots=(),
        )


def test_duplicate_slot_rejected():
    with pytest.raises(ValueError, match="duplicate slot"):
        StepPlan(
            step_id=1,
            rng_seed=1,
            is_prefill=False,
            batch=(BatchEntry(5, 0, 0, 1), BatchEntry(5, 0, 0, 1)),
            batch_slots=(5, 5),
        )


def test_bad_magic_rejected():
    plan = StepPlan(step_id=1, rng_seed=1, is_prefill=False)
    buf = bytearray(plan.pack())
    buf[0] = 0x00
    with pytest.raises(ValueError, match="magic"):
        StepPlan.unpack(bytes(buf))


def test_truncated_buffer_rejected():
    plan = StepPlan(step_id=1, rng_seed=1, is_prefill=False)
    with pytest.raises(ValueError, match="magic"):
        StepPlan.unpack(b"TP")


def test_sampling_params_roundtrip_exact():
    # f32 wire fields roundtrip bit-exact through IEEE754 pack.
    sp = SamplingParams(
        temperature=_f32(0.7),
        top_p=_f32(0.95),
        top_k=64,
        repetition_penalty=_f32(1.1),
        frequency_penalty=_f32(0.25),
        presence_penalty=_f32(0.5),
    )
    plan = StepPlan(
        step_id=9,
        rng_seed=1,
        is_prefill=False,
        admitted=(Admission(slot_id=3, tokens=(5, 6), sampling=sp),),
    )
    got = StepPlan.unpack(plan.pack()).admitted[0].sampling
    assert got == sp


def test_plan_is_compact():
    # Decode-shaped step (no admissions — prompt tokens ride only on the
    # admission step): 64 batch entries + bookkeeping must stay in the
    # low hundreds of bytes for the per-peer unicast budget.
    plan = StepPlan(
        step_id=2**64 - 1,
        rng_seed=42,
        is_prefill=False,
        batch=tuple(BatchEntry(i, 7, i * 32, 1) for i in range(64)),
        batch_slots=tuple(range(64)),
        finished_slots=(1, 2, 3, 4),
        alloc_blocks=((1, 100), (2, 200)),
        evict_blocks=(1, 2, 3, 4),
    )
    assert len(plan.pack()) < 1500
