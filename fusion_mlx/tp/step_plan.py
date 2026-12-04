# SPDX-License-Identifier: Apache-2.0
"""TP control plane: StepPlan binary codec (pack/unpack + validation).

Pure protocol layer — NO transport here. Delivery (mx.distributed send/recv
adapter, later the independent TCP_NODELAY channel) lives in transport.py;
this module never imports mlx so the property tests run on any CI shard.

v2 (post expert review): complete instruction set for continuous batching
over tiered KV — not just execution slices. One plan covers: scheduler
state (step_id, rng seed for cross-rank sampling parity), request lifecycle
(admissions with prompt tokens + per-request sampling params, first time
only), execution slices (batch slots, decode tokens, RoPE offsets, prefill
chunk lens), and local KV directives (alloc, SSD swap-in, evict). Each rank
executes the same plan against its LOCAL KV shards — zero cross-node KV
traffic.

Wire format v3 (magic TPL3), all big-endian:
  header:  magic4 | step_id u64 | rng_seed u64 | is_prefill u8
           | n_admitted u16 | n_batch u16 | n_finished u16
           | n_alloc u16 | n_ssd u16 | n_evict u16 | n_sample u16
  admitted: slot u32 | n_tokens u32 | tokens u32... | sampling 6xf32
            (temperature, top_p, top_k, repetition_penalty,
             frequency_penalty, presence_penalty)
  batch:    slot u32 | token u32 | seq_offset u32 | chunk_len u32
  finished/alloc/evict: u32 lists (alloc = slot,block pairs)
  sample:   u32 list of positions into batch that need vocab_parallel
            sampling this step (decode entries + final prefill chunk).
            Empty => the whole step skips lm_head/vocab_parallel
            (chunked-prefill middle chunks, review v4 #2).

EOS optimistic-scheduling contract (1-step lag): the extra garbage token
step t+1 writes after step t sampled <eos> must NEVER be committed to the
prefix-cache index or flushed to the SSD tier. KV block freeze/commit binds
to CPU confirmation of a non-EOS token (or explicit truncation of the
optimistic position); the per-slot repetition-penalty history clears on
slot release.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_MAGIC = b"TPL3"
_HEADER = struct.Struct("!4sQQBHHHHHHH")
# step_id, rng_seed, is_prefill, n_admitted, n_batch, n_finished,
# n_alloc, n_ssd, n_evict, n_sample -> magic + 3 scalars + 7 counts
_ADMISSION = struct.Struct("!II")
_SAMPLING = struct.Struct("!6f")
_BATCH = struct.Struct("!IIII")
_U32 = struct.Struct("!I")


@dataclass(frozen=True)
class SamplingParams:
    # Fixed-size per-request sampling config; rides the admission record
    # once (~24 bytes) so every rank penalizes/samples identically.
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 = disabled
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0


@dataclass(frozen=True)
class Admission:
    slot_id: int
    tokens: tuple[int, ...]
    sampling: SamplingParams = SamplingParams()


@dataclass(frozen=True)
class BatchEntry:
    slot_id: int
    # token_id is the CPU-sync fallback path only (rank0 drives, plans
    # serialized after sampling). The primary async path MUST NOT carry
    # step-t tokens in the step-t+1 plan — they do not exist until the GPU
    # finishes step t (causal deadlock). Tokens are instead resolved
    # GPU-side per rank: vocab_parallel all_gathers identical top-256
    # candidate sets, and the shared rng_seed in the header makes every
    # rank sample the same next token locally.
    token_id: int
    seq_offset: int  # RoPE start position
    chunk_len: int  # prefill chunk length; decode = 1


@dataclass(frozen=True)
class StepPlan:
    step_id: int
    rng_seed: int
    is_prefill: bool
    admitted: tuple[Admission, ...] = ()
    batch: tuple[BatchEntry, ...] = ()
    finished_slots: tuple[int, ...] = ()
    alloc_blocks: tuple[tuple[int, int], ...] = ()  # (slot, physical block)
    ssd_swap_in: tuple[int, ...] = ()
    evict_blocks: tuple[int, ...] = ()
    batch_slots: tuple[int, ...] = field(default=(), repr=False)
    # Positions into batch needing sampling this step; empty => skip
    # vocab_parallel entirely (chunked-prefill middle chunks).
    sample_indices: tuple[int, ...] = field(default=(), repr=False)

    def __post_init__(self):
        if len(self.batch) != len(self.batch_slots):
            raise ValueError(
                f"batch {len(self.batch)} != batch_slots {len(self.batch_slots)}"
            )
        slots = {e.slot_id for e in self.batch}
        if len(slots) != len(self.batch):
            raise ValueError("duplicate slot_id in batch")
        if any(i < 0 or i >= len(self.batch) for i in self.sample_indices):
            raise ValueError("sample_indices out of batch range")

    def pack(self) -> bytes:
        buf = bytearray()
        buf += _HEADER.pack(
            _MAGIC,
            self.step_id,
            self.rng_seed,
            1 if self.is_prefill else 0,
            len(self.admitted),
            len(self.batch),
            len(self.finished_slots),
            len(self.alloc_blocks),
            len(self.ssd_swap_in),
            len(self.evict_blocks),
            len(self.sample_indices),
        )
        for adm in self.admitted:
            buf += _ADMISSION.pack(adm.slot_id, len(adm.tokens))
            if adm.tokens:
                buf += struct.pack(f"!{len(adm.tokens)}I", *adm.tokens)
            s = adm.sampling
            buf += _SAMPLING.pack(
                s.temperature,
                s.top_p,
                float(s.top_k),
                s.repetition_penalty,
                s.frequency_penalty,
                s.presence_penalty,
            )
        for entry, slot in zip(self.batch, self.batch_slots):
            if entry.slot_id != slot:
                raise ValueError(f"batch slot mismatch {slot} != {entry.slot_id}")
            buf += _BATCH.pack(
                entry.slot_id, entry.token_id, entry.seq_offset, entry.chunk_len
            )
        for group, fmt in (
            (self.finished_slots, "!I"),
            (self.ssd_swap_in, "!I"),
            (self.evict_blocks, "!I"),
        ):
            if group:
                buf += struct.pack(f"!{len(group)}I", *group)
        for slot, block in self.alloc_blocks:
            buf += _ADMISSION.pack(slot, block)
        if self.sample_indices:
            buf += struct.pack(f"!{len(self.sample_indices)}I", *self.sample_indices)
        return bytes(buf)

    @classmethod
    def unpack(cls, data: bytes) -> StepPlan:
        if len(data) < _HEADER.size or data[:4] != _MAGIC:
            raise ValueError(f"bad StepPlan magic {data[:4]!r}")
        (
            _,
            step_id,
            rng_seed,
            is_prefill,
            n_adm,
            n_batch,
            n_fin,
            n_alloc,
            n_ssd,
            n_evict,
            n_sample,
        ) = _HEADER.unpack_from(data, 0)
        offset = _HEADER.size
        admitted = []
        for _ in range(n_adm):
            slot, n_tokens = _ADMISSION.unpack_from(data, offset)
            offset += _ADMISSION.size
            tokens = ()
            if n_tokens:
                tokens = struct.unpack_from(f"!{n_tokens}I", data, offset)
                offset += 4 * n_tokens
            s = _SAMPLING.unpack_from(data, offset)
            offset += _SAMPLING.size
            admitted.append(
                Admission(
                    slot,
                    tuple(tokens),
                    SamplingParams(
                        temperature=s[0],
                        top_p=s[1],
                        top_k=int(s[2]),
                        repetition_penalty=s[3],
                        frequency_penalty=s[4],
                        presence_penalty=s[5],
                    ),
                )
            )
        batch, slots = [], []
        for _ in range(n_batch):
            s, t, off, cl = _BATCH.unpack_from(data, offset)
            offset += _BATCH.size
            batch.append(BatchEntry(s, t, off, cl))
            slots.append(s)

        def _u32s(n):
            nonlocal offset
            if not n:
                return ()
            vals = struct.unpack_from(f"!{n}I", data, offset)
            offset += 4 * n
            return tuple(vals)

        finished = _u32s(n_fin)
        ssd = _u32s(n_ssd)
        evict = _u32s(n_evict)
        allocs = []
        for _ in range(n_alloc):
            slot, block = _ADMISSION.unpack_from(data, offset)
            offset += _ADMISSION.size
            allocs.append((slot, block))
        sample = _u32s(n_sample)
        return cls(
            step_id=step_id,
            rng_seed=rng_seed,
            is_prefill=bool(is_prefill),
            admitted=tuple(admitted),
            batch=tuple(batch),
            finished_slots=finished,
            alloc_blocks=tuple(allocs),
            ssd_swap_in=ssd,
            evict_blocks=evict,
            batch_slots=tuple(slots),
            sample_indices=sample,
        )
