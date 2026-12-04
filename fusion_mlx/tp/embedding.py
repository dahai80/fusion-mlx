# SPDX-License-Identifier: Apache-2.0
"""Vocab-sharded embedding lookup.

Each rank owns embed_tokens rows [vocab_start, vocab_start + local_vocab).
Metal GPUs fault (illegal memory access / NaN) on out-of-range gather
indices, so ids are ALWAYS clipped into the local range before the gather
and zeroed afterwards with a boolean mask — never gather-then-mask on raw
indices. Ranks then all_sum: exactly one rank contributes each row, the
others contribute zeros.

tie_word_embeddings models share these sharded rows with lm_head; the
sharder manifest records vocab_size / vocab_per_rank and the
tie_word_embeddings flag so startup can validate vocab_size % tp == 0 and
mask padding columns before sampling.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def sharded_embed_lookup(embed_shard, ids, vocab_start: int, group=None):
    # ids: int array [*, seq]. embed_shard is EITHER a dense [local_vocab,
    # hidden] array OR an nn.QuantizedEmbedding holding the local shard —
    # mlx-lm 4-bit conversions quantize embed_tokens too (packed uint32 +
    # scales/biases). QuantizedEmbedding(local_ids) gathers + dequantizes
    # in one call; clip-before-gather and mask-zeroing are identical for
    # both paths. tie_word_embeddings + quantized vocab: lm_head must go
    # through embed_shard.as_linear(x) with the SAME shard widths recorded
    # in tp_manifest.json — vocab_parallel consumes exactly local_vocab
    # logits columns per rank.
    import mlx.core as mx

    quantized = hasattr(embed_shard, "scales")
    local_vocab = embed_shard.weight.shape[0] if quantized else embed_shard.shape[0]
    local_ids = mx.clip(ids - vocab_start, 0, local_vocab - 1)
    out = embed_shard(local_ids) if quantized else embed_shard[local_ids]
    in_range = (ids >= vocab_start) & (ids < vocab_start + local_vocab)
    out = out * in_range[..., None].astype(out.dtype)
    if group is not None and group.size() > 1:
        out = mx.distributed.all_sum(out, group=group)
    return out


def validate_vocab_shard(
    vocab_size: int, tp_size: int, tie_word_embeddings: bool
) -> int:
    # Returns the trailing padding width (0 when divisible). Tied models
    # MUST have vocab divisible by tp — padding columns would otherwise
    # produce out-of-range sampling targets.
    if vocab_size % tp_size != 0:
        if tie_word_embeddings:
            raise ValueError(
                f"tie_word_embeddings model: vocab {vocab_size} not divisible "
                f"by tp_size {tp_size}"
            )
        pad = tp_size - vocab_size % tp_size
        logger.warning(
            "vocab %d not divisible by tp %d: %d padding columns added, "
            "must be masked before sampling",
            vocab_size,
            tp_size,
            pad,
        )
        return pad
    return 0
