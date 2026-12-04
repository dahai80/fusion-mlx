# SPDX-License-Identifier: Apache-2.0
"""Vocab-sharded embedding lookup: clip-before-gather (Metal fault guard)
+ boolean-mask zeroing + tp=1 passthrough. Multi-rank all_sum is exercised
by real 2-rank parity (FUSION_TP_REAL_DIST).
"""

from __future__ import annotations

import pytest

mlx = pytest.importorskip("mlx.core")

from fusion_mlx.tp.embedding import sharded_embed_lookup, validate_vocab_shard


def test_lookup_single_rank_full_vocab():
    # tp=1: rank owns [0, V); lookup must equal plain indexing exactly.
    table = mlx.arange(24).reshape(8, 3).astype(mlx.float32)
    ids = mlx.array([[0, 7, 3], [5, 1, 6]])
    out = sharded_embed_lookup(table, ids, vocab_start=0)
    assert mlx.array_equal(out, table[ids]).item()


def test_lookup_rank1_clip_and_mask():
    # Rank 1 owns rows [4, 8): its shard IS table[4:8]. Ids 0-3 are rank
    # 0's rows: rank 1 must contribute zeros there, never fault on the
    # clipped gather.
    table = mlx.arange(24).reshape(8, 3).astype(mlx.float32)
    shard = table[4:8]
    ids = mlx.array([[0, 5, 7, 2]])
    out = sharded_embed_lookup(shard, ids, vocab_start=4)
    zero = mlx.zeros((3,), mlx.float32)
    expected = mlx.stack([zero, table[5], table[7], zero])[None]
    assert mlx.array_equal(out, expected).item()


def test_lookup_all_out_of_range_is_zero():
    table = mlx.ones((4, 2), mlx.float32)
    ids = mlx.array([[10, 11]])
    out = sharded_embed_lookup(table, ids, vocab_start=0)
    assert mlx.array_equal(out, mlx.zeros((1, 2, 2), mlx.float32)).item()


def test_lookup_quantized_embedding():
    # mlx-lm 4-bit conversions quantize embed_tokens (packed uint32 +
    # scales/biases). sharded_embed_lookup must take nn.QuantizedEmbedding
    # directly: gather+dequant per local id, same clip/mask contract.
    # Plumbing oracle: out == QuantizedEmbedding's own call, masked.
    nn = pytest.importorskip("mlx.nn")
    table = mlx.arange(256).reshape(8, 32).astype(mlx.float32)
    w_q, scales, biases = mlx.quantize(table, group_size=32, bits=4)
    q = nn.QuantizedEmbedding(8, 32, group_size=32, bits=4)
    q.weight = w_q
    q.scales = scales
    q.biases = biases
    ids = mlx.array([[0, 5, 7, 11]])
    out = sharded_embed_lookup(q, ids, vocab_start=0)
    local = mlx.clip(ids, 0, 7)
    expected = q(local)
    mask = (ids >= 0) & (ids < 8)
    expected = expected * mask[..., None].astype(expected.dtype)
    assert mlx.array_equal(out, expected).item()
    # out-of-range id 11 must contribute zeros, not a gather fault
    assert mlx.array_equal(out[0, 3], mlx.zeros((32,), mlx.float32)).item()


def test_validate_vocab_shard():
    assert validate_vocab_shard(64, 2, False) == 0
    # untied: padding allowed with warning
    assert validate_vocab_shard(65, 2, False) == 1
    # tied: must hard-fail
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        validate_vocab_shard(65, 2, True)
