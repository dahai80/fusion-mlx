# SPDX-License-Identifier: Apache-2.0
"""models_adapter: block geometry (GQA replicated fallback, guards),
tp=1 forward parity vs manual attention/MLP math, tied-embedding logits.
Real-group parity is exercised by scripts/tp_two_rank_smoke.py.
"""

from __future__ import annotations

import pytest

mlx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from fusion_mlx.tp.models_adapter import (
    TPMLP,
    TPAttention,
    TPEmbedding,
    TPModelConfig,
    block_geometry,
)


def _cfg(**kw):
    base = dict(
        num_layers=2,
        hidden=32,
        num_heads=8,
        num_kv_heads=4,
        head_dim=8,
        inter=64,
        vocab=64,
    )
    base.update(kw)
    return TPModelConfig(**base)


def test_block_geometry_sharded():
    geo = block_geometry(_cfg(), 2)
    assert geo.q_heads_local == 4
    assert geo.kv_heads_local == 2
    assert geo.kv_sharded is True
    assert geo.q_out_local == 32
    assert geo.kv_out_local == 16
    assert geo.inter_local == 32


def test_block_geometry_gqa_replicated_fallback():
    # kv heads (2) < tp (4) and not divisible: k/v replicated full width,
    # only q splits. (4 kv heads at tp=4 IS divisible -> sharded path.)
    geo = block_geometry(_cfg(num_kv_heads=2), 4)
    assert geo.q_heads_local == 2
    assert geo.kv_heads_local == 2
    assert geo.kv_sharded is False
    assert geo.kv_out_local == 16  # full kv width
    geo4 = block_geometry(_cfg(), 4)
    assert geo4.kv_sharded is True and geo4.kv_heads_local == 1
    with pytest.raises(ValueError, match="num_heads"):
        block_geometry(_cfg(), 3)
    with pytest.raises(ValueError, match="inter"):
        block_geometry(_cfg(inter=63), 2)


def test_mlp_tp1_forward_parity():
    cfg = _cfg()
    mlp = TPMLP(cfg, 0, 1, group=None)
    layers = mlp.make_layers()
    rng, k1, k2 = mlx.random.key(0), mlx.random.key(1), mlx.random.key(2)
    x = mlx.random.normal((2, 5, cfg.hidden), key=rng)
    out = TPMLP.forward(layers, x)
    ref = layers["down_proj"](nn.silu(layers["gate_proj"](x)) * layers["up_proj"](x))
    assert mlx.array_equal(out, ref).item()
    assert out.shape == (2, 5, cfg.hidden)


def test_attention_tp1_forward_parity():
    cfg = _cfg()
    attn = TPAttention(cfg, 0, 1, group=None)
    layers = attn.make_layers()
    x = mlx.random.normal((2, 5, cfg.hidden), key=mlx.random.key(3))
    out = TPAttention.forward(layers, x, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim)
    # manual reference, same math per head
    q = layers["q_proj"](x).reshape(2, 5, 8, 8).transpose(0, 2, 1, 3)
    k = layers["k_proj"](x).reshape(2, 5, 4, 8).transpose(0, 2, 1, 3)
    v = layers["v_proj"](x).reshape(2, 5, 4, 8).transpose(0, 2, 1, 3)
    k = mlx.repeat(k, 2, axis=1)
    v = mlx.repeat(v, 2, axis=1)
    scores = (q @ k.transpose(0, 1, 3, 2)) * (8**-0.5)
    mask = mlx.tril(mlx.ones((5, 5), mlx.float32)).astype(mlx.bool_)
    scores = mlx.where(mask, scores, mlx.array(-mlx.inf))
    ref = (mlx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(2, 5, 64)
    ref = layers["o_proj"](ref)
    assert mlx.allclose(out, ref, atol=1e-5).item()


def test_tied_embedding_logits():
    cfg = _cfg(tie_word_embeddings=True)
    emb = TPEmbedding(cfg, 0, 1, group=None)
    table = mlx.random.normal((cfg.vocab, cfg.hidden), key=mlx.random.key(4))
    e = nn.Embedding(cfg.vocab, cfg.hidden)
    e.weight = table
    x = mlx.random.normal((2, 3, cfg.hidden), key=mlx.random.key(5))
    logits = emb.logits(e, x)
    assert logits.shape == (2, 3, cfg.vocab)
    assert mlx.allclose(logits, x @ table.T, atol=1e-5).item()


def test_untied_embedding_lookup_tp1():
    cfg = _cfg()
    emb = TPEmbedding(cfg, 0, 1, group=None)
    table = mlx.random.normal((cfg.vocab, cfg.hidden), key=mlx.random.key(6))
    ids = mlx.array([[3, 17, 63]])
    out = emb.lookup(table, ids)
    assert mlx.array_equal(out, table[ids]).item()
