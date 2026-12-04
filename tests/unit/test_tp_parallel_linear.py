# SPDX-License-Identifier: Apache-2.0
"""Sharding math for column/row parallel linear.

The collective-free oracle: emulating tp_size ranks in-process (contiguous
block ranges — the same ranges sharder.py emits — then summing the
row-parallel outputs) must reproduce the full nn.Linear exactly. This
proves sharding-invariance without needing mlx.launch — CI runs it
everywhere; real 2-rank parity is gated separately (FUSION_TP_REAL_DIST).

Also covers the v2 quant-mode table (affine/mxfp4/nvfp4/mxfp8) and the
uint32 packing / group-size alignment guards.
"""

from __future__ import annotations

import pytest

mlx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from fusion_mlx.tp.parallel_linear import (
    MODE_DEFAULTS,
    ColumnParallelLinear,
    RowParallelLinear,
    pack_factor,
)


def _emulate_tp(x, w, tp_size):
    # Column-parallel emulation: rank r owns the CONTIGUOUS block
    # w[r*lo:(r+1)*lo, :] (axis 0 = out_features) — same ranges sharder.py
    # emits. Outputs stay sharded; explicit gather = block concatenation
    # along the feature axis.
    lo = w.shape[0] // tp_size
    parts = [x @ w[r * lo : (r + 1) * lo].T for r in range(tp_size)]
    return mlx.concatenate(parts, axis=-1)


def _row_emulate(x, w, tp_size):
    lo = w.shape[1] // tp_size
    parts = []
    for r in range(tp_size):
        xs = x[..., r * lo : (r + 1) * lo]
        parts.append(xs @ w[:, r * lo : (r + 1) * lo].T)
    return parts[0] + parts[1] if tp_size == 2 else sum(parts[1:], parts[0])


def test_column_then_row_equals_dense():
    rng = mlx.random.key(0)
    b, s, h, inter = 2, 5, 64, 128
    x = mlx.random.normal((b, s, h), key=rng)
    w1 = mlx.random.normal((inter, h), key=rng) * 0.05
    w2 = mlx.random.normal((h, inter), key=rng) * 0.05
    dense = (x @ w1.T) @ w2.T
    mlx.eval(dense)

    for tp in (2, 4):
        col = _emulate_tp(x, w1, tp)
        row = _row_emulate(col, w2, tp)
        mlx.eval(row)
        assert mlx.allclose(
            row, dense, atol=1e-4
        ).item(), f"tp={tp} sharding changed numerics"


def test_column_split_geometry():
    c = ColumnParallelLinear(64, 256, tp_rank=1, tp_size=4)
    assert c.local_out == 64
    assert c.shard_slices() == ((64, 128), (64, 128))


def test_row_split_geometry_and_guards():
    r = RowParallelLinear(256, 64, tp_rank=0, tp_size=2)
    assert r.local_in == 128
    assert r.shard_slices() == (0, 128)
    with pytest.raises(ValueError, match="divisible"):
        RowParallelLinear(63, 8, tp_rank=0, tp_size=2)
    with pytest.raises(ValueError, match="packing"):
        # 254 % 2 == 0 but local_in 127 breaks uint32 packing.
        RowParallelLinear(254, 8, tp_rank=0, tp_size=2, quant_mode="affine")
    with pytest.raises(ValueError, match="group_size"):
        RowParallelLinear(
            256, 8, tp_rank=0, tp_size=2, quant_mode="affine", group_size=96
        )


def test_column_geometry_guards():
    with pytest.raises(ValueError, match="divisible"):
        ColumnParallelLinear(64, 130, tp_rank=0, tp_size=4)
    with pytest.raises(ValueError, match="unknown quant_mode"):
        ColumnParallelLinear(64, 128, tp_rank=0, tp_size=2, quant_mode="int3")
    with pytest.raises(ValueError, match="fixes bits"):
        ColumnParallelLinear(64, 128, tp_rank=0, tp_size=2, quant_mode="mxfp8", bits=4)


def test_mode_defaults_table():
    assert MODE_DEFAULTS["affine"] == (64, 4)
    assert MODE_DEFAULTS["mxfp4"] == (32, 4)
    assert MODE_DEFAULTS["nvfp4"] == (16, 4)
    assert MODE_DEFAULTS["mxfp8"] == (32, 8)
    assert pack_factor(4) == 8
    assert pack_factor(8) == 4
    with pytest.raises(ValueError, match="bits"):
        pack_factor(3)


def test_make_layer_tp1_fast_path():
    # tp=1 (group None) must build plain dense/quantized local layers —
    # zero-overhead original path.
    c = ColumnParallelLinear(64, 128, tp_rank=0, tp_size=1)
    layer = c.make_layer()
    assert isinstance(layer, nn.Linear)
    assert layer.weight.shape == (128, 64)
    cq = ColumnParallelLinear(64, 128, tp_rank=0, tp_size=1, quant_mode="affine")
    lq = cq.make_layer()
    assert isinstance(lq, nn.QuantizedLinear)
    rq = RowParallelLinear(128, 64, tp_rank=0, tp_size=1, quant_mode="mxfp8")
    assert isinstance(rq.make_layer(), nn.QuantizedLinear)


def test_real_checkpoint_layout_constraints():
    # Real Qwen3.5-4B layer: hidden 2560, inter 9216, affine 4-bit group 64.
    # 9216 = 64 * 144, so row splits stay group-aligned for tp 2/3/4 —
    # the guards bite only on quant-config mismatch (here: wrong group).
    col = ColumnParallelLinear(2560, 9216, tp_rank=0, tp_size=2, quant_mode="affine")
    assert col.local_out == 4608
    row = RowParallelLinear(9216, 2560, tp_rank=0, tp_size=2, quant_mode="affine")
    assert row.local_in == 4608
    row4 = RowParallelLinear(9216, 2560, tp_rank=0, tp_size=4, quant_mode="affine")
    assert row4.local_in == 2304
    row3 = RowParallelLinear(9216, 2560, tp_rank=0, tp_size=3, quant_mode="affine")
    assert row3.local_in == 3072
    with pytest.raises(ValueError, match="group_size"):
        RowParallelLinear(
            9216, 2560, tp_rank=0, tp_size=2, quant_mode="affine", group_size=90
        )
    # nvfp4 group 16: tighter packing, same in-dims stay valid.
    row_nv = RowParallelLinear(9216, 2560, tp_rank=0, tp_size=2, quant_mode="nvfp4")
    assert row_nv.local_in == 4608 and row_nv.group_size == 16
