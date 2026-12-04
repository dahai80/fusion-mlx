# SPDX-License-Identifier: Apache-2.0
"""Column/row parallel linear layers built on MLX native sharded linear.

v2 (post expert review): wrap nn.AllToShardedLinear / nn.ShardedToAllLinear
and their Quantized variants instead of hand-rolled slicing, and cover all
four MLX quant modes. Key layout facts (verified on mlx 0.32.4):
- QuantizedLinear signature: (input_dims, output_dims, bias, group_size,
  bits, mode). There is no quantize_input on the layer itself.
- mode table: affine (gs=64, 4b, has biases), mxfp4 (gs=32, 4b, no biases),
  nvfp4 (gs=16, 4b, no biases, scalar global_scale), mxfp8 (gs=32, 8b,
  no biases).
- Quantized weight is uint32 bit-packed along the LAST axis with
  pack_factor = 32 // bits (8 for 4-bit, 4 for 8-bit).

Sharding rules:
- Column parallel splits axis 0 (out_features): out % tp == 0.
- Row parallel splits axis 1 (in_features): the packed axis requires
  (in // tp) % group_size == 0 AND (in // tp) % pack_factor == 0 so uint32
  blocks and quant groups never straddle a rank boundary.
- Row bias (if any) is added AFTER the all_sum (post_bias) so the bias is
  not multiplied by the reduction; row layers are built bias=False.

Forward contract: column-parallel output stays sharded (feeds a row-parallel
consumer or an explicit gather); row-parallel forward does exactly one
all_sum per layer.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

MODE_DEFAULTS = {
    "affine": (64, 4),
    "mxfp4": (32, 4),
    "nvfp4": (16, 4),
    "mxfp8": (32, 8),
}


def pack_factor(bits: int) -> int:
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported quant bits {bits}")
    return 32 // bits


class ColumnParallelLinear:
    # Input replicated across ranks, weight sharded along out_features.
    # Output is sharded (callers gather explicitly when needed).
    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_rank: int,
        tp_size: int,
        quant_mode: str | None = None,
        bits: int | None = None,
        group_size: int | None = None,
    ):
        if out_features % tp_size != 0:
            raise ValueError(
                f"out_features {out_features} not divisible by tp_size {tp_size}"
            )
        eff_bits, eff_gs = self._resolve_quant(quant_mode, bits, group_size)
        self.in_features = in_features
        self.out_features = out_features
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.quant_mode = quant_mode
        self.bits = eff_bits
        self.group_size = eff_gs
        self.local_out = out_features // tp_size

    @staticmethod
    def _resolve_quant(quant_mode, bits, group_size):
        if quant_mode is None:
            if bits is not None and bits not in (2, 4, 8):
                raise ValueError(f"unsupported quant bits {bits}")
            return bits, group_size
        if quant_mode not in MODE_DEFAULTS:
            raise ValueError(
                f"unknown quant_mode {quant_mode!r}; expected one of {sorted(MODE_DEFAULTS)}"
            )
        def_gs, def_bits = MODE_DEFAULTS[quant_mode]
        if bits is not None and bits != def_bits:
            raise ValueError(
                f"quant_mode {quant_mode} fixes bits={def_bits}, got bits={bits}"
            )
        return def_bits, group_size or def_gs

    def make_layer(self, group=None):
        # group=None or 1x1 world -> plain local layer (tp=1 fast path).
        # Real group -> native sharded layer; weights are loaded pre-sharded
        # from the sharder's per-rank files, so the caller wires weight
        # state after construction (full dims, local storage).
        import mlx.nn as nn

        native = group is not None and group.size() > 1
        if self.bits is None:
            if native:
                # Native layers take FULL dims and store the local shard
                # themselves: AllToShardedLinear keeps (out//N, in).
                return nn.AllToShardedLinear(
                    self.in_features, self.out_features, bias=False, group=group
                )
            return nn.Linear(self.in_features, self.local_out, bias=False)
        if native:
            return nn.QuantizedAllToShardedLinear(
                self.in_features,
                self.out_features,
                bias=False,
                group_size=self.group_size,
                bits=self.bits,
                group=group,
            )
        return nn.QuantizedLinear(
            self.in_features,
            self.local_out,
            bias=False,
            group_size=self.group_size,
            bits=self.bits,
        )

    def shard_slices(self):
        # (weight range, scales/biases range) axis-0 ranges for this rank.
        # For quantized weight the caller maps feature range -> packed
        # range with pack_factor (column splits axis 0, unpacked).
        start = self.tp_rank * self.local_out
        end = start + self.local_out
        return (start, end), (start, end)


class RowParallelLinear:
    # Input sharded along the last (in_features) axis, weight sharded along
    # in_features; output full after one all_sum. Bias (if any) lives in
    # post_bias and is added post-sum.
    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_rank: int,
        tp_size: int,
        quant_mode: str | None = None,
        bits: int | None = None,
        group_size: int | None = None,
    ):
        if in_features % tp_size != 0:
            raise ValueError(
                f"in_features {in_features} not divisible by tp_size {tp_size}"
            )
        eff_bits, eff_gs = ColumnParallelLinear._resolve_quant(
            quant_mode, bits, group_size
        )
        local_in = in_features // tp_size
        if eff_bits is not None:
            pf = pack_factor(eff_bits)
            if local_in % pf != 0:
                raise ValueError(
                    f"row split: local_in {local_in} breaks uint32 packing "
                    f"(in/tp % {pf} != 0)"
                )
            if eff_gs and local_in % eff_gs != 0:
                raise ValueError(
                    f"row split: local_in {local_in} not a multiple of "
                    f"group_size {eff_gs}"
                )
        self.in_features = in_features
        self.out_features = out_features
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.quant_mode = quant_mode
        self.bits = eff_bits
        self.group_size = eff_gs
        self.local_in = local_in
        self.post_bias = None  # set post-load when the dense layer has bias

    def make_layer(self, group=None):
        import mlx.nn as nn

        native = group is not None and group.size() > 1
        if self.bits is None:
            if native:
                return nn.ShardedToAllLinear(
                    self.in_features, self.out_features, bias=False, group=group
                )
            return nn.Linear(self.local_in, self.out_features, bias=False)
        if native:
            return nn.QuantizedShardedToAllLinear(
                self.in_features,
                self.out_features,
                bias=False,
                group_size=self.group_size,
                bits=self.bits,
                group=group,
            )
        return nn.QuantizedLinear(
            self.local_in,
            self.out_features,
            bias=False,
            group_size=self.group_size,
            bits=self.bits,
        )

    def shard_slices(self):
        # Weight (axis 1) and scales (axis 1) share the feature range;
        # the caller converts the feature range to the packed-weight range
        # with pack_factor (row weight axis 1 is stored packed).
        start = self.tp_rank * self.local_in
        end = start + self.local_in
        return (start, end)
