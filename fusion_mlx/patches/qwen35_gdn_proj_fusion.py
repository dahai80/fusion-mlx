# SPDX-License-Identifier: Apache-2.0
"""Fuse the four GatedDeltaNet input projections (qkv/z/b/a) into one
quantized matmul per GDN layer (qwen3_5 family, #2132 batched-decode axis).

At batched decode the stock path launches four quantized_matmul kernels per
GDN layer per step (24 layers on qwen3.5-4B -> 96 launches/step); with the
GPU already busy the dispatch cost stops being hidden. Concatenating the
four projection weights along the output dim keeps every output row's
scales/biases intact, so the fused matmul is row-identical to the stock
calls (verified bitwise by a per-layer probe at install time; a probe
failure leaves that layer stock, fail-closed).

Escape hatch: FUSION_MLX_GDN_PROJ_FUSION=0 restores the stock path at the
next load. Installed layers carry the _fusion_gdn_proj_fused marker; the
original four projections are dropped only after the probe passes.
"""

import logging
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import sum_gradients
from mlx_lm.models.gated_delta import gated_delta_update
from mlx_lm.models.qwen3_5 import normalize_qk

logger = logging.getLogger(__name__)

_TAG = "_fusion_gdn_proj_fused"
_ENV = "FUSION_MLX_GDN_PROJ_FUSION"
_PATCHED_ATTR = "_fusion_gdn_stock_call"


class GDNInProjFused(nn.Module):
    def __init__(self, weight, scales, biases, group_size, bits):
        super().__init__()
        self.weight = weight
        self.scales = scales
        if biases is not None:
            self.biases = biases
        self.group_size = group_size
        self.bits = bits

    def __call__(self, x):
        return mx.quantized_matmul(
            x,
            self.weight,
            scales=self.scales,
            biases=self.get("biases"),
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


def iter_gdn_layers(model):
    layers = getattr(model, "layers", None)
    if layers is None:
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
    if not layers:
        return
    for lyr in layers:
        attn = getattr(lyr, "linear_attn", None)
        if attn is not None:
            yield lyr


def _quant_linear(mod):
    return isinstance(mod, nn.QuantizedLinear)


def _gdn_call(self, inputs, mask=None, cache=None):
    fused = self.get("in_proj_fused") if hasattr(self, "in_proj_fused") else None
    if fused is None:
        return self._fusion_gdn_stock_call(inputs, mask=mask, cache=cache)
    stock = self._fusion_gdn_stock_call
    B, S, _ = inputs.shape
    if self.sharding_group is not None:
        inputs = sum_gradients(self.sharding_group)(inputs)

    qkvzba = fused(inputs)
    qkv = qkvzba[..., : self.key_dim * 2 + self.value_dim]
    z = qkvzba[
        ...,
        self.key_dim * 2 + self.value_dim : self.key_dim * 2 + 2 * self.value_dim,
    ].reshape(B, S, self.num_v_heads, self.head_v_dim)
    b = qkvzba[..., self.key_dim * 2 + 2 * self.value_dim : -self.num_v_heads]
    a = qkvzba[..., -self.num_v_heads :]

    if cache is not None and cache[0] is not None:
        conv_state = cache[0]
    else:
        conv_state = mx.zeros(
            (B, self.conv_kernel_size - 1, self.conv_dim),
            dtype=inputs.dtype,
        )

    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        if cache.lengths is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
    conv_out = nn.silu(self.conv1d(conv_input))

    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim],
        )
    ]

    state = cache[1] if cache else None
    q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)

    out, state = gated_delta_update(
        q,
        k,
        v,
        a,
        b,
        self.A_log,
        self.dt_bias,
        state,
        mask,
        use_kernel=not self.training,
    )

    if cache is not None:
        cache[1] = state
        cache.advance(S)

    out = self.norm(out, z)
    out = self.out_proj(out.reshape(B, S, -1))

    if self.sharding_group is not None:
        out = mx.distributed.all_sum(out, group=self.sharding_group)

    return out


def _patch_gdn_class():
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    if hasattr(GatedDeltaNet, _PATCHED_ATTR):
        return
    GatedDeltaNet._fusion_gdn_stock_call = GatedDeltaNet.__call__
    GatedDeltaNet.__call__ = _gdn_call
    setattr(GatedDeltaNet, _PATCHED_ATTR, True)


def install_gdn_proj_fusion(model) -> int:
    if os.environ.get(_ENV, "1") == "0":
        return 0
    # MTP-wrapped models are incompatible with the class-level __call__
    # patch: the mlx_lm_mtp wrapper replaces GatedDeltaNet.__call__ with
    # its chunked version (which reads the stock in_proj_* attributes)
    # whenever the MTP patch activates — potentially AFTER this install
    # deleted those attributes. Any fresh prefill then crashes the engine
    # with AttributeError: 'GatedDeltaNet' object has no attribute
    # 'in_proj_qkv' (#2142). Serve-level A/B showed zero gain from this
    # fusion on MTP models anyway, so skip them entirely.
    if hasattr(model, "language_model") or hasattr(model, "mtp_forward"):
        logger.debug("GDN proj fusion skipped: MTP/VLM-wrapped model")
        return 0
    targets = [
        lyr.linear_attn
        for lyr in iter_gdn_layers(model)
        if not getattr(lyr.linear_attn, _TAG, False)
    ]
    if not targets:
        return 0
    _patch_gdn_class()
    installed = 0
    for gdn in targets:
        mods = [
            getattr(gdn, name, None)
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        ]
        if any(m is None or not _quant_linear(m) for m in mods):
            continue
        has_bias = [m.get("biases") is not None for m in mods]
        if any(has_bias) and not all(has_bias):
            continue
        group_sizes = {m.group_size for m in mods}
        bits_set = {m.bits for m in mods}
        if len(group_sizes) != 1 or len(bits_set) != 1:
            continue
        group_size = group_sizes.pop()
        bits = bits_set.pop()
        weight = mx.concatenate([m.weight for m in mods], axis=0)
        scales = mx.concatenate([m.scales for m in mods], axis=0)
        biases = (
            mx.concatenate([m.get("biases") for m in mods], axis=0)
            if all(has_bias)
            else None
        )
        fused = GDNInProjFused(weight, scales, biases, group_size, bits)
        if not _probe(gdn, mods, fused):
            logger.warning("GDN in-proj fusion parity probe failed; layer left stock")
            continue
        gdn.in_proj_fused = fused
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
            delattr(gdn, name)
        setattr(gdn, _TAG, True)
        installed += 1
    if installed:
        logger.info(
            "GDN in-proj fusion installed on %d/%d linear-attn layers "
            "(FUSION_MLX_GDN_PROJ_FUSION=0 to disable)",
            installed,
            len(targets),
        )
    return installed


def _probe(gdn, mods, fused) -> bool:
    try:
        hidden = gdn.hidden_size
        dtype = mods[0].scales.dtype
        x = mx.random.normal((1, 1, hidden)).astype(dtype)
        outs_stock = [m(x) for m in mods]
        out_fused = fused(x)
        offsets = []
        pos = 0
        for m in mods:
            offsets.append(pos)
            pos += m.weight.shape[0]
        slices = [
            out_fused[..., o : o + m.weight.shape[0]] for o, m in zip(offsets, mods)
        ]
        mx.eval(*outs_stock, out_fused)
        return all(mx.array_equal(s, o) for s, o in zip(slices, outs_stock))
    except Exception as e:
        logger.warning("GDN in-proj fusion probe error: %s", e)
        return False
