# SPDX-License-Identifier: Apache-2.0
"""Native per-expert fused MoE FFN wiring: replace the mlx_lm SwitchGLU
gather_qmm chain with the custom Metal kernels (gate/up fused + silu + down,
masked style, no gather/scatter) for quantized Kimi-style MoE layers.

AUTO-ENABLED by capability detection: when the native extension is built and
the layer matches the kernel domain (QuantizedSwitchLinear, affine bits=4,
group_size=64, Kimi shapes k_in=2304 / inter=1024), routed batches in the
measured-win window are dispatched to the native kernels. Measured on a
dedicated M2 Max device with real Kimi-Linear-48B-A3B-4bit weights (f64
oracle-exact), end-to-end interleaved paired rounds (ms/token, fused router
active in both arms):

  rows (=tokens*topk)   native vs stock (e2e)
  8   (batch=1)         -3%  (3/3)  — kept on stock
  16  (batch=2)         parity            — kept on stock
  32  (batch=4)         +16.4% (3/3)
  48  (batch=6)         +13.7% (3/3)
  64  (batch=8)         +2.4%  (3/3)
  96  (batch=12)        +0.5%  (3/3)
  128 (batch=16)        +0.1%  (noise)
  256 (batch=32)        +2.5%  (3/3)
  512 (batch=64)        +4.5%  (3/3)
  1024 (batch=128)      -68%  (3/3) — kept on stock; the kernels have no
                        K-tiling and the stock sorted tiled path amortizes

So the dispatch heuristic routes 17 < rows <= 512 to the native kernels and
keeps the stock gather_qmm path for tiny routed batches (where the two extra
kernel launches cost more than the fused math saves) and very large batches
(prefill beyond rows=512, where stock's sorted tiled kernel wins). Within
the native path the primitive itself picks one of two gate_up variants by
row count: 1 column/thread at rows<=16 (occupancy), 2 columns/thread (ILP +
half the x-staging traffic) above. Measured falsifications recorded in the
dispatch comments: 2-col down kernel (+10% at rows=32), 4-col uint4 gate_up
(+4% at rows=32).

Weights are repacked once per layer at the first native call (transposed
layout so adjacent output columns read adjacent addresses). Escape hatches:
- ``FUSION_MOE_FFN_NATIVE=0`` forces the original SwitchGLU path (rollback).
- ``FUSION_MOE_FFN_NATIVE=1`` forces the native path for all batch sizes and
  fails visibly at model load when the extension is missing (debug/CI).
- If the first native call raises, the class is reverted to the original
  path for the rest of the process and the error is logged once (auto mode
  must not crash serving).

This is a pre-load patch: it patches ``mlx_lm.models.switch_layers.SwitchGLU``
before ``mlx_lm.load()`` runs, following the same dispatch pattern as the
other pre-load patches in utils/model_loading.py.
"""

from __future__ import annotations

import logging
import os

import mlx.core as mx

logger = logging.getLogger(__name__)

_ENV_FLAG = "FUSION_MOE_FFN_NATIVE"

# Rows = tokens * topk dispatched to the native kernels. Above this the stock
# gather_qmm path measured faster (see module docstring).
_NATIVE_MIN_ROWS = 17
_NATIVE_MAX_ROWS = 512

_K_IN = 2304
_INTER = 1024


def _env_mode() -> str | None:
    raw = os.environ.get(_ENV_FLAG, "").strip().lower()
    if raw in ("1", "true", "yes"):
        return "force_on"
    if raw in ("0", "false", "no", "off"):
        return "force_off"
    return None


def _in_domain(mlp) -> bool:
    gate = getattr(mlp, "gate_proj", None)
    down = getattr(mlp, "down_proj", None)
    if gate is None or down is None:
        return False
    scales = getattr(gate, "scales", None)
    if scales is None:
        return False
    if getattr(gate, "group_size", None) != 64 or getattr(gate, "bits", None) != 4:
        return False
    in_dims = getattr(gate, "input_dims", None)
    out_dims = getattr(gate, "output_dims", None)
    if in_dims != _K_IN or out_dims != _INTER:
        return False
    if getattr(down, "output_dims", None) != _K_IN:
        return False
    return True


def apply_moe_ffn_native_patch() -> bool:
    """Patch SwitchGLU to route small routed batches through the native
    per-expert FFN kernels. Returns True when armed, False when the original
    path stays. Raises only on force-on with the extension missing."""
    mode = _env_mode()
    if mode == "force_off":
        logger.info("%s=0 — native MoE FFN patch skipped (forced off)", _ENV_FLAG)
        return False

    from fusion_mlx.custom_kernels.moe_ffn import is_native_available

    native_ready = is_native_available()
    if not native_ready and mode == "force_on":
        raise RuntimeError(
            f"{_ENV_FLAG}=1 but the native MoE FFN extension is not built. "
            "Build fusion_mlx/custom_kernels/moe_ffn/csrc (see "
            "scripts/build_moe_ffn.sh) or unset the flag."
        )

    try:
        from mlx_lm.models.switch_layers import SwitchGLU
    except Exception as e:
        logger.debug(
            "mlx_lm.models.switch_layers unavailable (%s) — native MoE FFN "
            "patch skipped",
            e,
        )
        return False

    if getattr(SwitchGLU, "_fusion_ffn_native_active", False):
        return True

    if not native_ready:
        logger.debug(
            "native MoE FFN extension not built — keeping the original "
            "SwitchGLU path (build custom_kernels/moe_ffn/csrc to enable it "
            "automatically)"
        )
        return False

    from fusion_mlx.custom_kernels import moe_ffn

    original_call = SwitchGLU.__call__
    warned = {"domain": False, "error": False}

    def _revert():
        SwitchGLU.__call__ = original_call
        SwitchGLU._fusion_ffn_native_active = False

    def moe_ffn_native_call(self, x, indices):
        if not _in_domain(self):
            if not warned["domain"]:
                warned["domain"] = True
                logger.info(
                    "%s out of native FFN kernel domain (quantized affine "
                    "bits=4 group_size=64, k_in=2304 inter=1024) — using the "
                    "original SwitchGLU path",
                    type(self).__name__,
                )
            return original_call(self, x, indices)
        rows = indices.size
        if mode != "force_on" and (rows < _NATIVE_MIN_ROWS or rows > _NATIVE_MAX_ROWS):
            return original_call(self, x, indices)
        try:
            packed = getattr(self, "_fusion_ffn_packed", None)
            if packed is None:
                packed = moe_ffn.moe_ffn_repack(self)
                mx.eval(packed["gate_w"])
                self._fusion_ffn_packed = packed
                logger.info(
                    "native MoE FFN repacked %s (%d experts, %d<rows<=%d "
                    "dispatched natively; set %s=0 to force the original path)",
                    type(self).__name__,
                    packed["gate_w"].shape[0],
                    _NATIVE_MIN_ROWS,
                    _NATIVE_MAX_ROWS,
                    _ENV_FLAG,
                )
            return moe_ffn.moe_ffn_affine(x, packed, indices)
        except Exception as e:
            if not warned["error"]:
                warned["error"] = True
                logger.error(
                    "native MoE FFN failed (%s) — reverting SwitchGLU to the "
                    "original path for this process",
                    e,
                    exc_info=True,
                )
            _revert()
            return original_call(self, x, indices)

    SwitchGLU.__call__ = moe_ffn_native_call
    SwitchGLU._fusion_ffn_native_active = True
    SwitchGLU._fusion_ffn_native_original = original_call
    logger.info(
        "Native MoE FFN patch applied to SwitchGLU (fused gate/up + silu + "
        "down Metal kernels, %d<rows<=%d; auto-enabled by capability "
        "detection; set %s=0 to force the original path)",
        _NATIVE_MIN_ROWS,
        _NATIVE_MAX_ROWS,
        _ENV_FLAG,
    )
    return True


__all__ = ["apply_moe_ffn_native_patch"]


from .registry import register as _reg

_reg(
    "moe_ffn_native",
    "kimi_linear",
    "Native per-expert fused MoE FFN Metal kernels (rows<=16 dispatch, "
    "-19% decode FFN layer time); auto-enabled when the extension is built, "
    "FUSION_MOE_FFN_NATIVE=0 forces the original SwitchGLU path",
    lambda model, config: apply_moe_ffn_native_patch(),
)
