# SPDX-License-Identifier: Apache-2.0
"""Fused MoE router wiring: replace the ~7-op Python router chain with the
native Metal kernel (PR #1823) for Kimi-style MoE layers.

AUTO-ENABLED by capability detection: when the native extension is built and
the model matches the kernel domain (256 experts / top-8 / sigmoid scoring /
renormalize), the native path is used with no configuration. Devices without
the extension keep the original router chain (debug log) — that is the
expected state for plain pip installs, not a failure.

Escape hatches:
- ``FUSION_MOE_FUSED_ROUTER=0`` forces the original chain (rollback).
- ``FUSION_MOE_FUSED_ROUTER=1`` forces the native path and fails visibly at
  model load when the extension is missing (debug/CI).
- If the first native call raises, the class is reverted to the original
  chain for the rest of the process and the error is logged once (auto mode
  must not crash serving).

The kernel expects POST-sigmoid scores; ``mx.sigmoid`` is deliberately kept
outside (MLX bf16 sigmoid fast path is not reproducible in a custom kernel,
it flips top-K boundary picks). Selection/renorm semantics match
``_group_expert_select`` with renormalize=True — verified oracle-exact plus
~6.1% end-to-end decode improvement on a dedicated M2 Max device (8/8
paired rounds, n=256).

This is a pre-load patch: it patches ``mlx_lm.models.kimi_linear``'s
KimiSparseMoE class before ``mlx_lm.load()`` runs, following the same
dispatch pattern as the other pre-load patches in utils/model_loading.py.
"""

from __future__ import annotations

import logging
import os

import mlx.core as mx

logger = logging.getLogger(__name__)

_ENV_FLAG = "FUSION_MOE_FUSED_ROUTER"

_EXPERTS = 256
_TOPK = 8


def _env_mode() -> str | None:
    raw = os.environ.get(_ENV_FLAG, "").strip().lower()
    if raw in ("1", "true", "yes"):
        return "force_on"
    if raw in ("0", "false", "no", "off"):
        return "force_off"
    return None


def apply_moe_fused_router_patch() -> bool:
    """Patch KimiSparseMoE to route through the native fused router kernel.

    Returns True when the native path is armed (or already armed), False
    when the original chain stays (flag off / extension missing / mlx_lm
    unavailable). Raises only on force-on with the extension missing.
    """
    mode = _env_mode()
    if mode == "force_off":
        logger.info("%s=0 — fused MoE router patch skipped (forced off)", _ENV_FLAG)
        return False

    from fusion_mlx.custom_kernels.moe_router import is_native_available

    native_ready = is_native_available()
    if not native_ready and mode == "force_on":
        raise RuntimeError(
            f"{_ENV_FLAG}=1 but the native fused MoE router extension is not "
            "built. Build fusion_mlx/custom_kernels/moe_router/csrc (see "
            "PR #1823) or unset the flag."
        )

    try:
        from mlx_lm.models.kimi_linear import KimiSparseMoE
    except Exception as e:
        logger.debug(
            "mlx_lm.models.kimi_linear unavailable (%s) — fused MoE router "
            "patch skipped",
            e,
        )
        return False

    if getattr(KimiSparseMoE, "_fusion_fused_router_active", False):
        return True

    if not native_ready:
        logger.debug(
            "native fused MoE router extension not built — keeping the "
            "original router chain (build custom_kernels/moe_router/csrc "
            "to enable it automatically)"
        )
        return False

    from fusion_mlx.custom_kernels.moe_router import _ext

    original_call = KimiSparseMoE.__call__
    warned = {"domain": False, "error": False}

    def _in_domain(args) -> bool:
        return (
            args.num_experts == _EXPERTS
            and args.num_experts_per_token == _TOPK
            and args.moe_router_activation_func == "sigmoid"
            and args.moe_renormalize
        )

    def moe_fused_call(self, x):
        args = self.args
        if not _in_domain(args):
            if not warned["domain"]:
                warned["domain"] = True
                logger.info(
                    "%s config out of fused-router kernel domain "
                    "(experts=%s topk=%s activation=%s renorm=%s) — using "
                    "the original router chain",
                    type(self).__name__,
                    args.num_experts,
                    args.num_experts_per_token,
                    args.moe_router_activation_func,
                    args.moe_renormalize,
                )
            return original_call(self, x)
        try:
            scores = mx.sigmoid(self.gate(x))
            inds, weights = _ext.moe_fused_router(
                scores,
                self.e_score_correction_bias,
                mx.array([args.routed_scaling_factor], dtype=mx.float32),
                args.num_experts_per_token,
            )
        except Exception as e:
            # Auto mode must not crash serving: revert to the original chain
            # for the rest of the process, log once, serve this call natively
            # un-fused.
            if not warned["error"]:
                warned["error"] = True
                logger.error(
                    "native fused MoE router failed (%s) — reverting "
                    "KimiSparseMoE to the original router chain for this "
                    "process",
                    e,
                    exc_info=True,
                )
            KimiSparseMoE.__call__ = original_call
            KimiSparseMoE._fusion_fused_router_active = False
            return original_call(self, x)
        out = self.switch_mlp(x, inds)
        out = (out * weights[..., None]).sum(axis=-2)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x)
        return out

    KimiSparseMoE.__call__ = moe_fused_call
    KimiSparseMoE._fusion_fused_router_active = True
    KimiSparseMoE._fusion_fused_router_original = original_call
    logger.info(
        "Fused MoE router patch applied to KimiSparseMoE (native Metal "
        "kernel; auto-enabled by capability detection; set %s=0 to force "
        "the original router chain)",
        _ENV_FLAG,
    )
    return True


__all__ = ["apply_moe_fused_router_patch"]


from .registry import register as _reg

_reg(
    "moe_fused_router",
    "kimi_linear",
    "Native fused MoE router Metal kernel (bias + top-K + renorm + scale, "
    "~6% decode); auto-enabled when the extension is built, "
    "FUSION_MOE_FUSED_ROUTER=0 forces the original chain",
    lambda model, config: apply_moe_fused_router_patch(),
)
