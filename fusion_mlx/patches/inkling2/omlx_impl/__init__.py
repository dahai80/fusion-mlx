# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 (``inkling2``) model registration for mlx-lm."""

from __future__ import annotations

import importlib
import logging
import sys

logger = logging.getLogger(__name__)

_QUALNAME = "mlx_lm.models.inkling2"
# Looped checkpoints have their own model_type and the same model.
INKLING2_MODEL_TYPES = frozenset({"inkling2", "inkling2_loop"})


def apply_inkling2_patch() -> bool:
    """Make ``mlx_lm.models.inkling2`` resolve to oMLX's model."""
    try:
        from . import model
    except Exception as exc:  # noqa: BLE001 - a missing dependency must not abort
        logger.warning("Could not register %s: %s", _QUALNAME, exc)
        return False
    # Keep vendored submodules reachable: the vendored package was
    # registered first (its self-imports resolved against itself); alias
    # its submodules onto the oMLX model module so
    # "from mlx_lm.models.inkling2 import layers" keeps working for
    # kernel-level consumers while the top-level model is the oMLX one.
    vendored = sys.modules.get(_QUALNAME)
    sys.modules[_QUALNAME] = model
    importlib.import_module("mlx_lm.models").inkling2 = model
    if vendored is not None:
        for _attr in ("config", "layers", "kernels", "checkpoint", "vision"):
            _sub = getattr(vendored, _attr, None)
            if _sub is not None and not hasattr(model, _attr):
                setattr(model, _attr, _sub)
    remapping = importlib.import_module("mlx_lm.utils").MODEL_REMAPPING
    remapping["inkling2_loop"] = "inkling2"
    # Verify-shaped quantized matmuls: inert unless the generator arms
    # row-exact mode around an 8-row verify forward; strictly shape-gated
    # at call time.
    try:
        from .qwen35_verify_qmm import apply_verify_qmm_patch

        apply_verify_qmm_patch()
    except Exception:
        logger.warning("verify qmm patch not applied", exc_info=True)
    return True


__all__ = ["INKLING2_MODEL_TYPES", "apply_inkling2_patch"]
