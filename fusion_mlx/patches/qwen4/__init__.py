# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (qwen4_moe) model registration for the pinned mlx-lm.

The pinned mlx-lm (0d4d3d04f) predates upstream qwen4 support, and its
internals (mlx_lm.layers package, new cache API, sparse_attention kernels)
diverged from what upstream main expects. This vendored port targets the
pinned API instead: the model file registers as ``mlx_lm.models.qwen4_moe``
so ``mlx_lm.load`` picks it up by ``model_type``, with relative imports
resolving against ``mlx_lm.models`` (step3p7 pattern).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_APPLIED = False


def _register_module() -> None:
    qualname = "mlx_lm.models.qwen4_moe"
    if qualname in sys.modules:
        return

    here = Path(__file__).parent
    file_path = here / "qwen4_moe_model.py"
    spec = importlib.util.spec_from_file_location(qualname, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for {qualname} from {file_path}")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = "mlx_lm.models"
    sys.modules[qualname] = module
    spec.loader.exec_module(module)

    import mlx_lm.models as models_pkg

    models_pkg.qwen4_moe = module
    # Upstream mlx-lm names this architecture qwen4_exp (Preview checkpoints
    # carry model_type "qwen4_exp"); register the same module under both.
    # import_module resolves submodules through sys.modules, so the alias
    # needs a sys.modules entry, not just a package attribute.
    sys.modules["mlx_lm.models.qwen4_exp"] = module
    models_pkg.qwen4_exp = module
    logger.info("Registered %s from %s", qualname, file_path.name)


def apply_qwen4_patch() -> bool:
    """Register ``mlx_lm.models.qwen4_moe`` when upstream does not provide it."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        importlib.import_module("mlx_lm.models.qwen4_moe")
        logger.info("mlx-lm provides qwen4_moe natively; vendored port not applied")
        return False
    except ImportError:
        pass

    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        logger.debug("mlx_lm not importable - qwen4 patch skipped")
        return False

    _register_module()
    _APPLIED = True
    logger.info("qwen4_moe vendored port applied")
    return True
