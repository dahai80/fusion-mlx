# SPDX-License-Identifier: Apache-2.0
"""Stable import surface for qwen4 MTP dispatch hooks.

The vendored model file registers as ``mlx_lm.models.qwen4_moe`` (relative
imports resolve against ``mlx_lm.models``, step3p7 pattern), so importing it
under its ``fusion_mlx.patches.qwen4`` path re-executes the file and breaks
on ``.base``. The MTP dispatch table therefore points here; these wrappers
resolve the registered vendored module (registering it if the pre-load patch
has not run yet) and forward.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

logger = logging.getLogger(__name__)


def _vendored() -> Any:
    if "mlx_lm.models.qwen4_moe" not in sys.modules:
        from . import apply_qwen4_patch

        apply_qwen4_patch()
    import mlx_lm.models.qwen4_moe

    return mlx_lm.models.qwen4_moe


def inject_qwen4_mtp(
    model: Any,
    mtp_sidecar: Any = None,
    *,
    allow_random_init: bool = False,
) -> bool:
    return _vendored().inject_qwen4_mtp(
        model, mtp_sidecar, allow_random_init=allow_random_init
    )


def validate_qwen4_mtp(model: Any) -> bool:
    return _vendored().validate_qwen4_mtp(model)
