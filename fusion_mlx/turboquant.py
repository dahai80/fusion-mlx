# SPDX-License-Identifier: Apache-2.0
"""TurboQuant mode resolution and compatibility checks.

Adapted from Rapid-MLX vllm_mlx/turboquant.py (Apache-2.0).
Fusion-mlx branding: env-vars use FUSION_MLX_ prefix.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

TURBOQUANT_MODES: tuple[str, ...] = ("v4", "k8v4")
DEFAULT_TURBOQUANT_MODE = "v4"

SKIP_REASON_SLIDING = "sliding-window"
SKIP_REASON_MLA = "mla"
SKIP_REASON_OTHER = "other"

MODELS_INCOMPATIBLE_WITH_TURBOQUANT: dict[str, str] = {
    r"gemma[-_]?3": SKIP_REASON_SLIDING,
    r"gpt[-_]?oss": SKIP_REASON_SLIDING,
    r"deepseek[-_]?v3": SKIP_REASON_MLA,
    r"deepseek[-_]?v4": SKIP_REASON_MLA,
    r"kimi[-_]?k2\.?5": SKIP_REASON_MLA,
    r"kimi[-_]?k2\.?6": SKIP_REASON_MLA,
}

_COMPILED_SKIP_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), reason)
    for pat, reason in MODELS_INCOMPATIBLE_WITH_TURBOQUANT.items()
)


def resolve_turboquant_mode_default(args: Any, *, model_name: str) -> str | None:
    raw = getattr(args, "kv_cache_turboquant", None)
    if raw == "none":
        logger.info(
            "TurboQuant off-switch: --kv-cache-turboquant=none — "
            "disabling TurboQuant even though alias %r may carry turboquant_tier.",
            model_name,
        )
        return None
    if raw is not None:
        return raw
    # Standard KV quantization is now expressed only through
    # --kv-cache-dtype (default int4); an explicit non-default dtype is an
    # operator choice that wins over the alias-driven TurboQuant default.
    if getattr(args, "kv_cache_dtype", "int4") != "int4":
        return None
    try:
        from .model_auto_config import detect_model_config
    except ImportError:
        return None
    cfg = detect_model_config(model_name)
    if cfg is not None and cfg.turboquant_tier == "k8v4_verified":
        logger.info(
            "TurboQuant default: alias %r is turboquant_tier=k8v4_verified "
            "— engine defaults to --kv-cache-turboquant k8v4.",
            model_name,
        )
        return "k8v4"
    return None


def is_incompatible_with_turboquant(
    *,
    model_name: str | None = None,
    hf_path: str | None = None,
    hf_config: dict[str, Any] | None = None,
    alias_metadata: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    if alias_metadata:
        if alias_metadata.get("sliding_window"):
            return True, SKIP_REASON_SLIDING
        if alias_metadata.get("is_mla"):
            return True, SKIP_REASON_MLA
    if hf_config:
        sw = hf_config.get("sliding_window")
        if isinstance(sw, int) and sw > 0:
            return True, SKIP_REASON_SLIDING
        model_type = hf_config.get("model_type")
        if isinstance(model_type, str):
            mt = model_type.lower()
            if mt in {"gemma3", "gemma3_text", "gpt_oss"}:
                return True, SKIP_REASON_SLIDING
            if mt in {"deepseek_v3", "deepseek_v4"}:
                return True, SKIP_REASON_MLA
        needle = f"{model_name or ''} {hf_path or ''}".lower()
        if any(
            pat in needle
            for pat in ("deepseek-v3", "deepseek_v3", "deepseek-v4", "deepseek_v4")
        ):
            q_rank = hf_config.get("q_lora_rank")
            kv_rank = hf_config.get("kv_lora_rank")
            if (
                isinstance(q_rank, int)
                and q_rank > 0
                and isinstance(kv_rank, int)
                and kv_rank > 0
            ):
                return True, SKIP_REASON_MLA
    needle = f"{model_name or ''} {hf_path or ''}"
    for pattern, reason in _COMPILED_SKIP_PATTERNS:
        if pattern.search(needle):
            return True, reason
    return False, None


def _register_in_mlx_lm_cache_globals() -> None:
    # mlx_lm load_prompt_cache resolves cache classes from its own module
    # globals (globals()[class_name].from_state(state)). Without this
    # registration every TurboQuant prefix-cache entry saved through
    # save_prompt_cache raises KeyError at load (#1957 lineage).
    import mlx_lm.models.cache as _mlx_cache

    from .turboquant_kv import K8V4TurboQuantKVCache, turboquant_cache_class

    # Bits-carrier classes for every width the plain cache can hold:
    # auto_select_bits yields 3 and 4, explicit configs use the integer
    # set, and fractional widths go through _SplitCodec states. The
    # factory registers each name it creates, so pre-creating the common
    # set here makes load_prompt_cache work in a fresh process that only
    # imports fusion_mlx.turboquant.
    for _bits in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 8.0):
        turboquant_cache_class(_bits)

    _mlx_cache.__dict__.setdefault("K8V4TurboQuantKVCache", K8V4TurboQuantKVCache)
    # Legacy saves of bare vendored-class instances were unloadable before
    # (base from_state crashed on the list state); map the bare name to the
    # B4 carrier, the dominant auto-selected width, so they load instead.
    _mlx_cache.__dict__.setdefault(
        "TurboQuantKVCache", _mlx_cache.__dict__["TurboQuantKVCacheB4"]
    )
