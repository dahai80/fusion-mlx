# SPDX-License-Identifier: Apache-2.0
"""MTP dispatch gate helpers for BatchedEngine.

Resolved model_type + sidecar path are fed to ``dispatch_mtp_inject`` after the
LLM weights load. The dispatch table is keyed by TARGET model_type (qwen3_5,
qwen3_5_moe, gemma4_unified); sidecar-only config types are NOT dispatch keys.
This module isolates the synchronous decision surface; the async
``_apply_mtp_dispatch`` wrapper lives alongside BatchedEngine._start_llm.
"""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_DISPATCH_ATTACHED = "attached"
_DISPATCH_UNRESOLVED = "unresolved"
_DISPATCH_REJECTED = "rejected"
_DISPATCH_NO_INJECT = "no_inject"

_DEFAULT_MTP_DISPATCH_TIMEOUT_SEC = 30.0
_TIMEOUT_ENV = "FUSION_MLX_MTP_DISPATCH_TIMEOUT_SEC"


def _resolve_hf_model_type(model: Any) -> str | None:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        mt = getattr(cfg, "model_type", None)
        if isinstance(mt, str) and mt:
            return mt
        if isinstance(cfg, dict):
            mt = cfg.get("model_type")
            if isinstance(mt, str) and mt:
                return mt
    args = getattr(model, "args", None)
    if args is not None:
        mt = getattr(args, "model_type", None)
        if isinstance(mt, str) and mt:
            return mt
    tc = getattr(model, "text_config", None)
    if isinstance(tc, dict):
        mt = tc.get("model_type")
        if isinstance(mt, str) and mt:
            return mt
    mt = getattr(model, "model_type", None)
    if isinstance(mt, str) and mt:
        return mt
    logger.debug("[MTP-dispatch] could not resolve model_type from model object")
    return None


def _has_native_mtp_head(model: Any) -> bool:
    # Mirror BatchGenerator's eligibility candidate walk: the decode-enabled
    # marker lives on the model that carries the attached head (outer model
    # for sidecar injects, inner language_model for checkpoints whose patch
    # attaches ``mtp`` at load time from in-checkpoint mtp.* tensors).
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    return any(
        bool(getattr(candidate, "_fusion_mlx_mtp_decode_enabled", False))
        and hasattr(candidate, "mtp")
        for candidate in candidates
    )


def _run_dispatch_mtp_inject(
    model: Any,
    model_type: str | None = None,
    mtp_sidecar: Any = None,
    *,
    cli_vetted_model_type: str | None = None,
    allow_random_init: bool = False,
) -> str:
    from ...speculative.mtp import dispatch as _disp

    if _has_native_mtp_head(model):
        # A checkpoint with in-checkpoint mtp.* tensors already carries a
        # working head attached at load time. Injecting a sidecar over it
        # would discard real weights for random/sidecar ones, and refusing
        # (no sidecar passed) made --spec-decode mtp unusable for exactly
        # the checkpoints that support MTP natively. Keep the native head
        # and only install the hot loop.
        logger.info(
            "[MTP-dispatch] native MTP head present on loaded model; "
            "skipping sidecar inject"
        )
        _install_mtp_hot_loop()
        return _DISPATCH_ATTACHED

    effective = cli_vetted_model_type or model_type
    if effective is None:
        effective = _resolve_hf_model_type(model)
    if effective is None:
        logger.debug("[MTP-dispatch] no model_type resolved -> UNRESOLVED")
        return _DISPATCH_UNRESOLVED
    table = getattr(_disp, "_MTP_INJECT_DISPATCH", {})
    if effective not in table:
        logger.debug(
            "[MTP-dispatch] model_type=%s not registered -> NO_INJECT", effective
        )
        return _DISPATCH_NO_INJECT
    ok = _disp.dispatch_mtp_inject(
        model,
        effective,
        mtp_sidecar=mtp_sidecar,
        allow_random_init=allow_random_init,
    )
    if ok:
        _install_mtp_hot_loop()
        logger.debug(
            "[MTP-dispatch] attached model_type=%s sidecar=%s",
            effective,
            mtp_sidecar,
        )
        return _DISPATCH_ATTACHED
    logger.debug("[MTP-dispatch] injector refused model_type=%s -> REJECTED", effective)
    return _DISPATCH_REJECTED


def _install_mtp_hot_loop() -> None:
    try:
        from ...patches.mlx_lm_mtp import batch_generator as _bg

        if _bg.apply():
            logger.info("[MTP-dispatch] batch_generator hot-loop installed")
        else:
            logger.warning(
                "[MTP-dispatch] batch_generator.apply() refused; "
                "MTP draft/verify loop will NOT run (decode falls back to stock)"
            )
    except Exception as e:
        logger.warning(
            "[MTP-dispatch] failed to install batch_generator hot-loop: %s", e
        )


def _decide_mtp_dispatch_action(
    dispatch_result: str,
    cli_vetted_model_type: str | None = None,
) -> None:
    if dispatch_result == _DISPATCH_ATTACHED:
        return
    if dispatch_result == _DISPATCH_REJECTED:
        suffix = (
            f" (cli_vetted_model_type={cli_vetted_model_type})"
            if cli_vetted_model_type
            else ""
        )
        raise RuntimeError(f"[MTP] dispatch rejected by injector{suffix}")
    if cli_vetted_model_type:
        raise RuntimeError(
            f"[MTP] dispatch {dispatch_result} for cli-vetted "
            f"model_type={cli_vetted_model_type}; MTP requested but not attachable"
        )
    logger.debug("[MTP-dispatch] %s without cli vetting -> soft skip", dispatch_result)


def _get_mtp_dispatch_timeout_sec() -> float:
    raw = os.environ.get(_TIMEOUT_ENV)
    if raw is None or raw == "":
        return _DEFAULT_MTP_DISPATCH_TIMEOUT_SEC
    try:
        val = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "[MTP-dispatch] malformed %s=%r, falling back to default %.1fs",
            _TIMEOUT_ENV,
            raw,
            _DEFAULT_MTP_DISPATCH_TIMEOUT_SEC,
        )
        return _DEFAULT_MTP_DISPATCH_TIMEOUT_SEC
    return val


def _log_mtp_dispatch_timeout(
    model_type: str | None,
    mtp_sidecar: Any,
    timeout_sec: float,
) -> None:
    logger.critical(
        "[MTP-dispatch] TIMEOUT after %.1fs model_type=%s sidecar=%s - "
        "dispatch did not complete; refusing to proceed with MTP",
        timeout_sec,
        model_type,
        mtp_sidecar,
    )


def _apply_mtp_dispatch(
    model: Any,
    scheduler_config: Any,
    executor: Any,
    *,
    cli_vetted_model_type: str | None = None,
) -> str | None:
    model_type = getattr(scheduler_config, "mtp_model_type", None)
    sidecar = getattr(scheduler_config, "mtp_sidecar", None)
    if not model_type and not sidecar and not cli_vetted_model_type:
        logger.debug(
            "[MTP-dispatch] no MTP requested (sidecar/model_type/cli_vetted all "
            "None) -> skip dispatch gate"
        )
        return None
    timeout = _get_mtp_dispatch_timeout_sec()
    fut = executor.submit(_run_dispatch_mtp_inject, model, model_type, sidecar)
    try:
        result = fut.result(timeout=timeout if timeout > 0 else None)
    except TimeoutError as e:
        _log_mtp_dispatch_timeout(cli_vetted_model_type or model_type, sidecar, timeout)
        raise RuntimeError(f"[MTP] dispatch timeout after {timeout}s") from e
    _decide_mtp_dispatch_action(result, cli_vetted_model_type)
    return result
