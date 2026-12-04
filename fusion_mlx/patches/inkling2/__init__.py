# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 model registration for the pinned mlx-lm (0.32.3.dev8).

Vendors mlx-lm PR 2086 (Inkling2LoopForConditionalGeneration) verbatim
under ./inkling2/ and fills the 5 module paths the vendored code imports
that the pinned mlx-lm lacks (they come from the post-#2082 "New models
layout"): mlx_lm.layers.common, mlx_lm.layers.distributed,
mlx_lm.layers.moe (SwitchLinear subset), mlx_lm.kernels.common, and
mlx_lm.models.muse_spark.model (multi-GPU shard entry only; raises).

Shim modules are registered into sys.modules ONLY when the real module
is not importable, so a future mlx-lm upgrade that ships the new layout
shadows these automatically.

Once the pinned mlx-lm carries PR 2086 upstream this package can be
removed along with the dispatch branch in
fusion_mlx/utils/model_loading.py.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
import types
from pathlib import Path

logger = logging.getLogger(__name__)

PR_HEAD_SHA = "e2b5bbd04a2f0479d0f5da5eb58a90147d3f16ab"
PR_URL = "https://github.com/ml-explore/mlx-lm/pull/2086"

_APPLIED = False

# qualname -> shim-relative file. Parents (mlx_lm.layers, mlx_lm.kernels,
# mlx_lm.models.muse_spark) are created as namespace stubs when missing.
_SHIM_MODULES = {
    "mlx_lm.layers.common": "layers/common.py",
    "mlx_lm.layers.distributed": "layers/distributed.py",
    "mlx_lm.layers.moe": "layers/moe.py",
    "mlx_lm.kernels.common": "kernels/common.py",
    "mlx_lm.models.muse_spark.model": "models/muse_spark/model.py",
}


def _module_is_importable(qualname: str) -> bool:
    if qualname in sys.modules:
        return True
    try:
        importlib.import_module(qualname)
        return True
    except ImportError:
        return False


def _register_shim(qualname: str, rel_path: str) -> None:
    if _module_is_importable(qualname):
        logger.debug("inkling2 shim skipped, real module present: %s", qualname)
        return

    here = Path(__file__).parent
    shim_root = here / "_shim"

    parts = qualname.split(".")
    for i in range(1, len(parts)):
        prefix = ".".join(parts[:i])
        if prefix in sys.modules or _module_is_importable(prefix):
            continue
        stub = types.ModuleType(prefix)
        stub.__path__ = [str(shim_root.joinpath(*prefix.split(".")[2:]))]
        sys.modules[prefix] = stub
        logger.info("Registered stub parent %s for inkling2 shim", prefix)

    file_path = shim_root / rel_path
    spec = importlib.util.spec_from_file_location(qualname, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for shim {qualname}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualname] = module
    spec.loader.exec_module(module)
    logger.info("Registered inkling2 shim %s", qualname)


def _register_shims() -> None:
    for qualname, rel_path in _SHIM_MODULES.items():
        _register_shim(qualname, rel_path)


def _register_vendored_model() -> None:
    qualname = "mlx_lm.models.inkling2"
    if qualname in sys.modules:
        return
    here = Path(__file__).parent
    pkg_dir = here / "inkling2"
    init_file = pkg_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        qualname, str(init_file), submodule_search_locations=[str(pkg_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for {qualname}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = qualname
    sys.modules[qualname] = module
    spec.loader.exec_module(module)
    logger.info("Registered %s from %s", qualname, pkg_dir)


def _register_model_type_aliases() -> None:
    try:
        import mlx_lm.utils as _utils

        remapping = getattr(_utils, "MODEL_REMAPPING", None)
        if isinstance(remapping, dict):
            remapping.setdefault("inkling2_loop", "inkling2")
    except Exception as e:
        logger.debug("inkling2 model_type remapping skipped: %s", e)

    base = sys.modules.get("mlx_lm.models.inkling2")
    if base is not None:
        sys.modules.setdefault("mlx_lm.models.inkling2_loop", base)


_UNIFY = False
_COMPILE = False


def install_compile_decode(model) -> bool:
    """Compile whole decode visits (sliding + global layers) behind
    FUSION_INKLING2_COMPILE=1.

    Opt-in until the real-shape speed gate passes: the compiled path falls
    back to the original implementation outside its steady state (B=1,
    L=1, ring at size, no conv mask), so correctness never depends on it.
    Decode attention inside the compiled fns goes through the same
    relative_attention kernel (with key_rot) as the eager path, keeping
    decode and spec verify rows consistent.
    """
    global _COMPILE
    if _COMPILE:
        return False
    import os

    if os.environ.get("FUSION_INKLING2_COMPILE") != "1":
        return False
    if omlx_backend_active() or "omlx_impl" in type(model).__module__:
        logger.info(
            "Inkling-2 compiled decode skipped (oMLX backend has own fast paths)"
        )
        return False
    from .compiled_decode import patch_model

    n = patch_model(model)
    _COMPILE = True
    logger.info("Inkling-2 compiled decode installed (%s sliding layers)", n)
    return True


def install_attention_unify() -> None:
    """Unify every attention forward on the relative_attention kernel.

    The vendored dispatch routes L>1 to the relative_attention Metal
    kernel but L==1/B==1 to fused sdpa. The two reductions round
    differently and T=0 greedy diverges between a verify row and the
    same row decoded alone. The kernel reduces each query row over its
    own visible key range (key_start), so a 1-row decode step through
    the same kernel follows the exact reduction order of the matching
    verify row.

    Installed at patch-apply time so EVERY server that loads the model
    gets it — with or without the DSpark drafter attached. Without this
    a drafter-less plain server decodes L==1 through fused sdpa and
    diverges from the spec path within 64 tokens (bug #1789 rig).
    """
    global _UNIFY
    if _UNIFY:
        return

    import mlx.core as mx

    from mlx_lm.models.cache import RotatingKVCache
    from mlx_lm.models.inkling2 import layers as ink_layers
    from mlx_lm.models.inkling2.kernels import relative_attention

    from .inkling2 import verify_attention

    _use_kernels = ink_layers._use_kernels

    def _attention(self, query, key, value, position_bias, sinks, cache):
        B, _, L, _ = query.shape
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        bf16 = query.dtype == key.dtype == value.dtype == mx.bfloat16
        if not (_use_kernels() and bf16):
            return self._attention_reference_fallback(
                query, key, value, position_bias, sinks, cache
            )
        # oMLX 0.8.4 verify_attention port: the whole multi-row verify block
        # in one launch, replicating MLX's sdpa_vector_2pass per-row
        # arithmetic. Returns None for shapes outside its domain; those keep
        # the relative_attention kernel (prefill batches, rotating rings).
        import os

        if (
            os.environ.get("FUSION_INKLING2_VERIFY_ATTENTION", "1") == "1"
            and B == 1
            and 1 < L <= verify_attention.MAX_ROWS
            and not isinstance(cache, RotatingKVCache)
        ):
            fused = verify_attention.rows_attention(
                query,
                key,
                value,
                position_bias,
                sinks,
                scale=self.scaling,
                window=self.sliding_window or 0,
            )
            if fused is not None:
                return fused.transpose(0, 2, 1, 3)
        key_start = mx.broadcast_to(S - end, (B,))
        # A single-row decode step on a rotating cache sees the raw ring
        # (newest slot at offset % S - 1), not the end-aligned layout the
        # multi-row path gets from _update_concat. Without the rotation the
        # kernel indexes the distance bias at the wrong lag once the ring
        # has wrapped (context > window). RING=0 callers stay bit-exact.
        key_rot = None
        if (
            L == 1
            and B == 1
            and cache is not None
            and isinstance(cache, RotatingKVCache)
        ):
            key_rot = mx.full((B,), end % S, mx.int32)
        return relative_attention(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            key_start=key_start,
            key_rot=key_rot,
        )

    def _fallback(self, query, key, value, position_bias, sinks, cache):
        from mlx_lm.models.inkling2.layers import (
            _attention_reference,
            _key_positions,
            _positions,
        )

        B, _, L, _ = query.shape
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        return _attention_reference(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            query_positions=_positions(end - L, L),
            key_positions=_key_positions(cache, S, L, end),
        )

    ink_layers.Attention._attention_reference_fallback = _fallback
    ink_layers.Attention._attention = _attention
    _UNIFY = True
    logger.info("Inkling-2 attention unified on relative_attention kernel (all L)")


def apply_inkling2_patch() -> bool:
    """Register the vendored inkling2 model. Idempotent.

    Must run before mlx_lm.load() encounters model_type inkling2_loop.

    Returns True if freshly applied, False if already applied or mlx_lm
    is not importable.
    """
    global _APPLIED
    if _APPLIED:
        return False

    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        logger.debug("mlx_lm not importable — inkling2 patch skipped")
        return False

    import os

    backend = os.environ.get("FUSION_INKLING2_BACKEND", "omlx")
    if backend == "omlx":
        try:
            # Vendored package first: its modules use absolute
            # self-imports (mlx_lm.models.inkling2.config, ...) and need
            # the PR-2086 shim modules (mlx_lm.layers.*, kernels.*) to
            # exist. Register shims + vendored package so everything is
            # importable, then swap only the top-level entry to the
            # oMLX model below. Vendored submodules stay reachable via
            # the sys.modules cache (kernel unit tests import them).
            _register_shims()
            _register_vendored_model()
            from .omlx_impl import apply_inkling2_patch as _apply_omlx

            if _apply_omlx():
                _register_model_type_aliases()
                _APPLIED = True
                logger.info("Inkling-2 patch applied (oMLX backend)")
                return True
        except Exception:
            logger.warning(
                "oMLX inkling2 backend failed to register; falling back to PR 2086 vendored backend",
                exc_info=True,
            )
    else:
        logger.info(
            "Inkling-2 backend forced to PR 2086 vendored via FUSION_INKLING2_BACKEND"
        )

    _register_shims()
    _register_vendored_model()
    _register_model_type_aliases()
    install_attention_unify()

    _APPLIED = True
    logger.info("Inkling-2 patch applied (PR 2086 head %s)", PR_HEAD_SHA[:8])
    return True


def is_applied() -> bool:
    return _APPLIED


def omlx_backend_active() -> bool:
    """True when the registered inkling2 model is the oMLX backend."""
    import os

    if not _APPLIED:
        return False
    if os.environ.get("FUSION_INKLING2_BACKEND", "omlx") != "omlx":
        return False
    import sys

    mod = sys.modules.get("mlx_lm.models.inkling2")
    return mod is not None and "omlx_impl" in getattr(mod, "__name__", "")


from ..registry import register as _reg

_reg(
    "inkling2_mlxlm_pr2086",
    "inkling2_loop",
    "Inkling-2 looped model (mlx-lm PR 2086, not in pinned 0.32.3.dev8)",
    lambda model, config: (
        apply_inkling2_patch(),
        install_compile_decode(model),
    )[0],
    upstream_issue=PR_URL,
)

__all__ = [
    "apply_inkling2_patch",
    "install_attention_unify",
    "install_compile_decode",
    "is_applied",
    "omlx_backend_active",
    "PR_HEAD_SHA",
    "PR_URL",
]
