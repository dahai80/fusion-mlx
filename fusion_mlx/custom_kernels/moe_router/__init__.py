"""Native fused MoE router kernel (bias + top-K + renorm + scale in one kernel)."""

import logging

import mlx.core as mx

logger = logging.getLogger(__name__)

try:
    from . import _ext
except Exception as exc:  # pragma: no cover - depends on local native build
    _ext = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

NATIVE_SYMBOLS = ("moe_fused_router",)


def is_native_available() -> bool:
    return _ext is not None


def import_error() -> Exception | None:
    return _IMPORT_ERROR


def native_symbols() -> tuple[str, ...]:
    if _ext is None:
        return ()
    return tuple(name for name in NATIVE_SYMBOLS if hasattr(_ext, name))


def moe_fused_router(scores, bias, scale=1.0, topk=8, stream=None):
    if _ext is None:
        raise ImportError(f"native fused MoE router unavailable: {_IMPORT_ERROR}")
    if not isinstance(scale, mx.array):
        scale = mx.array([scale], dtype=mx.float32)
    return _ext.moe_fused_router(scores, bias, scale, topk, stream)


__all__ = [
    "is_native_available",
    "import_error",
    "native_symbols",
    "moe_fused_router",
]
