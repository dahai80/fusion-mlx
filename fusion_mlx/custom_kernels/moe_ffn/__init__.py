"""Native per-expert fused MoE FFN kernels (affine W4, masked style)."""

import logging
import os

import mlx.core as mx

logger = logging.getLogger(__name__)

_SORT_ENV = "FUSION_MOE_FFN_SORT"
# Sorted-panel kernels are env-forced only. FALSIFIED as a default on M5 Max
# (interleaved paired protocol, 20 rounds, op-level): s4 loses to unsorted at
# rows>=768 in 0/20 rounds (+13% to +27%); s2 wins only at rows=512 (-8%,
# 19/20). The sort + inverse-permute + panel-overhead never pays for itself
# here; earlier sequential-run "wins" were thermal-ordering artifacts (all
# arms slowed ~3x together, per-arm ordering flipped between runs). Set
# FUSION_MOE_FFN_SORT=1|4 to force s2/s4 on devices where weight-traffic
# amortization may behave differently (e.g. lower-memory-bound machines).
_SORT_MIN_ROWS = 1 << 30

try:
    from . import _ext
except Exception as exc:  # pragma: no cover - depends on local native build
    _ext = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

NATIVE_SYMBOLS = (
    "moe_ffn_gate_up",
    "moe_ffn_down",
    "moe_ffn_gate_up_s2",
    "moe_ffn_down_s2",
    "moe_ffn_gate_up_s4",
)


def is_native_available() -> bool:
    return _ext is not None


def import_error() -> Exception | None:
    return _IMPORT_ERROR


def native_symbols() -> tuple[str, ...]:
    if _ext is None:
        return ()
    return tuple(name for name in NATIVE_SYMBOLS if hasattr(_ext, name))


def _scalar(v: int) -> mx.array:
    return mx.array([v], dtype=mx.int32)


def _bias(proj):
    b = getattr(proj, "biases", None)
    if b is None:
        b = mx.zeros(proj.scales.shape, dtype=proj.scales.dtype)
    return b


def moe_ffn_repack(switch_mlp):
    """Repack a quantized SwitchGLU (affine, bits=4, group_size=64) into the
    transposed layout the kernels use: weight [E, IN/8, OUT] uint32 and
    scales/biases [E, IN/64, OUT], so adjacent output columns read adjacent
    addresses. One-time cost per layer; do this at model load."""
    gate = switch_mlp.gate_proj
    up = switch_mlp.up_proj
    down = switch_mlp.down_proj

    def t(a):
        # mx.contiguous is required: a bare transposed view is not safe to
        # hand to the kernels, which index a row-contiguous buffer.
        return mx.contiguous(mx.transpose(a, (0, 2, 1)))

    return {
        "gate_w": t(gate.weight),
        "gate_s": t(gate.scales),
        "gate_b": t(_bias(gate)),
        "up_w": t(up.weight),
        "up_s": t(up.scales),
        "up_b": t(_bias(up)),
        "down_w": t(down.weight),
        "down_s": t(down.scales),
        "down_b": t(_bias(down)),
    }


def _sort_mode() -> str:
    raw = os.environ.get(_SORT_ENV, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes"):
        return "s2"
    if raw == "4":
        return "s4"
    return "auto"


def moe_ffn_affine(x, packed, inds, stream=None):
    """Full routed FFN over the repacked switch weights: silu(x@Wg^T)*(x@Wu^T)
    then @Wd^T for each (token, expert) pair in inds [..., topk]. `packed` is
    the dict returned by moe_ffn_repack. x may be (tokens, k_in) or
    (..., 1, k_in) as the model passes it; the output matches the stock
    SwitchGLU contract: shape = inds.shape + (k_out,), dtype = x.dtype."""
    if _ext is None:
        raise ImportError(f"native MoE FFN kernels unavailable: {_IMPORT_ERROR}")
    k_in = packed["gate_w"].shape[1] * 8
    m = x.size // x.shape[-1]
    topk = inds.shape[-1]
    flat_inds = mx.reshape(inds.astype(mx.int32), (m * topk,))
    inter = packed["gate_w"].shape[2]
    k_out = packed["down_w"].shape[2]
    if x.ndim != 2:
        # The kernels index a row-contiguous (tokens, k_in) buffer; a
        # row-contiguous (..., 1, k_in) array has exactly that layout.
        x = mx.reshape(x, (m, x.shape[-1]))
    rows = m * topk
    mode = _sort_mode()
    use_s4 = mode == "s4" or (
        mode == "auto"
        and rows >= _SORT_MIN_ROWS
        and hasattr(_ext, "moe_ffn_gate_up_s4")
    )
    use_sort = mode in ("s2", "s4") or (mode == "auto" and rows >= _SORT_MIN_ROWS)
    if use_sort and hasattr(_ext, "moe_ffn_gate_up_s2"):
        # Sorted-panel path: group same-expert rows so each weight word is
        # amortized over the panel rows (weight DRAM traffic dominates large
        # batches). Output is un-permuted back to the caller's row order.
        order = mx.argsort(flat_inds).astype(mx.int32)
        sorted_inds = flat_inds[order]
        if use_s4 and rows % 4 == 0:
            hidden = _ext.moe_ffn_gate_up_s4(
                x,
                packed["gate_w"],
                packed["gate_s"],
                packed["gate_b"],
                packed["up_w"],
                packed["up_s"],
                packed["up_b"],
                sorted_inds,
                order,
                _scalar(topk),
                _scalar(k_in),
                _scalar(inter),
                stream,
            )
        else:
            hidden = _ext.moe_ffn_gate_up_s2(
                x,
                packed["gate_w"],
                packed["gate_s"],
                packed["gate_b"],
                packed["up_w"],
                packed["up_s"],
                packed["up_b"],
                sorted_inds,
                order,
                _scalar(topk),
                _scalar(k_in),
                _scalar(inter),
                stream,
            )
        out = _ext.moe_ffn_down_s2(
            hidden[0],
            packed["down_w"],
            packed["down_s"],
            packed["down_b"],
            sorted_inds,
            _scalar(inter),
            _scalar(k_out),
            stream,
        )
        inv = mx.argsort(order).astype(mx.int32)
        unsorted_out = mx.take(out[0], inv, axis=0)
        return mx.reshape(unsorted_out, (*inds.shape, k_out)).astype(x.dtype)
    hidden = _ext.moe_ffn_gate_up(
        x,
        packed["gate_w"],
        packed["gate_s"],
        packed["gate_b"],
        packed["up_w"],
        packed["up_s"],
        packed["up_b"],
        flat_inds,
        _scalar(topk),
        _scalar(k_in),
        _scalar(inter),
        stream,
    )
    out = _ext.moe_ffn_down(
        hidden[0],
        packed["down_w"],
        packed["down_s"],
        packed["down_b"],
        flat_inds,
        _scalar(topk),
        _scalar(inter),
        _scalar(k_out),
        stream,
    )
    # Match the stock SwitchGLU contract: output shape = inds.shape + (k_out,)
    # (the model reduces the topk axis with router weights) and output dtype
    # == input dtype. The kernels accumulate in fp32; returning fp32 would
    # silently upcast the residual stream and break downstream dtype-sensitive
    # kernels (e.g. the fused MoE router expects scores/bias in one dtype).
    return mx.reshape(out[0], (*inds.shape, k_out)).astype(x.dtype)


__all__ = [
    "is_native_available",
    "import_error",
    "native_symbols",
    "moe_ffn_repack",
    "moe_ffn_affine",
]
