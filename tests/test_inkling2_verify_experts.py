import math

import mlx.core as mx
import pytest

# The kernel lives inside the vendored model package; importing it requires
# the mlx_lm.models.inkling2 shim registration to run first.
from fusion_mlx.patches.inkling2 import apply_inkling2_patch

apply_inkling2_patch()

from fusion_mlx.patches.inkling2.inkling2 import verify_experts as ve


def _nvfp4_proj(num_experts, out_dim, in_dim, seed):
    mx.random.seed(seed)
    w = mx.random.uniform(
        low=-1.0 / math.sqrt(in_dim),
        high=1.0 / math.sqrt(in_dim),
        shape=(num_experts, out_dim, in_dim),
    )
    gs = mx.max(mx.abs(w), axis=(-2, -1)).astype(mx.float32)
    qs = [
        mx.quantize(w[e], 16, 4, mode="nvfp4", global_scale=gs[e])
        for e in range(num_experts)
    ]
    return (
        mx.stack([q for q, _ in qs]),
        mx.stack([s for _, s in qs]),
        gs,
    )


class _FakeProj:
    # Mirrors the QuantizedSwitchLinear surface the kernel reads.
    def __init__(self, num_experts, out_dim, in_dim, seed):
        self.mode = "nvfp4"
        self.weight, self.scales, self.global_scale = _nvfp4_proj(
            num_experts, out_dim, in_dim, seed
        )
        self.group_size = 16
        self.bits = 4

    def get(self, name):
        return getattr(self, name, None)

    def __call__(self, x, indices, sorted_indices=False):
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            global_scale=self.global_scale,
            sorted_indices=sorted_indices,
        )


def _stock_per_pair(proj, x, indices):
    # One gather_qmm per (row, expert) pair, the arithmetic a plain decode
    # row runs through QuantizedSwitchLinear with top_k slicing.
    rows, top_k = indices.shape
    out = []
    for r in range(rows):
        for k in range(top_k):
            e = int(indices[r, k])
            o = proj(x[r : r + 1], mx.array([e]))
            out.append(o.reshape(-1))
    return mx.stack(out)


def test_pair_order_is_stable_rank():
    pairs = mx.array([3, 1, 3, 0])
    order = ve.pair_order(pairs)
    got = pairs[order]
    expected = mx.array([0, 1, 3, 3])
    assert mx.array_equal(got, expected).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_gather_matches_stock_per_pair(dtype):
    if mx.default_device() != mx.gpu:
        pytest.skip("Metal kernel requires GPU")
    proj = _FakeProj(num_experts=8, out_dim=16, in_dim=1024, seed=7)
    rows, top_k = 4, 2
    x = (mx.random.normal((rows, proj.weight.shape[-1] * 8)) * 0.1).astype(dtype)
    indices = mx.array([[0, 3], [3, 0], [5, 1], [1, 5]])
    mx.eval(x, indices)

    stock = _stock_per_pair(proj, x, indices)
    mx.eval(stock)

    pairs = indices.reshape(-1)
    order = ve.pair_order(pairs)
    fused = ve.gather(proj, x, pairs, top_k, order)
    mx.eval(fused)

    assert stock.shape == fused.shape
    diff = mx.abs(stock.astype(mx.float32) - fused.astype(mx.float32)).max()
    assert float(diff) == 0.0


def test_supported_rejects_non_nvfp4():
    class P:
        mode = "affine"

    assert ve.supported(P(), mx.bfloat16) is False
