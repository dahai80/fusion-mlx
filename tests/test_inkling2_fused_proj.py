import mlx.core as mx
import pytest

from fusion_mlx.patches.inkling2 import compiled_verify as cv


class _FakeQLinear:
    def __init__(self, out_dim, in_dim, seed, group_size=64, bits=4):
        mx.random.seed(seed)
        w = (mx.random.normal((out_dim, in_dim)) * (1.0 / (in_dim**0.5))).astype(
            mx.bfloat16
        )
        self.weight, self.scales, self.biases = mx.quantize(w, group_size, bits)
        self.group_size = group_size
        self.bits = bits

    def __call__(self, x):
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


def _fused_out(fused, projs, x):
    fw, fs, fb, cuts, fgs, fbits = fused
    out = mx.quantized_matmul(x, fw, fs, fb, transpose=True, group_size=fgs, bits=fbits)
    return mx.split(out, cuts, axis=-1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_fused_matches_separate(dtype, monkeypatch):
    monkeypatch.setenv("FUSION_INKLING2_FUSED_PROJ", "1")
    if mx.default_device() != mx.gpu:
        pytest.skip("quantized matmul requires GPU")
    in_dim = 256
    dims = (128, 128, 8, 96)
    projs = [_FakeQLinear(d, in_dim, seed=10 + i) for i, d in enumerate(dims)]
    x = mx.random.normal((1, 2, in_dim)).astype(dtype)
    mx.eval(x)

    fused = cv._fuse_projs(projs)
    assert fused is not None
    parts = _fused_out(fused, projs, x)
    separate = [p(x) for p in projs]
    mx.eval(*parts, *separate)

    assert parts[-1].shape[-1] == dims[-1]
    for a, b in zip(parts, separate):
        diff = mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max()
        assert float(diff) == 0.0


def test_fuse_rejects_mismatched_group_size():
    a = _FakeQLinear(64, 256, seed=1, group_size=64)
    b = _FakeQLinear(32, 256, seed=2, group_size=32)
    assert cv._fuse_projs([a, b]) is None


def test_fuse_disabled_without_env(monkeypatch):
    monkeypatch.delenv("FUSION_INKLING2_FUSED_PROJ", raising=False)
    a = _FakeQLinear(64, 256, seed=1)
    b = _FakeQLinear(32, 256, seed=2)
    assert cv._fuse_projs([a, b]) is None
