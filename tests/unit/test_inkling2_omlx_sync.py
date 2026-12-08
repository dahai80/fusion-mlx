import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

from fusion_mlx.patches.inkling2.omlx_impl import (
    cache as windows,
)
from fusion_mlx.patches.inkling2.omlx_impl import (
    deferred_realign,
    kernels,
    moe_routes,
)


def test_windows_cache_tails_and_realign():
    state = windows.ArraysCache(window=8)
    k0 = mx.arange(2 * 2 * 4 * 4, dtype=mx.bfloat16).reshape(2, 2, 4, 4)
    v0 = k0 + 1.0
    k_out, v_out, lp = windows.append(state, k0, v0)
    assert k_out.shape == (2, 2, 4, 4)
    assert lp is None
    assert windows.tails(state) is None

    # Ragged trim: row 0 drops 1, row 1 drops 3 -> common=1, tails=[0, 2]
    assert windows.trim(state, [1, 3]) is True
    assert windows.tails(state) == [0, 2]

    # Appending 1 token writes each row at its own tail end
    k1 = mx.full((2, 2, 1, 4), 99.0, dtype=mx.bfloat16)
    v1 = mx.full((2, 2, 1, 4), 100.0, dtype=mx.bfloat16)
    k_after, _, _ = windows.append(state, k1, v1)
    assert k_after.shape[2] == 4
    assert windows.tails(state) == [0, 2]

    # Explicit realign clears tails and adds them to left padding
    windows.realign(state)
    assert windows.tails(state) is None
    assert state.cache[windows.PADDING].tolist() == [0, 2]

    # snapshot_state produces contiguous arrays
    snap = state.snapshot_state()
    assert len(snap) == len(state.cache)
    assert snap[windows.KEYS] is not None


def test_deferred_realign_batch_kv_cache():
    deferred_realign.apply_qwen35_deferred_realign_patch()
    kv = BatchKVCache([0, 0])
    k0 = mx.arange(2 * 2 * 4 * 4, dtype=mx.bfloat16).reshape(2, 2, 4, 4)
    v0 = k0 + 2.0
    kv.update_and_fetch(k0, v0)
    assert kv._idx == 4
    assert deferred_realign.tails(kv) is None

    # Record ragged tails [0, 2] and verify update writes in place
    kv.__dict__[deferred_realign.TAIL] = [0, 2]
    kv.offset = kv.offset - mx.array([0, 2], dtype=kv.offset.dtype)
    assert deferred_realign.tails(kv) == [0, 2]

    k1 = mx.full((2, 2, 1, 4), 42.0, dtype=mx.bfloat16)
    v1 = mx.full((2, 2, 1, 4), 43.0, dtype=mx.bfloat16)
    fk, _ = kv.update_and_fetch(k1, v1)
    assert fk.shape[2] == 5
    # Row 0 wrote at col 4, row 1 wrote at col 2
    assert float(fk[0, 0, 4, 0].item()) == 42.0
    assert float(fk[1, 0, 2, 0].item()) == 42.0

    # External extract triggers automatic realign
    row1 = kv.extract(1)
    assert deferred_realign.tails(kv) is None
    assert kv.left_padding.tolist() == [0, 2]
    assert row1 is not None


def test_sort_routes_roundtrip():
    x = mx.arange(6 * 4, dtype=mx.bfloat16).reshape(2, 3, 1, 4)
    inds = mx.array(
        [[[3, 1], [0, 3], [2, 1]], [[1, 0], [3, 2], [0, 2]]], dtype=mx.int32
    )
    x_tok, row_map, sorted_idx, inv = moe_routes.sort_routes(x, inds)
    assert sorted_idx.tolist() == sorted(inds.flatten().tolist())
    gathered = x_tok[row_map]
    unsorted = gathered[inv].reshape(2, 3, 2, 4)
    expected = mx.broadcast_to(x, (2, 3, 2, 4))
    assert mx.allclose(unsorted, expected)


def test_output_gate_matches_reference():
    out = mx.random.normal((2, 4, 16, 8)).astype(mx.bfloat16)
    gate = mx.random.normal((2, 16, 32)).astype(mx.bfloat16)
    ref = kernels.output_gate_reference(out, gate)
    got = kernels.output_gate(out, gate)
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert mx.allclose(got, ref, atol=2e-2, rtol=2e-2)
