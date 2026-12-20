# SPDX-License-Identifier: Apache-2.0
"""Ring-buffer row writes must be version-stable across mlx releases.

mlx 0.33.0 tightened __setitem__ broadcast validation: an advanced-index
target like ``ring[idx, :, slots, :]`` reports the advanced dim first
(len(slots), heads, dim), and the scatter no longer accepts an RHS laid
out as (heads, len(slots), dim). The drafter's ring write therefore goes
through a basic-slicing helper whose semantics do not depend on the mlx
version. Regression for the mlx 0.33.0 CI breakage.
"""

import mlx.core as mx


def _expected(bases, lengths, capacity, heads, head_dim, values):
    ring = mx.zeros((len(bases), heads, capacity, head_dim), dtype=mx.int32)
    for idx, (b, n) in enumerate(zip(bases, lengths)):
        for j in range(n):
            slot = (b + j) % capacity
            ring[idx, :, slot, :] = values[idx, :, j, :]
    return ring


def test_write_ring_rows_matches_reference_single_and_wrap():
    from fusion_mlx.speculative.inkling2.block_drafter import _write_ring_rows

    capacity, heads, head_dim = 8, 2, 3
    bases = [0, 6]
    lengths = [4, 5]
    values = mx.arange(2 * heads * 9 * head_dim, dtype=mx.int32).reshape(
        2, heads, 9, head_dim
    )
    ring = mx.zeros((2, heads, capacity, head_dim), dtype=mx.int32)
    _write_ring_rows(ring, [0, 1], values, bases, lengths, capacity)
    expected = _expected(bases, lengths, capacity, heads, head_dim, values)
    assert mx.array_equal(ring, expected)


def test_write_ring_rows_nonzero_base_offset():
    from fusion_mlx.speculative.inkling2.block_drafter import _write_ring_rows

    capacity, heads, head_dim = 8, 1, 2
    ring = mx.zeros((1, heads, capacity, head_dim), dtype=mx.int32)
    values = mx.arange(heads * 3 * head_dim, dtype=mx.int32).reshape(
        1, heads, 3, head_dim
    )
    _write_ring_rows(ring, [0], values, [5], [3], capacity)
    assert mx.array_equal(ring[0, 0, 5, :], values[0, 0, 0, :])
    assert mx.array_equal(ring[0, 0, 6, :], values[0, 0, 1, :])
    assert mx.array_equal(ring[0, 0, 7, :], values[0, 0, 2, :])


def test_write_ring_rows_overwrites_in_token_order():
    from fusion_mlx.speculative.inkling2.block_drafter import _write_ring_rows

    capacity, heads, head_dim = 4, 1, 2
    # Tokens wrap the ring twice: later tokens must win.
    ring = mx.zeros((1, heads, capacity, head_dim), dtype=mx.int32)
    values = mx.arange(heads * 10 * head_dim, dtype=mx.int32).reshape(
        1, heads, 10, head_dim
    )
    _write_ring_rows(ring, [0], values, [0], [10], capacity)
    assert mx.array_equal(ring[0, 0, 0, :], values[0, 0, 8, :])
    assert mx.array_equal(ring[0, 0, 3, :], values[0, 0, 7, :])


def test_write_ring_rows_skips_nonpositive_lengths():
    from fusion_mlx.speculative.inkling2.block_drafter import _write_ring_rows

    ring = mx.zeros((2, 1, 4, 2), dtype=mx.int32)
    values = mx.ones((2, 1, 2, 2), dtype=mx.int32)
    _write_ring_rows(ring, [0, 1], values, [0, 0], [0, 2], 4)
    assert int((ring[0] == 0).sum()) == ring[0].size
    assert mx.array_equal(ring[1, 0, :2, :], mx.ones((2, 2), dtype=mx.int32))
    assert int((ring[1, 0, 2:, :] == 0).sum()) == 4
