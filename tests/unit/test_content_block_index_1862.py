# 1862: content-addressed position-independent KV block reuse.
import mlx.core as mx
import pytest

from fusion_mlx.cache.content_block_index import ContentBlockIndex, rope_bhsd

BASE = 10000.0
H, D = 4, 32


def _rand_keys(s):
    return mx.random.normal((1, H, s, D)).astype(mx.float32)


def _fast_rope(x, start):
    return mx.fast.rope(x, D, traditional=False, base=BASE, scale=1.0, offset=start)


def test_rope_bhsd_matches_fast_rope():
    x = _rand_keys(3)
    got = rope_bhsd(x, 17, BASE)
    want = _fast_rope(x, 17)
    assert mx.abs(got - want).max().item() < 1e-5


def test_rope_bhsd_roundtrip_inverse():
    x = _rand_keys(5)
    rotated = rope_bhsd(x, 100, BASE)
    raw = rope_bhsd(rotated, 100, BASE, sign=-1.0)
    assert mx.abs(raw - x).max().item() < 1e-5


def test_remap_matches_fresh_rotation():
    # Block written at pos 0, spliced at pos 4096: remapped K must equal
    # what a fresh forward pass at 4096 would have produced.
    x = _rand_keys(8)
    stored = rope_bhsd(x, 0, BASE)
    idx = ContentBlockIndex(max_blocks=8)
    idx.store(list(range(8)), stored, x, H, D, BASE, 1.0, 0)
    block = idx.lookup(list(range(8)), H, D, BASE, 1.0)
    assert block is not None
    keys_at_dst, values = idx.remap(block, 4096)
    want = rope_bhsd(x, 4096, BASE)
    assert mx.abs(keys_at_dst - want).max().item() < 1e-5
    assert values is x


def test_hit_at_same_position_returns_untouched():
    x = _rand_keys(4)
    rotated = rope_bhsd(x, 512, BASE)
    idx = ContentBlockIndex()
    idx.store([7, 8, 9, 10], rotated, x, H, D, BASE, 1.0, 512)
    block = idx.lookup([7, 8, 9, 10], H, D, BASE, 1.0)
    keys, values = idx.remap(block, 512)
    assert keys is rotated
    assert values is x


def test_mid_prefix_edit_hits_after_chained_miss():
    # Agent scenario: system scaffold with a mid-prompt edit; the tail
    # chunk (tokens 12..19) is byte-identical but now sits at a different
    # position. Chained prefix hashes miss; content hash must hit.
    scaffold = list(range(20))
    old_prompt = scaffold
    new_prompt = scaffold[:10] + [99, 98, 97, 96] + scaffold[14:]
    # tail chunk tokens 14..19 identical in both, position differs
    # (14 vs 18) once written relative to a 0-offset block split.
    idx = ContentBlockIndex()
    old_tail_keys = rope_bhsd(_rand_keys(6), 14, BASE)
    old_tail_vals = mx.random.normal((1, H, 6, D)).astype(mx.float32)
    idx.store(scaffold[14:], old_tail_keys, old_tail_vals, H, D, BASE, 1.0, 14)
    hit = idx.lookup(new_prompt[14:], H, D, BASE, 1.0)
    assert hit is not None
    assert hit.src_start_pos == 14
    keys, _ = idx.remap(hit, 18)
    assert keys.shape == (1, H, 6, D)


def test_hash_distinguishes_content_and_geometry():
    a = ContentBlockIndex.block_hash([1, 2, 3], H, D, BASE, 1.0)
    assert a == ContentBlockIndex.block_hash([1, 2, 3], H, D, BASE, 1.0)
    assert a != ContentBlockIndex.block_hash([1, 2, 4], H, D, BASE, 1.0)
    assert a != ContentBlockIndex.block_hash([1, 2, 3], H * 2, D, BASE, 1.0)
    assert a != ContentBlockIndex.block_hash([1, 2, 3], H, D, 500000.0, 1.0)


def test_lru_eviction():
    idx = ContentBlockIndex(max_blocks=2)
    for i in range(4):
        k = _rand_keys(2)
        idx.store([i, i + 100], rope_bhsd(k, i, BASE), k, H, D, BASE, 1.0, i)
    assert idx.lookup([0, 100], H, D, BASE, 1.0) is None
    assert idx.lookup([3, 103], H, D, BASE, 1.0) is not None


def test_miss_returns_none():
    idx = ContentBlockIndex()
    assert idx.lookup([5, 6], H, D, BASE, 1.0) is None


def test_rope_scale_respected_in_remap():
    x = _rand_keys(4)
    scale = 4.0
    # stored via manual rope WITH scale at pos 0; remap to 8 must equal
    # manual rope with scale at 8 (fast.rope cross-check too).
    stored = rope_bhsd(x, 0, BASE, scale=scale)
    idx = ContentBlockIndex()
    idx.store([1, 2, 3, 4], stored, x, H, D, BASE, scale, 0)
    block = idx.lookup([1, 2, 3, 4], H, D, BASE, scale)
    keys, _ = idx.remap(block, 8)
    want = rope_bhsd(x, 8, BASE, scale=scale)
    assert mx.abs(keys - want).max().item() < 1e-5
    want_fast = mx.fast.rope(x, D, traditional=False, base=BASE, scale=scale, offset=8)
    assert mx.abs(keys - want_fast).max().item() < 1e-5


@pytest.mark.parametrize("start", [0, 1, 4096, 131072])
def test_roundtrip_various_positions(start):
    x = _rand_keys(3)
    rotated = rope_bhsd(x, start, BASE)
    raw = rope_bhsd(rotated, start, BASE, sign=-1.0)
    assert mx.abs(raw - x).max().item() < 1e-5


def test_no_np_dependency_in_module():
    # module must import without numpy in scope of its own imports
    import fusion_mlx.cache.content_block_index as m

    src = open(m.__file__).read()
    assert "numpy" not in src
