import mlx.core as mx

from fusion_mlx.turboquant_kv import BatchTurboQuantKVCache


def _cache(left_padding=(1, 3, 0), bits=4.0):
    return BatchTurboQuantKVCache(left_padding=list(left_padding), bits=bits)


def _kv(batch, heads, seq, head_dim=16):
    k = mx.random.normal((batch, heads, seq, head_dim))
    v = mx.random.normal((batch, heads, seq, head_dim))
    return k, v


def test_init_builds_offset_mirror():
    cache = _cache()
    assert cache._offset_py == [-1, -3, 0]
    assert [int(x) for x in cache.offset] == [-1, -3, 0]


def test_update_and_fetch_uses_mirror_without_device_sync():
    cache = _cache()
    k, v = _kv(3, 2, 4)
    cache.update_and_fetch(k, v)
    # Mirror advanced by T_new; no .item() round-trip needed to know it.
    assert cache._offset_py == [4 - 1, 4 - 3, 4 - 0]
    # Device offset agrees with the mirror.
    assert [int(x) for x in cache.offset] == cache._offset_py
    # int offset handed to the parent equals max of the mirror.
    assert max(cache._offset_py) == 4


def test_second_update_accumulates_in_mirror():
    cache = _cache()
    k, v = _kv(3, 2, 4)
    cache.update_and_fetch(k, v)
    k2, v2 = _kv(3, 2, 1)
    cache.update_and_fetch(k2, v2)
    assert cache._offset_py == [5 - 1, 5 - 3, 5 - 0]
    assert [int(x) for x in cache.offset] == cache._offset_py


def test_make_mask_uses_mirror_max_as_physical_offset():
    cache = _cache()
    k, v = _kv(3, 2, 4)
    cache.update_and_fetch(k, v)
    mask = cache.make_mask(N=1)
    # phys = max(offset_py) = 4 -> causal mask over 5 columns.
    assert mask.shape[-2:] == (1, 5)


def test_filter_slices_mirror():
    cache = _cache()
    k, v = _kv(3, 2, 4)
    cache.update_and_fetch(k, v)
    cache.filter([0, 2])
    assert cache._offset_py == [4 - 1, 4 - 0]
    assert [int(x) for x in cache.offset] == cache._offset_py


def test_prepare_left_padding_updates_mirror():
    cache = _cache()
    cache.prepare(left_padding=[2, 0, 1])
    assert cache._offset_py == [-3, -3, -1]
    assert [int(x) for x in cache.offset] == cache._offset_py


def test_mirror_self_heals_after_external_drift():
    cache = _cache()
    k, v = _kv(3, 2, 4)
    cache.update_and_fetch(k, v)
    # Simulate external drift: mirror length no longer matches the device
    # offset (external assignment / state restore). _offset_max_py resyncs.
    cache._offset_py = [0, 0]
    assert cache._offset_max_py() == 4
    assert cache._offset_py == [4 - 1, 4 - 3, 4 - 0]


def test_extract_uses_mirror_for_request_offset():
    cache = _cache()
    k, v = _kv(3, 2, 4)
    cache.update_and_fetch(k, v)
    single = cache.extract(0)
    # Extract copies offset[idx] (= mirror[0] = 4 - 1) as the total.
    assert single.offset == 3
