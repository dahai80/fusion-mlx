import mlx.core as mx

from fusion_mlx.cache.validate import validate_restored_cache


class KVCache:
    def __init__(self, offset, kshape=None, keys=None):
        self.offset = offset
        self.keys = mx.zeros(kshape) if keys is None and kshape else keys
        self.values = self.keys


class FakeList:
    def __init__(self, *caches):
        self.caches = caches


def test_healthy_plain_kvcache_passes():
    cache = [KVCache(1024, (1, 8, 1024, 128))]
    assert validate_restored_cache(cache, 1024) == []


def test_healthy_cache_list_passes():
    cache = [
        KVCache(1024, (1, 8, 1024, 128)),
        FakeList(KVCache(1024, (1, 2, 1024, 256)), KVCache(10, (1, 2, 10, 256))),
    ]
    assert validate_restored_cache(cache, 1024) == []


def test_offset_beyond_buffer_fails():
    cache = [KVCache(1100, (1, 8, 1024, 128))]
    problems = validate_restored_cache(cache, 1024)
    assert problems and "buffer" in problems[0]


def test_keys_none_with_offset_fails():
    cache = [KVCache(1024, keys=None)]
    problems = validate_restored_cache(cache, 1024)
    assert problems and "keys=None" in problems[0]


def test_truncated_primary_kv_fails():
    cache = [KVCache(64, (1, 8, 64, 128))]
    problems = validate_restored_cache(cache, 1024)
    assert problems and "expected" in problems[0]


def test_non_kvcache_types_only_corruption_checked():
    class Pooled:
        def __init__(self):
            self.offset = 10
            self.keys = mx.zeros((1, 2, 10, 256))
            self.values = self.keys

    cache = [FakeList(KVCache(1024, (1, 2, 1024, 256)), Pooled())]
    assert validate_restored_cache(cache, 1024) == []


def test_non_int_offset_ignored():
    class Weird:
        offset = "bogus"
        keys = None
        values = None

    assert validate_restored_cache([Weird()], 1024) == []


def test_unknown_expected_tokens_skips_strict_check():
    # expected_tokens < 0 means the caller cannot pin the token count
    # (_validate_cache without a request context): structural corruption
    # still rejects, the strict offset==expected check must not fire.
    cache = [KVCache(1024, (1, 8, 1024, 128))]
    assert validate_restored_cache(cache, -1) == []
    bad = [KVCache(1100, (1, 8, 1024, 128))]
    assert validate_restored_cache(bad, -1)
