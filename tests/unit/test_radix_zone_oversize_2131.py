import sys

sys.path.insert(0, "/tmp/rf-wt")

from fusion_mlx.cache.radix_forest import NamespacedRadixForest


def test_small_prefixes_share_zone_normally():
    forest = NamespacedRadixForest(total_quota_bytes=100, n_zones=1)
    assert forest.admit(b"a", 30)
    assert forest.admit(b"b", 30)
    assert forest.zones[0].used_bytes == 60


def test_oversize_prefix_admitted_by_evicting_whole_zone():
    forest = NamespacedRadixForest(total_quota_bytes=100, n_zones=1)
    forest.admit(b"a", 30)
    forest.admit(b"b", 30)
    evicted = forest.evict_for(b"big", 90)
    assert set(evicted) == {b"a", b"b"}
    assert forest.zones[0].used_bytes == 0
    assert forest.admit(b"big", 90)
    assert forest.zones[0].used_bytes == 90


def test_oversize_prefix_repeated_requests_stay_admitted():
    forest = NamespacedRadixForest(total_quota_bytes=100, n_zones=1)
    for _ in range(3):
        forest.evict_for(b"p" * 4, 90)
        assert forest.admit(b"p" * 4, 90)


def test_normal_overflow_still_evicts_not_spills():
    forest = NamespacedRadixForest(total_quota_bytes=100, n_zones=1)
    forest.admit(b"a", 30)
    forest.admit(b"b", 30)
    evicted = forest.evict_for(b"c", 50)
    assert b"a" in evicted
    assert forest.admit(b"c", 50)
