"""Namespaced radix forest + hot multi-LoRA registry tests (item 10)."""

import pytest

from fusion_mlx.adapter.multi_lora import AdapterState, LoRAEntry, MultiLoRARegistry
from fusion_mlx.cache.radix_forest import (
    NamespacedRadixForest,
    RadixZone,
    zone_for_prefix,
)


def test_zone_assignment_deterministic():
    z1 = zone_for_prefix(b"hello world", n_zones=4)
    z2 = zone_for_prefix(b"hello world", n_zones=4)
    assert z1 == z2
    assert 0 <= z1 < 4


def test_zone_admit_release():
    z = RadixZone(0, quota_bytes=1000)
    assert z.admit(500) is True
    assert z.admit(600) is False
    z.release(200)
    assert z.admit(600) is True
    assert z.utilization == pytest.approx(0.9)


def test_forest_partition():
    forest = NamespacedRadixForest(total_quota_bytes=4000, n_zones=4)
    z = forest.zone_for(b"prefix-a")
    assert forest.admit(b"prefix-a", 500) is True
    assert forest.admit(b"prefix-a", 600) is False
    forest.release(b"prefix-a", 200)
    assert forest.admit(b"prefix-a", 600) is True


def test_forest_stats():
    forest = NamespacedRadixForest(total_quota_bytes=4000, n_zones=4)
    forest.admit(b"prefix-a", 500)
    s = forest.stats()
    assert s["n_zones"] == 4
    assert len(s["zones"]) == 4
    assert any(z["used_bytes"] == 500 for z in s["zones"])


def test_lora_registry_lifecycle(tmp_path):
    path = str(tmp_path / "lora.jsonl")
    reg = MultiLoRARegistry(path)
    e = reg.register("adapter-1", "/path/to/adapter", "base-model")
    assert e.state == AdapterState.REGISTERED
    reg.activate("adapter-1", 0.10)
    assert reg.get("adapter-1").state == AdapterState.ACTIVE
    assert reg.get("adapter-1").traffic_share == 0.10
    reg.retire("adapter-1")
    assert reg.get("adapter-1").state == AdapterState.RETIRED
    reloaded = MultiLoRARegistry(path)
    assert reloaded.get("adapter-1").state == AdapterState.RETIRED


def test_lora_registry_duplicate_raises(tmp_path):
    reg = MultiLoRARegistry(str(tmp_path / "lora.jsonl"))
    reg.register("a1", "/p", "m")
    with pytest.raises(ValueError):
        reg.register("a1", "/p2", "m")


def test_lora_active_for_model(tmp_path):
    reg = MultiLoRARegistry(str(tmp_path / "lora.jsonl"))
    reg.register("a1", "/p1", "m1")
    reg.register("a2", "/p2", "m1")
    reg.register("a3", "/p3", "m2")
    reg.activate("a1", 0.1)
    reg.activate("a2", 0.2)
    reg.retire("a1")
    active = reg.active_for_model("m1")
    assert len(active) == 1
    assert active[0].adapter_id == "a2"


def test_lora_entry_roundtrip():
    e = LoRAEntry("a1", "/p", "m", traffic_share=0.1, state=AdapterState.ACTIVE)
    d = e.to_dict()
    e2 = LoRAEntry.from_dict(d)
    assert e2.adapter_id == "a1"
    assert e2.traffic_share == 0.1
    assert e2.state == AdapterState.ACTIVE
