from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from fusion_mlx.api.openai_models import ChatCompletionRequest
from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager


@pytest.fixture
def hot(monkeypatch):
    monkeypatch.delenv("FUSION_MLX_BRANCH_RETENTION", raising=False)
    manager = PagedSSDCacheManager(hot_cache_only=True, hot_cache_max_bytes=4)
    for key in b"abcd":
        put(manager, bytes([key]))
    yield manager
    manager.close()


def put(hot, key):
    hot._hot_cache_put(key, {"tensors_raw": {"v": (b"x", None, None)}})


def test_removing_head_releases_unusable_tail(hot):
    hot.update_branch(("a",), 1, [b"a", b"b"])
    hot._hot_cache_remove(b"a")
    put(hot, b"e")
    put(hot, b"f")
    assert b"b" not in hot._hot_cache


def test_replacing_block_cannot_expand_protected_byte_budget(hot):
    hot.update_branch(("a",), 1, [b"a", b"b"])
    hot._hot_cache_put(b"a", {"tensors_raw": {"v": (b"xxx", None, None)}})
    assert not hot._branch_protected
    assert hot._hot_cache_total_bytes <= 4


def test_delayed_writer_cannot_resurrect_evicted_end_marker(hot, monkeypatch):
    block = SimpleNamespace(block_hash=b"a", layer_cache_types=["KVCache"])
    paged = SimpleNamespace(
        allocated_blocks={1: block},
        is_current_table=lambda table: True,
        validate_table_block_claim=lambda *args: True,
    )
    monkeypatch.setattr(hot, "get_block_metadata", lambda key: block)
    writer = hot.branch_writer(paged, ("root",), 1)
    hot.update_branch(("root",), 2, [])
    for i in range(64):
        hot.update_branch((i,), 1, [])
    writer(SimpleNamespace(block_ids=[1]), final=True)
    assert not hot._branch_protected
    assert len(hot._branch_leases) == 64


def test_versioned_branch_protects_prefix_not_tail(hot):
    key = ("tenant", "namespace", "adapter", "a")
    hot.update_branch(key, 2, [b"a", b"b", b"c"])
    hot.update_branch(key, 1, [])
    put(hot, b"e")
    assert list(hot._hot_cache) == [b"a", b"b", b"d", b"e"]
    hot.update_branch(key, 3, [])
    hot.update_branch(key, 2, [b"a"])
    put(hot, b"f")
    assert b"a" not in hot._hot_cache
    assert hot._hot_cache_total_bytes == 4


def test_sibling_compaction_expiry_and_rollback(hot, monkeypatch):
    left = ("tenant", "ns", "", "a")
    right = ("tenant", "ns", "", "b")
    hot.update_branch(left, 1, [b"a"])
    hot.update_branch(right, 1, [b"a"])
    hot.update_branch(left, 2, [b"b"])
    put(hot, b"e")
    assert b"a" in hot._hot_cache and b"b" in hot._hot_cache
    monkeypatch.setattr(
        "fusion_mlx.cache.paged_ssd_cache.time",
        SimpleNamespace(monotonic=lambda: float("inf")),
    )
    put(hot, b"f")
    assert b"a" not in hot._hot_cache
    monkeypatch.setenv("FUSION_MLX_BRANCH_RETENTION", "0")
    hot.update_branch(right, 3, [b"b"])
    put(hot, b"g")
    assert b"b" not in hot._hot_cache


def test_newer_branch_displaces_old_when_bytes_do_not_divide(hot, monkeypatch):
    hot._hot_cache_max_bytes = 14

    def store(key):
        hot._hot_cache_put(key, {"tensors_raw": {"v": (b"xxx", None, None)}})

    for key in (b"a", b"b"):
        store(key)
    hot.update_branch(("old",), 1, [b"a", b"b"])
    blocks = {
        k: SimpleNamespace(block_hash=k, layer_cache_types=["KVCache"])
        for k in (b"x", b"y", b"z")
    }
    paged = SimpleNamespace(
        allocated_blocks=blocks,
        is_current_table=lambda t: True,
        validate_table_block_claim=lambda *args: True,
    )
    monkeypatch.setattr(hot, "get_block_metadata", blocks.get)
    writer = hot.branch_writer(paged, ("new",), 1)
    table = SimpleNamespace(block_ids=[])
    for key in blocks:
        store(key)
        table.block_ids.append(key)
        writer(table)
    writer(table, final=True)
    assert hot._branch_protected == {b"x", b"y"}


def test_pressure_shrink_discards_orphan_protection(hot):
    hot.update_branch(("root",), 1, [b"a", b"b"])
    assert hot.shrink_hot_cache_to(3) == 1
    assert not hot._branch_protected


@pytest.mark.parametrize("end", [False, True])
def test_end_without_store_fences_late_worker_and_preserves_other_tenant(hot, end):
    from fusion_mlx.api.openai_models import KVBranchHint
    from tests.unit.test_scheduler_chunked_prefill import _make_request, _make_scheduler

    scheduler = _make_scheduler()
    scheduler.paged_ssd_cache_manager = hot
    req = _make_request()
    req.tenant_id = "one"
    req.kv_branch = KVBranchHint(id="same", version=3, end=end)
    scheduler.running[req.request_id] = req
    key = ("one", req.cache_namespace, req.adapter_cache_identity, "same")
    hot.update_branch(key, 1, [b"a"])
    hot.update_branch(("two", *key[1:]), 1, [b"b"])
    scheduler._cleanup_finished({req.request_id})
    hot.update_branch(key, 2, [b"c"])
    assert hot._branch_protected == {b"b"}


def test_long_store_keeps_head_before_tail_evicts_it():
    import mlx.core as mx

    from tests.unit.test_cache_namespace_production import _kv_cache_data, _make_cache
    from tests.unit.test_scheduler_chunked_prefill import _make_scheduler

    scheduler = _make_scheduler()
    cache = _make_cache()
    block_bytes = 2 * 8 * 4 * 64 * 4
    hot = PagedSSDCacheManager(hot_cache_only=True, hot_cache_max_bytes=4 * block_bytes)
    try:
        cache.set_paged_ssd_cache_manager(hot)
        scheduler.paged_cache_manager = cache.paged_cache
        scheduler.paged_ssd_cache_manager = hot
        scheduler.block_aware_cache = cache
        tokens = list(range(40))
        scheduler._async_store_cache_worker(
            "long",
            tokens,
            _kv_cache_data(mx, 40),
            None,
            None,
            None,
            None,
            None,
            writer=hot.branch_writer(
                cache.paged_cache, (None, "default", "", "long"), 1
            ),
        )
        assert len(hot._branch_protected) == 2
        table, _ = cache.fetch_cache("next", tokens)
        restored = cache.reconstruct_cache(table)
        assert restored and restored[0].offset == table.num_tokens == 8
    finally:
        hot.close()


def test_branch_hint_is_explicit_and_bounded():
    body = dict(model="m", messages=[{"role": "user", "content": "hello"}])
    assert ChatCompletionRequest(**body).kv_branch is None
    for hint in (
        {"id": "a", "version": -1},
        {"id": ""},
        {"id": "x" * 129, "version": 1},
    ):
        with pytest.raises(ValidationError):
            ChatCompletionRequest(**body, kv_branch=hint)
    request = ChatCompletionRequest(**body, kv_branch={"id": "a", "version": 1})
    assert not request.kv_branch.end
