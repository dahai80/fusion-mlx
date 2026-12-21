# SPDX-License-Identifier: Apache-2.0
"""Tenant isolation for the radix prefix KV cache (issue #2000).

The trie keys of user-content-derived blocks are salted with the tenant
identity so tenant A can never hit (probe) or evict-pollute tenant B's
cached prefixes. Registered shared prefixes (the static kernel System
Prompt, identical bytes across tenants) stay on plain keys and remain
globally shared.
"""

from __future__ import annotations

from test_radix_prefix_cache import _make_cache


class TestTenantProbeIsolation:
    def test_cross_tenant_replay_is_miss(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13, 14, 15, 16, 17]
        cache.store_cache("req-b1", tokens, cache_data=[], tenant_id="tenant-b")
        bt, remaining = cache.fetch_cache("req-a1", tokens, tenant_id="tenant-a")
        assert bt is None
        assert remaining == tokens
        assert cache.get_stats()["misses"] == 1

    def test_same_tenant_replay_is_hit(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13, 14, 15, 16, 17]
        cache.store_cache("req-b1", tokens, cache_data=[], tenant_id="tenant-b")
        bt, remaining = cache.fetch_cache("req-b2", tokens, tenant_id="tenant-b")
        assert bt is not None
        assert remaining == []
        assert bt.num_tokens == 8

    def test_same_content_different_tenants_do_not_collide(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13, 14, 15, 16, 17]
        cache.store_cache("req-a1", tokens, cache_data=[], tenant_id="tenant-a")
        cache.store_cache("req-b1", tokens, cache_data=[], tenant_id="tenant-b")
        # Both tenants keep their own hit; neither saw the other's store.
        bt_a, _ = cache.fetch_cache("req-a2", tokens, tenant_id="tenant-a")
        bt_b, _ = cache.fetch_cache("req-b2", tokens, tenant_id="tenant-b")
        assert bt_a is not None and bt_b is not None
        assert bt_a.block_ids != bt_b.block_ids

    def test_legacy_calls_without_tenant_keep_global_behavior(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13, 14, 15, 16, 17]
        cache.store_cache("r1", tokens, cache_data=[])
        bt, remaining = cache.fetch_cache("r2", tokens)
        assert bt is not None
        assert remaining == []

    def test_shared_head_diverges_per_tenant(self):
        # Two tenants share the first block's tokens (e.g. an unregistered
        # common opener): without tenant salt this would cross-match. With
        # salt, tenant A's stored divergence must not serve tenant B.
        cache, _ = _make_cache(block_size=4)
        cache.store_cache(
            "req-a1", [1, 2, 3, 4, 5, 6, 7, 8], cache_data=[], tenant_id="tenant-a"
        )
        bt, remaining = cache.fetch_cache(
            "req-b1", [1, 2, 3, 4, 5, 6, 7, 8], tenant_id="tenant-b"
        )
        assert bt is None
        assert remaining == [1, 2, 3, 4, 5, 6, 7, 8]


class TestSharedPrefixRegistry:
    def test_registered_kernel_shared_across_tenants(self):
        cache, _ = _make_cache(block_size=4)
        kernel = [1, 2, 3, 4]
        cache.register_shared_prefix(kernel)
        full_a = kernel + [5, 6, 7, 8]
        full_b = kernel + [9, 10, 11, 12]
        cache.store_cache("req-a1", full_a, cache_data=[], tenant_id="tenant-a")
        cache.store_cache("req-b1", full_b, cache_data=[], tenant_id="tenant-b")
        # Same-tenant refetch hits the whole prompt (kernel + own content).
        bt_a, rem_a = cache.fetch_cache("req-a2", full_a, tenant_id="tenant-a")
        assert bt_a is not None
        assert rem_a == []
        # Tenant B replaying A's full prompt only reaches the shared kernel.
        bt_b, rem_b = cache.fetch_cache("req-b2", full_a, tenant_id="tenant-b")
        assert bt_b is not None
        assert bt_b.num_tokens == 4
        assert rem_b == [5, 6, 7, 8]
        # And the kernel block_ids are the same physical blocks.
        assert bt_a.block_ids[0] == bt_b.block_ids[0]

    def test_kernel_block_not_leaked_into_tenant_content(self):
        # Tenant B cannot reach tenant A's post-kernel content even though
        # both requests start with the registered kernel.
        cache, _ = _make_cache(block_size=4)
        kernel = [1, 2, 3, 4]
        cache.register_shared_prefix(kernel)
        cache.store_cache(
            "req-a1", kernel + [5, 6, 7, 8], cache_data=[], tenant_id="tenant-a"
        )
        bt, remaining = cache.fetch_cache(
            "req-b1", kernel + [5, 6, 7, 8], tenant_id="tenant-b"
        )
        # Kernel block hits (shared), content block misses.
        assert bt is not None
        assert bt.num_tokens == 4
        assert remaining == [5, 6, 7, 8]

    def test_longest_registered_prefix_wins(self):
        cache, _ = _make_cache(block_size=4)
        cache.register_shared_prefix([1, 2, 3, 4])
        cache.register_shared_prefix([1, 2, 3, 4, 5, 6, 7, 8])
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        cache.store_cache("r1", tokens, cache_data=[], tenant_id="t-a")
        # Both prefix blocks shared, salted tail isolated.
        bt, remaining = cache.fetch_cache("r2", tokens, tenant_id="t-b")
        assert bt is not None
        assert bt.num_tokens == 8
        assert remaining == [9, 10, 11, 12]

    def test_registry_no_match_salts_everything(self):
        cache, _ = _make_cache(block_size=4)
        cache.register_shared_prefix([99, 99, 99, 99])
        tokens = [1, 2, 3, 4]
        cache.store_cache("r1", tokens, cache_data=[], tenant_id="t-a")
        bt, _ = cache.fetch_cache("r2", tokens, tenant_id="t-b")
        assert bt is None


class TestPollutionIsolation:
    def test_tenant_a_flood_leaves_tenant_b_hits_intact(self):
        cache, _ = _make_cache(block_size=4, max_blocks=4096)
        b_tokens = [7, 7, 7, 7, 7, 7, 7, 7]
        cache.store_cache("req-b0", b_tokens, cache_data=[], tenant_id="tenant-b")
        for i in range(50):
            t = [i % 251, (i + 1) % 251, (i + 2) % 251, (i + 3) % 251] * 2
            if t == b_tokens:
                continue
            cache.store_cache(f"req-a{i}", t, cache_data=[], tenant_id="tenant-a")
        bt, remaining = cache.fetch_cache("req-b1", b_tokens, tenant_id="tenant-b")
        assert bt is not None
        assert remaining == []


class TestPerTenantQuota:
    def test_quota_evicts_lru_nodes_within_tenant_only(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_TENANT_KV_NODE_QUOTA", "2")
        cache, _ = _make_cache(block_size=4)
        a1 = [1, 2, 3, 4, 5, 6, 7, 8]
        a2 = [11, 12, 13, 14, 15, 16, 17, 18]
        a3 = [21, 22, 23, 24, 25, 26, 27, 28]
        cache.store_cache("a1", a1, cache_data=[], tenant_id="t-a")
        cache.store_cache("a2", a2, cache_data=[], tenant_id="t-a")
        # a1 is oldest -> the third store evicts it inside t-a's namespace.
        cache.store_cache("a3", a3, cache_data=[], tenant_id="t-a")
        bt1, rem1 = cache.fetch_cache("chk1", a1, tenant_id="t-a")
        assert bt1 is None
        assert rem1 == a1
        bt3, _ = cache.fetch_cache("chk3", a3, tenant_id="t-a")
        assert bt3 is not None
        # Tenant B is untouched by A's quota pressure.
        b1 = [31, 32, 33, 34, 35, 36, 37, 38]
        cache.store_cache("b1", b1, cache_data=[], tenant_id="t-b")
        bt_b, _ = cache.fetch_cache("chk-b", b1, tenant_id="t-b")
        assert bt_b is not None

    def test_quota_zero_means_unlimited(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TENANT_KV_NODE_QUOTA", raising=False)
        cache, _ = _make_cache(block_size=4)
        for i in range(10):
            t = [i, i, i, i, i, i, i, i]
            cache.store_cache(f"r{i}", t, cache_data=[], tenant_id="t-a")
        bt, _ = cache.fetch_cache("chk", [5, 5, 5, 5, 5, 5, 5, 5], tenant_id="t-a")
        assert bt is not None

    def test_quota_does_not_evict_shared_kernel(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_TENANT_KV_NODE_QUOTA", "1")
        cache, _ = _make_cache(block_size=4)
        kernel = [1, 2, 3, 4]
        cache.register_shared_prefix(kernel)
        cache.store_cache("a1", kernel + [5, 6, 7, 8], cache_data=[], tenant_id="t-a")
        cache.store_cache(
            "a2", kernel + [9, 10, 11, 12], cache_data=[], tenant_id="t-a"
        )
        # Kernel block survives both stores (never quota-evicted): a replay
        # of the evicted first prompt still reaches the shared kernel.
        bt, rem = cache.fetch_cache("chk", kernel + [5, 6, 7, 8], tenant_id="t-a")
        assert bt is not None
        assert bt.num_tokens == 4
        assert rem == [5, 6, 7, 8]


class TestSupportFlag:
    def test_radix_declares_tenant_support(self):
        cache, _ = _make_cache(block_size=4)
        assert getattr(cache, "supports_tenant_namespace", False) is True

    def test_stats_report_tenant_nodes(self):
        cache, _ = _make_cache(block_size=4)
        cache.store_cache("r1", [1, 2, 3, 4], cache_data=[], tenant_id="t-a")
        stats = cache.get_stats()
        assert stats.get("tenant_nodes", {}).get("t-a") == 1


class TestApiTenantGating:
    def test_tenant_for_request_off_by_default(self):
        from fusion_mlx.api.openai.chat import _tenant_for_request

        class _Req:
            headers = {"x-fusion-tenant": "tenant-a"}

        assert _tenant_for_request(_Req()) is None

    def test_tenant_for_request_reads_header_when_enabled(self, monkeypatch):
        from fusion_mlx.api.openai import chat as chat_mod

        monkeypatch.setenv("FUSION_TENANT_ISOLATION", "true")

        class _Req:
            headers = {"x-fusion-tenant": "tenant-a"}

        assert chat_mod._tenant_for_request(_Req()) == "tenant-a"

    def test_tenant_for_request_blank_header_is_none(self, monkeypatch):
        from fusion_mlx.api.openai import chat as chat_mod

        monkeypatch.setenv("FUSION_TENANT_ISOLATION", "true")

        class _Req:
            headers = {"x-fusion-tenant": "   "}

        assert chat_mod._tenant_for_request(_Req()) is None
