import importlib
import logging
import os
import threading
import types

import pytest

logger = logging.getLogger(__name__)


def _release_real_model_pool(pool, cache_groups):
    from fusion_mlx.custom_kernels import fusion_paged_kv as registry

    for layer in cache_groups:
        for cache in layer:
            cache.free_all()
        registry.release_pool_request(pool, layer[0].request_id)
    for _ in range(2):
        registry.sweep_registry({"retired"}, pool=pool)
    for layer in cache_groups:
        assert all(cache.block_table == [] for cache in layer)


def _make_pool(num_blocks=8, block_size=4, n_kv_heads=2, head_dim=4, cow=False):
    from fusion_mlx.custom_kernels.paged_kv_pool import FusionPagedKVPool

    pool = FusionPagedKVPool(
        block_size=block_size,
        num_blocks=num_blocks,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
    )
    # Non-CoW pools keep KV in the per-cache flat buffer and never allocate
    # pool blocks (paged_kv_pool update_and_fetch fast path) — tests that
    # assert block accounting must opt in to CoW.
    pool._cow_enabled = cow
    return pool


def _make_cache(pool, request_id):
    from fusion_mlx.custom_kernels.paged_kv_pool import FusionPagedRequestCache

    return FusionPagedRequestCache(pool, request_id)


def _fill_cache(cache, length):
    import mlx.core as mx

    keys = mx.zeros((1, cache._n_kv_heads, length, cache._k_head_dim), dtype=mx.float32)
    values = mx.zeros(
        (1, cache._n_kv_heads, length, cache._v_head_dim), dtype=mx.float32
    )
    cache.update_and_fetch(keys, values)
    mx.eval(cache.state)


def test_free_paged_pool_cache_restores_available():
    import mlx.core as mx

    from fusion_mlx.scheduler.sched_response import _free_paged_pool_cache

    pool = _make_pool(num_blocks=8, block_size=4, n_kv_heads=2, head_dim=4, cow=True)
    initial = pool.available()

    c1 = _make_cache(pool, "pool_0")
    c2 = _make_cache(pool, "pool_1")
    _fill_cache(c1, 6)
    _fill_cache(c2, 3)
    assert pool.available() < initial, "blocks should be allocated"

    request = types.SimpleNamespace(
        request_id="sched-req-uuid-1",
        prompt_cache=[c1, c2],
    )

    freed = _free_paged_pool_cache(None, request)
    assert freed > 0, "helper should report freed blocks"
    assert pool.available() == initial, "pool must be fully restored after free"
    mx.clear_cache()


def test_free_paged_pool_cache_empty_request():
    from fusion_mlx.scheduler.sched_response import _free_paged_pool_cache

    # #955 fallback reads self.model — the helper is a scheduler method and
    # callers pass a scheduler; None was never a valid self.
    sched = types.SimpleNamespace(model=None)
    request = types.SimpleNamespace(request_id="x", prompt_cache=None)
    freed = _free_paged_pool_cache(sched, request)
    assert freed == 0

    request2 = types.SimpleNamespace(request_id="y", prompt_cache=[])
    freed2 = _free_paged_pool_cache(sched, request2)
    assert freed2 == 0


def test_free_paged_pool_cache_mixed_caches():
    import mlx.core as mx

    from fusion_mlx.scheduler.sched_response import _free_paged_pool_cache

    pool = _make_pool(num_blocks=8, block_size=4, n_kv_heads=2, head_dim=4, cow=True)
    initial = pool.available()

    c1 = _make_cache(pool, "pool_0")
    _fill_cache(c1, 5)
    other = types.SimpleNamespace(request_id="non-pool")

    request = types.SimpleNamespace(
        request_id="sched-req-uuid-2",
        prompt_cache=[other, c1, "string-ignored"],
    )
    freed = _free_paged_pool_cache(None, request)
    assert freed > 0
    assert pool.available() == initial
    mx.clear_cache()


def test_merge_batched_caches_shape_and_padding():
    import mlx.core as mx

    from fusion_mlx.custom_kernels.paged_kv_pool import (
        FusionPagedRequestCache,
        MergedPagedCacheView,
    )

    pool = _make_pool(num_blocks=16, block_size=4, n_kv_heads=2, head_dim=4)
    c0 = _make_cache(pool, "pool_0")
    c1 = _make_cache(pool, "pool_1")
    _fill_cache(c0, 6)
    _fill_cache(c1, 3)

    # merge() returns a writable MergedPagedCacheView over the constituents,
    # not a materialized _is_merged snapshot (the snapshot path crashed on
    # the first generation append — see merge() docstring).
    merged = FusionPagedRequestCache.merge([c0, c1])
    assert isinstance(merged, MergedPagedCacheView)
    assert merged.constituents == [c0, c1]
    assert merged.offset == 6, "merged offset must equal max length"
    mk, mv = merged.state
    assert mk.shape == (2, 2, 6, 4), f"unexpected merged keys shape {mk.shape}"
    assert mv.shape == (2, 2, 6, 4), f"unexpected merged values shape {mv.shape}"
    # Row 1 is c1 (3 tokens) left-aligned then zero-padded to 6.
    # mx.count_nonzero does not exist in mlx 0.31.2 (the lock pin); a
    # boolean sum is the same count and works on every mlx version (#2031).
    assert (
        int((mk[1, :, 3:, :] != 0).sum().item()) == 0
    ), "row 1 must be zero-padded past offset 3"
    # Batched append exercises left-padding bookkeeping: offsets [6, 3]
    # align to write position 6 → padding [0, 3].
    step_k = mx.zeros((2, 2, 1, 4), dtype=mx.float32)
    step_v = mx.zeros((2, 2, 1, 4), dtype=mx.float32)
    rk, rv = merged.update_and_fetch(step_k, step_v)
    assert rk.shape == (2, 2, 7, 4), f"unexpected post-append shape {rk.shape}"
    assert merged.offset == 7
    assert merged._left_padding.tolist() == [
        0,
        3,
    ], f"padding={merged._left_padding.tolist()}"
    mx.eval(rk, rv)
    mx.clear_cache()


def test_merge_then_free_restores_pool():
    import mlx.core as mx

    from fusion_mlx.custom_kernels.paged_kv_pool import FusionPagedRequestCache

    pool = _make_pool(num_blocks=16, block_size=4, n_kv_heads=2, head_dim=4, cow=True)
    initial = pool.available()

    c0 = _make_cache(pool, "pool_0")
    c1 = _make_cache(pool, "pool_1")
    _fill_cache(c0, 6)
    _fill_cache(c1, 3)

    merged = FusionPagedRequestCache.merge([c0, c1])
    mx.eval(merged.state)

    freed0 = c0.free_all()
    freed1 = c1.free_all()
    assert (freed0 + freed1) > 0
    freed_merged = merged.free_all()
    assert freed_merged == 0, "merged cache holds no un-freed pool blocks"
    assert pool.available() == initial, "pool must be restored after merge+free"
    mx.clear_cache()


pytestmark_real = pytest.mark.skipif(
    os.environ.get("FUSION_PAGED_KV_REAL_MODEL") != "on",
    reason="set FUSION_PAGED_KV_REAL_MODEL=on to run real-model paged-KV tests",
)


@pytestmark_real
def test_phase4_batched_real_model_no_leak():
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import batch_generate

    from fusion_mlx.custom_kernels.fusion_paged_kv import install_paged_kv
    from fusion_mlx.custom_kernels.paged_kv_cow import CoWPagedRequestCache
    from fusion_mlx.fusion_takeover.config import FusionConfig
    from fusion_mlx.fusion_takeover.patcher import FusionModulePatcher

    model_path = os.environ.get(
        "FUSION_PAGED_KV_MODEL", "mlx-community/Qwen3-0.6B-4bit"
    )
    prompts = [
        os.environ.get("FUSION_PAGED_KV_PROMPT_A", "The quick brown fox"),
        os.environ.get("FUSION_PAGED_KV_PROMPT_B", "Once upon a time"),
    ]
    max_tokens = int(os.environ.get("FUSION_PAGED_KV_MAX_TOKENS", "20"))

    os.environ.pop("FUSION_PAGED_FUSED_KERNEL", None)
    baseline_model, baseline_tokenizer = mlx_lm.load(model_path)
    single_streams = []
    for prompt in prompts:
        baseline = batch_generate(
            baseline_model,
            baseline_tokenizer,
            [baseline_tokenizer.encode(prompt)],
            max_tokens=max_tokens,
            return_token_ids=True,
        )
        single_streams.append(baseline.token_ids[0])
        logger.info(
            "single stream prompt=%s tokens=%s", prompt, baseline.token_ids[0][:10]
        )
    del baseline_model
    del baseline_tokenizer
    mx.clear_cache()

    model, tokenizer = mlx_lm.load(model_path)
    cfg = FusionConfig(
        enabled=True,
        paged_kv_enabled=True,
        pool_enabled=True,
        pool_num_blocks=256,
        fused_decode_enabled=False,
    )
    FusionModulePatcher.patch_model(model, cfg)
    install_paged_kv(model, cfg)
    pool = getattr(model, "_fusion_paged_pool", None)
    assert pool is not None, "pool not installed on model"
    initial_available = pool.available()

    caches = [model.make_cache(), model.make_cache()]
    assert all(
        isinstance(cache, CoWPagedRequestCache) for layer in caches for cache in layer
    ), "real-model test must exercise CoW pool slabs, not stock caches"
    logger.info(
        "real-model B>1 start model=%s prompts=%s max_tokens=%d",
        model_path,
        prompts,
        max_tokens,
    )
    batched = batch_generate(
        model,
        tokenizer,
        [tokenizer.encode(prompt) for prompt in prompts],
        prompt_caches=caches,
        max_tokens=max_tokens,
        return_token_ids=True,
        return_prompt_caches=True,
        prefill_batch_size=2,
        completion_batch_size=2,
    )
    batched_streams = batched.token_ids
    returned_caches = batched.caches
    assert returned_caches is not None
    assert batched_streams is not None
    assert all(len(tokens) == max_tokens for tokens in batched_streams)
    assert all(
        cache.block_table for layer in returned_caches for cache in layer
    ), "CoW pool was never exercised: returned generation caches have no slabs"
    assert pool.available() < initial_available, "CoW pool allocated no slabs"
    logger.info(
        "real-model B>1 generated tokens=%s pool_stats=%s",
        [tokens[:10] for tokens in batched_streams],
        pool.stats(),
    )

    assert batched_streams[0] == single_streams[0], (
        f"prompt A token streams differ: "
        f"single={single_streams[0][:10]} batched={batched_streams[0][:10]}"
    )
    assert batched_streams[1] == single_streams[1], (
        f"prompt B token streams differ: "
        f"single={single_streams[1][:10]} batched={batched_streams[1][:10]}"
    )

    _release_real_model_pool(pool, caches + returned_caches)
    assert (
        pool.available() == initial_available
    ), f"pool leak: before={initial_available} after={pool.available()}"
    mx.clear_cache()


@pytestmark_real
def test_phase4_real_model_prefix_donation_after_donor_completion():
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import batch_generate

    from fusion_mlx.custom_kernels.fusion_paged_kv import (
        install_paged_kv,
        register_donor_prefix,
        release_pool_request,
        try_donate_prefix,
    )
    from fusion_mlx.fusion_takeover.config import FusionConfig
    from fusion_mlx.fusion_takeover.patcher import FusionModulePatcher

    model, tokenizer = mlx_lm.load(
        os.environ.get("FUSION_PAGED_KV_MODEL", "mlx-community/Qwen3-0.6B-4bit")
    )
    cfg = FusionConfig(
        enabled=True,
        paged_kv_enabled=True,
        pool_enabled=True,
        pool_num_blocks=256,
        fused_decode_enabled=False,
    )
    FusionModulePatcher.patch_model(model, cfg)
    install_paged_kv(model, cfg)
    pool = model._fusion_paged_pool
    prefix = (
        "In a quiet coastal town a curious young engineer found a brass "
        "compass hidden beneath a stack of maps. "
    )
    prompts = [prefix + "She opened the lid.", prefix + "She called a friend."]
    token_prompts = [tokenizer.encode(prompt) for prompt in prompts]
    assert len(token_prompts[0][:16]) == 16
    assert token_prompts[0][:16] == token_prompts[1][:16]
    max_tokens = int(os.environ.get("FUSION_PAGED_KV_MAX_TOKENS", "8"))
    logger.info("real-model donation start prompts=%s", prompts)
    baseline_caches = model.make_cache()
    baseline = batch_generate(
        model,
        tokenizer,
        [token_prompts[1]],
        prompt_caches=[baseline_caches],
        max_tokens=max_tokens,
        return_token_ids=True,
        return_prompt_caches=True,
    )
    baseline_tokens = baseline.token_ids[0]
    _release_real_model_pool(pool, [baseline_caches] + baseline.caches)

    donor_caches = model.make_cache()
    donor = batch_generate(
        model,
        tokenizer,
        [token_prompts[0]],
        prompt_caches=[donor_caches],
        max_tokens=max_tokens,
        return_token_ids=True,
        return_prompt_caches=True,
    )
    donor = donor.caches[0]
    register_donor_prefix(model, donor, token_prompts[0], pool.block_size)
    donated = try_donate_prefix(
        model, "real-receiver", token_prompts[1], pool.block_size
    )
    assert donated is not None, "real donor slabs were not donated"
    receiver_caches, n_donated = donated
    assert n_donated == 16
    donor_blocks = [list(cache.block_table) for cache in donor]
    assert all(
        receiver_cache.block_table == donor_cache.block_table[:1]
        for receiver_cache, donor_cache in zip(receiver_caches, donor)
    )
    donor_generation = donor[0]._registry_generation
    assert (
        release_pool_request(
            pool,
            donor[0].request_id,
            expected_generation=donor_generation,
            stale_handles=donor,
        )
        > 0
    )
    assert all(cache.block_table == [] for cache in donor)
    assert all(
        receiver_cache.block_table == donated_block
        for receiver_cache, donated_block in zip(
            receiver_caches, [blocks[:1] for blocks in donor_blocks]
        )
    )

    remaining = [token_prompts[1][n_donated:]]
    receiver = batch_generate(
        model,
        tokenizer,
        remaining,
        prompt_caches=[receiver_caches],
        max_tokens=max_tokens,
        return_token_ids=True,
        return_prompt_caches=True,
    )
    assert receiver.token_ids[0] == baseline_tokens
    for cache in receiver.caches[0]:
        keys = cache.state[0]
        assert keys.shape[2] == len(token_prompts[1]) + max_tokens
        assert keys.shape[0] == 1
    logger.info(
        "real-model donation matched tokens=%s donated=%d",
        receiver.token_ids[0][:10],
        n_donated,
    )
    _release_real_model_pool(
        pool, [donor_caches, donor, receiver_caches] + receiver.caches
    )
    assert pool.available() == pool.num_blocks
    mx.clear_cache()


@pytestmark_real
def test_phase4_real_model_prompt_split_and_sweep_preserve_other_pool(monkeypatch):
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import batch_generate

    generate_module = importlib.import_module("mlx_lm.generate")
    BatchGenerator = generate_module.BatchGenerator
    from fusion_mlx.custom_kernels import fusion_paged_kv as registry
    from fusion_mlx.custom_kernels.fusion_paged_kv import install_paged_kv
    from fusion_mlx.custom_kernels.paged_kv_cow import CoWPagedRequestCache
    from fusion_mlx.custom_kernels.paged_kv_pool import MergedPagedCacheView
    from fusion_mlx.fusion_takeover.config import FusionConfig
    from fusion_mlx.fusion_takeover.patcher import FusionModulePatcher

    model_path = os.environ.get(
        "FUSION_PAGED_KV_MODEL", "mlx-community/Qwen3-0.6B-4bit"
    )
    max_tokens = int(os.environ.get("FUSION_PAGED_KV_MAX_TOKENS", "8"))
    prompt = "A patient engineer checks every cache owner before release."
    baseline_model, tokenizer = mlx_lm.load(model_path)
    token_prompt = tokenizer.encode(prompt)
    baseline = batch_generate(
        baseline_model,
        tokenizer,
        [token_prompt],
        max_tokens=max_tokens,
        return_token_ids=True,
    )
    baseline_tokens = baseline.token_ids[0]
    del baseline_model
    mx.clear_cache()
    cfg = FusionConfig(
        enabled=True,
        paged_kv_enabled=True,
        pool_enabled=True,
        pool_num_blocks=128,
        fused_decode_enabled=False,
    )
    model_a, _ = mlx_lm.load(model_path)
    FusionModulePatcher.patch_model(model_a, cfg)
    install_paged_kv(model_a, cfg)
    caches_a = model_a.make_cache()
    model_b, _ = mlx_lm.load(model_path)
    FusionModulePatcher.patch_model(model_b, cfg)
    install_paged_kv(model_b, cfg)
    caches_b = model_b.make_cache()
    pool_a = model_a._fusion_paged_pool
    pool_b = model_b._fusion_paged_pool
    assert pool_a is not pool_b
    assert caches_a[0].request_id == caches_b[0].request_id == "pool_0"
    assert all(isinstance(cache, CoWPagedRequestCache) for cache in caches_a + caches_b)
    prompt_split = threading.Event()
    allow_generation = threading.Event()
    worker_errors = []
    original_filter = MergedPagedCacheView.filter
    original_next = BatchGenerator._next

    def trace_next(generator):
        logger.info(
            "batch next start model=%s unprocessed=%d prompt=%d generation=%d",
            "a" if generator.model is model_a else "other",
            len(generator._unprocessed_sequences),
            len(generator._prompt_batch),
            len(generator._generation_batch),
        )
        result = original_next(generator)
        logger.info(
            "batch next done model=%s unprocessed=%d prompt=%d generation=%d",
            "a" if generator.model is model_a else "other",
            len(generator._unprocessed_sequences),
            len(generator._prompt_batch),
            len(generator._generation_batch),
        )
        return result

    monkeypatch.setattr(BatchGenerator, "_next", trace_next)
    result_a = {"caches": [caches_a, model_a.make_cache()]}

    def pause_after_prompt_split(view, keep):
        original_filter(view, keep)
        # During split, data lives in the merged view's batched buffers
        # (_bkeys/_bvalues), not in constituent block_tables. Check that
        # the merged view has batched data AND belongs to pool_a.
        if (
            list(keep) == [0, 1]
            and view._bkeys is not None
            and view._bidx > 0
            and any(
                getattr(cache, "pool", None) is pool_a for cache in view.constituents
            )
            and not prompt_split.is_set()
        ):
            prompt_split.set()
            if not allow_generation.wait(timeout=30):
                raise TimeoutError("cross-pool verification did not release split")

    monkeypatch.setattr(MergedPagedCacheView, "filter", pause_after_prompt_split)

    def generate_a():
        try:
            result_a["response"] = batch_generate(
                model_a,
                tokenizer,
                [token_prompt, token_prompt],
                prompt_caches=result_a["caches"],
                max_tokens=max_tokens,
                return_token_ids=True,
                return_prompt_caches=True,
                prefill_batch_size=2,
                completion_batch_size=2,
            )
        except Exception as exc:
            worker_errors.append(exc)
            raise

    thread = threading.Thread(target=generate_a)
    live_b = None
    try:
        thread.start()
        split_observed = prompt_split.wait(timeout=30)
        if not split_observed and worker_errors:
            raise AssertionError(
                "model A worker failed before prompt split"
            ) from worker_errors[0]
        assert split_observed, "prefill did not split both requests"
        registry.sweep_active_pool(set(), pool_a)
        # pool_b must be untouched by pool_a sweep. make_cache() creates
        # handles but does not allocate blocks, so pool_b should be fully free.
        assert pool_b.available() == pool_b.num_blocks
        live_b = batch_generate(
            model_b,
            tokenizer,
            [token_prompt],
            prompt_caches=[caches_b],
            max_tokens=max_tokens,
            return_token_ids=True,
            return_prompt_caches=True,
            prefill_batch_size=1,
            completion_batch_size=1,
        )
        assert live_b.token_ids[0] == baseline_tokens
    finally:
        allow_generation.set()
        thread.join(timeout=30)
        assert not thread.is_alive(), "model A worker did not finish"
        for group in result_a.get("caches", []):
            _release_real_model_pool(pool_a, [group])
        for group in getattr(result_a.get("response"), "caches", []):
            _release_real_model_pool(pool_a, [group])
        _release_real_model_pool(pool_a, [caches_a])
        _release_real_model_pool(pool_b, [caches_b])
        if live_b is not None:
            for group in live_b.caches:
                _release_real_model_pool(pool_b, [group])
        mx.clear_cache()
    assert not worker_errors
    assert pool_a.available() == pool_a.num_blocks
    assert pool_b.available() == pool_b.num_blocks
