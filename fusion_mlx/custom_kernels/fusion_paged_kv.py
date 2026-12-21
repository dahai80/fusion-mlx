from __future__ import annotations

import logging
import threading
import weakref
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .paged_kv_cache import FusionPagedKVCache
from .paged_kv_cow import (
    CoWPagedRequestCache,
    PoolPrefixPageBinder,
    is_two_level_kv_enabled,
)
from .paged_kv_pool import FusionPagedKVPool, FusionPagedRequestCache

logger = logging.getLogger(__name__)

_INSTALLED_ATTR = "_fusion_paged_kv_installed"
_CACHE_REGISTRY_ATTR = "_fusion_paged_kv_registry"
_POOL_ATTR = "_fusion_paged_pool"
_POOL_SEQ_ATTR = "_fusion_paged_pool_seq"
_BINDER_ATTR = "_fusion_paged_binder"

# D1 (audit): module-level registry mutated from make_cache (event-loop
# thread), evict_request / evict_request_by_id / invalidate_request
# (enforcer + pool evict-callback threads). Without a lock, concurrent
# make_cache + evict -> dict race. RLock: invalidate_request reads while
# evict_request_by_id pops (reentrant not required, but harmless).
_GLOBAL_CACHE_REGISTRY: dict = {}
_SCOPED_CACHE_REGISTRY: dict = {}
_POOL_REFERENCES: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_REGISTRY_LOCK = threading.RLock()


def is_paged_kv_available() -> bool:
    try:
        from .glm_moe_dsa.fast import is_native_available

        return is_native_available()
    except Exception:
        return False


def _infer_kv_geometry(model: nn.Module) -> tuple[int, int]:
    args = getattr(model, "args", None)
    if args is None:
        logger.warning(
            "install_paged_kv: model.args missing, using placeholder "
            "n_kv_heads=1 head_dim=1 for pool geometry"
        )
        return 1, 1
    n_kv_heads = int(
        getattr(args, "n_kv_heads", None)
        or getattr(args, "num_key_value_heads", None)
        or 1
    )
    head_dim = getattr(args, "head_dim", None)
    if head_dim is None:
        n_heads = int(
            getattr(args, "n_heads", None)
            or getattr(args, "num_attention_heads", None)
            or 1
        )
        dim = int(getattr(args, "dim", None) or getattr(args, "hidden_size", None) or 1)
        head_dim = dim // n_heads if n_heads else 1
    return n_kv_heads, int(head_dim)


def _infer_model_dtype(model: nn.Module) -> Any:
    try:
        leaves = nn.utils.tree_flatten(model.parameters())
        for leaf in leaves:
            dt = getattr(leaf, "dtype", None)
            if dt is not None:
                return dt
    except Exception as e:
        logger.debug("install_paged_kv: dtype inference failed (%s)", e)
    return mx.float32


def install_paged_kv(model: nn.Module, config: Any) -> None:
    block_size = int(getattr(config, "paged_kv_block_size", 16))
    num_blocks = int(getattr(config, "paged_kv_num_blocks", 256))
    pool_enabled = bool(getattr(config, "pool_enabled", False))
    pool_num_blocks = int(getattr(config, "pool_num_blocks", 256))
    logger.info(
        "install_paged_kv: block_size=%s num_blocks=%s pool_enabled=%s "
        "pool_num_blocks=%s native=%s model=%s",
        block_size,
        num_blocks,
        pool_enabled,
        pool_num_blocks,
        is_paged_kv_available(),
        type(model).__name__,
    )
    try:
        setattr(model, _INSTALLED_ATTR, True)
        setattr(model, _CACHE_REGISTRY_ATTR, {})
        if pool_enabled:
            n_kv_heads, head_dim = _infer_kv_geometry(model)
            model_dtype = _infer_model_dtype(model)
            pool = FusionPagedKVPool(
                block_size=block_size,
                num_blocks=pool_num_blocks,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                dtype=model_dtype,
            )
            setattr(model, _POOL_ATTR, pool)
            setattr(model, _POOL_SEQ_ATTR, 0)
            cow_on = is_two_level_kv_enabled()
            pool._cow_enabled = cow_on
            if cow_on:
                binder = PoolPrefixPageBinder(pool)
                setattr(model, _BINDER_ATTR, binder)
                logger.info(
                    "install_paged_kv: CoW two-level KV ON — "
                    "CoWPagedRequestCache + PoolPrefixPageBinder attached"
                )

            def _fusion_make_cache_pool():
                pool_obj = getattr(model, _POOL_ATTR, None)
                if pool_obj is None:
                    n_kv_heads_l, head_dim_l = _infer_kv_geometry(model)
                    model_dtype_l = _infer_model_dtype(model)
                    pool_obj = FusionPagedKVPool(
                        block_size=block_size,
                        num_blocks=pool_num_blocks,
                        n_kv_heads=n_kv_heads_l,
                        head_dim=head_dim_l,
                        dtype=model_dtype_l,
                    )
                    setattr(model, _POOL_ATTR, pool_obj)
                    if is_two_level_kv_enabled():
                        setattr(model, _BINDER_ATTR, PoolPrefixPageBinder(pool_obj))
                    logger.info(
                        "install_paged_kv: pool lazily constructed cap=%d",
                        pool_num_blocks,
                    )
                seq = getattr(model, _POOL_SEQ_ATTR, 0)
                request_id = f"pool_{seq}"
                setattr(model, _POOL_SEQ_ATTR, seq + 1)
                num_layers = _detect_num_layers(model)
                if is_two_level_kv_enabled():
                    handles = [
                        CoWPagedRequestCache(pool_obj, request_id)
                        for _ in range(num_layers)
                    ]
                else:
                    handles = [
                        FusionPagedRequestCache(pool_obj, request_id)
                        for _ in range(num_layers)
                    ]
                with _REGISTRY_LOCK:
                    generation = pool_obj.note_request_registered(request_id)
                    _POOL_REFERENCES[id(pool_obj)] = pool_obj
                    for handle in handles:
                        handle._registry_generation = generation
                    _SCOPED_CACHE_REGISTRY[(id(pool_obj), request_id)] = handles
                logger.info(
                    "install_paged_kv: pool make_cache request_id=%s layers=%d cow=%s",
                    request_id,
                    num_layers,
                    is_two_level_kv_enabled(),
                )
                return handles

            model.make_cache = _fusion_make_cache_pool
            logger.info(
                "install_paged_kv: pool mode installed cap=%d block_size=%d cow=%s",
                pool_num_blocks,
                block_size,
                cow_on,
            )
        else:

            def _fusion_make_cache():
                num_layers = _detect_num_layers(model)
                return [
                    FusionPagedKVCache(
                        block_size=block_size,
                        num_blocks=num_blocks,
                    )
                    for _ in range(num_layers)
                ]

            model.make_cache = _fusion_make_cache
            logger.info(
                "install_paged_kv: make_cache bound (%d layers)",
                _detect_num_layers(model),
            )
    except Exception as e:
        logger.warning("install_paged_kv: bind failed (%s), passthrough", e)


def _detect_num_layers(model: nn.Module) -> int:
    for attr in ("layers", "model"):
        layers = getattr(model, attr, None)
        if layers is not None and hasattr(layers, "__len__"):
            return len(layers)
        inner = getattr(layers, "layers", None)
        if inner is not None and hasattr(inner, "__len__"):
            return len(inner)
    return 0


def get_prefix_binder(model: Any) -> Any:
    """Return the pool-level PrefixPageBinder attached by install_paged_kv
    when CoW two-level KV is ON, else None. Scheduler donation hooks guard on
    this so the CoW path is dead code in normal (non-CoW) prod.
    """
    return getattr(model, _BINDER_ATTR, None)


def _compute_pool_prefix_hash(
    tokens: list[int],
    block_size: int,
    model_name: str | None,
    extra_keys: tuple | None,
) -> bytes | None:
    if block_size <= 0 or len(tokens) < block_size:
        return None
    from ..cache.paged_cache import compute_block_hash

    parent_hash = None
    n_full = len(tokens) - (len(tokens) % block_size)
    for start in range(0, n_full, block_size):
        block_tokens = tokens[start : start + block_size]
        parent_hash = compute_block_hash(
            parent_hash,
            block_tokens,
            extra_keys=extra_keys,
            model_name=model_name,
        )
    return parent_hash


def register_donor_prefix(
    model: Any,
    cache_list: list,
    tokens: list[int],
    block_size: int,
    model_name: str | None = None,
    extra_keys: tuple | None = None,
) -> None:
    """Donor side: after a request's prefill completes, record its prefix
    chain-hash -> per-layer GPU phys block ids so a later same-prefix request
    can donate. Only full (block-aligned) blocks are registered. No-op when
    no binder is attached (non-CoW prod).
    """
    binder = get_prefix_binder(model)
    if binder is None or not cache_list:
        return
    h = _compute_pool_prefix_hash(tokens, block_size, model_name, extra_keys)
    if h is None:
        return
    n_full_blocks = (len(tokens) - (len(tokens) % block_size)) // block_size
    layer_pages = []
    for c in cache_list:
        bt = getattr(c, "block_table", None)
        if bt is None:
            continue
        layer_pages.append(list(bt[:n_full_blocks]))
    if not layer_pages or not layer_pages[0]:
        return
    donor_id = getattr(cache_list[0], "request_id", None)
    generation = getattr(cache_list[0], "_registry_generation", None)
    if donor_id is None or generation is None:
        logger.debug("register_donor_prefix: donor registration missing")
        return
    binder.register_prefix(
        h,
        layer_pages,
        request_id=donor_id,
        generation=generation,
    )
    logger.debug(
        "register_donor_prefix: hash=%s layers=%d blocks/layer=%d",
        h.hex()[:16] if isinstance(h, bytes) else str(h),
        len(layer_pages),
        len(layer_pages[0]),
    )


def try_donate_prefix(
    model: Any,
    request_id: str,
    tokens: list[int],
    block_size: int,
    model_name: str | None = None,
    extra_keys: tuple | None = None,
) -> tuple[list, int] | None:
    """Receiver side: on admission, if a concurrent donor with the same prefix
    chain-hash is still resident, donate its GPU slabs (refcount-shared) into
    fresh CoWPagedRequestCache handles. Returns (handles, n_donated_tokens) or
    None (no binder / no live donor -> fall back to SSD reconstruct).
    """
    binder = get_prefix_binder(model)
    if binder is None:
        return None
    h = _compute_pool_prefix_hash(tokens, block_size, model_name, extra_keys)
    if h is None:
        return None
    handles = model.make_cache()
    donated = binder.donate(h, request_id, handles)
    if not donated:
        return None
    if len(handles) != len(donated):
        logger.warning(
            "try_donate_prefix: layer mismatch handles=%d donated=%d (skip)",
            len(handles),
            len(donated),
        )
        return None
    n_donated_tokens = len(donated[0]) * block_size
    logger.info(
        "try_donate_prefix: donated %d layers / %d tokens to request=%s",
        len(donated),
        n_donated_tokens,
        request_id,
    )
    return handles, n_donated_tokens


def uninstall_paged_kv(model: nn.Module) -> None:
    try:
        if getattr(model, _INSTALLED_ATTR, False):
            setattr(model, _INSTALLED_ATTR, False)
            if hasattr(model, "make_cache"):
                try:
                    delattr(model, "make_cache")
                except Exception:
                    pass
            logger.info("uninstall_paged_kv: cleared on %s", type(model).__name__)
    except Exception:
        pass


def register_cache(model: nn.Module, request_id: str, caches: list) -> None:
    reg = getattr(model, _CACHE_REGISTRY_ATTR, None)
    pool = caches[0].pool if caches and hasattr(caches[0], "pool") else None
    with _REGISTRY_LOCK:
        if reg is not None:
            reg[request_id] = caches
        if pool is not None:
            generation = pool.note_request_registered(request_id)
            _POOL_REFERENCES[id(pool)] = pool
            for handle in caches:
                handle._registry_generation = generation
            _SCOPED_CACHE_REGISTRY[(id(pool), request_id)] = caches
        else:
            _GLOBAL_CACHE_REGISTRY[request_id] = caches


def registry_handles(pool: FusionPagedKVPool, request_id: str) -> list | None:
    with _REGISTRY_LOCK:
        return _SCOPED_CACHE_REGISTRY.get((id(pool), request_id))


def sweep_active_pool(active_request_ids: set[str], pool: FusionPagedKVPool) -> int:
    epoch = pool.registration_epoch()
    with _REGISTRY_LOCK:
        frozen = {
            (pool_id, request_id): handles
            for (pool_id, request_id), handles in _SCOPED_CACHE_REGISTRY.items()
            if pool_id == id(pool)
            and any(getattr(handle, "block_table", []) for handle in handles)
        }
        registered = {request_id for (_, request_id) in frozen}
    with pool.sweep_eviction_fence(registered):
        reclaimed = sweep_registry(
            active_request_ids,
            pool=pool,
            defer_eviction=True,
            frozen_handles=frozen,
        )
        if pool.registration_epoch() != epoch:
            logger.debug(
                "paged_kv deferred sweep retained registrations during final pass"
            )
        return reclaimed


def evict_request(model: nn.Module, request_id: str) -> int:
    reg = getattr(model, _CACHE_REGISTRY_ATTR, None)
    pool = getattr(model, _POOL_ATTR, None)
    with _REGISTRY_LOCK:
        caches = reg.get(request_id) if reg is not None else None
        if pool is not None:
            scoped = _SCOPED_CACHE_REGISTRY.get((id(pool), request_id))
            if caches is None:
                caches = scoped
        else:
            caches = _GLOBAL_CACHE_REGISTRY.pop(request_id, caches)
    if not caches:
        return 0
    if pool is not None:
        freed = release_pool_request(
            pool,
            request_id,
            expected_handles=caches,
            expected_generation=getattr(caches[0], "_registry_generation", None),
        )
        with _REGISTRY_LOCK:
            if reg is not None and reg.get(request_id) is caches:
                reg.pop(request_id, None)
        logger.info("evict_request: freed %d blocks for %s", freed, request_id)
        return freed
    freed = 0
    for c in caches:
        try:
            freed += c.free_all()
        except Exception as e:
            logger.warning("evict_request: free_all failed for %s: %s", request_id, e)
    with _REGISTRY_LOCK:
        if reg is not None and reg.get(request_id) is caches:
            reg.pop(request_id, None)
    logger.info("evict_request: freed %d blocks for %s", freed, request_id)
    return freed


def evict_request_by_id(request_id: str) -> int:
    with _REGISTRY_LOCK:
        targets = [
            (key[0], key[1], handles)
            for key, handles in _SCOPED_CACHE_REGISTRY.items()
            if key[1] == request_id
        ]
        legacy = _GLOBAL_CACHE_REGISTRY.pop(request_id, None)
        pools = dict(_POOL_REFERENCES)
    freed = 0
    for pool_id, rid, caches in targets:
        pool = pools.get(pool_id)
        if pool is None:
            logger.warning(
                "evict_request_by_id: pool context unavailable for %s; "
                "retaining scoped registration",
                rid,
            )
            continue
        freed += release_pool_request(
            pool,
            rid,
            expected_handles=caches,
            expected_generation=getattr(caches[0], "_registry_generation", None),
        )
    if legacy:
        for c in legacy:
            try:
                freed += c.free_all()
            except Exception as e:
                logger.warning(
                    "evict_request_by_id: free_all failed for %s: %s", request_id, e
                )
    if not targets and not legacy:
        logger.debug("evict_request_by_id: no caches for %s", request_id)
    logger.info("evict_request_by_id: freed %d blocks for %s", freed, request_id)
    return freed


def _release_stale_handle_blocks(
    pool: FusionPagedKVPool,
    request_id: str,
    stale_handles: list,
    replacement_handles: list,
    expected_generation: int | None,
) -> int:
    replacement_blocks = {
        block
        for handle in replacement_handles
        for block in getattr(handle, "block_table", [])
    }
    stale_blocks = {
        block
        for handle in stale_handles
        for block in getattr(handle, "block_table", [])
    }
    freed = 0
    for block in sorted(stale_blocks):
        released = (
            pool.release_shared_reference(block, request_id)
            if block in replacement_blocks
            else pool.free_block(block, request_id)
        )
        if released:
            freed += 1
    if expected_generation is not None:
        with _REGISTRY_LOCK:
            registered = _SCOPED_CACHE_REGISTRY.get((id(pool), request_id))
            pool.release_registration_generation(
                request_id,
                expected_generation,
                retire_current=registered is None,
            )
    for handle in stale_handles:
        handle.block_table = []
        handle.offset = 0
        handle._flat_keys = None
        handle._flat_values = None
    logger.info(
        "paged_kv released stale handle ownership request=%s blocks=%d",
        request_id,
        freed,
    )
    return freed


def release_pool_request(
    pool: FusionPagedKVPool,
    request_id: str,
    *,
    expected_generation: int | None = None,
    expected_handles: list | None = None,
    stale_handles: list | None = None,
) -> int:
    key = (id(pool), request_id)
    with _REGISTRY_LOCK:
        registered = _SCOPED_CACHE_REGISTRY.get(key)
        if expected_handles is not None and registered is not expected_handles:
            logger.info(
                "paged_kv retained replacement registration request=%s",
                request_id,
            )
            if stale_handles is None:
                stale_handles = expected_handles
            elif registered is None:
                return 0
        handles = registered if registered is not None else []
        if expected_handles is None:
            expected_handles = handles
        if expected_generation is None:
            generation_handles = (
                stale_handles
                if stale_handles is not None and registered is not stale_handles
                else handles
            )
            generations = {
                getattr(handle, "_registry_generation", None)
                for handle in generation_handles
            }
            if len(generations) == 1 and None not in generations:
                expected_generation = generations.pop()
            else:
                logger.warning(
                    "paged_kv refuse generation-less/mixed stale release "
                    "request=%s generations=%s",
                    request_id,
                    sorted(generations, key=lambda g: (g is None, g)),
                )
                return 0
    def release_current_generation() -> int:
        return pool.free_request(request_id, expected_generation=expected_generation)

    registered_generations = {
        getattr(handle, "_registry_generation", None) for handle in registered or []
    }
    same_generation_aliases = (
        stale_handles is not None
        and expected_generation is not None
        and registered_generations == {expected_generation}
        and pool.current_generation(request_id) == expected_generation
    )
    if same_generation_aliases:
        logger.info(
            "paged_kv releasing same-generation aliases request=%s generation=%s",
            request_id,
            expected_generation,
        )
        freed = release_current_generation()
        current = registry_handles(pool, request_id)
        current_generations = {
            getattr(handle, "_registry_generation", None) for handle in current or []
        }
        replacement_during_release = (
            current is not registered
            and current_generations != {expected_generation}
        )
        if not replacement_during_release:
            for handle in registered or []:
                handle.block_table = []
                handle.offset = 0
                handle._flat_keys = None
                handle._flat_values = None
        freed += _release_stale_handle_blocks(
            pool,
            request_id,
            stale_handles,
            current if replacement_during_release else [],
            expected_generation,
        )
        with _REGISTRY_LOCK:
            if (
                _SCOPED_CACHE_REGISTRY.get(key) is registered
                and pool.current_generation(request_id) == expected_generation
            ):
                _SCOPED_CACHE_REGISTRY.pop(key, None)
                pool.release_registration_generation(
                    request_id, expected_generation, retire_current=True
                )
        return freed
    stale_release = (
        stale_handles is not None
        and registered is not None
        and registered is not stale_handles
    )
    if stale_release:
        return _release_stale_handle_blocks(
            pool,
            request_id,
            stale_handles,
            registered,
            expected_generation,
        )
    freed = release_current_generation()
    if expected_generation is not None:
        with pool._lock:
            pool._released_generations.setdefault(request_id, set()).add(
                expected_generation
            )
    with _REGISTRY_LOCK:
        current = _SCOPED_CACHE_REGISTRY.get(key)
        if (
            expected_generation is not None
            and pool.current_generation(request_id) != expected_generation
        ):
            logger.info(
                "paged_kv retained newer registration request=%s generation=%s",
                request_id,
                expected_generation,
            )
            cleanup_source = (
                stale_handles if stale_handles is not None else expected_handles
            )
            if cleanup_source and current is not cleanup_source:
                stale_cleanup = (
                    cleanup_source,
                    list(current) if current is not None else [],
                )
            else:
                pool.release_registration_generation(
                    request_id, expected_generation, retire_current=current is None
                )
                return 0
        else:
            stale_cleanup = None
            if current is expected_handles:
                _SCOPED_CACHE_REGISTRY.pop(key, None)
                pool.release_registration_generation(
                    request_id, expected_generation, retire_current=True
                )
                for handle in expected_handles:
                    if getattr(handle, "request_id", None) != request_id:
                        continue
                    handle.block_table = []
                    handle.offset = 0
                    handle._flat_keys = None
                    handle._flat_values = None
            elif freed:
                logger.info(
                    "paged_kv retained replacement registration request=%s",
                    request_id,
                )
    if stale_cleanup is not None:
        freed += _release_stale_handle_blocks(
            pool,
            request_id,
            *stale_cleanup,
            expected_generation,
        )
    if freed:
        logger.info(
            "paged_kv released request ownership request=%s blocks=%d",
            request_id,
            freed,
        )
    return freed


def sweep_registry(
    active_request_ids: set[str],
    pool: Any = None,
    *,
    defer_eviction: bool = False,
    frozen_handles: dict | None = None,
) -> int:
    if not active_request_ids and pool is None:
        return 0
    with _REGISTRY_LOCK:
        if pool is not None:
            stale = [
                (key[1], handles)
                for key, handles in _SCOPED_CACHE_REGISTRY.items()
                if key[0] == id(pool) and key[1] not in active_request_ids
            ]
        else:
            stale = [
                rid
                for rid in _GLOBAL_CACHE_REGISTRY
                if rid not in active_request_ids
            ]
            stale_handles = [
                _GLOBAL_CACHE_REGISTRY.pop(rid, []) for rid in stale
            ]
    if not stale:
        return 0
    reclaimed = 0
    reclaimed_requests = 0
    if pool is not None:
        for request_id, handles in stale:
            if frozen_handles is not None:
                frozen = frozen_handles.get((id(pool), request_id))
                if frozen is not handles:
                    logger.debug(
                        "paged_kv retained registration created after snapshot "
                        "request=%s",
                        request_id,
                    )
                    continue
            if (
                defer_eviction
                and request_id in getattr(
                    pool, "_sweep_deferred_registration_ids", set()
                )
            ):
                logger.debug(
                    "paged_kv retained deferred sweep registration request=%s",
                    request_id,
                )
                continue
            generations = {
                getattr(handle, "_registry_generation", None)
                for handle in handles
            }
            generation = (
                generations.pop()
                if len(generations) == 1
                else pool.current_generation(request_id)
            )
            if generation is not None and pool.generation_released(
                request_id, generation
            ):
                if all(
                    not getattr(handle, "block_table", []) for handle in handles
                ):
                    with _REGISTRY_LOCK:
                        if (
                            _SCOPED_CACHE_REGISTRY.get((id(pool), request_id))
                            is handles
                        ):
                            _SCOPED_CACHE_REGISTRY.pop((id(pool), request_id), None)
                    pool.release_registration_generation(request_id, generation)
                    reclaimed_requests += 1
                    logger.info(
                        "paged_kv retired evicted registration request=%s generation=%s",
                        request_id,
                        generation,
                    )
                continue
            if generation is not None and pool.has_unreleased_predecessor(
                request_id, generation
            ):
                logger.info(
                    "paged_kv retained replacement with unreleased predecessor "
                    "request=%s generation=%s",
                    request_id,
                    generation,
                )
                continue
            reclaimed += release_pool_request(
                pool,
                request_id,
                expected_generation=generation,
                expected_handles=handles,
            )
            reclaimed_requests += 1
    else:
        for handles in stale_handles:
            for handle in handles:
                try:
                    reclaimed += handle.free_all()
                except Exception as e:
                    logger.warning(
                        "sweep_registry: legacy free_all failed: %s",
                        e,
                    )
            reclaimed_requests += 1
    if reclaimed_requests:
        logger.warning(
            "sweep_registry: reclaimed %d stale request(s) from paged-KV "
            "registry (leak guard): %s",
            reclaimed_requests,
            stale,
        )
    return reclaimed_requests


def invalidate_request(
    request_id: str,
    pool: FusionPagedKVPool | None = None,
    generation: int | None = None,
) -> int:
    with _REGISTRY_LOCK:
        if pool is not None and generation is not None:
            if pool.current_generation(request_id) != generation:
                logger.debug(
                    "invalidate_request: skip stale generation request=%s generation=%s",
                    request_id,
                    generation,
                )
                return 0
        if pool is not None:
            caches = list(_SCOPED_CACHE_REGISTRY.get((id(pool), request_id), []))
        else:
            caches = []
            for key, handles in _SCOPED_CACHE_REGISTRY.items():
                if key[1] == request_id:
                    caches.extend(handles)
            if not caches:
                caches = list(_GLOBAL_CACHE_REGISTRY.get(request_id, []))
        cleared = 0
        for c in caches:
            try:
                if getattr(c, "_is_merged", False):
                    continue
                if c.block_table:
                    c.block_table = []
                if c.offset:
                    c.offset = 0
                c._flat_keys = None
                c._flat_values = None
                cleared += 1
            except Exception as e:
                logger.warning(
                    "invalidate_request: %s clear failed: %s", request_id, e
                )
    if cleared:
        logger.warning(
            "invalidate_request: cleared %d dangling block_table(s) for %s",
            cleared,
            request_id,
        )
    return cleared


__all__ = [
    "is_paged_kv_available",
    "install_paged_kv",
    "uninstall_paged_kv",
    "FusionPagedKVCache",
    "register_cache",
    "evict_request",
    "evict_request_by_id",
    "registry_handles",
    "release_pool_request",
    "sweep_registry",
    "sweep_active_pool",
    "invalidate_request",
]
