from __future__ import annotations

import inspect
import logging
import threading
from collections import deque
from contextlib import contextmanager
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

_UNSET = object()


class FusionPagedKVPool:
    def __init__(
        self,
        block_size: int,
        num_blocks: int,
        n_kv_heads: int,
        head_dim: int,
        k_head_dim: int | None = None,
        v_head_dim: int | None = None,
        dtype: Any = mx.float32,
    ):
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.n_kv_heads = n_kv_heads
        self.k_head_dim = k_head_dim or head_dim
        self.v_head_dim = v_head_dim or head_dim
        self.dtype = dtype
        self.keys_pool = mx.zeros(
            (num_blocks, 1, n_kv_heads, block_size, self.k_head_dim), dtype=dtype
        )
        self.values_pool = mx.zeros(
            (num_blocks, 1, n_kv_heads, block_size, self.v_head_dim), dtype=dtype
        )
        self.free_list: deque[int] = deque(range(num_blocks - 1, -1, -1))
        self.in_use: dict[int, str] = {}
        # CoW pool refcount: phys block -> share count. Always-on (cheap dict
        # ops); non-CoW path never calls share_block so every block stays
        # refcount=1 and free_block behaves identically to the prior immediate
        # free. CoWPagedRequestCache raises refcount>1 via share_block +
        # ensure_writable copies on shared write.
        self._refcount: dict[int, int] = {}
        self._owners: dict[int, dict[str, int]] = {}
        self._step: int = 0
        self._last_access: dict[str, int] = {}
        self._active_ids: set[str] | None = None
        self._eviction_suppressed_ids: set[str] = set()
        self._sweep_deferred_registration_ids: set[str] = set()
        self._sweep_eviction_fence_active = False
        self._evict_cb = None
        self._evict_cb_accepts_generation = False
        self._generation_counter = 0
        self._registration_epoch = 0
        self._request_generations: dict[str, int] = {}
        self._request_generation_history: dict[str, list[int]] = {}
        self._released_generations: dict[str, set[int]] = {}
        self._cow_enabled: bool = False
        # D1 (audit): the scheduler calls set_active_ids / set_evict_callback
        # from the asyncio event-loop thread while request executor threads
        # call alloc_block / free_request. Without a lock, concurrent alloc
        # can pop the same deque element and the LRU victim selection iterates
        # in_use while another thread mutates it -> dict-changed-size RuntimeError
        # or wrong victim (silent KV corruption). RLock: alloc_block calls
        # free_request (reentrant) during eviction.
        self._lock = threading.RLock()
        logger.info(
            "paged_kv pool init: cap=%d block_size=%d n_kv=%d head_dim=%d/%d",
            num_blocks,
            block_size,
            n_kv_heads,
            self.k_head_dim,
            self.v_head_dim,
        )

    def set_active_ids(self, ids: set[str] | None) -> None:
        with self._lock:
            self._active_ids = set(ids) if ids else None
        logger.debug("paged_kv pool set_active_ids=%s", self._active_ids or set())

    def touch_active(self) -> None:
        with self._lock:
            if not self._active_ids:
                return
            self._step += 1
            for rid in self._active_ids:
                self._last_access[rid] = self._step
            n = len(self._active_ids)
            step = self._step
        logger.debug("paged_kv pool touch_active n=%d step=%d", n, step)

    @contextmanager
    def sweep_eviction_fence(self, request_ids):
        with self._lock:
            previous = self._eviction_suppressed_ids
            previous_deferred = self._sweep_deferred_registration_ids
            self._eviction_suppressed_ids = set(request_ids)
            self._sweep_deferred_registration_ids = set()
            previous_fence = self._sweep_eviction_fence_active
            self._sweep_eviction_fence_active = True
        try:
            yield
        finally:
            with self._lock:
                self._eviction_suppressed_ids = previous
                self._sweep_deferred_registration_ids = previous_deferred
                self._sweep_eviction_fence_active = previous_fence

    def set_evict_callback(self, cb) -> None:
        accepts_generation = False
        if cb is not None:
            try:
                parameters = inspect.signature(cb).parameters.values()
                accepts_generation = any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    or (
                        parameter.name == "generation"
                        and parameter.kind
                        in (
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            inspect.Parameter.KEYWORD_ONLY,
                        )
                    )
                    for parameter in parameters
                )
            except (TypeError, ValueError):
                logger.warning(
                    "paged_kv pool cannot inspect evict callback; using legacy call"
                )
        with self._lock:
            self._evict_cb = cb
            self._evict_cb_accepts_generation = accepts_generation

    def note_request_registered(self, request_id: str) -> int:
        with self._lock:
            self._registration_epoch += 1
            if self._sweep_eviction_fence_active:
                self._eviction_suppressed_ids.add(request_id)
                self._sweep_deferred_registration_ids.add(request_id)
            return self._advance_generation_locked(request_id)

    def registration_epoch(self) -> int:
        with self._lock:
            return self._registration_epoch

    def current_generation(self, request_id: str) -> int:
        with self._lock:
            return self._request_generations.get(request_id, 0)

    def release_registration_generation(
        self, request_id: str, generation: int, *, retire_current: bool = False
    ) -> None:
        with self._lock:
            released = self._released_generations.setdefault(request_id, set())
            released.add(generation)
            owns_blocks = request_id in self.in_use.values() or any(
                request_id in owners for owners in self._owners.values()
            )
            # dict keys: same check works for multiset owners
            if retire_current and not owns_blocks:
                history = self._request_generation_history.get(request_id, [])
                self._request_generation_history[request_id] = [
                    item for item in history if item not in released
                ]
                released.intersection_update(
                    self._request_generation_history[request_id]
                )
            if (
                retire_current
                and self._request_generations.get(request_id) == generation
                and all(
                    item in released
                    for item in self._request_generation_history[request_id]
                )
                and not owns_blocks
            ):
                self._request_generations.pop(request_id, None)
                self._request_generation_history.pop(request_id, None)
                self._released_generations.pop(request_id, None)
                self._last_access.pop(request_id, None)
                logger.debug(
                    "paged_kv pool retired generation metadata request=%s generation=%s",
                    request_id,
                    generation,
                )

    def note_request_evicted(self, request_id: str, generation: int) -> None:
        self.release_registration_generation(request_id, generation)

    def generation_released(self, request_id: str, generation: int) -> bool:
        with self._lock:
            return generation in self._released_generations.get(request_id, set())

    def has_unreleased_predecessor(self, request_id: str, generation: int) -> bool:
        with self._lock:
            released = self._released_generations.get(request_id, set())
            return any(
                earlier not in released
                for earlier in self._request_generation_history.get(request_id, [])
                if earlier < generation
            )

    def _advance_generation_locked(self, request_id: str) -> int:
        self._generation_counter += 1
        generation = self._generation_counter
        self._request_generations[request_id] = generation
        self._request_generation_history.setdefault(request_id, []).append(
            generation
        )
        released = self._released_generations.setdefault(request_id, set())
        history = self._request_generation_history.get(request_id, [])
        oldest_unreleased = next(
            (item for item in history if item not in released), generation
        )
        self._request_generation_history[request_id] = [
            item for item in history if item >= oldest_unreleased
        ]
        released.intersection_update(
            self._request_generation_history[request_id]
        )
        return generation

    def _notify_evicted(
        self,
        request_id: str | None,
        generation: int | None,
        callback=_UNSET,
        accepts_generation: bool | None = None,
    ) -> None:
        if request_id is None:
            return
        if callback is _UNSET:
            with self._lock:
                callback = self._evict_cb
                accepts_generation = self._evict_cb_accepts_generation
        if callback is None:
            return
        try:
            if accepts_generation:
                callback(request_id, generation=generation)
            else:
                callback(request_id)
        except Exception as e:
            logger.warning(
                "paged_kv pool evict_cb failed for %s: %s",
                request_id,
                e,
            )

    def touch(self, request_id: str) -> None:
        with self._lock:
            self._step += 1
            self._last_access[request_id] = self._step
            step = self._step
        logger.debug("paged_kv pool touch request=%s step=%d", request_id, step)

    def alloc_block(self, request_id: str, *, active_ids: set | None = None) -> int:
        with self._lock:
            self._step += 1
            self._last_access[request_id] = self._step
            if active_ids is None:
                active_ids = self._active_ids if self._active_ids else {request_id}
            active_ids = set(active_ids) | {request_id}
            protected_ids = set(active_ids)
            for owners in self._owners.values():
                owner_keys = set(owners)
                if owner_keys & active_ids:
                    protected_ids.update(owner_keys)
            victim = None
            victim_generation = None
            if not self.free_list:
                owners = set(self.in_use.values())
                evictable = owners - protected_ids - self._eviction_suppressed_ids
                if evictable:
                    victim = min(
                        evictable,
                        key=lambda rid: self._last_access.get(rid, 0),
                    )
                    self._free_request_locked(victim)
                    victim_generation = self._advance_generation_locked(victim)
                    self.note_request_evicted(victim, victim_generation)
                    logger.warning(
                        "paged_kv LRU evicting idle request=%s available=%d",
                        victim,
                        len(self.free_list),
                    )
                if not self.free_list:
                    logger.error(
                        "paged_kv pool exhausted for request=%s "
                        "(no reclaimable free slab)",
                        request_id,
                    )
                    raise RuntimeError(
                        f"paged_kv pool exhausted (cap={self.num_blocks}); "
                        f"reject request or raise pool_num_blocks"
                    )
            pb = self.free_list.pop()
            self.in_use[pb] = request_id
            self._refcount[pb] = 1
            self._owners[pb] = {request_id: 1}
            avail = len(self.free_list)
            evict_cb = self._evict_cb if victim is not None else None
            evict_cb_accepts_generation = self._evict_cb_accepts_generation
        if victim is not None:
            self._notify_evicted(
                victim,
                victim_generation,
                callback=evict_cb,
                accepts_generation=evict_cb_accepts_generation,
            )
        logger.debug(
            "paged_kv pool alloc block=%d request=%s available=%d",
            pb,
            request_id,
            avail,
        )
        return pb

    def retain_reference(self, phys: int, request_id: str | None = None) -> None:
        with self._lock:
            rc = self._refcount.get(phys, 0)
            if rc <= 0:
                raise RuntimeError(
                    f"paged_kv pool retain_reference: phys {phys} not allocated"
                )
            self._refcount[phys] = rc + 1
            if request_id is not None:
                owners = self._owners.setdefault(phys, {})
                owners[request_id] = owners.get(request_id, 0) + 1
        logger.debug("paged_kv pool retain_reference phys=%d refcount=%d", phys, rc + 1)

    def share_block(self, request_id: str, phys: int) -> None:
        """CoW: adopt an already-allocated physical block for a second owner.
        Increments refcount and registers request_id as a co-owner. The block
        is NOT copied — both owners read the same GPU slab until one writes
        (ensure_writable copies on write). Called by CoWPagedRequestCache on a
        prefix-page donation hit.
        """
        with self._lock:
            rc = self._refcount.get(phys, 0)
            if rc <= 0:
                raise RuntimeError(
                    f"paged_kv pool share_block: phys {phys} not allocated (rc={rc}) "
                    f"— refusing to share a freed/foreign block (CoW D5)"
                )
            self._refcount[phys] = rc + 1
            owners = self._owners.setdefault(phys, {})
            owners[request_id] = owners.get(request_id, 0) + 1
            new_rc = self._refcount[phys]
        logger.info(
            "paged_kv pool share_block phys=%d request=%s refcount=%d",
            phys,
            request_id,
            new_rc,
        )

    def ensure_writable(self, request_id: str, phys: int) -> int:
        """CoW: if phys is shared (refcount>1), copy it to a fresh slab,
        decrement the original refcount, and return the new physical id. If
        sole owner (refcount==1), return phys unchanged. Called by
        CoWPagedRequestCache before writing into a block.
        """
        with self._lock:
            rc = self._refcount.get(phys, 0)
            if rc <= 1:
                return phys
            victim = None
            victim_generation = None
            if not self.free_list:
                active_ids = self._active_ids if self._active_ids else {request_id}
                active_ids = set(active_ids) | {request_id}
                protected_ids = set(active_ids)
                for owners in self._owners.values():
                    owner_keys = set(owners)
                    if owner_keys & active_ids:
                        protected_ids.update(owner_keys)
                owners = set(self.in_use.values())
                evictable = owners - protected_ids - self._eviction_suppressed_ids
                if evictable:
                    victim = min(
                        evictable,
                        key=lambda rid: self._last_access.get(rid, 0),
                    )
                    self._free_request_locked(victim)
                    victim_generation = self._advance_generation_locked(victim)
                    self.note_request_evicted(victim, victim_generation)
                if not self.free_list:
                    raise RuntimeError(
                        "paged_kv pool exhausted (no free slab for CoW copy)"
                    )
            new_phys = self.free_list.pop()
            self.keys_pool[new_phys] = self.keys_pool[phys]
            self.values_pool[new_phys] = self.values_pool[phys]
            self.in_use[new_phys] = request_id
            self._refcount[new_phys] = 1
            self._owners[new_phys] = {request_id: 1}
            self._refcount[phys] = rc - 1
            old_owners = self._owners[phys]
            count = old_owners.get(request_id, 0)
            if count <= 1:
                old_owners.pop(request_id, None)
            else:
                old_owners[request_id] = count - 1
            if not old_owners:
                self._owners.pop(phys, None)
            evict_cb = self._evict_cb if victim is not None else None
            evict_cb_accepts_generation = self._evict_cb_accepts_generation
        if victim is not None:
            self._notify_evicted(
                victim,
                victim_generation,
                callback=evict_cb,
                accepts_generation=evict_cb_accepts_generation,
            )
        logger.debug(
            "paged_kv pool CoW copy phys=%d (rc=%d) -> %d request=%s",
            phys,
            rc,
            new_phys,
            request_id,
        )
        return new_phys

    def free_request(
        self, request_id: str, *, expected_generation: int | None = None
    ) -> int:
        with self._lock:
            if (
                expected_generation is not None
                and self.current_generation(request_id) != expected_generation
            ):
                logger.info(
                    "paged_kv pool skip stale release request=%s generation=%s",
                    request_id,
                    expected_generation,
                )
                return 0
            return self._free_request_locked(request_id)

    def _free_request_locked(self, request_id: str) -> int:
        # D1: caller MUST hold self._lock (RLock). Returns freed block count.
        # CoW-refcount-aware: a block co-owned by request_id is decremented,
        # not freed, when other owners remain. Only returns to free_list when
        # the last owner releases. Primary in_use tag is dropped only when the
        # allocator (primary owner) is the one freed.
        freed = [pb for pb, rid in self.in_use.items() if rid == request_id]
        shared_touched = 0
        for pb in freed:
            self.in_use.pop(pb, None)
            rc = self._refcount.pop(pb, 1)
            owners = self._owners.pop(pb, {})
            # Decrement one alias reference for this request_id.
            count = owners.get(request_id, 1)
            if count <= 1:
                owners.pop(request_id, None)
                rc_after = rc - 1
            else:
                owners[request_id] = count - 1
                rc_after = rc - 1
            if not owners:
                self.free_list.append(pb)
            else:
                # still co-owned by another request (or same request with more aliases):
                # keep block live, restore bookkeeping under a remaining owner.
                remaining = next(iter(owners))
                self.in_use[pb] = remaining
                self._refcount[pb] = rc_after
                self._owners[pb] = owners
                shared_touched += 1
        # also release co-ownership on blocks where request_id is a secondary
        # owner (in_use tag held by a different request).
        for pb, owners in list(self._owners.items()):
            if request_id in owners and pb not in freed:
                count = owners.get(request_id, 1)
                if count <= 1:
                    owners.pop(request_id, None)
                else:
                    owners[request_id] = count - 1
                rc = self._refcount.get(pb, 1)
                if not owners:
                    self._owners.pop(pb, None)
                    self._refcount.pop(pb, None)
                    self.in_use.pop(pb, None)
                    self.free_list.append(pb)
                    freed.append(pb)
                else:
                    self._refcount[pb] = rc - 1
                shared_touched += 1
        if freed:
            self._last_access.pop(request_id, None)
        logger.info(
            "paged_kv pool free request=%s blocks_freed=%d shared_decremented=%d "
            "available=%d",
            request_id,
            len(freed),
            shared_touched,
            len(self.free_list),
        )
        return len(freed)

    def release_shared_reference(self, pb: int, request_id: str) -> bool:
        with self._lock:
            rc = self._refcount.get(pb, 0)
            owners = self._owners.get(pb, {})
            if rc <= 1 or request_id not in owners:
                logger.warning(
                    "paged_kv pool skip stale shared release phys=%d request=%s",
                    pb,
                    request_id,
                )
                return False
            # Decrement one alias reference for this request_id.
            count = owners.get(request_id, 0)
            if count <= 1:
                owners.pop(request_id, None)
            else:
                owners[request_id] = count - 1
            self._refcount[pb] = rc - 1
            if not owners:
                self._owners.pop(pb, None)
                self._refcount.pop(pb, None)
                self.in_use.pop(pb, None)
                self.free_list.append(pb)
            logger.debug(
                "paged_kv pool stale shared release phys=%d request=%s rc=%d",
                pb,
                request_id,
                self._refcount.get(pb, 0),
            )
            return True

    def free_block(self, pb: int, request_id: str | None = None) -> bool:
        # D6 (audit): single-block free used by FusionPagedRequestCache.trim /
        # state.setter so they no longer bypass the lock / refcount path by
        # mutating in_use + free_list directly. CoW-aware: if request_id is
        # given and the block is shared, only decrement that owner's share
        # (block stays live for remaining owners); only return to free_list
        # when the last owner releases.
        with self._lock:
            rc = self._refcount.get(pb, 0)
            if rc <= 0:
                logger.debug("paged_kv pool free_block phys=%d already free (skip)", pb)
                return False
            owners = self._owners.get(pb, {})
            if request_id is not None and request_id not in owners:
                logger.warning(
                    "paged_kv pool free_block owner mismatch phys=%d request=%s owners=%s; skip",
                    pb,
                    request_id,
                    sorted(owners.keys()),
                )
                return False
            if request_id is not None and owners and rc > 1:
                # Decrement the alias count for this request_id.
                count = owners.get(request_id, 0)
                if count <= 1:
                    owners.pop(request_id, None)
                else:
                    owners[request_id] = count - 1
                self._refcount[pb] = rc - 1
                if request_id not in owners and request_id == self.in_use.get(pb):
                    self.in_use[pb] = next(iter(owners)) if owners else None
                if not owners:
                    self._owners.pop(pb, None)
                    self._refcount.pop(pb, None)
                    self.in_use.pop(pb, None)
                    self.free_list.append(pb)
                logger.debug(
                    "paged_kv pool free_block phys=%d decremented rc=%d owners=%s",
                    pb,
                    self._refcount.get(pb, 0),
                    list(owners.keys()),
                )
                return True
            self.in_use.pop(pb, None)
            self._refcount.pop(pb, None)
            self._owners.pop(pb, None)
            self.free_list.append(pb)
            return True

    def available(self) -> int:
        with self._lock:
            return len(self.free_list)

    def _adapt_dtype(self, dtype: Any) -> None:
        if dtype == self.dtype:
            return
        with self._lock:
            if self.in_use:
                logger.warning(
                    "paged_kv pool cannot adapt dtype %s -> %s with blocks in_use; "
                    "keeping existing storage",
                    self.dtype,
                    dtype,
                )
                return
            logger.info(
                "paged_kv pool adapting dtype %s -> %s (model compute dtype)",
                self.dtype,
                dtype,
            )
            self.dtype = dtype
            self.keys_pool = mx.zeros(self.keys_pool.shape, dtype=dtype)
            self.values_pool = mx.zeros(self.values_pool.shape, dtype=dtype)

    def stats(self) -> dict:
        return {
            "cap": self.num_blocks,
            "available": self.available(),
            "in_use": len(self.in_use),
        }


class MergedPagedCacheView:
    # Batched view over B per-sequence FusionPagedRequestCache handles.
    # Maintains a SINGLE batched KV buffer (_bkeys/_bvalues) matching stock
    # BatchKVCache: one slice-assign + zero-copy view return per step — no
    # per-sequence loop, no concatenate. Left-padding aligns variable-length
    # sequences to the same write position. Constituents are kept for pool
    # management (block_table, free_all); their flat buffers are synced only
    # on extract (split to standalone generation).

    _bstep = 256

    def __init__(self, constituents: list | None = None):
        self.constituents: list = list(constituents) if constituents else []
        self._offset_override: int | None = None
        self._bkeys = None
        self._bvalues = None
        self._bidx: int = 0
        self._left_padding = None
        self._right_padding = None

    @property
    def pool(self):
        return self.constituents[0].pool if self.constituents else None

    @property
    def offset(self):
        if self._bkeys is not None:
            return self._bidx
        if self._offset_override is not None:
            return self._offset_override
        return max((c.offset for c in self.constituents), default=0)

    @offset.setter
    def offset(self, v):
        self._offset_override = v
        if self._bkeys is not None:
            self._bidx = v
        for c in self.constituents:
            c.offset = v

    def _build_batched(self, keys, values):
        B = len(self.constituents)
        offsets = [c.offset for c in self.constituents]
        max_off = max(offsets) if offsets else 0
        _, n_kv_heads, _, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        dt = keys.dtype
        left_padding = [max_off - o for o in offsets]
        self._left_padding = mx.array(left_padding)
        total = max_off + keys.shape[2]
        n_steps = (self._bstep + total - 1) // self._bstep
        cap = n_steps * self._bstep
        self._bkeys = mx.zeros((B, n_kv_heads, cap, k_head_dim), dtype=dt)
        self._bvalues = mx.zeros((B, n_kv_heads, cap, v_head_dim), dtype=dt)
        for i, c in enumerate(self.constituents):
            if c.offset <= 0:
                continue
            try:
                sk, sv = c.state
                length = sk.shape[2]
            except Exception as e:
                raise RuntimeError(
                    "paged_kv merged view cannot materialize positive history "
                    f"request={getattr(c, 'request_id', '?')} offset={c.offset}: {e}"
                ) from e
            if length < c.offset or sv.shape[2] < c.offset:
                raise RuntimeError(
                    "paged_kv merged view cannot materialize positive history "
                    f"request={getattr(c, 'request_id', '?')} offset={c.offset} "
                    f"state_lengths={length}/{sv.shape[2]}"
                )
            lp = left_padding[i]
            self._bkeys[i : i + 1, :, lp : lp + c.offset, :] = sk[..., : c.offset, :]
            self._bvalues[i : i + 1, :, lp : lp + c.offset, :] = sv[
                ..., : c.offset, :
            ]
        self._bidx = max_off
        logger.debug(
            "paged_kv _build_batched B=%d max_off=%d cap=%d left_pad=%s",
            B,
            max_off,
            cap,
            left_padding,
        )

    def _grow_batched(self, need, keys, values):
        _, n_kv_heads, _, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        dt = keys.dtype
        B = self._bkeys.shape[0]
        n_steps = (self._bstep + need - 1) // self._bstep
        cap = n_steps * self._bstep
        new_k = mx.zeros((B, n_kv_heads, cap, k_head_dim), dtype=dt)
        new_v = mx.zeros((B, n_kv_heads, cap, v_head_dim), dtype=dt)
        prev = self._bidx
        if prev > 0:
            new_k[..., :prev, :] = self._bkeys[..., :prev, :]
            new_v[..., :prev, :] = self._bvalues[..., :prev, :]
        self._bkeys = new_k
        self._bvalues = new_v

    def update_and_fetch(self, keys, values):
        B = keys.shape[0]
        if len(self.constituents) != B:
            raise RuntimeError(
                f"MergedPagedCacheView.update_and_fetch: batch mismatch "
                f"B={B} constituents={len(self.constituents)}"
            )
        if self._bkeys is None:
            self._build_batched(keys, values)
        prev = self._bidx
        add = keys.shape[2]
        if (prev + add) > self._bkeys.shape[2]:
            self._grow_batched(prev + add, keys, values)
        self._bkeys[..., prev : prev + add, :] = keys
        self._bvalues[..., prev : prev + add, :] = values
        self._bidx = prev + add
        return self._bkeys[..., : self._bidx, :], self._bvalues[..., : self._bidx, :]

    @property
    def state(self):
        if self._bkeys is not None:
            return (
                self._bkeys[..., : self._bidx, :],
                self._bvalues[..., : self._bidx, :],
            )
        if not self.constituents:
            d = 1
            return mx.zeros((1, 1, 0, d)), mx.zeros((1, 1, 0, d))
        states = [c.state for c in self.constituents]
        max_len = max(s[0].shape[-2] for s in states)
        k_head_dim = states[0][0].shape[-1]
        v_head_dim = states[0][1].shape[-1]
        n_kv_heads = states[0][0].shape[1]
        dt = states[0][0].dtype
        B = len(states)
        out_k = mx.zeros((B, n_kv_heads, max_len, k_head_dim), dtype=dt)
        out_v = mx.zeros((B, n_kv_heads, max_len, v_head_dim), dtype=dt)
        for i, (sk, sv) in enumerate(states):
            L = sk.shape[-2]
            out_k[i : i + 1, :, :L, :] = sk
            out_v[i : i + 1, :, :L, :] = sv
        return out_k, out_v

    @state.setter
    def state(self, v):
        if v is None or not self.constituents:
            return
        keys, values = v
        B = keys.shape[0]
        for i in range(min(B, len(self.constituents))):
            self.constituents[i].state = (
                keys[i : i + 1],
                values[i : i + 1],
            )

    @property
    def meta_state(self):
        return [getattr(c, "meta_state", None) for c in self.constituents]

    @meta_state.setter
    def meta_state(self, v):
        if not isinstance(v, (list, tuple)):
            return
        for i, ms in enumerate(v):
            if i < len(self.constituents):
                c = self.constituents[i]
                if hasattr(c, "meta_state"):
                    try:
                        c.meta_state = ms
                    except Exception:
                        pass

    def is_trimmable(self):
        return True

    def size(self):
        return self.offset

    def trim(self, n):
        if self._bkeys is not None:
            self._bidx = max(0, self._bidx - n)
        for c in self.constituents:
            try:
                c.trim(n)
            except Exception as e:
                logger.debug("MergedPagedCacheView.trim constituent failed: %s", e)
        return n

    def filter(self, keep):
        if not keep and self.constituents:
            self.clear()
            return
        retained = [self.constituents[i] for i in keep]
        retained_ids = {id(cache) for cache in retained}
        for cache in self.constituents:
            if id(cache) not in retained_ids:
                cache.clear()
        self.constituents = retained
        if self._bkeys is not None and self._left_padding is not None:
            keep_mx = mx.array(keep)
            self._bkeys = self._bkeys[keep_mx]
            self._bvalues = self._bvalues[keep_mx]
            self._left_padding = self._left_padding[keep_mx]
            min_lp = self._left_padding.min().item()
            if min_lp > 0:
                self._bkeys = self._bkeys[..., min_lp:, :]
                self._bvalues = self._bvalues[..., min_lp:, :]
                self._bidx -= min_lp
                self._left_padding = self._left_padding - min_lp

    def clear(self):
        for c in self.constituents:
            try:
                c.clear()
            except Exception as e:
                logger.debug("MergedPagedCacheView.clear constituent failed: %s", e)
        self.constituents = []
        self._offset_override = None
        self._bkeys = None
        self._bvalues = None
        self._bidx = 0
        self._left_padding = None
        self._right_padding = None

    def empty(self):
        if self._bkeys is not None:
            return self._bidx == 0
        return all(c.empty() for c in self.constituents) if self.constituents else True

    @property
    def nbytes(self):
        if self._bkeys is not None:
            return self._bkeys.nbytes + self._bvalues.nbytes
        return sum(c.nbytes for c in self.constituents)

    def free_all(self):
        freed = 0
        for c in self.constituents:
            try:
                freed += c.free_all()
            except Exception as e:
                logger.debug("MergedPagedCacheView.free_all constituent failed: %s", e)
        self.constituents = []
        self._offset_override = None
        self._bkeys = None
        self._bvalues = None
        self._bidx = 0
        self._left_padding = None
        self._right_padding = None
        return freed

    def make_mask(self, *args, **kwargs):
        if self._bkeys is not None and self._left_padding is not None:
            from mlx_lm.models.cache import create_causal_mask

            return_array = kwargs.pop("return_array", False)
            window_size = kwargs.pop("window_size", None)
            N = args[0] if args else kwargs.pop("N", 1)
            if N == 1:
                return None
            return create_causal_mask(
                N,
                offset=self._bidx,
                left_padding=self._left_padding,
                window_size=window_size,
            )
        from mlx_lm.models.cache import create_attention_mask

        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def _extend_batched(self, other):
        max_idx = max(self._bidx, other._bidx)
        L1 = self._bkeys.shape[2] if self._bkeys is not None else 0
        L2 = other._bkeys.shape[2] if other._bkeys is not None else 0
        max_size = max(L1, L2)
        H = self._bkeys.shape[1]
        Dk = self._bkeys.shape[3]
        Dv = self._bvalues.shape[3]

        def pad_buf(view):
            k, v = view._bkeys, view._bvalues
            Bv = k.shape[0]
            left = max_idx - view._bidx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pw = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, pw)
                v = mx.pad(v, pw)
            lp = view._left_padding + left
            return k, v, lp

        sk, sv, slp = pad_buf(self)
        ok, ov, olp = pad_buf(other)
        self._bkeys = mx.concatenate([sk, ok], axis=0)
        self._bvalues = mx.concatenate([sv, ov], axis=0)
        self._left_padding = mx.concatenate([slp, olp])
        self._bidx = max_idx

    def _extend_single(self, other):
        max_idx = max(self._bidx, other.offset)
        if other.offset > 0:
            try:
                other_k, other_v = other.state
                other_len = other_k.shape[2]
            except Exception as e:
                raise RuntimeError(
                    "paged_kv extend cannot materialize positive history "
                    f"request={getattr(other, 'request_id', '?')} "
                    f"offset={other.offset}: {e}"
                ) from e
            if other_len < other.offset or other_v.shape[2] < other.offset:
                raise RuntimeError(
                    "paged_kv extend cannot materialize positive history "
                    f"request={getattr(other, 'request_id', '?')} "
                    f"offset={other.offset} "
                    f"state_lengths={other_len}/{other_v.shape[2]}"
                )
        else:
            other_k, other_v = None, None
            other_len = 0
        L1 = self._bkeys.shape[2] if self._bkeys is not None else 0
        max_size = max(L1, max_idx, other_len)
        if self._bkeys is None:
            return
        H = self._bkeys.shape[1]
        Dk = self._bkeys.shape[3]
        Dv = self._bvalues.shape[3]
        dt = self._bkeys.dtype

        def pad_self():
            k, v = self._bkeys, self._bvalues
            left = max_idx - self._bidx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pw = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, pw)
                v = mx.pad(v, pw)
            lp = self._left_padding + left
            return k, v, lp

        def build_other():
            left = max_idx - other.offset
            right = max_size - other_len - left
            if right < 0:
                right = 0
            if other_k is not None and other_len > 0:
                pw = [(0, 0), (0, 0), (left, right), (0, 0)]
                nk = mx.pad(other_k[..., :other_len, :], pw)
                nv = mx.pad(other_v[..., :other_len, :], pw)
            else:
                nk = mx.zeros((1, H, max_size, Dk), dtype=dt)
                nv = mx.zeros((1, H, max_size, Dv), dtype=dt)
            olp = mx.array([left])
            return nk, nv, olp

        sk, sv, slp = pad_self()
        nk, nv, olp = build_other()
        self._bkeys = mx.concatenate([sk, nk], axis=0)
        self._bvalues = mx.concatenate([sv, nv], axis=0)
        self._left_padding = mx.concatenate([slp, olp])
        self._bidx = max_idx

    def extend(self, other):
        if isinstance(other, MergedPagedCacheView):
            if (
                self._bkeys is not None
                and other._bkeys is not None
                and self._left_padding is not None
                and other._left_padding is not None
            ):
                self._extend_batched(other)
            elif other._bkeys is not None:
                self._bkeys = other._bkeys
                self._bvalues = other._bvalues
                self._bidx = other._bidx
                self._left_padding = other._left_padding
            self.constituents.extend(other.constituents)
        elif other is not None:
            if self._bkeys is not None and self._left_padding is not None:
                self._extend_single(other)
            self.constituents.append(other)
        self._offset_override = None
        logger.debug(
            "MergedPagedCacheView.extend: n_constituents=%d bidx=%d " "bkeys_B=%s",
            len(self.constituents),
            self._bidx,
            self._bkeys.shape[0] if self._bkeys is not None else None,
        )

    def __deepcopy__(self, memo):
        import copy as _copy

        new = MergedPagedCacheView.__new__(MergedPagedCacheView)
        new.constituents = [_copy.deepcopy(c) for c in self.constituents]
        new._offset_override = self._offset_override
        new._right_padding = self._right_padding
        new._bkeys = self._bkeys
        new._bvalues = self._bvalues
        new._bidx = self._bidx
        new._left_padding = self._left_padding
        return new

    def extract(self, idx):
        c = self.constituents[idx]
        if self._bkeys is not None and self._left_padding is not None:
            lp = int(self._left_padding[idx].item())
            c._flat_keys = mx.contiguous(
                self._bkeys[idx : idx + 1, :, lp : self._bidx, :]
            )
            c._flat_values = mx.contiguous(
                self._bvalues[idx : idx + 1, :, lp : self._bidx, :]
            )
            if getattr(c.pool, "_cow_enabled", False):
                c.state = (c._flat_keys, c._flat_values)
            c.offset = self._bidx - lp
        return c

    def prepare(self, lengths=None, right_padding=None, **kwargs):
        self._right_padding = right_padding

    def finalize(self):
        rp = self._right_padding
        if rp is not None and self._bkeys is not None and max(rp) > 0:
            from mlx_lm.models.cache import dynamic_roll

            rp_arr = mx.array(rp)
            self._bkeys = dynamic_roll(self._bkeys, rp_arr[:, None], axis=2)
            self._bvalues = dynamic_roll(self._bvalues, rp_arr[:, None], axis=2)
            self._left_padding = self._left_padding + rp_arr
        elif rp is not None:
            for i, c in enumerate(self.constituents):
                if i < len(rp) and rp[i] > 0:
                    c.offset -= rp[i]
        self._right_padding = None

    def to_quantized(self, *args, **kwargs):
        raise NotImplementedError(
            "MergedPagedCacheView.to_quantized not supported "
            "(pool paged-KV is non-quantized)"
        )

    def stats(self) -> dict:
        return {
            "merged": True,
            "n_constituents": len(self.constituents),
            "offset": self.offset,
            "batched": self._bkeys is not None,
            "constituent_stats": [c.stats() for c in self.constituents],
        }


class FusionPagedRequestCache:
    def __init__(self, pool: FusionPagedKVPool, request_id: str):
        self.pool = pool
        self.request_id = request_id
        self.block_table: list[int] = []
        self.offset: int = 0
        self._n_kv_heads: int = pool.n_kv_heads
        self._k_head_dim: int = pool.k_head_dim
        self._v_head_dim: int = pool.v_head_dim
        self._dtype: Any = pool.dtype
        self._B: int = 1
        self._is_merged: bool = False
        self._merged_keys: mx.array | None = None
        self._merged_values: mx.array | None = None
        self._merged_padding: list[int] = []
        # Flat contiguous buffer for fast fetch (mirrors stock KVCache).
        # Pre-allocated in chunks of _flat_step (256, same as stock KVCache).
        # Written in parallel with pool slabs so CoW donation still works.
        # The fetch returns a VIEW of this buffer (zero-cost, like stock)
        # instead of concatenating pool slabs every step (5-7x overhead).
        self._flat_keys: mx.array | None = None
        self._flat_values: mx.array | None = None
        self._flat_step: int = 256

    def _logical_to_block(self, logical_pos: int) -> int:
        return logical_pos // self.pool.block_size

    def _pos_in_block(self, logical_pos: int) -> int:
        return logical_pos % self.pool.block_size

    def _has_shared_blocks(self) -> bool:
        if not self.block_table:
            return False
        rc = self.pool._refcount
        return any(rc.get(pb, 1) > 1 for pb in self.block_table)

    def update_and_fetch(self, keys, values):
        if self._is_merged:
            raise RuntimeError("cannot update a merged FusionPagedRequestCache")
        B, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        dtype = keys.dtype
        if dtype != self.pool.dtype:
            self.pool._adapt_dtype(dtype)
        self._B = B
        self._n_kv_heads = n_kv_heads
        self._k_head_dim = k_head_dim
        self._v_head_dim = v_head_dim
        self._dtype = dtype

        prev = self.offset
        end = prev + num_steps

        # --- Flat buffer path (like stock KVCache) ---
        # Pre-allocate in chunks of _flat_step, slice-write, return view.
        # This replaces the per-step mx.concatenate of pool slabs (5-7x
        # overhead) with a zero-cost view return, matching stock KVCache.
        if self._flat_keys is None or end > self._flat_keys.shape[2]:
            n_steps = (self._flat_step + num_steps - 1) // self._flat_step
            k_shape = (B, n_kv_heads, n_steps * self._flat_step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self._flat_step, v_head_dim)
            new_k = mx.zeros(k_shape, dtype=dtype)
            new_v = mx.zeros(v_shape, dtype=dtype)
            if self._flat_keys is not None:
                self._flat_keys = mx.concatenate(
                    [self._flat_keys[..., :prev, :], new_k], axis=2
                )
                self._flat_values = mx.concatenate(
                    [self._flat_values[..., :prev, :], new_v], axis=2
                )
            else:
                self._flat_keys, self._flat_values = new_k, new_v

        self._flat_keys[..., prev:end, :] = keys
        self._flat_values[..., prev:end, :] = values

        # --- Pool slab path (only when CoW donation is active) ---
        # Pool slabs are only needed for cross-request CoW donation
        # (refcount-share of GPU blocks). When CoW is OFF (no binder),
        # the flat buffer is the sole KV store — skipping pool slab
        # writes + block alloc eliminates all pool overhead, making the
        # non-CoW path identical to stock KVCache perf.
        if not getattr(self.pool, "_cow_enabled", False):
            self.offset = end
            return self._flat_keys[..., :end, :], self._flat_values[..., :end, :]

        first_block = self._logical_to_block(prev)
        last_block = self._logical_to_block(end - 1)
        if num_steps <= 2:
            logger.debug(
                "paged_kv UF req=%s prev=%d end=%d nsteps=%d bt_len=%d",
                self.request_id,
                prev,
                end,
                num_steps,
                len(self.block_table),
            )

        allocated_this_call: list[int] = []
        try:
            for lb in range(first_block, last_block + 1):
                while len(self.block_table) <= lb:
                    pb = self.pool.alloc_block(self.request_id)
                    self.block_table.append(pb)
                    allocated_this_call.append(pb)
                    logger.debug(
                        "paged_kv request=%s block_table grow lb=%d pb=%d",
                        self.request_id,
                        lb,
                        pb,
                    )

            for lb in range(first_block, last_block + 1):
                block_start_logical = lb * self.pool.block_size
                block_end_logical = block_start_logical + self.pool.block_size
                s_start = max(prev, block_start_logical) - prev
                s_end = min(end, block_end_logical) - prev
                n = s_end - s_start
                if n <= 0:
                    continue
                pb = self.block_table[lb]
                pos_start = self._pos_in_block(max(prev, block_start_logical))
                self.pool.keys_pool[pb, ..., pos_start : pos_start + n, :] = keys[
                    ..., s_start:s_end, :
                ]
                self.pool.values_pool[pb, ..., pos_start : pos_start + n, :] = values[
                    ..., s_start:s_end, :
                ]
        except Exception:
            while self.block_table and self.block_table[-1] in allocated_this_call:
                pb = self.block_table.pop()
                self.pool.free_block(pb, self.request_id)
            logger.warning(
                "paged_kv update_and_fetch rolled back %d blocks for request=%s "
                "after alloc/write failure (offset unchanged at %d)",
                len(allocated_this_call),
                self.request_id,
                self.offset,
            )
            raise
        finally:
            self._block_table_len_before = len(self.block_table)

        self.offset = end
        if self._has_shared_blocks():
            try:
                mx.eval(self._flat_keys[..., :end], self._flat_values[..., :end])
            except Exception:
                pass
        return self._flat_keys[..., :end, :], self._flat_values[..., :end, :]

    def _fetch_logical(self, length: int):
        if self._is_merged:
            return self._merged_keys, self._merged_values
        num_full = length // self.pool.block_size
        rem = length % self.pool.block_size
        k_parts = []
        v_parts = []
        for lb in range(num_full):
            pb = self.block_table[lb]
            k_parts.append(self.pool.keys_pool[pb])
            v_parts.append(self.pool.values_pool[pb])
        if rem:
            lb = num_full
            if lb < len(self.block_table):
                pb = self.block_table[lb]
                k_parts.append(self.pool.keys_pool[pb, ..., :rem, :])
                v_parts.append(self.pool.values_pool[pb, ..., :rem, :])
        if not k_parts:
            d = self._k_head_dim if self._k_head_dim else 1
            empty = mx.zeros((1, 1, 0, d), dtype=self._dtype)
            return empty, empty
        all_k = mx.concatenate(k_parts, axis=-2) if len(k_parts) > 1 else k_parts[0]
        all_v = mx.concatenate(v_parts, axis=-2) if len(v_parts) > 1 else v_parts[0]
        return all_k, all_v

    def __deepcopy__(self, memo):
        # mlx_lm BatchGenerator._copy() deepcopies prompt_cache on every
        # split() (prefill->generation transition). The pool is a shared
        # singleton with an unpicklable mlx.core.Dtype, and MUST stay shared.
        #
        # SHARE (not move) flat buffer + block_table. MLX arrays are
        # immutable — slice-assignment creates a new array, so each party
        # gets copy-on-write semantics. After split().filter(), the two
        # parties hold disjoint constituent sets, so freeing one party's
        # blocks never touches the other's. The prior adopt (move) pattern
        # null'd the original's flat buffer, which corrupted non-split
        # constituents when variable-length prompts caused partial splits
        # (the scheduler gate masked this by forcing all-split). With the
        # gate removed, sharing is required for correctness.
        cls = self.__class__
        new = cls.__new__(cls)
        new.pool = self.pool
        new.request_id = self.request_id
        new._registry_generation = getattr(self, "_registry_generation", None)
        new.offset = self.offset
        new._n_kv_heads = self._n_kv_heads
        new._k_head_dim = self._k_head_dim
        new._v_head_dim = self._v_head_dim
        new._dtype = self._dtype
        new._B = self._B
        new._is_merged = False
        new._merged_keys = None
        new._merged_values = None
        new._merged_padding = []
        new._block_table_len_before = getattr(self, "_block_table_len_before", 0)
        new._flat_step = getattr(self, "_flat_step", 256)
        new._flat_keys = self._flat_keys
        new._flat_values = self._flat_values
        new.block_table = list(self.block_table)
        for block in new.block_table:
            self.pool.share_block(self.request_id, block)
        logger.debug(
            "paged_kv __deepcopy__ share req=%s blocks=%d",
            self.request_id,
            len(new.block_table),
        )
        return new

    def extract(self, idx):
        # mlx_lm BatchGenerator.extract_cache calls c.extract(idx). A
        # per-sequence FusionPagedRequestCache is already single-sequence
        # (B=1), so extract(0) returns self; idx!=0 is invalid.
        return self

    def prepare(self, lengths=None, right_padding=None, **kwargs):
        # mlx_lm calls prepare for batched padding. Per-sequence B=1 cache
        # needs no padding prep.
        pass

    def filter(self, keep):
        # mlx_lm BatchGenerator.filter reindexes the batch dim. For B==1 the
        # only keep is [0] (no-op) or [] (caller should clear instead). B>1
        # batched filter would require reorganizing the batch dim across
        # every allocated slab, which this paged-KV batched model does not
        # support — fail visibly rather than silently corrupt.
        if not keep:
            return
        if len(keep) == self._B and list(keep) == list(range(self._B)):
            return
        raise RuntimeError(
            f"FusionPagedRequestCache.filter: batched reindex not supported "
            f"(B={self._B}, keep={keep}); paged-KV pool mode requires B=1 "
            f"per cache (non-batched continuous batching)"
        )

    def clear(self):
        # mlx_lm calls clear() when all sequences leave the batch. Free ONLY
        # this cache's own block_table blocks (instance-scoped via free_block),
        # NOT pool.free_request(request_id) — all 28 layer caches of one
        # request share request_id, so free_request would free every layer's
        # blocks mid-generation and corrupt the live peers (D9: phys collision
        # from stale block_table referencing freed-then-reallocated slabs).
        if self.offset > 0 or self.block_table:
            logger.debug(
                "paged_kv clear req=%s offset=%d bt_len=%d",
                self.request_id,
                self.offset,
                len(self.block_table),
            )
        for pb in self.block_table:
            try:
                self.pool.free_block(pb, self.request_id)
            except Exception as e:
                logger.debug("paged_kv clear free_block phys=%d failed: %s", pb, e)
        self.block_table = []
        self.offset = 0
        self._is_merged = False
        self._merged_keys = None
        self._merged_values = None
        self._flat_keys = None
        self._flat_values = None

    @property
    def state(self):
        if self._is_merged:
            return self._merged_keys, self._merged_values
        if self._flat_keys is not None:
            return (
                self._flat_keys[..., : self.offset, :],
                self._flat_values[..., : self.offset, :],
            )
        return self._fetch_logical(self.offset)

    @state.setter
    def state(self, v):
        if self._is_merged:
            raise RuntimeError("cannot set state on a merged FusionPagedRequestCache")
        keys, values = v
        if keys is None:
            return
        B, n_kv_heads, length, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        self._B = B
        self._n_kv_heads = n_kv_heads
        self._k_head_dim = k_head_dim
        self._v_head_dim = v_head_dim
        self._dtype = keys.dtype
        # Build replacement ownership before touching the old history. An
        # exhausted pool must leave the caller's valid cache unchanged.
        num_blocks_needed = (length + self.pool.block_size - 1) // self.pool.block_size
        new_blocks: list[int] = []
        try:
            for _ in range(num_blocks_needed):
                new_blocks.append(
                    self.pool.alloc_block(
                        self.request_id,
                        active_ids=(self.pool._active_ids or set()) | {self.request_id},
                    )
                )
            for lb, pb in enumerate(new_blocks):
                block_start_logical = lb * self.pool.block_size
                block_end_logical = block_start_logical + self.pool.block_size
                s_start = max(0, block_start_logical)
                s_end = min(length, block_end_logical)
                n = s_end - s_start
                if n <= 0:
                    continue
                pos_start = self._pos_in_block(max(0, block_start_logical))
                self.pool.keys_pool[pb, ..., pos_start : pos_start + n, :] = keys[
                    ..., s_start:s_end, :
                ]
                self.pool.values_pool[pb, ..., pos_start : pos_start + n, :] = values[
                    ..., s_start:s_end, :
                ]
            # Populate flat buffer from incoming state (for fast fetch).
            n_steps = (self._flat_step + length - 1) // self._flat_step
            k_shape = (B, n_kv_heads, n_steps * self._flat_step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self._flat_step, v_head_dim)
            new_flat_keys = mx.zeros(k_shape, dtype=keys.dtype)
            new_flat_values = mx.zeros(v_shape, dtype=values.dtype)
            new_flat_keys[..., :length, :] = keys
            new_flat_values[..., :length, :] = values
        except Exception:
            for pb in new_blocks:
                self.pool.free_block(pb, self.request_id)
            logger.warning(
                "paged_kv state replacement rolled back request=%s length=%d",
                self.request_id,
                length,
            )
            raise
        for pb in self.block_table:
            self.pool.free_block(pb, self.request_id)
        self.block_table = new_blocks
        self._flat_keys = new_flat_keys
        self._flat_values = new_flat_values
        self.offset = length

    @property
    def meta_state(self):
        return ",".join(
            map(str, (self.offset, self.pool.block_size, self.pool.num_blocks))
        )

    @meta_state.setter
    def meta_state(self, v):
        logger.warning(
            "meta_state setter not supported on shared-pool "
            "FusionPagedRequestCache (request=%s); pool geometry is fixed",
            self.request_id,
        )
        raise NotImplementedError(
            "meta_state setter not supported on shared-pool " "FusionPagedRequestCache"
        )

    def is_trimmable(self):
        return True

    def size(self):
        return self.offset

    def trim(self, n):
        if self._is_merged:
            raise RuntimeError("cannot trim a merged FusionPagedRequestCache")
        n = min(self.offset, n)
        self.offset -= n
        new_num_blocks = (
            self.offset + self.pool.block_size - 1
        ) // self.pool.block_size
        # D6 (audit): route through pool.free_block so the pool's lock +
        # bookkeeping stay consistent. The prior code mutated
        # pool.in_use / pool.free_list directly, bypassing the lock and
        # (if CoW were routed through the pool) the refcount path.
        while len(self.block_table) > new_num_blocks:
            pb = self.block_table.pop()
            self.pool.free_block(pb, self.request_id)
        return n

    def empty(self):
        return self.offset == 0 and not self.block_table

    @property
    def nbytes(self):
        if self._is_merged:
            return self._merged_keys.nbytes + self._merged_values.nbytes
        return len(self.block_table) * (
            self.pool.keys_pool[0].nbytes + self.pool.values_pool[0].nbytes
        )

    def free_all(self) -> int:
        if self._is_merged:
            freed = 0
            self._merged_keys = None
            self._merged_values = None
            self._is_merged = False
            self.offset = 0
            return freed
        # D9: instance-scoped free — free ONLY this cache's block_table blocks.
        # pool.free_request(request_id) would free every layer cache sharing
        # this request_id (all 28 layers of one request), corrupting live peers
        # when free_all is called mid-generation on a single layer.
        freed = 0
        for pb in self.block_table:
            try:
                if self.pool.free_block(pb, self.request_id):
                    freed += 1
            except Exception as e:
                logger.debug("paged_kv free_all free_block phys=%d failed: %s", pb, e)
        self.block_table = []
        self.offset = 0
        self._flat_keys = None
        self._flat_values = None
        return freed

    def make_mask(self, *args, **kwargs):
        from mlx_lm.models.cache import create_attention_mask

        return create_attention_mask(*args, offset=self.offset, **kwargs)

    @classmethod
    def merge(cls, caches):
        # Return a writable batched VIEW over the per-sequence caches, NOT a
        # read-only materialized snapshot. mlx_lm runs update_and_fetch on
        # the merged cache during generation (after split); the view
        # delegates per-sequence so appends land in the right slab. The old
        # materialized-snapshot path (_is_merged=True) crashed on the first
        # generation append. filter/split reindex the constituent list.
        if not caches:
            return MergedPagedCacheView([])
        if len(caches) == 1:
            return caches[0]
        view = MergedPagedCacheView(list(caches))
        logger.info(
            "paged_kv merge(view): B=%d offsets=%s",
            len(caches),
            [c.offset for c in caches],
        )
        return view

    def stats(self) -> dict:
        return {
            "request_id": self.request_id,
            "offset": self.offset,
            "blocks_used": len(self.block_table),
            "block_size": self.pool.block_size,
            "pool_available": self.pool.available(),
            "is_merged": self._is_merged,
        }


__all__ = ["FusionPagedKVPool", "FusionPagedRequestCache"]
