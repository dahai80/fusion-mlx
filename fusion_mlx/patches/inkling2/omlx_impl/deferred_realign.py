# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import logging
import threading

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache as LMBatchKVCache

from .kv_roll import _roll_logical_prefix

logger = logging.getLogger(__name__)

TAIL = "_omlx_tail"
MARK = "_omlx_tail_ok"
REALIGN_ALL = "_omlx_realign_all"
_PENDING = "_omlx_pending_tail"
_MAX_TAIL = 8
_state = threading.local()
_PATCHED = False


def tails(cache):
    t = getattr(cache, "__dict__", {}).get(TAIL)
    return t if t and any(t) else None


def _get_kv_buffers(cache):
    if "_keys" in cache.__dict__:
        return cache._keys, cache._values, True
    return cache.keys, cache.values, False


def _set_kv_buffers(cache, keys, values, uses_private: bool) -> None:
    if uses_private:
        cache._keys = keys
        cache._values = values
    else:
        cache.keys = keys
        cache.values = values


def realign(cache) -> None:
    t = cache.__dict__.pop(TAIL, None)
    if not t or not any(t):
        return
    if hasattr(cache, "_settle_extracts"):
        cache._settle_extracts()
    keys, values, uses_private = _get_kv_buffers(cache)
    if keys is None or values is None:
        return
    width = (
        cache._logical_width()
        if hasattr(cache, "_logical_width")
        else int(keys.shape[2])
    )
    spare = int(keys.shape[0]) - len(t)
    dtype = cache.left_padding.dtype
    shifts = mx.array(t + [0] * max(0, spare), dtype=dtype)[:, None]
    new_k = _roll_logical_prefix(keys, shifts, width, axis=2, max_shift=max(t))
    new_v = _roll_logical_prefix(values, shifts, width, axis=2, max_shift=max(t))
    _set_kv_buffers(cache, new_k, new_v, uses_private)
    cache.left_padding = cache.left_padding + mx.array(t, dtype=dtype)


def realign_all(cache) -> None:
    realign(cache)
    cache.__dict__[REALIGN_ALL] = True


def _internal() -> bool:
    return getattr(_state, "internal", False)


@contextlib.contextmanager
def verifying():
    prev = getattr(_state, "verify", False)
    _state.verify = True
    try:
        yield
    finally:
        _state.verify = prev


def in_verify() -> bool:
    return getattr(_state, "verify", False)


def _wrap_class(cls) -> None:
    if getattr(cls, "_fusion_deferred_realign_patched", False):
        return
    orig_update = cls.update_and_fetch
    orig_prepare = cls.prepare
    orig_finalize = cls.finalize

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if (
            right_padding is not None
            and getattr(_state, "defer", False)
            and self.__dict__.get(MARK)
            and max(right_padding) > 0
            and left_padding is None
        ):
            self.__dict__[_PENDING] = [int(p) for p in right_padding]
        return orig_prepare(
            self,
            left_padding=left_padding,
            lengths=lengths,
            right_padding=right_padding,
        )

    def finalize(self):
        pending = self.__dict__.pop(_PENDING, None)
        keys, _, _ = _get_kv_buffers(self)
        if pending is None or self._right_padding is None or keys is None:
            return orig_finalize(self)
        self.offset = self.offset - self._right_padding
        self._right_padding = None
        prior = self.__dict__.get(TAIL) or [0] * len(pending)
        self.__dict__[TAIL] = [a + b for a, b in zip(prior, pending)]
        if max(self.__dict__[TAIL]) > _MAX_TAIL:
            realign(self)

    def update_and_fetch(self, keys, values):
        t = tails(self)
        if t is None:
            return orig_update(self, keys, values)
        if len(t) != int(keys.shape[0]):
            realign(self)
            return orig_update(self, keys, values)
        _state.internal = True
        try:
            if hasattr(self, "_settle_extracts") and self.__dict__.get("_extracts"):
                self._settle_extracts()
            prev = self._idx
            length = int(keys.shape[2])
            buf_k, buf_v, uses_private = _get_kv_buffers(self)
            width = (
                self._logical_width()
                if hasattr(self, "_logical_width")
                else (0 if buf_k is None else int(buf_k.shape[2]))
            )
            if buf_k is None or (prev + length) > width:
                b, n_kv_heads, _, k_head_dim = keys.shape
                v_head_dim = values.shape[3]
                n_steps = (self.step + length - 1) // self.step
                new_k = mx.zeros(
                    (b, n_kv_heads, n_steps * self.step, k_head_dim), keys.dtype
                )
                new_v = mx.zeros(
                    (b, n_kv_heads, n_steps * self.step, v_head_dim), values.dtype
                )
                if buf_k is not None:
                    if prev % self.step != 0:
                        buf_k = buf_k[..., :prev, :]
                        buf_v = buf_v[..., :prev, :]
                    buf_k = mx.concatenate([buf_k, new_k], axis=2)
                    buf_v = mx.concatenate([buf_v, new_v], axis=2)
                else:
                    buf_k, buf_v = new_k, new_v
                _set_kv_buffers(self, buf_k, buf_v, uses_private)
            self.offset = self.offset + length
            self._idx += length
            for row, tail in enumerate(t):
                start = prev - tail
                buf_k[row : row + 1, :, start : start + length, :] = keys[
                    row : row + 1
                ]
                buf_v[row : row + 1, :, start : start + length, :] = values[
                    row : row + 1
                ]
            _set_kv_buffers(self, buf_k, buf_v, uses_private)
            return buf_k[..., : self._idx, :], buf_v[..., : self._idx, :]
        finally:
            _state.internal = False

    cls.prepare = prepare
    cls.finalize = finalize
    cls.update_and_fetch = update_and_fetch

    for name in ("filter", "extend", "extract"):
        if not hasattr(cls, name):
            continue
        orig = getattr(cls, name)

        def foreign(self, *args, _orig=orig, **kwargs):
            realign(self)
            return _orig(self, *args, **kwargs)

        setattr(cls, name, foreign)

    if hasattr(cls, "keys_and_values"):
        orig_kv = cls.keys_and_values

        def guarded_kv(self):
            if not _internal() and tails(self):
                realign(self)
            return orig_kv(self)

        cls.keys_and_values = guarded_kv

    if hasattr(cls, "state") and isinstance(cls.state, property):
        orig_state = cls.state

        def state_getter(self):
            if not _internal() and tails(self):
                realign(self)
            return orig_state.fget(self)

        cls.state = property(state_getter, orig_state.fset)

    cls._fusion_deferred_realign_patched = True


def apply_qwen35_deferred_realign_patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return False
    classes = [LMBatchKVCache]
    try:
        from mlx_vlm.models.cache import BatchKVCache as VLMBatchKVCache

        if VLMBatchKVCache is not LMBatchKVCache:
            classes.append(VLMBatchKVCache)
    except Exception:
        pass
    for cls in classes:
        _wrap_class(cls)
    _PATCHED = True
    logger.info("deferred ragged-rollback realignment patch applied")
    return True
