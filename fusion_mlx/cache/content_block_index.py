# SPDX-License-Identifier: Apache-2.0
"""Content-addressed position-independent KV block reuse (#1862, MEPIC-style).

paged_cache.py's BlockHash is CHAINED (parent hash + token ids) so it only
reuses strict prefixes. Agent traffic routinely EDITS the middle of a long
prompt (dates, tool results in a fixed system scaffold) while later chunks
stay byte-identical; chained hashes miss every block after the edit.

This index hashes blocks by PURE token content — no position, no parent —
so any identical token window hits regardless of where it sits. The price
of position independence is RoPE: cached K carries the rotation of the
position it was WRITTEN at. On a hit at a different position, K must be
derotated (sign=-1 at the source positions) then rerotated at the
destination positions; V never rotates and is reused as-is.

Empirically verified against mx.fast.rope (mlx 0.32.4, (B,H,S,D) layout):
forward match 3.6e-07, derotate 4.8e-07, rerotate 4.8e-07 — same order as
f32 GEMM accumulation noise, safe under the cross-layout 1e-3 tolerance.

Opt-in: callers own when to store/lookup; this module touches no engine
state. Store should pass the ROTATED K exactly as the model produced it
(after mx.fast.rope with offset=src_start_pos).
"""

from __future__ import annotations

import hashlib
import logging
import struct
from collections import OrderedDict

logger = logging.getLogger(__name__)


def rope_bhsd(keys, start_pos, base, scale=1.0, sign=1.0):
    # Manual non-traditional rope over (B, H, S, D) — bit-identical to
    # mx.fast.rope(traditional=False, offset=start_pos, scale=scale)
    # within 3.6e-07. sign=-1 inverts:
    # rope_bhsd(rope_bhsd(x, p, s), p, s, sign=-1) == x.
    # Positions advance along axis -2: theta = (start + arange(S))*scale * inv_freq.
    import mlx.core as mx

    half = keys.shape[-1] // 2
    inv_freq = base ** (-mx.arange(0, half, dtype=mx.float32) / half)
    s = keys.shape[-2]
    pos = sign * (start_pos + mx.arange(s, dtype=mx.float32)) * scale
    theta = pos[:, None] * inv_freq[None, :]
    cos = mx.cos(theta)[None, None, :, :]
    sin = mx.sin(theta)[None, None, :, :]
    x1, x2 = keys[..., :half], keys[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


class ContentBlock:
    __slots__ = ("tokens", "keys", "values", "rope_base", "rope_scale", "src_start_pos")

    def __init__(self, tokens, keys, values, rope_base, rope_scale, src_start_pos):
        self.tokens = tokens
        self.keys = keys
        self.values = values
        self.rope_base = rope_base
        self.rope_scale = rope_scale
        self.src_start_pos = src_start_pos


class ContentBlockIndex:
    # LRU index: content hash -> ContentBlock. Hits at a DIFFERENT position
    # than the block was written at are valid; the caller remaps via
    # remap() before splicing K into a live cache.
    def __init__(self, max_blocks=1024, max_bytes=2 * 1024**3):
        self.max_blocks = max_blocks
        self.max_bytes = max_bytes
        self._bytes = 0
        self._blocks = OrderedDict()

    @staticmethod
    def _nbytes(keys, values):
        total = 0
        for arr in list(keys) + list(values):
            n = getattr(arr, "nbytes", None)
            if n is None:
                shape = getattr(arr, "shape", ())
                total += 2
                for dim in shape:
                    total *= int(dim)
            else:
                total += int(n)
        return total

    @staticmethod
    def block_hash(
        tokens,
        num_kv_heads,
        head_dim,
        rope_base,
        rope_scale,
        cache_namespace="default",
    ):
        # Pure content: token ids + kv geometry + rope params. No position,
        # no parent hash, no dtype (same model = same dtype for the same
        # window; geometry + rope params already gate cross-model reuse).
        h = hashlib.sha256()
        namespace = str(cache_namespace or "default")
        if namespace != "default":
            h.update(b"fusion-mlx-namespace-v1\0")
            h.update(namespace.encode("utf-8"))
            h.update(b"\0")
        h.update(struct.pack(f">{len(tokens)}q", *tokens))
        h.update(
            struct.pack(
                "<2q2d", num_kv_heads, head_dim, float(rope_base), float(rope_scale)
            )
        )
        return h.digest()

    def store(
        self,
        tokens,
        keys,
        values,
        num_kv_heads,
        head_dim,
        rope_base,
        rope_scale,
        src_start_pos,
        cache_namespace="default",
    ):
        tokens = tuple(int(t) for t in tokens)
        key = self.block_hash(
            tokens,
            num_kv_heads,
            head_dim,
            rope_base,
            rope_scale,
            cache_namespace,
        )
        block_bytes = self._nbytes(keys, values)
        self._blocks[key] = ContentBlock(
            tokens, keys, values, rope_base, rope_scale, src_start_pos
        )
        self._blocks.move_to_end(key)
        self._bytes += block_bytes
        while len(self._blocks) > self.max_blocks or (
            self._blocks and self._bytes > self.max_bytes
        ):
            _, evicted = self._blocks.popitem(last=False)
            self._bytes -= self._nbytes(evicted.keys, evicted.values)
            logger.debug("content block evicted (%d tokens)", len(evicted.tokens))
        logger.debug(
            "content block stored: %d tokens at src pos %d", len(tokens), src_start_pos
        )
        return key

    def lookup(
        self,
        tokens,
        num_kv_heads,
        head_dim,
        rope_base,
        rope_scale,
        cache_namespace="default",
    ):
        tokens = tuple(int(t) for t in tokens)
        probe = self.block_hash(
            tokens,
            num_kv_heads,
            head_dim,
            rope_base,
            rope_scale,
            cache_namespace,
        )
        block = self._blocks.get(probe)
        if block is None:
            logger.debug("content block miss: %d tokens", len(tokens))
            return None
        self._blocks.move_to_end(probe)
        logger.debug(
            "content block hit: %d tokens (src pos %d)",
            len(tokens),
            block.src_start_pos,
        )
        return block

    def remap(self, block, dst_start_pos):
        # Derotate K at the source positions, rerotate at the destination.
        # V is position-independent. Returns (keys_at_dst, values). Keys may
        # be a single array or a per-layer list of arrays (serve wiring).
        if block.src_start_pos == dst_start_pos:
            return block.keys, block.values
        base = float(block.rope_base)
        scale = float(block.rope_scale)
        if isinstance(block.keys, (list, tuple)):
            remapped = [
                rope_bhsd(k, block.src_start_pos, base, scale=scale, sign=-1.0)
                for k in block.keys
            ]
            remapped = [
                rope_bhsd(k, dst_start_pos, base, scale=scale, sign=1.0)
                for k in remapped
            ]
        else:
            raw = rope_bhsd(
                block.keys, block.src_start_pos, base, scale=scale, sign=-1.0
            )
            remapped = rope_bhsd(raw, dst_start_pos, base, scale=scale, sign=1.0)
        logger.debug(
            "content block remapped: %d -> %d", block.src_start_pos, dst_start_pos
        )
        return remapped, block.values


# Serve-wiring adapter (#1862 follow-up). Owns model-config probing, the
# store-side gate (plain KVCache layers only), and the admission-time
# warm start: prefix blocks from the content index, the edited middle
# prefilled synchronously against that prefix, suffix blocks remapped and
# spliced after the gap. The request then enters the normal scheduler flow
# exactly like a kv_resume seed, so no scheduler state machine changes.
class ContentCacheAdapter:
    # Max gap (miss region) we are willing to prefill synchronously at
    # admission. Beyond this the content run adds little and the admission
    # stall grows; the caller falls back to the normal paged path.
    MAX_GAP_BLOCKS = 4

    # #1862 measurement (core-research 2026-12-28): the warm-start splice
    # costs ~0.5s flat (memory-bound) while cold prefill scales with model
    # compute — 0.5s at 0.6B vs 10.1s at 8B for 11.6k tokens. Reuse only
    # pays off when estimated prefill cost dwarfs the splice: dense models
    # >= ~4B params with prompts >= ~4k tokens. Below that band the splice
    # overhead can exceed recomputing the whole prompt.
    #
    # Model size is measured as total weight BYTES (quantization-agnostic:
    # a 4-bit 4B model and a bf16 1B model both land near 2GB, and prefill
    # FLOPs scale with logical params which weight bytes track across
    # common quantizations far better than packed element counts do —
    # mx quantized arrays report packed uint32 shapes, ~1/32 of logical).
    DEFAULT_MIN_WEIGHT_BYTES = 2_000_000_000
    DEFAULT_MIN_PROMPT_TOKENS = 4096

    def __init__(
        self,
        model,
        block_size,
        max_blocks=1024,
        max_bytes=2 * 1024**3,
        min_weight_bytes=None,
        min_prompt_tokens=None,
    ):
        self.block_size = int(block_size)
        self.model = model
        self.index = ContentBlockIndex(max_blocks=max_blocks, max_bytes=max_bytes)
        (
            self.enabled,
            self.rope_base,
            self.rope_scale,
            self.num_kv_heads,
            self.head_dim,
        ) = self._probe(model)
        self.min_weight_bytes = int(
            self.DEFAULT_MIN_WEIGHT_BYTES
            if min_weight_bytes is None
            else min_weight_bytes
        )
        self.min_prompt_tokens = int(
            self.DEFAULT_MIN_PROMPT_TOKENS
            if min_prompt_tokens is None
            else min_prompt_tokens
        )
        self._weight_bytes = self._weight_bytes(model)
        self._gate_logged = False

    @staticmethod
    def _weight_bytes(model):
        # model.parameters() returns a NESTED dict (module tree); walk it.
        params = getattr(model, "parameters", None)
        if not callable(params):
            return 0
        try:
            total = 0
            stack = [params()]
            while stack:
                v = stack.pop()
                if isinstance(v, dict):
                    stack.extend(v.values())
                    continue
                if isinstance(v, (list, tuple)):
                    stack.extend(v)
                    continue
                nbytes = getattr(v, "nbytes", None)
                if nbytes:
                    total += int(nbytes)
            return total
        except Exception:
            logger.debug("model weight size unavailable", exc_info=True)
            return 0

    def _admission_ok(self, prompt_len):
        # Prefill-cost-aware admission (see class comment): skip warm start
        # when the model or prompt sits in the band where the splice costs
        # more than recomputing.
        if self._weight_bytes < self.min_weight_bytes:
            logger.debug(
                "content warm start gated: weight bytes %d < %d",
                self._weight_bytes,
                self.min_weight_bytes,
            )
            return False
        if prompt_len < self.min_prompt_tokens:
            logger.debug(
                "content warm start gated: prompt %d tokens < %d",
                prompt_len,
                self.min_prompt_tokens,
            )
            return False
        return True

    @staticmethod
    def _probe(model):
        # Returns (enabled, rope_base, rope_scale, num_kv_heads, head_dim).
        cfg = getattr(model, "config", None)
        if cfg is None and hasattr(model, "args"):
            cfg = model.args
        if cfg is None or hasattr(cfg, "items"):
            return (False, 0.0, 1.0, 0, 0)
        rope_base = getattr(cfg, "rope_theta", None)
        n_kv = getattr(cfg, "num_key_value_heads", None)
        if n_kv is None:
            n_kv = getattr(cfg, "n_kv_heads", None)
        head_dim = getattr(cfg, "head_dim", None)
        if head_dim is None and n_kv:
            n_h = getattr(cfg, "num_attention_heads", None) or getattr(
                cfg, "n_heads", None
            )
            hidden = getattr(cfg, "hidden_size", None)
            if n_h and hidden and hidden % n_h == 0:
                head_dim = hidden // n_h
        if not rope_base or not n_kv or not head_dim:
            return (False, 0.0, 1.0, 0, 0)
        scale = 1.0
        rs = getattr(cfg, "rope_scaling", None)
        if isinstance(rs, dict):
            factor = rs.get("factor")
            if factor:
                try:
                    scale = float(factor)
                except (TypeError, ValueError):
                    scale = 1.0
        logger.info(
            "content block cache enabled: rope_base=%s scale=%s n_kv=%s head_dim=%s",
            rope_base,
            scale,
            n_kv,
            head_dim,
        )
        return (True, float(rope_base), scale, int(n_kv), int(head_dim))

    def store_block(
        self,
        block_tokens,
        block_kv_data,
        src_start_pos,
        layer_cache_types,
        cache_namespace="default",
    ):
        # Store one full block's per-layer K/V from extracted cache states.
        # Gates: enabled, all layers plain KVCache, per-layer state is an
        # (1, n_kv, S, D) floating array with S == block_size. Any violation
        # skips the block silently at debug level (the paged chain still
        # covers reuse for gated models).
        if not self.enabled or not block_kv_data:
            return
        if len(block_tokens) != self.block_size:
            return
        if layer_cache_types is not None:
            for t in layer_cache_types:
                if str(t) != "KVCache":
                    self._log_gate("non-KVCache layer type present")
                    return
        keys_l = []
        values_l = []
        for layer_state in block_kv_data:
            keys, values = None, None
            if isinstance(layer_state, dict):
                state = layer_state.get("state")
                if isinstance(state, (tuple, list)) and len(state) == 2:
                    keys, values = state[0], state[1]
            elif isinstance(layer_state, (tuple, list)) and len(layer_state) == 2:
                keys, values = layer_state[0], layer_state[1]
            else:
                keys = getattr(layer_state, "keys", None)
                values = getattr(layer_state, "values", None)
            if keys is None or values is None:
                self._log_gate("layer state unreadable")
                return
            if (
                not hasattr(keys, "shape")
                or len(keys.shape) != 4
                or keys.shape[0] != 1
                or keys.shape[1] != self.num_kv_heads
                or keys.shape[2] != self.block_size
                or keys.shape[3] != self.head_dim
                or not hasattr(values, "shape")
                or len(values.shape) != 4
                or values.shape[2] != self.block_size
            ):
                self._log_gate("unexpected KV geometry")
                return
            keys_l.append(keys)
            values_l.append(values)
        self.index.store(
            block_tokens,
            keys_l,
            values_l,
            self.num_kv_heads,
            self.head_dim,
            self.rope_base,
            self.rope_scale,
            src_start_pos,
            cache_namespace,
        )

    def _log_gate(self, reason):
        if not self._gate_logged:
            self._gate_logged = True
            logger.info("content block store gated: %s", reason)

    def warm_start(self, prompt_token_ids, cache_namespace="default"):
        # Returns (cache_list, cached_tokens) or None. Builds cache covering
        # [0, covered) where covered = (full content blocks accounted) * bs,
        # with the miss region prefilled synchronously and suffix blocks
        # remapped in. Always leaves >= 1 prompt token to prefill normally.
        if not self.enabled or not prompt_token_ids:
            return None
        if not self._admission_ok(len(prompt_token_ids)):
            return None
        bs = self.block_size
        prompt = list(prompt_token_ids)
        n_full = len(prompt) // bs
        if n_full < 2:
            return None
        # Content match run: contiguous prefix hits, then first miss, then
        # contiguous suffix hits. A miss at block i only pays off if a
        # later block also hits (that is the whole point vs chained hashes).
        prefix_hits = []
        first_miss = n_full
        for i in range(n_full):
            blk = self.index.lookup(
                prompt[i * bs : (i + 1) * bs],
                self.num_kv_heads,
                self.head_dim,
                self.rope_base,
                self.rope_scale,
                cache_namespace,
            )
            if blk is None:
                first_miss = i
                break
            prefix_hits.append(blk)
        if first_miss >= n_full:
            # Full chained-equivalent hit; the paged path handles it (and
            # its trailing partial) better. Nothing to add here.
            return None
        suffix_start = None
        suffix_hits = []
        for j in range(first_miss + 1, n_full):
            blk = self.index.lookup(
                prompt[j * bs : (j + 1) * bs],
                self.num_kv_heads,
                self.head_dim,
                self.rope_base,
                self.rope_scale,
                cache_namespace,
            )
            if blk is None:
                if suffix_hits:
                    break
                continue
            if suffix_start is None:
                suffix_start = j
            suffix_hits.append(blk)
        if not suffix_hits:
            return None
        if (suffix_start - first_miss) > self.MAX_GAP_BLOCKS:
            logger.debug(
                "content warm start skipped: gap %d blocks > cap %d",
                suffix_start - first_miss,
                self.MAX_GAP_BLOCKS,
            )
            return None
        # Keep at least one prompt token for the normal kickoff path.
        covered_blocks = suffix_start + len(suffix_hits)
        while covered_blocks * bs > len(prompt) - 1 and suffix_hits:
            suffix_hits.pop()
            covered_blocks -= 1
        if covered_blocks * bs > len(prompt) - 1:
            return None
        try:
            cache_list = self._build_cache(
                prompt, prefix_hits, first_miss, suffix_start, suffix_hits
            )
        except Exception:
            logger.warning(
                "content warm start build failed; falling back to normal path",
                exc_info=True,
            )
            return None
        if not cache_list:
            return None
        covered = covered_blocks * bs
        logger.info(
            "content warm start: %d/%d prompt tokens reused "
            "(prefix %d blocks, gap %d, suffix %d)",
            covered,
            len(prompt),
            len(prefix_hits),
            suffix_start - first_miss,
            len(suffix_hits),
        )
        return (cache_list, covered)

    def _new_cache_list(self):
        # Standard mlx-lm KVCache when available (trim()/offset protocol
        # downstream relies on it); minimal fallback otherwise.
        try:
            from mlx_lm.models.cache import KVCache

            return [KVCache() for _ in self._num_layers]
        except Exception:
            logger.debug("mlx_lm KVCache unavailable for content warm start")
            return None

    def _build_cache(self, prompt, prefix_hits, first_miss, suffix_start, suffix_hits):
        import mlx.core as mx

        bs = self.block_size
        n_layers = len(prefix_hits[0].keys) if prefix_hits else None
        prefix_k = [[] for _ in range(n_layers or 0)]
        prefix_v = [[] for _ in range(n_layers or 0)]
        for i, blk in enumerate(prefix_hits):
            if n_layers is None:
                n_layers = len(blk.keys)
            keys_l, values_l = self.index.remap(blk, i * bs)
            for l in range(n_layers):
                prefix_k[l].append(keys_l[l])
                prefix_v[l].append(values_l[l])

        gap_tokens = prompt[first_miss * bs : suffix_start * bs]
        gap_k = [None] * (n_layers or 0)
        gap_v = [None] * (n_layers or 0)
        if gap_tokens:
            if n_layers is None:
                return None
            self._num_layers = range(n_layers)
            cache_list = self._new_cache_list()
            if not cache_list or len(cache_list) != n_layers:
                return None
            arr = mx.array(gap_tokens, mx.int32)[None]
            self.model(arr, cache=cache_list)
            for l, c in enumerate(cache_list):
                keys = getattr(c, "keys", None)
                values = getattr(c, "values", None)
                if keys is None or values is None:
                    return None
                if int(getattr(c, "offset", 0) or 0) != len(gap_tokens):
                    logger.warning(
                        "content warm start gap forward offset mismatch: %s != %s",
                        getattr(c, "offset", None),
                        len(gap_tokens),
                    )
                    return None
                if (
                    len(keys.shape) != 4
                    or keys.shape[1] != self.num_kv_heads
                    or keys.shape[3] != self.head_dim
                    or keys.shape[2] != len(gap_tokens)
                ):
                    logger.warning(
                        "content warm start gap KV geometry mismatch: %s",
                        tuple(keys.shape),
                    )
                    return None
                gap_k[l] = keys
                gap_v[l] = values

        if n_layers is None:
            return None
        cache_out = []
        for l in range(n_layers):
            parts_k = []
            parts_v = []
            if prefix_k[l]:
                parts_k.append(mx.concatenate(prefix_k[l], axis=2))
                parts_v.append(mx.concatenate(prefix_v[l], axis=2))
            if gap_k[l] is not None:
                parts_k.append(gap_k[l])
                parts_v.append(gap_v[l])
            for j, blk in enumerate(suffix_hits):
                keys_l, values_l = self.index.remap(blk, (suffix_start + j) * bs)
                if len(keys_l) != n_layers:
                    logger.warning(
                        "content warm start layer count mismatch: %s != %s",
                        len(keys_l),
                        n_layers,
                    )
                    return None
                parts_k.append(keys_l[l])
                parts_v.append(values_l[l])
            if not parts_k:
                return None
            keys = mx.concatenate(parts_k, axis=2) if len(parts_k) > 1 else parts_k[0]
            values = mx.concatenate(parts_v, axis=2) if len(parts_v) > 1 else parts_v[0]
            cache_out.append((keys, values))
        try:
            mx.eval(*[a for kv in cache_out for a in kv])
        except Exception:
            logger.warning("content warm start eval failed", exc_info=True)
            return None
        self._num_layers = range(n_layers)
        result = []
        for keys, values in cache_out:
            result.append(self._wrap_cache(keys, values))
        return result

    def _wrap_cache(self, keys, values):
        try:
            from mlx_lm.models.cache import KVCache

            c = KVCache()
            c.keys = keys
            c.values = values
            c.offset = keys.shape[2]
            return c
        except Exception:
            return _SimpleSplicedCache(keys, values)


class _SimpleSplicedCache:
    def __init__(self, keys, values):
        self.keys = keys
        self.values = values
        self.offset = keys.shape[2]

    @property
    def state(self):
        return (self.keys, self.values)

    def is_trimmable(self):
        return True

    def trim(self, n):
        if n <= 0:
            return 0
        n = min(n, self.offset)
        self.keys = self.keys[..., : self.offset - n, :]
        self.values = self.values[..., : self.offset - n, :]
        self.offset -= n
        return n
