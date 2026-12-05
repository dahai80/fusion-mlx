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
    def __init__(self, max_blocks=1024):
        self.max_blocks = max_blocks
        self._blocks = OrderedDict()

    @staticmethod
    def block_hash(tokens, num_kv_heads, head_dim, rope_base, rope_scale):
        # Pure content: token ids + kv geometry + rope params. No position,
        # no parent hash, no dtype (same model = same dtype for the same
        # window; geometry + rope params already gate cross-model reuse).
        h = hashlib.sha256()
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
    ):
        tokens = tuple(int(t) for t in tokens)
        key = self.block_hash(tokens, num_kv_heads, head_dim, rope_base, rope_scale)
        self._blocks[key] = ContentBlock(
            tokens, keys, values, rope_base, rope_scale, src_start_pos
        )
        self._blocks.move_to_end(key)
        while len(self._blocks) > self.max_blocks:
            _, evicted = self._blocks.popitem(last=False)
            logger.debug("content block evicted (%d tokens)", len(evicted.tokens))
        logger.debug(
            "content block stored: %d tokens at src pos %d", len(tokens), src_start_pos
        )
        return key

    def lookup(self, tokens, num_kv_heads, head_dim, rope_base, rope_scale):
        tokens = tuple(int(t) for t in tokens)
        probe = self.block_hash(tokens, num_kv_heads, head_dim, rope_base, rope_scale)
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
        # V is position-independent. Returns (keys_at_dst, values).
        if block.src_start_pos == dst_start_pos:
            return block.keys, block.values
        base = float(block.rope_base)
        scale = float(block.rope_scale)
        raw = rope_bhsd(block.keys, block.src_start_pos, base, scale=scale, sign=-1.0)
        remapped = rope_bhsd(raw, dst_start_pos, base, scale=scale, sign=1.0)
        logger.debug(
            "content block remapped: %d -> %d", block.src_start_pos, dst_start_pos
        )
        return remapped, block.values
