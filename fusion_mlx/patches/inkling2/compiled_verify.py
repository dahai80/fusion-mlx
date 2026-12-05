# Compile the R-row spec-verify visits (R = anchor + drafted proposals,
# 2 <= R <= 8) of the inkling2_loop sliding layers into fixed-shape
# mx.compile units, mirroring the L=1 decode path in compiled_decode.py.
#
# Why: the serve-side gap to oMLX is entirely per-cycle fixed dispatch
# cost (~800 small ops across 48 layer visits); the marginal per-row cost
# already wins. The compiled unit removes the Python dispatch of the
# sliding layers, which are 20 of 24 layers (the 4 full layers keep the
# eager path: their KV grows unboundedly and cannot take a fixed ring).
#
# KV layout: sliding layer caches switch from the growing KVCache to a
# RotatingKVCache(max_size=sliding_window) seeded after prefill
# (seed_rotating_caches). The ring is full-size and static from the first
# spec cycle, so the compiled unit reads keys/values as fixed-shape
# traced inputs, writes the R new rows functionally with put_along_axis
# at slots (idx_pre + arange(R)) % S, and the host only re-binds the
# returned references (no per-layer GPU work outside the graph).
#
# Attention runs through the same relative_attention Metal kernel as the
# eager decode path (attention unify, bug #1789), in ring layout 1 with
# key_rot = next write slot, so verify rows and decode rows keep the
# identical reduction order. Post-wrap multi-row eager on a rotating
# cache has no correct kernel path (layout 0 mis-maps wrapped slots),
# which is fine: the compiled gate covers every post-wrap shape the spec
# loop can produce (R <= MAX_R, conv_mask None, block states rank 4).
#
# Rollback protocol is unchanged: the wrapper advances the cache by all
# R rows and emits the conv windows in capture order; _verify_cycle
# trims k - m rejected rows (RotatingKVCache.trim decrements offset and
# _idx, which realigns the ring cursor to the accepted end) and rebuilds
# conv states from the captured windows. Stale rejected slots are
# overwritten by the next cycle's rows at the same ring positions.
#
# Opt-in until the real-shape speed gate passes:
#     FUSION_INKLING2_VERIFY_COMPILE=1
# Every gate miss falls back to the original implementation, so
# correctness never depends on entering the compiled path.
import logging
import os
import time

import mlx.core as mx

logger = logging.getLogger(__name__)

MAX_R = 8

_STATE = {}
HITS = {"compiled": 0, "fallback": 0}
FB = {}

_f32 = mx.float32


def _rms(x):
    return mx.fast.rms_norm(x.astype(_f32), None, 1e-6)


# ---------------------------------------------------------------------------
# fused same-input projections
#
# q_proj / gate_proj / sink_proj / r_proj all consume the same q_s
# activation. Stacking their packed quantized weights along the output
# axis turns four quantized_matmul launches into one, so the weight
# bytes stream once instead of four times at R <= 8 GEMV sizes where
# every launch is latency-bound. Packing layout is per-row (out dim),
# so concatenation along axis 0 is exact as long as bits and group_size
# agree across the inputs.


def _fuse_projs(projs):
    if os.environ.get("FUSION_INKLING2_FUSED_PROJ") != "1":
        return None
    first = projs[0]
    for p in projs:
        if (
            getattr(p, "bits", None) != getattr(first, "bits", None)
            or getattr(p, "group_size", None) != getattr(first, "group_size", None)
            or getattr(p, "scales", None) is None
        ):
            return None
    try:
        w = mx.concatenate([p.weight for p in projs], axis=0)
        scales = mx.concatenate([p.scales for p in projs], axis=0)
        biases = mx.concatenate([p.biases for p in projs], axis=0)
    except Exception:
        return None
    cuts = []
    off = 0
    for p in projs[:-1]:
        off += p.weight.shape[0]
        cuts.append(off)
    return (w, scales, biases, cuts, first.group_size, first.bits)


# ---------------------------------------------------------------------------
# compiled layer unit


def _build_layer_fn(layer, S, R, has_messages):
    import math

    from mlx_lm.models.inkling2.kernels import relative_attention

    from fusion_mlx.patches.inkling2 import verify_mma_qmm

    attn = layer.self_attn
    eps = attn.eps
    scale = attn.scaling
    Hq = attn.num_heads
    Hkv = attn.num_key_value_heads
    hd = attn.head_dim
    K = attn.k_sconv.kernel_size
    N = K - 1
    is_boundary = layer.is_block_boundary
    has_att_input = layer.attention_input is not None
    qgsr = _fuse_projs([attn.q_proj, attn.gate_proj, attn.sink_proj, attn.r_proj])

    def layer_fn(
        hidden, block_states, keys, values, c0, c1, c2, c3, end_pre, idx_pre, messages
    ):
        dtype = hidden.dtype
        block_residual = hidden
        normed_residual = _rms(hidden)

        if has_att_input:
            att_in = layer.attention_input(block_states, normed_residual)
            hidden = att_in[..., 0, :]

        if has_messages:
            q_s = layer.q_message_gate(hidden, messages[..., 0, :])
            k_s = layer.k_message_gate(hidden, messages[..., 1, :])
            v_s = layer.v_message_gate(hidden, messages[..., 2, :])
            q_s = layer.input_layernorm(q_s).astype(dtype)
            k_s = layer.input_layernorm(k_s).astype(dtype)
            v_s = layer.input_layernorm(v_s).astype(dtype)
        else:
            q_s = k_s = v_s = layer.input_layernorm(hidden).astype(dtype)

        def sconv(conv, x, state):
            window = mx.concatenate([state, x], axis=1)
            residual = x.astype(_f32)
            out = conv.conv1d(window.astype(conv.conv1d.weight.dtype))
            out = (out.astype(_f32) + residual) / math.sqrt(K + 1)
            return out.astype(dtype), window

        kh, w_k = sconv(attn.k_sconv, verify_mma_qmm.qmm_linear(k_s, attn.k_proj), c0)
        vh, w_v = sconv(attn.v_sconv, verify_mma_qmm.qmm_linear(v_s, attn.v_proj), c1)

        if qgsr is not None:
            fw, fs, fb, cuts, fgs, fbits = qgsr
            if verify_mma_qmm.eligible(
                R, fw.shape[1], fw.shape[0], fbits, fgs, q_s.dtype, "affine"
            ):
                qgsr_out = verify_mma_qmm.mma_qmm(
                    q_s.reshape(R, fw.shape[1]), fw, fs, fb
                )
                qgsr_out = qgsr_out.reshape(1, R, fw.shape[0])
            else:
                qgsr_out = mx.quantized_matmul(
                    q_s, fw, fs, fb, transpose=True, group_size=fgs, bits=fbits
                )
            q_raw, gate, sinks, rel_raw = mx.split(qgsr_out, cuts, axis=-1)
            qh = attn.q_l2_clip(q_raw.reshape(1, R, Hq, hd))
            rel = attn.rel_l2_clip(rel_raw.reshape(1, R, Hq, -1))
        else:
            gate = verify_mma_qmm.qmm_linear(q_s, attn.gate_proj)
            sinks = verify_mma_qmm.qmm_linear(q_s, attn.sink_proj)
            qh = attn.q_l2_clip(
                verify_mma_qmm.qmm_linear(q_s, attn.q_proj).reshape(1, R, Hq, hd)
            )
            rel = attn.rel_l2_clip(
                verify_mma_qmm.qmm_linear(q_s, attn.r_proj).reshape(1, R, Hq, -1)
            )
        position_bias = attn.rel_logits_proj(rel)
        kh4 = attn.k_l2_clip(kh.reshape(1, R, Hkv, hd))
        vh4 = vh.reshape(1, R, Hkv, hd)
        vh_n = mx.fast.rms_norm(vh4.astype(_f32), None, eps).astype(dtype)

        # functional ring write of all R rows at slots (idx_pre + i) % S
        slots = (idx_pre + mx.arange(R).astype(mx.int32)) % S
        slot_idx = mx.broadcast_to(slots.reshape(1, 1, R, 1), (1, Hkv, R, 1))
        keys = mx.put_along_axis(keys, slot_idx, kh4.transpose(0, 2, 1, 3), axis=2)
        values = mx.put_along_axis(values, slot_idx, vh_n.transpose(0, 2, 1, 3), axis=2)

        # Same relative_attention kernel as the eager decode path (bug
        # #1789); ring layout 1 (key_rot = next write slot) keeps wrapped
        # slot distances exact. key_start mirrors the eager unify value
        # (S - end); once the ring wraps it goes negative and stops
        # constraining the iteration, same as eager decode.
        end = end_pre + R
        key_start = mx.broadcast_to(mx.reshape(S - end, (1,)), (1,))
        key_rot = mx.reshape(end % S, (1,))
        out = relative_attention(
            qh.transpose(0, 2, 1, 3),
            keys,
            values,
            position_bias,
            sinks,
            scale=scale,
            window=S,
            key_start=key_start,
            key_rot=key_rot,
        )
        attn_out = out.reshape(1, R, Hq * hd).astype(_f32)
        attn_out = attn_out * mx.sigmoid(gate.astype(_f32))
        hidden = verify_mma_qmm.qmm_linear(attn_out.astype(dtype), attn.o_proj)

        hidden, w_c2 = sconv(layer.post_attention_convolution, hidden, c2)

        residual = hidden = hidden.astype(_f32)
        if is_boundary:
            block_states = mx.concatenate([block_states, normed_residual[None]], axis=0)
        else:
            residual = hidden = block_residual.astype(_f32) + hidden

        normed_states = _rms(hidden)
        hs = layer.mlp_input(block_states, normed_states)[..., 0, :]
        if has_messages:
            hs = layer.mlp_message_gate(hs, messages[..., 3, :])
        hs = layer.post_attention_layernorm(hs).astype(dtype)
        hidden = layer.mlp(hs)
        hidden, w_c3 = sconv(layer.post_mlp_convolution, hidden, c3)

        hidden = residual + hidden.astype(_f32)
        hidden = hidden.astype(dtype)
        return (
            hidden,
            block_states,
            keys,
            values,
            w_k[..., -N:, :],
            w_v[..., -N:, :],
            w_c2[..., -N:, :],
            w_c3[..., -N:, :],
            w_k,
            w_v,
            w_c2,
            w_c3,
        )

    return mx.compile(layer_fn)


def _capture_active():
    from fusion_mlx.speculative.inkling2.generator import _CAP

    return _CAP.get("active")


def _capture_tap(hidden):
    from fusion_mlx.speculative.inkling2.generator import _CAP

    idx = _CAP["idx"]
    _CAP["idx"] = idx + 1
    if idx in _CAP["visits"]:
        _CAP["buf"].append(hidden)


def _capture_windows(windows):
    from fusion_mlx.speculative.inkling2.generator import _CAP

    buf = _CAP.setdefault("conv_buf", [])
    for w in windows:
        buf.append(w)


def _compiled_call(
    self, hidden, block_states, *, cache=None, conv_mask=None, messages=None
):
    S = self.self_attn.sliding_window
    kv = cache[0] if cache is not None else None
    steady = (
        cache is not None
        and conv_mask is None
        and kv is not None
        and type(kv).__name__ == "RotatingKVCache"
        and kv.keys is not None
        and hidden.ndim == 3
        and hidden.shape[0] == 1
        and 1 < hidden.shape[1] <= MAX_R
        and kv.keys.shape[2] == S
        and kv.offset >= S
        and (
            block_states is None
            or (
                block_states.ndim == 4
                and block_states.shape[1] == 1
                and block_states.shape[2] == hidden.shape[1]
            )
        )
    )
    if not steady:
        HITS["fallback"] += 1
        fb_key = f"R{hidden.shape[1] if hidden.ndim == 3 else -1}"
        FB[fb_key] = FB.get(fb_key, 0) + 1
        if FB[fb_key] <= 2:
            logger.debug(
                "verify compiled fallback: R=%s cache=%s keys=%s offset=%s"
                " conv_mask=%s bs=%s",
                hidden.shape[1] if hidden.ndim == 3 else None,
                type(kv).__name__ if kv is not None else None,
                kv.keys.shape if kv is not None and kv.keys is not None else None,
                kv.offset if kv is not None else None,
                conv_mask is not None,
                None if block_states is None else block_states.shape,
            )
        return _verify_orig_call(
            self,
            hidden,
            block_states,
            cache=cache,
            conv_mask=conv_mask,
            messages=messages,
        )
    R = hidden.shape[1]
    has_msg = messages is not None
    conv = cache[1]
    nb = 0 if block_states is None else block_states.shape[0]
    key = (id(self), R, has_msg, nb)
    fn = _STATE.get(key)
    if fn is None:
        t0 = time.perf_counter()
        fn = _build_layer_fn(self, S, R, has_msg)
        _STATE[key] = fn
        logger.info(
            "verify compiled unit built: layer R=%d msg=%s nb=%d (%.1fs)",
            R,
            has_msg,
            nb,
            time.perf_counter() - t0,
        )
    active = _capture_active()
    if active:
        _capture_tap(hidden)
    end_pre = mx.array(kv.offset, mx.int32)
    idx_pre = mx.array(kv._idx, mx.int32)
    bs_in = (
        block_states
        if block_states is not None
        else mx.zeros((0, 1, R, hidden.shape[-1]), _f32)
    )
    msg_in = messages if has_msg else mx.zeros((1, R, 4, hidden.shape[-1]), _f32)
    (
        hidden2,
        bs_out,
        k2,
        v2,
        s0,
        s1,
        s2,
        s3,
        w_k,
        w_v,
        w_c2,
        w_c3,
    ) = fn(
        hidden,
        bs_in,
        kv.keys,
        kv.values,
        *conv.cache,
        end_pre,
        idx_pre,
        msg_in,
    )
    kv.keys, kv.values = k2, v2
    kv.offset = kv.offset + R
    kv._idx = (kv._idx + R) % S
    conv.cache = [s0, s1, s2, s3]
    if active:
        _capture_windows([w_k, w_v, w_c2, w_c3])
    HITS["compiled"] += 1
    return hidden2, bs_out


_verify_orig_call = None


def install_verify_compile() -> bool:
    global _verify_orig_call
    import mlx_lm.models.inkling2.layers as ink_layers

    cls = ink_layers.SlidingDecoderLayer
    if getattr(cls, "_verify_compiled_patched", False):
        return False
    if os.environ.get("FUSION_INKLING2_VERIFY_COMPILE") != "1":
        return False
    _verify_orig_call = cls.__call__
    cls.__call__ = _compiled_call
    cls._verify_compiled_patched = True
    logger.info("Inkling-2 compiled verify patch installed (sliding layers)")
    return True


# ---------------------------------------------------------------------------
# rotating cache seeding


def seed_rotating_caches(generator) -> int:
    from mlx_lm.models.cache import CacheList, KVCache, RotatingKVCache
    from mlx_lm.models.inkling2.layers import SlidingDecoderLayer

    S = generator.draft.config.sliding_window
    n = 0
    for layer, vc in zip(generator.text_model.layer_visits, generator._caches):
        if type(layer) is not SlidingDecoderLayer:
            continue
        kv = vc.inner[0]
        if isinstance(kv, RotatingKVCache):
            continue
        if not isinstance(kv, KVCache) or kv.keys is None:
            continue
        ring = RotatingKVCache(max_size=S)
        k, v = kv.keys, kv.values
        T = kv.offset
        k, v = k[..., :T, :], v[..., :T, :]
        if T > S:
            k, v = k[..., T - S :, :], v[..., T - S :, :]
        L = k.shape[2]
        slots = (mx.arange(L) + T - L) % S
        idx_k = mx.broadcast_to(slots.reshape(1, 1, L, 1), (1, k.shape[1], L, 1))
        rk = mx.zeros((1, k.shape[1], S, k.shape[3]), k.dtype)
        rv = mx.zeros((1, v.shape[1], S, v.shape[3]), v.dtype)
        ring.keys = mx.put_along_axis(rk, idx_k, k, axis=2)
        ring.values = mx.put_along_axis(rv, idx_k, v, axis=2)
        ring.offset = T
        ring._idx = T % S
        vc.inner = CacheList(ring, vc.inner[1])
        n += 1
    if n:
        logger.info("seeded %d sliding-layer rotating caches (window=%d)", n, S)
    return n
