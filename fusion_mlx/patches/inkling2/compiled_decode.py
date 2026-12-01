# Compile the whole decode visit (attention + sconv + MoE + depth
# residuals) into one fixed-shape mx.compile unit for the inkling2_loop
# model. RotatingKVCache (fixed-size ring, scatter write) and ArraysCache
# conv states are functionalized as traced inputs/outputs. Message-passing
# passes (bank is not None) stay on the original path in v1.
#
# Steady-state requirement: keys ring at max_size, single stream (B=1),
# L=1 decode, no conv mask. Everything else falls back to the original
# implementation, so correctness never depends on entering the compiled
# path.
#
# Decode attention runs through the same relative_attention Metal kernel
# as the eager path (attention unify, bug #1789): the fused sdpa call the
# prototype used reduces in a different order and diverges from the spec
# verify rows. Both compiled fns below call relative_attention directly.
#
# Usage:
#     from fusion_mlx.patches.inkling2.compiled_decode import patch_model
#     patch_model(model)
import atexit
import logging
import os
import time

import mlx.core as mx

from mlx_lm.models.inkling2.kernels import relative_attention

_NOKV = os.environ.get("INK_NOKV") == "1"
_NOATT = os.environ.get("INK_NOATT") == "1"
_NOMOE = os.environ.get("INK_NOMOE") == "1"
_NOC = os.environ.get("INK_NOC") == "1"
# Per-call CPU timing and per-visit GPU timing are opt-in (they add host
# work on every decode step otherwise).
_STATS = os.environ.get("INK_COMPILE_STATS") == "1"

logger = logging.getLogger(__name__)

_f32 = mx.float32


def _rms(x):
    return mx.fast.rms_norm(x.astype(_f32), None, 1e-6)


def _depth_att(residual_module, block_states, partial):
    return _depth_att_q(residual_module.query, block_states, partial)


def _depth_att_q(query, block_states, partial):
    # Reference path of BlockAttentionResidual.__call__ (fp32, precise)
    query = query.reshape(-1, partial.shape[-1]).astype(_f32)
    scale = partial.shape[-1] ** -0.5
    stacked = mx.concatenate([block_states, partial[None]], axis=0)
    stacked = mx.moveaxis(stacked, 0, -2)
    weights = mx.softmax((stacked @ query.T) * scale, axis=-2, precise=True)
    return weights.swapaxes(-1, -2) @ stacked


def _short_conv(conv, hidden, state):
    K = conv.kernel_size
    window = mx.concatenate([state, hidden], axis=1)
    residual = hidden.astype(_f32)
    out = conv.conv1d(window)
    out = (out.astype(_f32) + residual) / (K + 1) ** 0.5
    return out.astype(hidden.dtype), window


def _build_layer_fn(layer, S, with_messages=False):
    attn = layer.self_attn
    eps = attn.eps
    scale = attn.scaling
    Hq = attn.num_heads
    Hkv = attn.num_key_value_heads
    hd = attn.head_dim
    R = attn.rel_logits_proj.proj.shape[1]
    K = attn.k_sconv.kernel_size
    N = K - 1
    is_boundary = layer.is_block_boundary
    has_att_input = layer.attention_input is not None
    gate_softcap = layer.mlp.experts.act_fn.gate_softcap
    up_softcap = layer.mlp.experts.act_fn.up_softcap

    def layer_fn(
        hidden, block_states, keys, values, c0, c1, c2, c3, end_pre, idx_pre, messages
    ):
        dtype = hidden.dtype
        block_residual = hidden
        normed_residual = _rms(hidden)

        if has_att_input:
            att_in = _depth_att(layer.attention_input, block_states, normed_residual)
            hidden = att_in[..., 0, :]

        if with_messages:
            q_s = layer.q_message_gate(hidden, messages[..., 0, :])
            k_s = layer.k_message_gate(hidden, messages[..., 1, :])
            v_s = layer.v_message_gate(hidden, messages[..., 2, :])
            mlp_msg = messages[..., 3, :]
            q_s = layer.input_layernorm(q_s).astype(dtype)
            k_s = layer.input_layernorm(k_s).astype(dtype)
            v_s = layer.input_layernorm(v_s).astype(dtype)
        else:
            mlp_msg = None
            q_s = k_s = v_s = layer.input_layernorm(hidden).astype(dtype)

        kh = attn.k_proj(k_s)
        kh, w_k = _short_conv(attn.k_sconv, kh, c0)
        vh = attn.v_proj(v_s)
        vh, w_v = _short_conv(attn.v_sconv, vh, c1)

        gate = attn.gate_proj(q_s)
        sinks = attn.sink_proj(q_s).reshape(Hq)
        qh = attn.q_l2_clip(attn.q_proj(q_s).reshape(1, 1, Hq, hd))
        rel = attn.rel_l2_clip(attn.r_proj(q_s).reshape(1, 1, Hq, -1))
        rh = rel
        position_bias = attn.rel_logits_proj(rh)  # (1,1,Hq,R)

        kh4 = attn.k_l2_clip(kh.reshape(1, 1, Hkv, hd))
        vh4 = vh.reshape(1, 1, Hkv, hd)
        vh_n = mx.fast.rms_norm(vh4.astype(_f32), None, eps).astype(dtype)

        # functional ring write at slot idx_pre (steady state: idx_pre < S)
        if _NOKV:
            slot = mx.zeros((), mx.int32)
            slot_b = mx.zeros((1, 1, 1, 1), mx.int32)
            keys = keys
            values = values
        else:
            slot = idx_pre % S
            slot_b = slot.reshape(1, 1, 1, 1)
        kh3 = kh4.transpose(0, 2, 1, 3)  # (1,Hkv,1,hd)
        if not _NOKV:
            keys = mx.put_along_axis(
                keys, mx.broadcast_to(slot_b, (1, Hkv, 1, 1)), kh3, axis=2
            )
            values = mx.put_along_axis(
                values,
                mx.broadcast_to(slot_b, (1, Hkv, 1, 1)),
                vh_n.transpose(0, 2, 1, 3),
                axis=2,
            )

        # Decode attention goes through the same relative_attention Metal
        # kernel as the eager path (attention unify, bug #1789): identical
        # reduction order keeps decode rows consistent with spec verify
        # rows. The kernel derives visibility and the distance bias from
        # key_start and WINDOW, so no explicit mask is built here.
        end = end_pre + 1

        if _NOATT:
            out = mx.zeros((1, Hq, 1, hd), dtype)
        else:
            key_start = mx.reshape(S - end, (1,))
            # RotatingKVCache decode ring: next write slot is end % S once
            # the ring has wrapped (see relative_attention key_rot).
            key_rot = mx.reshape(end % S, (1,))
            out = relative_attention(
                qh.reshape(1, 1, Hq, hd).transpose(0, 2, 1, 3),
                keys,
                values,
                position_bias,
                sinks.reshape(1, 1, Hq),
                scale=scale,
                window=attn.sliding_window,
                key_start=key_start,
                key_rot=key_rot,
            )
        attn_out = out.reshape(1, 1, Hq * hd)
        attn_out = attn_out.astype(_f32) * mx.sigmoid(gate.astype(_f32))
        hidden = attn.o_proj(attn_out.astype(dtype))

        hidden, w_c2 = _short_conv(layer.post_attention_convolution, hidden, c2)

        residual = hidden = hidden.astype(_f32)
        if is_boundary:
            block_states = mx.concatenate([block_states, normed_residual[None]], axis=0)
        else:
            residual = hidden = block_residual.astype(_f32) + hidden

        normed_states = _rms(hidden)
        hs = _depth_att(layer.mlp_input, block_states, normed_states)[..., 0, :]
        if with_messages:
            hs = layer.mlp_message_gate(hs, mlp_msg)
        hs = layer.post_attention_layernorm(hs).astype(dtype)
        if _NOMOE:
            hidden = hs
        else:
            hidden = layer.mlp(hs)
        hidden, w_c3 = _short_conv(layer.post_mlp_convolution, hidden, c3)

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
        )

    return mx.compile(layer_fn)


def _build_global_fn(layer, Sg, with_messages=False):
    attn = layer.self_attn
    eps = attn.eps
    scale = attn.scaling
    Hq = attn.num_heads
    Hkv = attn.num_key_value_heads
    hd = attn.head_dim
    R = attn.rel_logits_proj.proj.shape[1]
    K = attn.k_sconv.kernel_size
    N = K - 1
    is_boundary = layer.is_block_boundary
    has_att_input = layer.attention_input is not None
    n_floor = attn.log_scaling_n_floor
    alpha = attn.log_scaling_alpha
    gate_softcap = layer.mlp.experts.act_fn.gate_softcap
    up_softcap = layer.mlp.experts.act_fn.up_softcap

    def layer_fn(
        hidden, block_states, keys, values, c0, c1, c2, c3, end_pre, idx_pre, messages
    ):
        dtype = hidden.dtype
        block_residual = hidden
        normed_residual = _rms(hidden)

        if has_att_input:
            att_in = _depth_att(layer.attention_input, block_states, normed_residual)
            q_in = att_in[..., 0, :]
            k_in = att_in[..., 1, :]
            v_in = att_in[..., 2, :]
        else:
            q_in = k_in = v_in = hidden
        if with_messages:
            q_in = layer.q_message_gate(q_in, messages[..., 0, :])
            k_in = layer.k_message_gate(k_in, messages[..., 1, :])
            v_in = layer.v_message_gate(v_in, messages[..., 2, :])
            mlp_msg = messages[..., 3, :]
        else:
            mlp_msg = None
        normed = layer.q_input_layernorm(q_in).astype(dtype)
        kh_in = layer.k_input_layernorm(k_in).astype(dtype)
        vh_in = layer.v_input_layernorm(v_in).astype(dtype)

        gate = attn.gate_proj(normed)
        sinks = attn.sink_proj(normed).reshape(Hq)

        # dynamic short conv k/v
        def dconv(conv, x, dyn, state):
            window = mx.concatenate([state, x], axis=1)  # (1,K,C)
            dw = conv.weight_proj(dyn).astype(_f32).reshape(1, 1, Hkv, 1, K)
            sw = conv.static_weight.astype(_f32).T.reshape(Hkv, -1, K)
            windows = mx.stack(
                [window[:, K - 1 - lag : K - lag] for lag in range(K)], axis=-1
            )  # (1,1,C,K)
            windows = windows.reshape(1, 1, Hkv, -1, K)
            out = (windows * (sw + dw)).sum(axis=-1).reshape(1, 1, -1)
            out = (out + x.astype(_f32)) / (2 * K + 1) ** 0.5
            return out.astype(dtype), window

        kh, w_k = dconv(attn.k_sconv, attn.k_proj(kh_in), kh_in, c0)
        vh, w_v = dconv(attn.v_sconv, attn.v_proj(vh_in), vh_in, c1)

        # tau log-scaling on q and rel (position = end, post-update)
        end = end_pre + 1
        tau = 1.0 + alpha * mx.log(mx.maximum(end.astype(_f32) / n_floor, 1.0))

        qh = attn.q_l2_clip(attn.q_proj(normed).reshape(1, 1, Hq, hd))
        qh = (qh.astype(_f32) * tau).astype(dtype)
        rel = attn.rel_l2_clip(attn.r_proj(normed).reshape(1, 1, Hq, -1))
        rel = (rel.astype(_f32) * tau).astype(dtype)
        position_bias = attn.rel_logits_proj(rel)  # (1,1,Hq,R)

        kh4 = attn.k_l2_clip(kh.reshape(1, 1, Hkv, hd))
        vh4 = vh.reshape(1, 1, Hkv, hd)
        vh_n = mx.fast.rms_norm(vh4.astype(_f32), None, eps).astype(dtype)

        # ring write at slot idx_pre = offset % Sg
        slot = idx_pre % Sg
        slot_b = slot.reshape(1, 1, 1, 1)
        kh3 = kh4.transpose(0, 2, 1, 3)  # (1,Hkv,1,hd)
        keys = mx.put_along_axis(
            keys, mx.broadcast_to(slot_b, (1, Hkv, 1, 1)), kh3, axis=2
        )
        values = mx.put_along_axis(
            values,
            mx.broadcast_to(slot_b, (1, Hkv, 1, 1)),
            vh_n.transpose(0, 2, 1, 3),
            axis=2,
        )

        # Decode attention through the same relative_attention kernel as the
        # eager path (attention unify, bug #1789). The compiled KVCache ring
        # is a contiguous prefix (slots [0, end) valid, padded beyond), so
        # LAYOUT=2 maps slot -> distance and hides the padding inside the
        # kernel; no explicit mask is built here.
        out = relative_attention(
            qh.transpose(0, 2, 1, 3),
            keys,
            values,
            position_bias,
            sinks.reshape(1, 1, Hq),
            scale=scale,
            window=0,
            key_start=mx.reshape(end, (1,)),
            prefix_end=mx.reshape(end, (1,)),
        )
        attn_out = out.reshape(1, 1, Hq * hd)
        attn_out = attn_out.astype(_f32) * mx.sigmoid(gate.astype(_f32))
        hidden = attn.o_proj(attn_out.astype(dtype))

        hidden, w_c2 = _short_conv(layer.post_attention_convolution, hidden, c2)

        residual = hidden = hidden.astype(_f32)
        if is_boundary:
            block_states = mx.concatenate([block_states, normed_residual[None]], axis=0)
        else:
            residual = hidden = block_residual.astype(_f32) + hidden

        normed_states = _rms(hidden)
        hs = _depth_att(layer.mlp_input, block_states, normed_states)[..., 0, :]
        if with_messages:
            hs = layer.mlp_message_gate(hs, mlp_msg)
        hs = layer.post_attention_layernorm(hs).astype(dtype)
        hidden = layer.mlp(hs)
        hidden, w_c3 = _short_conv(layer.post_mlp_convolution, hidden, c3)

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
        )

    return mx.compile(layer_fn)


_STATE = {}
_RING_SIZE = {}
HITS = {"compiled": 0, "fallback": 0}
FB = {}
CPU_NS = {"calls": 0, "ns": 0}
VISIT_MS = []


def _dump_stats():
    if os.environ.get("INK_COMPILE_STATS") != "1":
        return
    try:
        import json as _json

        with open("/tmp/ink_compile_stats.log", "w") as f:
            f.write(_json.dumps({"HITS": HITS, "FB": FB,
                                 "CPU_NS": CPU_NS}) + "\n")
    except Exception:
        pass


atexit.register(_dump_stats)


def patch_model(model):
    from mlx_lm.models.inkling2 import layers as L

    cls = L.SlidingDecoderLayer
    if getattr(cls, "_compiled_patched", False):
        return 0
    orig_call = cls.__call__

    def compiled_call(
        self, hidden, block_states, *, cache=None, conv_mask=None, messages=None
    ):
        S = self.self_attn.sliding_window
        has_msg = messages is not None
        steady = (
            cache is not None
            and hidden.ndim == 3
            and hidden.shape[1] == 1
            and hidden.shape[0] == 1
            and conv_mask is None
            and cache[0].keys is not None
            and cache[0].keys.shape[2] == S
            and cache[0].offset >= S
        )
        if not steady:
            HITS["fallback"] += 1
            fb_key = f"sliding:{cache[0].keys.shape[2] if cache and cache[0].keys is not None else None}"
            FB[fb_key] = FB.get(fb_key, 0) + 1
            if FB[fb_key] <= 2:
                logger.debug(
                    "sliding decode fallback: keys=%s offset=%s cache=%s conv_mask=%s",
                    (
                        cache[0].keys.shape
                        if cache and cache[0].keys is not None
                        else None
                    ),
                    cache[0].offset if cache else None,
                    type(cache[0]) if cache else None,
                    conv_mask is not None,
                )
            return orig_call(
                self,
                hidden,
                block_states,
                cache=cache,
                conv_mask=conv_mask,
                messages=messages,
            )
        HITS["compiled"] += 1
        key = (id(self), has_msg)
        fn = _STATE.get(key)
        if fn is None:
            fn = _build_layer_fn(self, S, with_messages=has_msg)
            _STATE[key] = fn
        kv = cache[0]
        conv = cache[1]
        end_pre = mx.array(kv.offset, mx.int32)
        idx_pre = mx.array(kv._idx, mx.int32)
        bs_in = (
            block_states
            if block_states is not None
            else mx.zeros((0, 1, 1, hidden.shape[-1]), _f32)
        )
        if _STATS:
            _t0 = time.perf_counter_ns()
        hidden2, bs_out, k2, v2, c0, c1, c2, c3 = fn(
            hidden,
            bs_in,
            kv.keys,
            kv.values,
            *conv.cache,
            end_pre,
            idx_pre,
            messages if has_msg else mx.zeros((1, 1, 4, hidden.shape[-1]), _f32),
        )
        if _STATS:
            CPU_NS["calls"] += 1
            CPU_NS["ns"] += time.perf_counter_ns() - _t0
        kv.keys, kv.values = k2, v2
        kv.offset = kv.offset + 1
        kv._idx = (kv._idx + 1) % S
        conv.cache = [c0, c1, c2, c3]
        return hidden2, bs_out

    cls.__call__ = compiled_call
    cls._compiled_patched = True
    n = sum(1 for l in model.model.language_model.layers if type(l) is cls)

    # ---- global (FullDecoderLayer) with fixed-size ring ----
    from mlx_lm.models.cache import KVCache

    full_cls = L.FullDecoderLayer
    if not getattr(full_cls, "_compiled_patched", False):
        full_orig = full_cls.__call__
        RESERVE = 8192

        def global_call(
            self, hidden, block_states, *, cache=None, conv_mask=None, messages=None
        ):
            kv = cache[0] if cache is not None else None
            eligible = (
                isinstance(kv, KVCache)
                and hidden.ndim == 3
                and hidden.shape[1] == 1
                and hidden.shape[0] == 1
                and conv_mask is None
                and kv.keys is not None
            )
            if not eligible:
                HITS["fallback"] += 1
                FB["global:eligible"] = FB.get("global:eligible", 0) + 1
                if FB["global:eligible"] <= 2:
                    logger.debug(
                        "global decode fallback: cache=%s hidden=%s conv_mask=%s",
                        type(cache),
                        hidden.shape,
                        conv_mask is not None,
                    )
                return full_orig(
                    self,
                    hidden,
                    block_states,
                    cache=cache,
                    conv_mask=conv_mask,
                    messages=messages,
                )
            key = (id(self), id(kv))
            Sg = _RING_SIZE.get(key)
            if Sg is None:
                # one-time ring conversion from the contiguous prefill cache
                Sg = kv.keys.shape[2] + RESERVE
                pad = mx.zeros(
                    (kv.keys.shape[0], kv.keys.shape[1], RESERVE, kv.keys.shape[3]),
                    kv.keys.dtype,
                )
                kv.keys = mx.concatenate([kv.keys, pad], axis=2)
                vpad = mx.zeros(
                    (
                        kv.values.shape[0],
                        kv.values.shape[1],
                        RESERVE,
                        kv.values.shape[3],
                    ),
                    kv.values.dtype,
                )
                kv.values = mx.concatenate([kv.values, vpad], axis=2)
                _RING_SIZE[key] = Sg
            if kv.keys.shape[2] != _RING_SIZE[key]:
                # ring was resized (or state replaced) -> lazy rebuild
                HITS["fallback"] += 1
                FB["global:resize"] = FB.get("global:resize", 0) + 1
                if FB["global:resize"] <= 4:
                    logger.debug(
                        "global ring resize fallback: keys.shape=%s ring=%s offset=%s",
                        kv.keys.shape,
                        _RING_SIZE[key],
                        kv.offset,
                    )
                return full_orig(
                    self,
                    hidden,
                    block_states,
                    cache=cache,
                    conv_mask=conv_mask,
                    messages=messages,
                )
            if kv.offset + 1024 > _RING_SIZE[key]:
                grow = 4096
                pad = mx.zeros(
                    (kv.keys.shape[0], kv.keys.shape[1], grow, kv.keys.shape[3]),
                    kv.keys.dtype,
                )
                kv.keys = mx.concatenate([kv.keys, pad], axis=2)
                vpad = mx.zeros(
                    (kv.values.shape[0], kv.values.shape[1], grow, kv.values.shape[3]),
                    kv.values.dtype,
                )
                kv.values = mx.concatenate([kv.values, vpad], axis=2)
                _RING_SIZE[key] += grow
            HITS["compiled"] += 1
            has_msg = messages is not None
            fkey = (key, has_msg, Sg)
            fn = _STATE.get(fkey)
            if fn is None:
                fn = _build_global_fn(self, _RING_SIZE[key], with_messages=has_msg)
                _STATE[fkey] = fn
            conv = cache[1]
            end_pre = mx.array(kv.offset, mx.int32)
            idx_pre = mx.array(kv.offset % _RING_SIZE[key], mx.int32)
            bs_in = (
                block_states
                if block_states is not None
                else mx.zeros((0, 1, 1, hidden.shape[-1]), _f32)
            )
            if _STATS:
                _t0 = time.perf_counter_ns()
            hidden2, bs_out, k2, v2, c0, c1, c2, c3 = fn(
                hidden,
                bs_in,
                kv.keys,
                kv.values,
                *conv.cache,
                end_pre,
                idx_pre,
                messages if has_msg else mx.zeros((1, 1, 4, hidden.shape[-1]), _f32),
            )
            if _STATS:
                CPU_NS["calls"] += 1
                CPU_NS["ns"] += time.perf_counter_ns() - _t0
            kv.keys, kv.values = k2, v2
            kv.offset = kv.offset + 1
            conv.cache = [c0, c1, c2, c3]
            return hidden2, bs_out

        full_cls.__call__ = global_call
        full_cls._compiled_patched = True

    logger.info(f"compiled decode patch applied ({n} sliding layers)")
    return n
