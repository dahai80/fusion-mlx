# M3 incr-1: KV-cache-bearing TP forward parity tests (qwen3_forward).
# Cached chunked forward == full no-cache forward (tp1), and emulated tp2
# sharded cached decode == tp1 full reference (contiguous-range shards).
import pytest

mx = pytest.importorskip("mlx.core", reason="real mlx required")
import mlx.core as mx

from fusion_mlx.tp.qwen3_forward import (
    Qwen3TPShard,
    TPKeyValueCache,
    emulated_forward_hidden,
    emulated_step_logits,
)


class _Cfg:
    layers = 2
    hidden = 16
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8
    inter = 32
    vocab = 32
    rope_theta = 10000.0
    rms_norm_eps = 1e-6
    group_size = None
    bits = None


def _params(seed=0):
    keys = []
    for i in range(_Cfg.layers):
        a = f"model.layers.{i}"
        keys += [
            (
                f"{a}.self_attn.q_proj.weight",
                (_Cfg.num_heads * _Cfg.head_dim, _Cfg.hidden),
            ),
            (
                f"{a}.self_attn.k_proj.weight",
                (_Cfg.num_kv_heads * _Cfg.head_dim, _Cfg.hidden),
            ),
            (
                f"{a}.self_attn.v_proj.weight",
                (_Cfg.num_kv_heads * _Cfg.head_dim, _Cfg.hidden),
            ),
            (
                f"{a}.self_attn.o_proj.weight",
                (_Cfg.hidden, _Cfg.num_heads * _Cfg.head_dim),
            ),
            (f"{a}.mlp.gate_proj.weight", (_Cfg.inter, _Cfg.hidden)),
            (f"{a}.mlp.up_proj.weight", (_Cfg.inter, _Cfg.hidden)),
            (f"{a}.mlp.down_proj.weight", (_Cfg.hidden, _Cfg.inter)),
            (f"{a}.input_layernorm.weight", (_Cfg.hidden,)),
            (f"{a}.post_attention_layernorm.weight", (_Cfg.hidden,)),
            (f"{a}.self_attn.q_norm.weight", (_Cfg.head_dim,)),
            (f"{a}.self_attn.k_norm.weight", (_Cfg.head_dim,)),
        ]
    keys += [
        ("model.embed_tokens.weight", (_Cfg.vocab, _Cfg.hidden)),
        ("model.norm.weight", (_Cfg.hidden,)),
    ]
    p = {}
    for idx, (name, shape) in enumerate(keys):
        k = mx.random.key(seed * 1000 + idx)
        scale = 0.3 / (shape[0] ** 0.5 if len(shape) > 1 else 1.0)
        p[name] = mx.random.normal(shape, key=k) * scale
    return p


def _shard_contig(w, rank, tp, axis):
    per = w.shape[axis] // tp
    sl = [slice(None)] * w.ndim
    sl[axis] = slice(rank * per, (rank + 1) * per)
    return w[tuple(sl)]


_AXIS = {
    "q_proj": 0,
    "k_proj": 0,
    "v_proj": 0,
    "o_proj": 1,
    "gate_proj": 0,
    "up_proj": 0,
    "down_proj": 1,
    "embed_tokens": 0,
}


def _shard_params(params, rank, tp):
    out = {}
    for name, w in params.items():
        axis = None
        for marker, ax in _AXIS.items():
            if marker in name:
                axis = ax
                break
        out[name] = _shard_contig(w, rank, tp, axis) if axis is not None else w
    return out


def _emulated_forward(shards, ids, start_pos, caches):
    # Shared-residual emulation == all_sum inside each block (plan §八
    # evidence chain #2). Summing per-rank forward_hidden outputs would
    # double-count the residual stream once per rank.
    return emulated_forward_hidden(shards, ids, caches, start_pos=start_pos)


def test_tp1_cached_chunked_matches_full_forward():
    shard = Qwen3TPShard(_Cfg(), _params(), 0, 1)
    ids = mx.array([[3, 7, 11, 5, 2, 13, 9, 6]])
    ref = shard.forward_hidden(ids, lambda o: o)
    cache = TPKeyValueCache(_Cfg.layers)
    x = shard.forward_hidden(ids[:, :5], lambda o: o, start_pos=0, cache=cache)
    for pos in range(5, 8):
        x = shard.forward_hidden(
            ids[:, pos : pos + 1], lambda o: o, start_pos=pos, cache=cache
        )
    assert int(cache.offset) == 8
    diff = mx.abs(x[:, -1, :] - ref[:, -1, :]).max().item()
    assert diff < 1e-3, f"cached vs full hidden mismatch {diff}"


def test_tp1_cached_decode_greedy_matches_full_recompute():
    shard = Qwen3TPShard(_Cfg(), _params(seed=3), 0, 1)
    prompt = mx.array([[1, 4, 9, 14]])
    cache = TPKeyValueCache(_Cfg.layers)
    tok = prompt
    pos = 0
    generated = []
    for step in range(4):
        logits = shard.step_logits(tok, lambda o: o, cache)
        nxt = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        generated.append(nxt)
        tok = mx.array([[nxt]])
        pos += tok.shape[1]
    # Reference: full recompute each step, no cache.
    seq = [int(t) for t in prompt[0].tolist()]
    for _ in range(4):
        ref_logits = shard.logits(
            shard.forward_hidden(mx.array([seq]), lambda o: o), lambda o: o
        )
        seq.append(int(mx.argmax(ref_logits[:, -1, :], axis=-1).item()))
    assert generated == seq[-4:]


def test_emulated_tp2_cached_decode_matches_tp1():
    params = _params(seed=7)
    tp = 2
    shards = [
        Qwen3TPShard(_Cfg(), _shard_params(params, r, tp), r, tp) for r in range(tp)
    ]
    tp1 = Qwen3TPShard(_Cfg(), params, 0, 1)
    caches = [TPKeyValueCache(_Cfg.layers) for _ in range(tp)]
    cache1 = TPKeyValueCache(_Cfg.layers)
    ids = mx.array([[5, 2, 8, 1, 12, 4]])
    # Prefill chunk then two decode steps on both paths.
    x_tp1 = tp1.forward_hidden(ids[:, :4], lambda o: o, start_pos=0, cache=cache1)
    x_emu = _emulated_forward(shards, ids[:, :4], 0, caches)
    d = mx.abs(x_tp1 - x_emu).max().item()
    assert d < 1e-3, f"prefill tp2-vs-tp1 mismatch {d}"
    seq = ids[:, :4]
    for pos in range(4, 6):
        tok = ids[:, pos : pos + 1]
        l_tp1 = tp1.step_logits(tok, lambda o: o, cache1)
        l_emu = emulated_step_logits(shards, tok, caches)
        d = mx.abs(l_tp1 - l_emu).max().item()
        assert d < 1e-3, f"decode logits mismatch at pos {pos}: {d}"
        seq = mx.concatenate([seq, tok], axis=1)


def test_cache_reset_clears_state():
    cache = TPKeyValueCache(2)
    k = mx.zeros((1, 1, 3, 8))
    cache.append(0, k, k)
    cache.offset = 3
    cache.reset()
    assert cache.keys[0] is None
    assert int(cache.offset) == 0
