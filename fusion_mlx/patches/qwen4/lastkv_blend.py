import logging

import mlx.core as mx

logger = logging.getLogger(__name__)

NUM_DONOR_HEADS = 2
HALF_ROPE = 32
NOPE_DIM = 192
HEADS_PER_KV_GROUP = 8
BLEND_KEY_PREFIX = "blend_params."

_ACTIVE_KEYS = (
    "mk_nope_hi",
    "mk_rope_a_hi",
    "mk_rope_b_hi",
    "mv_hi",
    "dynq_w1",
    "dynq_w2",
    "dynq_w3",
    "dyno_w1",
    "dyno_w2",
    "dyno_wq",
)


def _rms(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.sqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps)


class LastKVBlendParams:
    __slots__ = (
        "mk_nope",
        "rope_a",
        "rope_b",
        "mv",
        "dynq_w1",
        "dynq_w2",
        "dynq_w3",
        "dyno_w1",
        "dyno_w2",
        "dyno_wq",
    )

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw[k])


def load_blend_params(
    alphas_path: str, consumer_layers
) -> dict[int, LastKVBlendParams]:
    consumers = sorted(int(c) for c in consumer_layers)
    if len(set(consumers)) != len(consumers):
        raise ValueError(f"duplicate consumer layers: {consumer_layers}")
    weights = mx.load(str(alphas_path))
    missing = [
        BLEND_KEY_PREFIX + k
        for k in _ACTIVE_KEYS
        if BLEND_KEY_PREFIX + k not in weights
    ]
    if missing:
        raise ValueError(f"alphas file missing active blend tensors: {missing}")
    rows = weights[BLEND_KEY_PREFIX + "mk_nope_hi"].shape[0]
    if rows != len(consumers):
        raise ValueError(
            f"alphas file has {rows} consumer rows but {len(consumers)} consumer "
            f"layers were requested {consumers}"
        )
    params: dict[int, LastKVBlendParams] = {}
    for row, layer in enumerate(consumers):
        params[layer] = LastKVBlendParams(
            mk_nope=weights[BLEND_KEY_PREFIX + "mk_nope_hi"][row],
            rope_a=weights[BLEND_KEY_PREFIX + "mk_rope_a_hi"][row],
            rope_b=weights[BLEND_KEY_PREFIX + "mk_rope_b_hi"][row],
            mv=weights[BLEND_KEY_PREFIX + "mv_hi"][row],
            dynq_w1=weights[BLEND_KEY_PREFIX + "dynq_w1"][row],
            dynq_w2=weights[BLEND_KEY_PREFIX + "dynq_w2"][row],
            dynq_w3=weights[BLEND_KEY_PREFIX + "dynq_w3"][row],
            dyno_w1=weights[BLEND_KEY_PREFIX + "dyno_w1"][row],
            dyno_w2=weights[BLEND_KEY_PREFIX + "dyno_w2"][row],
            dyno_wq=weights[BLEND_KEY_PREFIX + "dyno_wq"][row],
        )
    logger.info(
        "loaded LastKV blend params for %d consumer layers %s from %s",
        len(consumers),
        consumers,
        alphas_path,
    )
    return params


def _dynq_residual(qpast, qn, p):
    qn_u = qn / _rms(qn)
    h1 = mx.matmul(qn_u[..., None, :], p.dynq_w1)[..., 0, :]
    h3 = mx.matmul(qn_u[..., None, :], p.dynq_w3)[..., 0, :]
    dq = mx.matmul((silu(h1) * h3)[..., None, :], p.dynq_w2)[..., 0, :]
    return qpast + mx.tanh(dq) * _rms(qpast)


def _silu(x):
    return x / (1.0 + mx.exp(-x))


silu = _silu


def donor_queries(q: mx.array, p: LastKVBlendParams):
    in_shape = q.shape
    head_dim_shape = in_shape[-2:]
    flat = q.reshape((-1,) + head_dim_shape)
    n, h, d = flat.shape
    groups = h // HEADS_PER_KV_GROUP
    heads_per_group = HEADS_PER_KV_GROUP
    q32 = flat.astype(mx.float32)
    q0 = q32[..., :HALF_ROPE]
    q1 = q32[..., HALF_ROPE : 2 * HALF_ROPE]
    qn = q32[..., 2 * HALF_ROPE :]
    group_of = mx.arange(h) // 8
    qn_grouped = qn.reshape(n, groups, heads_per_group, NOPE_DIM)
    nope_all = mx.zeros((n, NUM_DONOR_HEADS, groups, heads_per_group, NOPE_DIM))
    for donor_head in range(NUM_DONOR_HEADS):
        w_d = p.mk_nope[donor_head * NOPE_DIM : (donor_head + 1) * NOPE_DIM]
        for i in range(groups):
            nope_all = nope_all.at[:, donor_head, i].add(
                mx.matmul(qn_grouped[:, i], w_d[:, i * NOPE_DIM : (i + 1) * NOPE_DIM].T)
            )
    nope_flat = nope_all.transpose(0, 2, 3, 1, 4).reshape(
        n, h, NUM_DONOR_HEADS * NOPE_DIM
    )
    nope_flat = _dynq_residual(nope_flat, qn, p)
    q_his = []
    for donor_head in range(NUM_DONOR_HEADS):
        a_d = p.rope_a[donor_head]
        b_d = p.rope_b[donor_head]
        a_h = a_d[group_of]
        b_h = b_d[group_of]
        r0 = a_h * q0 + b_h * q1
        r1 = -b_h * q0 + a_h * q1
        nope_d = nope_flat[..., donor_head * NOPE_DIM : (donor_head + 1) * NOPE_DIM]
        q_hi = mx.concatenate([r0, r1, nope_d], axis=-1)
        q_his.append(q_hi.astype(q.dtype).reshape(in_shape))
    return q_his[0], q_his[1]


def combine_donor_out(
    acc0: mx.array,
    acc1: mx.array,
    out_own: mx.array,
    qn: mx.array,
    p: LastKVBlendParams,
) -> mx.array:
    out_shape = out_own.shape
    flat0 = acc0.reshape((-1,) + out_shape[-2:]).astype(mx.float32)
    flat1 = acc1.reshape((-1,) + out_shape[-2:]).astype(mx.float32)
    own = out_own.reshape((-1,) + out_shape[-2:]).astype(mx.float32)
    qn_f = qn.reshape((-1, out_shape[-2], qn.shape[-1])).astype(mx.float32)
    n, h, d = flat0.shape
    oh = mx.concatenate([flat0, flat1], axis=-1)
    o_lin = mx.zeros((n, h, d))
    for i in range(NUM_DONOR_HEADS):
        cols = p.mv[:, i * d : (i + 1) * d]
        sel = [head for head in range(h) if head // 8 == i]
        gathered = mx.matmul(oh[:, sel, :], cols)
        o_lin = o_lin.at[:, sel, :].add(gathered)
    comb = own + o_lin
    oh_u = oh / _rms(oh)
    qn_u = qn_f / _rms(qn_f)
    g1 = _silu(mx.matmul(oh_u[:, :, None, :], p.dyno_w1)[:, :, 0, :])
    gq = mx.matmul(qn_u[:, :, None, :], p.dyno_wq)[:, :, 0, :]
    do = mx.matmul((g1 * gq)[..., None, :], p.dyno_w2)[..., 0, :]
    comb = comb + mx.tanh(do) * _rms(o_lin)
    return comb.astype(out_own.dtype).reshape(out_shape)
