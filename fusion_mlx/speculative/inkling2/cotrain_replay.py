# SPDX-License-Identifier: Apache-2.0
# Teacher-forced gradient replay of the DSpark markov head against
# harvested token trajectories (M-S1 dataflow step 2). The target model
# and the draft hidden path are frozen constants in the tape: gradients
# flow only into the markov head parameters (markov_w1 + rnn_proj), so
# serving behavior outside the chain stays bit-identical after reload.
#
# Replay walks a harvested stream the same way serving committed it:
# each drafter cycle consumed m+1 tokens (m accepted + bonus), the
# copier cycles consumed m+1 as well but carry no drafter signal. At
# each drafter cycle anchor the eager (non-compiled) chain is unrolled
# with teacher-forced prev tokens and cross-entropy against the
# committed continuation — slot i is trained only while the committed
# token exists and i <= m, so the chain never trains on positions its
# own proposals did not occupy.
from __future__ import annotations

import logging

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

_MAX_CYCLES_PER_STREAM = 64


def prepare_stream(gen, prompt_ids):
    """Re-run the serving prefill path: fresh caches, taps, first anchor.

    Returns the anchor token id, or None when the recorded first token
    does not match the greedy argmax (stale snapshot or sampling drift —
    the stream cannot be replayed faithfully).
    """
    caches = gen.model.make_cache()
    visit_taps, final, logits = gen._target_forward(
        mx.array([list(prompt_ids)]), caches
    )
    gen._init_from_prefill(visit_taps, final)
    anchor = int(mx.argmax(logits[0, -1]).item())
    return anchor


def _cycle_loss_factory(mk, dh, base, rows_f, gt_ids, prev_ids, loss_positions):
    """gt_ids/prev_ids are position-aligned lists covering the full
    teacher-forced unroll 0..max_pos; loss_positions is the set of chain
    depths that carry gradient. With bonus_only the loss lands on one
    deep slot, but the chain must still unroll through the accepted
    prefix to reach the state that slot was proposed from."""
    softcap = mk._softcap
    vb = mk._vocab_bias

    def loss_fn(_model):
        state = mx.zeros((1, mk.rank), dtype=dh.dtype)
        losses = []
        for pos_i, (gt, prev) in enumerate(zip(gt_ids, prev_ids)):
            inputs = mx.concatenate(
                [
                    state,
                    mk.markov_w1(prev.reshape(-1)).astype(dh.dtype),
                    dh[:, pos_i].astype(dh.dtype),
                    rows_f.astype(dh.dtype),
                ],
                axis=-1,
            )
            proj = mk.rnn_proj(inputs).astype(mx.float32)
            r = mk.rank
            gate = mx.sigmoid(proj[:, :r]).astype(dh.dtype)
            kept = (gate * state).astype(dh.dtype)
            blend = (
                (1.0 - gate) * mx.tanh(proj[:, r : 2 * r]).astype(dh.dtype)
            ).astype(dh.dtype)
            state = kept + blend
            if pos_i not in loss_positions:
                continue
            latent = mx.tanh(proj[:, 2 * r :]).astype(dh.dtype)
            bias = latent @ mk._fold_weight.T + mk._fold_bias
            logits = base[:, pos_i].astype(mx.float32) + bias.astype(mx.float32)
            if softcap:
                logits = mx.tanh(logits / softcap) * softcap
            if vb is not None:
                logits = logits + vb
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            losses.append(logp[mx.arange(logits.shape[0]), gt].mean())
        return -mx.mean(mx.stack(losses))

    return loss_fn


def _flatten_arrays(tree):
    out = []

    def visit(t):
        if isinstance(t, mx.array):
            out.append(t)
        elif isinstance(t, dict):
            for v in t.values():
                visit(v)
        elif isinstance(t, (list, tuple)):
            for v in t:
                visit(v)

    visit(tree)
    return out


def replay_cycles(gen, output_ids, cycles, opt, log_every=0, bonus_only=False):
    """Walk committed cycles in order, train the markov head on drafter
    ones. Returns per-stream stats dict. With bonus_only=True only the
    bonus slot (the position the chain got wrong) is trained: accepted
    prefix slots reinforce behavior the head already exhibits, and the
    shared softmax weights perturb calibration on everything else."""
    mk = gen.draft.markov_head
    out_len = len(output_ids)
    pos = 0
    trained = 0
    total_loss = 0.0
    accepts = []
    for c_idx, cyc in enumerate(cycles):
        if pos >= out_len:
            break
        # Harvest contract (omlx_generator records "accepted": len(out)):
        # the accepted field counts COMMITTED tokens of the cycle, i.e.
        # real accepts plus the correction token the chain got wrong.
        committed = int(cyc.get("accepted", 0))
        m = committed - 1
        props = cyc.get("proposed", [])
        copied = bool(cyc.get("copied"))
        consumed = committed
        if copied:
            pos += consumed
            continue
        if c_idx >= _MAX_CYCLES_PER_STREAM:
            break
        if not props or m < 0 or pos + consumed > out_len:
            pos += consumed
            continue
        # Data-drift guard: accepted proposals must match the committed
        # tokens exactly, else this stream was produced by a different
        # snapshot and replaying it would teach the wrong mapping.
        if list(output_ids[pos + 1 : pos + 1 + m]) != [int(t) for t in props[:m]]:
            logger.debug(
                "cotrain: cycle %d props mismatch at pos %d, stream skipped",
                c_idx,
                pos,
            )
            return None
        k = len(props)
        # Trainable slots: accepted prefix plus the bonus slot (the one
        # position the chain got wrong — the informative example). With
        # bonus_only only the bonus slot carries gradient.
        if bonus_only:
            slots = [m] if (m < k and pos + 1 + m < out_len) else []
        else:
            slots = list(range(m))
            if m < k and pos + 1 + m < out_len:
                slots.append(m)
        if not slots:
            pos += consumed
            continue
        max_pos = max(slots)
        anchor = int(output_ids[pos])
        rope_off = gen._pos0 + gen._taps.shape[1]
        dh = mx.stop_gradient(
            gen._block_hidden(mx.array(anchor, dtype=mx.int32), rope_off)
        )
        base = mx.stop_gradient(gen.draft._logits(dh))
        n = gen._taps.shape[1]
        mk.prepare_block(dh, gen._taps, [n], [0])
        rows_f = mk._rows_f
        gt_ids = [int(output_ids[pos + 1 + i]) for i in range(max_pos + 1)]
        prev_ids = [
            mx.array([int(output_ids[pos + i])], dtype=mx.int32)
            for i in range(max_pos + 1)
        ]
        loss_fn = _cycle_loss_factory(
            mk, dh, base, rows_f, gt_ids, prev_ids, set(slots)
        )

        def wrapped(_model, _fn=loss_fn):
            return _fn(_model)

        loss, grads = nn.value_and_grad(mk, wrapped)(mk)
        opt.update(mk, grads)
        flat = _flatten_arrays(mk.parameters())
        lval = float(loss.item())
        mx.eval(*flat)
        total_loss += lval
        trained += 1
        accepts.append(m)
        pos += consumed
        if log_every and trained % log_every == 0:
            logger.info(
                "cotrain: cycle=%d loss=%.4f mean_loss=%.4f",
                trained,
                lval,
                total_loss / trained,
            )
    if trained == 0:
        return None
    return {
        "loss": total_loss / trained,
        "accept": sum(accepts) / max(1, len(accepts)),
        "n_cycles": trained,
    }


def replay_stream_grads(gen, stream, opt, bonus_only=False):
    """Replay one harvested stream: prefill, walk cycles, update the
    markov head. Returns stats or None when the stream is unusable."""
    prompt_ids = stream.get("prompt_ids") or []
    output_ids = stream.get("output_ids") or []
    cycles = stream.get("cycles") or []
    drafter = [c for c in cycles if not c.get("copied")]
    if not prompt_ids or len(output_ids) < 2 or not drafter:
        return None
    try:
        anchor = prepare_stream(gen, prompt_ids)
    except Exception:
        logger.warning("cotrain: prefill replay failed", exc_info=True)
        return None
    if anchor is None or anchor != int(output_ids[0]):
        logger.debug("cotrain: first-token mismatch, stream skipped")
        return None
    return replay_cycles(gen, output_ids, cycles, opt, bonus_only=bonus_only)
