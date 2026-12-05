# SPDX-License-Identifier: Apache-2.0
import types

import mlx.core as mx
import pytest
from mlx.optimizers import Adam

from fusion_mlx.patches.inkling2.omlx_impl.dspark import (
    Inkling2DSparkConfig,
    Inkling2MarkovHead,
)
from fusion_mlx.speculative.inkling2.cotrain_replay import (
    replay_cycles,
    replay_stream_grads,
)


def tiny_head(vocab=16, hidden=8, rank=4, taps=2):
    cfg = Inkling2DSparkConfig(
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=8,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        local_layer_ids=[0],
        sliding_window=32,
        block_size=8,
        markov_rank=rank,
        target_layer_ids=[0, 1],
        vocab_size=vocab,
        unpadded_vocab_size=vocab,
        final_logit_softcapping=0.0,
    )
    head = Inkling2MarkovHead(cfg)
    head._fold_weight = mx.zeros((vocab, rank), dtype=mx.bfloat16)
    head._fold_bias = mx.zeros((vocab,), dtype=mx.bfloat16)
    head._alpha = mx.full((taps,), 1.0 / taps, dtype=mx.bfloat16)
    mx.eval(head.parameters())
    return head, cfg


def fake_gen(head, hidden=8, taps=2, block=8):
    k_fixed = block - 1

    def logits_fn(dh):
        return mx.zeros((1, k_fixed, head._fold_weight.shape[0]), dtype=mx.float32)

    gen = types.SimpleNamespace()
    gen.draft = types.SimpleNamespace(markov_head=head, _logits=logits_fn)
    gen._taps = mx.zeros((1, 4, taps * hidden), dtype=mx.float16)
    gen._pos0 = 0
    gen._block_hidden = lambda anchor, rope_off: mx.zeros(
        (1, k_fixed, hidden), dtype=mx.float16
    )
    gen.model = None
    return gen


def make_stream():
    # cycle0: anchor out[0], accepted 2 of [5,6,7], bonus 9 -> consumes 3
    # cycle1: copied, accepted 1 -> consumes 2 (no training)
    # cycle2: anchor out[5], accepted 1 of [11,12], bonus 13 -> consumes 2
    output_ids = [1, 5, 6, 9, 4, 11, 11, 13, 8, 9, 10]
    cycles = [
        {"proposed": [5, 6, 7], "accepted": 2, "copied": False},
        {"proposed": [4, 4, 4], "accepted": 1, "copied": True},
        {"proposed": [11, 12], "accepted": 1, "copied": False},
    ]
    return output_ids, cycles


def test_replay_trains_only_drafter_cycles():
    head, _ = tiny_head()
    gen = fake_gen(head)
    output_ids, cycles = make_stream()
    opt = Adam(0.0)
    stats = replay_cycles(gen, output_ids, cycles, opt)
    assert stats is not None
    assert stats["n_cycles"] == 2
    assert stats["accept"] == pytest.approx(1.5)


def test_replay_updates_head_params():
    head, _ = tiny_head()
    # Non-zero fold so the latent path carries gradient into rnn_proj.
    vocab, rank = head._fold_weight.shape
    head._fold_weight = mx.zeros((vocab, rank), dtype=mx.bfloat16)
    head._fold_weight[:, 0] = 1.0
    mx.eval(head._fold_weight)
    gen = fake_gen(head)
    output_ids, cycles = make_stream()
    before = float(mx.abs(mx.array(head.rnn_proj.weight)).sum().item())
    opt = Adam(0.05)
    for _ in range(5):
        stats = replay_cycles(gen, output_ids, cycles, opt)
        assert stats is not None
    after = mx.array(head.rnn_proj.weight)
    assert float(mx.max(mx.abs(after - before)).item()) > 0.0


def test_replay_reduces_loss():
    head, _ = tiny_head()
    # Give the fold a real mapping so CE has signal to descend.
    vocab, rank = head._fold_weight.shape
    # Row-distinct fold: identical rows make logits vocab-constant and CE
    # degenerate (log V) regardless of the chain state.
    vals = mx.array([((j * 7) % 5 - 2) / 3.0 for j in range(vocab)])
    head._fold_weight = mx.zeros((vocab, rank), dtype=mx.bfloat16)
    head._fold_weight[:, 0] = vals.astype(mx.bfloat16)
    mx.eval(head._fold_weight)
    gen = fake_gen(head)
    output_ids, cycles = make_stream()
    opt = Adam(0.05)
    losses = []
    for _ in range(30):
        stats = replay_cycles(gen, output_ids, cycles, opt)
        losses.append(stats["loss"])
    assert losses[-1] < losses[0]


def test_replay_skips_drifted_stream():
    head, _ = tiny_head()
    gen = fake_gen(head)
    output_ids, cycles = make_stream()
    output_ids[1] = 99  # accepted proposal no longer matches committed token
    opt = Adam(0.05)
    assert replay_cycles(gen, output_ids, cycles, opt) is None


def _full_gen(head, first_token, taps_width=5):
    """fake_gen plus the prefill trio replay_stream_grads needs."""

    class FakeFullGen(types.SimpleNamespace):
        def make_cache(self):
            return object()

        def _target_forward(self, tokens, caches):
            v = mx.zeros((1, 4, 8), dtype=mx.float16)
            lg = mx.full((1, 1, 16), -1e9, dtype=mx.float32)
            lg[0, 0, first_token] = 10.0
            return [v], v, lg

        def _init_from_prefill(self, visit_taps, final_tap):
            self._taps = mx.concatenate(visit_taps + [final_tap], axis=-1)
            self._pos0 = 0

    gen = FakeFullGen()
    gen.model = types.SimpleNamespace(make_cache=lambda: object())
    gen.draft = fake_gen(head).draft
    gen._block_hidden = fake_gen(head)._block_hidden
    gen._taps = mx.zeros((1, taps_width, 16), dtype=mx.float16)
    gen._pos0 = 0
    return gen


def test_replay_stream_grads_end_to_end():
    head, _ = tiny_head()
    gen = _full_gen(head, first_token=1)
    stream = {
        "prompt_ids": [1, 2, 3],
        "output_ids": [1, 5, 6, 9, 4],
        "n_cycles": 1,
        "cycles": [{"proposed": [5, 6, 7], "accepted": 2, "copied": False}],
    }
    opt = Adam(0.01)
    stats = replay_stream_grads(gen, stream, opt)
    assert stats is not None
    assert stats["n_cycles"] == 1


def test_replay_stream_rejects_first_token_mismatch():
    head, _ = tiny_head()
    gen = _full_gen(head, first_token=3)
    stream = {
        "prompt_ids": [1, 2, 3],
        "output_ids": [1, 5, 6],
        "cycles": [{"proposed": [5], "accepted": 1, "copied": False}],
    }
    assert replay_stream_grads(gen, stream, Adam(0.01)) is None
