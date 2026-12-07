# SPDX-License-Identifier: Apache-2.0
import mlx.core as mx


class _FakeDraft:
    class config:
        sliding_window = 4


def _make_gen(monkeypatch, calls):
    from fusion_mlx.speculative.inkling2.omlx_generator import (
        Inkling2OmlxGenerator,
    )

    gen = Inkling2OmlxGenerator.__new__(Inkling2OmlxGenerator)
    gen.dtype = mx.float32
    gen.draft = _FakeDraft()
    gen._caches = []

    def fake_forward(tokens, caches, row_exact=False):
        calls.append(int(tokens.shape[1]))
        n = int(tokens.shape[1])
        taps = [mx.ones((1, n, 2), dtype=mx.float32)]
        final = mx.full((1, n, 2), 2.0, dtype=mx.float32)
        logits = mx.zeros((1, n, 8), dtype=mx.float32)
        return taps, final, logits

    gen._target_forward = fake_forward
    return gen


def test_short_prompt_single_forward(monkeypatch):
    calls = []
    gen = _make_gen(monkeypatch, calls)
    taps, final, logits = gen._prefill_forward(list(range(10)))
    assert calls == [10]
    assert int(taps[0].shape[1]) == 10


def test_long_prompt_chunked_and_trimmed(monkeypatch):
    calls = []
    gen = _make_gen(monkeypatch, calls)
    monkeypatch.setenv("FUSION_INKLING2_PREFILL_CHUNK_TOKENS", "4")
    prompt = list(range(11))
    taps, final, logits = gen._prefill_forward(prompt)
    assert calls == [4, 4, 3]
    window = 3
    assert int(taps[0].shape[1]) == int(final.shape[1])
    assert int(taps[0].shape[1]) <= window
    assert int(logits.shape[1]) == 3


def test_chunk_disabled_env(monkeypatch):
    calls = []
    gen = _make_gen(monkeypatch, calls)
    monkeypatch.setenv("FUSION_INKLING2_PREFILL_CHUNK_TOKENS", "0")
    gen._prefill_forward(list(range(10)))
    assert calls == [10]
