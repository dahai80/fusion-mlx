# SPDX-License-Identifier: Apache-2.0
"""#1817: spec-verify bonus token must sample at temp > 0.

With the argmax bonus, a temp-0.7 request on any greedy spec path
(suffix/draft-model, dflash, dflash2, dspine fallback) emitted a
near-greedy chain: identical prompts produced identical completions,
collapsing replica variance. The bonus token is now drawn from the
target distribution via the request's sampler; greedy requests keep
the argmax bonus (sampler=None).
"""

import mlx.core as mx

from fusion_mlx.scheduler.spec_decode import (
    _run_spec_verify,
    _spec_bonus_sampler,
)

V = 8


class _FakeModel:
    def __init__(self, logits_rows):
        self.logits_rows = logits_rows

    def __call__(self, tokens, cache=None):
        k = int(tokens.shape[1])
        return mx.stack(self.logits_rows[:k])[None]


def _row(peak: int):
    logits = mx.zeros((V,))
    logits = mx.where(mx.arange(V) == peak, 10.0, logits)
    return logits


def _two_step_setup():
    # D1=2, D2=3. After D1 the target peaks on 3 (accept), after D2 on 4.
    draft = [2, 3]
    model = _FakeModel([_row(3), _row(4)])
    return draft, model


class TestSampledBonus:
    def test_bonus_sampled_when_sampler_given(self):
        draft, model = _two_step_setup()

        def sampler(row):
            return mx.array(6)

        verified, n_accepted, processed = _run_spec_verify(
            model,
            current_token=1,
            draft_tokens=draft,
            prompt_cache=[],
            sampled_from_regular=2,
            sampler=sampler,
        )
        assert n_accepted == 2
        assert verified[:2] == [2, 3]
        assert verified[-1] == 6

    def test_bonus_argmax_when_sampler_none(self):
        draft, model = _two_step_setup()
        verified, n_accepted, _ = _run_spec_verify(
            model,
            current_token=1,
            draft_tokens=draft,
            prompt_cache=[],
            sampled_from_regular=2,
        )
        assert n_accepted == 2
        assert verified == [2, 3, 4]

    def test_d1_reject_emits_sampled_regular_token(self):
        draft, model = _two_step_setup()
        verified, n_accepted, processed = _run_spec_verify(
            model,
            current_token=1,
            draft_tokens=[5, 3],
            prompt_cache=[],
            sampled_from_regular=2,
            sampler=lambda row: _row(6),
        )
        assert verified == [2]
        assert n_accepted == 0
        assert processed == 0


class TestBonusSamplerBuilder:
    def _params(self, **kw):
        from fusion_mlx.request import SamplingParams

        defaults = dict(max_tokens=16, temperature=0.7)
        defaults.update(kw)
        return SamplingParams(**defaults)

    def test_greedy_returns_none(self):
        assert _spec_bonus_sampler(self._params(temperature=0.0)) is None

    def test_sampled_returns_callable_in_vocab(self):
        sampler = _spec_bonus_sampler(self._params(temperature=0.7, top_p=0.9))
        assert sampler is not None
        token = int(sampler(_row(3)).item())
        assert 0 <= token < V

    def test_none_params_returns_none(self):
        assert _spec_bonus_sampler(None) is None
