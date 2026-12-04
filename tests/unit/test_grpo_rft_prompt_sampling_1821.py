# #1821: GRPO/RFT rollout sampling must use the chat template (assistant
# distribution) and support a repetition penalty — raw tokenizer.encode with
# a bare sampler produced degenerate completions (repetition loops, thinking
# blocks) that collapsed usable reward density to ~10-15% on live rounds.

import mlx.core as mx
import pytest

from fusion_mlx.training.grpo import GRPOConfig, GRPOTrainer
from fusion_mlx.training.rft import RFTConfig, RFTTrainer


class TemplateTokenizer:
    def __init__(self):
        self.eos_token_id = 15
        self.encoded = []

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True):
        assert tokenize is True
        assert add_generation_prompt is True
        return [1, 2, 3]

    def encode(self, text):
        self.encoded.append(text)
        return [9, 9]

    def decode(self, ids):
        return "x" * len(ids)


class RawTokenizer:
    def __init__(self):
        self.eos_token_id = 15

    def encode(self, text):
        return [9, 9]

    def decode(self, ids):
        return "x" * len(ids)


def _trainer(cls, cfg, tokenizer):
    return cls(model=None, tokenizer=tokenizer, model_path="unused", config=cfg)


def test_grpo_encode_prompt_uses_chat_template():
    tok = TemplateTokenizer()
    t = _trainer(GRPOTrainer, GRPOConfig(), tok)
    ids = t._encode_prompt("do the thing")
    assert ids == [1, 2, 3]
    assert tok.encoded == []


def test_grpo_encode_prompt_falls_back_without_template():
    tok = RawTokenizer()
    t = _trainer(GRPOTrainer, GRPOConfig(), tok)
    ids = t._encode_prompt("do the thing")
    assert ids == [9, 9]


def test_grpo_encode_prompt_disabled_uses_raw():
    tok = TemplateTokenizer()
    t = _trainer(GRPOTrainer, GRPOConfig(use_chat_template=False), tok)
    ids = t._encode_prompt("do the thing")
    assert ids == [9, 9]
    assert tok.encoded == ["do the thing"]


def test_rft_encode_prompt_uses_chat_template():
    tok = TemplateTokenizer()
    t = _trainer(RFTTrainer, RFTConfig(), tok)
    assert t._encode_prompt("p") == [1, 2, 3]


def test_rft_encode_prompt_falls_back_without_template():
    tok = RawTokenizer()
    t = _trainer(RFTTrainer, RFTConfig(), tok)
    assert t._encode_prompt("p") == [9, 9]


def _stub_generate(monkeypatch, captured):
    def fake_generate_step(
        prompt, model, max_tokens=16, sampler=None, logits_processors=None, **kwargs
    ):
        captured["sampler"] = sampler
        captured["processors"] = logits_processors
        yield mx.array(5), None

    import sys

    import mlx_lm.generate  # noqa: F401 -- ensure module is loaded

    monkeypatch.setattr(
        sys.modules["mlx_lm.generate"], "generate_step", fake_generate_step
    )


def test_grpo_repetition_penalty_builds_processors(monkeypatch):
    captured = {}
    _stub_generate(monkeypatch, captured)
    tok = TemplateTokenizer()
    t = _trainer(
        GRPOTrainer,
        GRPOConfig(group_size=1, temperature=0.7, repetition_penalty=1.1),
        tok,
    )
    t._sample_completions([1, 2, 3], 1)
    assert captured["sampler"] is not None
    assert len(captured["processors"]) > 0


def test_grpo_penalty_disabled_passes_no_processors(monkeypatch):
    captured = {}
    _stub_generate(monkeypatch, captured)
    tok = TemplateTokenizer()
    t = _trainer(
        GRPOTrainer,
        GRPOConfig(group_size=1, temperature=0.7, repetition_penalty=1.0),
        tok,
    )
    t._sample_completions([1, 2, 3], 1)
    assert captured["sampler"] is not None
    assert captured["processors"] == []


def test_rft_repetition_penalty_builds_processors(monkeypatch):
    captured = {}
    _stub_generate(monkeypatch, captured)
    tok = TemplateTokenizer()
    t = _trainer(
        RFTTrainer,
        RFTConfig(num_samples=1, temperature=0.7, repetition_penalty=1.1),
        tok,
    )
    t._sample_completions([1, 2, 3], 1)
    assert len(captured["processors"]) > 0


def test_config_defaults_exposed_in_to_dict():
    g = GRPOConfig().to_dict()
    r = RFTConfig().to_dict()
    assert g["use_chat_template"] is True
    assert g["repetition_penalty"] == pytest.approx(1.1)
    assert r["use_chat_template"] is True
    assert r["repetition_penalty"] == pytest.approx(1.1)
