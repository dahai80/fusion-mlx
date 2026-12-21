# Issue #2004: json_schema response_format silently returned zero tokens.
# llguidance puts the matcher in an error state for schemas with keys it
# does not implement (e.g. uniqueItems); the error-state matcher's initial
# bitmask allows only EOS, so the first decode step emits EOS and the
# request returns 200 with empty content. The matcher error was never
# checked. These tests pin the fix: error state is detected at creation,
# definite compilation failures surface as a structured 400, and backend
# unavailability keeps the historical unconstrained behavior.

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from fusion_mlx.api.grammar import create_llguidance_matcher
from fusion_mlx.api.openai.grammar import _compile_grammar_for_request
from fusion_mlx.api.openai_models import ChatCompletionRequest
from fusion_mlx.exceptions import GrammarCompileError


def _request(schema):
    return ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "role_response", "strict": True, "schema": schema},
        },
    )


_UNIQUE_ITEMS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["refs"],
    "properties": {
        "refs": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string"},
        }
    },
}


def _fake_hf_tokenizer():
    tok = MagicMock()
    tok.eos_token_id = 2
    tok.bos_token_id = 1
    tok.all_special_ids = [1, 2]
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5}
    tok.get_vocab.return_value = vocab
    id_to_tok = {v: k for k, v in vocab.items()}
    tok.convert_ids_to_tokens = lambda idx: id_to_tok.get(idx)
    tok.encode.return_value = [3, 4, 5]
    return tok


@pytest.fixture()
def fake_llguidance(monkeypatch):
    """Install a controllable fake for the llguidance module boundary."""

    state = {"error": None}

    class _FakeMatcher:
        def __init__(self, tokenizer, grammar):
            self.error = state["error"]

        def is_error(self):
            return self.error is not None

        def get_error(self):
            return self.error

    class _FakeWrapper:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

    class _FakeLLTokenizer:
        def __init__(self, wrapper):
            self.wrapper = wrapper

    import llguidance

    monkeypatch.setattr(llguidance, "LLMatcher", _FakeMatcher)
    monkeypatch.setattr(llguidance, "TokenizerWrapper", _FakeWrapper)
    monkeypatch.setattr(llguidance, "LLTokenizer", _FakeLLTokenizer)
    return state


class TestMatcherErrorState:
    def test_error_matcher_returns_none_by_default(self, fake_llguidance):
        fake_llguidance["error"] = 'Unimplemented keys: ["uniqueItems"]'
        matcher = create_llguidance_matcher(_fake_hf_tokenizer(), {"json_schema": "{}"})
        assert matcher is None

    def test_healthy_matcher_still_returned(self, fake_llguidance):
        matcher = create_llguidance_matcher(_fake_hf_tokenizer(), {"json_schema": "{}"})
        assert matcher is not None

    def test_error_matcher_raises_when_requested(self, fake_llguidance):
        fake_llguidance["error"] = 'Unimplemented keys: ["uniqueItems"]'
        with pytest.raises(GrammarCompileError) as exc:
            create_llguidance_matcher(
                _fake_hf_tokenizer(),
                {"json_schema": "{}"},
                raise_on_error=True,
            )
        assert "uniqueItems" in str(exc.value)


class TestCompileRequestSurface:
    def test_definite_compile_failure_raises_400(self, fake_llguidance, monkeypatch):
        fake_llguidance["error"] = 'Unimplemented keys: ["uniqueItems"]'
        from fusion_mlx.api.openai import grammar as g

        monkeypatch.setattr(
            g, "resolve_grammar_backend", lambda *_: g.GrammarBackend.LLGUIDANCE
        )
        engine = SimpleNamespace(_tokenizer=_fake_hf_tokenizer())
        with pytest.raises(HTTPException) as exc:
            _compile_grammar_for_request(engine, _request(_UNIQUE_ITEMS_SCHEMA))
        assert exc.value.status_code == 400
        assert "uniqueItems" in str(exc.value.detail)

    def test_llguidance_error_falls_back_to_working_xgrammar(
        self, fake_llguidance, monkeypatch
    ):
        fake_llguidance["error"] = 'Unimplemented keys: ["uniqueItems"]'
        from fusion_mlx.api.openai import grammar as g

        monkeypatch.setattr(
            g, "resolve_grammar_backend", lambda *_: g.GrammarBackend.LLGUIDANCE
        )
        compiled = object()

        class _Compiler:
            def compile_json_schema(self, schema):
                return compiled

        engine = SimpleNamespace(
            _tokenizer=_fake_hf_tokenizer(), grammar_compiler=_Compiler()
        )
        result = _compile_grammar_for_request(engine, _request(_UNIQUE_ITEMS_SCHEMA))
        assert result is compiled

    def test_backends_unavailable_keeps_unconstrained_behavior(
        self, fake_llguidance, monkeypatch
    ):
        # No llguidance error (backends simply absent): the historical
        # behavior returns None and the strict post-gen validation still
        # guards the output. Availability, not failure, gates the 400.
        from fusion_mlx.api.openai import grammar as g

        monkeypatch.setattr(
            g, "resolve_grammar_backend", lambda *_: g.GrammarBackend.AUTO
        )
        engine = SimpleNamespace(_tokenizer=_fake_hf_tokenizer())
        result = _compile_grammar_for_request(engine, _request(_UNIQUE_ITEMS_SCHEMA))
        assert result is None

    def test_xgrammar_exception_raises_400(self, monkeypatch):
        from fusion_mlx.api.openai import grammar as g

        monkeypatch.setattr(
            g, "resolve_grammar_backend", lambda *_: g.GrammarBackend.XGRAMMAR
        )

        class _Compiler:
            def compile_json_schema(self, schema):
                raise RuntimeError("xgrammar cannot compile schema")

        engine = SimpleNamespace(
            _tokenizer=_fake_hf_tokenizer(), grammar_compiler=_Compiler()
        )
        with pytest.raises(HTTPException) as exc:
            _compile_grammar_for_request(engine, _request(_UNIQUE_ITEMS_SCHEMA))
        assert exc.value.status_code == 400
