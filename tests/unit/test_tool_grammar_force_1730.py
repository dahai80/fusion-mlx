# SPDX-License-Identifier: Apache-2.0
"""Unit tests for default-on tool-call grammar forcing (#1730).

Covers Hermes structural tags, Qwen Coder XML grammars, real-tokenizer
matcher consumption, native parsing, and the chat.py wiring.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llguidance as lg
import numpy as np
import pytest

from fusion_mlx.api.openai import tool_grammar as tg


class FakeTok:
    has_tool_calling = True
    tool_call_start = "<tool_call>"
    tool_call_end = "</tool_call>"


class FakeQwenCoderTok(FakeTok):
    def __init__(self):
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        self.tool_parser = parse_tool_call


class FakeTokUnsupported:
    has_tool_calling = True
    tool_call_start = "<minimax:tool_call>"
    tool_call_end = "</minimax:tool_call>"


class FakeTokNoTools:
    has_tool_calling = False


def _tool(name="get_weather", city_required=True):
    params = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
    }
    if city_required:
        params["required"] = ["city"]
    return {"type": "function", "function": {"name": name, "parameters": params}}


def _request(**kw):
    base = dict(
        tools=[_tool()],
        code_mode=False,
        tool_choice="auto",
        structured_outputs=None,
        response_format=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class TestBuildToolGrammarSpec:
    def test_spec_parses_as_lark(self):
        spec = tg.build_tool_grammar_spec([_tool()], FakeTok())
        assert spec is not None
        assert "start:" in spec and "%json" in spec
        assert lg.grammar_from("lark", spec)

    def test_structure_begin_embeds_name_and_schema(self):
        spec = tg.build_tool_grammar_spec([_tool("my_func")], FakeTok())
        assert "my_func" in spec and "arguments" in spec
        assert "%json" in spec
        assert "}\\n" in spec

    def test_multiple_tools_one_structure_each(self):
        spec = tg.build_tool_grammar_spec([_tool("a"), _tool("b")], FakeTok())
        assert spec.count("%json") == 2
        assert '"a"' in spec.replace("\\", "")
        assert '"b"' in spec.replace("\\", "")

    def test_tool_without_parameters_gets_empty_object_schema(self):
        tool = {"type": "function", "function": {"name": "ping"}}
        spec = tg.build_tool_grammar_spec([tool], FakeTok())
        assert "'properties': {}" in spec or '"properties": {}' in spec

    def test_unsupported_markup_returns_none(self):
        assert tg.build_tool_grammar_spec([_tool()], FakeTokUnsupported()) is None

    def test_qwen_coder_uses_xml_parameter_grammar(self):
        tools = [_tool("read_file")]
        spec = tg.build_tool_grammar_spec(tools, FakeQwenCoderTok())
        assert spec is not None
        assert "<function=read_file>" in spec
        assert "<parameter=city>" in spec
        assert '"arguments"' not in spec
        assert lg.grammar_from("lark", spec)

    def test_qwen_coder_matcher_output_parses_natively(self):
        from llguidance.hf import from_tokenizer
        from mlx_lm.tokenizer_utils import load

        model_root = Path.home() / ".fusion-mlx/models"
        snapshots = list(
            model_root.glob(
                "models--mlx-community--Qwen3.8-27B-4bit/snapshots/*/tokenizer.json"
            )
        )
        if not snapshots:
            pytest.skip("Qwen3.8 tokenizer is not available locally")
        tokenizer = load(snapshots[0].parent)
        tools = [_tool("read_file")]
        output = (
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=city>\n"
            "Paris\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        spec = tg.build_tool_grammar_spec(tools, tokenizer)
        matcher = lg.LLMatcher(
            from_tokenizer(tokenizer._tokenizer),
            lg.grammar_from("lark", spec),
        )
        token_ids = tokenizer.encode(output, add_special_tokens=False)
        assert matcher.try_consume_tokens(token_ids) == len(token_ids)
        assert not matcher.is_error()
        assert matcher.consume_token(tokenizer.eos_token_id)
        parsed = tokenizer.tool_parser(
            output[len("<tool_call>") : -len("</tool_call>")].strip(), tools
        )
        assert parsed == {"name": "read_file", "arguments": {"city": "Paris"}}

    def test_qwen_coder_reasoning_before_tool_call_is_accepted(self):
        from llguidance.hf import from_tokenizer
        from mlx_lm.tokenizer_utils import load

        snapshots = list(
            (Path.home() / ".fusion-mlx/models").glob(
                "models--mlx-community--Qwen3.8-27B-4bit/snapshots/*/tokenizer.json"
            )
        )
        if not snapshots:
            pytest.skip("Qwen3.8 tokenizer is not available locally")
        tokenizer = load(snapshots[0].parent)
        output = (
            "\n\nThe user asked to read a file. I will call read_file.\n"
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=city>\n"
            "Paris\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        spec = tg.build_tool_grammar_spec([_tool("read_file")], tokenizer)
        matcher = lg.LLMatcher(
            from_tokenizer(tokenizer._tokenizer),
            lg.grammar_from("lark", spec),
        )
        token_ids = tokenizer.encode(output, add_special_tokens=False)
        for token_id in token_ids:
            bitmask = matcher.compute_bitmask()
            assert bitmask is not None
            words = np.frombuffer(bitmask, dtype=np.uint32)
            assert (int(words[token_id // 32]) >> (token_id % 32)) & 1
            assert matcher.consume_token(token_id)
            assert not matcher.is_error()
        assert matcher.consume_token(tokenizer.eos_token_id)

    def test_qwen_coder_parameter_boundaries_parse_natively(self):
        from llguidance.hf import from_tokenizer
        from mlx_lm.tokenizer_utils import load

        snapshots = list(
            (Path.home() / ".fusion-mlx/models").glob(
                "models--mlx-community--Qwen3.8-27B-4bit/snapshots/*/tokenizer.json"
            )
        )
        if not snapshots:
            pytest.skip("Qwen3.8 tokenizer is not available locally")
        tokenizer = load(snapshots[0].parent)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "inspect",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "count": {"type": "integer"},
                            "threshold": {"type": "number"},
                            "strict": {"type": "boolean"},
                            "optional": {"type": "string"},
                        },
                        "required": ["query", "count", "threshold", "strict"],
                    },
                },
            }
        ]
        values = {
            "query": "a < b\nline2",
            "count": "4",
            "threshold": "0.5",
            "strict": "true",
        }
        body = (
            "<function=inspect>\n"
            + "".join(
                f"<parameter={name}>\n{value}\n</parameter>\n"
                for name, value in values.items()
            )
            + "</function>"
        )
        output = f"<tool_call>\n{body}\n</tool_call>"
        spec = tg.build_tool_grammar_spec(tools, tokenizer)
        matcher = lg.LLMatcher(
            from_tokenizer(tokenizer._tokenizer), lg.grammar_from("lark", spec)
        )
        token_ids = tokenizer.encode(output, add_special_tokens=False)
        assert matcher.try_consume_tokens(token_ids) == len(token_ids)
        assert not matcher.is_error()
        assert matcher.consume_token(tokenizer.eos_token_id)
        assert tokenizer.tool_parser(body, tools) == {
            "name": "inspect",
            "arguments": {
                "query": "a < b\nline2",
                "count": 4,
                "threshold": 0.5,
                "strict": True,
            },
        }

    def test_qwen_coder_optional_parameters_can_be_omitted(self):
        tools = [_tool("read_file", city_required=False)]
        spec = tg.build_tool_grammar_spec(tools, FakeQwenCoderTok())
        assert spec is not None
        assert 'function_0_read_file_parameter_city: "<parameter=city>\\n"' in spec
        assert (
            '"\\n<function=read_file>\\n" function_0_read_file_parameter_city?' in spec
        )

    def test_qwen_coder_numeric_parameters_are_constrained(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "set_limit",
                    "parameters": {
                        "type": "object",
                        "properties": {"limit": {"type": "integer", "minimum": 1}},
                        "required": ["limit"],
                    },
                },
            }
        ]
        spec = tg.build_tool_grammar_spec(tools, FakeQwenCoderTok())
        assert spec is not None
        assert '"minimum": 1' in spec
        assert "<function=set_limit>" in spec

    def test_no_tool_markers_returns_none(self):
        assert tg.build_tool_grammar_spec([_tool()], FakeTokNoTools()) is None

    def test_empty_tools_returns_none(self):
        assert tg.build_tool_grammar_spec([], FakeTok()) is None


class TestCompileToolGrammar:
    def test_disabled_via_env(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_TOOL_GRAMMAR", "0")
        assert tg.compile_tool_grammar(object(), _request()) is None

    def test_disabled_via_env_false(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_TOOL_GRAMMAR", "false")
        assert tg.compile_tool_grammar(object(), _request()) is None

    def test_enabled_default(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TOOL_GRAMMAR", raising=False)
        assert tg.tool_grammar_enabled() is True

    def test_no_tools_skips(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TOOL_GRAMMAR", raising=False)
        assert tg.compile_tool_grammar(object(), _request(tools=None)) is None

    def test_code_mode_skips(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TOOL_GRAMMAR", raising=False)
        assert tg.compile_tool_grammar(object(), _request(code_mode=True)) is None

    def test_tool_choice_none_skips(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TOOL_GRAMMAR", raising=False)
        assert tg.compile_tool_grammar(object(), _request(tool_choice="none")) is None

    def test_explicit_response_format_skips(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TOOL_GRAMMAR", raising=False)
        assert (
            tg.compile_tool_grammar(
                object(), _request(response_format={"type": "json_object"})
            )
            is None
        )

    def test_unsupported_tokenizer_skips(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TOOL_GRAMMAR", raising=False)
        assert tg.compile_tool_grammar(object(), _request()) is None

    def test_calls_matcher_factory_with_spec(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_TOOL_GRAMMAR", raising=False)
        engine = SimpleNamespace(
            _tokenizer=FakeTok(),
        )
        with patch(
            "fusion_mlx.api.grammar.create_llguidance_matcher",
            return_value=object(),
        ) as factory:
            matcher = tg.compile_tool_grammar(engine, _request())
        assert matcher is not None
        assert factory.call_count == 1
        args, kwargs = factory.call_args
        assert args[0] is engine._tokenizer
        assert args[1]["format"] == "lark"
        assert isinstance(args[1]["grammar"], str)
        assert "%json" in args[1]["grammar"]
