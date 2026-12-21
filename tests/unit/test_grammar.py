# SPDX-License-Identifier: Apache-2.0
"""Unit tests for grammar-constrained decoding (xgrammar + llguidance).

No importers — standalone pytest file testing fusion_mlx.api.grammar.
User instruction: "继续推进剩下的工作" — gap plan #21 llguidance integration.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from fusion_mlx.api.grammar import (
    GrammarBackend,
    GrammarConstraintProcessor,
    _HfTokenizerForLlguidance,
    create_llguidance_matcher,
    resolve_grammar_backend,
)

# ─── resolve_grammar_backend ──────────────────────────────────────────────


class TestResolveGrammarBackend:
    def test_auto_prefers_llguidance_when_available(self):
        with patch(
            "fusion_mlx.api.grammar._is_llguidance_available", return_value=True
        ):
            result = resolve_grammar_backend(None)
            assert result == GrammarBackend.LLGUIDANCE

    def test_auto_falls_back_to_xgrammar(self):
        with (
            patch(
                "fusion_mlx.api.grammar._is_llguidance_available", return_value=False
            ),
            patch("fusion_mlx.api.grammar._is_xgrammar_available", return_value=True),
        ):
            result = resolve_grammar_backend(None)
            assert result == GrammarBackend.XGRAMMAR

    def test_auto_neither_available(self):
        with (
            patch(
                "fusion_mlx.api.grammar._is_llguidance_available", return_value=False
            ),
            patch("fusion_mlx.api.grammar._is_xgrammar_available", return_value=False),
        ):
            result = resolve_grammar_backend(None)
            assert result == GrammarBackend.AUTO

    def test_explicit_llguidance(self):
        result = resolve_grammar_backend("llguidance")
        assert result == GrammarBackend.LLGUIDANCE

    def test_explicit_xgrammar(self):
        result = resolve_grammar_backend("xgrammar")
        assert result == GrammarBackend.XGRAMMAR

    def test_unknown_falls_back_to_auto(self):
        with patch(
            "fusion_mlx.api.grammar._is_llguidance_available", return_value=True
        ):
            result = resolve_grammar_backend("unknown_backend")
            assert result == GrammarBackend.LLGUIDANCE


# ─── _HfTokenizerForLlguidance ────────────────────────────────────────────


class TestHfTokenizerAdapter:
    @pytest.fixture()
    def fake_hf(self):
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

    def test_tokens_are_bytes(self, fake_hf):
        adapted = _HfTokenizerForLlguidance(fake_hf)
        assert isinstance(adapted.tokens, list)
        for t in adapted.tokens:
            assert isinstance(t, bytes)
        assert adapted.tokens[3] == b"a"

    def test_special_token_ids(self, fake_hf):
        adapted = _HfTokenizerForLlguidance(fake_hf)
        assert 1 in adapted.special_token_ids
        assert 2 in adapted.special_token_ids

    def test_eos_bos_ids(self, fake_hf):
        adapted = _HfTokenizerForLlguidance(fake_hf)
        assert adapted.eos_token_id == 2
        assert adapted.bos_token_id == 1

    def test_call_encodes(self, fake_hf):
        adapted = _HfTokenizerForLlguidance(fake_hf)
        result = adapted("abc")
        assert result == [3, 4, 5]


# ─── GrammarConstraintProcessor — llguidance backend ──────────────────────


class TestLlguidanceProcessor:
    @pytest.fixture()
    def fake_ll_matcher(self):
        matcher = MagicMock()
        matcher.compute_bitmask.return_value = None
        matcher.is_stopped.return_value = False
        matcher.is_error.return_value = False
        matcher.consume_token = MagicMock()
        return matcher

    def test_init_llguidance(self, fake_ll_matcher):
        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=100, backend=GrammarBackend.LLGUIDANCE
        )
        assert proc.backend == GrammarBackend.LLGUIDANCE
        assert not proc.is_terminated

    def test_call_with_bytes_bitmask(self, fake_ll_matcher):
        vocab_size = 64
        width = (vocab_size + 31) // 32
        all_allowed = b"\xff" * (width * 4)
        fake_ll_matcher.compute_bitmask.return_value = all_allowed

        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=vocab_size, backend=GrammarBackend.LLGUIDANCE
        )
        import mlx.core as mx

        logits = mx.zeros((1, vocab_size))
        result = proc(None, logits)
        assert result.shape == (1, vocab_size)

    def test_call_with_numpy_bitmask(self, fake_ll_matcher):
        vocab_size = 64
        width = (vocab_size + 31) // 32
        all_allowed = np.full((1, width), -1, dtype=np.int32)
        fake_ll_matcher.compute_bitmask.return_value = all_allowed

        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=vocab_size, backend=GrammarBackend.LLGUIDANCE
        )
        import mlx.core as mx

        logits = mx.zeros((1, vocab_size))
        result = proc(None, logits)
        assert result.shape == (1, vocab_size)

    def test_call_with_none_bitmask(self, fake_ll_matcher):
        fake_ll_matcher.compute_bitmask.return_value = None
        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=64, backend=GrammarBackend.LLGUIDANCE
        )
        import mlx.core as mx

        logits = mx.zeros((1, 64))
        result = proc(None, logits)
        assert result.shape == (1, 64)

    def test_accept_token_stops_on_stopped(self, fake_ll_matcher):
        fake_ll_matcher.is_stopped.return_value = True
        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=64, backend=GrammarBackend.LLGUIDANCE
        )
        proc.accept_token(5)
        assert proc.is_terminated

    def test_accept_token_stops_on_error(self, fake_ll_matcher):
        fake_ll_matcher.is_error.return_value = True
        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=64, backend=GrammarBackend.LLGUIDANCE
        )
        proc.accept_token(5)
        assert proc.is_terminated

    def test_advance_returns_false_on_stop(self, fake_ll_matcher):
        import mlx.core as mx

        fake_ll_matcher.is_stopped.return_value = True
        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=64, backend=GrammarBackend.LLGUIDANCE
        )
        tokens = mx.array([5])
        proc.advance(None)
        result = proc.advance(tokens)
        assert result is False

    def test_advance_first_call_skips_accept(self, fake_ll_matcher):
        proc = GrammarConstraintProcessor(
            fake_ll_matcher, vocab_size=64, backend=GrammarBackend.LLGUIDANCE
        )
        result = proc.advance(None)
        assert result is True
        fake_ll_matcher.consume_token.assert_not_called()


# ─── GrammarConstraintProcessor — xgrammar backend (mocked) ───────────────


class TestXgrammarProcessor:
    def test_detect_xgrammar(self):
        mock_matcher = MagicMock()
        mock_matcher.__class__.__module__ = "xgrammar.grammar_matcher"
        result = GrammarConstraintProcessor._detect_backend(mock_matcher)
        assert result == GrammarBackend.XGRAMMAR


# ─── _detect_backend ──────────────────────────────────────────────────────


class TestDetectBackend:
    def test_detect_llguidance(self):
        mock_matcher = MagicMock()
        mock_matcher.__class__.__module__ = "llguidance.matcher"
        result = GrammarConstraintProcessor._detect_backend(mock_matcher)
        assert result == GrammarBackend.LLGUIDANCE

    def test_detect_xgrammar(self):
        mock_matcher = MagicMock()
        mock_matcher.__class__.__module__ = "xgrammar.grammar_matcher"
        result = GrammarConstraintProcessor._detect_backend(mock_matcher)
        assert result == GrammarBackend.XGRAMMAR

    def test_detect_default_xgrammar(self):
        mock_obj = MagicMock()
        mock_obj.__class__.__module__ = "unknown.module"
        result = GrammarConstraintProcessor._detect_backend(mock_obj)
        assert result == GrammarBackend.XGRAMMAR


# ─── Integration: bitmask → logits ────────────────────────────────────────


class TestTerminatedGrammarForcesEos:
    def _terminated_proc(self, vocab_size=64, eos_token_ids=None):
        fake_matcher = MagicMock()
        fake_matcher.compute_bitmask.return_value = b"\xff" * 8
        fake_matcher.is_stopped.return_value = False
        fake_matcher.is_error.return_value = False
        proc = GrammarConstraintProcessor(
            fake_matcher,
            vocab_size=vocab_size,
            backend=GrammarBackend.LLGUIDANCE,
            eos_token_ids=eos_token_ids,
        )
        proc._terminated = True
        return proc

    def test_only_eos_survives_after_termination(self):
        import mlx.core as mx

        proc = self._terminated_proc(eos_token_ids=[7])
        out = np.array(proc(None, mx.zeros((1, 64))))
        assert out[0, 7] == 0.0
        assert np.all(np.isinf(out[0, :7]))
        assert np.all(np.isinf(out[0, 8:]))

    def test_without_eos_ids_logits_pass_through(self):
        import mlx.core as mx

        proc = self._terminated_proc()
        out = np.array(proc(None, mx.zeros((1, 64))))
        assert np.all(out == 0.0)

    def test_out_of_range_eos_is_ignored(self):
        import mlx.core as mx

        proc = self._terminated_proc(eos_token_ids=[999])
        out = np.array(proc(None, mx.zeros((1, 64))))
        assert np.all(np.isinf(out))


class TestBitmaskApplication:
    def test_bytes_bitmask_masks_tokens(self):
        vocab_size = 128
        width = (vocab_size + 31) // 32
        disallow_all = b"\x00" * (width * 4)
        fake_matcher = MagicMock()
        fake_matcher.compute_bitmask.return_value = disallow_all
        fake_matcher.is_stopped.return_value = False
        fake_matcher.is_error.return_value = False

        proc = GrammarConstraintProcessor(
            fake_matcher, vocab_size=vocab_size, backend=GrammarBackend.LLGUIDANCE
        )
        import mlx.core as mx

        logits = mx.zeros((1, vocab_size))
        result = proc(None, logits)
        assert result.shape == (1, vocab_size)
        np_result = np.array(result)
        assert np.all(np_result <= 0)

    def test_narrower_bitmask_than_logits_does_not_raise(self):
        # Production case: a VLM's config vocab_size (248320) covers padded
        # embeddings the tokenizer does not know, so llguidance hands back a
        # bitmask for the tokenizer's ids only (248096) and the kernel died
        # with broadcast_shapes. Padded ids must be masked out, not crash.
        vocab_size = 160
        tokenizer_vocab = 128
        allow_all = b"\xff" * (((tokenizer_vocab + 31) // 32) * 4)
        fake_matcher = MagicMock()
        fake_matcher.compute_bitmask.return_value = allow_all
        fake_matcher.is_stopped.return_value = False
        fake_matcher.is_error.return_value = False

        proc = GrammarConstraintProcessor(
            fake_matcher, vocab_size=vocab_size, backend=GrammarBackend.LLGUIDANCE
        )
        import mlx.core as mx

        result = proc(None, mx.zeros((1, vocab_size)))
        assert result.shape == (1, vocab_size)
        np_result = np.array(result)
        assert np.all(np_result[0, :tokenizer_vocab] == 0.0)
        assert np.all(np_result[0, tokenizer_vocab:] == float("-inf"))

    def test_wider_bitmask_than_logits_is_truncated(self):
        vocab_size = 96
        allow_all = b"\xff" * (((128 + 31) // 32) * 4)
        fake_matcher = MagicMock()
        fake_matcher.compute_bitmask.return_value = allow_all
        fake_matcher.is_stopped.return_value = False
        fake_matcher.is_error.return_value = False

        proc = GrammarConstraintProcessor(
            fake_matcher, vocab_size=vocab_size, backend=GrammarBackend.LLGUIDANCE
        )
        import mlx.core as mx

        result = proc(None, mx.zeros((1, vocab_size)))
        assert result.shape == (1, vocab_size)

    def test_manual_fallback_pads_mask_to_logits_width(self):
        proc = GrammarConstraintProcessor.__new__(GrammarConstraintProcessor)
        proc._vocab_size = 160
        import mlx.core as mx

        bitmask = mx.array(np.full((1, 4), -1, dtype=np.int32))
        result = proc._apply_bitmask_manual(bitmask, mx.zeros((1, 160)), 128)
        np_result = np.array(result)
        assert np.all(np_result[0, :128] == 0.0)
        assert np.all(np_result[0, 128:] == float("-inf"))

    def test_bytes_bitmask_allows_tokens(self):
        vocab_size = 128
        width = (vocab_size + 31) // 32
        allow_all = b"\xff" * (width * 4)
        fake_matcher = MagicMock()
        fake_matcher.compute_bitmask.return_value = allow_all
        fake_matcher.is_stopped.return_value = False
        fake_matcher.is_error.return_value = False

        proc = GrammarConstraintProcessor(
            fake_matcher, vocab_size=vocab_size, backend=GrammarBackend.LLGUIDANCE
        )
        import mlx.core as mx

        logits = mx.zeros((1, vocab_size))
        result = proc(None, logits)
        assert result.shape == (1, vocab_size)


class TestQwenCoderXmlMatcherBridge:
    def test_qwen_coder_xml_spec_compiles_matcher(self):
        from pathlib import Path

        from mlx_lm.tokenizer_utils import load

        from fusion_mlx.api.openai import tool_grammar as tg

        snapshots = list(
            (Path.home() / ".fusion-mlx/models").glob(
                "models--mlx-community--Qwen3.8-27B-4bit/snapshots/*/tokenizer.json"
            )
        )
        if not snapshots:
            pytest.skip("Qwen3.8 tokenizer is not available locally")
        tokenizer = load(snapshots[0].parent)
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        tokenizer._tool_parser = parse_tool_call
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        spec = tg.build_tool_grammar_spec(tools, tokenizer)
        assert spec is not None
        matcher = create_llguidance_matcher(
            tokenizer, {"grammar": spec, "format": "lark"}
        )
        assert matcher is not None
        assert not matcher.is_error()


class TestBuildLlTokenizerNestedWrapper:
    def test_double_wrapped_tokenizer_still_compiles_matcher(self):
        """Live engines can hand create_llguidance_matcher a doubly wrapped
        tokenizer: peeling one _tokenizer layer then yields another
        TokenizerWrapper rather than a fast tokenizer. The bridge must keep
        peeling; otherwise the hand-rolled fallback misses the Qwen Coder
        start token and the matcher lands in error state."""
        from pathlib import Path

        from mlx_lm.tokenizer_utils import TokenizerWrapper, load
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from fusion_mlx.api.openai import tool_grammar as tg

        snapshots = list(
            (Path.home() / ".fusion-mlx/models").glob(
                "models--mlx-community--Qwen3.8-27B-4bit/snapshots/*/tokenizer.json"
            )
        )
        if not snapshots:
            pytest.skip("Qwen3.8 tokenizer is not available locally")
        fast = load(snapshots[0].parent)
        fast._tool_parser = parse_tool_call
        double = TokenizerWrapper(TokenizerWrapper(fast))

        # Spec building runs against the engine-side tokenizer object whose
        # tool-calling attributes are visible; only matcher creation receives
        # the deeper wrapper. That split mirrors the live failure trace.
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        spec = tg.build_tool_grammar_spec(tools, fast)
        assert spec is not None
        matcher = create_llguidance_matcher(double, {"grammar": spec, "format": "lark"})
        assert matcher is not None
        assert not matcher.is_error()
