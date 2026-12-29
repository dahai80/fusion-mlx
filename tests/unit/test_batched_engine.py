# SPDX-License-Identifier: Apache-2.0
"""
Tests for BatchedEngine and BaseEngine modules.

Tests cover:
- GenerationOutput: dataclass behavior
- BaseEngine ABC: interface verification
- BatchedEngine initialization
- _apply_chat_template(): chat template application
- _preprocess_messages(): Harmony preprocessing
- get_stats(), get_cache_stats()

Note: mlx_lm.load() is mocked to avoid loading real models.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from fusion_mlx.engine.base import BaseEngine, BaseNonStreamingEngine, GenerationOutput


class FakeStreamingCore:
    """Minimal async engine core for stream cleanup tests."""

    def __init__(self):
        self.aborted_request_id = None

    async def add_request(self, **kwargs):
        return "request-1"

    async def stream_outputs(self, request_id):
        yield SimpleNamespace(
            output_text="partial",
            new_text="partial",
            prompt_tokens=1,
            completion_tokens=1,
            finished=False,
            finish_reason=None,
            tool_calls=None,
            cached_tokens=0,
            logprobs=None,
            new_token_ids=[],
        )

    async def abort_request(self, request_id):
        self.aborted_request_id = request_id


class _DeadFlagCore:
    """Minimal core exposing is_dead/dead_reason like EngineCore."""

    def __init__(self, dead=False, reason=None):
        self._dead = dead
        self._reason = reason

    def is_dead(self):
        return self._dead

    @property
    def dead_reason(self):
        return self._reason

    def mark_dead(self, reason):
        self._dead = True
        self._reason = reason


class TestBatchedEngineDeadPassthrough:
    """#1176 recovery bug: BatchedEngine had mark_dead but no is_dead
    passthrough, so api/_guards.py's poison-recovery scan
    (getattr(engine, "is_dead", None)) saw NO dead engine, cleared the
    poison flag, and every later request 503'd forever."""

    def _engine(self, core):
        from fusion_mlx.engines.batched import BatchedEngine

        eng = BatchedEngine(model_name="test-model")
        eng._loaded = True
        eng._engine = SimpleNamespace(engine=core)
        return eng

    def test_is_dead_delegates_to_inner_core(self):
        assert self._engine(_DeadFlagCore(dead=True, reason="hung")).is_dead() is True

    def test_is_dead_false_when_core_alive(self):
        assert self._engine(_DeadFlagCore()).is_dead() is False

    def test_is_dead_false_without_inner_engine(self):
        from fusion_mlx.engines.batched import BatchedEngine

        eng = BatchedEngine(model_name="test-model")
        assert eng.is_dead() is False

    def test_dead_reason_delegates_to_inner_core(self):
        eng = self._engine(_DeadFlagCore(dead=True, reason="G2 hung"))
        assert eng.dead_reason == "G2 hung"

    def test_dead_reason_none_without_inner_engine(self):
        from fusion_mlx.engines.batched import BatchedEngine

        eng = BatchedEngine(model_name="test-model")
        assert eng.dead_reason is None

    def test_guard_scan_finds_marked_engine(self):
        """End-to-end shape of the #1176 scan: the guard's exact getattr
        chain must find a mark_dead'd BatchedEngine."""
        core = _DeadFlagCore()
        eng = self._engine(core)
        assert callable(getattr(eng, "is_dead", None))
        assert eng.is_dead() is False
        core.mark_dead("G2 hung LLM worker thread")
        assert eng.is_dead() is True  # scan now finds it → unload + reload


class TestGenerationOutput:
    """Tests for GenerationOutput dataclass."""

    def test_default_values(self):
        """Test GenerationOutput has correct defaults."""
        output = GenerationOutput(text="Hello, world!")

        assert output.text == "Hello, world!"
        assert output.tokens == []
        assert output.prompt_tokens == 0
        assert output.completion_tokens == 0
        assert output.finish_reason == "stop"
        assert output.new_text == ""
        assert output.finished is True
        assert output.tool_calls is None

    def test_custom_values(self):
        """Test GenerationOutput with custom values."""
        output = GenerationOutput(
            text="Generated text",
            tokens=[100, 101, 102],
            prompt_tokens=10,
            completion_tokens=3,
            finish_reason="length",
            new_text="partial",
            finished=False,
            tool_calls=[{"name": "test_tool", "arguments": "{}"}],
        )

        assert output.text == "Generated text"
        assert output.tokens == [100, 101, 102]
        assert output.prompt_tokens == 10
        assert output.completion_tokens == 3
        assert output.finish_reason == "length"
        assert output.new_text == "partial"
        assert output.finished is False
        assert output.tool_calls == [{"name": "test_tool", "arguments": "{}"}]

    def test_streaming_output(self):
        """Test GenerationOutput for streaming use case."""
        output = GenerationOutput(
            text="",
            new_text="Hello",
            prompt_tokens=5,
            completion_tokens=1,
            finished=False,
            finish_reason=None,
        )

        assert output.text == ""
        assert output.new_text == "Hello"
        assert output.finished is False
        assert output.finish_reason is None


class TestBaseEngine:
    """Tests for BaseEngine ABC."""

    def test_is_abstract(self):
        """Test BaseEngine is abstract and cannot be instantiated."""
        with pytest.raises(TypeError):
            BaseEngine()

    def test_abstract_methods(self):
        """Test BaseEngine defines required abstract methods."""
        abstract_methods = {
            "model_name",
            "tokenizer",
            "start",
            "stop",
            "generate",
            "stream_generate",
            "chat",
            "stream_chat",
        }

        # Check abstractmethods
        actual_methods = set()
        for name in dir(BaseEngine):
            if not name.startswith("_"):
                attr = getattr(BaseEngine, name)
                if getattr(attr, "__isabstractmethod__", False):
                    actual_methods.add(name)

        assert actual_methods == abstract_methods

    def test_concrete_implementation(self):
        """Test a concrete implementation can be created."""

        class ConcreteEngine(BaseEngine):
            @property
            def model_name(self) -> str:
                return "test-model"

            @property
            def tokenizer(self) -> Any:
                return None

            async def start(self) -> None:
                pass

            async def stop(self) -> None:
                pass

            async def generate(
                self,
                prompt: str,
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                stop: list[str] | None = None,
                **kwargs,
            ) -> GenerationOutput:
                return GenerationOutput(text="test")

            async def stream_generate(
                self,
                prompt: str,
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                stop: list[str] | None = None,
                **kwargs,
            ):
                yield GenerationOutput(text="test")

            async def chat(
                self,
                messages: list[dict[str, Any]],
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                tools: list[dict] | None = None,
                **kwargs,
            ) -> GenerationOutput:
                return GenerationOutput(text="test")

            async def stream_chat(
                self,
                messages: list[dict[str, Any]],
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                tools: list[dict] | None = None,
                **kwargs,
            ):
                yield GenerationOutput(text="test")

            @property
            def model_type(self) -> str | None:
                return "test"

            def get_stats(self) -> dict[str, Any]:
                return {}

            def get_cache_stats(self) -> dict[str, Any] | None:
                return None

        engine = ConcreteEngine()
        assert engine.model_name == "test-model"


class TestBaseNonStreamingEngine:
    """Tests for BaseNonStreamingEngine ABC."""

    def test_is_abstract(self):
        """Test BaseNonStreamingEngine is abstract."""
        with pytest.raises(TypeError):
            BaseNonStreamingEngine()

    def test_abstract_methods(self):
        """Test BaseNonStreamingEngine defines required abstract methods."""
        abstract_methods = {"model_name", "start", "stop"}

        actual_methods = set()
        for name in dir(BaseNonStreamingEngine):
            if not name.startswith("_"):
                attr = getattr(BaseNonStreamingEngine, name)
                if getattr(attr, "__isabstractmethod__", False):
                    actual_methods.add(name)

        assert actual_methods == abstract_methods


class TestBatchedEngineInitialization:
    """Tests for BatchedEngine initialization."""

    def test_init_stores_parameters(self):
        """Test BatchedEngine stores initialization parameters."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(
            model_name="test-model",
            trust_remote_code=False,
            stream_interval=5,
            enable_thinking=True,
        )

        assert engine._model_name == "test-model"
        assert engine._trust_remote_code is False
        assert engine._stream_interval == 5
        assert engine._enable_thinking is True
        assert engine._loaded is False
        assert engine._model is None
        assert engine._tokenizer is None
        assert engine._engine is None

    def test_init_default_values(self):
        """Test BatchedEngine default values."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Issue #926: default flipped to False so HF repos can't auto-execute custom Python.
        assert engine._trust_remote_code is False
        assert engine._scheduler_config is None
        assert engine._stream_interval == 1
        assert engine._enable_thinking is None

    def test_model_name_property(self):
        """Test model_name property."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="my-model")

        assert engine.model_name == "my-model"

    def test_tokenizer_property_before_load(self):
        """Test tokenizer property returns None before loading."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        assert engine.tokenizer is None

    def test_model_type_property_before_load(self):
        """Test model_type property returns None before loading."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        assert engine.model_type is None


class TestBatchedEngineStreamingCleanup:
    """Tests for streaming generator cleanup paths."""

    @pytest.mark.asyncio
    async def test_stream_abort_uses_captured_engine_if_engine_cleared(self):
        """Generator finalization aborts on the original engine reference."""
        from fusion_mlx.engines.batched import BatchedEngine

        fake_engine = FakeStreamingCore()
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = fake_engine

        stream = engine.stream_generate("hello")
        first = await stream.__anext__()
        assert first.new_text == "partial"

        engine._engine = None
        await stream.aclose()

        assert fake_engine.aborted_request_id == "request-1"


class TestBatchedEngineNamespacePropagation:
    @pytest.mark.asyncio
    async def test_generate_forwards_namespace_to_core_and_output(self):
        from fusion_mlx.engines.batched import BatchedEngine

        class CapturingCore:
            def __init__(self):
                self.generate_kwargs = None

            async def generate(self, **kwargs):
                self.generate_kwargs = kwargs
                return SimpleNamespace(
                    output_text="done",
                    prompt_tokens=1,
                    completion_tokens=1,
                    finish_reason="stop",
                    tool_calls=None,
                    cached_tokens=0,
                    logprobs=None,
                    new_token_ids=[],
                    time_to_first_token=None,
                )

        core = CapturingCore()
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = core

        from fusion_mlx.api.openai_models import KVBranchHint

        for tenant in ("one", "two"):
            hint = KVBranchHint(id="same", version=1)
            output = await engine.generate(
                "hello", cache_namespace="canary", tenant_id=tenant, kv_branch=hint
            )
            assert core.generate_kwargs["tenant_id"] == tenant
            assert core.generate_kwargs["kv_branch"] == hint
        assert core.generate_kwargs["cache_namespace"] == "canary"
        assert output.cache_namespace == "canary"

    @pytest.mark.asyncio
    async def test_stream_generate_forwards_namespace_to_core_and_output(self):
        from fusion_mlx.engines.batched import BatchedEngine

        class CapturingCore(FakeStreamingCore):
            def __init__(self):
                super().__init__()
                self.add_kwargs = None

            async def add_request(self, **kwargs):
                self.add_kwargs = kwargs
                return "request-1"

        core = CapturingCore()
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = core

        from fusion_mlx.api.openai_models import KVBranchHint

        for tenant in ("one", "two"):
            hint = KVBranchHint(id="same", version=2, end=True)
            stream = engine.stream_generate(
                "hello", cache_namespace="canary", tenant_id=tenant, kv_branch=hint
            )
            output = await stream.__anext__()
            await stream.aclose()
            assert core.add_kwargs["tenant_id"] == tenant
            assert core.add_kwargs["kv_branch"] == hint
        assert core.add_kwargs["cache_namespace"] == "canary"
        assert output.cache_namespace == "canary"

    @pytest.mark.asyncio
    async def test_stream_chat_kv_handoff_forwards_namespace(self):
        from fusion_mlx.engines.batched import BatchedEngine

        core = FakeStreamingCore()
        core.add_kwargs = None

        async def add_request(**kwargs):
            core.add_kwargs = kwargs
            return "request-1"

        core.add_request = add_request
        core.scheduler = SimpleNamespace(import_kv_state=MagicMock())
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = core
        engine._tokenizer = SimpleNamespace(encode=lambda text: [1, 2, 3])
        engine._apply_chat_template = MagicMock(return_value="hello")

        stream = engine.stream_chat(
            [{"role": "user", "content": "hello"}],
            kv_handoff=SimpleNamespace(kv_buffers={}),
            cache_namespace="canary",
        )
        output = await stream.__anext__()
        await stream.aclose()

        assert core.add_kwargs["cache_namespace"] == "canary"
        assert output.cache_namespace == "canary"

    @pytest.mark.asyncio
    async def test_chat_kv_handoff_returns_namespace(self):
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._tokenizer = SimpleNamespace(encode=lambda text: [1, 2, 3])
        engine._apply_chat_template = MagicMock(return_value="hello")
        result = SimpleNamespace(
            output_text="done",
            prompt_tokens=3,
            completion_tokens=1,
            finish_reason="stop",
            tool_calls=None,
            cached_tokens=0,
        )
        engine._engine = SimpleNamespace()

        async def decode(*args):
            return result

        engine._engine.decode_with_handoff = decode
        output = await engine.chat(
            [{"role": "user", "content": "hello"}],
            kv_handoff=SimpleNamespace(kv_buffers={}),
            cache_namespace="canary",
        )
        assert output.cache_namespace == "canary"

    @pytest.mark.asyncio
    async def test_chat_prefill_only_returns_namespace(self):
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._apply_chat_template = MagicMock(return_value="hello")

        async def prefill(*args):
            return {"kv_state": {}}

        engine._engine = SimpleNamespace(prefill=prefill)
        output = await engine.chat(
            [{"role": "user", "content": "hello"}],
            prefill_only=True,
            cache_namespace="canary",
        )
        assert output.cache_namespace == "canary"


class TestBatchedEngineHasActiveRequests:
    """P0-5: has_active_requests must read _active_contexts, not the
    nonexistent _output_collectors."""

    def test_returns_false_when_no_engine(self):
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        assert engine.has_active_requests() is False

    def test_returns_false_when_no_active_contexts(self):
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True

        class _Inner:
            _active_contexts = {}

        class _Wrapper:
            engine = _Inner()

        engine._engine = _Wrapper()
        assert engine.has_active_requests() is False

    def test_returns_true_when_active_contexts_nonempty(self):
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True

        class _Inner:
            _active_contexts = {"req-1": object()}

        class _Wrapper:
            engine = _Inner()

        engine._engine = _Wrapper()
        assert engine.has_active_requests() is True


class TestBatchedEngineApplyChatTemplate:
    """Tests for BatchedEngine._apply_chat_template()."""

    def test_apply_chat_template_with_tokenizer(self):
        """Test _apply_chat_template when tokenizer has apply_chat_template."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Mock tokenizer with apply_chat_template
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted prompt>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]

        result = engine._apply_chat_template(messages)

        assert result == "<formatted prompt>"
        mock_tokenizer.apply_chat_template.assert_called_once()

    def test_apply_chat_template_with_tools(self):
        """Test _apply_chat_template passes tools to tokenizer."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [{"role": "user", "content": "Hello"}]
        tools = [{"type": "function", "function": {"name": "test"}}]

        engine._apply_chat_template(messages, tools=tools)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert "tools" in call_kwargs
        passed = call_kwargs["tools"]
        assert len(passed) == 1
        assert passed[0]["function"]["name"] == "test"
        assert "description" in passed[0]["function"]
        assert "parameters" in passed[0]["function"]

    def test_apply_chat_template_with_enable_thinking(self):
        """Test _apply_chat_template passes enable_thinking."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model", enable_thinking=True)

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [{"role": "user", "content": "Hello"}]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs.get("enable_thinking") is True

    def test_apply_chat_template_fallback(self):
        """Test _apply_chat_template fallback when tokenizer lacks method."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Tokenizer without apply_chat_template
        mock_tokenizer = MagicMock(spec=[])
        del mock_tokenizer.apply_chat_template  # Explicitly remove
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        result = engine._apply_chat_template(messages)

        assert "user: Hello" in result
        assert "assistant: Hi" in result
        assert result.endswith("assistant:")

    def test_apply_chat_template_handles_type_error(self):
        """Test _apply_chat_template handles TypeError from tokenizer."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model", enable_thinking=True)

        # Tokenizer that raises TypeError for enable_thinking
        mock_tokenizer = MagicMock()
        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1 and "enable_thinking" in kwargs:
                raise TypeError("enable_thinking not supported")
            return "<formatted>"

        mock_tokenizer.apply_chat_template.side_effect = side_effect
        engine._tokenizer = mock_tokenizer

        messages = [{"role": "user", "content": "Hello"}]

        result = engine._apply_chat_template(messages)

        assert result == "<formatted>"
        assert call_count == 2  # Called twice (first fails, second succeeds)


class TestBatchedEnginePreprocessMessages:
    """Tests for BatchedEngine._preprocess_messages()."""

    def test_preprocess_messages_non_harmony(self):
        """Test _preprocess_messages returns unchanged for non-Harmony models."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._model = MagicMock()
        engine._model.config = MagicMock()
        engine._model.config.model_type = "llama"  # Not gpt_oss

        messages = [{"role": "user", "content": "Hello"}]

        result = engine._preprocess_messages(messages)

        assert result == messages

    def test_preprocess_messages_model_type_none(self):
        """Test _preprocess_messages when model_type is None."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        # No model loaded

        messages = [{"role": "user", "content": "Hello"}]

        result = engine._preprocess_messages(messages)

        assert result == messages


class TestBatchedEngineStats:
    """Tests for BatchedEngine statistics methods."""

    def test_get_stats_before_load(self):
        """Test get_stats() before model is loaded."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model", stream_interval=3)

        stats = engine.get_stats()

        assert stats["engine_type"] == "batched"
        assert stats["model_name"] == "test-model"
        assert stats["loaded"] is False
        assert stats["stream_interval"] == 3

    def test_get_stats_includes_engine_stats(self):
        """Test get_stats() includes engine stats when loaded."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Mock loaded engine
        mock_engine = MagicMock()
        mock_engine.get_stats.return_value = {
            "running": True,
            "steps_executed": 100,
        }
        engine._engine = mock_engine
        engine._loaded = True

        stats = engine.get_stats()

        assert stats["loaded"] is True
        assert stats["running"] is True
        assert stats["steps_executed"] == 100

    def test_get_cache_stats_before_load(self):
        """Test get_cache_stats() before model is loaded."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        stats = engine.get_cache_stats()

        assert stats is None

    def test_get_cache_stats_after_load(self):
        """Test get_cache_stats() when engine is loaded."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_engine = MagicMock()
        mock_engine.get_cache_stats.return_value = {"entries": 10}
        engine._engine = mock_engine

        stats = engine.get_cache_stats()

        assert stats == {"entries": 10}


class TestBatchedEngineModelType:
    """Tests for BatchedEngine.model_type property."""

    def test_model_type_from_config(self):
        """Test model_type from model.config."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_model = MagicMock()
        mock_model.config = MagicMock()
        mock_model.config.model_type = "llama"
        engine._model = mock_model

        assert engine.model_type == "llama"

    def test_model_type_from_config_dict(self):
        """Test model_type from dict-style config."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Create a mock model where config is a dict
        mock_model = MagicMock(spec=["config"])
        # Use a real dict for config
        mock_model.config = {"model_type": "qwen2"}
        engine._model = mock_model

        # The code checks hasattr(config, 'model_type') first,
        # dicts don't have model_type as attribute, so it checks isinstance(config, dict)
        assert engine.model_type == "qwen2"

    def test_model_type_from_args(self):
        """Test model_type from model.args."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_model = MagicMock(spec=["args"])
        mock_model.args = MagicMock()
        mock_model.args.model_type = "gpt_oss"
        engine._model = mock_model

        assert engine.model_type == "gpt_oss"

    def test_model_type_none_when_not_available(self):
        """Test model_type returns None when not available."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_model = MagicMock(spec=[])
        engine._model = mock_model

        assert engine.model_type is None


class TestApplyChatTemplatePartialMode:
    """Tests for partial mode support in _apply_chat_template()."""

    def test_partial_mode_sets_continue_final_message(self):
        """Final assistant message with partial=True sets continue_final_message."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Generate JSON"},
            {"role": "assistant", "content": "{", "partial": True},
        ]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert call_kwargs["continue_final_message"] is True

    def test_partial_non_assistant_ignored(self):
        """partial=True on a non-assistant message does not trigger partial mode."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello", "partial": True},
        ]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is True
        assert "continue_final_message" not in call_kwargs

    def test_partial_field_stripped_before_template(self):
        """partial field is removed from messages before calling apply_chat_template."""
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello", "partial": False},
            {"role": "assistant", "content": "{", "partial": True},
        ]

        engine._apply_chat_template(messages)

        # Check the messages passed to apply_chat_template
        call_args = mock_tokenizer.apply_chat_template.call_args[0][0]
        for msg in call_args:
            assert "partial" not in msg

    def test_partial_true_continues_vs_new_turn(self):
        """Verify the core partial toggle: partial=True continues, absent starts new turn.

        With partial=True on the final assistant message, the engine must pass
        add_generation_prompt=False and continue_final_message=True so the
        model continues from the assistant's content rather than starting a
        new turn.  Without partial, the default add_generation_prompt=True
        appends the generation prompt (e.g. <|im_start|>assistant) for a
        fresh response.

        NOTE: The `name` field is not tested here because its rendering is
        model-template-specific — many templates silently ignore it, so
        assertions on template output would be fragile and model-dependent.
        """
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        engine._tokenizer = mock_tokenizer

        base_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Return JSON with keys: name, age"},
        ]

        # --- partial=True: continue from prefill ---
        mock_tokenizer.apply_chat_template.return_value = "...assistant\n{"
        partial_messages = base_messages + [
            {"role": "assistant", "content": "{", "partial": True},
        ]
        engine._apply_chat_template(partial_messages)

        partial_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert partial_kwargs["add_generation_prompt"] is False
        assert partial_kwargs["continue_final_message"] is True

        # --- no partial: new turn ---
        mock_tokenizer.apply_chat_template.reset_mock()
        mock_tokenizer.apply_chat_template.return_value = "...<|im_start|>assistant\n"
        normal_messages = list(base_messages)  # no trailing assistant
        engine._apply_chat_template(normal_messages)

        normal_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert normal_kwargs["add_generation_prompt"] is True
        assert "continue_final_message" not in normal_kwargs

    def test_partial_with_streaming(self):
        """partial mode kwargs are the same regardless of downstream streaming.

        The engine's _apply_chat_template is called identically for streaming
        and non-streaming — the partial toggle affects template kwargs only,
        not the generation path.  This test confirms the kwargs are set
        correctly when the messages would be used in a streaming context.
        """
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "...1."
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "List 3 colors"},
            {"role": "assistant", "content": "1.", "partial": True},
        ]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert call_kwargs["continue_final_message"] is True
        # partial stripped from message dicts
        call_msgs = mock_tokenizer.apply_chat_template.call_args[0][0]
        assert "partial" not in call_msgs[-1]

    def test_count_then_apply_chat_template_idempotent_under_partial_mode(self):
        """Server flow: count_chat_tokens then _apply_chat_template on the
        same messages list must render with identical partial-mode flags.

        Mimics the post-fix server contract: detect_and_strip_partial once
        at the API boundary, forward the resolved value to engine methods
        via an explicit is_partial parameter, and assert both phases pass
        the same partial-mode flags to apply_chat_template.
        """
        from fusion_mlx.api.utils import detect_and_strip_partial
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        mock_tokenizer.encode.return_value = [1, 2, 3]
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Generate JSON"},
            {"role": "assistant", "content": "{", "partial": True},
        ]

        # Server flow: detect_and_strip_partial once at the API boundary,
        # forward the resolved value to all engine methods.
        is_partial = detect_and_strip_partial(messages)
        assert is_partial is True

        # Phase 1: count.
        engine.count_chat_tokens(messages, is_partial=is_partial)
        count_kwargs = dict(mock_tokenizer.apply_chat_template.call_args.kwargs)

        # Phase 2: chat.  Operates on the same (now-stripped) messages list.
        engine._apply_chat_template(messages, is_partial=is_partial)
        chat_kwargs = dict(mock_tokenizer.apply_chat_template.call_args.kwargs)

        # Both phases must render with identical partial-mode flags.
        assert count_kwargs.get("continue_final_message") == chat_kwargs.get(
            "continue_final_message"
        ), (
            "continue_final_message diverged across phases: "
            f"count={count_kwargs.get('continue_final_message')}, "
            f"chat={chat_kwargs.get('continue_final_message')}"
        )
        assert (
            count_kwargs["add_generation_prompt"]
            == chat_kwargs["add_generation_prompt"]
        ), (
            "add_generation_prompt diverged across phases: "
            f"count={count_kwargs['add_generation_prompt']}, "
            f"chat={chat_kwargs['add_generation_prompt']}"
        )

        # Specific contract: with partial=True forwarded, both phases use
        # continue_final_message=True (not add_generation_prompt=True).
        assert count_kwargs["continue_final_message"] is True
        assert count_kwargs["add_generation_prompt"] is False


class TestBatchedEnginePrewarm:
    """Tests for BatchedEngine._prewarm (cold-start kernel compile)."""

    def test_prewarm_env_gate_default_on(self, monkeypatch):
        """FUSION_MLX_PREWARM default '1' → prewarm eligible; '0' disables."""
        import os

        monkeypatch.delenv("FUSION_MLX_PREWARM", raising=False)
        assert os.getenv("FUSION_MLX_PREWARM", "1") != "0"

        monkeypatch.setenv("FUSION_MLX_PREWARM", "0")
        assert os.getenv("FUSION_MLX_PREWARM", "1") == "0"

    def test_prewarm_nonfatal_on_exception(self, monkeypatch):
        """_prewarm must not raise if make_prompt_cache fails (non-fatal optimization)."""
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        mock_tok = MagicMock()
        mock_tok.encode.return_value = [1]
        mock_tok.eos_token_id = 0
        engine._model = MagicMock()
        engine._tokenizer = mock_tok
        engine._model_load_executor = ThreadPoolExecutor(max_workers=1)

        def _boom(model):
            raise RuntimeError("make_prompt_cache boom")

        monkeypatch.setattr(
            "mlx_lm.models.cache.make_prompt_cache", _boom, raising=False
        )

        async def _call():
            loop = asyncio.get_running_loop()
            await engine._prewarm(loop)

        asyncio.run(_call())
        engine._model_load_executor.shutdown(wait=True)
