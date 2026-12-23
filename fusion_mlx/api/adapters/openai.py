# SPDX-License-Identifier: Apache-2.0
"""
OpenAI API adapter for FusionMLX.

This adapter handles conversion between OpenAI API format and the internal
request/response format used by the inference engine.
"""

import json
import logging
import uuid

from ..cache_usage import (
    log_prompt_cache_usage,
    prompt_cache_usage_fields,
)
from ..openai_models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionTokensDetails,
    PromptTokensDetails,
    Usage,
)
from ..thinking import extract_thinking
from ..tool_calling import convert_tools_for_template
from ..utils import (
    clean_special_tokens,
    extract_text_content,
    sanitize_output,
    sanitize_reasoning_for_stream,
)
from .base import (
    BaseAdapter,
    InternalMessage,
    InternalRequest,
    InternalResponse,
    StreamChunk,
)

logger = logging.getLogger(__name__)


class OpenAIAdapter(BaseAdapter):
    """
    Adapter for OpenAI API format.

    Handles conversion between OpenAI chat completion requests/responses
    and the internal format used by the inference engine.
    """

    @property
    def name(self) -> str:
        return "openai"

    def parse_request(self, request: ChatCompletionRequest) -> InternalRequest:
        """
        Convert an OpenAI ChatCompletionRequest to internal format.

        Args:
            request: OpenAI chat completion request.

        Returns:
            InternalRequest in unified format.
        """
        # Extract text content from messages
        messages = extract_text_content(request.messages)

        # Convert to internal messages
        internal_messages = [
            InternalMessage(
                role=msg.get("role", "user"),
                content=msg.get("content", ""),
            )
            for msg in messages
        ]

        # Convert tools if provided
        tools = None
        if request.tools:
            tools = convert_tools_for_template(request.tools)

        if request.max_tokens is None:
            # Audit 1019 L7: a missing max_tokens used to become 2048 with no
            # signal, so long answers were truncated and the client saw a
            # normal finish_reason. Keep the bound (unbounded generation can
            # OOM), but say so.
            logger.warning(
                "chat completion without max_tokens: defaulting to 2048 output "
                "tokens — long answers will be truncated. Pass max_tokens to "
                "control the limit."
            )
        return InternalRequest(
            messages=internal_messages,
            max_tokens=request.max_tokens or 2048,
            temperature=request.temperature if request.temperature is not None else 1.0,
            top_p=request.top_p if request.top_p is not None else 1.0,
            min_p=request.min_p if request.min_p is not None else 0.0,
            presence_penalty=(
                request.presence_penalty
                if request.presence_penalty is not None
                else 0.0
            ),
            frequency_penalty=(
                request.frequency_penalty
                if request.frequency_penalty is not None
                else 0.0
            ),
            stream=request.stream or False,
            stop=(
                request.stop
                if isinstance(request.stop, list)
                else ([request.stop] if request.stop else None)
            ),
            tools=tools,
            tool_choice=request.tool_choice,
            response_format=request.response_format,
            model=request.model,
            request_id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        )

    def format_response(
        self,
        response: InternalResponse,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        """
        Convert an internal response to OpenAI ChatCompletionResponse.

        Args:
            response: Internal response object.
            request: Original OpenAI request.

        Returns:
            ChatCompletionResponse in OpenAI format.
        """
        # Separate thinking from content. When the engine already ran a
        # model-aware reasoning parser (_apply_reasoning_parser, engines/base)
        # it stripped the thinking trace out of response.text and attached it
        # as response.reasoning_content — prefer that over re-running the
        # generic tag parser, which would find no tags in the cleaned text
        # and silently drop the reasoning (G-4 #0912 audit). Fall back to
        # tag-based extraction only when the engine did not separate.
        engine_reasoning = getattr(response, "reasoning_content", None)
        if engine_reasoning:
            thinking_content = engine_reasoning
            content = response.text.strip() if response.text else None
        else:
            raw_text = clean_special_tokens(response.text) if response.text else ""
            thinking_content, regular_content = extract_thinking(
                raw_text, finish_reason=response.finish_reason
            )
            content = regular_content.strip() if regular_content else None

        # AtomCode 专题优化: tool_calls 场景清空 content 避双份数据冲突 (2026-07-19)
        # 原 content 含原始 <function=Bash> 模板文本, 与 tool_calls 双份数据致 claude /init 解析冲突停止
        # tool_calls 场景 content 清空 (OpenAI 规范: tool_calls 时 content 可 null)
        if response.tool_calls:
            content = None

        # Determine finish reason
        finish_reason = "tool_calls" if response.tool_calls else response.finish_reason

        # RFC-012 stage 1a (#1915): split reasoning out of completion tokens
        # via the character ratio of the already-separated thinking trace.
        # O = completion - R by construction, so the pair never double
        # counts; the ratio estimate is flagged reasoning_tokens_estimated.
        _completion_total = response.completion_tokens or 0
        _think_chars = len(thinking_content or "")
        _content_chars = len(content or "")
        if _completion_total > 0 and _think_chars > 0:
            _denom = _think_chars + _content_chars
            _reasoning_est = (
                int(round(_completion_total * _think_chars / _denom))
                if _denom > 0
                else _completion_total
            )
            _reasoning_est = min(max(_reasoning_est, 0), _completion_total)
            _completion_details = CompletionTokensDetails(
                reasoning_tokens=_reasoning_est,
                reasoning_tokens_estimated=True,
            )
        elif _completion_total > 0:
            _completion_details = CompletionTokensDetails(
                reasoning_tokens=0,
                reasoning_tokens_estimated=False,
            )
        else:
            _completion_details = None

        _prompt_cache = prompt_cache_usage_fields(
            response.prompt_tokens, response.cached_tokens
        )
        if getattr(response, "prefix_id", None):
            # Tagged-prefix fields report the tag-scoped cache domain. The
            # automatic radix hit/miss split (from cached_tokens) is retained
            # alongside; only the tag-scoped trio is overridden.
            _prompt_cache.update(
                # Legacy outputs without tagged fields normalize to False/0
                # so clients never see null tagged usage on a tagged request.
                prefix_cache_hit=bool(getattr(response, "prefix_cache_hit", False)),
                cached_prefix_tokens=int(
                    getattr(response, "cached_prefix_tokens", 0) or 0
                ),
                prefix_id=getattr(response, "prefix_id", None),
            )
        log_prompt_cache_usage(
            request_id=response.request_id or "unknown",
            model=request.model,
            prompt_tokens=response.prompt_tokens,
            cached_tokens=response.cached_tokens,
            cache_source=getattr(response, "cache_source", "") or None,
            completion_tokens=response.completion_tokens,
            cache_namespace=getattr(response, "cache_namespace", "default"),
            finish_reason=finish_reason,
        )
        return ChatCompletionResponse(
            id=response.request_id or f"chatcmpl-{uuid.uuid4().hex[:12]}",
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    message=AssistantMessage(
                        content=content,
                        reasoning_content=(
                            thinking_content if thinking_content else None
                        ),
                        tool_calls=response.tool_calls,
                    ),
                    finish_reason=finish_reason,
                    logprobs=(response.logprobs if request.logprobs else None),
                )
            ],
            usage=Usage(
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.prompt_tokens + response.completion_tokens,
                prompt_tokens_details=PromptTokensDetails(
                    # #1939: serving-side sanity clamp — cached is a split of
                    # the prompt, never larger than it.
                    cached_tokens=min(
                        (
                            getattr(response, "cached_prefix_tokens", None)
                            if getattr(response, "cached_prefix_tokens", None)
                            is not None
                            else (response.cached_tokens or 0)
                        ),
                        response.prompt_tokens or 0,
                    ),
                    # RFC-012 stage 1a (#1915): KV prefix provenance.
                    cache_source=getattr(response, "cache_source", "") or None,
                ),
                completion_tokens_details=_completion_details,
                **_prompt_cache,
                model_load_duration=response.model_load_duration,
                time_to_first_token=response.time_to_first_token,
                generation_tokens_per_second=response.generation_tokens_per_second,
                # RFC-012 stage 1a (#1915): decode wall-clock when the
                # scheduler stamped it; None = unknown, never guessed.
                generation_duration=getattr(response, "generation_duration_s", None),
                # #1939: a server-side abort that still delivers a final
                # payload reports partial counts as "partial", not "final".
                provenance=(
                    "partial" if (response.finish_reason or "") == "abort" else "final"
                ),
            ),
            # #1528: echo the accepted per-request speculative override so
            # benchmark tooling can distinguish applied from ignored.
            speculative=getattr(request, "speculative", None),
        )

    def format_stream_chunk(
        self,
        chunk: StreamChunk,
        request: ChatCompletionRequest,
        encoder=None,
    ) -> str:
        if encoder is not None and not chunk.is_first and not chunk.is_last:
            if chunk.text and not chunk.tool_call_delta and not chunk.reasoning_content:
                # #1756: the fast-path SSE template cannot carry logprobs —
                # fall through to the full chunk builder when the request
                # asked for them so the delta keeps choices[0].logprobs.
                if request.logprobs and chunk.logprobs:
                    pass
                else:
                    _content = sanitize_output(chunk.text)
                    if _content:
                        return encoder.encode_chat_chunk(
                            content=_content,
                            finish_reason=None,
                        )
                    return ""
            if chunk.reasoning_content and not chunk.text and not chunk.tool_call_delta:
                _rc = sanitize_reasoning_for_stream(chunk.reasoning_content)
                if _rc:
                    return encoder.encode_chat_chunk(
                        content=None,
                        finish_reason=None,
                        reasoning_content=_rc,
                    )
                return ""

        if encoder is not None:
            request_id = encoder.response_id
        else:
            request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

        delta = ChatCompletionChunkDelta(
            content=chunk.text if chunk.text else None,
            reasoning_content=(
                chunk.reasoning_content if chunk.reasoning_content else None
            ),
            tool_calls=chunk.tool_call_delta,
        )

        if chunk.is_first:
            delta.role = "assistant"

        response = ChatCompletionChunk(
            id=request_id,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    delta=delta,
                    finish_reason=chunk.finish_reason,
                    logprobs=(chunk.logprobs if request.logprobs else None),
                )
            ],
        )

        if chunk.is_last and (chunk.prompt_tokens > 0 or chunk.completion_tokens > 0):
            _prompt_cache = log_prompt_cache_usage(
                request_id=request_id,
                model=request.model,
                prompt_tokens=chunk.prompt_tokens,
                cached_tokens=chunk.cached_tokens,
                cache_source=getattr(chunk, "cache_source", None),
                completion_tokens=chunk.completion_tokens,
                cache_namespace=getattr(chunk, "cache_namespace", "default"),
                finish_reason=chunk.finish_reason,
                stream=True,
            )
            # #1915 RFC-012 stage 1a: cached vs uncached prompt reported
            # separately (cached_tokens <= prompt_tokens, uncached is the
            # remainder); reasoning tokens ride completion_tokens_details as
            # a split of completion_tokens, never an addition.
            _prefix_id = getattr(chunk, "prefix_id", None)
            if _prefix_id:
                _prompt_cache.update(
                    # Legacy chunks without tagged fields normalize to False/0.
                    prefix_cache_hit=bool(getattr(chunk, "prefix_cache_hit", False)),
                    cached_prefix_tokens=int(
                        getattr(chunk, "cached_prefix_tokens", 0) or 0
                    ),
                    prefix_id=_prefix_id,
                )
            response.usage = Usage(
                prompt_tokens=chunk.prompt_tokens,
                completion_tokens=chunk.completion_tokens,
                total_tokens=chunk.prompt_tokens + chunk.completion_tokens,
                prompt_tokens_details=PromptTokensDetails(
                    # #1939: serving-side sanity clamp — cached is a split of
                    # the prompt, never larger than it.
                    cached_tokens=min(
                        chunk.cached_tokens or 0,
                        chunk.prompt_tokens or 0,
                    ),
                    cache_source=getattr(chunk, "cache_source", None) or None,
                ),
                completion_tokens_details=(
                    # 0 = uncountable/absent split — omit the field rather
                    # than report silent zero reasoning (RFC-012 1a).
                    # #1939 reopen: reasoning is a split of completion_tokens
                    # — bounded to 0..completion_tokens after mutation.
                    CompletionTokensDetails(
                        reasoning_tokens=min(
                            max(chunk.reasoning_tokens, 0),
                            chunk.completion_tokens or 0,
                        )
                    )
                    if chunk.reasoning_tokens and chunk.reasoning_tokens > 0
                    else None
                ),
                **_prompt_cache,
                model_load_duration=chunk.model_load_duration,
                time_to_first_token=chunk.time_to_first_token,
                generation_tokens_per_second=chunk.generation_tokens_per_second,
                generation_duration=chunk.generation_duration,
                timing_basis=(
                    "generation_loop_wall" if chunk.generation_duration else None
                ),
                # #1939: a server-side abort that still delivers the final
                # SSE usage chunk reports partial counts as "partial".
                provenance=(
                    "partial" if (chunk.finish_reason or "") == "abort" else "final"
                ),
            )
        # #1890: stamp the KV quantization signal on the final chunk so
        # streaming clients see the same per-request flag as non-streaming.
        if (
            chunk.is_last
            and getattr(chunk, "kv_cache_quantized_bits", None) is not None
        ):
            response.kv_cache_quantized_bits = float(chunk.kv_cache_quantized_bits)

        # #2018: stamp execution identity on the final chunk so streaming
        # clients see the same provenance the non-streaming body carries.
        if chunk.is_last and getattr(chunk, "execution_identity", None) is not None:
            response.execution_identity = chunk.execution_identity

        # #1939: exclude_none drops the explicit gpu_wall_seconds=None
        # missing marker; re-insert it on the final usage payload so wire
        # field-absence is never confused with an uninstrumented marker.
        payload = response.model_dump(exclude_none=True)
        if "usage" in payload:
            payload["usage"]["gpu_wall_seconds"] = None
        # Compact separators match model_dump_json output byte-for-byte
        # (SSE consumers and tests assert the compact wire format).
        return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"

    def format_stream_end(self, request: ChatCompletionRequest) -> str:
        """
        Format the stream end marker for OpenAI format.

        Args:
            request: Original OpenAI request.

        Returns:
            SSE-formatted end marker.
        """
        return "data: [DONE]\n\n"

    def create_error_response(
        self,
        error: str,
        error_type: str = "server_error",
        status_code: int = 500,
    ) -> dict:
        """
        Create an error response in OpenAI format.

        Args:
            error: Error message.
            error_type: Type of error.
            status_code: HTTP status code.

        Returns:
            Error response dict.
        """
        return {
            "error": {
                "message": error,
                "type": error_type,
                "param": None,
                "code": status_code,
            }
        }
