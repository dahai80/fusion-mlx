# SPDX-License-Identifier: Apache-2.0
"""
Adapter for converting between Anthropic Messages API and OpenAI Chat Completions API.

Handles translation of:
- Requests: Anthropic → OpenAI format
- Responses: OpenAI → Anthropic format
- Messages: Content blocks, tool calls, tool results
"""

import json
import logging
import re
import secrets
import uuid

logger = logging.getLogger(__name__)

from .anthropic_models import (
    AnthropicMessage,
    AnthropicTool,
    AnthropicUsage,
    ContentBlockText,
    ContentBlockThinking,
    ContentBlockToolUse,
    MessagesRequest,
    MessagesResponse,
)
from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    ToolDefinition,
)

_TOOLU_TAIL_RE = re.compile(r"^[0-9a-fA-F]+$")


def to_anthropic_tool_use_id(openai_id: str | None) -> str:
    if isinstance(openai_id, str) and openai_id.startswith("call_"):
        tail = openai_id[len("call_") :]
        if tail and _TOOLU_TAIL_RE.match(tail):
            return "toolu_" + tail
    if isinstance(openai_id, str) and openai_id.startswith("toolu_"):
        tail = openai_id[len("toolu_") :]
        if tail and _TOOLU_TAIL_RE.match(tail):
            return openai_id
    return f"toolu_{secrets.token_hex(12)}"


class AnthropicOutputConfigError(ValueError):
    pass


def anthropic_to_openai(request: MessagesRequest) -> ChatCompletionRequest:
    """
    Convert an Anthropic Messages API request to OpenAI Chat Completions format.

    Handles:
    - system field → system message
    - Content blocks → OpenAI message format
    - tool_use/tool_result → OpenAI tool_calls/tool messages
    - Anthropic tools → OpenAI tools

    Args:
        request: Anthropic Messages API request

    Returns:
        OpenAI ChatCompletionRequest
    """
    messages = []

    # Convert system to system message
    prefix_cache_boundary = None
    if request.system:
        if isinstance(request.system, str):
            system_text = request.system
            # Detect explicit boundary marker from clients (e.g. fusion-code)
            boundary_marker = "SYSTEM_PROMPT_DYNAMIC_BOUNDARY"
            marker_idx = system_text.find(boundary_marker)
            if marker_idx != -1:
                # Rough token estimate: ~4 chars per token for English/code
                prefix_cache_boundary = len(system_text[:marker_idx]) // 4
                # Remove the marker itself from the text
                system_text = (
                    system_text[:marker_idx]
                    + system_text[marker_idx + len(boundary_marker) :]
                )
        elif isinstance(request.system, list):
            # System can be a list of SystemContent models or dicts
            parts = []
            cached_char_count = 0
            for block in request.system:
                block_text = ""
                has_cache_control = False
                if isinstance(block, dict) and block.get("type") == "text":
                    block_text = block.get("text", "")
                    has_cache_control = block.get("cache_control") is not None
                elif hasattr(block, "type") and block.type == "text":
                    block_text = getattr(block, "text", "")
                    has_cache_control = (
                        getattr(block, "cache_control", None) is not None
                    )
                elif isinstance(block, str):
                    block_text = block
                parts.append(block_text)
                # The boundary is at the END of the last cache_control-marked block
                if has_cache_control:
                    cached_char_count = (
                        sum(len(p) for p in parts) + len(parts) - 1
                    )  # include newlines
                # Also detect explicit boundary marker
                boundary_marker = "SYSTEM_PROMPT_DYNAMIC_BOUNDARY"
                marker_idx = block_text.find(boundary_marker)
                if marker_idx != -1:
                    cached_char_count = (
                        sum(len(p) for p in parts[:-1]) + len(parts) - 2 + marker_idx
                    )
            system_text = "\n".join(parts)
            if cached_char_count > 0:
                prefix_cache_boundary = cached_char_count // 4
        else:
            system_text = str(request.system)
        # Strip per-request billing/tracking headers injected by some
        # clients (e.g. Claude Code).  These contain a per-request hash
        # that prevents prefix-cache reuse across turn boundaries. The old
        # x-anthropic- name is kept for one release alongside the renamed
        # x-fusion- header (fusion-code#426, #1796).
        system_text = re.sub(
            r"(?:x-fusion-billing-header|x-anthropic-billing-header):[^\n]*\n?",
            "",
            system_text,
        )
        messages.append(Message(role="system", content=system_text))

    # Convert each message
    for msg in request.messages:
        converted = _convert_message(msg)
        messages.extend(converted)

    # Convert tools
    tools = None
    if request.tools:
        tools = [_convert_tool(t) for t in request.tools]

    # Convert tool_choice
    tool_choice = None
    if request.tool_choice:
        tool_choice = _convert_tool_choice(request.tool_choice)

    return ChatCompletionRequest(
        model=request.model,
        messages=messages,
        max_tokens=request.max_tokens,
        prefix_cache_boundary=prefix_cache_boundary,
        # Forward None when the Anthropic client omits the field so the
        # server-side sampling cascade (request > CLI > alias overlay >
        # generation_config.json > fallback) can fire. Hard-coding 0.7
        # / 0.9 here would short-circuit the cascade at layer 1 and rob
        # Anthropic-compat clients of the model author's curated defaults.
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stream=request.stream,
        stop=request.stop_sequences,
        tools=tools,
        tool_choice=tool_choice,
    )


def openai_to_anthropic(
    response: ChatCompletionResponse,
    model: str,
    reasoning_enabled: bool = True,
    matched_stop: str | None = None,
) -> MessagesResponse:
    """
    Convert an OpenAI Chat Completions response to Anthropic Messages API format.

    Args:
        response: OpenAI ChatCompletionResponse
        model: Model name for the response

    Returns:
        Anthropic Messages API response
    """
    content = []
    choice = response.choices[0] if response.choices else None

    if choice:
        # Add thinking block FIRST so it appears before the answer text,
        # matching Anthropic's extended-thinking SDK convention. Without
        # this block ``<think>...</think>`` reasoning would silently
        # disappear from the non-streaming response — issue #413.
        if reasoning_enabled and choice.message.reasoning_content:
            content.append(
                ContentBlockThinking(
                    thinking=choice.message.reasoning_content,
                )
            )

        # Add text content
        if choice.message.content:
            content.append(
                ContentBlockText(
                    text=choice.message.content,
                )
            )

        # Add tool use blocks
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                if isinstance(tc, dict):
                    tc_id = tc.get("id", "")
                    func = tc.get("function", {})
                    args_raw = func.get("arguments", "{}")
                    func_name = func.get("name", "")
                else:
                    tc_id = tc.id
                    args_raw = tc.function.arguments
                    func_name = tc.function.name

                try:
                    tool_input = json.loads(args_raw)
                except (json.JSONDecodeError, AttributeError):
                    tool_input = {}

                if func_name == "computer":
                    from ..tool_parsers.ui_tars_tool_parser import (
                        translate_to_anthropic_spec_keys,
                    )

                    logger.info(
                        "ui_tars anthropic coord translate: tool=%s keys=%s",
                        func_name,
                        list(tool_input.keys()),
                    )
                    tool_input = translate_to_anthropic_spec_keys(tool_input)

                content.append(
                    ContentBlockToolUse(
                        id=tc_id,
                        name=func_name,
                        input=tool_input,
                    )
                )

        stop_reason = _convert_stop_reason(choice.finish_reason)
    else:
        stop_reason = "end_turn"

    stop_sequence: str | None = None
    if matched_stop is not None and stop_reason == "end_turn":
        stop_reason = "stop_sequence"
        stop_sequence = matched_stop

    # If no content blocks, add empty text
    if not content:
        content.append(ContentBlockText(text=""))

    return MessagesResponse(
        model=model,
        content=content,
        stop_reason=stop_reason,
        stop_sequence=stop_sequence,
        usage=AnthropicUsage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        ),
    )


def _convert_message(msg: AnthropicMessage) -> list[Message]:
    """
    Convert an Anthropic message to one or more OpenAI messages.

    Anthropic tool_result blocks (sent as user messages) need to be
    split into separate OpenAI tool messages.

    Args:
        msg: Anthropic message

    Returns:
        List of OpenAI messages
    """
    # Simple string content
    if isinstance(msg.content, str):
        return [Message(role=msg.role, content=msg.content)]

    # Content is a list of blocks
    messages = []
    text_parts = []
    tool_calls_for_assistant = []
    tool_results = []

    for block in msg.content:
        if block.type == "text":
            text_parts.append(block.text or "")

        elif block.type == "tool_use":
            # Assistant message with tool calls
            tool_input = block.input or {}
            tool_calls_for_assistant.append(
                {
                    "id": block.id or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": block.name or "",
                        "arguments": json.dumps(tool_input),
                    },
                }
            )

        elif block.type == "tool_result":
            # Tool result → OpenAI tool message
            result_content = block.content
            if isinstance(result_content, list):
                # Extract text from content blocks
                parts = []
                for item in result_content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(item.get("text", ""))
                    elif isinstance(item, str):
                        parts.append(item)
                result_content = "\n".join(parts)
            elif result_content is None:
                result_content = ""

            tool_results.append(
                Message(
                    role="tool",
                    content=str(result_content),
                    tool_call_id=block.tool_use_id or "",
                )
            )

    # Build the messages
    if msg.role == "assistant":
        combined_text = "\n".join(text_parts) if text_parts else None
        if tool_calls_for_assistant:
            messages.append(
                Message(
                    role="assistant",
                    content=combined_text or "",
                    tool_calls=tool_calls_for_assistant,
                )
            )
        elif combined_text is not None:
            messages.append(Message(role="assistant", content=combined_text))
        else:
            messages.append(Message(role="assistant", content=""))
    elif msg.role == "user":
        # User messages: collect text parts, then add tool results separately
        if text_parts:
            combined_text = "\n".join(text_parts)
            messages.append(Message(role="user", content=combined_text))

        # Tool results become separate tool messages
        messages.extend(tool_results)

        # If no text and no tool results, add empty user message
        if not text_parts and not tool_results:
            messages.append(Message(role="user", content=""))
    else:
        # Other roles
        combined_text = "\n".join(text_parts) if text_parts else ""
        messages.append(Message(role=msg.role, content=combined_text))

    return messages


def _convert_tool(tool: AnthropicTool) -> ToolDefinition:
    """
    Convert an Anthropic tool definition to OpenAI format.

    Anthropic: {"name": "...", "description": "...", "input_schema": {...}}
    OpenAI: {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    return ToolDefinition(
        type="function",
        function={
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema or {"type": "object", "properties": {}},
        },
    )


def _convert_tool_choice(tool_choice: dict | object) -> str | dict | None:
    """
    Convert Anthropic tool_choice to OpenAI format.

    Anthropic: {"type": "auto"} | {"type": "any"} | {"type": "tool", "name": "..."}
    OpenAI: "auto" | "none" | "required" | {"type": "function", "function": {"name": "..."}}
    """
    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type", "auto")
        choice_name = tool_choice.get("name", "")
    else:
        choice_type = getattr(tool_choice, "type", "auto")
        choice_name = getattr(tool_choice, "name", "") or ""

    if choice_type == "auto":
        return "auto"
    elif choice_type == "any":
        return "required"
    elif choice_type == "tool":
        return {
            "type": "function",
            "function": {"name": choice_name},
        }
    elif choice_type == "none":
        return "none"

    return "auto"


def _convert_stop_reason(openai_reason: str | None) -> str:
    """
    Convert OpenAI finish_reason to Anthropic stop_reason.

    OpenAI: "stop" | "tool_calls" | "length" | "content_filter"
    Anthropic: "end_turn" | "tool_use" | "max_tokens" | "stop_sequence"
    """
    if openai_reason is None:
        return "end_turn"

    mapping = {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "length": "max_tokens",
        "content_filter": "end_turn",
    }
    return mapping.get(openai_reason, "end_turn")
