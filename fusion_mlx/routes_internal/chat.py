"""Compatibility shim: re-exports router + restores deleted helpers.

The original ``routes_internal/chat.py`` was deleted in f4e2c05.
Tests still import from this path. This shim re-exports ``router``
from the current ``api.openai`` and restores the deleted
helper functions that tests depend on.
"""

import json
import logging
import re
import uuid

from ..api.openai import router  # noqa: F401
from ..service.helpers import (
    _parse_tool_calls_with_parser,  # noqa: F401
    _resolve_enable_thinking,  # noqa: F401
    _resolve_temperature,  # noqa: F401
    _resolve_top_p,  # noqa: F401
    get_engine,  # noqa: F401
)

logger = logging.getLogger(__name__)

_SAFE_DEEPSEEK_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _tool_call_name(tc) -> str | None:
    if isinstance(tc, dict):
        fn = tc.get("function")
        if isinstance(fn, dict):
            return fn.get("name")
        if fn is not None:
            return getattr(fn, "name", None)
        return tc.get("name")
    fn = getattr(tc, "function", None)
    if isinstance(fn, dict):
        return fn.get("name")
    if fn is not None:
        return getattr(fn, "name", None)
    return getattr(tc, "name", None)


def _forced_tool_call_prefix(parser_name: str | None, function_name: str) -> str | None:
    if not function_name:
        return None
    _verified_json_tool_call_parsers = {"hermes"}
    if parser_name in _verified_json_tool_call_parsers:
        return f'\u001b\n{{"name": {json.dumps(function_name)}, "arguments": '
    if parser_name == "deepseek_v31":
        if not _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(function_name):
            return None
        return (
            "<\uff5ctool\u2581calls\u2581begin\uff5c>"
            "<\uff5ctool\u2581call\u2581begin\uff5c>"
            f"{function_name}"
            "<\uff5ctool\u2581sep\uff5c>"
        )
    if parser_name in ("deepseek_v3", "deepseek_r1_0528"):
        if not _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(function_name):
            return None
        return (
            "<\uff5ctool\u2581calls\u2581begin\uff5c>"
            "<\uff5ctool\u2581call\u2581begin\uff5c>"
            f"function<\uff5ctool\u2581sep\uff5c>{function_name}\n```json\n"
        )
    return None


def _synthesize_forced_tool_call(
    name: str, arguments: str = "{}", *, raw_text: str | None = None
):
    from ..api.models import FunctionCall, ToolCall

    recovered = _recover_partial_tool_args(raw_text, expected_name=name)
    final_args = recovered if recovered is not None else arguments

    return ToolCall(
        id=f"call_{uuid.uuid4().hex[:8]}",
        type="function",
        function=FunctionCall(name=name, arguments=final_args),
    )


def _recover_partial_tool_args(
    raw_text: str | None, expected_name: str | None = None
) -> str | None:
    if not raw_text:
        return None
    text = raw_text

    def _open_wire_span_start(idx: int) -> int | None:
        _WIRE_SPAN_OPENERS = (
            "\u001b",
            "<function=",
            "<function>",
            "[TOOL_CALLS]",
            "<|python_tag|>",
            "<|tool_calls_section_begin|>",
            "<minimax:tool_call>",
            "<invoke",
            "\u001b",
        )
        _WIRE_SPAN_CLOSERS = (
            "\u001b",
            "</function>",
            "[/TOOL_CALLS]",
            "<|tool_calls_section_end|>",
            "</minimax:tool_call>",
            "</invoke>",
            "\u001b",
        )
        prefix = text[:idx]
        op_pos = -1
        for opener in _WIRE_SPAN_OPENERS:
            pos = prefix.rfind(opener)
            if pos > op_pos:
                op_pos = pos
        if op_pos < 0:
            return None
        cl_pos = -1
        for closer in _WIRE_SPAN_CLOSERS:
            pos = prefix.rfind(closer)
            if pos > cl_pos:
                cl_pos = pos
        return op_pos if op_pos >= 0 and op_pos > cl_pos else None

    import re as _re

    pattern = _re.compile(r'"arguments"\s*:\s*\{')
    for m in pattern.finditer(text):
        idx = m.end() - 1
        if expected_name:
            span_start = _open_wire_span_start(idx)
            lookback = span_start if span_start is not None else max(0, idx - 512)
            window = text[lookback:idx]
            if (
                f'"name": "{expected_name}"' not in window
                and f'"name":"{expected_name}"' not in window
            ):
                continue
        depth = 0
        in_string = False
        escape = False
        pos = idx
        scan_end = min(len(text), idx + 8192)
        while pos < scan_end:
            ch = text[pos]
            if escape:
                escape = False
            elif in_string:
                if ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[idx : pos + 1]
                        try:
                            json.loads(candidate)
                            return candidate
                        except (json.JSONDecodeError, ValueError):
                            break
            pos += 1
    return None


def _normalize_ui_tars_tcs_for_chat(tool_calls: list | None) -> list | None:
    if not tool_calls:
        return tool_calls
    from ..tool_parsers.ui_tars_tool_parser import (
        normalize_ui_tars_chat_tool_call_arguments,
    )

    out = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            out.append(tc)
            continue
        fn = tc.get("function") or {}
        name = fn.get("name")
        args = fn.get("arguments")
        if not isinstance(args, str):
            out.append(tc)
            continue
        new_args = normalize_ui_tars_chat_tool_call_arguments(args, name)
        if new_args is args:
            out.append(tc)
            continue
        new_tc = dict(tc)
        new_fn = dict(fn)
        new_fn["arguments"] = new_args
        new_tc["function"] = new_fn
        out.append(new_tc)
    return out


def _is_harmony_cut_short_stream(
    reasoning_parser,
    accumulated_reasoning: str,
    accumulated_text: str,
    tool_calls_detected: bool,
) -> bool:
    rp_is_harmony = (
        type(reasoning_parser).__name__ == "HarmonyReasoningParser"
        if reasoning_parser is not None
        else False
    )
    return bool(
        rp_is_harmony
        and accumulated_reasoning
        and not accumulated_text
        and not tool_calls_detected
    )


_CHANNEL_ROUTED_TOOL_FORMAT_TAGS = {"harmony", "gemma4"}


def _engine_supports_channel_routed_tool_calls(engine) -> bool:
    """Return True if the engine can produce structured tool calls via
    the channel-routing path (harmony / gemma4 OutputRouter lanes).

    The probe builds the streaming router from the engine tokenizer and
    checks whether its format tag carries a structured tool channel.
    Returns False (never raises) when the engine has no tokenizer or the
    router factory fails — the gate then falls back to the parser-only
    path. Text-marker formats (e.g. think_tag) do NOT emit structured
    tool calls and must not trip the bypass.
    """
    tok = getattr(engine, "tokenizer", None)
    if tok is None:
        return False
    try:
        from ..output_router import OutputRouter

        router = OutputRouter.from_tokenizer_for_streaming(tok)
    except Exception:
        logger.debug("channel-routed probe: router factory failed", exc_info=True)
        return False
    if router is None:
        return False
    tag = getattr(getattr(router, "map", None), "format_tag", None)
    return tag in _CHANNEL_ROUTED_TOOL_FORMAT_TAGS


async def stream_chat_completion(*args, **kwargs):
    """Compatibility stub - tests monkeypatch this at runtime."""
    if False:
        yield ""


async def stream_chat_completion_guided(*args, **kwargs):
    """Compatibility stub - tests monkeypatch this at runtime."""
    if False:
        yield ""


async def stream_chat_completion_strict_postgen(*args, **kwargs):
    """Compatibility stub - tests monkeypatch this at runtime."""
    if False:
        yield ""


async def _create_chat_completion_impl(*args, **kwargs):
    """Compatibility stub - tests monkeypatch this at runtime."""
    raise NotImplementedError(
        "_create_chat_completion_impl was removed; "
        "use fusion_mlx.api.openai directly"
    )


# ── #2095/#445: prompt-level tool_choice enforcement ────────────────
# The live chat surface (api/openai/chat.py) accepted tool_choice but
# never enforced it locally. These helpers implement the enforcement
# contract and are invoked from the route; they live here so tests can
# monkeypatch the module-level seams (_parse_tool_calls_with_parser,
# _engine_supports_channel_routed_tool_calls, _synthesize_forced_tool_call).

_TOOL_CHOICE_AUTO_SUFFIX = (
    "You have access to the tools provided in this conversation. "
    "When the user's request can be answered without a tool, respond "
    "in natural language."
)

_TOOL_CHOICE_REQUIRED_SUFFIX = (
    "The user requires a tool call this turn. You MUST call one of the "
    "provided tools to answer the user's question. Do not respond with "
    "plain text."
)


def _tool_choice_named_suffix(function_name: str) -> str:
    return (
        f"The user requires a tool call this turn. You MUST call the tool "
        f"named '{function_name}' to answer the user's question. Do not "
        f"respond with plain text."
    )


def _tool_choice_shape(tool_choice) -> str:
    if tool_choice is None or tool_choice == "auto":
        return "auto"
    if tool_choice == "none":
        return "none"
    if tool_choice == "required":
        return "required"
    if isinstance(tool_choice, dict):
        return "named"
    return "auto"


def enforce_tool_choice_preflight(request) -> None:
    """Validate + normalize tool_choice before any downstream use.

    Mutates request.tools ("none" strips, named filters) and raises
    HTTPException(400) for malformed/unsatisfiable choices. "auto",
    unset, and "required" (validated separately below) pass through.
    """
    from fastapi import HTTPException

    tc = getattr(request, "tool_choice", None)
    shape = _tool_choice_shape(tc)
    if shape == "auto":
        return
    if shape == "none":
        # "none" = the model must never see tools. Strip unconditionally;
        # a request without tools is a clean no-op (#445 acceptance).
        request.tools = None
        return
    if shape == "required":
        if not getattr(request, "tools", None):
            raise HTTPException(
                400,
                detail=(
                    "tool_choice='required' requires a non-empty 'tools' array: "
                    "a guaranteed tool call is unsatisfiable without tools."
                ),
            )
        return
    # shape == "named"
    fn = tc.get("function") if isinstance(tc, dict) else None
    name = (fn or {}).get("name") if isinstance(fn, dict) else None
    if not name:
        raise HTTPException(
            400,
            detail=(
                "tool_choice with type='function' requires a "
                "'function.name' field (OpenAI spec)."
            ),
        )
    tools = getattr(request, "tools", None)
    if not tools:
        raise HTTPException(
            400,
            detail=(
                f"tool_choice function '{name}' is not present in the "
                "'tools' array: the request carries no tools."
            ),
        )
    names = []
    for t in tools:
        n = _tool_call_name(t)
        names.append(n if isinstance(n, str) else None)
    if name in names:
        kept = [t for t, n in zip(tools, names) if n == name]
        # Normalize to plain dicts (OpenAI wire shape) so downstream
        # consumers see the same shape whether the client sent dicts or
        # the request model coerced entries to pydantic.
        request.tools = [
            t if isinstance(t, dict) else t.model_dump(exclude_none=True) for t in kept
        ]
        return
    detail = f"tool_choice function '{name}' is not present in the 'tools' array."
    lowered = name.lower()
    case_match = next(
        (n for n in names if isinstance(n, str) and n.lower() == lowered), None
    )
    if case_match is not None:
        detail += f" (did you mean '{case_match}'? tool_choice is case-sensitive)"
    raise HTTPException(400, detail=detail)


def inject_forced_tool_choice_suffix(request, messages):
    """Append the tool-choice system suffix for tool-bearing requests.

    Gated on a configured tool_call_parser (the suffix is a prompt-level
    lever only meaningful when the parser lane can lift the call back
    out). "required" and named get the strict variant; auto/unset get
    the loose variant (#468).
    """
    from ..config import get_config

    tools = getattr(request, "tools", None)
    if not tools or getattr(request, "code_mode", False):
        return messages
    cfg = get_config()
    if not getattr(cfg, "tool_call_parser", None):
        return messages
    tc = getattr(request, "tool_choice", None)
    shape = _tool_choice_shape(tc)
    if shape == "none":
        return messages
    if shape == "required":
        suffix = _TOOL_CHOICE_REQUIRED_SUFFIX
    elif shape == "named":
        suffix = _tool_choice_named_suffix(tc["function"]["name"])
    else:
        suffix = _TOOL_CHOICE_AUTO_SUFFIX
    injected = {"role": "system", "content": suffix}
    out = list(messages)
    insert_at = 0
    for m in out:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        if role == "system":
            insert_at += 1
        else:
            break
    out.insert(insert_at, injected)
    logger.info(
        "tool_choice enforcement: injected %s suffix (%d system messages)",
        shape,
        insert_at + 1,
    )
    return out


def enforce_forced_tool_choice_postparse(request, gen, tool_calls):
    """Post-parse gate for forced tool_choice (#468/#571).

    Returns the tool_calls list to forward (synthesizing when the
    parser lane produced nothing and the target is unambiguous), or
    raises HTTPException(422) on contract violations.
    """
    from fastapi import HTTPException

    tc = getattr(request, "tool_choice", None)
    shape = _tool_choice_shape(tc)
    if shape in ("auto", "none"):
        return tool_calls
    calls = list(tool_calls) if tool_calls else []
    names = []
    for c in calls:
        n = _tool_call_name(c)
        names.append(n if isinstance(n, str) else None)
    if shape == "required":
        if calls:
            return calls
        tools = getattr(request, "tools", None) or []
        if len(tools) == 1:
            only = _tool_call_name(tools[0])
            if only:
                logger.info(
                    "tool_choice='required': synthesizing call to sole tool %r",
                    only,
                )
                return [_synthesize_forced_tool_call(only)]
        raise HTTPException(
            422,
            detail=(
                "tool_choice='required' requires the model to produce a "
                "tool call, but the response contained none."
            ),
        )
    # shape == "named"
    target = tc["function"]["name"]
    if calls:
        offending = [n for n in names if n != target]
        if offending:
            raise HTTPException(
                422,
                detail=(
                    f"tool_choice function '{target}' does not permit the "
                    f"model's call(s) to {offending[0]!r}."
                ),
            )
        return calls
    # Parser lane produced nothing — synthesize ONLY a submitted tool
    # (#675 defense-in-depth: never fabricate a ghost target).
    tools = getattr(request, "tools", None) or []
    submitted = [_tool_call_name(t) for t in tools]
    if target in submitted:
        logger.info("tool_choice named %r: parser empty, synthesizing call", target)
        return [_synthesize_forced_tool_call(target)]
    raise HTTPException(
        422,
        detail=(
            f"tool_choice function '{target}' is not present in the " "'tools' array."
        ),
    )


def required_tool_choice_stream_reject(request, engine) -> bool:
    """True when a streaming ``required`` request must be rejected 422.

    The stream can honor ``required`` only through the parser lane, the
    channel-routed (harmony/gemma4) lane, or a cloud backend. Placement
    is BELOW the cloud routing decision (#518 round-8): callers must
    consult the cloud router first.
    """
    from ..config import get_config

    if _tool_choice_shape(getattr(request, "tool_choice", None)) != "required":
        return False
    cfg = get_config()
    if getattr(cfg, "tool_call_parser", None):
        return False
    if _engine_supports_channel_routed_tool_calls(engine):
        return False
    logger.warning(
        "tool_choice='required' with stream=true: no tool-call parser and "
        "no channel-routed tool lane — rejecting (OpenAI guarantees a "
        "tool_call for 'required')."
    )
    return True


def cloud_routed_required_stream(request, engine):
    """Return a cloud SSE generator when the router claims the request.

    Consults cfg.cloud_router BEFORE the local streaming-required gate
    (#518 round-8): cloud backends can honor 'required' with streaming
    via decoder-side constraints. Returns None when no cloud route.
    """
    from ..config import get_config

    if _tool_choice_shape(getattr(request, "tool_choice", None)) != "required":
        return None
    cloud = getattr(get_config(), "cloud_router", None)
    if cloud is None:
        return None
    estimate = 0
    try:
        est = engine.estimate_new_tokens(getattr(request, "messages", None))
        estimate = est[0] if isinstance(est, tuple) else est
    except Exception:
        logger.debug("cloud route estimate failed", exc_info=True)
        estimate = 0
    try:
        if not cloud.should_route_to_cloud(estimate):
            return None
    except Exception:
        logger.exception("cloud_router.should_route_to_cloud failed")
        return None
    logger.info(
        "tool_choice='required' stream: routing to cloud backend (est=%s)",
        estimate,
    )

    async def _cloud_stream():
        async for chunk in cloud.stream_completion(request.model_dump(), estimate):
            yield chunk

    return _cloud_stream


def _normalize_tc_wire_shape(tc):
    """Normalize a tool call to the OpenAI wire shape.

    Engine structured passthrough emits flat dicts ({"name", "arguments"});
    the response AssistantMessage model requires id + function wrapper.
    """
    if not isinstance(tc, dict):
        if hasattr(tc, "model_dump"):
            tc = tc.model_dump()
        else:
            return tc
    if "function" in tc:
        return tc
    name = tc.get("name")
    if name is None:
        return tc
    return {
        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": tc.get("arguments", "{}")},
    }
