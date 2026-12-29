# SPDX-License-Identifier: Apache-2.0
"""Streaming chat helpers extracted from chat.py."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from ...exceptions import (
    AdapterPathError,
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
)
from ...middleware.tenant import tenant_isolation_enabled
from ...server_metrics import record_llm_disconnect_cancel, record_llm_metrics
from ...service.trajectory_pressure import (
    record_trajectory_turn as _record_trajectory_turn,
)
from ...sessions import record_chat_session
from .._concurrency import concurrency_guarded
from .._disconnect_guard import handle_disconnect
from .._guards import (
    _build_insufficient_memory_detail,
    check_chat_capability,
    check_multimodal_content,
    check_tool_choice_support,
)
from ..adapters.base import StreamChunk
from ..context_scaling import (
    compute_scale_factor,
    get_context_scaling_settings,
    is_claude_code_request,
)
from ..openai_models import ChatCompletionRequest
from ..thinking import ThinkingParser
from ._common import (
    _adapter,
    _build_sampling_params,
    _detect_prefix_cache_boundary,
    _inject_web_search,
    _messages_for_engine,
    _release_engine,
    _resolve_engine,
    _resolve_engine_with_identity,
    _select_adapter_path,
    logger,
)
from .grammar import _compile_grammar_for_request


def _resolve_streaming_tool_parser(engine: Any, model_name: str) -> Any:
    # #385 增量 tool_call_delta 流式: 为流式路径解析工具解析器。
    # 复用 routes_internal.models.effective_parsers_for 的分层解析
    # (registry live state -> ServerConfig -> alias-profile)，无配置时
    # 回退 "auto" 自动探测。仅在 request.tools 存在时调用，不影响普通流。
    try:
        from ...config import get_config
        from ...model_aliases import resolve_profile
        from ...routes_internal.models import effective_parsers_for
        from ...tool_parsers import ToolParserManager

        cfg = get_config()
        profile = resolve_profile(model_name)
        profile_tool = profile.tool_call_parser if profile else None
        tool_name, _ = effective_parsers_for(model_name, profile_tool, None)
        if not tool_name:
            tool_name = "auto"
        tokenizer = getattr(engine, "_tokenizer", None)
        parser_cls = ToolParserManager.get_tool_parser(tool_name)
        logger.debug(
            "streaming tool parser resolved: parser=%s model=%s", tool_name, model_name
        )
        return parser_cls(tokenizer)
    except Exception as e:
        # #1694: returning None here silently disables tool-call parsing for
        # the whole request — tool markup then leaks to the client as plain
        # content (the "tool calls degrade to plain text" signature). Fail
        # visibly: warn with model context and fall back to the
        # auto-detecting parser instead of no parser.
        logger.warning(
            "streaming tool parser resolve failed for model=%s (%s: %s) — "
            "falling back to auto parser (#1694)",
            model_name,
            type(e).__name__,
            e,
        )
        try:
            from ...tool_parsers import ToolParserManager

            tokenizer = getattr(engine, "_tokenizer", None)
            fallback = ToolParserManager.get_tool_parser("auto")
            return fallback(tokenizer)
        except Exception as e2:
            logger.warning(
                "auto tool parser fallback failed for model=%s (%s: %s) — "
                "tool calls will surface as plain text for this request",
                model_name,
                type(e2).__name__,
                e2,
            )
            return None


# Channel-based reasoning parsers route their reasoning trace via channel
# tokens (not  tags). Their extract_reasoning_streaming correctly
# separates reasoning from content; the tag-based ThinkingParser does NOT
# (it passes channel markers through as content — issue #444). These are
# the parsers that MUST use the named streaming method; qwen3/deepseek are
# tag-based and already handled by ThinkingParser, so they stay on it.
_CHANNEL_REASONING_PARSERS = frozenset({"harmony", "gpt_oss", "gemma4"})


def _resolve_streaming_reasoning_parser(model_name: str) -> Any:
    # #444 流式 reasoning_parser: 解析 model_settings.reasoning_parser。
    # 仅对 channel-based 解析器 (harmony/gpt_oss/gemma4) 返回实例，其余
    # 返回 None (继续走 ThinkingParser 标签路径)。复用 effective_parsers_for
    # 分层解析 + detect_model_config 回退 (同 _apply_reasoning_parser 非流式)。
    try:
        parser_name = None
        try:
            from ...model_aliases import resolve_profile
            from ...routes_internal.models import effective_parsers_for

            profile = resolve_profile(model_name)
            profile_reasoning = profile.reasoning_parser if profile else None
            _, parser_name = effective_parsers_for(model_name, None, profile_reasoning)
        except Exception:
            parser_name = None
        if not parser_name:
            from ...model_auto_config import detect_model_config

            auto = detect_model_config(model_name)
            if auto is not None:
                parser_name = auto.reasoning_parser
        if not parser_name or parser_name not in _CHANNEL_REASONING_PARSERS:
            return None
        from ...reasoning import get_parser

        parser_cls = get_parser(parser_name)
        parser = parser_cls(tokenizer=None)
        parser.reset_state()
        logger.info(
            "streaming reasoning parser resolved: parser=%s model=%s",
            parser_name,
            model_name,
        )
        return parser
    except Exception as e:
        logger.debug("streaming reasoning parser resolve failed: %s", e)
        return None


def _sse_error_frame(message: str, status: int, err_type: str | None = None) -> str:
    # Audit 1019 L8: the error arms used to hand-format JSON with f-strings
    # and ``str(exc)!r``. A message containing a quote, backslash or newline
    # produced an unparseable SSE frame, and the "per-batch cap" arm actually
    # raised NameError because ``json`` was only imported in a sibling arm.
    detail: dict[str, Any] = {"message": message, "status": status}
    if err_type:
        detail["type"] = err_type
    return f"data: {json.dumps({'error': detail})}\n\n"


def _split_reasoning_tokens(
    completion_tokens: int, reasoning_chars: int, content_chars: int
) -> int | None:
    # RFC-012 stage 1a (#1915): estimate the reasoning share of
    # completion_tokens from the streamed character counts. R + O always
    # equals completion_tokens (O = completion - R), so the split can never
    # double count; the estimate quality depends on the char ratio and is
    # flagged reasoning_tokens_estimated=True upstream. 0 when the model
    # emitted no reasoning at all (exact), None when there were no
    # completion tokens to split.
    if completion_tokens <= 0:
        return None
    if reasoning_chars <= 0:
        return 0
    total_chars = reasoning_chars + content_chars
    if total_chars <= 0:
        return completion_tokens
    share = int(round(completion_tokens * reasoning_chars / total_chars))
    return min(max(share, 0), completion_tokens)


_SSE_DONE = "data: [DONE]\n\n"


async def _context_preflight(
    request: ChatCompletionRequest,
    engine: Any,
    model_name: str,
    *,
    max_tokens: int | None = None,
) -> tuple[list, int]:
    # Builds the engine-facing messages (web-search injection + ui-tars lane
    # sysprompt) and enforces the two context limits:
    #   * MLX-2 85% heuristic (only when max_context_window is configured)
    #   * #998 hard max_position_embeddings preflight
    # Raising here must happen BEFORE StreamingResponse is constructed, or
    # the client sees HTTP 200 + an SSE error frame (audit M21).
    await _inject_web_search(request)

    messages = _messages_for_engine(request.messages, getattr(engine, "is_mllm", False))
    from ...tool_parsers.ui_tars_tool_parser import inject_ui_tars_sysprompt_for_lane

    messages = inject_ui_tars_sysprompt_for_lane(
        messages,
        model_name=request.model,
        tool_choice=getattr(request, "tool_choice", None),
        tools=getattr(request, "tools", None),
    )
    # M10 code-mode tool interface: stub module + return-shape hints
    # (arXiv 2611.19123); model replies with a code block for the
    # caller's harness to execute.
    if getattr(request, "code_mode", False):
        from ..code_mode import inject_code_mode_messages

        messages = inject_code_mode_messages(messages, request.tools)

    prompt_token_estimate = 0
    from ...service.helpers import compute_prompt_tokens_for_messages

    prompt_token_estimate = compute_prompt_tokens_for_messages(
        engine, messages, tools=request.tools
    )
    from ...server import get_max_context_window

    _ctx_win = get_max_context_window(model_name)
    if _ctx_win and _ctx_win > 0 and prompt_token_estimate > 0:
        if prompt_token_estimate > _ctx_win * 0.85:
            logger.warning(
                "Prompt pre-check: prompt_tokens=%d > 85%% of context_window=%d, rejecting",
                prompt_token_estimate,
                _ctx_win,
            )
            # Audit M21: this used to raise ModelTooLargeError(message),
            # whose signature requires (model_id, model_size, ceiling) —
            # the call raised TypeError instead, which the generator's
            # generic handler turned into an opaque SSE 500. Oversized
            # prompts are invalid requests, so raise the same 400 as
            # enforce_context_length below.
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            f"Prompt ({prompt_token_estimate} tokens) exceeds "
                            f"85% of context window ({_ctx_win} tokens). "
                            "Reduce conversation length or use /compact."
                        ),
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                        "param": "messages",
                    }
                },
            )

    # #998: hard context-length preflight against the model's real
    # max_position_embeddings (the 85% heuristic above only fires when
    # the server config sets max_context_window — unset in standalone).
    # Raises 400 context_length_exceeded BEFORE prefill, instead of the
    # ~168s hang + empty 500 that over-context prompts produced.
    if prompt_token_estimate > 0:
        from ...service.helpers import enforce_context_length

        enforce_context_length(engine, prompt_token_estimate, max_tokens=max_tokens)

    return messages, prompt_token_estimate


def _reasoning_token_count(reasoning_text: str, encoder: Any, engine: Any) -> int:
    # #1915 RFC-012 stage 1a: exact reasoning-token split for the final
    # usage chunk. 0 when there is no reasoning text or no tokenizer — an
    # uncountable split must not silently read as zero reasoning; the
    # completion_tokens_details field stays absent in that case.
    if not reasoning_text:
        return 0
    tok = getattr(engine, "_tokenizer", None) or getattr(engine, "tokenizer", None)
    if tok is None:
        logger.debug("reasoning token count unavailable: no tokenizer on engine")
        return 0
    try:
        return len(tok.encode(reasoning_text))
    except Exception:
        logger.debug("reasoning token count failed", exc_info=True)
        return 0


def _context_budget_headers(engine: Any, prompt_tokens: int) -> dict[str, str]:
    # #1445: the X-Context-Budget header used to re-count the request's raw
    # model_dump() messages, which leave tool_calls[].function.arguments as
    # the JSON string the client sent. The Qwen chat template renders them
    # with `|items` -> TypeError -> the count collapsed to 0, so every
    # tool-history request (i.e. every Claude Code turn past the first
    # tool call) advertised used=0 and the context preflight was disabled.
    # Deriving the header from the preflight's estimate means there is one
    # count, over the normalized messages _messages_for_engine produced.
    from ...service.helpers import build_context_budget_headers, get_model_max_context

    context_window = get_model_max_context(engine)
    if context_window <= 0:
        return {}
    return build_context_budget_headers(
        prompt_tokens=prompt_tokens,
        context_window=context_window,
    )


async def _stream_chat_generator(
    request: ChatCompletionRequest,
    engine: Any,
    model_name: str,
    adapter_path: str | None,
    *,
    principal: str | None = None,
    profile_overrides: dict | None = None,
    headers: dict | None = None,
    resume_prompt_cache: list | None = None,
    resume_cached_tokens: int = 0,
    request_id: str | None = None,
    preflight: tuple[list, int] | None = None,
    tenant_id: str | None = None,
    execution_identity: dict | None = None,
) -> AsyncIterator[str]:
    """Generate SSE events for a streaming chat completion.

    Engine must be resolved BEFORE calling this generator (by _stream_chat)
    so that ModelNotFoundError / ModelLoadingError become proper HTTP
    status codes instead of unhandled ASGI 500s.
    """
    _start = time.perf_counter()

    async def _release() -> None:
        await _release_engine(model_name, adapter_path=adapter_path)

    sampling = _build_sampling_params(request, profile_overrides=profile_overrides)
    # Context scaling: cap max_tokens to model context window
    from ..utils import cap_max_tokens_to_context

    # Audit M21: the context preflight normally runs in _stream_chat BEFORE
    # the StreamingResponse is built, so a too-long prompt becomes a real
    # 4xx instead of a 200 whose body carries an SSE error frame. Only the
    # resume-producer path (which calls this generator directly) still
    # computes it here — and any failure there must release the engine ref.
    if preflight is None:
        try:
            messages, prompt_token_estimate = await _context_preflight(
                request, engine, model_name, max_tokens=sampling.max_tokens
            )
        except Exception:
            await _release()
            raise
    else:
        messages, prompt_token_estimate = preflight

    sampling.max_tokens = cap_max_tokens_to_context(
        sampling.max_tokens, model_name, prompt_token_estimate=prompt_token_estimate
    )
    request_id = request_id or f"chatcmpl-{uuid.uuid4().hex[:12]}"
    from ...admin.cache_namespaces import REGISTRY

    cache_namespace = REGISTRY.resolve(principal)

    # SSE keepalive: prevent client/proxy timeout during long inference
    from ...server import get_settings
    from ..streaming import StreamingJSONEncoder

    _keepalive_interval = getattr(get_settings(), "sse_keepalive_seconds", 20.0) or 0.0
    _is_cc = headers and is_claude_code_request(headers)
    if _is_cc and _keepalive_interval > 5.0:
        _keepalive_interval = 5.0
    keepalive = None
    if _keepalive_interval > 0:
        from ..utils import SSEKeepalive

        keepalive = SSEKeepalive(interval_seconds=_keepalive_interval)
        keepalive.reset()

    # Context scaling for Claude Code streaming
    _ctx_scale_factor: float | None = None
    if headers and is_claude_code_request(headers):
        from ...service.helpers import get_model_max_context

        _enabled, _target = get_context_scaling_settings(
            getattr(get_settings(), "global_settings", {})
        )
        if _enabled:
            _model_ctx = get_model_max_context(engine)
            _ctx_scale_factor = compute_scale_factor(_model_ctx, _target)
            if _ctx_scale_factor is not None:
                logger.info(
                    "Stream context scaling: model_ctx=%d target=%d factor=%.4f",
                    _model_ctx,
                    _target,
                    _ctx_scale_factor,
                )

    encoder = StreamingJSONEncoder(
        response_id=request_id,
        model=request.model,
        object_type="chat.completion.chunk",
    )

    try:
        # Claude Code: emit connected comment at stream start
        if _is_cc:
            yield ": connected\n\n"

        # First chunk with role
        first_chunk = StreamChunk(
            text="",
            is_first=True,
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=0,
        )
        yield _adapter.format_stream_chunk(first_chunk, request, encoder=encoder)

        accumulated = ""
        finish_reason = None
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        # #1915 RFC-012 stage 1a: reasoning text actually emitted through
        # the reasoning channel (channel-parser deltas + ThinkingParser
        # deltas + finish() tail). Tokenized once at the final chunk for
        # completion_tokens_details.reasoning_tokens — a split of
        # completion_tokens, never an addition.
        _reasoning_emitted = ""
        # RFC-012 stage 1a (#1915): KV prefix provenance label from the
        # scheduler; "" = cold start or unknown.
        cache_source = ""
        cached_prefix_tokens = 0
        # Streaming thinking parser: splits <think...</think > blocks into
        # reasoning_content vs content so OpenAI clients can tell thinking
        # from the real answer (issue #21). No-op for tag-free text.
        # recovery_as_content=False (#1423): this route streams thinking
        # deltas live as reasoning_content, so the finish() recovery
        # re-emission of accumulated thinking as content would put the
        # identical text in both channels. Suppressed here; a truncated
        # thinking stream ends with empty content by design.
        parser = ThinkingParser(recovery_as_content=False)
        # #444 流式 channel-based reasoning parser: harmony/gpt_oss/gemma4
        # 用 channel token 路由推理，ThinkingParser 会把 channel 标记当
        # content 泄漏。检测到 channel 解析器时，delta 先过其
        # extract_reasoning_streaming 拆 reasoning/content，再走 ThinkingParser
        # 兜底标签。无 channel 解析器时 reasoning_parser=None，路径不变。
        reasoning_parser = _resolve_streaming_reasoning_parser(model_name)
        reasoning_prev_text = ""

        # #385 增量 tool_call_delta 流式: 仅当 request.tools 存在时启用工具解析器。
        # 无 tools 时 tool_parser=None，路径与改造前逐字节一致 (向后兼容)。
        tool_parser = None
        if request.tools:
            tool_parser = _resolve_streaming_tool_parser(engine, model_name)
        tool_text_accumulated = ""
        tool_calls_streamed = 0
        tool_calls_in_stream = False
        _stream_ttft: float | None = None
        _stream_tps: float | None = None
        _stream_model_load: float | None = None
        # #1890: KV quantization bits captured from the engine output funnel
        # (RequestOutput field) and stamped onto the final stream chunk.
        _stream_kv_bits: float | None = None

        ct_kwargs_stream = dict(getattr(request, "chat_template_kwargs", {}) or {})
        # AtomCode 专题优化: enable_thinking 默认禁思考收敛单点 (流式路径, 2026-07-19)
        from ..utils import (
            client_thinking_from_request,
            resolve_enable_thinking_default,
        )

        resolve_enable_thinking_default(
            ct_kwargs_stream, client_thinking=client_thinking_from_request(request)
        )
        compiled_grammar = _compile_grammar_for_request(engine, request)
        if compiled_grammar is None:
            from .tool_grammar import compile_tool_grammar

            compiled_grammar = compile_tool_grammar(engine, request)
        _engine_agen = engine.stream_chat(
            messages=messages,
            max_tokens=sampling.max_tokens,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            min_p=sampling.min_p,
            repetition_penalty=getattr(sampling, "repetition_penalty", 1.0),
            presence_penalty=sampling.presence_penalty,
            # M10 code-mode: tools are presented as the stub module in the
            # system message; passing them to the engine too would let the
            # template advertise the native tool-call channel and the model
            # would answer with tool_calls instead of the code block.
            tools=None if getattr(request, "code_mode", False) else request.tools,
            stop=sampling.stop,
            chat_template_kwargs=ct_kwargs_stream if ct_kwargs_stream else None,
            prefix_cache_boundary=(
                getattr(request, "prefix_cache_boundary", None)
                or _detect_prefix_cache_boundary(request.messages)
            ),
            compiled_grammar=compiled_grammar,
            resume_prompt_cache=resume_prompt_cache,
            resume_cached_tokens=resume_cached_tokens,
            # LSA decode-time repair quota (#1707): None = pure static tier.
            lsa_repair_pages=getattr(request, "lsa_repair_pages", None),
            # M9 (#1645): propagate the API request id into the scheduler
            # so admin surfaces (KV segment drop, and any request-scoped
            # abort/mutation route) can address the request by the id the
            # client already sees in stream chunks. Without this the
            # scheduler keys the request by an internal uuid4 that no
            # external caller can know.
            request_id=request_id,
            # #1756: honor logprobs/top_logprobs on streaming chat; each
            # content delta below attaches converted TokenLogProb entries.
            logprobs=bool(getattr(sampling, "logprobs", False)),
            top_logprobs=getattr(sampling, "top_logprobs", None),
            prefix_id=request.prefix_id,
            cache_namespace=cache_namespace,
            # #2000: tenant namespace for the radix prefix cache; None keeps
            # the legacy globally-shared cache behavior.
            tenant_id=tenant_id if tenant_isolation_enabled() else None,
            prefix_tokens=request.prefix_tokens,
            **({"kv_branch": request.kv_branch} if request.kv_branch else {}),
        )
        # Prefill-phase keepalive: engine yields nothing before first token,
        # so long prefills left the stream silent past client idle timeouts.
        from ..utils import KEEPALIVE_PING

        if _keepalive_interval > 0:
            from ..utils import stream_with_keepalive

            _engine_agen = stream_with_keepalive(_engine_agen, _keepalive_interval)
        async for gen in _engine_agen:
            if gen is KEEPALIVE_PING:
                # #1293/#1295: heartbeat as a legal empty-delta OpenAI chunk
                # (a data line), NOT an SSE comment — comment lines are
                # dropped by common proxies (fusion-gateway parseSSEStream),
                # which kept pings from reaching proxied Claude Code clients.
                yield _adapter.format_stream_chunk(
                    StreamChunk(text="", is_first=False, is_last=False),
                    request,
                    encoder=encoder,
                )
                continue
            if getattr(gen, "time_to_first_token", None) is not None:
                _stream_ttft = gen.time_to_first_token
            if getattr(gen, "generation_tokens_per_second", None) is not None:
                _stream_tps = gen.generation_tokens_per_second
            # G-6 (#0912 audit): capture model_load_duration from the engine
            # (BatchedEngine/VLMBatchedEngine stamp it on every GenerationOutput)
            # so the final stream chunk's Usage is not null.
            if getattr(gen, "model_load_duration", None) is not None:
                _stream_model_load = gen.model_load_duration
            cached_prefix_tokens = (
                getattr(gen, "cached_prefix_tokens", 0) or cached_prefix_tokens
            )
            # #1890: capture the TurboQuant KV conversion signal when the
            # funnel sets it on the RequestOutput.
            if getattr(gen, "kv_cache_quantized_bits", None) is not None:
                _stream_kv_bits = gen.kv_cache_quantized_bits
            if gen.new_text:
                if keepalive:
                    keepalive.reset()
                accumulated += gen.new_text
                # #1756: convert this step's raw logprob vectors into OpenAI
                # TokenLogProb entries once per delta; the StreamChunk sites
                # below attach them and the adapter gates on request.logprobs.
                _step_lps = None
                if (
                    getattr(request, "logprobs", None)
                    and getattr(gen, "logprobs", None) is not None
                ):
                    _lp_tok = getattr(engine, "_tokenizer", None) or getattr(
                        engine, "tokenizer", None
                    )
                    if _lp_tok is not None:
                        from ...service.helpers import (
                            _extract_streaming_token_logprobs,
                        )
                        from ..models import ChoiceLogProbs

                        _step_lps = ChoiceLogProbs(
                            content=_extract_streaming_token_logprobs(
                                gen,
                                _lp_tok,
                                int(getattr(request, "top_logprobs", None) or 0),
                            )
                        )

                # #444 channel-based reasoning parser 先于 ThinkingParser 拆分:
                # harmony/gpt_oss/gemma4 的 channel 标记若直接进 ThinkingParser
                # 会被当 content 泄漏。reasoning_parser 存在时，先抽 reasoning，
                # 剩余 content 再走标签兜底。无 reasoning_parser 时 passthrough。
                reasoning_delta_pre = ""
                content_for_downstream = gen.new_text
                if reasoning_parser is not None:
                    try:
                        dmsg = reasoning_parser.extract_reasoning_streaming(
                            reasoning_prev_text,
                            reasoning_prev_text + gen.new_text,
                            gen.new_text,
                        )
                    except Exception as e:
                        logger.debug("streaming reasoning parse failed: %s", e)
                        dmsg = None
                    reasoning_prev_text += gen.new_text
                    if dmsg is not None:
                        reasoning_delta_pre = dmsg.reasoning or ""
                        content_for_downstream = dmsg.content or ""
                    else:
                        content_for_downstream = ""
                if reasoning_delta_pre:
                    _reasoning_emitted += reasoning_delta_pre
                    rchunk_pre = StreamChunk(
                        text="",
                        reasoning_content=reasoning_delta_pre,
                        prompt_tokens=gen.prompt_tokens,
                        completion_tokens=gen.completion_tokens,
                        cached_tokens=gen.cached_tokens,
                        logprobs=_step_lps,
                    )
                    yield _adapter.format_stream_chunk(
                        rchunk_pre, request, encoder=encoder
                    )

                # #385 增量 tool_call_delta: 当启用工具解析器时，由解析器决定
                # 本段 delta 是普通 content、还是已闭合的 tool_call、或需抑制
                # (工具标记未闭合)。解析器返回 {"tool_calls": [...]} 时按 index
                # 去重，仅发射新增调用；返回 None 抑制整段 (处于标记内部)；
                # 否则取 result["content"] 经 ThinkingParser 拆分后发射。
                if tool_parser is not None:
                    if not content_for_downstream:
                        # channel reasoning parser 抑制了本段 content (纯推理)
                        prompt_tokens = gen.prompt_tokens or prompt_tokens
                        completion_tokens = gen.completion_tokens or completion_tokens
                        cached_tokens = gen.cached_tokens or cached_tokens
                        # RFC-012 stage 1a (#1915): keep the newest cache provenance label.
                        cache_source = getattr(gen, "cache_source", "") or cache_source
                    else:
                        prev_tool_text = tool_text_accumulated
                        tool_text_accumulated += content_for_downstream
                        try:
                            tresult = tool_parser.extract_tool_calls_streaming(
                                prev_tool_text,
                                tool_text_accumulated,
                                content_for_downstream,
                            )
                        except Exception as e:
                            logger.debug("streaming tool parse failed: %s", e)
                            tresult = {"content": content_for_downstream}

                        if tresult is None:
                            # 工具标记未闭合，抑制 content，仅更新计数
                            prompt_tokens = gen.prompt_tokens or prompt_tokens
                            completion_tokens = (
                                gen.completion_tokens or completion_tokens
                            )
                            cached_tokens = gen.cached_tokens or cached_tokens
                            # RFC-012 stage 1a (#1915): keep the newest cache provenance label.
                            cache_source = (
                                getattr(gen, "cache_source", "") or cache_source
                            )
                        else:
                            new_calls = tresult.get("tool_calls")
                            if new_calls:
                                for tc in new_calls:
                                    idx = tc.get("index", tool_calls_streamed)
                                    if idx < tool_calls_streamed:
                                        continue  # 已发射，跳过去重
                                    tool_calls_streamed = idx + 1
                                    tool_calls_in_stream = True
                                    tc_chunk = StreamChunk(
                                        tool_call_delta=[tc],
                                        prompt_tokens=gen.prompt_tokens,
                                        completion_tokens=gen.completion_tokens,
                                        cached_tokens=gen.cached_tokens,
                                        logprobs=_step_lps,
                                    )
                                    yield _adapter.format_stream_chunk(
                                        tc_chunk, request, encoder=encoder
                                    )
                            # 解析器过滤后的 content (已剥离工具标记)，经 ThinkingParser
                            content_piece = tresult.get("content", "")
                            if content_piece:
                                thinking_delta, content_delta = parser.feed(
                                    content_piece
                                )
                                if content_delta:
                                    chunk = StreamChunk(
                                        text=content_delta,
                                        prompt_tokens=gen.prompt_tokens,
                                        completion_tokens=gen.completion_tokens,
                                        cached_tokens=gen.cached_tokens,
                                        logprobs=_step_lps,
                                    )
                                    yield _adapter.format_stream_chunk(
                                        chunk, request, encoder=encoder
                                    )
                                if thinking_delta:
                                    _reasoning_emitted += thinking_delta
                                    rchunk = StreamChunk(
                                        text="",
                                        reasoning_content=thinking_delta,
                                        prompt_tokens=gen.prompt_tokens,
                                        completion_tokens=gen.completion_tokens,
                                        cached_tokens=gen.cached_tokens,
                                        logprobs=_step_lps,
                                    )
                                    yield _adapter.format_stream_chunk(
                                        rchunk, request, encoder=encoder
                                    )
                            prompt_tokens = gen.prompt_tokens or prompt_tokens
                            completion_tokens = (
                                gen.completion_tokens or completion_tokens
                            )
                            cached_tokens = gen.cached_tokens or cached_tokens
                            # RFC-012 stage 1a (#1915): keep the newest cache provenance label.
                            cache_source = (
                                getattr(gen, "cache_source", "") or cache_source
                            )
                else:
                    if not content_for_downstream:
                        # channel reasoning parser 抑制了本段 (纯推理 delta)
                        prompt_tokens = gen.prompt_tokens or prompt_tokens
                        completion_tokens = gen.completion_tokens or completion_tokens
                        cached_tokens = gen.cached_tokens or cached_tokens
                        # RFC-012 stage 1a (#1915): keep the newest cache provenance label.
                        cache_source = getattr(gen, "cache_source", "") or cache_source
                    else:
                        thinking_delta, content_delta = parser.feed(
                            content_for_downstream
                        )
                        if content_delta:
                            chunk = StreamChunk(
                                text=content_delta,
                                prompt_tokens=gen.prompt_tokens,
                                completion_tokens=gen.completion_tokens,
                                cached_tokens=gen.cached_tokens,
                                logprobs=_step_lps,
                            )
                            yield _adapter.format_stream_chunk(
                                chunk, request, encoder=encoder
                            )
                        if thinking_delta:
                            _reasoning_emitted += thinking_delta
                            rchunk = StreamChunk(
                                text="",
                                reasoning_content=thinking_delta,
                                prompt_tokens=gen.prompt_tokens,
                                completion_tokens=gen.completion_tokens,
                                cached_tokens=gen.cached_tokens,
                                logprobs=_step_lps,
                            )
                            yield _adapter.format_stream_chunk(
                                rchunk, request, encoder=encoder
                            )
                        prompt_tokens = gen.prompt_tokens or prompt_tokens
                        completion_tokens = gen.completion_tokens or completion_tokens
                        cached_tokens = gen.cached_tokens or cached_tokens
                        # RFC-012 stage 1a (#1915): keep the newest cache provenance label.
                        cache_source = getattr(gen, "cache_source", "") or cache_source
            else:
                # No new text — maybe emit SSE keepalive ping. Heartbeat is a
                # legal empty-delta chunk (data line), not an SSE comment:
                # comment lines are dropped by common proxies
                # (fusion-gateway parseSSEStream) before reaching the client.
                if keepalive and keepalive.maybe_ping():
                    yield _adapter.format_stream_chunk(
                        StreamChunk(text="", is_first=False, is_last=False),
                        request,
                        encoder=encoder,
                    )

            if gen.finished:
                finish_reason = gen.finish_reason or "stop"
                # #385: 已在流中增量发射 tool_call 时，仅标注 finish_reason，
                # 不再重复全量发射 (避免双份)。未增量发射时保留原 finalize 回退。
                if tool_calls_in_stream:
                    finish_reason = "tool_calls"
                elif gen.tool_calls:
                    finish_reason = "tool_calls"
                    for idx, tc in enumerate(gen.tool_calls):
                        tc_chunk = StreamChunk(
                            tool_call_delta=[
                                {
                                    "index": idx,
                                    "id": tc.get("id", ""),
                                    "type": tc.get("type", "function"),
                                    "function": {
                                        "name": tc.get("function", {}).get("name", ""),
                                        "arguments": tc.get("function", {}).get(
                                            "arguments", "{}"
                                        ),
                                    },
                                }
                            ],
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            cached_tokens=cached_tokens,
                        )
                        yield _adapter.format_stream_chunk(
                            tc_chunk, request, encoder=encoder
                        )

        # Issue #1694: end-of-stream tool parser flush -- a tool call whose
        # end marker closed in the final chunk without a later delta was
        # previously discarded (swallowed silently). Emit any pending calls
        # the parser still holds before finishing the stream.
        if tool_parser is not None and hasattr(tool_parser, "finish"):
            try:
                pending = tool_parser.finish(tool_text_accumulated)
            except Exception as e:
                logger.debug("streaming tool parser finish failed: %s", e)
                pending = None
            if pending:
                for tc in pending.get("tool_calls") or []:
                    idx = tc.get("index", tool_calls_streamed)
                    if idx < tool_calls_streamed:
                        continue
                    tool_calls_streamed = idx + 1
                    tool_calls_in_stream = True
                    tc_chunk = StreamChunk(
                        tool_call_delta=[tc],
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=cached_tokens,
                    )
                    yield _adapter.format_stream_chunk(
                        tc_chunk, request, encoder=encoder
                    )

        # Flush any buffered thinking/content from the parser (partial tags,
        # malformed recovery). See issue #21.
        t_tail, c_tail = parser.finish()
        if c_tail:
            cchunk = StreamChunk(
                text=c_tail,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
            )
            yield _adapter.format_stream_chunk(cchunk, request, encoder=encoder)
        if t_tail:
            _reasoning_emitted += t_tail
            tchunk = StreamChunk(
                text="",
                reasoning_content=t_tail,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
            )
            yield _adapter.format_stream_chunk(tchunk, request, encoder=encoder)

        # MLX-4: compact suggestion hint appended as final content delta
        from ...service.helpers import build_compact_hint, get_model_max_context

        _ctx_window_stream = get_model_max_context(engine)
        _stream_prompt_tok = prompt_tokens
        if _ctx_scale_factor is not None:
            _stream_prompt_tok = int(prompt_tokens * _ctx_scale_factor)
        _compact_hint = build_compact_hint(_stream_prompt_tok, _ctx_window_stream)
        if _compact_hint:
            hint_chunk = StreamChunk(
                text="\n" + _compact_hint,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
            )
            yield _adapter.format_stream_chunk(hint_chunk, request, encoder=encoder)

        # Final chunk with finish_reason
        _final_prompt = prompt_tokens
        _final_cached = cached_tokens
        if _ctx_scale_factor is not None:
            _final_prompt = int(prompt_tokens * _ctx_scale_factor)
            _final_cached = int(cached_tokens * _ctx_scale_factor)
        last_chunk = StreamChunk(
            text="",
            is_last=True,
            finish_reason=finish_reason,
            prompt_tokens=_final_prompt,
            completion_tokens=completion_tokens,
            cached_tokens=_final_cached,
            time_to_first_token=_stream_ttft,
            generation_tokens_per_second=_stream_tps,
            model_load_duration=_stream_model_load,
            kv_cache_quantized_bits=_stream_kv_bits,
            # RFC-012 stage 1a (#1915): exact reasoning split (tokenizer) +
            # KV prefix provenance + generation-loop wall seconds.
            reasoning_tokens=_reasoning_token_count(
                _reasoning_emitted, encoder, engine
            ),
            generation_duration=time.perf_counter() - _start,
            cache_source=cache_source or None,
            prefix_cache_hit=(cached_prefix_tokens > 0 if request.prefix_id else None),
            cached_prefix_tokens=(cached_prefix_tokens if request.prefix_id else None),
            prefix_id=request.prefix_id,
            cache_namespace=cache_namespace,
            # #2018: identity rides the terminal chunk only.
            execution_identity=execution_identity,
        )
        yield _adapter.format_stream_chunk(last_chunk, request, encoder=encoder)
        yield _adapter.format_stream_end(request)

        record_llm_metrics(
            prompt_tokens=prompt_tokens or 0,
            completion_tokens=completion_tokens or 0,
            cached_tokens=cached_tokens or 0,
            generation_duration=time.perf_counter() - _start,
            model_id=model_name,
            ttft_ms=(_stream_ttft * 1000.0) if _stream_ttft else 0.0,
        )
        record_chat_session(
            getattr(request, "session_id", None),
            prompt_tokens=prompt_tokens or 0,
            completion_tokens=completion_tokens or 0,
            cached_tokens=cached_tokens or 0,
            principal=principal,
        )
        # #1999 slice 1: per-session trajectory accounting for agent
        # pressure visibility. Session key falls back to the request
        # principal when the client did not send a session id.
        _record_trajectory_turn(
            session_key=getattr(request, "session_id", None) or principal,
            prompt_tokens=prompt_tokens or 0,
            completion_tokens=completion_tokens or 0,
            tool_turn=bool(tool_calls_in_stream),
        )
        try:
            from ...telemetry import emit
            from ...telemetry.activation_spec import (
                ACTIVATION_FIRST_INFERENCE,
                is_successful_inference,
            )
            from ...telemetry.coherence import is_empty

            _sct = completion_tokens or 0
            _spt = prompt_tokens or 0
            _sgen_dur = time.perf_counter() - _start
            _stps = (_sct / _sgen_dur) if _sgen_dur > 0 else 0.0
            _sua = headers.get("user-agent") if headers else None
            _sttft_ms = (_stream_ttft * 1000.0) if _stream_ttft else 0.0
            emit.request(
                endpoint="/v1/chat/completions",
                model_alias=model_name,
                stream=True,
                tool_call_used=bool(tool_calls_in_stream),
                prompt_tokens=_spt,
                completion_tokens=_sct,
                ttft_ms=_sttft_ms,
                tps=_stps,
                status=200,
                caller_agent=_sua,
                output_degenerate=False,
                completion_empty=is_empty(_sct),
                completion_abnormally_short=False,
            )
            if is_successful_inference(200, _sct):
                emit.activation(
                    activation_kind=ACTIVATION_FIRST_INFERENCE,
                    surface=emit.server_surface(),
                )
        except Exception:
            logger.debug("telemetry streaming request emit failed", exc_info=True)

    except asyncio.CancelledError:
        logger.info("Client disconnected during streaming: %s", request_id)
        record_llm_disconnect_cancel()
        if engine:
            handle_disconnect(request_id, engine)
        raise
    except AdapterPathError as exc:
        yield _sse_error_frame(str(exc), 400)
        yield _SSE_DONE
    except ModelNotFoundError as exc:
        yield _sse_error_frame(str(exc), 404)
        yield _SSE_DONE
    except (ModelLoadingError, ModelBusyError) as exc:
        logger.warning("Stream: model temporarily unavailable: %s", exc)
        yield _sse_error_frame(str(exc), 503, "server_busy")
        yield _SSE_DONE
    except InsufficientMemoryError as exc:
        logger.warning("Stream: insufficient memory: %s", exc)
        err_detail = _build_insufficient_memory_detail(exc)
        yield f"data: {json.dumps({'error': err_detail})}\n\n"
        yield _SSE_DONE
    except ModelTooLargeError as exc:
        yield _sse_error_frame(str(exc), 413, "model_too_large")
        yield _SSE_DONE
    except Exception as exc:
        err_msg = str(exc)
        if "Failed to process image" in err_msg or "Failed to process video" in err_msg:
            yield _sse_error_frame("Invalid media input", 400)
        elif "exceeds the per-batch cap" in err_msg:
            logger.warning(
                "Streaming chat hit per-batch prefill cap for %s: %s",
                request_id,
                err_msg,
            )
            yield _sse_error_frame(err_msg, 400)
        else:
            logger.exception(
                "Streaming chat failed for %s: %s(%s)",
                request_id,
                type(exc).__name__,
                exc,
            )
            yield _sse_error_frame(f"{type(exc).__name__}: {exc}", 500)
        yield _SSE_DONE
    finally:
        await _release()


async def _stream_chat(
    request: ChatCompletionRequest,
    *,
    _skip_cap_check: bool = False,
    principal: str | None = None,
    headers: dict | None = None,
    resume_prompt_cache: list | None = None,
    resume_cached_tokens: int = 0,
    tenant_id: str | None = None,
) -> StreamingResponse:
    """Execute a streaming chat completion.

    Resolves the engine BEFORE creating the StreamingResponse so that
    ModelNotFoundError / ModelLoadingError / etc. are caught by the route
    handler's exception handlers and become proper HTTP 404/503 responses
    instead of unhandled ASGI 500 errors after the stream has started.
    """
    # #1192: FD pressure gate — reject NEW streams at >=90% fd usage.
    # Cheap rejection before engine resolution.
    from ...fd_watchdog import ensure_stream_fd_capacity

    ensure_stream_fd_capacity()
    from ...server import resolve_model_with_profile

    model_name, profile_overrides = resolve_model_with_profile(request.model)
    adapter_path = _select_adapter_path(
        model_name,
        getattr(request, "adapters", None),
        getattr(request, "adapter_id", None),
    )

    # #2018: identity-pinned or adapter-bearing requests resolve through
    # the identity-returning wrapper; mismatches fail closed as 409 BEFORE
    # the StreamingResponse is constructed (after that, errors degrade into
    # SSE frames the client may never parse).
    from ...pool.execution_identity import ExecutionIdentityMismatch
    from .._engine_helpers import expected_from_request

    identity = None
    try:
        expected = expected_from_request(request)
    except ExecutionIdentityMismatch as exc:
        raise HTTPException(status_code=409, detail=exc.http_detail()) from exc
    if expected is not None or adapter_path:
        try:
            engine, identity = await _resolve_engine_with_identity(
                model_name,
                adapter_path=adapter_path,
                expected=expected,
            )
        except ExecutionIdentityMismatch as exc:
            # No release here: get_engine_with_identity owns release
            # semantics. Pre-check mismatches raise before any lease is
            # taken and capture failures release exactly once internally,
            # so releasing again would decrement a concurrent request's
            # lease (review C1).
            raise HTTPException(status_code=409, detail=exc.http_detail()) from exc
    else:
        # Resolve engine first — exceptions propagate to route handler
        engine = await _resolve_engine(model_name, adapter_path=adapter_path)
    if engine is None:
        await _release_engine(model_name, adapter_path=adapter_path)
        # #1087: echo resolved model id (see _run_chat for rationale).
        raise HTTPException(
            404,
            detail={
                "error": {
                    "message": f"Model {model_name} not available",
                    "type": "model_not_found",
                    "param": "model",
                    "code": "model_not_available",
                    "requested_model": request.model,
                    "resolved_model": model_name,
                }
            },
        )

    # #2095/#445/#518: streaming enforcement for tool_choice="required".
    # Cloud routing is consulted FIRST (round-8: cloud backends can honor
    # required via decoder-side constraints); the local 422 fires only
    # when no parser and no channel-routed tool lane exists (round-9/10).
    # Placed BEFORE the stream_chat capability guard: the enforcement
    # decision (including cloud handoff) is about the request contract,
    # not the local engine's streaming surface.
    from ...routes_internal import chat as _chat_shim

    _cloud_stream_gen = _chat_shim.cloud_routed_required_stream(request, engine)
    if _cloud_stream_gen is not None:
        return StreamingResponse(
            _cloud_stream_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    if _chat_shim.required_tool_choice_stream_reject(request, engine):
        await _release_engine(model_name, adapter_path=adapter_path)
        raise HTTPException(
            422,
            detail=(
                "tool_choice='required' with stream=true requires a tool-call "
                "parser or a channel-routed tool lane to emit the guaranteed "
                "tool_call; neither is configured for this model."
            ),
        )

    # #205 Guard: reject engines without stream_chat capability
    if not _skip_cap_check:
        try:
            check_chat_capability(engine, "stream_chat", model_name)
        except HTTPException as exc:
            await _release_engine(model_name, adapter_path=adapter_path)
            # #1087: enrich with resolved_model (see _run_chat).
            if isinstance(exc.detail, str):
                exc.detail = {
                    "error": {
                        "message": exc.detail,
                        "type": "model_capability_mismatch",
                        "param": "model",
                        "requested_model": request.model,
                        "resolved_model": model_name,
                    }
                }
            raise

    # Reject multimodal content on text-only models
    if not _skip_cap_check:
        try:
            check_multimodal_content(engine, request.messages, model_name)
        except HTTPException:
            await _release_engine(model_name, adapter_path=adapter_path)
            raise

    # Reject forced tool_choice on engines that opted out (e.g. DiffusionEngine)
    if not _skip_cap_check:
        try:
            check_tool_choice_support(engine, request, model_name)
        except HTTPException:
            await _release_engine(model_name, adapter_path=adapter_path)
            raise

    # Audit M21: context preflight BEFORE StreamingResponse. Once the
    # generator runs, the 200 + SSE headers are already on the wire, so a
    # prompt rejected inside it cannot become a 4xx — it degrades into an
    # SSE error frame the caller may never parse. Any failure here releases
    # the engine ref (the generator's finally never runs).
    try:
        preflight = await _context_preflight(
            request,
            engine,
            model_name,
            max_tokens=getattr(request, "max_tokens", None),
        )
    except Exception:
        await _release_engine(model_name, adapter_path=adapter_path)
        raise

    # X-Context-Budget response header (#327)
    _stream_headers: dict[str, str] = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        # #1655: streamed responses are never served from the response
        # cache, so they are always fresh — mark MISS explicitly so
        # benchmark harnesses can split cached vs fresh repeats.
        "X-Cache": "MISS",
    }
    _stream_headers.update(_context_budget_headers(engine, preflight[1]))

    # #2018: execution identity as a compact JSON response header so pinning
    # clients can verify provenance without parsing the SSE body.
    if identity is not None:
        _stream_headers["X-Fusion-Execution-Identity"] = json.dumps(
            identity.to_dict(), separators=(",", ":")
        )

    return StreamingResponse(
        concurrency_guarded(
            _stream_chat_generator(
                request,
                engine,
                model_name,
                adapter_path,
                principal=principal,
                profile_overrides=profile_overrides,
                headers=headers,
                resume_prompt_cache=resume_prompt_cache,
                resume_cached_tokens=resume_cached_tokens,
                preflight=preflight,
                tenant_id=tenant_id,
                execution_identity=(
                    identity.to_dict() if identity is not None else None
                ),
            )
        ),
        media_type="text/event-stream",
        headers=_stream_headers,
    )
