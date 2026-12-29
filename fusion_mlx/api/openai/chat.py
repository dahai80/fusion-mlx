# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible chat completion routes and helpers."""

from __future__ import annotations

import copy
import os
import time
import uuid
from typing import Any

from fastapi import Depends, HTTPException, Request

from ...exceptions import (
    AdapterPathError,
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
)
from ...middleware.auth import check_rate_limit, request_principal, verify_api_key
from ...middleware.tenant import tenant_from_request, tenant_isolation_enabled
from ...server_metrics import record_llm_metrics
from ...service.trajectory_pressure import (
    record_trajectory_turn as _record_trajectory_turn,
)
from ...sessions import record_chat_session
from .._concurrency import (
    acquire_request_slot,
    release_request_slot,
)
from .._guards import (
    build_model_error_response,
    check_chat_capability,
    check_llm_executor_healthy,
    check_multimodal_content,
    check_tool_choice_support,
)
from ..context_scaling import (
    compute_scale_factor,
    get_context_scaling_settings,
    is_claude_code_request,
    scale_usage,
)
from ..openai_models import ChatCompletionRequest, ChatCompletionResponse


def _tenant_for_request(http_request: Any) -> str | None:
    # #2000: gateway-stamped tenant namespace, honored only when tenant
    # isolation is enabled (FUSION_TENANT_ISOLATION=true).
    if not tenant_isolation_enabled():
        return None
    return tenant_from_request(http_request)


from ._common import (
    _adapter,
    _build_sampling_params,
    _detect_prefix_cache_boundary,
    _get_settings,
    _inject_web_search,
    _messages_for_engine,
    _release_engine,
    _resolve_engine,
    _resolve_engine_with_identity,
    _select_adapter_path,
    logger,
    router,
)
from .grammar import (
    _compile_grammar_for_request,
    _extract_strict_json_schema,
    _gen_to_internal,
)
from .markitdown import _create_markitdown_chat_completion
from .streaming import _stream_chat

# #1415: degenerate agent turn detection. On long agent contexts (43k+)
# thinking models intermittently announce a tool call in prose ("Batch
# probe: X + Y") and then emit EOS — finish=stop, no tool_calls, no
# parser warnings. The agent client receives the tiny text + end_turn and
# stalls waiting for a manual "continue". Detect that shape here and retry
# once: sampling is stochastic at agent temps, and the prefix cache makes
# the re-prefill nearly free. Env-gated, default on.
_DEGENERATE_AGENT_TEXT_MAX_CHARS = 256


def _log_chat_entry(request: Any, prompt_preview: str) -> None:
    # #1723: temperature=0 is valid (greedy) — never map it to the default
    # via `or`; only an absent/unset value falls back to 0.7 in the log.
    _req_temp = getattr(request, "temperature", None)
    logger.info(
        "OpenAI /chat: model=%s, stream=%s, max_tokens=%s, temp=%s, prompt=%r",
        request.model,
        request.stream,
        getattr(request, "max_tokens", None),
        _req_temp if _req_temp is not None else 0.7,
        prompt_preview,
    )


def _agent_degenerate_retry_enabled() -> bool:
    return os.environ.get("FUSION_MLX_AGENT_DEGENERATE_RETRY", "1").strip() != "0"


def _attach_kv_quant_signal(resp_dict: dict, headers: dict, gen: Any) -> None:
    # #1890: stamp the TurboQuant KV quantization bits onto the response
    # object and header so clients can detect precision-affected requests.
    _bits = getattr(gen, "kv_cache_quantized_bits", None)
    if _bits is None or not isinstance(resp_dict, dict):
        return
    try:
        resp_dict["kv_cache_quantized_bits"] = float(_bits)
    except Exception:
        logger.debug("kv quant signal attach failed", exc_info=True)
        return
    headers["x-fusion-kv-quantized"] = str(_bits)


def _post_think_content(gen: Any) -> str:
    # Mirror _gen_to_internal's thinking extraction so the detection sees
    # the final content, not the raw text with the <think> block embedded.
    _reasoning = getattr(gen, "reasoning_content", None)
    _text = gen.text or ""
    if _reasoning is None and _text:
        from ..thinking import extract_thinking

        _, _content = extract_thinking(_text, gen.finish_reason)
        return _content or ""
    return _text


def _stamp_reasoning_split(resp: Any, internal: Any, engine: Any) -> None:
    # #1915 RFC-012 stage 1a: split reasoning tokens out of completion
    # (never double counted). #1939 reopen: the exact tokenizer count is a
    # split of completion_tokens — bounded to 0..completion_tokens after
    # every mutation, including this post-adapter overwrite.
    _reasoning_text = getattr(internal, "reasoning_content", None) or ""
    _reasoning_tokens = None
    if _reasoning_text:
        _tok = getattr(engine, "_tokenizer", None) or getattr(engine, "tokenizer", None)
        if _tok is not None:
            try:
                _reasoning_tokens = len(_tok.encode(_reasoning_text))
            except Exception:
                logger.debug("reasoning token count failed", exc_info=True)
    if _reasoning_tokens is not None:
        _completion = resp.usage.completion_tokens or 0
        _reasoning_tokens = min(max(_reasoning_tokens, 0), _completion)
        if _reasoning_tokens <= 0:
            return
        from ...api.openai_models import CompletionTokensDetails

        resp.usage.completion_tokens_details = CompletionTokensDetails(
            reasoning_tokens=_reasoning_tokens
        )


def _is_degenerate_agent_turn(request: ChatCompletionRequest, gen: Any) -> bool:
    if not getattr(request, "tools", None):
        return False
    if getattr(gen, "tool_calls", None):
        return False
    if getattr(gen, "finish_reason", None) != "stop":
        return False
    return len(_post_think_content(gen).strip()) < _DEGENERATE_AGENT_TEXT_MAX_CHARS


async def _fan_out_chat_choices(
    request: ChatCompletionRequest,
    *,
    principal: str | None,
    headers: dict | None,
    n: int,
    tenant_id: str | None = None,
) -> ChatCompletionResponse:
    """OpenAI n>1: run n independent samplings, merge into one response.

    Historically `n` was silently dropped (undeclared field) and every
    request returned a single choice — the GRPO rollout path in
    fusion-trainer sampled G=1 while the trainer believed G=G, quietly
    zeroing group-relative advantages. Each child is a full independent
    _run_chat (own slot, own spec/pool handling); usage sums across
    children. Streaming with n>1 is rejected upstream (fail visibly).
    """
    import asyncio
    import json as _json

    from starlette.responses import JSONResponse as _JSONResponse

    def _as_dict(res: Any) -> dict:
        if isinstance(res, _JSONResponse):
            return _json.loads(res.body)
        return res.model_dump() if hasattr(res, "model_dump") else dict(res)

    child = request.model_copy(update={"n": 1})
    results = await asyncio.gather(
        *(
            _run_chat(
                copy.deepcopy(child),
                principal=principal,
                headers=headers,
                tenant_id=tenant_id,
            )
            for _ in range(n)
        )
    )
    dicts = [_as_dict(r) for r in results]
    failed = [d for d in dicts if "error" in d]
    if failed:
        raise HTTPException(
            500,
            {
                "error": {
                    "message": f"n={n} fan-out: {len(failed)}/{n} children failed",
                    "type": "api_error",
                    "code": "chat_generation_failed",
                }
            },
        )
    # #2018: fan-out children must agree on execution identity. Conflicting
    # evidence is never merged; a pinned request with a disagreeing child
    # fails 409.
    child_identities = [d.get("execution_identity") for d in dicts]
    if any(i is not None for i in child_identities):
        if any(i is None for i in child_identities) or any(
            i != child_identities[0] for i in child_identities
        ):
            raise HTTPException(
                409,
                {
                    "error": {
                        "message": (
                            f"n={n} fan-out children report conflicting "
                            "execution identities"
                        ),
                        "type": "execution_identity_mismatch",
                        "code": "execution_identity_mismatch",
                    }
                },
            )
    merged = dicts[0]
    all_choices = []
    for child_res in dicts:
        for choice in child_res.get("choices", []):
            choice["index"] = len(all_choices)
            all_choices.append(choice)
    merged["choices"] = all_choices
    if len(dicts) > 1:
        u = merged.get("usage") or {}
        u["prompt_tokens"] = sum(
            d.get("usage", {}).get("prompt_tokens", 0) for d in dicts
        )
        u["completion_tokens"] = sum(
            d.get("usage", {}).get("completion_tokens", 0) for d in dicts
        )
        u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
        # Timing aggregates are per-request; sums are meaningless — drop them.
        for field_name in (
            "model_load_duration",
            "time_to_first_token",
            "total_time",
            "prompt_eval_duration",
            "generation_duration",
            "prompt_tokens_per_second",
            "generation_tokens_per_second",
        ):
            u[field_name] = None
        u.pop("prompt_tokens_details", None)
        merged["usage"] = u
    logger.info(
        "OpenAI /chat: n=%s fan-out merged into %s choices",
        n,
        len(merged["choices"]),
    )
    return _JSONResponse(content=merged)


async def _run_chat(
    request: ChatCompletionRequest,
    *,
    _skip_cap_check: bool = False,
    principal: str | None = None,
    headers: dict | None = None,
    tenant_id: str | None = None,
) -> ChatCompletionResponse:
    """Execute a non-streaming chat completion."""
    from ...server import resolve_model_with_profile

    _start = time.perf_counter()
    model_name, profile_overrides = resolve_model_with_profile(request.model)
    adapter_path = _select_adapter_path(
        model_name,
        getattr(request, "adapters", None),
        getattr(request, "adapter_id", None),
    )

    async def _release() -> None:
        await _release_engine(model_name, adapter_path=adapter_path)

    # #2018: identity-pinned or adapter-bearing requests resolve through
    # the identity-returning wrapper; legacy bare requests keep the
    # original resolver. Mismatches fail closed as HTTP 409.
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
        engine = await _resolve_engine(model_name, adapter_path=adapter_path)
    if engine is None:
        await _release()
        # #1087: echo the resolved model id in the error so clients can tell
        # "my request was fine but the resolved default model is wrong" from
        # "my request was malformed". request.model is what the client sent;
        # model_name is what it resolved to (may differ for "default"/alias).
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

    # #205 Guard: reject engines without chat capability (e.g. ImageGenEngine)
    if not _skip_cap_check:
        try:
            check_chat_capability(engine, "chat", model_name)
        except HTTPException as exc:
            await _release()
            # #1087: enrich the 400 with resolved_model so a client whose
            # "auto" traffic landed on a non-chat model (e.g. a 3D generator
            # post-#1086) sees exactly which model was chosen.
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
            await _release()
            raise

    # Reject forced tool_choice on engines that opted out (e.g. DiffusionEngine)
    if not _skip_cap_check:
        try:
            check_tool_choice_support(engine, request, model_name)
        except HTTPException:
            await _release()
            raise

    # #2095/#445: enforce prompt-level tool_choice BEFORE any downstream
    # consumption of request.tools (suffix injection, chat template,
    # build_prompt). Raises 400 for malformed/unsatisfiable choices and
    # normalizes request.tools ("none" strips, named filters).
    from ...routes_internal.chat import enforce_tool_choice_preflight

    try:
        enforce_tool_choice_preflight(request)
    except HTTPException:
        await _release()
        raise

    await _inject_web_search(request)

    messages = _messages_for_engine(request.messages, getattr(engine, "is_mllm", False))
    from ...routes_internal.chat import inject_forced_tool_choice_suffix

    messages = inject_forced_tool_choice_suffix(request, messages)
    from ...tool_parsers.ui_tars_tool_parser import inject_ui_tars_sysprompt_for_lane

    messages = inject_ui_tars_sysprompt_for_lane(
        messages,
        model_name=request.model,
        tool_choice=getattr(request, "tool_choice", None),
        tools=getattr(request, "tools", None),
    )
    # M10 code-mode tool interface: present tools as a Python stub
    # module with return-shape hints; the model replies with a code
    # block for the caller's harness to execute (arXiv 2611.19123).
    if getattr(request, "code_mode", False):
        from ..code_mode import inject_code_mode_messages

        messages = inject_code_mode_messages(messages, request.tools)
    sampling = _build_sampling_params(request, profile_overrides=profile_overrides)
    from ..utils import cap_max_tokens_to_context

    # MLX-2: prompt token pre-check — reject if prompt exceeds 85% of context window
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
            raise ModelTooLargeError(
                f"Prompt ({prompt_token_estimate} tokens) exceeds 85% of context window ({_ctx_win} tokens). "
                f"Reduce conversation length or use /compact."
            )

    # #998: hard context-length preflight against the model's REAL
    # max_position_embeddings. The 85% heuristic above only fires when
    # the server config sets max_context_window — unset in standalone
    # deploys, so over-context prompts reached prefill, hung (~168s on a
    # 27B model), then 500'd with an empty body. enforce_context_length
    # uses get_model_max_context (model.args.max_position_embeddings),
    # not server config, and was dead code (defined, never wired). It
    # raises a clean 400 context_length_exceeded BEFORE the engine call.
    # Lease released on reject (the 85% ModelTooLargeError above does
    # not release — #1005).
    if prompt_token_estimate > 0:
        try:
            from ...service.helpers import enforce_context_length

            enforce_context_length(
                engine, prompt_token_estimate, max_tokens=sampling.max_tokens
            )
        except HTTPException:
            await _release()
            raise

    sampling.max_tokens = cap_max_tokens_to_context(
        sampling.max_tokens, model_name, prompt_token_estimate=prompt_token_estimate
    )
    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    from ...admin.cache_namespaces import REGISTRY

    cache_namespace = REGISTRY.resolve(principal)

    try:
        ct_kwargs = dict(getattr(request, "chat_template_kwargs", {}) or {})
        # AtomCode 专题优化: enable_thinking 默认禁思考收敛单点 (2026-07-19)
        from ..utils import (
            client_thinking_from_request,
            resolve_enable_thinking_default,
        )

        resolve_enable_thinking_default(
            ct_kwargs, client_thinking=client_thinking_from_request(request)
        )
        compiled_grammar = _compile_grammar_for_request(engine, request)
        if compiled_grammar is None:
            # #1730: default-on tool-call grammar for tool-bearing requests
            from .tool_grammar import compile_tool_grammar

            compiled_grammar = compile_tool_grammar(engine, request)
        _gen_kwargs = dict(
            messages=messages,
            max_tokens=sampling.max_tokens,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            min_p=sampling.min_p,
            repetition_penalty=getattr(sampling, "repetition_penalty", 1.0),
            presence_penalty=sampling.presence_penalty,
            min_tokens=getattr(sampling, "min_tokens", 0) or 0,
            # LSA decode-time repair quota (#1707): None = pure static tier.
            lsa_repair_pages=getattr(request, "lsa_repair_pages", None),
            # M10 code-mode: tools are presented as the stub module in the
            # system message; passing them to the engine too would let the
            # template advertise the native tool-call channel and the model
            # would answer with tool_calls instead of the code block.
            tools=None if getattr(request, "code_mode", False) else request.tools,
            stop=sampling.stop,
            priority=int(getattr(request, "priority", 0) or 0),
            # #2101 Gap 2: steer-in-place epoch cancellation keys.
            session_id=getattr(request, "session_id", None),
            epoch_id=getattr(request, "epoch_id", None),
            chat_template_kwargs=ct_kwargs if ct_kwargs else None,
            prefix_cache_boundary=(
                getattr(request, "prefix_cache_boundary", None)
                or _detect_prefix_cache_boundary(request.messages)
            ),
            compiled_grammar=compiled_grammar,
            # #1756: honor logprobs/top_logprobs on chat completions; the
            # adapter gates the response field on request.logprobs.
            logprobs=bool(getattr(sampling, "logprobs", False)),
            top_logprobs=getattr(sampling, "top_logprobs", None),
            prefix_id=request.prefix_id,
            cache_namespace=cache_namespace,
            # #2000: tenant namespace for the radix prefix cache. Only set
            # when FUSION_TENANT_ISOLATION is enabled; None keeps the legacy
            # globally-shared cache behavior.
            tenant_id=tenant_id if tenant_isolation_enabled() else None,
            prefix_tokens=request.prefix_tokens,
            **({"kv_branch": request.kv_branch} if request.kv_branch else {}),
        )
        gen = None
        # #1756 logprobs contract: per-token logprobs need the streaming
        # iterator even for a non-stream response. On channel-routed models
        # (harmony/gpt-oss, gemma4) each chunk carries the channel the router
        # assigned that token; accumulate text by channel so reasoning and
        # content reach the converter already split — keeping only the LAST
        # chunk's text leaks analysis-channel content into ``content`` on
        # harmony (#442-shaped bleed, pinned by
        # test_chat_logprobs_channel_routing).
        _stream_choice_logprobs = None
        if bool(getattr(request, "logprobs", None)) and compiled_grammar is None:
            from dataclasses import replace as _dc_replace_logprobs

            from ...service.helpers import _extract_streaming_token_logprobs

            _tok_lp = getattr(engine, "_tokenizer", None) or getattr(
                engine, "tokenizer", None
            )
            effective_top_k = max(1, int(getattr(request, "top_logprobs", None) or 0))
            token_logprobs_list = []
            routed_content_parts: list[str] = []
            routed_reasoning_parts: list[str] = []
            saw_channel = False
            async for chunk in engine.stream_chat(**_gen_kwargs):
                gen = chunk
                if _tok_lp is not None:
                    token_logprobs_list.extend(
                        _extract_streaming_token_logprobs(
                            chunk, _tok_lp, effective_top_k
                        )
                    )
                ch = getattr(chunk, "channel", None)
                if ch:
                    saw_channel = True
                    if ch == "reasoning":
                        routed_reasoning_parts.append(chunk.new_text or "")
                    elif ch == "content":
                        routed_content_parts.append(chunk.new_text or "")
            if gen is None:
                logger.warning(
                    "logprobs reroute produced no chunks: model=%s", model_name
                )
                from starlette.responses import Response as _StarletteResponse

                return _StarletteResponse(status_code=499)
            if saw_channel:
                gen = _dc_replace_logprobs(
                    gen,
                    text="".join(routed_content_parts),
                )
                gen.reasoning_content = "".join(routed_reasoning_parts)
            # #569 rescue: a reasoning-only turn must not surface as a
            # silently empty assistant message for OpenAI-compat clients.
            if (
                not (gen.text or "").strip()
                and not getattr(gen, "tool_calls", None)
                and getattr(gen, "reasoning_content", None)
            ):
                gen.text = gen.reasoning_content
            if token_logprobs_list:
                from ..models import ChoiceLogProbs

                _stream_choice_logprobs = ChoiceLogProbs(content=token_logprobs_list)
        if gen is None:
            gen = await engine.chat(**_gen_kwargs)
        # R12-4 (#514): strict json_schema post-generate validation +
        # single repair retry with a context-length guard. The chat
        # surface normally enforces strict mode via constrained
        # decoding (xgrammar/llguidance grammar compiler); but when
        # the guidance compiler is unavailable (tokenizer missing
        # eos_token_id, xgrammar fallback miss, test stubs with
        # supports_guided_generation=False) the model runs
        # UNCONSTRAINED and strict enforcement silently dropped to
        # 200-OK-with-violating-output. Re-validate the buffered
        # output here and - on violation - attempt one repair retry
        # guarded by repair_messages_fit_context (so a repair that
        # blows context surfaces a deterministic 422, NOT 502).
        # Mirrors /v1/responses via the shared
        # apply_strict_postgen_validation helper so the 422 envelope
        # + context guard cannot drift between surfaces.
        _strict_json_schema = _extract_strict_json_schema(request)
        if _strict_json_schema is not None:
            from ..response_format_metrics import incr_strict_request
            from ..strict_json_schema import (
                apply_strict_postgen_validation,
                strict_enforcement_enabled,
            )

            incr_strict_request()
            if strict_enforcement_enabled() and compiled_grammar is None:
                _chat_kwargs = {
                    "max_tokens": sampling.max_tokens,
                    "temperature": sampling.temperature,
                    "top_p": sampling.top_p,
                    "top_k": sampling.top_k,
                    "min_p": sampling.min_p,
                    "repetition_penalty": getattr(sampling, "repetition_penalty", 1.0),
                    "presence_penalty": sampling.presence_penalty,
                    "tools": request.tools,
                    "stop": sampling.stop,
                    "chat_template_kwargs": ct_kwargs if ct_kwargs else None,
                    "compiled_grammar": compiled_grammar,
                    "prefix_id": request.prefix_id,
                    "prefix_tokens": request.prefix_tokens,
                }
                logger.info(
                    "Strict json_schema mode active on /v1/chat/completions "
                    "(no guided grammar compiled) - engaging R12-4 "
                    "post-generate validation + single repair retry."
                )
                gen = await apply_strict_postgen_validation(
                    engine,
                    messages,
                    _chat_kwargs,
                    gen,
                    _strict_json_schema,
                    param="response_format.json_schema",
                    metrics_prefix="chat",
                )

        # R12: route-level fallback tool-call extraction. Real engines
        # self-parse via _fallback_parse_tool_calls (engines/batched.py),
        # but engines that don't (or test harnesses) leave the hermes
        # envelope in gen.text and gen.tool_calls empty — the envelope
        # then leaks into message.content. Parse here as a safety net,
        # gated on tools present + no engine-emitted tool_calls so real
        # engines skip (no double-parse).
        def _r12_fallback_parse(_gen: Any) -> Any:
            if request.tools and not getattr(_gen, "tool_calls", None):
                try:
                    # Route the parse through the routes_internal.chat seam
                    # so request-scoped hooks (and the forced-tool_choice
                    # #675 defense layer) see the parse step.
                    from ...routes_internal import chat as _chat_shim

                    _cleaned, _tc_list = _chat_shim._parse_tool_calls_with_parser(
                        _gen.text, request
                    )
                    if _tc_list:
                        _tc_dicts = []
                        for _tc in _tc_list:
                            _tc_dicts.append(
                                {
                                    "id": _tc.id,
                                    "type": _tc.type,
                                    "function": {
                                        "name": _tc.function.name,
                                        "arguments": _tc.function.arguments,
                                    },
                                }
                            )
                        _gen = copy.deepcopy(_gen)
                        _gen.tool_calls = _tc_dicts
                        if (
                            _cleaned.strip()
                            and _cleaned.strip() != (_gen.text or "").strip()
                        ):
                            _gen.text = _cleaned
                        logger.info(
                            "r12 fallback tool-call parse: model=%s calls=%d",
                            model_name,
                            len(_tc_dicts),
                        )
                except Exception as e:
                    logger.debug("r12 fallback tool-call parse failed: %s", e)
            return _gen

        gen = _r12_fallback_parse(gen)

        # #1415: degenerate agent turn — model announced a tool call in
        # prose then hit EOS with no tool_calls. Retry once (stochastic
        # sampling usually breaks the degeneration; prefix cache makes
        # the re-prefill cheap). Log the evidence loudly either way:
        # today this failure mode is invisible in server logs.
        if _agent_degenerate_retry_enabled() and _is_degenerate_agent_turn(
            request, gen
        ):
            _evidence = _post_think_content(gen).strip()[:120]
            logger.warning(
                "#1415 degenerate agent turn: model=%s prompt_tokens=%s "
                "completion_tokens=%s content=%r — retrying once",
                model_name,
                getattr(gen, "prompt_tokens", None),
                getattr(gen, "completion_tokens", None),
                _evidence,
            )
            gen = _r12_fallback_parse(await engine.chat(**_gen_kwargs))
            if _is_degenerate_agent_turn(request, gen):
                logger.warning(
                    "#1415 degenerate agent turn persisted after retry: "
                    "model=%s content=%r — returning as-is",
                    model_name,
                    _post_think_content(gen).strip()[:120],
                )
            else:
                logger.info(
                    "#1415 degenerate agent turn recovered after retry: "
                    "model=%s tool_calls=%d",
                    model_name,
                    len(getattr(gen, "tool_calls", None) or []),
                )

        # #2095/#468/#571: post-parse enforcement of forced tool_choice.
        # Raises 422 on contract violations (wrong/extra call, ambiguous
        # required with empty parser); synthesizes when the parser lane
        # produced nothing and the target is unambiguous.
        from ...routes_internal.chat import _normalize_tc_wire_shape

        _forced_tc = getattr(request, "tool_choice", None)
        if _forced_tc is not None and _forced_tc != "auto":
            from ...routes_internal.chat import enforce_forced_tool_choice_postparse

            _tc_out = enforce_forced_tool_choice_postparse(
                request, gen, getattr(gen, "tool_calls", None)
            )
            gen.tool_calls = _tc_out if _tc_out else []

        # Engine structured passthrough emits flat tool-call dicts
        # ({"name", "arguments"}); the response model requires the
        # OpenAI id + function wrapper for every shape.
        if getattr(gen, "tool_calls", None):
            gen.tool_calls = [_normalize_tc_wire_shape(c) for c in gen.tool_calls]

        # Honor parallel_tool_calls=false by capping to 1 call
        tool_calls = gen.tool_calls
        if (
            tool_calls
            and len(tool_calls) > 1
            and getattr(request, "parallel_tool_calls", None) is False
        ):
            tool_calls = tool_calls[:1]
        internal = _gen_to_internal(gen, model_name, request_id)
        if request.prefix_id:
            _matched = getattr(gen, "cached_prefix_tokens", 0) or 0
            internal.prefix_cache_hit = _matched > 0
            internal.cached_prefix_tokens = _matched
            internal.prefix_id = request.prefix_id
        if tool_calls is not None:
            internal.tool_calls = tool_calls
        # #1756: convert the engine's raw per-token logprob vectors into the
        # OpenAI ChoiceLogProbs shape. The adapter forwards internal.logprobs
        # only when request.logprobs is set; spec-decode paths leave the
        # engine field None and the response keeps ``logprobs: null``.
        if getattr(request, "logprobs", None):
            if _stream_choice_logprobs is not None:
                # Stream-reroute path: per-token entries already extracted
                # chunk-by-chunk during the buffered stream.
                internal.logprobs = _stream_choice_logprobs
            else:
                _tok = getattr(engine, "_tokenizer", None) or getattr(
                    engine, "tokenizer", None
                )
                if _tok is not None:
                    from ...service.helpers import _build_choice_logprobs

                    internal.logprobs = _build_choice_logprobs(
                        gen, _tok, int(getattr(request, "top_logprobs", None) or 0)
                    )
        record_llm_metrics(
            prompt_tokens=getattr(gen, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(gen, "completion_tokens", 0) or 0,
            cached_tokens=getattr(gen, "cached_tokens", 0) or 0,
            generation_duration=time.perf_counter() - _start,
            model_id=model_name,
            ttft_ms=(getattr(gen, "time_to_first_token", None) or 0.0) * 1000.0,
        )
        record_chat_session(
            getattr(request, "session_id", None),
            prompt_tokens=getattr(gen, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(gen, "completion_tokens", 0) or 0,
            cached_tokens=getattr(gen, "cached_tokens", 0) or 0,
            principal=principal,
        )
        # #1999 slice 1: per-session trajectory accounting for agent
        # pressure visibility. Session key falls back to the request
        # principal when the client did not send a session id.
        _record_trajectory_turn(
            session_key=getattr(request, "session_id", None) or principal,
            prompt_tokens=getattr(gen, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(gen, "completion_tokens", 0) or 0,
            tool_turn=bool(getattr(gen, "tool_calls", None)),
        )
        try:
            from ...telemetry import emit
            from ...telemetry.activation_spec import (
                ACTIVATION_FIRST_INFERENCE,
                is_successful_inference,
            )
            from ...telemetry.coherence import (
                is_abnormally_short,
                is_empty,
                looks_like_garbage,
            )

            _ct = getattr(gen, "completion_tokens", 0) or 0
            _pt = getattr(gen, "prompt_tokens", 0) or 0
            _gen_dur = time.perf_counter() - _start
            _tps = (_ct / _gen_dur) if _gen_dur > 0 else 0.0
            _ua = headers.get("user-agent") if headers else None
            _out_text = gen.text or ""
            emit.request(
                endpoint="/v1/chat/completions",
                model_alias=model_name,
                stream=False,
                tool_call_used=bool(tool_calls),
                prompt_tokens=_pt,
                completion_tokens=_ct,
                ttft_ms=0.0,
                tps=_tps,
                status=200,
                caller_agent=_ua,
                output_degenerate=looks_like_garbage(_out_text, _ct),
                completion_empty=is_empty(_ct),
                completion_abnormally_short=is_abnormally_short(_out_text, _ct),
            )
            if is_successful_inference(200, _ct):
                emit.activation(
                    activation_kind=ACTIVATION_FIRST_INFERENCE,
                    surface=emit.server_surface(),
                )
        except Exception:
            logger.debug("telemetry request emit failed", exc_info=True)
        resp = _adapter.format_response(internal, request)
        # #2018: attach execution identity evidence for pinned or
        # adapter-bearing requests; legacy bare responses stay untouched.
        if identity is not None:
            resp.execution_identity = identity.to_dict()

        # #1915 RFC-012 stage 1a: per-request compute evidence — split
        # reasoning tokens out of completion (never double counted) and
        # stamp generation-loop wall seconds. gpu_wall_seconds stays None
        # (explicit missing marker) until GPU-exclusive timing exists.
        if resp.usage is not None:
            _stamp_reasoning_split(resp, internal, engine)
            _gen_wall = time.perf_counter() - _start
            if _gen_wall > 0:
                resp.usage.generation_duration = _gen_wall
                resp.usage.timing_basis = "generation_loop_wall"

        # Context scaling for Claude Code via OpenAI API
        if headers and is_claude_code_request(headers):
            from ...service.helpers import get_model_max_context

            _enabled, _target = get_context_scaling_settings(
                getattr(_get_settings(), "global_settings", {})
            )
            if _enabled:
                _model_ctx = get_model_max_context(engine)
                _factor = compute_scale_factor(_model_ctx, _target)
                if _factor is not None:
                    _usage = resp.usage
                    _scaled = scale_usage(
                        {
                            "prompt_tokens": _usage.prompt_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": (
                                    _usage.prompt_tokens_details.cached_tokens
                                    if _usage.prompt_tokens_details
                                    else 0
                                ),
                            },
                        },
                        _factor,
                    )
                    _usage.prompt_tokens = _scaled["prompt_tokens"]
                    if _usage.prompt_tokens_details:
                        _usage.prompt_tokens_details.cached_tokens = _scaled.get(
                            "prompt_tokens_details", {}
                        ).get("cached_tokens", 0)
                    _usage.total_tokens = (
                        _usage.prompt_tokens + _usage.completion_tokens
                    )
                    logger.info(
                        "OpenAI context scaling: model_ctx=%d target=%d factor=%.4f",
                        _model_ctx,
                        _target,
                        _factor,
                    )

        # X-Context-Budget response header (#327)
        from ...service.helpers import (
            build_compact_hint,
            build_context_budget_headers,
            get_model_max_context,
        )

        _ctx_window = get_model_max_context(engine)
        _prompt_tok = resp.usage.prompt_tokens if resp.usage else 0
        _ctx_budget_headers = build_context_budget_headers(
            prompt_tokens=_prompt_tok,
            context_window=_ctx_window,
        )

        # MLX-4: compact suggestion hint appended to message content
        _compact_hint = build_compact_hint(_prompt_tok, _ctx_window)
        if _compact_hint and resp.choices:
            _choice = resp.choices[0]
            if _choice.message and _choice.message.content is not None:
                _choice.message.content = _choice.message.content + "\n" + _compact_hint
            elif _choice.message:
                _choice.message.content = _compact_hint

        if _ctx_budget_headers:
            from starlette.responses import JSONResponse

            _resp_dict = resp.model_dump() if hasattr(resp, "model_dump") else resp
            _attach_kv_quant_signal(_resp_dict, _ctx_budget_headers, gen)
            return JSONResponse(content=_resp_dict, headers=_ctx_budget_headers)

        # #1890: per-request TurboQuant KV quantization signal — header plus
        # a top-level field so accuracy-sensitive consumers (evals, bench)
        # can flag or exclude precision-affected generations.
        _kv_bits = getattr(gen, "kv_cache_quantized_bits", None)
        if _kv_bits is not None:
            from starlette.responses import JSONResponse

            _resp_dict = resp.model_dump() if hasattr(resp, "model_dump") else resp
            _kv_headers = {"x-fusion-kv-quantized": str(_kv_bits)}
            _attach_kv_quant_signal(_resp_dict, _kv_headers, gen)
            return JSONResponse(content=_resp_dict, headers=_kv_headers)

        return resp
    except HTTPException:
        raise
    except AdapterPathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ModelLoadingError, ModelBusyError) as exc:
        logger.warning("Model temporarily unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail={"error": {"message": str(exc), "type": "server_busy"}},
            headers={"Retry-After": "5"},
        ) from exc
    except InsufficientMemoryError as exc:
        logger.warning("Insufficient memory: %s", exc)
        raise build_model_error_response(exc, adapter="openai") from exc
    except ModelTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail={"error": {"message": str(exc), "type": "model_too_large"}},
        ) from exc
    except Exception as exc:
        err_msg = str(exc)
        if "Failed to process image" in err_msg or "Failed to process video" in err_msg:
            raise HTTPException(status_code=400, detail="Invalid media input")
        if "exceeds the per-batch cap" in err_msg:
            logger.warning(
                "Non-streaming chat hit per-batch prefill cap for %s: %s",
                request_id,
                err_msg,
            )
            raise HTTPException(status_code=400, detail=err_msg)
        logger.exception(
            "Non-streaming chat failed for %s: %s(%s)",
            request_id,
            type(exc).__name__,
            exc,
        )
        try:
            from ...telemetry import emit

            emit.error(
                category="request_failure",
                exc=exc,
                phase="request",
            )
        except Exception:
            logger.debug("telemetry error emit failed", exc_info=True)
        # #1257: a bare "Internal server error" gave clients no way to tell a
        # transient engine-dispatch race (retryable) from a permanent fault.
        # Echo a machine-readable error_code.
        raise HTTPException(
            500,
            {
                "error": {
                    "message": "Internal server error",
                    "type": "api_error",
                    "code": "chat_generation_failed",
                }
            },
        ) from exc
    finally:
        await _release()


@router.post("/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    _auth: bool = Depends(verify_api_key),
    _rate: bool = Depends(check_rate_limit),
) -> Any:
    """Handle OpenAI-compatible chat completion requests."""
    from starlette.responses import JSONResponse

    from ..markitdown import is_markitdown_model

    if is_markitdown_model(request.model):
        return await _create_markitdown_chat_completion(request)

    # #1518: deterministic replay provider — zero-GPU, never reaches the
    # executor or pool. Must sit before the executor health gate.
    from ..replay import is_replay_model

    if is_replay_model(request.model):
        from .replay import _create_replay_chat_completion

        logger.info("Replay /chat: deterministic reply (no engine dispatch)")
        return await _create_replay_chat_completion(request)

    # #226 IDOR scope: bind recorded session stats to the authenticated caller.
    principal = request_principal(http_request)
    # #1169: fast-fail if the LLM executor was poisoned by the G2 watchdog
    # (a prior worker hung on Metal OOM/assertion). Without this the request
    # queues behind the dead worker and hangs forever.
    check_llm_executor_healthy(request.model or "", adapter="openai")
    # Claude Code normalization: force enable_thinking + cap temperature for
    # requests whose Anthropic-style thinking intent was dropped upstream by
    # the Anthropic->OpenAI converter. Runs BEFORE the entry log so the log
    # line reflects the effective (forced) temperature.
    from ._common import normalize_claude_code_request

    normalize_claude_code_request(request)
    # Log request entry (Ollama-style)
    prompt_preview = ""
    if request.messages:
        last_msg = request.messages[-1]
        c = getattr(last_msg, "content", "") if last_msg else ""
        prompt_preview = str(c)[:120] if c else ""
    _log_chat_entry(request, prompt_preview)

    # Response cache — check before engine dispatch (non-streaming only)
    _cache_status = "MISS"
    _cache_key = None
    _cache_policy = None
    # #2018: identity-pinned or adapter-bearing requests bypass the
    # response cache entirely — a cached body carries no proof of which
    # engine/adapter bytes produced it. only-if-cached + pinned fails
    # explicitly rather than executing fresh generation.
    _identity_pinned = bool(getattr(request, "adapters", None)) or any(
        getattr(request, f, None)
        for f in (
            "expected_model_path",
            "expected_snapshot_revision",
            "expected_engine_generation",
            "expected_adapter_sha256",
        )
    )
    # A cached response would skip branch creation, rebinding or release.
    _requires_execution = _identity_pinned or request.kv_branch is not None
    if _requires_execution and not request.stream:
        from ...cache.response_cache import CachePolicy, get_response_cache

        _pin_cache = get_response_cache()
        _pin_policy = _pin_cache.resolve_policy(
            request.temperature, dict(http_request.headers)
        )
        if _pin_policy == CachePolicy.ONLY_IF_CACHED:
            return JSONResponse(
                content={
                    "error": {
                        "message": (
                            "only-if-cached cannot update KV branch state"
                            if request.kv_branch is not None
                            else "only-if-cached policy cannot be satisfied for an "
                            "identity-pinned or adapter-bearing request"
                        ),
                        "type": "cache_miss",
                        "code": (
                            "kv_branch_uncacheable"
                            if request.kv_branch is not None
                            else "execution_identity_uncacheable"
                        ),
                    }
                },
                status_code=504,
                headers={"X-Cache": "BYPASS"},
            )

    # OpenAI n>1 multi-choice (declared late — see ChatCompletionRequest.n).
    # Fan-out into n independent samplings before cache/dispatch; streaming
    # with n>1 is rejected rather than silently degraded to one choice.
    _n_choices = int(getattr(request, "n", 1) or 1)
    if _n_choices > 1:
        if request.stream:
            raise HTTPException(
                400,
                {
                    "error": {
                        "message": "n>1 is not supported with stream=true; "
                        "use stream=false or n=1",
                        "type": "invalid_request_error",
                    }
                },
            )
        logger.info("OpenAI /chat: n=%s fan-out dispatch", _n_choices)
        return await _fan_out_chat_choices(
            request,
            principal=principal,
            headers=dict(http_request.headers),
            n=_n_choices,
            tenant_id=_tenant_for_request(http_request),
        )

    if not request.stream and not _requires_execution:
        from ...admin.cache_namespaces import REGISTRY
        from ...cache.model_fingerprint import adapter_model_cache_identity
        from ...cache.response_cache import CachePolicy, get_response_cache

        cache_namespace = REGISTRY.resolve(principal)
        response_adapter_path = _select_adapter_path(
            request.model,
            getattr(request, "adapters", None),
            getattr(request, "adapter_id", None),
        )
        response_cache_model = request.model.split("::lora::", 1)[0]
        response_adapter_identity = (
            f"adapter:{adapter_model_cache_identity(response_cache_model, response_adapter_path)}"
            if response_adapter_path
            else ""
        )
        cache = get_response_cache()
        http_headers = dict(http_request.headers)
        _cache_policy = cache.resolve_policy(request.temperature, http_headers)
        if _cache_policy != CachePolicy.BYPASS:
            # ResponseFormat is a pydantic model — json.dumps inside
            # fingerprint() raises TypeError on it (500). Serialize like
            # tools above.
            _rf = getattr(request, "response_format", None)
            _cache_key = cache.fingerprint(
                model=request.model,
                messages=[m.model_dump() for m in request.messages],
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
                stop=request.stop,
                tools=[
                    t.model_dump() if hasattr(t, "model_dump") else t
                    for t in (request.tools or [])
                ],
                response_format=(
                    _rf.model_dump() if hasattr(_rf, "model_dump") else _rf
                ),
                seed=request.seed,
                adapters=response_adapter_identity,
                cache_namespace=cache_namespace or "default",
                chat_template_kwargs=getattr(request, "chat_template_kwargs", None),
            )
            cached = cache.get(_cache_key)
            if cached is not None and _cache_policy != CachePolicy.WRITE_ONLY:
                _cache_status = "HIT"
                logger.info("Response cache HIT key=%s", _cache_key[:12])

                _hit_headers = {"X-Cache": "HIT"}
                _ci = getattr(request, "__pydantic_extra__", None) or {}
                if isinstance(_ci, dict) and _ci:
                    _hit_headers["X-Fusion-Ignored-Params"] = ",".join(
                        sorted(_ci.keys())
                    )
                return JSONResponse(
                    content=cached,
                    headers=_hit_headers,
                )
            if _cache_policy == CachePolicy.ONLY_IF_CACHED:
                return JSONResponse(
                    content={
                        "error": {
                            "message": "Cache MISS and only-if-cached policy active",
                            "type": "cache_miss",
                        }
                    },
                    status_code=504,
                    headers={"X-Cache": "MISS"},
                )

    try:
        # §6.2: collect unrecognized params (extra="allow" on
        # ChatCompletionRequest) and surface them via
        # X-Fusion-Ignored-Params so Cursor/Claude Code/Ollama clients
        # know what was accepted-but-not-forwarded, without 400-ing.
        _ignored = getattr(request, "__pydantic_extra__", None) or {}
        _ignored_header = ""
        if isinstance(_ignored, dict) and _ignored:
            _ignored_header = ",".join(sorted(_ignored.keys()))
            logger.debug("X-Fusion-Ignored-Params: %s", _ignored_header)

        if request.stream:
            return await _stream_chat(
                request,
                principal=principal,
                headers=dict(http_request.headers),
                tenant_id=_tenant_for_request(http_request),
            )
        else:
            await acquire_request_slot()
            try:
                result = await _run_chat(
                    request,
                    principal=principal,
                    headers=dict(http_request.headers),
                    tenant_id=_tenant_for_request(http_request),
                )
            finally:
                release_request_slot()

            # §6.2: attach X-Fusion-Ignored-Params to non-streaming responses
            if _ignored_header and isinstance(result, JSONResponse):
                result.headers["X-Fusion-Ignored-Params"] = _ignored_header

            # #1655: fresh (non-cached) completions are marked MISS so
            # post-run log analysis can split cached repeats from fresh
            # inference (contract mirrors fusion-bench#47 X-Cache).
            if isinstance(result, JSONResponse) and "X-Cache" not in result.headers:
                result.headers["X-Cache"] = "MISS"
                logger.info(
                    "Response cache FRESH policy=%s key=%s",
                    getattr(_cache_policy, "name", "NONE"),
                    (_cache_key or "-")[:12],
                )

            # Store in response cache on MISS
            if _cache_key and _cache_policy not in (
                None,
                CachePolicy.NO_STORE,
                CachePolicy.BYPASS,
            ):
                from ...cache.response_cache import CachePolicy, get_response_cache

                cache = get_response_cache()
                if isinstance(result, JSONResponse):
                    resp_dict = result.body
                    if isinstance(resp_dict, bytes):
                        import json

                        resp_dict = json.loads(resp_dict)
                else:
                    resp_dict = (
                        result.model_dump() if hasattr(result, "model_dump") else result
                    )
                cache.put(_cache_key, resp_dict, model=request.model or "")

            return result
    except HTTPException:
        raise
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ModelLoadingError, ModelBusyError) as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": {"message": str(exc), "type": "server_busy"}},
            headers={"Retry-After": "5"},
        ) from exc
    except InsufficientMemoryError as exc:
        raise build_model_error_response(exc, adapter="openai") from exc
    except ModelTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail={"error": {"message": str(exc), "type": "model_too_large"}},
        ) from exc
    except Exception as exc:
        logger.exception("Chat completion failed: %s(%s)", type(exc).__name__, exc)
        # #1257: structured error_code so clients can distinguish retryable
        # transient races from permanent faults (same contract as images).
        raise HTTPException(
            500,
            {
                "error": {
                    "message": "Internal server error",
                    "type": "api_error",
                    "code": "chat_generation_failed",
                }
            },
        ) from exc
