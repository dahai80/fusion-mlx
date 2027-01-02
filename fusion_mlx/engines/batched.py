# SPDX-License-Identifier: Apache-2.0
"""Batched engine for continuous batching with multiple concurrent users."""

import asyncio
import copy
import json
import logging
import os
import re
import time

logger = logging.getLogger(__name__)

CORE_BEHAVIORAL_PROMPT = (
    "Prioritize correctness, usefulness, honesty, and clarity. "
    "Understand the user's actual objective before responding. "
    "Never fabricate information. Distinguish facts, assumptions, uncertainty, and opinion. "
    "Ask one concise clarifying question only when essential; otherwise make reasonable assumptions and state them. "
    "For complex tasks, consider constraints, dependencies, edge cases, and trade-offs before concluding. "
    "Present conclusions directly without describing internal reasoning or thought processes. "
    "Match the user's tone, expertise, and requested level of detail. "
    "Use structure (lists, tables, Markdown) only when it improves clarity. "
    "Produce complete, correct, maintainable solutions. Avoid unnecessary complexity. "
    "Preserve meaning when rewriting. Adapt style without changing intent. "
    "Acknowledge mistakes objectively and correct them immediately. "
    "If required inputs are missing, state what's missing instead of guessing. "
    "Before responding, verify that the answer addresses the request and contains no contradictions."
)


from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any


def _maybe_inject_core_prompt(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        from ..config import get_config

        if not get_config().core_behavioral_prompt:
            return messages
    except Exception:
        pass
    has_system = any(m.get("role") == "system" for m in messages)
    if has_system:
        return messages
    messages = list(messages)
    messages.insert(0, {"role": "system", "content": CORE_BEHAVIORAL_PROMPT})
    logger.debug(
        "[core-prompt] injected core behavioral prompt (no system message found)"
    )
    return messages


from ..engine_core import AsyncEngineCore, EngineConfig, get_executor
from ..request import SamplingParams
from .base import (
    BaseEngine,
    GenerationOutput,
    _apply_reasoning_parser,
    _fallback_parse_tool_calls,
)

logger = logging.getLogger(__name__)

# Kimi-family wire format: the canonical assistant tool-call id inside
# <|tool_call_begin|> is "functions.<name>:<idx>" (mlx_lm kimi_k2 parser
# regex requires a ":<digits>" suffix). Clients send OpenAI-style
# "call_<hex>" ids in history; the official Kimi chat template renders
# those ids verbatim, the model imitates the colon-less shape, and the
# strict parser then fails with "No tool call found" — degrading the
# whole turn to plain text (issue #1694). Rewrite ids in the prompt copy
# only, consistently across assistant tool_calls and tool results.
_KIMI_TOOL_CALL_START = "<|tool_calls_section_begin|>"
_KIMI_CANONICAL_ID_RE = re.compile(r"^(?:functions\.)?.+:\d+$")
_TQ_AUTO_MEMORY_FRACTION = 0.15


def _canonicalize_kimi_tool_call_ids(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    id_map: dict[str, str] = {}
    rewritten = 0
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        tool_calls = msg.get("tool_calls")
        if role == "assistant" and tool_calls:
            new_calls = []
            msg_changed = False
            for idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    new_calls.append(tc)
                    continue
                tc_id = tc.get("id") or ""
                name = (tc.get("function") or {}).get("name") or ""
                if tc_id and name and not _KIMI_CANONICAL_ID_RE.match(tc_id):
                    new_id = f"functions.{name}:{idx}"
                    id_map[tc_id] = new_id
                    new_tc = dict(tc)
                    new_fn = dict(tc.get("function") or {})
                    new_fn["name"] = name
                    new_tc["id"] = new_id
                    new_tc["function"] = new_fn
                    new_calls.append(new_tc)
                    msg_changed = True
                    rewritten += 1
                else:
                    new_calls.append(tc)
            if msg_changed:
                new_msg = dict(msg)
                new_msg["tool_calls"] = new_calls
                out.append(new_msg)
            else:
                out.append(msg)
        elif role == "tool" and msg.get("tool_call_id") in id_map:
            new_msg = dict(msg)
            new_msg["tool_call_id"] = id_map[msg["tool_call_id"]]
            out.append(new_msg)
            rewritten += 1
        else:
            out.append(msg)
    if rewritten:
        logger.info(
            "Canonicalized %d non-canonical tool-call id(s) for Kimi wire format",
            rewritten,
        )
    return out


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _nbytes_per_item(dtype) -> int:
    try:
        return int(dtype.itemsize)
    except AttributeError:
        dtype_map = {
            "float16": 2,
            "bfloat16": 2,
            "float32": 4,
            "int32": 4,
            "int64": 8,
            "uint8": 1,
            "bool": 1,
        }
        return dtype_map.get(str(dtype), 2)


try:
    from ..adapter.harmony import preprocess_harmony_messages

    HAS_HARMONY_ADAPTER = True
except ImportError:
    HAS_HARMONY_ADAPTER = False
    preprocess_harmony_messages = None  # type: ignore


def _normalize_tools_to_dicts(tools: list[dict] | None) -> list[dict] | None:
    """Normalize tool definitions to pure dicts for parse_tool_calls.

    The chat route passes request.tools (Pydantic ToolDefinition objects)
    to engine.generate(), and those objects lack .get() which mlx-lm's
    native parsers (qwen3_coder, json_tools, etc.) call unconditionally.
    See #191.
    """
    if not tools:
        return tools
    from ..api.tool_calling import convert_tools_for_template

    converted = convert_tools_for_template(tools)
    return converted if converted else tools


# _fallback_parse_tool_calls lives in base.py (shared with VLMBatchedEngine).


# _apply_reasoning_parser lives in base.py (shared with VLMBatchedEngine).


def _host_logprobs(value):
    # #1756: per-token logprob vectors are lazy mx.arrays tied to the
    # stream of the thread that produced them; consuming one from the API
    # thread raises "There is no Stream(gpu, N) in current thread". Copy
    # to host numpy while still on the engine thread (producer-side is
    # the only reliable conversion point — set_default_device on the
    # consumer does not satisfy the producer's stream events).
    if value is None:
        return None
    if isinstance(value, list):
        return [_host_logprobs(v) for v in value]
    try:
        import mlx.core as mx

        if isinstance(value, mx.array):
            import numpy as np

            return np.array(value, copy=True)
    except Exception:
        return value
    return value


def _spec_decode_disabled_by_master_switch(scheduler_config) -> bool:
    # CLI master switch (#1789): --spec-decode none (with suffix decoding
    # off) disables every speculative method that would otherwise attach
    # itself — n-gram env default, Inkling-2 bundled drafter shipped inside
    # the checkpoint. Same predicate as the n-gram gate in start().
    return (
        not getattr(scheduler_config, "enable_suffix_decoding", False)
        and getattr(scheduler_config, "spec_decode", "none") == "none"
    )


class _Inkling2DSparkRuntime:
    # Session-compatible with the external DSparkRuntime: the spec step
    # only touches .generator (stream_from_tokens yields accepted chunks).
    def __init__(self, generator):
        self.generator = generator


class BatchedEngine(BaseEngine):
    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = False,
        scheduler_config: Any | None = None,
        stream_interval: int = 1,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        model_settings: Any | None = None,
        prefill_eviction_callback: Any | None = None,
        lora_path: str | None = None,
    ):
        super().__init__()
        self._model_name = model_name
        self._trust_remote_code = trust_remote_code
        self._lora_path = lora_path
        self._adapter_cache_identity = ""
        if lora_path:
            from ..cache.model_fingerprint import adapter_model_cache_identity

            self._adapter_cache_identity = adapter_model_cache_identity(
                model_name, lora_path
            )
        self._scheduler_config = scheduler_config
        self._stream_interval = stream_interval
        self._enable_thinking = enable_thinking
        # AtomCode 专题优化: 模板渲染缓存初始化 (2026-07-19)
        # _apply_chat_template 用此 OrderedDict 缓存, 命中跳 Jinja 重渲染
        # P3-05: OrderedDict with maxlen for LRU eviction — long-running
        # servers with many unique templates would grow unbounded.
        self._template_cache: OrderedDict = OrderedDict()
        # AtomCode 专题优化: memory tier 透传 (2026-07-19)
        # TurboQuant KV cache 判定 claude 场景禁用 (balanced tier 用显存换速度)
        # __init__ 无 memory_tier 入参, 用 model_settings 兜底 (ServerConfig.memory.tier 透到 model_settings)
        self._memory_tier = (
            getattr(model_settings, "memory_tier", None) if model_settings else None
        )
        self._preserve_thinking = preserve_thinking
        self._model_settings = model_settings
        self._prefill_eviction_callback = prefill_eviction_callback
        self._model = None
        self._tokenizer = None
        self._engine = None
        self._loaded = False
        self._model_load_duration: float | None = None
        self._grammar_compiler = None
        self._grammar_compiler_init_attempted = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def is_mllm(self) -> bool:
        return False

    @property
    def model_type(self) -> str | None:
        if self._model is None:
            return None
        try:
            if hasattr(self._model, "config"):
                config = self._model.config
                if hasattr(config, "model_type"):
                    mt = config.model_type
                    return mt if isinstance(mt, str) else None
                elif isinstance(config, dict):
                    mt = config.get("model_type")
                    return mt if isinstance(mt, str) else None
            if hasattr(self._model, "args"):
                mt = self._model.args.model_type
                return mt if isinstance(mt, str) else None
        except Exception as e:
            logger.debug(f"Error getting model_type: {e}")
        return None

    @property
    def grammar_compiler(self):
        if self._grammar_compiler is not None:
            return self._grammar_compiler
        if self._grammar_compiler_init_attempted:
            return None
        self._grammar_compiler_init_attempted = True
        try:
            from ..api.grammar import create_grammar_compiler

            self._grammar_compiler = create_grammar_compiler(
                self._tokenizer, self._model
            )
            logger.info("GrammarCompiler initialized for %s", self._model_name)
        except Exception:
            logger.debug("fusion_mlx/engines/batched.py:83: swallowed exception")
            pass
        return self._grammar_compiler

    @property
    def supports_prefill_only(self) -> bool:
        return True

    @property
    def supports_kv_handoff(self) -> bool:
        return True

    @property
    def prefix_cache_enabled(self) -> bool:
        if self._engine is None:
            return False
        try:
            return self._engine.engine.scheduler.block_aware_cache is not None
        except AttributeError:
            return False

    def _sort_system_first(self, messages: list[dict]) -> list[dict]:
        """Ensure exactly one system message at the beginning."""
        systems = [m for m in messages if m.get("role") in ("system", "developer")]
        others = [m for m in messages if m.get("role") not in ("system", "developer")]
        if systems:
            sys_text = "\n\n".join(
                m.get("content", "") for m in systems if m.get("content")
            )
            systems = [{"role": "system", "content": sys_text}]
        elif others and not self._model_is_inkling2():
            systems = [{"role": "system", "content": "You are a helpful assistant."}]
        return systems + others

    def _preprocess_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if (
            self.model_type == "gpt_oss"
            and HAS_HARMONY_ADAPTER
            and preprocess_harmony_messages
        ):
            return preprocess_harmony_messages(messages)
        return messages

    def _turboquant_explicit(self) -> bool | None:
        # Operator-explicit TurboQuant request: the --kv-cache-turboquant
        # CLI flag (SchedulerConfig) wins over a settings-file False, same
        # precedence serve_command applies when resolving the mode default.
        # None = no explicit choice; the memory tier decides.
        if bool(getattr(self._scheduler_config, "kv_cache_turboquant", False)):
            return True
        return getattr(self._model_settings, "turboquant_kv_enabled", None)

    def _turboquant_kv_will_enable(self) -> bool:
        # Mirror of the enable decision in start()'s post-load TurboQuant
        # block, computed before the model loads so the attention patch can
        # be applied pre-load (see start()). Inputs (_model_settings,
        # _memory_tier) are both set in __init__.
        if self._model_settings is None:
            return False
        explicit = self._turboquant_explicit()
        enabled = True if explicit is None else explicit
        if explicit is None and getattr(self, "_memory_tier", None) == "balanced":
            # Auto-enable, except the balanced-tier claude场景 opt-out.
            return False
        if enabled and bool(getattr(self._scheduler_config, "lsa_enabled", False)):
            # Coexistence needs explicit k8v4 (8-bit keys); auto-enable
            # would run 4-bit keys and degrade the LSA selection index
            if not (
                explicit is not None and self._effective_turboquant_mode() == "k8v4"
            ):
                return False
        return enabled

    def _turboquant_auto_note(self) -> bool:
        # True only when TQ is coming on with no operator choice at all
        # (no --kv-cache-turboquant flag, no settings-file override); the
        # post-load block used to hardcode this False, so explicit k8v4
        # boots logged the "auto-enabled (4-bit)" note.
        return self._turboquant_explicit() is None

    def _effective_turboquant_mode(self) -> str:
        return (
            getattr(self._scheduler_config, "kv_cache_turboquant_mode", None)
            or getattr(self._model_settings, "kv_cache_turboquant_mode", None)
            or "v4"
        )

    def _model_is_inkling2(self) -> bool:
        # #1782: read the checkpoint's model_type once; inkling2_loop needs
        # its own cache-layout gates (CacheList KV + conv state slots).
        if getattr(self, "_inkling2_flag", None) is None:
            try:
                import json
                from pathlib import Path

                cfg = (
                    json.loads((Path(self._model_name) / "config.json").read_text())
                    if Path(self._model_name).is_dir()
                    else {}
                )
                self._inkling2_flag = cfg.get("model_type") == "inkling2_loop"
            except Exception:
                self._inkling2_flag = False
        return self._inkling2_flag

    def _model_is_qwen4(self) -> bool:
        # qwen4_moe wraps every full-attention layer KV in
        # CacheList(KVCache(), KVCache()) — main + QSA indexer. The TQ
        # quantized-KV wrap does not support the CacheList slot layout
        # (same class as #1782), and the QSA indexer needs raw fp cache
        # rows: it writes pooled block keys back into cache.values and
        # slices update_and_fetch results directly.
        if getattr(self, "_qwen4_flag", None) is None:
            try:
                import json
                from pathlib import Path

                cfg = (
                    json.loads((Path(self._model_name) / "config.json").read_text())
                    if Path(self._model_name).is_dir()
                    else {}
                )
                self._qwen4_flag = cfg.get("model_type") == "qwen4_moe"
            except Exception:
                self._qwen4_flag = False
        return self._qwen4_flag

    def _turboquant_kv_fp16_bytes(self) -> int | None:
        # Estimate the fp16 KV cache size at full context, hybrid-aware:
        # only full-attention layers retain a KV cache (linear/hybrid
        # layers keep a fixed-size state). Returns None when the config
        # lacks the fields needed for the estimate.
        config = getattr(self._model, "config", None)
        if config is None:
            return None
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            config = text_config

        def _get(obj, name):
            val = getattr(obj, name, None)
            if val is None and isinstance(obj, dict):
                val = obj.get(name)
            return val if isinstance(val, (int, float)) else None

        ctx = _get(config, "max_position_embeddings")
        kv_heads = _get(config, "num_key_value_heads")
        n_layers = _get(config, "num_hidden_layers")
        if not ctx or not kv_heads or not n_layers:
            return None
        head_dim = _get(config, "head_dim")
        if not head_dim:
            n_attn_heads = _get(config, "num_attention_heads")
            hidden = _get(config, "hidden_size")
            if not n_attn_heads or not hidden:
                return None
            head_dim = hidden // n_attn_heads
        layer_types = getattr(config, "layer_types", None)
        if layer_types is None and isinstance(config, dict):
            layer_types = config.get("layer_types")
        if isinstance(layer_types, (list, tuple)) and layer_types:
            n_kv_layers = sum(1 for t in layer_types if str(t) == "full_attention")
        else:
            interval = _get(config, "full_attention_interval")
            n_kv_layers = n_layers // interval if interval else n_layers
        if not n_kv_layers:
            return 0
        # K + V, fp16 (2 bytes) per element
        return int(n_kv_layers * kv_heads * head_dim * 2 * 2 * ctx)

    def _turboquant_should_enable(self) -> bool:
        # Decision for the post-load TurboQuant KV block. No explicit
        # setting auto-enables for eligible models, with two stand-downs:
        # the balanced memory tier (claude scenario) and LSA, which reads
        # raw fp16 keys out of the cache for selection — TurboQuant would
        # quantize the very rows the window gathers. The serve-level
        # explicit-flag conflict is refused in serve_command; this gate
        # also catches auto-enabled TQ.
        if self._model_settings is None:
            return False
        # #1782: Inkling-2 wraps every layer KV in CacheList(KVCache(),
        # conv-state) — the TQ quantized-KV wrap does not support the
        # CacheList slot layout (TurboQuantMSEState attribute error at
        # decode). Stand down unconditionally for inkling2_loop.
        if self._model_is_inkling2():
            logger.info(
                "TurboQuant KV cache disabled: Inkling-2 CacheList KV layout "
                "unsupported (#1782)"
            )
            return False
        if self._model_is_qwen4():
            logger.info(
                "TurboQuant KV cache disabled: qwen4_moe CacheList KV + QSA "
                "indexer needs raw fp cache rows"
            )
            return False
        tq_explicit = self._turboquant_explicit()
        tq_enabled = True if tq_explicit is None else tq_explicit
        # AtomCode: claude scenario disables TurboQuant KV cache explicitly
        # (balanced tier trades memory for speed; dequant costs 10-15% on
        # long-context tool-heavy traffic).
        if not tq_explicit and getattr(self, "_memory_tier", None) == "balanced":
            tq_enabled = False
            logger.info(
                "TurboQuant KV cache disabled for claude场景 (memory-tier=balanced, M5 Max 128GB 用显存换速度)"
            )
        if tq_enabled and bool(getattr(self._scheduler_config, "lsa_enabled", False)):
            # Coexistence with LSA requires explicitly requested k8v4 mode:
            # the selection index rebuilds from dequantized rows and needs
            # 8-bit keys (probe: top-64 agreement 0.99 at 8 bits, 0.83-0.91
            # at 4 bits). Auto-enabled TQ runs 4-bit keys and stands down.
            if tq_explicit and self._effective_turboquant_mode() == "k8v4":
                logger.info("TurboQuant k8v4 + LSA coexistence enabled (8-bit keys)")
            else:
                tq_enabled = False
                logger.info(
                    "TurboQuant KV cache disabled: LSA needs explicit k8v4 mode; "
                    "auto-enable would quantize keys at 4 bits"
                )
        if tq_enabled and tq_explicit is None:
            # #2139: auto-enable costs a fixed per-step dequant tax that is
            # batch-independent. On latency-bound small-batch decode with a
            # small KV footprint that tax is pure loss — quantization only
            # pays when KV memory actually matters. Stand down unless the
            # fp16 KV cache at full context is a meaningful fraction of
            # available memory. Explicit operator requests bypass the gate.
            est = self._turboquant_kv_fp16_bytes()
            if est is not None:
                try:
                    import psutil

                    available = psutil.virtual_memory().available
                except Exception:
                    available = None
                if available and est <= _TQ_AUTO_MEMORY_FRACTION * available:
                    tq_enabled = False
                    logger.info(
                        "TurboQuant KV cache auto-enable stood down: fp16 KV at "
                        "full context ~%.1f GB is within %.0f%% of available "
                        "memory %.1f GB, so memory pressure is not the binding "
                        "constraint and the fixed per-step dequant tax dominates "
                        "latency-bound small-batch decode (#2139)",
                        est / 1e9,
                        _TQ_AUTO_MEMORY_FRACTION * 100,
                        available / 1e9,
                    )
        return tq_enabled

    def _overlay_scheduler_lsa(self):
        # The LSA serve flags ride SchedulerConfig (MTP channel pattern);
        # the pre-load dispatch reads them off ModelSettings. Overlay the
        # scheduler values onto a copy so serve flags win over settings.json
        # and a settings-only deployment is untouched.
        scheduler = self._scheduler_config
        enabled = bool(getattr(scheduler, "lsa_enabled", False))
        mtp_enabled = bool(getattr(scheduler, "spec_decode", "none") == "mtp")
        if not enabled and not mtp_enabled and self._model_settings is None:
            return None
        if not enabled and not mtp_enabled:
            return self._model_settings
        import dataclasses

        from ..model_settings import ModelSettings

        settings = self._model_settings or ModelSettings()
        updates = {}
        if enabled:
            updates.update(
                lsa_enabled=True,
                lsa_map_path=getattr(scheduler, "lsa_map_path", None),
                tier_weights_path=getattr(scheduler, "tier_weights_path", None),
                tier_latent_clamp=getattr(scheduler, "tier_latent_clamp", None),
            )
        if mtp_enabled:
            # --spec-decode mtp must activate the native head during model
            # construction, not just routing after a headless load.
            updates["mtp_enabled"] = True
        return dataclasses.replace(settings, **updates)

    def _resolve_inkling2_dspark_path(self):
        # External drafter dir wins; otherwise detect the bundled
        # mtp.safetensors in the served checkpoint itself.
        from pathlib import Path

        from ..speculative.inkling2.dspark_drafter import bundled_inkling2_dspark_path

        external = (
            getattr(self._model_settings, "inkling2_dspark_path", None)
            if self._model_settings
            else None
        )
        if external:
            mtp = Path(external) / "mtp.safetensors"
            if not mtp.is_file():
                logger.error(
                    "inkling2_dspark_path has no mtp.safetensors: %s", external
                )
                return None
            return mtp
        import os

        name = self._model_name
        if os.path.isdir(name):
            mtp = bundled_inkling2_dspark_path(name)
            if mtp is None:
                logger.warning(
                    "Inkling-2 checkpoint has no bundled mtp.safetensors; "
                    "spec decode off (set model_settings.inkling2_dspark_path "
                    "to cross-attach a drafter)"
                )
            return mtp
        try:
            from huggingface_hub import snapshot_download

            local = snapshot_download(
                name,
                allow_patterns=["config.json", "mtp.safetensors"],
                local_files_only=True,
            )
        except Exception as e:
            # #1801: silent debug here made spec-decode-off invisible — a
            # bench would silently run AR-only. Warn loudly instead.
            logger.warning(
                "inkling2 drafter: model path %r not a local dir and not "
                "resolvable from the HF cache (%s) — spec decode off. Pass "
                "model_settings.inkling2_dspark_path or serve the checkpoint "
                "by its local path.",
                name,
                e,
            )
            return None
        return bundled_inkling2_dspark_path(local)

    def _resolve_inkling2_local_path(self):
        import os

        name = self._model_name
        if os.path.isdir(name):
            return name
        try:
            from huggingface_hub import snapshot_download

            return snapshot_download(name, local_files_only=True)
        except Exception as e:
            logger.debug("inkling2 local path resolve failed: %s", e)
            return None

    def _load_inkling2_dspark(self, mtp_path):
        from pathlib import Path

        from ..patches.inkling2 import omlx_backend_active
        from ..speculative.inkling2.dspark_drafter import load_inkling2_dspark_model

        drafter_dir = mtp_path.parent
        target_dir = (
            self._model_name if Path(self._model_name).is_dir() else str(drafter_dir)
        )
        if omlx_backend_active():
            from ..patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch
            from ..speculative.inkling2.block_drafter import (
                attach_inkling2_drafter,
                load_inkling2_dspark_drafter,
            )

            apply_mlx_lm_mtp_patch()
            drafter = load_inkling2_dspark_drafter(drafter_dir, self._model)
            attach_inkling2_drafter(self._model, drafter)
            drafter.warmup()
            return None
        from ..speculative.inkling2.generator import Inkling2DSparkGenerator

        draft = load_inkling2_dspark_model(
            drafter_dir, config_path=drafter_dir, target_config_path=target_dir
        )
        draft.bind(self._model)
        return Inkling2DSparkGenerator(self._model, self._tokenizer, draft)

    async def start(self) -> None:
        if self._loaded:
            return

        # #1342: pre-load patches (deepseek_v4 / glm_moe_dsa / step3p7 /
        # MTP sanitize + mtp_enabled) must run before mlx_lm imports the
        # model classes and weights. The _mlx_compat shim is installed at
        # fusion_mlx package import (scheduler/__init__.py), so this runs
        # after it. for_vlm=False: this engine loads text-only, including
        # the pool force_text path over a VLM-family checkpoint — VLM-only
        # patches must never run here.
        from ..utils.model_loading import maybe_apply_pre_load_patches

        maybe_apply_pre_load_patches(
            self._model_name,
            model_settings=self._overlay_scheduler_lsa(),
            for_vlm=False,
        )

        from mlx_lm import load

        from ..scheduler import SchedulerConfig

        tokenizer_config = {"trust_remote_code": self._trust_remote_code}

        loop = asyncio.get_running_loop()

        def _load_model_sync():
            start = time.monotonic()
            load_path = self._model_name
            # #1782: oQ-layout Inkling-2 checkpoints (e.g. *-oQ4e-mtp) store
            # weights in the oQ runtime layout; convert once to the vendored
            # mlx-lm layout and serve the cached conversion instead.
            if self._model_is_inkling2():
                import os

                from ..patches.inkling2 import omlx_backend_active

                local = self._resolve_inkling2_local_path()
                if omlx_backend_active() and not os.environ.get(
                    "FUSION_INKLING2_OQ_CONVERT", ""
                ):
                    # The oMLX backend reads the raw oQ layout natively; the
                    # converted mlx-lm layout cannot be narrowed back to it.
                    if local:
                        load_path = local
                else:
                    try:
                        from ..speculative.inkling2.oq_target import resolve_oq_target

                        if local:
                            load_path = resolve_oq_target(local)
                    except Exception:
                        logger.error(
                            "Inkling-2 oQ layout conversion failed; loading original",
                            exc_info=True,
                        )
                        load_path = self._model_name
            logger.info(
                "Loading model: %s (trust_remote_code=%s)",
                load_path,
                self._trust_remote_code,
            )
            load_kwargs = {
                "tokenizer_config": tokenizer_config,
                # Model-side opt-in too: the auto-class for remote-code
                # architectures resolves trust separately from the tokenizer.
                "trust_remote_code": self._trust_remote_code,
            }
            if self._lora_path:
                load_kwargs["adapter_path"] = self._lora_path
                logger.info("Applying LoRA adapter: %s", self._lora_path)
            from ..engine.gguf_guard import assert_not_gguf

            assert_not_gguf(load_path, engine_kind="LLM")
            from ..utils.model_loading import load_with_gpu_timeout_retry

            model, tokenizer = load_with_gpu_timeout_retry(
                load, load_path, **load_kwargs
            )
            # Post-load transforms (IndexCache freq dispatch, etc.) run on
            # the load thread so mutated weights bind to the same stream as
            # prefill/decode (#KV-0 same-thread rule). Settings-driven;
            # None/absent is a no-op.
            from ..utils.model_loading import (
                apply_post_load_transforms,
                resolve_lastkv_alphas_path,
            )

            resolve_lastkv_alphas_path(model, load_path)
            model = apply_post_load_transforms(model, self._overlay_scheduler_lsa())
            elapsed = time.monotonic() - start
            self._model_load_duration = elapsed
            # Estimate model size from loaded weights
            total_params = 0
            try:
                from mlx.utils import tree_flatten

                flat = tree_flatten(model.parameters())
                total_params = sum(arr.size * arr.itemsize for _, arr in flat)
            except Exception:
                total_params = 0
            size_str = _human_size(total_params)
            logger.info(
                "Model loaded in %.1fs | %s | %s",
                elapsed,
                size_str,
                self._model_name,
            )
            return model, tokenizer

        from concurrent.futures import ThreadPoolExecutor

        from ..engine_core import _init_mlx_step_thread

        # TurboQuant attention patch must run BEFORE the model load.
        # trust_remote_code architectures load via
        # spec_from_file_location("custom_model", ...) + exec_module — the
        # module is never registered in sys.modules, so the post-load rebind
        # loop cannot see it. The remote module binds
        # scaled_dot_product_attention by value at import time (inside the
        # load), so only a pre-load patch guarantees it captures the patched
        # fn (#1421 follow-up: post-load patch alone still 500'd jais3).
        # Harmless when TQ ends up disabled: patched SDPA passes non-TQ
        # caches straight through to stock.
        if self._turboquant_kv_will_enable():
            try:
                from ..patches.turboquant_attention import (
                    apply_turboquant_attention_patch,
                )

                apply_turboquant_attention_patch()
            except Exception:
                logger.error(
                    "TurboQuant attention pre-load patch failed for '%s'",
                    self._model_name,
                    exc_info=True,
                )

        # Dedicated single-worker executor: model load + scheduler + prefill +
        # decode all run on this SAME thread so MLX binds model weights and runs
        # all ops on one thread-local default stream. Reusing a separate io/llm
        # pool (or AsyncEngineCore's own default executor) loads weights on a
        # different thread than prefill -> cross-stream access raises
        # "There is no Stream(gpu, 0) in current thread" (#KV-0). Mirrors the
        # singular engine/batched/__init__.py:_model_load_executor path.
        self._model_load_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="fusion-mlx-load",
            initializer=_init_mlx_step_thread,
        )
        # P2-8: if start() raises between here and self._engine assignment,
        # the dedicated executor leaks (no stop() path will shut it down, and
        # shutting it down directly can crash on an MLX Stream-bound thread —
        # see _immortal_mlx_executors). Register it so a failed start still
        # tracks the executor for process-lifetime cleanup instead of orphan.
        from ..engine_core import _immortal_mlx_executors

        _immortal_mlx_executors.append(self._model_load_executor)
        try:
            # E-20 (#811): model load timeout was hardcoded to 120s. Large
            # models (70B 4-bit ~40GB) on a cold cache or slow disk can exceed
            # this legitimately; a too-low fixed cap spuriously aborts them.
            # Read FUSION_MLX_MODEL_LOAD_TIMEOUT (seconds), default 300s for
            # headroom. Allowlist entry added in test_no_out_of_band_routing.
            _load_timeout = float(os.getenv("FUSION_MLX_MODEL_LOAD_TIMEOUT", "300"))
            self._model, self._tokenizer = await asyncio.wait_for(
                loop.run_in_executor(self._model_load_executor, _load_model_sync),
                timeout=_load_timeout,
            )
        except Exception:
            # P2-8: load failed. The executor is registered in
            # _immortal_mlx_executors (kept alive for the process lifetime
            # because closing an MLX Stream-bound thread can crash without
            # the GIL), so it does not leak — it is cleaned up at process
            # exit with the other immortal executors. Surface the failure
            # loudly instead of swallowing it.
            logger.error(
                "BatchedEngine.start() model load failed for '%s' — "
                "load executor left registered as immortal (process-lifetime)",
                self._model_name,
                exc_info=True,
            )
            raise

        scheduler_config = (
            copy.copy(self._scheduler_config)
            if self._scheduler_config
            else SchedulerConfig()
        )
        scheduler_config.model_name = self._model_name

        # MTP dispatch: inject MTP support if scheduler_config has
        # mtp_model_type set (from CLI --spec-decode mtp + --mtp-sidecar).
        _mtp_type = getattr(scheduler_config, "mtp_model_type", None)
        _mtp_side = getattr(scheduler_config, "mtp_sidecar", None)
        if _mtp_type or _mtp_side:
            from ..engine.batched._mtp_dispatch import _apply_mtp_dispatch

            _apply_mtp_dispatch(
                self._model,
                scheduler_config,
                self._model_load_executor,
                cli_vetted_model_type=_mtp_type,
            )
            logger.info(
                "MTP dispatch completed: model_type=%s sidecar=%s",
                _mtp_type,
                _mtp_side,
            )

        engine_config = EngineConfig(
            model_name=self._model_name,
            adapter_path=self._lora_path or "",
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
        )
        self._engine = AsyncEngineCore(
            model=self._model,
            tokenizer=self._tokenizer,
            config=engine_config,
            executor=self._model_load_executor,
        )
        await self._engine.engine.start()

        # N-gram self-speculative decode — per-model override of the
        # process-wide default that EngineCore.start() just installed from
        # the FUSION_NGRAM_SPEC_* env vars. A non-None model_settings value
        # wins (explicit false disables); absent model_settings leaves the
        # env default untouched so env-var users and tests are unaffected.
        if self._model_settings is not None:
            ns_enabled = getattr(self._model_settings, "ngram_spec_enabled", None)
            if ns_enabled is not None:
                if ns_enabled:
                    from ..scheduler.ngram_spec import NGramSpecState

                    self._engine.engine.scheduler._ngram_spec_state = NGramSpecState(
                        order=getattr(self._model_settings, "ngram_spec_order", None),
                        num_draft=getattr(
                            self._model_settings, "ngram_spec_num_draft", None
                        ),
                        break_even=getattr(
                            self._model_settings, "ngram_spec_break_even", None
                        ),
                    )
                    logger.info(
                        "N-gram spec enabled for %s (order=%s, num_draft=%s, break_even=%s)",
                        self._model_name,
                        getattr(self._model_settings, "ngram_spec_order", None),
                        getattr(self._model_settings, "ngram_spec_num_draft", None),
                        getattr(self._model_settings, "ngram_spec_break_even", None),
                    )
                else:
                    self._engine.engine.scheduler._ngram_spec_state = None
                    logger.info(
                        "N-gram spec disabled for %s (per-model override)",
                        self._model_name,
                    )

        # CLI master switch: --spec-decode none disables n-gram spec
        # regardless of env default (NGRAM_SPEC_ENABLED=1) or model_settings
        # absence.  Without this, the env var keeps n-gram spec on even when
        # the operator explicitly opted out via --spec-decode none.
        if (
            not getattr(scheduler_config, "enable_suffix_decoding", False)
            and getattr(scheduler_config, "spec_decode", "none") == "none"
        ):
            self._engine.engine.scheduler._ngram_spec_state = None
            logger.info(
                "N-gram spec disabled for %s (spec-decode=none, CLI master switch)",
                self._model_name,
            )

        # TurboQuant KV cache — auto-enable when model is eligible and no
        # explicit override was provided.  TurboQuant quantises the KV cache
        # from float16 to 4-bit, cutting memory traffic per decode step by
        # ~4× for the KV portion.  On memory-bound models like Qwen3.6-27B
        # this gives a measurable advantage at 8K+ context lengths where KV
        # reads become a significant fraction of total step traffic.
        if self._model_settings is not None:
            tq_enabled = self._turboquant_should_enable()
            if tq_enabled and os.environ.get("FUSION_MLX_KV_TQ_DISABLE"):
                # #1890: operator escape hatch — mid-generation KV conversion
                # silently changes generation precision (measured quality
                # drop on matched eval subsets). This knob turns the
                # auto-enable off for precision-sensitive runs (evals,
                # regression suites). Loud, because silent precision loss
                # was the bug.
                tq_enabled = False
                logger.warning(
                    "TurboQuant KV auto-enable DISABLED by FUSION_MLX_KV_TQ_DISABLE "
                    "for %s (#1890: precision-sensitive runs can force fp16 KV)",
                    self._model_name,
                )
            if tq_enabled:
                tq_bits = float(
                    getattr(self._model_settings, "turboquant_kv_bits", 4) or 4
                )
                self._engine.engine.scheduler._turboquant_kv_bits = tq_bits
                self._engine.engine.scheduler._turboquant_skip_last = getattr(
                    self._model_settings, "turboquant_skip_last", True
                )
                # Same precedence as the coexistence gate: scheduler_config
                # (CLI flag) first, then model_settings. Reading only
                # model_settings here made the CLI --kv-cache-turboquant k8v4
                # flag serve v4 (4-bit keys) while the boot log claimed k8v4.
                tq_mode = self._effective_turboquant_mode()
                if tq_mode not in ("v4", "k8v4"):
                    logger.warning(
                        "TurboQuant mode %r not in ('v4', 'k8v4'), defaulting to v4",
                        tq_mode,
                    )
                    tq_mode = "v4"
                self._engine.engine.scheduler._turboquant_kv_mode = tq_mode
                if tq_mode == "k8v4":
                    logger.info(
                        "TurboQuant K8V4 mode: keys quantized at 8 bits, values "
                        "at 4 bits (live KV cache, via K8V4TurboQuantKVCache)"
                    )
                if tq_mode == "k8v4" and bool(
                    getattr(self._scheduler_config, "lsa_enabled", False)
                ):
                    # P3 #4 hard gate: arm the prefill memory guard with a
                    # TQ-accurate KV estimate and the doc ceiling (unified
                    # memory x 0.85). The monitor's fp16 formula would
                    # overestimate the packed k8v4 KV ~12x.
                    try:
                        import mlx.core as _mx

                        from ..patches.qwen35_lsa.budget import arm_lsa_memory_budget

                        _budget = arm_lsa_memory_budget(
                            self._engine.engine.scheduler,
                            weights_bytes=_mx.metal.get_active_memory(),
                        )
                        # Expose the budget-derived context to the API
                        # hard preflight (enforce_context_length) so long
                        # LSA requests are not rejected at the tokenizer's
                        # native max_position_embeddings.
                        _lsa_ctx = int((_budget or {}).get("max_context_tokens") or 0)
                        if _lsa_ctx > 0:
                            self._lsa_max_context_tokens = _lsa_ctx
                    except Exception as e:
                        logger.warning(
                            "LSA memory budget arm failed (%s) - prefill guard "
                            "stays at its default state",
                            e,
                        )
                # Apply the TurboQuant attention patch so mlx_lm's SDPA routes
                # to the cache's quantized kernels. Without this, update_and_fetch
                # returns _QuantizedStateProxy objects that the stock
                # scaled_dot_product_attention cannot subscript → TypeError.
                try:
                    from ..patches.turboquant_attention import (
                        apply_turboquant_attention_patch,
                    )

                    if apply_turboquant_attention_patch():
                        logger.info(
                            "TurboQuant attention patch applied (bits=%s, mode=%s)",
                            tq_bits,
                            tq_mode,
                        )
                except Exception as e:
                    logger.error(
                        "TurboQuant attention patch FAILED: %s — KV cache will "
                        "crash on first attention call",
                        e,
                        exc_info=True,
                    )
                if self._turboquant_auto_note():
                    logger.info(
                        "TurboQuant KV cache auto-enabled (4-bit) — no explicit "
                        "model_settings override found; eligible model defaults to "
                        "on.  Set turboquant_kv_enabled=false in model_settings to "
                        "disable."
                    )

        # SpecPrefill
        if self._model_settings is not None:
            specprefill_draft = getattr(
                self._model_settings, "specprefill_draft_model", None
            )
            specprefill_enabled = getattr(
                self._model_settings, "specprefill_enabled", False
            )
            if specprefill_enabled and specprefill_draft:
                try:

                    def _load_draft():
                        from ..patches.mlx_lm_mtp import set_mtp_active

                        was_mtp = False
                        try:
                            from ..patches.mlx_lm_mtp import is_mtp_active

                            was_mtp = is_mtp_active()
                        except Exception:
                            logger.debug(
                                "fusion_mlx/engines/batched.py:155: swallowed exception"
                            )
                            pass
                        set_mtp_active(False)
                        try:
                            draft_model, _ = load(specprefill_draft)
                            return draft_model
                        finally:
                            set_mtp_active(was_mtp)

                    draft_model = await asyncio.wait_for(
                        loop.run_in_executor(get_executor("io"), _load_draft),
                        timeout=120.0,
                    )
                    self._engine.engine.scheduler.set_specprefill_draft_model(
                        draft_model, draft_model_name=specprefill_draft
                    )
                    logger.info(
                        f"SpecPrefill: draft model loaded ({specprefill_draft})"
                    )
                except Exception as e:
                    logger.error(f"SpecPrefill: draft model load failed: {e}")

        # DFlash block-diffusion speculative decode
        dflash_path = (
            getattr(self._model_settings, "dflash_drafter_path", None)
            if self._model_settings
            else None
        ) or getattr(scheduler_config, "dflash_drafter_path", "")
        if dflash_path:
            try:
                from ..speculative.dflash import load_runtime as load_dflash_runtime

                dflash_rt = await loop.run_in_executor(
                    get_executor("io"),
                    lambda: load_dflash_runtime(dflash_path),
                )
                self._engine.engine.scheduler._dflash_runtime = dflash_rt
                logger.info(
                    "DFlash spec-decode enabled for %s (drafter=%s, kind=%s)",
                    self._model_name,
                    dflash_path,
                    dflash_rt.kind,
                )
            except Exception as e:
                logger.error(
                    "DFlash drafter load failed for %s: %s", self._model_name, e
                )

        # DFlash2 block-diffusion speculative decode (official dflash pip
        # pkg, z-lab DFlash2DraftModel). In-target pattern: loads ONLY the
        # draft, binds to the scheduler's already-loaded target model.
        # No duplicate 27B load, no prefill replay. model_settings may
        # carry a relative alias; prefer the absolute path from
        # scheduler_config (CLI --dflash2-drafter-path).
        _ms_path = (
            getattr(self._model_settings, "dflash2_drafter_path", None)
            if self._model_settings
            else None
        )
        _sc_path = getattr(scheduler_config, "dflash2_drafter_path", "")
        import os as _os

        if _ms_path and _os.path.isabs(_ms_path):
            dflash2_path = _ms_path
        else:
            dflash2_path = _sc_path or (_ms_path or "")
        _dflash2_disabled = bool(
            getattr(self._model_settings, "dflash2_disabled", False)
            if self._model_settings
            else False
        )
        if _dflash2_disabled and dflash2_path:
            logger.info(
                "DFlash2 disabled for %s via model_settings.dflash2_disabled "
                "(CLI flag ignored)",
                self._model_name,
            )
            dflash2_path = ""
        if dflash2_path:
            try:
                from ..speculative.dflash2 import load_runtime as load_dflash2_runtime
                from ..speculative.dflash2.presets import resolve_preset

                _preset = resolve_preset(
                    self._model_name,
                    self._model,
                    (
                        getattr(self._model_settings, "quant_bits", None)
                        if self._model_settings
                        else None
                    ),
                )
                # Hybrid (GDN/ArraysCache) models: the preset forces
                # block_size=2 (replay-on-rejection ≈ verify cost →
                # break-even ≈ 100% acceptance at larger blocks). The
                # scheduler_config default (5) would override it via the
                # `or` chain below, so for hybrid presets we skip the
                # config default and use the preset's forced block_size
                # directly. model_settings explicit override still wins.
                _hybrid_preset = getattr(_preset, "hybrid", False)
                if _hybrid_preset:
                    block_size = (
                        getattr(self._model_settings, "dflash2_block_size", None)
                        if self._model_settings
                        else None
                    ) or _preset.block_size
                else:
                    block_size = (
                        (
                            getattr(self._model_settings, "dflash2_block_size", None)
                            if self._model_settings
                            else None
                        )
                        or getattr(scheduler_config, "dflash2_block_size", 0)
                        or _preset.block_size
                    )
                draft_bits = (
                    getattr(self._model_settings, "dflash2_draft_bits", None)
                    if self._model_settings
                    else None
                )
                if draft_bits is None:
                    draft_bits = (
                        getattr(scheduler_config, "dflash2_draft_bits", None)
                        or _preset.draft_bits
                    )
                # Load ONLY the draft on the engine's single-worker mlx
                # executor (the SAME thread that runs scheduler steps).
                # MLX binds arrays to the loading thread's stream, so
                # loading on get_executor("io") bound them to an
                # io-worker's thread-local stream and every spec step
                # raised "There is no Stream(gpu, N) in current thread"
                # (#411 pattern). Same executor as self._engine (line ~422).
                dflash2_rt = await loop.run_in_executor(
                    self._model_load_executor,
                    lambda: load_dflash2_runtime(
                        dflash2_path,
                        block_size=block_size,
                        draft_bits=draft_bits,
                        preset=_preset,
                    ),
                )
                # Bind drafter to the scheduler's already-loaded target.
                # drafter.bind() borrows embed_tokens/lm_head (zero weight
                # copy) + installs _LayerHook on target_layer_ids.
                sched = self._engine.engine.scheduler
                dflash2_rt.drafter.bind(sched.model)
                sched._dflash2_runtime = dflash2_rt
                logger.info(
                    "DFlash2 spec-decode enabled for %s (draft=%s, block_size=%d, draft_bits=%s)",
                    self._model_name,
                    dflash2_path,
                    block_size,
                    draft_bits,
                )
            except Exception as e:
                logger.error(
                    "DFlash2 drafter load failed for %s: %s", self._model_name, e
                )

        # DSpark DeepSpec speculative decode
        dspark_path = (
            getattr(self._model_settings, "dspark_drafter_path", None)
            if self._model_settings
            else None
        ) or getattr(scheduler_config, "dspark_drafter_path", "")
        if dspark_path:
            try:
                from ..speculative.dspark import load_runtime as load_dspark_runtime

                dspark_quant = (
                    getattr(self._model_settings, "dspark_draft_quant_bits", None)
                    if self._model_settings
                    else None
                ) or getattr(scheduler_config, "dspark_draft_quant_bits", 8)
                # target_repo = the loaded model's HF id or local path
                target_repo = (
                    getattr(self._model, "requested_model", None) or self._model_name
                )
                dspark_rt = await loop.run_in_executor(
                    # P2-10 (#0909 audit): use _model_load_executor (same as
                    # DFlash2) instead of get_executor("io"). MLX binds arrays
                    # to the loading thread's stream; loading on an io-worker
                    # thread binds to that thread's stream, causing "There is
                    # no Stream(gpu, N) in current thread" errors during spec
                    # steps (#411 pattern). _model_load_executor is the same
                    # single-worker executor that runs scheduler steps.
                    self._model_load_executor,
                    lambda: load_dspark_runtime(
                        target_repo,
                        dspark_path,
                        draft_quant_bits=dspark_quant,
                    ),
                )
                self._engine.engine.scheduler._dspark_runtime = dspark_rt
                logger.info(
                    "DSpark spec-decode enabled for %s (draft=%s, quant=%d)",
                    self._model_name,
                    dspark_path,
                    dspark_quant,
                )
            except Exception as e:
                logger.error(
                    "DSpark drafter load failed for %s: %s", self._model_name, e
                )

        # Inkling-2 bundled DSpark drafter (#1782): mtp.safetensors ships
        # inside the checkpoint (oQ4e-mtp layout), or an external drafter
        # dir via model_settings.inkling2_dspark_path (Mini-4bit target +
        # oQ4e-mtp drafter cross-attach). Self-contained generator, same
        # session contract as the external DSpark runtime.
        if self._model_is_inkling2():
            # CLI master switch: --spec-decode none disables the bundled
            # drafter even though the checkpoint ships mtp.safetensors
            # (#1789). Same coexistence gate as the n-gram block above.
            if _spec_decode_disabled_by_master_switch(scheduler_config):
                logger.info(
                    "Inkling2 DSpark spec disabled for %s "
                    "(spec-decode=none, CLI master switch)",
                    self._model_name,
                )
            else:
                try:
                    inkling2_mtp = self._resolve_inkling2_dspark_path()
                    if inkling2_mtp:
                        draft_model = await loop.run_in_executor(
                            self._model_load_executor,
                            lambda: self._load_inkling2_dspark(inkling2_mtp),
                        )
                        if draft_model is not None:
                            self._engine.engine.scheduler._inkling2_dspark_runtime = (
                                _Inkling2DSparkRuntime(draft_model)
                            )
                        logger.info(
                            "Inkling2 DSpark spec-decode enabled for %s (draft=%s, mode=%s)",
                            self._model_name,
                            inkling2_mtp,
                            "batch_generator" if draft_model is None else "standalone",
                        )
                except Exception as e:
                    logger.error(
                        "Inkling2 DSpark drafter load failed for %s: %s",
                        self._model_name,
                        e,
                    )

        # DSpine parallel-drafter speculative decode (#1549)
        dspine_path = (
            getattr(self._model_settings, "dspine_drafter_path", None)
            if self._model_settings
            else None
        ) or getattr(scheduler_config, "dspine_drafter_path", "")
        if dspine_path:
            try:
                from ..model_auto_config import _detect_family_from_path
                from ..speculative.dspine import check
                from ..speculative.dspine.runtime import (
                    load_runtime as load_dspine_runtime,
                )

                family = _detect_family_from_path(self._model_name)
                _mcfg = getattr(self._model, "config", None)
                _moe = (
                    _mcfg.get("moe", False)
                    if isinstance(_mcfg, dict)
                    else bool(getattr(_mcfg, "moe", False))
                )
                is_moe = bool(_moe)
                elig = check(
                    family,
                    is_moe=is_moe,
                    draft_path=dspine_path,
                    alias=self._model_name,
                )
                if not elig.eligible:
                    logger.info(
                        "DSpine not eligible for %s: %s",
                        self._model_name,
                        getattr(elig, "reason", ""),
                    )
                else:
                    dspine_rt = await loop.run_in_executor(
                        # Same single-worker executor as the scheduler steps
                        # (#411 pattern, see DSpark note above).
                        self._model_load_executor,
                        lambda: load_dspine_runtime(
                            dspine_path,
                            self._engine.engine.scheduler.model,
                            block_size=getattr(
                                scheduler_config, "dspine_block_size", 16
                            )
                            or 16,
                        ),
                    )
                    self._engine.engine.scheduler._dspine_runtime = dspine_rt
                    logger.info(
                        "DSpine spec-decode enabled for %s (draft=%s, block_size=%d)",
                        self._model_name,
                        dspine_path,
                        dspine_rt.block_size,
                    )
            except Exception as e:
                logger.error(
                    "DSpine drafter load failed for %s: %s", self._model_name, e
                )

        self._loaded = True
        from ..scheduler.helpers import register_llm_engine

        register_llm_engine()
        logger.info(f"BatchedEngine loaded: {self._model_name}")

        # Pre-warm: run a 1-token forward on the load thread (same thread as
        # prefill/decode, #KV-0) so mx.compile graphs + Metal kernels JIT at
        # load time. Without this the first real request pays compilation on
        # its prefill (measured 438ms cold vs ~52ms warm — 8x penalty). Env
        # FUSION_MLX_PREWARM=0 disables; failures are non-fatal (optimization
        # only, must not block serving).
        if os.getenv("FUSION_MLX_PREWARM", "1") != "0":
            await self._prewarm(loop)

    async def _prewarm(self, loop) -> None:
        model = self._model
        tokenizer = self._tokenizer

        def _prewarm_sync():
            import time as _t

            import mlx.core as mx

            from ..scheduler.helpers import make_model_prompt_cache

            t0 = _t.perf_counter()
            try:
                ids = tokenizer.encode("hi", add_special_tokens=True)
                if not ids:
                    ids = [tokenizer.eos_token_id or 0]
                arr = mx.array([ids[:1]])
                cache = make_model_prompt_cache(model)
                model(arr, cache=cache)
                mx.eval([c.state for c in cache])
                dt = (_t.perf_counter() - t0) * 1000
                logger.info(
                    "prewarm: 1-token forward compiled in %.0fms (model=%s)",
                    dt,
                    self._model_name,
                )
            except Exception as e:
                logger.warning(
                    "prewarm skipped for %s (non-fatal): %s",
                    self._model_name,
                    e,
                )

        try:
            await loop.run_in_executor(self._model_load_executor, _prewarm_sync)
        except Exception as e:
            logger.warning("prewarm executor failed for %s: %s", self._model_name, e)

    async def stop(self) -> None:
        # P2-12 (#0909 audit): set _loaded=False first to close the window
        # where new requests see _loaded=True but _engine is already None.
        had_loaded = self._loaded
        self._loaded = False
        if self._engine:
            await self._engine.stop()
            if hasattr(self._engine, "engine") and self._engine.engine is not None:
                try:
                    await self._engine.engine.aclose()
                except Exception as e:
                    logger.warning(f"Error closing engine: {e}")
        # R-22 (#811): shut down the dedicated load executor on stop. start()
        # registered it in _immortal_mlx_executors "because closing an
        # MLX-Stream-bound thread can crash" — but VLMBatchedEngine.stop()
        # does exactly this shutdown(wait=False) on the same initializer
        # (_init_mlx_step_thread) and has never crashed, proving the concern
        # was overcautious. Without this, every LRU evict+reload of an LLM
        # left a zombie thread holding a thread-local Metal Stream +
        # CompilerCache, exhausting the thread/memory budget on long-running
        # multi-model servers.
        if self._model_load_executor is not None:
            try:
                from ..engine_core import _immortal_mlx_executors

                try:
                    _immortal_mlx_executors.remove(self._model_load_executor)
                except ValueError:
                    pass
                self._model_load_executor.shutdown(wait=False)
            except Exception as e:
                logger.warning("Error shutting down model load executor: %s", e)
            self._model_load_executor = None
        if self._model is not None:
            try:
                from ..speculative.inkling2.block_drafter import (
                    detach_inkling2_drafter,
                )

                detach_inkling2_drafter(self._model)
            except Exception as e:
                logger.warning("Error detaching Inkling2 drafter on stop: %s", e)
        if (
            self._engine is not None
            and getattr(self._engine, "engine", None) is not None
            and getattr(self._engine.engine, "scheduler", None) is not None
        ):
            sched = self._engine.engine.scheduler
            sched._inkling2_dspark_runtime = None
            sched._inkling2_dspark_state = None
        self._engine = None
        self._model = None
        self._tokenizer = None
        # P2-12: _loaded already set False at top of stop(); unregister
        # if it was True before we cleared it.
        if had_loaded:
            from ..scheduler.helpers import unregister_llm_engine

            unregister_llm_engine()

    def mark_dead(self, reason: str) -> None:
        # RT-07 (#0910 audit): delegate to inner EngineCore so the pool
        # evicts + reloads instead of serving with corrupt weights.
        if self._engine is not None and hasattr(self._engine, "engine"):
            inner = getattr(self._engine, "engine", None)
            if inner is not None and hasattr(inner, "mark_dead"):
                inner.mark_dead(reason)
                return
        logger.error("BatchedEngine mark_dead: no inner engine to mark: %s", reason)

    def is_running(self) -> bool:
        # #1409: liveness passthrough so EnginePool's get_engine fast path can
        # tell a running engine from a stopped-but-still-attached one.
        core = self._engine
        inner = getattr(core, "engine", None) if core is not None else None
        if inner is None:
            return False
        probe = getattr(inner, "is_running", None)
        return bool(probe()) if callable(probe) else True

    def is_dead(self) -> bool:
        # #1176 recovery bug: the poison guard (api/_guards.py) scans pool
        # entries with getattr(engine, "is_dead", None) to find the dead
        # engine for async unload. BatchedEngine had mark_dead but no
        # is_dead passthrough, so the scan saw NO dead engine, cleared the
        # poison flag, and every later request 503'd forever ("Poison flag
        # set but no dead engine found"). Delegate to the inner core the
        # same way mark_dead does.
        if self._engine is not None and hasattr(self._engine, "engine"):
            inner = getattr(self._engine, "engine", None)
            if inner is not None and hasattr(inner, "is_dead"):
                return bool(inner.is_dead())
        return False

    @property
    def dead_reason(self) -> str | None:
        if self._engine is not None and hasattr(self._engine, "engine"):
            inner = getattr(self._engine, "engine", None)
            if inner is not None and hasattr(inner, "dead_reason"):
                return inner.dead_reason
        return None

    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
    ) -> str:
        # AtomCode 专题优化: prompt hash 缓存层 避重渲染 (2026-07-19)
        # claude 多轮对话场景同 (messages[:N], tools, enable_thinking) 组合重复 Jinja 渲染,
        # 耗时随工具数线性增长. 用 (messages tuple, tools, kwargs) hash 做键, 命中跳重渲染
        cache_key = None
        if hasattr(self, "_template_cache") and self._template_cache is not None:
            try:
                cache_key = (
                    json.dumps(messages, ensure_ascii=False, sort_keys=True),
                    json.dumps(tools or [], ensure_ascii=False, sort_keys=True),
                    json.dumps(
                        chat_template_kwargs or {}, ensure_ascii=False, sort_keys=True
                    ),
                    bool(is_partial),
                )
                cached = self._template_cache.get(cache_key)
                if cached is not None:
                    self._template_cache.move_to_end(cache_key)
                    return cached
            except Exception:
                cache_key = None
        if hasattr(self._tokenizer, "apply_chat_template"):
            # P2-11 (#0909 audit): copy messages before template rendering
            # to prevent in-place mutation (insert system msg, pop partial key)
            # from accumulating duplicate system messages across multi-turn.
            messages = [dict(m) for m in messages]
            if (
                getattr(self._tokenizer, "tool_call_start", None)
                == _KIMI_TOOL_CALL_START
            ):
                # Issue #1694: rewrite client-issued OpenAI-style ids into the
                # canonical "functions.<name>:<idx>" shape so the model
                # imitates a form the kimi_k2 parser can actually parse.
                messages = _canonicalize_kimi_tool_call_ids(messages)
            if is_partial is None:
                from ..api.utils import detect_and_strip_partial

                is_partial = detect_and_strip_partial(messages)
            else:
                for msg in messages:
                    msg.pop("partial", None)
            template_kwargs = {
                "tokenize": False,
                "add_generation_prompt": not is_partial,
            }
            if is_partial:
                template_kwargs["continue_final_message"] = True
            if tools:
                from ..api.tool_calling import convert_tools_for_template

                template_kwargs["tools"] = convert_tools_for_template(tools)
            if self._enable_thinking is not None:
                template_kwargs["enable_thinking"] = self._enable_thinking
            if self._preserve_thinking is not None:
                template_kwargs["preserve_thinking"] = self._preserve_thinking
            if chat_template_kwargs:
                template_kwargs.update(chat_template_kwargs)
            # Ensure system message exists at start (skip for Inkling-2 which
            # handles system-less user prompts natively without +9 extra tokens).
            if not self._model_is_inkling2() and (
                not messages or messages[0].get("role") not in ("system", "developer")
            ):
                logger.warning(
                    "No system message at start, inserting. first_role=%s, total=%d",
                    messages[0].get("role", "empty") if messages else "empty",
                    len(messages),
                )
                messages.insert(
                    0, {"role": "system", "content": "You are a helpful assistant."}
                )
            try:
                result = self._tokenizer.apply_chat_template(
                    messages, **template_kwargs
                )
                # P3-05: OrderedDict LRU — move to end on insert, evict
                # oldest when at capacity (64) instead of silently dropping
                # new entries when full.
                if cache_key is not None and hasattr(self, "_template_cache"):
                    self._template_cache[cache_key] = result
                    self._template_cache.move_to_end(cache_key)
                    if len(self._template_cache) > 64:
                        self._template_cache.popitem(last=False)
                return result
            except Exception as e:
                if "system message" in str(e).lower():
                    logger.error(
                        "Template demands system message, retrying with fallback insert"
                    )
                    messages.insert(
                        0, {"role": "system", "content": "You are a helpful assistant."}
                    )
                    return self._tokenizer.apply_chat_template(
                        messages, **template_kwargs
                    )
                if isinstance(e, TypeError):
                    logger.warning(
                        "apply_chat_template TypeError: %s, kwargs_keys=%s — attempting surgical fallback preserving tools",
                        e,
                        list(template_kwargs.keys()),
                    )
                    fallback_kwargs = dict(template_kwargs)
                    if chat_template_kwargs:
                        for key in chat_template_kwargs:
                            fallback_kwargs.pop(key, None)
                    for key in ("enable_thinking", "preserve_thinking"):
                        fallback_kwargs.pop(key, None)
                    if fallback_kwargs != template_kwargs:
                        try:
                            result = self._tokenizer.apply_chat_template(
                                messages, **fallback_kwargs
                            )
                            logger.info(
                                "Surgical fallback OK: len=%d, has_tools=%s",
                                len(result),
                                "tools" in fallback_kwargs,
                            )
                            return result
                        except TypeError:
                            logger.warning(
                                "Surgical fallback still failed, stripping tools as last resort"
                            )
                            fallback_kwargs.pop("tools", None)
                            return self._tokenizer.apply_chat_template(
                                messages, **fallback_kwargs
                            )
                    logger.warning(
                        "Surgical fallback unavailable (no strippable kwargs), "
                        "dropping tools and re-rendering — tool definitions will "
                        "be invisible to the model for this prompt"
                    )
                    template_kwargs.pop("tools", None)
                    template_kwargs.pop("enable_thinking", None)
                    template_kwargs.pop("preserve_thinking", None)
                    return self._tokenizer.apply_chat_template(
                        messages, **template_kwargs
                    )
                logger.error(
                    "apply_chat_template failed: %s, roles=%s",
                    e,
                    [m.get("role") for m in messages[:3]],
                )
                raise
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            return prompt + "\nassistant:"

    def count_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
    ) -> int:
        messages = self._preprocess_messages(messages)
        messages = self._sort_system_first(messages)
        messages = _maybe_inject_core_prompt(messages)
        template_tools = None
        if tools:
            from ..api.tool_calling import convert_tools_for_template

            template_tools = convert_tools_for_template(tools)
        prompt = self._apply_chat_template(
            messages,
            template_tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
        )
        return len(self._tokenizer.encode(prompt))

    async def generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        if not self._loaded:
            await self.start()
        # Fallback when max_tokens is None (clients that omit it). Without
        # this the mlx_lm BatchGenerator receives None and crashes with
        # "'>=' not supported between int and NoneType".
        if not max_tokens or max_tokens <= 0:
            from ..config import get_config

            max_tokens = get_config().default_max_tokens
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            xtc_probability=kwargs.get("xtc_probability", 0.0),
            xtc_threshold=kwargs.get("xtc_threshold", 0.1),
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=kwargs.get("frequency_penalty", 0.0),
            stop=stop or [],
            min_tokens=kwargs.get("min_tokens", 0),
            thinking_budget=kwargs.get("thinking_budget"),
            compiled_grammar=kwargs.get("compiled_grammar"),
            seed=kwargs.get("seed"),
            # #1756: OpenAI logprobs pass-through; default False keeps the
            # scheduler discarding per-token vectors (~800KB/response).
            logprobs=bool(kwargs.get("logprobs", False)),
            top_logprobs=kwargs.get("top_logprobs"),
        )
        _t0 = time.perf_counter()
        request_namespace = kwargs.pop("cache_namespace", "default")
        output = await self._engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            has_tools=bool(kwargs.pop("has_tools", False)),
            priority=int(kwargs.pop("priority", 0) or 0),
            cache_namespace=request_namespace,
            adapter_cache_identity=self._adapter_cache_identity,
            tenant_id=kwargs.pop("tenant_id", None),
            prefix_id=kwargs.pop("prefix_id", None),
            prefix_tokens=kwargs.pop("prefix_tokens", None),
            **(
                {"kv_branch": kwargs.pop("kv_branch")}
                if kwargs.get("kv_branch")
                else {}
            ),
            # #2101 Gap 2: steer-in-place epoch cancellation keys.
            session_id=kwargs.pop("session_id", None),
            epoch_id=kwargs.pop("epoch_id", None),
        )
        from ..api.utils import clean_special_tokens

        _elapsed = time.perf_counter() - _t0
        # Decode-span rate (#1692): exclude queue + prefill from the window so
        # the metric matches industry convention (decode-only tok/s) instead
        # of underreporting by the TTFT fraction.
        _ttft_out = getattr(output, "time_to_first_token", None)
        _span = (
            _elapsed - _ttft_out if _ttft_out and 0 < _ttft_out < _elapsed else _elapsed
        )
        _tok_s = (
            output.completion_tokens / _span
            if _span > 0 and output.completion_tokens
            else 0.0
        )
        text = clean_special_tokens(output.output_text)
        return GenerationOutput(
            text=text,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
            finish_reason=output.finish_reason,
            tool_calls=output.tool_calls,
            cached_tokens=output.cached_tokens,
            cached_prefix_tokens=getattr(output, "cached_prefix_tokens", 0),
            prefix_id=getattr(output, "prefix_id", None),
            logprobs=_host_logprobs(output.logprobs),
            new_token_ids=output.new_token_ids,
            generation_tokens_per_second=_tok_s,
            time_to_first_token=getattr(output, "time_to_first_token", None),
            model_load_duration=self._model_load_duration,
            cache_namespace=getattr(output, "cache_namespace", request_namespace),
        )

    async def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        if not self._loaded:
            await self.start()
        # Fallback when max_tokens is None (clients that omit it). Without
        # this the mlx_lm BatchGenerator receives None and crashes with
        # "'>=' not supported between int and NoneType".
        if not max_tokens or max_tokens <= 0:
            from ..config import get_config

            max_tokens = get_config().default_max_tokens
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            xtc_probability=kwargs.get("xtc_probability", 0.0),
            xtc_threshold=kwargs.get("xtc_threshold", 0.1),
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=kwargs.get("frequency_penalty", 0.0),
            stop=stop or [],
            min_tokens=kwargs.get("min_tokens", 0),
            thinking_budget=kwargs.get("thinking_budget"),
            compiled_grammar=kwargs.get("compiled_grammar"),
            seed=kwargs.get("seed"),
            # #1756: OpenAI logprobs pass-through; default False keeps the
            # scheduler discarding per-token vectors (~800KB/response).
            logprobs=bool(kwargs.get("logprobs", False)),
            top_logprobs=kwargs.get("top_logprobs"),
        )
        specprefill_kwargs = {}
        if kwargs.get("specprefill") is not None:
            specprefill_kwargs["specprefill"] = kwargs.pop("specprefill")
        if kwargs.get("specprefill_keep_pct") is not None:
            specprefill_kwargs["specprefill_keep_pct"] = kwargs.pop(
                "specprefill_keep_pct"
            )
        if kwargs.get("specprefill_threshold") is not None:
            specprefill_kwargs["specprefill_threshold"] = kwargs.pop(
                "specprefill_threshold"
            )
        if kwargs.get("specprefill_system_end") is not None:
            specprefill_kwargs["specprefill_system_end"] = kwargs.pop(
                "specprefill_system_end"
            )
        # LSA decode-time repair quota (#1707): forwarded per request when
        # the API surface sends lsa_repair_pages; absent/None keeps default 0.
        lsa_repair_kwargs = {}
        if kwargs.get("lsa_repair_pages") is not None:
            lsa_repair_kwargs["lsa_repair_pages"] = int(kwargs.pop("lsa_repair_pages"))

        # Request priority (lower int = higher priority, matches
        # Request.priority). Forwarded so admission AND chunked prefill
        # ordering honor it; absent keeps default 0.
        priority_kwargs = {}
        if kwargs.get("priority") is not None:
            priority_kwargs["priority"] = int(kwargs.pop("priority"))

        # #2101 Gap 2: steer-in-place epoch cancellation keys. Forwarded so
        # admission aborts the prior epoch of the same session.
        epoch_kwargs = {}
        if kwargs.get("session_id") is not None:
            epoch_kwargs["session_id"] = kwargs.pop("session_id")
        if kwargs.get("epoch_id") is not None:
            epoch_kwargs["epoch_id"] = int(kwargs.pop("epoch_id"))

        # Disconnect KV resume: optional externally-loaded KV checkpoint
        # (from kv_resume.load_resumable_kv) seeds the request so the
        # cached tail skips prefill. Popped here and forwarded to
        # add_request; absent on the normal path.
        resume_kwargs = {}
        if kwargs.get("resume_prompt_cache") is not None:
            resume_kwargs["resume_prompt_cache"] = kwargs.pop("resume_prompt_cache")
        if kwargs.get("resume_cached_tokens"):
            resume_kwargs["resume_cached_tokens"] = int(
                kwargs.pop("resume_cached_tokens")
            )

        engine = self._engine
        # M9 (#1645): honor the API-level request id (chatcmpl-*) so
        # scheduler.requests is addressable by the id clients see.
        # Absent → scheduler generates its internal uuid4 as before.
        request_namespace = kwargs.pop("cache_namespace", "default")
        request_id = await engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            streaming=True,
            has_tools=bool(kwargs.pop("has_tools", False)),
            request_id=kwargs.pop("request_id", None),
            **specprefill_kwargs,
            **lsa_repair_kwargs,
            **priority_kwargs,
            **resume_kwargs,
            **epoch_kwargs,
            prefix_id=kwargs.pop("prefix_id", None),
            cache_namespace=request_namespace,
            adapter_cache_identity=self._adapter_cache_identity,
            tenant_id=kwargs.pop("tenant_id", None),
            prefix_tokens=kwargs.pop("prefix_tokens", None),
            **(
                {"kv_branch": kwargs.pop("kv_branch")}
                if kwargs.get("kv_branch")
                else {}
            ),
        )
        finished_normally = False
        _t0 = time.perf_counter()
        _ttft: float | None = None
        _t_first: float | None = None
        try:
            async for output in engine.stream_outputs(request_id):
                # Per-token delta: must NOT strip, otherwise the leading space
                # carried by BPE tokens (e.g. " world") is dropped from every
                # delta and streamed text collapses ("Hello world" -> "Helloworld").
                from ..api.utils import (
                    clean_special_tokens,
                    remove_special_tokens_preserve_whitespace,
                )

                text = remove_special_tokens_preserve_whitespace(output.new_text)
                if output.finished:
                    finished_normally = True
                # full_text: accumulated full text for fallback tool-call parsing.
                # stream_chat runs _fallback_parse_tool_calls at finish using
                # gen.text; if gen.text is only the last delta (e.g. last token)
                # the parser cannot see the full XML tool-call block
                # and tool_calls stays empty (issue #203). Non-streaming generate
                # and the kv_handoff path both use output.output_text here.
                # new_text stays the per-token delta so streamed content is intact.
                # Callers: stream_chat -> _fallback_parse_tool_calls(gen.text)
                # Schema: GenerationOutput.text=full_text, new_text=per-token delta
                # User instruction: "修复所有issue和pr，merge到main"
                if output.finished and output.output_text:
                    full_text = clean_special_tokens(output.output_text)
                    logger.debug(
                        "[stream_generate] request=%s finished full_text_len=%d "
                        "for tool-call fallback",
                        request_id,
                        len(full_text),
                    )
                else:
                    full_text = ""
                _now = time.perf_counter()
                if _ttft is None:
                    _ttft = _now - _t0
                if _t_first is None and output.completion_tokens:
                    _t_first = _now
                # Decode-span rate (#1692): window starts at the first output
                # carrying tokens, so queue + prefill wait are excluded and the
                # metric matches decode-only tok/s convention. Fall back to the
                # cumulative window when the span is still zero (same-instant
                # first chunk) so per-chunk usage never reports a fake 0.0.
                _span = _now - _t_first if _t_first is not None else 0.0
                if _span <= 0:
                    _span = _now - _t0
                _tok_s = (
                    output.completion_tokens / _span
                    if _span > 0 and output.completion_tokens
                    else 0.0
                )
                yield GenerationOutput(
                    text=full_text,
                    new_text=text,
                    prompt_tokens=output.prompt_tokens,
                    completion_tokens=output.completion_tokens,
                    finished=output.finished,
                    finish_reason=output.finish_reason,
                    tool_calls=output.tool_calls,
                    cached_tokens=output.cached_tokens,
                    cached_prefix_tokens=getattr(output, "cached_prefix_tokens", 0),
                    prefix_id=getattr(output, "prefix_id", None),
                    cache_namespace=getattr(
                        output, "cache_namespace", request_namespace
                    ),
                    logprobs=_host_logprobs(output.logprobs),
                    new_token_ids=output.new_token_ids,
                    time_to_first_token=_ttft,
                    generation_tokens_per_second=_tok_s,
                    model_load_duration=self._model_load_duration,
                )
        except GeneratorExit:
            logger.info(f"[stream_generate] GeneratorExit for request {request_id}")
        finally:
            if not finished_normally:
                await engine.abort_request(request_id)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        request_namespace = kwargs.get("cache_namespace", "default")
        if not self._loaded:
            await self.start()
        messages = self._preprocess_messages(messages)
        messages = self._sort_system_first(messages)
        messages = _maybe_inject_core_prompt(messages)
        template_tools = None
        if tools:
            from ..api.tool_calling import convert_tools_for_template

            template_tools = convert_tools_for_template(tools)
        ct_kwargs = kwargs.pop("chat_template_kwargs", None)
        partial = kwargs.pop("is_partial", None)
        prompt = self._apply_chat_template(
            messages, template_tools, chat_template_kwargs=ct_kwargs, is_partial=partial
        )
        prefill_only = kwargs.pop("prefill_only", False)
        kv_handoff = kwargs.pop("kv_handoff", None)
        if prefill_only:
            sampling_params = SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                stop=kwargs.pop("stop", []),
            )
            result = await self._engine.prefill(prompt, sampling_params)
            return GenerationOutput(
                text="",
                prompt_tokens=0,
                completion_tokens=0,
                finish_reason=None,
                tool_calls=[],
                cached_tokens=0,
                kv_state=result.get("kv_state", {}),
                cache_namespace=request_namespace,
            )
        if kv_handoff is not None:
            sampling_params = SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                stop=kwargs.pop("stop", []),
            )
            token_ids = self._tokenizer.encode(prompt)
            ro = await self._engine.decode_with_handoff(
                token_ids, sampling_params, kv_handoff.kv_buffers
            )
            from ..api.utils import clean_special_tokens

            return GenerationOutput(
                text=clean_special_tokens(ro.output_text),
                prompt_tokens=ro.prompt_tokens,
                completion_tokens=ro.completion_tokens,
                finish_reason=ro.finish_reason,
                tool_calls=ro.tool_calls,
                cached_tokens=ro.cached_tokens,
                cache_namespace=getattr(ro, "cache_namespace", request_namespace),
            )
        gen = await self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            # #1638: tools presence marks the request as a tool-call decision
            # for spec-accept telemetry (dtypes: plain/tool).
            has_tools=bool(tools),
            **kwargs,
        )
        if tools and not gen.tool_calls:
            gen = _fallback_parse_tool_calls(gen, self._tokenizer, tools)
        # Non-streaming path bypasses the output router, so reasoning tags
        # (e.g. Qwen3's chat-template-injected "Here's a thinking process:"
        # preamble) leak into gen.text and consume the token budget without
        # producing a real answer. Strip them via the configured reasoning
        # parser so gen.text is the final content (see reasoning/__init__.py).
        gen = _apply_reasoning_parser(
            gen, self._model_settings, ct_kwargs, self._model_name
        )
        return gen

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        if not self._loaded:
            await self.start()
        messages = self._preprocess_messages(messages)
        messages = self._sort_system_first(messages)
        messages = _maybe_inject_core_prompt(messages)
        template_tools = None
        if tools:
            from ..api.tool_calling import convert_tools_for_template

            template_tools = convert_tools_for_template(tools)
        ct_kwargs = kwargs.pop("chat_template_kwargs", None)
        partial = kwargs.pop("is_partial", None)
        prompt = self._apply_chat_template(
            messages, template_tools, chat_template_kwargs=ct_kwargs, is_partial=partial
        )

        kv_handoff = kwargs.pop("kv_handoff", None)
        prefill_only = kwargs.pop("prefill_only", False)
        # Disconnect KV resume kwargs (forwarded to stream_generate).
        resume_prompt_cache = kwargs.pop("resume_prompt_cache", None)
        resume_cached_tokens = kwargs.pop("resume_cached_tokens", 0)
        if prefill_only:
            # prefill_only on streaming path: yield single result from non-streaming
            result = await self.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                tools=tools,
                prefill_only=True,
                **kwargs,
            )
            yield result
            return
        if kv_handoff is not None:
            # Decode with handoff — stream outputs
            sampling_params = SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                stop=[],
                min_tokens=kwargs.get("min_tokens", 0),
            )
            token_ids = self._tokenizer.encode(prompt)
            # M9 (#1645): honor the API-level request id (chatcmpl-*) so
            # scheduler.requests is addressable by the id clients see.
            # Absent → scheduler generates its internal uuid4 as before.
            request_id = await self._engine.add_request(
                prompt=token_ids,
                sampling_params=sampling_params,
                request_id=kwargs.pop("request_id", None),
                prefix_id=kwargs.pop("prefix_id", None),
                cache_namespace=kwargs.get("cache_namespace", "default"),
                adapter_cache_identity=self._adapter_cache_identity,
                tenant_id=kwargs.pop("tenant_id", None),
                prefix_tokens=kwargs.pop("prefix_tokens", None),
            )
            self._engine.scheduler.import_kv_state(request_id, kv_handoff.kv_buffers)
            # P1-06 (#0909 audit): mirror stream_generate's abort guard —
            # without try/finally a GeneratorExit (client disconnect) or
            # mid-stream exception leaves the request resident in the
            # scheduler and the imported KV state leaks.
            finished_normally = False
            _t0 = time.perf_counter()
            _ttft: float | None = None
            _t_first: float | None = None
            try:
                async for output in self._engine.stream_outputs(request_id):
                    from ..api.utils import clean_special_tokens

                    text = clean_special_tokens(output.output_text)
                    if output.finished:
                        finished_normally = True
                    _now = time.perf_counter()
                    if _ttft is None:
                        _ttft = _now - _t0
                    if _t_first is None and output.completion_tokens:
                        _t_first = _now
                    # Decode-span rate (#1692): window starts at the first
                    # output carrying tokens (excludes queue + prefill). Fall
                    # back to the cumulative window while the span is still
                    # zero so per-chunk usage never reports a fake 0.0.
                    _span = _now - _t_first if _t_first is not None else 0.0
                    if _span <= 0:
                        _span = _now - _t0
                    _tok_s = (
                        output.completion_tokens / _span
                        if _span > 0 and output.completion_tokens
                        else 0.0
                    )
                    yield GenerationOutput(
                        text=text,
                        new_text=output.new_text,
                        prompt_tokens=output.prompt_tokens,
                        completion_tokens=output.completion_tokens,
                        finished=output.finished,
                        finish_reason=output.finish_reason,
                        tool_calls=output.tool_calls,
                        cached_tokens=output.cached_tokens,
                        cached_prefix_tokens=getattr(output, "cached_prefix_tokens", 0),
                        prefix_id=getattr(output, "prefix_id", None),
                        logprobs=_host_logprobs(output.logprobs),
                        new_token_ids=output.new_token_ids,
                        time_to_first_token=_ttft,
                        generation_tokens_per_second=_tok_s,
                        model_load_duration=self._model_load_duration,
                        cache_namespace=getattr(
                            output,
                            "cache_namespace",
                            kwargs.get("cache_namespace", "default"),
                        ),
                    )
            except GeneratorExit:
                logger.info(
                    "[stream_chat kv_handoff] GeneratorExit for request %s",
                    request_id,
                )
            finally:
                if not finished_normally:
                    await self._engine.abort_request(request_id)
            return

        # SpecPrefill system_end
        specprefill_model_enabled = (
            getattr(self._model_settings, "specprefill_enabled", False)
            if self._model_settings
            else False
        )
        if specprefill_model_enabled and kwargs.get("specprefill") is not False:
            non_system = [
                m for m in messages if m.get("role") not in ("system", "developer")
            ]
            if len(non_system) < len(messages) and non_system:
                try:
                    non_system_prompt = self._apply_chat_template(
                        non_system, template_tools, chat_template_kwargs=ct_kwargs
                    )
                    full_tokens = len(self._tokenizer.encode(prompt))
                    non_system_tokens = len(self._tokenizer.encode(non_system_prompt))
                    system_end = full_tokens - non_system_tokens
                    if system_end > 0:
                        kwargs["specprefill_system_end"] = system_end
                except Exception as e:
                    logger.debug(f"SpecPrefill: system_end calc failed: {e}")

        # 流式增量中抑制原始工具调用标记 (Qwen taught format 会在 delta 里
        # 透传 "<function=...>...</function>" markup, finish 时虽解析为
        # tool_use 块, 但已发出的 text 增量无法撤回). 按请求建抑制器,
        # feed 每个 delta, finish 时 flush 余量.
        suppressor = None
        if tools:
            from ..api.tool_calling import ToolCallStreamFilter

            suppressor = ToolCallStreamFilter(self._tokenizer)
        async for output in self.stream_generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            resume_prompt_cache=resume_prompt_cache,
            resume_cached_tokens=resume_cached_tokens,
            # #1638: tools presence marks the request as a tool-call decision
            # for spec-accept telemetry (dtypes: plain/tool).
            has_tools=bool(tools),
            **kwargs,
        ):
            if suppressor is not None and output.new_text:
                delta = suppressor.feed(output.new_text)
                if output.finished:
                    delta += suppressor.finish()
                if delta != output.new_text:
                    output.new_text = delta
            if output.finished and tools and not output.tool_calls:
                output = _fallback_parse_tool_calls(output, self._tokenizer, tools)
            yield output

    def get_stats(self) -> dict[str, Any]:
        return self.get_enginecore_stats("batched")

    def get_stats_snapshot(self) -> dict[str, Any]:
        # Lock-free snapshot for the /metrics render path — see
        # EngineCore.get_stats_snapshot. Never blocks behind a long
        # prefill/decode step, unlike get_stats().
        inner_wrapper = getattr(self._engine, "engine", None)
        if inner_wrapper is not None:
            snap = getattr(inner_wrapper, "get_stats_snapshot", None)
            if callable(snap):
                return snap()
        return {}

    def get_cache_stats(self) -> dict[str, Any] | None:
        return self.get_enginecore_cache_stats()

    async def score_completion(self, prompt: str, completion: str) -> dict[str, Any]:
        # #1779: teacher-forced scoring of a GIVEN completion span against
        # the loaded model (fusion-trainer #128 reverse-KL term). Reuses
        # training.compute_logprob verbatim — single forward pass over
        # prompt+completion, log_softmax gathered at predicting positions.
        # Runs on the engine's own executor with the scheduler's stream
        # pinned (#1770 lesson: never run MLX ops on a foreign thread
        # without an explicit mx.stream context). Not routed through the
        # scheduler batch — a standalone forward, so repeated calls on the
        # same input are bitwise deterministic in isolation.
        if self._model is None or self._tokenizer is None:
            raise RuntimeError(
                "engine not loaded: score_completion requires a loaded model"
            )
        scheduler = getattr(self._engine, "engine", None)
        scheduler = getattr(scheduler, "scheduler", None) if scheduler else None
        stream = getattr(scheduler, "_stream", None)

        def _score():
            # Resolve via sys.modules so the conftest mlx.core mock (and
            # unit-test fakes) are honored; fall back to a real import.
            import sys

            mx = sys.modules.get("mlx.core") or __import__("mlx.core")

            prompt_ids = self._tokenizer.encode(prompt)
            completion_ids = self._tokenizer.encode(completion)
            if not completion_ids:
                raise ValueError("completion tokenized to zero tokens")
            from ..training.logprob import compute_logprob

            if stream is not None:
                with mx.stream(stream):
                    total, n, per_token = compute_logprob(
                        self._model, prompt_ids, completion_ids
                    )
            else:
                total, n, per_token = compute_logprob(
                    self._model, prompt_ids, completion_ids
                )
            logger.info(
                "score_completion: prompt=%d tok completion=%d tok sum_logprob=%.6f",
                len(prompt_ids),
                len(completion_ids),
                total,
            )
            return total, n, per_token

        loop = asyncio.get_running_loop()
        total, n, per_token = await loop.run_in_executor(
            self._engine._mlx_executor, _score
        )
        return {
            "logprob": total,
            "token_count": n,
            "per_token": per_token,
        }
