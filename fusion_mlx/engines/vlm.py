# SPDX-License-Identifier: Apache-2.0
"""VLM (Vision-Language Model) engine with continuous batching."""

import asyncio
import copy
import logging
import os
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx

from ..engine_core import (
    AsyncEngineCore,
    EngineConfig,
    _init_mlx_step_thread,
    get_executor,
)
from ..models.vlm import VLMModelAdapter
from ..utils.image import (
    compute_image_hash,
    compute_per_image_hashes,
    extract_images_from_messages,
)
from ..utils.video import (
    DEFAULT_FPS,
    MAX_FRAMES,
    compute_video_hash,
    extract_video_frames_smart,
    process_video_input,
    save_frames_to_temp,
)
from .base import (
    BaseEngine,
    GenerationOutput,
    _apply_reasoning_parser,
    _fallback_parse_tool_calls,
)
from .batched import _host_logprobs

logger = logging.getLogger(__name__)


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


_VLM_SANITIZE_PATCHED = False
_VLM_ORIGINAL_SANITIZES: dict = {}


def _patch_vlm_sanitize():
    """Monkey-patch mlx_vlm model sanitize() to guard RMSNorm +1.0 shift.

    Upstream bug (mlx-vlm): qwen3_5/qwen3_5_moe/minicpmv4_6 sanitize()
    unconditionally adds 1.0 to RMSNorm weights.  The correct behaviour
    (matching mlx_lm) is to only shift when the checkpoint stores
    gamma-1 (indicated by MTP weights or unsanitized conv1d axes).

    See: https://github.com/Blaizzy/mlx-vlm/issues/1548
    """
    global _VLM_SANITIZE_PATCHED
    if _VLM_SANITIZE_PATCHED:
        return

    _AFFECTED_MODELS = ("qwen3_5", "qwen3_5_moe", "minicpmv4_6")

    for model_name in _AFFECTED_MODELS:
        try:
            mod = __import__(
                f"mlx_vlm.models.{model_name}.{model_name}", fromlist=["Model"]
            )
            cls = getattr(mod, "Model", None)
            if cls is None or not hasattr(cls, "sanitize"):
                continue

            # The fusion_mlx MTP sanitize patch (patches/mlx_vlm_mtp) already
            # decides the norm shift per checkpoint. Wrapping it here would
            # subtract 1.0 from norms that patch deliberately left unshifted
            # (a no-MTP checkpoint loaded after the MTP patch was applied in
            # the same process) and corrupt every RMSNorm weight.
            if getattr(cls.sanitize, "_fusion_mlx_mtp_vlm_sanitize", False):
                logger.debug(
                    "VLM sanitize guard skipped for %s: MTP-aware sanitize "
                    "already installed",
                    model_name,
                )
                continue

            if cls in _VLM_ORIGINAL_SANITIZES:
                original = _VLM_ORIGINAL_SANITIZES[cls]
            else:
                original = cls.sanitize
                _VLM_ORIGINAL_SANITIZES[cls] = original

            def _make_patched(orig):
                def _safe_sanitize(self, weights):
                    has_mtp = any("mtp." in k for k in weights)
                    has_unsanitized_conv1d = any(
                        "conv1d.weight" in k and v.shape[-1] != 1
                        for k, v in weights.items()
                    )
                    should_shift = has_mtp or has_unsanitized_conv1d
                    result = orig(self, weights)
                    if should_shift:
                        return result
                    norm_keys = (
                        ".input_layernorm.weight",
                        ".post_attention_layernorm.weight",
                        "model.norm.weight",
                        ".q_norm.weight",
                        ".k_norm.weight",
                    )
                    undo_count = 0
                    for k, v in result.items():
                        if any(k.endswith(s) for s in norm_keys) and v.ndim == 1:
                            result[k] = v - 1.0
                            undo_count += 1
                    if undo_count:
                        logger.info(
                            "VLM sanitize: undid incorrect +1.0 on %d norm weights "
                            "(checkpoint has no MTP/unsanitized-conv1d)",
                            undo_count,
                        )
                    return result

                return _safe_sanitize

            cls.sanitize = _make_patched(original)
            logger.debug("Patched mlx_vlm sanitize for %s", model_name)
        except (ImportError, AttributeError) as exc:
            logger.debug("No sanitize patch needed for %s: %s", model_name, exc)

    _VLM_SANITIZE_PATCHED = True


OCR_MODEL_TYPES = {"deepseekocr", "deepseekocr_2", "dots_ocr", "glm_ocr"}

OCR_MODEL_PROMPTS: dict[str, str] = {
    "deepseekocr": "Convert the document to markdown.",
    "deepseekocr_2": "Convert the document to markdown.",
    "dots_ocr": "Convert this page to clean Markdown while preserving reading order.",
    "glm_ocr": "Text Recognition:",
}

OCR_EXTRA_STOP_SEQUENCES = ["<|user|>", "##", "\n", "<|endofassistant|>"]

OCR_MODEL_GENERATION_DEFAULTS: dict[str, dict[str, Any]] = {
    "glm_ocr": {"temperature": 0.0, "repetition_penalty": 1.1, "max_tokens": 4096},
    "deepseekocr": {"temperature": 0.0, "max_tokens": 8192},
    "deepseekocr_2": {"temperature": 0.0, "max_tokens": 8192},
    "dots_ocr": {"temperature": 0.0, "max_tokens": 8192},
}

_SINGLE_IMAGE_ONLY = {
    "llava_next",
    "llava-qwen2",
    "bunny-llama",
    "paligemma",
    "multi_modality",
    "mllama",
}

_QWEN_VISION_MODELS = {
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen2_vl",
    "qwen2_5_vl",
}


class VLMBatchedEngine(BaseEngine):
    """VLM engine with continuous batching, tiered KV cache, and vision feature caching."""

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
    ):
        super().__init__()
        self._model_name = model_name
        self._trust_remote_code = trust_remote_code
        self._scheduler_config = scheduler_config
        self._stream_interval = stream_interval
        self._enable_thinking = enable_thinking
        self._preserve_thinking = preserve_thinking
        self._model_settings = model_settings
        self._prefill_eviction_callback = prefill_eviction_callback

        self._vlm_model = None
        self._processor = None
        self._tokenizer = None
        self._adapter = None
        self._engine = None
        self._vlm_load_executor = None
        self._loaded = False
        # G-6 (#0912 audit): model load duration, stamped on every
        # GenerationOutput so the API usage layer can report it.
        # Mirrors BatchedEngine._model_load_duration.
        self._model_load_duration: float | None = None
        self._vision_cache = None
        self._vision_cache_enabled = True
        self._grammar_compiler = None
        self._grammar_compiler_init_attempted = False
        self._vlm_mtp_drafter = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def is_mllm(self) -> bool:
        return True

    @property
    def model_type(self) -> str | None:
        if self._vlm_model is not None and hasattr(self._vlm_model, "config"):
            cfg = self._vlm_model.config
            if hasattr(cfg, "model_type"):
                return cfg.model_type
        return None

    @property
    def is_ocr_model(self) -> bool:
        return (self.model_type or "") in OCR_MODEL_TYPES

    @property
    def prefix_cache_enabled(self) -> bool:
        if self._engine is None:
            return False
        try:
            return self._engine.engine.scheduler.block_aware_cache is not None
        except AttributeError:
            return False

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
                self._tokenizer, self._vlm_model
            )
            logger.info("GrammarCompiler initialized for %s", self._model_name)
        except Exception as e:
            logger.info("GrammarCompiler init failed for %s: %s", self._model_name, e)
        return self._grammar_compiler

    @property
    def message_extractor(self):
        try:
            from ..parsers.output_parser import detect_message_extractor

            model_config = getattr(self._vlm_model, "config", None)
            return detect_message_extractor(self._model_name, model_config)
        except Exception:
            return None

    @property
    def supports_tool_calling(self) -> bool:
        return bool(getattr(self._tokenizer, "has_tool_calling", False))

    def set_vlm_mtp_drafter(self, drafter: Any) -> None:
        self._vlm_mtp_drafter = drafter
        if self._engine is not None:
            try:
                scheduler = self._engine.engine.scheduler
                block_size = None
                if self._model_settings:
                    block_size = getattr(
                        self._model_settings, "vlm_mtp_draft_block_size", None
                    )
                if hasattr(scheduler, "set_vlm_mtp_drafter"):
                    scheduler.set_vlm_mtp_drafter(drafter, draft_block_size=block_size)
            except Exception as e:
                logger.warning("Failed to set VLM MTP drafter on scheduler: %s", e)

    @property
    def vlm_mtp_drafter(self) -> Any | None:
        return self._vlm_mtp_drafter

    def _inject_tool_calling(self, tokenizer) -> None:
        chat_template = getattr(tokenizer, "chat_template", None)
        if not chat_template:
            return
        try:
            from mlx_vlm.tool_parsers import (
                _infer_tool_parser,
                load_tool_module,
            )

            # mlx-lm 0d4d3d04f changed _infer_tool_parser to take the
            # tokenizer object (it reads tokenizer.chat_template itself);
            # older builds took the template string and fail on an object
            # with TypeError. Try object first, fall back to the string.
            try:
                tool_parser_type = _infer_tool_parser(tokenizer)
            except (AttributeError, TypeError):
                tool_parser_type = _infer_tool_parser(chat_template)
            if tool_parser_type is None:
                return
            try:
                tool_module = load_tool_module(tool_parser_type)
            except ImportError:
                logger.warning("VLM tool parser module not found: %s", tool_parser_type)
                return
        except ImportError:
            try:
                import importlib

                from mlx_lm.tokenizer_utils import (
                    _infer_tool_parser as _mlx_lm_infer,
                )
            except ImportError:
                return
            try:
                tool_parser_type = _mlx_lm_infer(tokenizer)
            except (AttributeError, TypeError):
                tool_parser_type = _mlx_lm_infer(chat_template)
            if tool_parser_type is None:
                return
            try:
                tool_module = importlib.import_module(
                    f"mlx_lm.tool_parsers.{tool_parser_type}"
                )
            except ImportError:
                logger.warning("VLM tool parser module not found: %s", tool_parser_type)
                return

        tool_call_start = tool_module.tool_call_start
        tool_call_end = tool_module.tool_call_end
        vocab = tokenizer.get_vocab()
        if (tool_call_start and tool_call_start not in vocab) or (
            tool_call_end and tool_call_end not in vocab
        ):
            return
        tokenizer.has_tool_calling = True
        tokenizer.tool_call_start = tool_call_start
        tokenizer.tool_call_end = tool_call_end
        tokenizer.tool_parser = tool_module.parse_tool_call
        logger.info("VLM tool calling enabled: parser=%s", tool_parser_type)

    async def start(self) -> None:
        if self._loaded:
            return

        # #1342: pre-load patches must run before mlx_vlm imports the model
        # classes and weights; the _mlx_compat shim is already installed at
        # fusion_mlx package import (scheduler/__init__.py). This run order
        # also puts the MTP-aware Model.sanitize patch underneath the
        # RMSNorm +1.0 guard installed by _patch_vlm_sanitize below.
        from ..utils.model_loading import maybe_apply_pre_load_patches

        maybe_apply_pre_load_patches(
            self._model_name,
            model_settings=self._model_settings,
            for_vlm=True,
        )

        _patch_vlm_sanitize()

        from mlx_vlm.utils import load as vlm_load

        def _load_vlm_sync():
            start = time.monotonic()
            logger.info("Loading VLM model: %s", self._model_name)
            from ..engine.gguf_guard import assert_not_gguf

            assert_not_gguf(self._model_name, engine_kind="VLM")
            from ..utils.model_loading import load_with_gpu_timeout_retry

            model, processor = load_with_gpu_timeout_retry(
                vlm_load,
                self._model_name,
                trust_remote_code=self._trust_remote_code,
            )
            elapsed = time.monotonic() - start
            self._model_load_duration = elapsed
            # Estimate model size
            try:
                from mlx.utils import tree_flatten

                params = tree_flatten(model.parameters())
                total_bytes = sum(arr.size * arr.itemsize for _, arr in params)
            except Exception:
                total_bytes = 0
            size_str = _human_size(total_bytes)
            logger.info(
                "VLM model loaded in %.1fs | %s | %s",
                elapsed,
                size_str,
                self._model_name,
            )
            return model, processor

        loop = asyncio.get_running_loop()
        # VLM model load MUST run on a single-worker MLX executor whose
        # initializer binds generation_stream (and mlx_vlm.generate.
        # generation_stream) to the worker thread's default stream. MLX
        # 0.31.3+ binds model weights to the stream of the thread that
        # first touches them; loading on get_executor("io") (max_workers=2,
        # no _init_mlx_step_thread) bound weights to an io-worker thread's
        # stream, while vision-prep + prefill run on the engine's own
        # mlx_executor (a different thread/stream) -> cross-stream weight
        # access raised "There is no Stream(gpu, 0) in current thread" on
        # every VL request when a text model was already warm (#411).
        # Mirror engines/batched.py:_model_load_executor and reuse the same
        # executor as AsyncEngineCore._mlx_executor so load + prefill share
        # one owning thread.
        self._vlm_load_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="fusion-mlx-vlm-load",
            initializer=_init_mlx_step_thread,
        )
        self._vlm_model, self._processor = await asyncio.wait_for(
            loop.run_in_executor(self._vlm_load_executor, _load_vlm_sync),
            timeout=120.0,
        )

        # Vision feature cache
        vision_ssd_dir = None
        if self._scheduler_config and getattr(
            self._scheduler_config, "paged_ssd_cache_dir", None
        ):
            vision_ssd_dir = (
                Path(self._scheduler_config.paged_ssd_cache_dir) / "vision_features"
            )
        try:
            from ..cache.vision_feature_cache import VisionFeatureSSDCache

            self._vision_cache = VisionFeatureSSDCache(
                cache_dir=vision_ssd_dir, max_memory_entries=20
            )
        except ImportError:
            logger.debug("VisionFeatureSSDCache not available, vision caching disabled")
        logger.info(
            "Vision feature cache enabled (SSD: %s)", vision_ssd_dir or "disabled"
        )

        # Deep-copy tokenizer for thread safety
        if hasattr(self._processor, "tokenizer"):
            self._tokenizer = copy.deepcopy(self._processor.tokenizer)
        else:
            self._tokenizer = copy.deepcopy(self._processor)

        # Create adapter wrapping language_model
        self._adapter = VLMModelAdapter(self._vlm_model)

        # Scheduler + engine
        scheduler_config = (
            copy.copy(self._scheduler_config) if self._scheduler_config else None
        )
        if scheduler_config:
            scheduler_config.model_name = self._model_name
        engine_config = EngineConfig(
            model_name=self._model_name,
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
        )
        self._engine = AsyncEngineCore(
            model=self._adapter,
            tokenizer=self._tokenizer,
            config=engine_config,
            executor=self._vlm_load_executor,
        )
        await self._engine.engine.start()

        # SpecPrefill: load draft model if configured
        if self._model_settings is not None:
            specprefill_draft = getattr(
                self._model_settings, "specprefill_draft_model", None
            )
            specprefill_enabled = getattr(
                self._model_settings, "specprefill_enabled", False
            )
            if specprefill_enabled and specprefill_draft:
                try:
                    from mlx_lm import load as mlx_lm_load

                    def _load_specprefill_draft():
                        draft_model, _ = mlx_lm_load(
                            specprefill_draft,
                            trust_remote_code=self._trust_remote_code,
                        )
                        return draft_model

                    draft_model = await loop.run_in_executor(
                        get_executor("io"), _load_specprefill_draft
                    )
                    self._engine.engine.scheduler.set_specprefill_draft_model(
                        draft_model, draft_model_name=specprefill_draft
                    )
                    logger.info(
                        "SpecPrefill: draft model loaded (%s)", specprefill_draft
                    )
                except Exception as e:
                    logger.error("SpecPrefill: draft model load failed: %s", e)

        # TurboQuant KV cache
        self._apply_turboquant_kv()

        # N-gram self-speculative decode (no draft model - drafts from the
        # request's own generated token stream). Ported from batched.py:272-299:
        # the VLM engine never loaded _ngram_spec_state, so the per-request
        # router found no loaded method and VLM decode never speculated.
        self._apply_ngram_spec()

        # DFlash block-diffusion speculative decode. Ported from
        # batched.py:390-414. VLM-safe: dflash_spec_step drafts from
        # current_token (a generated text token) and verifies via
        # gen.model + gen.prompt_cache - for VLM those carry the vision
        # features already computed at prefill, so decode-phase verify is
        # identical to text. No drafter path configured -> no-op.
        await self._apply_dflash()

        # DFlash2 block-diffusion speculative decode (per-model settings or
        # scheduler config). Ported from batched.py dflash2 block. Same
        # VLM-safety argument as DFlash above: dflash2 drafts and verifies
        # from generated text tokens + gen.model/gen.prompt_cache, which
        # already hold prefill vision features. No drafter path -> no-op.
        await self._apply_dflash2()

        # DSpark DeepSpec speculative decode is NOT ported to VLM (unlike
        # DFlash above). Verified reason: dspark_spec_step is self-contained -
        # it calls DSparkGenerator.stream_from_tokens(prompt_tokens, ...),
        # feeding the FULL multimodal prompt (image placeholder tokens
        # included) to a target model DSparkGenerator loads ITSELF as a plain
        # text model (no vision encoder, no cached vision features). For a VLM
        # that re-processes image-placeholder token ids through a text-only
        # target -> incoherent output. DFlash dodges this because its verify
        # reuses the engine's already-prefilled VLM model + KV cache; DSpark
        # cannot. Requires dspark-metal to support multimodal targets (vision
        # encoder + image features in DSparkGenerator) - upstream issue to
        # file, not wireable here. See issue #40.
        # dspark_path = (
        #     getattr(self._model_settings, "dspark_drafter_path", None)
        #     if self._model_settings
        #     else None
        # ) or getattr(self._scheduler_config, "dspark_drafter_path", "")

        # Inject tool calling support into VLM tokenizer
        self._inject_tool_calling(self._tokenizer)

        self._loaded = True
        from ..scheduler.helpers import register_llm_engine

        register_llm_engine()
        logger.info("VLMBatchedEngine loaded: %s", self._model_name)

    def _apply_turboquant_kv(self) -> None:
        # CLI --kv-cache-turboquant wins over a settings-file False, same
        # precedence as BatchedEngine._turboquant_explicit. Without this the
        # flag printed the boot banner but never reached the scheduler on VLM
        # engines (#1712 follow-up): KV stayed fp16 during prefill and decode
        # (64 kB/token on Qwen3.8-27B), so a 131K chunked prefill ballooned
        # ~64 GB above baseline and aborted at the memory guard ceiling.
        _sc = getattr(self, "_scheduler_config", None)
        tq_enabled = False
        if _sc is not None and bool(getattr(_sc, "kv_cache_turboquant", False)):
            tq_enabled = True
        elif self._model_settings is not None:
            tq_enabled = bool(
                getattr(self._model_settings, "turboquant_kv_enabled", False)
            )
        if not tq_enabled:
            return
        if os.environ.get("FUSION_MLX_KV_TQ_DISABLE"):
            # #1890: operator escape hatch — see engines/batched.py for the
            # rationale. Disable before any scheduler state is armed.
            tq_enabled = False
            logger.warning(
                "TurboQuant KV DISABLED by FUSION_MLX_KV_TQ_DISABLE for VLM %s "
                "(#1890: precision-sensitive runs can force fp16 KV)",
                self._model_name,
            )
            return
        # Mirror the text-LM path (engines/batched.py): activate TurboQuant by
        # setting kv bits/skip/mode on the scheduler, which swaps KVCache ->
        # TurboQuantKVCache at prefill (sched_schedule.py + sched_token.py).
        # The previous code called mlx_vlm.turboquant.turboquant_attention, a
        # symbol that does not exist in mlx-vlm - the ImportError was silently
        # swallowed, so TurboQuant never applied to VLM. Default off
        # (turboquant_kv_enabled defaults False) -> no change to default loads.
        try:
            scheduler = self._engine.engine.scheduler
            tq_bits = float(getattr(self._model_settings, "turboquant_kv_bits", 4) or 4)
            tq_skip = getattr(self._model_settings, "turboquant_skip_last", True)
            tq_mode = (
                getattr(_sc, "kv_cache_turboquant_mode", None)
                or getattr(self._model_settings, "kv_cache_turboquant_mode", None)
                or getattr(scheduler, "_turboquant_kv_mode", "v4")
            )
            if tq_mode not in ("v4", "k8v4"):
                logger.warning(
                    "TurboQuant mode %r not in ('v4', 'k8v4'), defaulting to v4",
                    tq_mode,
                )
                tq_mode = "v4"
            scheduler._turboquant_kv_bits = tq_bits
            scheduler._turboquant_skip_last = tq_skip
            scheduler._turboquant_kv_mode = tq_mode
            logger.info(
                "TurboQuant KV cache enabled for VLM: %s bits (mode=%s)",
                tq_bits,
                tq_mode,
            )
        except Exception as e:
            logger.warning(
                "TurboQuant KV init failed for VLM %s: %s", self._model_name, e
            )

    def _apply_ngram_spec(self) -> None:
        # Mirror engines/batched.py:272-299. A non-None model_settings value
        # wins (explicit false disables); absent model_settings leaves the
        # scheduler default (None) untouched. Once _ngram_spec_state is set,
        # the per-request router (per_request_route.select_active_method,
        # engine-type-agnostic) assigns METHOD_NGRAM to VLM requests and
        # _try_spec_decode runs ngram_spec_step on them - same path as text.

        # CLI master switch: --spec-decode none disables n-gram spec
        # regardless of env default or model_settings absence. _scheduler_config
        # may be unset when called on a partially-constructed engine (tests use
        # __new__); treat absent config as "cannot determine" -> skip the
        # short-circuit and fall through to the model_settings path.
        _sc = getattr(self, "_scheduler_config", None)
        if _sc is not None and (
            not getattr(_sc, "enable_suffix_decoding", False)
            and getattr(_sc, "spec_decode", "none") == "none"
        ):
            try:
                self._engine.engine.scheduler._ngram_spec_state = None
                logger.info(
                    "N-gram spec disabled for VLM %s (spec-decode=none, CLI master switch)",
                    self._model_name,
                )
            except Exception as e:
                logger.warning(
                    "N-gram spec disable failed for VLM %s: %s", self._model_name, e
                )
            return

        if self._model_settings is None:
            return
        ns_enabled = getattr(self._model_settings, "ngram_spec_enabled", None)
        if ns_enabled is None:
            return
        try:
            scheduler = self._engine.engine.scheduler
            if ns_enabled:
                from ..scheduler.ngram_spec import NGramSpecState

                scheduler._ngram_spec_state = NGramSpecState(
                    order=getattr(self._model_settings, "ngram_spec_order", None),
                    num_draft=getattr(
                        self._model_settings, "ngram_spec_num_draft", None
                    ),
                    break_even=getattr(
                        self._model_settings, "ngram_spec_break_even", None
                    ),
                )
                logger.info(
                    "N-gram spec enabled for VLM %s (order=%s, num_draft=%s, break_even=%s)",
                    self._model_name,
                    getattr(self._model_settings, "ngram_spec_order", None),
                    getattr(self._model_settings, "ngram_spec_num_draft", None),
                    getattr(self._model_settings, "ngram_spec_break_even", None),
                )
            else:
                scheduler._ngram_spec_state = None
                logger.info(
                    "N-gram spec disabled for VLM %s (per-model override)",
                    self._model_name,
                )
        except Exception as e:
            logger.warning(
                "N-gram spec init failed for VLM %s: %s", self._model_name, e
            )

    async def _apply_dflash(self) -> None:
        # Mirror engines/batched.py:390-414. Loads the DFlash drafter (IO-bound,
        # so run in the executor) and stores it on the VLM scheduler as
        # _dflash_runtime. Once set, the per-request router (engine-type-
        # agnostic) assigns METHOD_DFLASH to VLM requests and _try_spec_decode
        # runs dflash_spec_step on them. VLM-safe: dflash_spec_step verifies via
        # gen.model + gen.prompt_cache, which for a VLM already hold the vision
        # features computed at prefill - decode-phase verify is identical to
        # text. No drafter path configured -> no-op (default VLM load untouched).
        dflash_path = (
            getattr(self._model_settings, "dflash_drafter_path", None)
            if self._model_settings
            else None
        ) or getattr(self._scheduler_config, "dflash_drafter_path", "")
        if not dflash_path:
            return
        try:
            from ..speculative.dflash import load_runtime as load_dflash_runtime

            loop = asyncio.get_running_loop()
            dflash_rt = await loop.run_in_executor(
                get_executor("io"),
                lambda: load_dflash_runtime(dflash_path),
            )
            self._engine.engine.scheduler._dflash_runtime = dflash_rt
            logger.info(
                "DFlash spec-decode enabled for VLM %s (drafter=%s, kind=%s)",
                self._model_name,
                dflash_path,
                dflash_rt.kind,
            )
        except Exception as e:
            logger.error(
                "DFlash drafter load failed for VLM %s: %s", self._model_name, e
            )

    async def _apply_dflash2(self) -> None:
        # Mirror the dflash2 block in engines/batched.py. In-target pattern:
        # loads ONLY the draft, binds to the scheduler's already-loaded VLM
        # target. No duplicate weight load. VLM-safe: drafter.bind() finds
        # embed_tokens via model.language_model.model path; decode-phase
        # verify goes through gen.model + gen.prompt_cache which already
        # carry vision features from prefill.
        _ms_path = (
            getattr(self._model_settings, "dflash2_drafter_path", None)
            if self._model_settings
            else None
        )
        _sc_path = getattr(self._scheduler_config, "dflash2_drafter_path", "")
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
                "DFlash2 disabled for VLM %s via model_settings.dflash2_disabled "
                "(CLI flag ignored)",
                self._model_name,
            )
            dflash2_path = ""
        logger.info(
            "DFlash2 VLM apply: model=%s ms_path=%r sc_path=%r resolved=%r",
            self._model_name,
            _ms_path,
            _sc_path,
            dflash2_path,
        )
        if not dflash2_path:
            return
        try:
            from ..speculative.dflash2 import load_runtime as load_dflash2_runtime
            from ..speculative.dflash2.presets import resolve_preset

            # VLMBatchedEngine has no `_model` attribute; the preset detector
            # needs the loaded language model (adapter wraps it as
            # `_language_model`). Same target the drafter binds to below.
            _sched = self._engine.engine.scheduler
            _preset_model = (
                getattr(_sched.model, "_language_model", None) or _sched.model
            )
            _preset = resolve_preset(
                self._model_name,
                _preset_model,
                (
                    getattr(self._model_settings, "quant_bits", None)
                    if self._model_settings
                    else None
                ),
            )
            # Hybrid preset forces its own block_size (replay-on-rejection
            # economics); the scheduler_config default (5) must not override
            # it via the `or` chain. Mirrors batched.py.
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
                    or getattr(self._scheduler_config, "dflash2_block_size", 0)
                    or _preset.block_size
                )
            draft_bits = (
                getattr(self._model_settings, "dflash2_draft_bits", None)
                if self._model_settings
                else None
            )
            if draft_bits is None:
                draft_bits = (
                    getattr(self._scheduler_config, "dflash2_draft_bits", None)
                    or _preset.draft_bits
                )
            loop = asyncio.get_running_loop()
            # Load ONLY the draft on the VLM single-worker mlx executor
            # (the SAME thread that runs scheduler steps).
            dflash2_rt = await loop.run_in_executor(
                self._vlm_load_executor,
                lambda: load_dflash2_runtime(
                    dflash2_path,
                    block_size=block_size,
                    draft_bits=draft_bits,
                    preset=_preset,
                ),
            )
            # Bind drafter to the scheduler's already-loaded VLM target.
            # VLMModelAdapter wraps the language model as _language_model;
            # dflash bind()/ _patch_model need the inner module to find
            # embed_tokens + layers.
            sched = self._engine.engine.scheduler
            target = sched.model
            inner_lm = getattr(target, "_language_model", None)
            if inner_lm is not None:
                target = inner_lm
            dflash2_rt.drafter.bind(target)
            sched._dflash2_runtime = dflash2_rt
            logger.info(
                "DFlash2 spec-decode enabled for VLM %s (draft=%s, block_size=%d, draft_bits=%s)",
                self._model_name,
                dflash2_path,
                block_size,
                draft_bits,
            )
        except Exception as e:
            logger.error(
                "DFlash2 drafter load failed for VLM %s: %s", self._model_name, e
            )

    def is_running(self) -> bool:
        # #1409: VLMBatchedEngine had no liveness surface, so EnginePool's
        # get_engine fast path (which only consults is_dead) kept handing out
        # a torn-down VLM engine: every request then 500'd with "engine is not
        # running; request rejected" while /health still reported it loaded.
        # stop() nulls self._engine, so a hollow shell reports not-running.
        core = self._engine
        if core is None:
            return False
        inner = getattr(core, "engine", None)
        if inner is None:
            return False
        probe = getattr(inner, "is_running", None)
        return bool(probe()) if callable(probe) else True

    def is_dead(self) -> bool:
        # Mirror BatchedEngine.is_dead (#1176): delegate to the inner core,
        # which the loop-death / circuit-breaker paths mark dead.
        core = self._engine
        inner = getattr(core, "engine", None) if core is not None else None
        if inner is not None and hasattr(inner, "is_dead"):
            return bool(inner.is_dead())
        return False

    @property
    def dead_reason(self) -> str | None:
        core = self._engine
        inner = getattr(core, "engine", None) if core is not None else None
        if inner is not None and hasattr(inner, "dead_reason"):
            return inner.dead_reason
        return None

    def mark_dead(self, reason: str) -> None:
        core = self._engine
        inner = getattr(core, "engine", None) if core is not None else None
        if inner is not None and hasattr(inner, "mark_dead"):
            inner.mark_dead(reason)
            return
        logger.error("VLMBatchedEngine mark_dead: no inner engine to mark: %s", reason)

    async def stop(self) -> None:
        if self._engine:
            await self._engine.stop()
            if hasattr(self._engine, "engine") and self._engine.engine is not None:
                try:
                    await self._engine.engine.aclose()
                except Exception as e:
                    logger.warning("Error closing engine: %s", e)
        # EngineCore.close() preserves the reused _mlx_executor in
        # _immortal_mlx_executors (does not shut it down), so the VLM
        # load executor we created in start() must be shut down here to
        # avoid leaking the single-worker MLX thread across model swaps.
        if self._vlm_load_executor is not None:
            self._vlm_load_executor.shutdown(wait=False)
            self._vlm_load_executor = None
        if self._vision_cache is not None:
            self._vision_cache.close()
            self._vision_cache = None
        self._engine = None
        self._vlm_model = None
        self._processor = None
        self._adapter = None
        self._tokenizer = None
        self._grammar_compiler = None
        self._grammar_compiler_init_attempted = False
        self._vlm_mtp_drafter = None
        if self._loaded:
            from ..scheduler.helpers import unregister_llm_engine

            unregister_llm_engine()
        self._loaded = False

    # -- Vision feature computation --

    def _compute_vision_features(
        self, pixel_values: Any, extra_model_inputs: dict
    ) -> Any | None:
        model = self._vlm_model
        model_type = self.model_type or ""

        # Strategy 1: upstream encode_image
        if hasattr(model, "encode_image"):
            return model.encode_image(pixel_values)

        # Strategy 2: qwen-style (vision_tower + grid_thw)
        if model_type in _QWEN_VISION_MODELS:
            # Explicit None check — ``or`` evaluates bool(mx.array), which
            # raises "[convert] Only length-1 arrays can be converted to
            # Python scalars" for the shape-(n,3) grid every real image
            # produces, killing Strategy 2 before it runs.
            grid_thw = extra_model_inputs.get("image_grid_thw")
            if grid_thw is None:
                grid_thw = extra_model_inputs.get("video_grid_thw")
            if grid_thw is None:
                return None
            dtype = model.vision_tower.patch_embed.proj.weight.dtype
            pv = (
                mx.array(pixel_values)
                if not isinstance(pixel_values, mx.array)
                else pixel_values
            )
            pv = pv.astype(dtype)
            result = model.vision_tower(pv, grid_thw)
            return result[0] if isinstance(result, tuple) else result

        # Strategy 3: llava-style
        if model_type == "llava":
            pv = (
                mx.array(pixel_values)
                if not isinstance(pixel_values, mx.array)
                else pixel_values
            )
            _, *hidden_states = model.vision_tower(
                pv.transpose(0, 2, 3, 1), output_hidden_states=True
            )
            selected = hidden_states[model.vision_feature_layer]
            if isinstance(model.vision_feature_layer, int):
                if (
                    getattr(model, "vision_feature_select_strategy", "default")
                    == "default"
                ):
                    selected = selected[:, 1:]
            else:
                hs_pool = [hidden_states[idx] for idx in model.vision_feature_layer]
                if (
                    getattr(model, "vision_feature_select_strategy", "default")
                    == "default"
                ):
                    hs_pool = [hs[:, 1:] for hs in hs_pool]
                selected = mx.concatenate(hs_pool, axis=-1)
            return model.multi_modal_projector(selected)

        return None

    def _split_vision_features(
        self, features: mx.array, num_images: int, extra_model_inputs: dict
    ) -> list[mx.array] | None:
        if num_images <= 1:
            return [features]

        model_type = self.model_type or ""
        if features.ndim >= 3 and features.shape[0] == num_images:
            return [features[i : i + 1] for i in range(num_images)]

        if model_type in _QWEN_VISION_MODELS and features.ndim == 2:
            grid_thw = extra_model_inputs.get("image_grid_thw")
            if grid_thw is None:
                return None
            spatial_merge_size = getattr(
                self._vlm_model.vision_tower, "spatial_merge_size", 2
            )
            merge_sq = spatial_merge_size**2
            per_image_tokens = []
            for i in range(num_images):
                t, h, w = int(grid_thw[i, 0]), int(grid_thw[i, 1]), int(grid_thw[i, 2])
                per_image_tokens.append((t * h * w) // merge_sq)
            if sum(per_image_tokens) != features.shape[0]:
                return None
            result, offset = [], 0
            for count in per_image_tokens:
                result.append(features[offset : offset + count])
                offset += count
            return result

        return None

    def _load_fallback_chat_template(self, template_target: Any) -> bool:
        # Some mlx-community VLM conversions (e.g. GLM-OCR-4bit, GLM-4.6V)
        # ship tokenizer_config.json with chat_template=null and a separate
        # chat_template.jinja. transformers' AutoTokenizer reads the field,
        # not the .jinja file, so apply_chat_template raises ValueError.
        # Resolve the jinja from the HF cache and set it on the tokenizer.
        tok = getattr(template_target, "tokenizer", template_target)
        if getattr(tok, "chat_template", None):
            return True
        try:
            from huggingface_hub import try_to_load_from_cache

            from .._mirror import _hf_cache_root

            cache_dir = str(_hf_cache_root())
            jinja_path = try_to_load_from_cache(
                self._model_name, "chat_template.jinja", cache_dir=cache_dir
            )
            if not jinja_path:
                return False
            with open(jinja_path, encoding="utf-8") as f:
                tok.chat_template = f.read()
            logger.info(
                "VLM loaded fallback chat_template.jinja for %s", self._model_name
            )
            return True
        except Exception as e:
            logger.warning(
                "VLM fallback chat_template load failed for %s: %s",
                self._model_name,
                e,
            )
            return False

    # -- Vision input preparation --

    def _prepare_vision_inputs(
        self,
        messages: list[dict[str, Any]],
        images: list[Any],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> tuple:
        """Run VLM preprocessing: tokenize, preprocess images, compute embeddings, cache.

        Returns (token_ids, inputs_embeds, extra_kwargs, image_hash, image_cache_key_start, image_cache_key_ranges).
        """
        from mlx_vlm.utils import prepare_inputs

        num_images = len(images)
        model_type = self.model_type or ""

        if num_images > 1 and model_type in _SINGLE_IMAGE_ONLY:
            raise ValueError(
                f"Model {model_type} does not support multi-image chat. Use only 1 image."
            )

        # Apply chat template
        template_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            from ..api.tool_calling import convert_tools_for_template

            template_kwargs["tools"] = convert_tools_for_template(tools)
        if self._enable_thinking is not None:
            template_kwargs["enable_thinking"] = self._enable_thinking
        if chat_template_kwargs:
            template_kwargs.update(chat_template_kwargs)

        template_target = self._processor
        if not hasattr(template_target, "apply_chat_template"):
            template_target = getattr(self._processor, "tokenizer", self._processor)

        # Ensure exactly one system message at the beginning
        systems = [m for m in messages if m.get("role") in ("system", "developer")]
        others = [m for m in messages if m.get("role") not in ("system", "developer")]
        if systems:
            sys_text = "\n\n".join(
                m.get("content", "") for m in systems if m.get("content")
            )
            messages = [{"role": "system", "content": sys_text}] + others
        elif others:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."}
            ] + others

        logger.debug(
            "VLM template: roles=%s", [m.get("role", "?") for m in messages[:3]]
        )

        try:
            prompt = template_target.apply_chat_template(messages, **template_kwargs)
        except ValueError as e:
            if "chat_template is not set" in str(e):
                loaded = self._load_fallback_chat_template(template_target)
                if loaded:
                    prompt = template_target.apply_chat_template(
                        messages, **template_kwargs
                    )
                else:
                    raise
            else:
                raise
        except TypeError as e:
            logger.warning(
                "VLM apply_chat_template TypeError: %s, kwargs_keys=%s — surgical fallback preserving tools",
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
                    prompt = template_target.apply_chat_template(
                        messages, **fallback_kwargs
                    )
                except TypeError:
                    fallback_kwargs.pop("tools", None)
                    prompt = template_target.apply_chat_template(
                        messages, **fallback_kwargs
                    )
            else:
                template_kwargs.pop("tools", None)
                template_kwargs.pop("enable_thinking", None)
                prompt = template_target.apply_chat_template(
                    messages, **template_kwargs
                )

        # Tokenize text and preprocess images
        inputs = prepare_inputs(
            self._processor, images=images or None, prompts=[prompt]
        )
        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        attention_mask = inputs.get("attention_mask")

        extra_model_inputs = {
            k: v
            for k, v in inputs.items()
            if k not in ("input_ids", "attention_mask", "pixel_values")
            and v is not None
        }

        if pixel_values is not None and num_images > 0:
            image_hash = compute_image_hash(images)
            call_kwargs = dict(extra_model_inputs)

            # Vision feature cache lookup / compute / store
            if self._vision_cache is not None and self._vision_cache_enabled:
                per_hashes = compute_per_image_hashes(images)
                cached_per_image = [
                    self._vision_cache.get(h, self._model_name) for h in per_hashes
                ]

                if all(f is not None for f in cached_per_image):
                    call_kwargs["cached_image_features"] = mx.concatenate(
                        cached_per_image, axis=0
                    )
                else:
                    cached_whole = self._vision_cache.get(image_hash, self._model_name)
                    if cached_whole is not None:
                        call_kwargs["cached_image_features"] = cached_whole
                    else:
                        try:
                            features = self._compute_vision_features(
                                pixel_values, extra_model_inputs
                            )
                            if features is not None:
                                mx.eval(features)
                                call_kwargs["cached_image_features"] = features
                                per_features = self._split_vision_features(
                                    features, num_images, extra_model_inputs
                                )
                                if per_features is not None:
                                    for h, f in zip(per_hashes, per_features):
                                        self._vision_cache.put(h, self._model_name, f)
                                else:
                                    self._vision_cache.put(
                                        image_hash, self._model_name, features
                                    )
                        except Exception:
                            logger.debug(
                                "Vision feature computation failed, using full pipeline",
                                exc_info=True,
                            )

            # Run vision encoder + embedding merge
            try:
                embed_features = self._vlm_model.get_input_embeddings(
                    input_ids,
                    pixel_values,
                    mask=attention_mask,
                    **call_kwargs,
                )
            except TypeError:
                if "cached_image_features" in call_kwargs:
                    logger.warning(
                        "cached_image_features not supported by %s, disabling",
                        model_type,
                    )
                    self._vision_cache_enabled = False
                    call_kwargs.pop("cached_image_features")
                    embed_features = self._vlm_model.get_input_embeddings(
                        input_ids, pixel_values, mask=attention_mask, **call_kwargs
                    )
                else:
                    raise

            mx.eval(embed_features.inputs_embeds)

            # Extract extra kwargs from embed_features
            extra_kwargs = {}
            if hasattr(embed_features, "to_dict"):
                for k, v in embed_features.to_dict().items():
                    if k != "inputs_embeds" and v is not None:
                        extra_kwargs[k] = v

            # Capture per-request mRoPE state
            lm = getattr(self._vlm_model, "language_model", None)
            if lm is not None:
                pid = getattr(lm, "_position_ids", None)
                if pid is not None and "position_ids" not in extra_kwargs:
                    extra_kwargs["position_ids"] = pid
                rd = getattr(lm, "_rope_deltas", None)
                if rd is not None:
                    extra_kwargs["_captured_rope_deltas"] = rd

            token_ids = (
                input_ids[0].tolist() if input_ids.ndim > 1 else input_ids.tolist()
            )
            return (
                token_ids,
                embed_features.inputs_embeds,
                extra_kwargs,
                image_hash,
                0,
                [],
            )
        else:
            token_ids = (
                input_ids[0].tolist() if input_ids.ndim > 1 else input_ids.tolist()
            )
            return token_ids, None, None, None, 0, []

    def _is_native_video_model(self) -> bool:
        config = getattr(self._vlm_model, "config", None)
        if config is None:
            return False
        return hasattr(config, "video_token_id") or hasattr(config, "video_token_index")

    def _prepare_native_video_inputs(
        self,
        messages: list[dict[str, Any]],
        videos: list[str | dict],
        video_fps: float = DEFAULT_FPS,
        video_max_frames: int = MAX_FRAMES,
    ) -> tuple:
        """Use mlx_vlm native video path for Qwen-family models."""
        from mlx_vlm.utils import prepare_inputs

        from ..utils.video import process_video_input

        # Apply chat template
        template_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if self._enable_thinking is not None:
            template_kwargs["enable_thinking"] = self._enable_thinking

        template_target = self._processor
        if not hasattr(template_target, "apply_chat_template"):
            template_target = getattr(self._processor, "tokenizer", self._processor)

        # Remap OpenAI video_url/image_url content parts to the native
        # video/image types the Qwen3.5 chat template matches on
        # (item.type == 'video'/'image'), so it emits <|video_pad|>/
        # <|image_pad|> placeholders. Without this the template sees no media
        # part and emits zero media tokens, and mlx_vlm rejects the run with
        # "Image features and image tokens do not match: tokens: 0, features N".
        template_messages: list[dict] = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if isinstance(p, dict):
                        t = p.get("type")
                        if t == "video_url":
                            url = p.get("video_url")
                            url = url.get("url") if isinstance(url, dict) else url
                            parts.append({"type": "video", "video": url or ""})
                        elif t == "image_url":
                            url = p.get("image_url")
                            url = url.get("url") if isinstance(url, dict) else url
                            parts.append({"type": "image", "image": url or ""})
                        else:
                            parts.append(p)
                    else:
                        parts.append(p)
                template_messages.append({**m, "content": parts})
            else:
                template_messages.append(m)

        try:
            prompt = template_target.apply_chat_template(
                template_messages, **template_kwargs
            )
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            prompt = template_target.apply_chat_template(
                template_messages, **template_kwargs
            )

        # Load video natively via mlx_vlm. Keep the raw ndarray so the Qwen3.5
        # processor expands <|video_pad|> placeholders to match the video
        # features (pixel_values_videos). Converting frames to PIL and passing
        # them as images= routes through the image branch, whose features do
        # not align with video_pad tokens, and mlx_vlm rejects the run with
        # "Image features and image tokens do not match". cv2 fallback (PIL
        # frames) is kept for environments lacking mlx_vlm.video_generate.
        all_videos: list = []
        all_images: list = []

        def _fallback_cv2_frames(path: str) -> None:
            frames = extract_video_frames_smart(
                path, fps=video_fps, max_frames=video_max_frames
            )
            frame_paths = save_frames_to_temp(frames)
            from ..utils.image import load_image

            for fp in frame_paths:
                all_images.append(load_image(fp))
            logger.info("Fallback video: %d frames from %s", len(frame_paths), path)

        for video in videos:
            try:
                video_path = process_video_input(video)
                try:
                    video_np = None
                    try:
                        from mlx_vlm.video_generate import load_video

                        ele = {
                            "video": video_path,
                            "fps": video_fps,
                            "max_frames": video_max_frames,
                        }
                        video_np, _sample_fps = load_video(ele)
                    except ImportError:
                        from mlx_vlm.utils import load_video

                        video_np, _sample_fps = load_video(
                            video_path,
                            fps=video_fps,
                            max_frames=video_max_frames,
                        )
                    all_videos.append(video_np)
                    logger.info(
                        "Native video: %d frames from %s",
                        int(video_np.shape[0]),
                        video_path,
                    )
                except ImportError:
                    logger.warning(
                        "mlx_vlm load_video unavailable, fallback to cv2: %s",
                        video_path,
                    )
                    _fallback_cv2_frames(video_path)
                except Exception as e:
                    logger.warning(
                        "Native load_video failed for %s: %s; fallback to cv2",
                        video_path,
                        e,
                    )
                    _fallback_cv2_frames(video_path)
            except Exception as e:
                logger.warning("Video processing failed for %s: %s", video, e)

        if not all_videos and not all_images:
            return self._prepare_vision_inputs(messages, [])

        if all_videos:
            inputs = prepare_inputs(
                self._processor, videos=all_videos, prompts=[prompt]
            )
            pixel_values = inputs.get("pixel_values_videos", inputs.get("pixel_values"))
        else:
            inputs = prepare_inputs(
                self._processor, images=all_images, prompts=[prompt]
            )
            pixel_values = inputs.get("pixel_values")
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")

        extra_model_inputs = {
            k: v
            for k, v in inputs.items()
            if k
            not in (
                "input_ids",
                "attention_mask",
                "pixel_values",
                "pixel_values_videos",
            )
            and v is not None
        }

        num_media = len(all_videos) + len(all_images)
        if pixel_values is not None and num_media > 0:
            call_kwargs = dict(extra_model_inputs)
            media_hash = None
            # Vision features are computed from pixel_values regardless of
            # whether they came from images or video frames, so the same cache
            # applies. Key videos by a content-stable hash over sampled frames
            # (compute_video_hash) and images by their PIL hash. Mixed media
            # prefers the video hash since video frames dominate pixel_values.
            if all_videos:
                media_hash = compute_video_hash(all_videos)
            elif all_images:
                media_hash = compute_image_hash(all_images)
            if (
                media_hash is not None
                and self._vision_cache is not None
                and self._vision_cache_enabled
            ):
                cached_whole = self._vision_cache.get(media_hash, self._model_name)
                if cached_whole is not None:
                    call_kwargs["cached_image_features"] = cached_whole
                else:
                    try:
                        features = self._compute_vision_features(
                            pixel_values, extra_model_inputs
                        )
                        if features is not None:
                            mx.eval(features)
                            call_kwargs["cached_image_features"] = features
                            self._vision_cache.put(
                                media_hash, self._model_name, features
                            )
                    except Exception:
                        logger.debug("Vision feature computation failed", exc_info=True)

            try:
                embed_features = self._vlm_model.get_input_embeddings(
                    input_ids,
                    pixel_values,
                    mask=attention_mask,
                    **call_kwargs,
                )
            except TypeError:
                if "cached_image_features" in call_kwargs:
                    self._vision_cache_enabled = False
                    call_kwargs.pop("cached_image_features")
                    embed_features = self._vlm_model.get_input_embeddings(
                        input_ids, pixel_values, mask=attention_mask, **call_kwargs
                    )
                else:
                    raise

            mx.eval(embed_features.inputs_embeds)

            extra_kwargs = {}
            if hasattr(embed_features, "to_dict"):
                for k, v in embed_features.to_dict().items():
                    if k != "inputs_embeds" and v is not None:
                        extra_kwargs[k] = v

            lm = getattr(self._vlm_model, "language_model", None)
            if lm is not None:
                pid = getattr(lm, "_position_ids", None)
                if pid is not None and "position_ids" not in extra_kwargs:
                    extra_kwargs["position_ids"] = pid
                rd = getattr(lm, "_rope_deltas", None)
                if rd is not None:
                    extra_kwargs["_captured_rope_deltas"] = rd

            token_ids = (
                input_ids[0].tolist() if input_ids.ndim > 1 else input_ids.tolist()
            )
            return (
                token_ids,
                embed_features.inputs_embeds,
                extra_kwargs,
                media_hash,
                0,
                [],
            )
        else:
            token_ids = (
                input_ids[0].tolist() if input_ids.ndim > 1 else input_ids.tolist()
            )
            return token_ids, None, None, None, 0, []

    def _process_chat_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None,
        kwargs: dict,
    ) -> tuple:
        text_messages, images, _videos, _audio = extract_images_from_messages(messages)

        # Merge videos extracted from message content into kwargs. Use a falsy
        # check (not "videos" not in kwargs) so a present-but-None "videos"
        # key set by an upstream caller does not block the override - otherwise
        # the extracted video would be silently dropped.
        if _videos and not kwargs.get("videos"):
            kwargs["videos"] = _videos

        if images:
            if self.is_ocr_model:
                text_messages = self._apply_ocr_prompt(messages)
            else:
                # Keep original messages (with image_url parts) so apply_chat_template
                # inserts image_pad tokens. extract_images already pulled PIL images
                # into `images`; using the stripped text_messages here drops the image
                # placeholder and the chat template emits no image_pad tokens, so the
                # vision features cannot align -> "tokens: 0" or model sees no image.
                text_messages = messages

        # Video frame extraction: video frames become additional images
        videos = kwargs.get("videos") or []
        if videos and self._is_native_video_model():
            # Qwen native video path (preserves temporal info)
            video_fps = kwargs.get("video_fps", DEFAULT_FPS)
            video_max_frames = kwargs.get("video_max_frames", MAX_FRAMES)
            (
                token_ids,
                vlm_embeds,
                vlm_kwargs,
                image_hash,
                cache_key_start,
                cache_key_ranges,
            ) = self._prepare_native_video_inputs(
                messages, videos, video_fps, video_max_frames
            )
            mx.synchronize()
            mx.clear_cache()
            return (
                token_ids,
                vlm_embeds,
                vlm_kwargs,
                image_hash,
                cache_key_start,
                cache_key_ranges,
            )
        elif videos:
            video_fps = kwargs.get("video_fps", DEFAULT_FPS)
            video_max_frames = kwargs.get("video_max_frames", MAX_FRAMES)

            for video in videos:
                try:
                    video_path = process_video_input(video)
                    frames = extract_video_frames_smart(
                        video_path, fps=video_fps, max_frames=video_max_frames
                    )
                    frame_paths = save_frames_to_temp(frames)
                    for fp in frame_paths:
                        try:
                            from ..utils.image import load_image

                            images.append(load_image(fp))
                        except Exception as e:
                            logger.warning("Failed to load video frame %s: %s", fp, e)
                    logger.info(
                        "Video: extracted %d frames from %s",
                        len(frame_paths),
                        video_path,
                    )
                except Exception as e:
                    logger.warning("Video processing failed for %s: %s", video, e)

        (
            token_ids,
            vlm_embeds,
            vlm_kwargs,
            image_hash,
            cache_key_start,
            cache_key_ranges,
        ) = self._prepare_vision_inputs(
            text_messages,
            images,
            tools=tools,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
        )
        if images:
            mx.synchronize()
            mx.clear_cache()
        return (
            token_ids,
            vlm_embeds,
            vlm_kwargs,
            image_hash,
            cache_key_start,
            cache_key_ranges,
        )

    def _apply_ocr_prompt(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        model_type = self.model_type or ""
        if model_type not in OCR_MODEL_PROMPTS:
            return messages

        ocr_prompt = OCR_MODEL_PROMPTS[model_type]
        messages = copy.deepcopy(messages)
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, list):
                has_image = any(
                    isinstance(p, dict) and p.get("type") == "image_url"
                    for p in content
                )
                if not has_image:
                    break
                user_text = " ".join(
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
                if user_text:
                    break
                new_content = [{"type": "text", "text": ocr_prompt}]
                new_content.extend(
                    p
                    for p in content
                    if not (isinstance(p, dict) and p.get("type") == "text")
                )
                msg["content"] = new_content
            break
        return messages

    # -- Generation APIs --

    def _resolve_ocr_stop_token_ids(self) -> list[int]:
        if hasattr(self, "_ocr_stop_ids_cache"):
            return self._ocr_stop_ids_cache
        ids = []
        if self._tokenizer is None:
            return ids
        unk_id = getattr(self._tokenizer, "unk_token_id", None)
        for seq in OCR_EXTRA_STOP_SEQUENCES:
            try:
                token_id = self._tokenizer.convert_tokens_to_ids(seq)
                if token_id is not None and token_id != unk_id:
                    ids.append(token_id)
            except (AttributeError, KeyError, TypeError):
                pass
        self._ocr_stop_ids_cache = ids
        return ids

    def _build_sampling_params(
        self,
        max_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        presence_penalty,
        stop,
        **kwargs,
    ):
        from ..request import SamplingParams

        # Fallback when max_tokens is None (Responses API / Ollama / clients
        # that omit it). Without this the mlx_lm BatchGenerator receives None
        # and crashes with "'>=' not supported between int and NoneType".
        if not max_tokens or max_tokens <= 0:
            from ..config import get_config

            max_tokens = get_config().default_max_tokens
        extra_stop_ids = self._resolve_ocr_stop_token_ids() if self.is_ocr_model else []
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            xtc_probability=kwargs.get("xtc_probability", 0.0),
            xtc_threshold=kwargs.get("xtc_threshold", 0.1),
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            stop=stop or [],
            stop_token_ids=extra_stop_ids or None,
            min_tokens=kwargs.get("min_tokens", 0),
            thinking_budget=kwargs.get("thinking_budget"),
            compiled_grammar=kwargs.get("compiled_grammar"),
            seed=kwargs.get("seed"),
            # #1763: OpenAI logprobs pass-through — the VLM engine dropped
            # the flag (batched.py got it in #1756), so every model served
            # via VLMBatchedEngine (e.g. Qwen3.8-27B) returned
            # ``logprobs: null`` on both /v1/chat/completions and
            # /v1/completions regardless of the route fix.
            logprobs=bool(kwargs.get("logprobs", False)),
            top_logprobs=kwargs.get("top_logprobs"),
        )

    async def generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        vlm_inputs_embeds: Any = None,
        vlm_extra_kwargs: dict[str, Any] | None = None,
        vlm_image_hash: str | None = None,
        vlm_cache_key_start: int = 0,
        vlm_cache_key_ranges: list[tuple[int, str]] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        if not self._loaded:
            await self.start()
        sampling_params = self._build_sampling_params(
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            stop,
            **kwargs,
        )
        _t0 = time.perf_counter()
        output = await self._engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            vlm_inputs_embeds=vlm_inputs_embeds,
            vlm_extra_kwargs=vlm_extra_kwargs,
            vlm_image_hash=vlm_image_hash,
            vlm_cache_key_start=vlm_cache_key_start,
            vlm_cache_key_ranges=vlm_cache_key_ranges,
            prefix_id=kwargs.pop("prefix_id", None),
            prefix_tokens=kwargs.pop("prefix_tokens", None),
        )
        _elapsed = time.perf_counter() - _t0
        # Decode-span rate (#1692): exclude queue + prefill from the window.
        _ttft_out = getattr(output, "time_to_first_token", None)
        _span = (
            _elapsed - _ttft_out if _ttft_out and 0 < _ttft_out < _elapsed else _elapsed
        )
        _tok_s = (
            output.completion_tokens / _span
            if _span > 0 and output.completion_tokens
            else 0.0
        )
        # Mirror BatchedEngine.generate (batched.py:644-646): strip special
        # tokens (<|im_end|>,<|endoftext|>, ...) so they don't leak into the
        # VLM response text. RequestOutput.output_text is raw.
        from ..api.utils import clean_special_tokens

        text = clean_special_tokens(output.output_text)
        # G-6 (#0912 audit): propagate TTFT + model_load_duration so the
        # API usage layer reports them instead of null. Mirrors
        # BatchedEngine.generate (batched.py:957-958). Without this, VLM
        # requests (Qwen3.8-27B served via VLMBatchedEngine) returned
        # usage.time_to_first_token / model_load_duration = null.
        return GenerationOutput(
            text=text,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
            finish_reason=output.finish_reason,
            tool_calls=output.tool_calls,
            cached_tokens=output.cached_tokens,
            cached_prefix_tokens=getattr(output, "cached_prefix_tokens", 0),
            prefix_id=getattr(output, "prefix_id", None),
            # #1763: mirror BatchedEngine.generate — per-token logprob
            # vectors copied to host on the producer thread.
            logprobs=_host_logprobs(output.logprobs),
            new_token_ids=output.new_token_ids,
            generation_tokens_per_second=_tok_s,
            time_to_first_token=getattr(output, "time_to_first_token", None),
            model_load_duration=self._model_load_duration,
        )

    async def stream_generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        vlm_inputs_embeds: Any = None,
        vlm_extra_kwargs: dict[str, Any] | None = None,
        vlm_image_hash: str | None = None,
        vlm_cache_key_start: int = 0,
        vlm_cache_key_ranges: list[tuple[int, str]] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        if not self._loaded:
            await self.start()
        sampling_params = self._build_sampling_params(
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            stop,
            **kwargs,
        )
        # Mirror BatchedEngine.stream_generate (batched.py:691-705): forward
        # per-request SpecPrefill overrides to add_request so VLM has parity
        # with the LLM path. Without this the specprefill* kwargs passed via
        # stream_chat(**kwargs) are silently dropped (code-review #80 debt).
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
        engine = self._engine
        request_id = await engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            vlm_inputs_embeds=vlm_inputs_embeds,
            vlm_extra_kwargs=vlm_extra_kwargs,
            vlm_image_hash=vlm_image_hash,
            vlm_cache_key_start=vlm_cache_key_start,
            vlm_cache_key_ranges=vlm_cache_key_ranges,
            streaming=True,
            prefix_id=kwargs.pop("prefix_id", None),
            prefix_tokens=kwargs.pop("prefix_tokens", None),
            **specprefill_kwargs,
        )
        finished_normally = False
        _ttft: float | None = None
        _t_first: float | None = None
        _t0 = time.perf_counter()
        try:
            async for output in engine.stream_outputs(request_id):
                if output.finished:
                    finished_normally = True
                # G-6 (#0912 audit): capture TTFT from the first output that
                # carries it (scheduler stamps time_to_first_token on the
                # first token). Mirrors BatchedEngine.stream_generate
                # (batched.py:1075-1083).
                if (
                    _ttft is None
                    and getattr(output, "time_to_first_token", None) is not None
                ):
                    _ttft = output.time_to_first_token
                # Decode-span rate (#1692): window starts at the first output
                # carrying tokens, so queue + prefill wait are excluded and the
                # metric matches decode-only tok/s convention. Fall back to the
                # cumulative window when the span is still zero (same-instant
                # first chunk) so per-chunk usage never reports a fake 0.0.
                _now = time.perf_counter()
                if _t_first is None and output.completion_tokens:
                    _t_first = _now
                _span = _now - _t_first if _t_first is not None else 0.0
                if _span <= 0:
                    _span = _now - _t0
                _tok_s = (
                    output.completion_tokens / _span
                    if _span > 0 and output.completion_tokens
                    else 0.0
                )
                # Mirror BatchedEngine.stream_generate (batched.py:713-720):
                # strip special tokens from the streamed delta so they don't
                # leak into the VLM SSE stream. Both text and new_text carry
                # the cleaned value (new_text is the delta clients append).
                # Per-token delta: must NOT strip, otherwise the leading space
                # carried by BPE tokens (e.g. " world") is dropped from every
                # delta and streamed text collapses ("Hello world" -> "Helloworld").
                from ..api.utils import remove_special_tokens_preserve_whitespace

                text = remove_special_tokens_preserve_whitespace(output.new_text)
                # Mirror BatchedEngine.stream_generate (batched.py:1062-1081):
                # at finish, text carries the accumulated full text so
                # stream_chat's _fallback_parse_tool_calls can see the whole
                # XML tool-call block. Without this, text is only the last
                # per-token delta and the fallback parses nothing — tool calls
                # leak to the client as plain text (same regression as #203).
                if output.finished and output.output_text:
                    from ..api.utils import clean_special_tokens

                    full_text = clean_special_tokens(output.output_text)
                else:
                    full_text = text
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
                    # #1763: per-chunk logprobs + token ids, mirroring
                    # BatchedEngine.stream_generate.
                    logprobs=_host_logprobs(output.logprobs),
                    new_token_ids=output.new_token_ids,
                    time_to_first_token=_ttft,
                    generation_tokens_per_second=_tok_s,
                    model_load_duration=self._model_load_duration,
                )
        except GeneratorExit:
            logger.info(
                "[vlm_stream_generate] GeneratorExit for request %s", request_id
            )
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
        if not self._loaded:
            await self.start()
        loop = asyncio.get_running_loop()
        # _process_chat_messages runs MLX (_prepare_vision_inputs computes the
        # vision features + mx.synchronize/clear_cache), so it must run on the
        # MLX executor thread. That executor is max_workers=1 and a running
        # callable cannot be preempted by ThreadPoolExecutor, so wrapping
        # run_in_executor in asyncio.wait_for is a FALSE timeout: on timeout
        # the asyncio Future cancels but the MLX task keeps running and holds
        # the sole MLX thread, stalling every subsequent generate() (and this
        # chat's own generate step) until it finishes - the client sees a
        # TimeoutError while the engine is wedged. Vision prep is bounded
        # (image/video decode + one vision forward), so await it directly and
        # let it complete; per-request timeouts are enforced at the HTTP
        # layer. (code-review finding #9)
        (
            prompt,
            vlm_embeds,
            vlm_kwargs,
            image_hash,
            cache_key_start,
            cache_key_ranges,
        ) = await loop.run_in_executor(
            self._engine._mlx_executor,
            self._process_chat_messages,
            messages,
            tools,
            kwargs,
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
            vlm_inputs_embeds=vlm_embeds,
            vlm_extra_kwargs=vlm_kwargs,
            vlm_image_hash=image_hash,
            vlm_cache_key_start=cache_key_start,
            vlm_cache_key_ranges=cache_key_ranges,
            **kwargs,
        )
        if tools and not gen.tool_calls:
            gen = _fallback_parse_tool_calls(gen, self._tokenizer, tools)
        # Non-streaming path bypasses the output router, so reasoning tags
        # (e.g. Qwen3's chat-template-injected "Here's a thinking process:"
        # preamble) leak into gen.text and consume the token budget without
        # producing a real answer. Strip them via the configured reasoning
        # parser so gen.text is the final content.
        gen = _apply_reasoning_parser(
            gen,
            self._model_settings,
            kwargs.get("chat_template_kwargs"),
            self._model_name,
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
        loop = asyncio.get_running_loop()
        (
            prompt,
            vlm_embeds,
            vlm_kwargs,
            image_hash,
            cache_key_start,
            cache_key_ranges,
        ) = await loop.run_in_executor(
            self._engine._mlx_executor,
            self._process_chat_messages,
            messages,
            tools,
            kwargs,
        )
        # 流式增量中抑制原始工具调用标记 — 与 BatchedEngine.stream_chat 同步
        # (Qwen taught format 的 "<function=...>...</function>" markup 会在
        # delta 里透传, finish 时虽解析为 tool_use 块, 已发出的 text 增量
        # 无法撤回). 按请求建抑制器, feed 每个 delta, finish 时 flush 余量.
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
            vlm_inputs_embeds=vlm_embeds,
            vlm_extra_kwargs=vlm_kwargs,
            vlm_image_hash=image_hash,
            vlm_cache_key_start=cache_key_start,
            vlm_cache_key_ranges=cache_key_ranges,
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

    # -- Utilities --

    def build_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        enable_thinking: bool | None = None,
    ) -> str | None:
        # #1445: text-only requests served by this engine (the common case —
        # every Claude Code turn on a Qwen3.5 VLM) had no cheap exact token
        # count, so compute_prompt_tokens_for_messages returned 0 for MLLM
        # engines and both context preflights plus X-Context-Budget were
        # dead. Renders the same template _prepare_vision_inputs renders,
        # with the same system-message merge, so the count matches the
        # real prompt. Returns None when images are present: their token
        # cost depends on the vision preprocessing and is not counted here.
        text_messages, images, _, _ = extract_images_from_messages(messages)
        if images:
            return None

        template_target = self._processor
        if not hasattr(template_target, "apply_chat_template"):
            template_target = getattr(self._processor, "tokenizer", self._processor)

        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if tools:
            from ..api.tool_calling import convert_tools_for_template

            template_kwargs["tools"] = convert_tools_for_template(tools)
        thinking = self._enable_thinking if enable_thinking is None else enable_thinking
        if thinking is not None:
            template_kwargs["enable_thinking"] = thinking

        systems = [m for m in text_messages if m.get("role") in ("system", "developer")]
        others = [
            m for m in text_messages if m.get("role") not in ("system", "developer")
        ]
        if systems:
            sys_text = "\n\n".join(
                m.get("content", "") for m in systems if m.get("content")
            )
            merged = [{"role": "system", "content": sys_text}] + others
        elif others:
            merged = [
                {"role": "system", "content": "You are a helpful assistant."}
            ] + others
        else:
            return None

        return template_target.apply_chat_template(merged, **template_kwargs)

    def count_chat_tokens(
        self, messages: list[dict[str, Any]], tools: list[dict] | None = None
    ) -> int:
        text_messages, _, _, _ = extract_images_from_messages(messages)
        prompt = (
            "\n".join(f"{m['role']}: {m['content']}" for m in text_messages)
            + "\nassistant:"
        )
        return len(self._tokenizer.encode(prompt))

    def get_stats(self) -> dict[str, Any]:
        return self.get_enginecore_stats("vlm")

    def get_cache_stats(self) -> dict[str, Any] | None:
        return self.get_enginecore_cache_stats()

    def __repr__(self) -> str:
        status = "running" if self._loaded else "stopped"
        return f"<VLMBatchedEngine model={self._model_name} status={status}>"
