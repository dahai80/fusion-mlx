# SPDX-License-Identifier: Apache-2.0
"""
Model discovery for FusionMLX multi-model serving.

This module scans a model directory and discovers available models,
estimating memory usage for each.

Supports:
- LLM models: Use BatchedEngine for continuous batching with paged KV cache
- VLM models: Use VLMBatchedEngine for vision-language model inference
- Embedding models: Use EmbeddingEngine for batch embedding generation
- Reranker models: Use RerankerEngine for document reranking
- Audio STT models: Use STTEngine for speech-to-text (Whisper, Qwen3-ASR, ...)
- Audio TTS models: Use TTSEngine for text-to-speech (Qwen3-TTS, Kokoro, ...)
"""

import contextlib
import json
import logging
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

ModelType = Literal[
    "llm",
    "vlm",
    "embedding",
    "reranker",
    "ner",
    "audio_stt",
    "audio_tts",
    "audio_sts",
    "image",
    "image_matting",
    "video",
    # #1260: speculative-decoding draft checkpoints (DFlash2DraftModel etc.)
    # are discovered and annotated but never standalone-servable.
    "draft",
]
EngineType = Literal[
    "batched",
    "vlm",
    "embedding",
    "reranker",
    "ner",
    "audio_stt",
    "audio_tts",
    "audio_sts",
    "image_gen",
    "image_matting",
    "video_gen",
    # #1260: draft checkpoints have no engine — get_engine refuses them.
    "draft",
]

# #1260: speculative-decoding draft architectures. A draft checkpoint is
# attachable to its teacher (dflash_config.target_layer_ids) but has no
# lm_head-complete standalone chat capability; serving it standalone 500s
# mid-load. Discovered as model_type "draft" so the list can annotate it
# and get_engine can refuse with an explicit 4xx instead of a 500.
DRAFT_ARCHITECTURES: set[str] = {
    "DFlash2DraftModel",
}

# Config sub-config keys that mark a checkpoint as a spec-decode draft
# regardless of its architecture name.
_DRAFT_CONFIG_KEYS = ("dflash_config", "draft_config")

# Known VLM (Vision-Language Model) types from mlx-vlm
VLM_MODEL_TYPES = {
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "gemma3",
    "gemma4",
    "gemma4_unified",
    "diffusion_gemma",
    "llava",
    "llava_next",
    "llava-qwen2",
    "llava_qwen2",  # underscore form — matches FastVLM checkpoints on disk
    "mllama",
    "idefics3",
    "internvl_chat",
    "phi3_v",
    "paligemma",
    "mistral3",
    "pixtral",
    "molmo",
    "molmo2",
    "bunny_llama",
    "multi_modality",
    "florence2",
    "deepseekocr",
    "deepseekocr_2",
    "dots_ocr",
    "glm_ocr",
    "minimax_m3_vl",
    "minicpmv",
    "phi4_siglip",
    "phi4mm",
    "youtu_vl",
}

# Text-only model families that are implemented in mlx-vlm rather than
# mlx-lm. They still use the VLM engine because that path loads mlx-vlm
# models and adapts their language model to FusionMLX's scheduler.
VLM_NATIVE_TEXT_MODEL_TYPES = {
    "cohere2_moe",
    "minimax_m3",
}

# Known VLM architectures
VLM_ARCHITECTURES = {
    "LlavaForConditionalGeneration",
    "LlavaNextForConditionalGeneration",
    "Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",  # Qwen3.5/3.6 dense hybrid-recurrent VLM wrapper; text-only quants keep the arch but drop vision_config
    "MllamaForConditionalGeneration",
    "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
    "InternVLChatModel",
    "Idefics3ForConditionalGeneration",
    "PaliGemmaForConditionalGeneration",
    "Phi3VForCausalLM",
    "Pixtral",
    "MolmoForCausalLM",
    "Molmo2ForConditionalGeneration",
    "LlavaQwen2ForCausalLM",  # apple/FastVLM (all sizes)
    "Florence2ForConditionalGeneration",
}

# Known embedding model types from mlx-embeddings
EMBEDDING_MODEL_TYPES = {
    "bert",
    "xlm-roberta",
    "xlm_roberta",
    "modernbert",
    "siglip",
    "colqwen2_5",
    "colqwen2-5",
}

# Model types that have both embedding and LLM variants.
# These require architecture-based disambiguation via EMBEDDING_ARCHITECTURES.
AMBIGUOUS_EMBEDDING_MODEL_TYPES = {
    "qwen3",
    "gemma3-text",
    "gemma3_text",
    "lfm2",
}

# Wan2.2 video sub-types that appear as the config.json ``model_type`` field.
# Models shipping these may omit the ``configuration.json`` task manifest that
# ``_is_video_model`` checks first, so we fall back to recognizing the
# config.json model_type directly. Still gated on diffusers subdirs below.
VIDEO_CONFIG_MODEL_TYPES = {
    "t2v",
    "i2v",
    "ti2v",
    # SkyReels-V3 分支类型 (fix #128): config.json 中 model_type 为 r2v_14b/a2v_19b/v2v_14b
    # 不在 VIDEO_CONFIG_MODEL_TYPES 中致 _is_video_model 返回 False 误判为 LLM
    "r2v_14b",
    "a2v_19b",
    "v2v_14b",
    # VACE (Video-Conditioned Auxiliary Control Encoding): Wan2.1-VACE-14B uses
    # model_type="vace" in config.json with dit/ subdirectory.
    "vace",
}

# Diffusers ``model_index.json`` ``_class_name`` -> task. Raw diffusers
# image/video models ship ``model_index.json`` (not ``configuration.json``),
# so without this map discovery misclassifies them as ``llm`` (方案B, #158).
# Consulted by ``_is_task_model`` as a fallback when no task manifest exists.
DIFFUSERS_PIPELINE_TASKS = {
    "Flux2KleinPipeline": "text-to-image",
    "FluxPipeline": "text-to-image",
    "FluxImg2ImgPipeline": "text-to-image",
    "FluxInpaintPipeline": "text-to-image",
    "FluxControlNetPipeline": "text-to-image",
    "FluxDepthPipeline": "text-to-image",
    "FluxFillPipeline": "text-to-image",
    "FluxKontextPipeline": "text-to-image",
    "FluxReduxPipeline": "text-to-image",
    "StableDiffusionPipeline": "text-to-image",
    "StableDiffusionXLPipeline": "text-to-image",
    "StableDiffusion3Pipeline": "text-to-image",
    "StableDiffusion3Img2ImgPipeline": "text-to-image",
    "PixArtAlphaPipeline": "text-to-image",
    "PixArtSigmaPipeline": "text-to-image",
    "CogView3Pipeline": "text-to-image",
    "CogView4Pipeline": "text-to-image",
    "WuerstchenPipeline": "text-to-image",
    "StableCascadePriorPipeline": "text-to-image",
    "StableCascadeDecoderPipeline": "text-to-image",
    "Kandinsky3Pipeline": "text-to-image",
    "LTXImagePipeline": "text-to-image",
    "LTXVideoPipeline": "text-to-video",
    "WanPipeline": "text-to-video",
    "WanTextToVideoPipeline": "text-to-video",
    "WanImageToVideoPipeline": "text-to-video",
    # MiniMax-H3 ships model_index.json with _class_name="MiniMaxH3Pipeline"
    # and no top-level config.json, so without this entry _is_video_model
    # returns False and the FL2VA/Ref2VA partitions are never discovered
    # (#597). Partition (fl2va/ref2va) is resolved by MiniMaxH3Backend.detect.
    "MiniMaxH3Pipeline": "text-to-video",
    # Official MiniMaxAI/MiniMax-H3 ships MiniMaxH3ModularPipeline (modular
    # diffusers layout with FL2VA/ subdirs); same video backend as above.
    "MiniMaxH3ModularPipeline": "text-to-video",
    # Qwen-Image-2.1 ships model_index.json with _class_name=
    # "QwenImage21Pipeline" and a 4-channel RGBA VAE (out_channels=4).
    # Without this entry _is_image_model returns False (no task manifest,
    # not the Comfy FLUX.2 single-file layout) and discovery falls through
    # to "llm" — the model never reaches ImageGenEngine. PR#736 vendor.
    "QwenImage21Pipeline": "text-to-image",
    # Qwen-Image-Edit ships model_index.json with _class_name=
    # "QwenImageEditPlusPipeline" (official Qwen/Qwen-Image-Edit-2509) or
    # "QwenImageEditPipeline" (older/community builds), plus the txt2img
    # siblings. Without these the repo was classified "llm" and never
    # discovered as an image model, so /v1/images/generations could not
    # address it (#1375).
    "QwenImagePipeline": "text-to-image",
    "QwenImageImg2ImgPipeline": "text-to-image",
    "QwenImageInpaintPipeline": "text-to-image",
    "QwenImageEditPipeline": "text-to-image",
    "QwenImageEditPlusPipeline": "text-to-image",
}

# Known embedding architectures
EMBEDDING_ARCHITECTURES = {
    "BertModel",
    "BertForMaskedLM",
    "XLMRobertaModel",
    "XLMRobertaForMaskedLM",
    "ModernBertModel",
    "ModernBertForMaskedLM",
    "Qwen3ForTextEmbedding",
    "SiglipModel",
    "SiglipVisionModel",
    "SiglipTextModel",
}

# Supported reranker architectures
SUPPORTED_RERANKER_ARCHITECTURES = {
    "ModernBertForSequenceClassification",  # via mlx-embeddings
    "XLMRobertaForSequenceClassification",  # fusion-mlx native implementation
    "JinaForRanking",  # Jina v3 listwise reranker
}

# Supported NER (Named Entity Recognition) architectures
NER_ARCHITECTURES = {
    "SpaModel",
    "GLiNERModel",
}

# CausalLM-based reranker architectures.
# These are standard CausalLM models fine-tuned for reranking via yes/no logit scoring.
# Detected by architecture + heuristic (model name or tokenizer hints).
CAUSAL_LM_RERANKER_ARCHITECTURES = {
    "Qwen3ForCausalLM",
}

# CausalLM-based embedding architectures.
# These use a standard CausalLM architecture but are fine-tuned for embeddings
# (no lm_head weights). Detected by architecture + directory name heuristic.
CAUSAL_LM_EMBEDDING_ARCHITECTURES = {
    "Qwen3ForCausalLM",  # Qwen3-Embedding uses CausalLM arch without lm_head
    "Qwen2ForCausalLM",  # jina-code-embeddings & similar; only treated as an
    # embedding when the dir-name heuristic (_is_causal_lm_embedding) also
    # matches, so Qwen2/Qwen2.5 chat models are unaffected.
}

# Multimodal (VLM-based) reranker architectures.
# These share an architecture with VLM chat models but are fine-tuned for
# reranking. Loaded via mlx-embeddings' model.process() API. Distinguished
# from VLM chat by directory name heuristic.
MULTIMODAL_RERANKER_ARCHITECTURES = {
    "Qwen3VLForConditionalGeneration",  # Qwen3-VL-Reranker
}

# Multimodal (VLM-based) embedding architectures.
# Same arch as the reranker variant; distinguished by directory name hint.
MULTIMODAL_EMBEDDING_ARCHITECTURES = {
    "Qwen3VLForConditionalGeneration",  # Qwen3-VL-Embedding
}

# Unsupported reranker architectures (future support)
UNSUPPORTED_RERANKER_ARCHITECTURES = {
    "BertForSequenceClassification",
    "Qwen3ForSequenceClassification",
}

# All known reranker architectures (for model type detection)
RERANKER_ARCHITECTURES = (
    SUPPORTED_RERANKER_ARCHITECTURES | UNSUPPORTED_RERANKER_ARCHITECTURES
)

# Unsupported model types — detected and skipped during discovery.
# Only top-level config fields are checked; nested audio_config/tts_config in
# multimodal models (e.g., MiniCPM-o) won't trigger this.
# Note: "whisper" and "qwen3_tts" were previously listed here but are now
# handled as audio types (audio_stt / audio_tts) — see AUDIO_* sets below.
UNSUPPORTED_MODEL_TYPES: set[str] = set()

UNSUPPORTED_ARCHITECTURES: set[str] = set()

# ---------------------------------------------------------------------------
# Audio model detection — dynamically loaded from mlx-audio when available
# ---------------------------------------------------------------------------
#
# mlx-audio maintains MODEL_REMAPPING dicts (model_type → module directory)
# and model directories under mlx_audio/{stt,tts,sts}/models/. We read these
# at import time so FusionMLX automatically recognises new audio model families
# when mlx-audio is updated.  Falls back to static sets when mlx-audio is
# not installed.
#
# Some base LLM model_types (qwen3, llama, …) collide with mlx-audio TTS
# model directory names because mlx-audio extends these architectures for
# audio.  We exclude them so a plain Qwen3 LLM is not misdetected as TTS.

_LLM_TYPE_COLLISIONS = {"qwen3", "llama", "dense"}


def _build_audio_detection_sets():
    """Build STT/TTS/STS model-type sets from mlx-audio at import time.

    Returns (stt_types, tts_types, sts_types) where each is a set of
    model_type strings that should trigger audio detection.
    """
    try:
        from pathlib import Path as _P

        import mlx_audio as _mla

        _base = _P(_mla.__file__).parent

        def _dir_names(subdir: str) -> set:
            d = _base / subdir / "models"
            if d.is_dir():
                return {
                    p.name
                    for p in d.iterdir()
                    if p.is_dir() and not p.name.startswith("__")
                }
            return set()

        # TTS: MODEL_REMAPPING keys + model dir names
        from mlx_audio.tts.utils import MODEL_REMAPPING as _tts_remap

        tts = set(_tts_remap.keys()) | _dir_names("tts")

        # STT: MODEL_REMAPPING keys + model dir names
        from mlx_audio.stt.utils import MODEL_REMAPPING as _stt_remap

        stt = set(_stt_remap.keys()) | _dir_names("stt")

        # STS: model dir names only (no unified utils/remapping)
        sts = _dir_names("sts")

        # Strip base-LLM names that collide with audio model dirs
        tts -= _LLM_TYPE_COLLISIONS
        stt -= _LLM_TYPE_COLLISIONS

        logger.debug(
            "Audio detection sets loaded from mlx-audio: STT=%d, TTS=%d, STS=%d",
            len(stt),
            len(tts),
            len(sts),
        )
        return stt, tts, sts

    except Exception:
        logger.debug("mlx-audio not available — using static audio detection sets")
        # Static fallback so model discovery still works without mlx-audio
        _stt = {"whisper", "qwen3_asr", "parakeet", "qwen2_audio"}
        _tts = {
            "qwen3_tts",
            "kokoro",
            "chatterbox",
            "vibevoice",
            "vibevoice_streaming",
            "kugelaudio",
            "audiodit",
            "spark",
        }
        _sts = {"deepfilternet", "mossformer2_se", "sam_audio", "lfm_audio"}
        return _stt, _tts, _sts


_AUDIO_SETS_CACHE: tuple[set, set, set] | None = None


def _get_audio_sets():
    global _AUDIO_SETS_CACHE
    if _AUDIO_SETS_CACHE is None:
        _AUDIO_SETS_CACHE = _build_audio_detection_sets()
    return _AUDIO_SETS_CACHE


def __getattr__(name):
    if name == "AUDIO_STT_MODEL_TYPES":
        return _get_audio_sets()[0]
    if name == "AUDIO_TTS_MODEL_TYPES":
        return _get_audio_sets()[1]
    if name == "AUDIO_STS_MODEL_TYPES":
        return _get_audio_sets()[2]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Architecture-based detection — these are checked before model_type and
# are always static because architecture strings are stable identifiers.
AUDIO_STT_ARCHITECTURES = {
    "WhisperForConditionalGeneration",
    "Qwen3ASRForConditionalGeneration",
    "ParakeetForCTC",
    "Qwen2AudioForConditionalGeneration",
}

AUDIO_TTS_ARCHITECTURES = {
    "KokoroForConditionalGeneration",
    "Qwen3TTSForConditionalGeneration",
    "ChatterboxForConditionalGeneration",
    "VibeVoiceForConditionalGeneration",
    "VibeVoiceStreamingForConditionalGenerationInference",
    "KugelAudioForConditionalGeneration",
}

AUDIO_STS_ARCHITECTURES = {
    "DeepFilterNetModel",
    "MossFormer2SEModel",
    "SAMAudio",
    "LFM2AudioModel",
}


@dataclass
class DiscoveredModel:
    """Information about a discovered model."""

    model_id: str  # Directory name (e.g., "llama-3b")
    model_path: str  # Full path to model directory
    model_type: ModelType  # "llm", "vlm", "embedding", or "reranker"
    engine_type: EngineType  # "batched", "vlm", "embedding", or "reranker"
    estimated_size: int  # Estimated memory usage in bytes
    config_model_type: str = (
        ""  # Raw model_type from config.json (e.g., "deepseekocr_2")
    )
    thinking_default: bool | None = (
        None  # True if model thinks by default, False if not, None if unknown
    )
    preserve_thinking_default: bool | None = (
        None  # True when template supports preserve_thinking (Qwen 3.6+)
    )
    model_context_length: int | None = (
        None  # Declared context length from config.json (None if unknown)
    )
    source_type: str = "local"  # "local" or "hf_cache"
    source_repo_id: str | None = None  # HuggingFace repo id for cache-backed models


@dataclass(frozen=True)
class HfCacheEntry:
    """Resolved HuggingFace Hub cache entry."""

    snapshot_path: Path
    model_id: str
    source_repo_id: str


def _is_unsupported_model(model_path: Path) -> bool:
    """
    Check if model is an unsupported type that should be skipped during discovery.

    Audio models (STT/TTS) are NOT unsupported — they are detected as
    "audio_stt" or "audio_tts" by detect_model_type() and served via
    their own engine types.

    Only checks top-level config fields. Multimodal models with nested
    audio_config/tts_config (e.g., MiniCPM-o) are not affected.
    """
    config_path = model_path / "config.json"
    if not config_path.exists():
        return False

    try:
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    architectures = config.get("architectures", [])
    for arch in architectures:
        if arch in UNSUPPORTED_ARCHITECTURES:
            return True

    model_type = config.get("model_type", "")
    normalized = model_type.lower().replace("-", "_")
    return (
        normalized in UNSUPPORTED_MODEL_TYPES or model_type in UNSUPPORTED_MODEL_TYPES
    )


def _is_draft_model(model_path: Path) -> bool:
    # #1260: True when the checkpoint is a speculative-decoding draft —
    # a known draft architecture, any architecture whose name contains
    # "draft", or a spec-decode draft sub-config (dflash_config).
    config_path = model_path / "config.json"
    if not config_path.exists():
        return False

    try:
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    if any(key in config for key in _DRAFT_CONFIG_KEYS):
        return True

    architectures = config.get("architectures", [])
    return any(
        arch in DRAFT_ARCHITECTURES or "draft" in arch.lower() for arch in architectures
    )


def _effective_model_name(model_path: Path) -> str:
    """Name used for keyword heuristics.

    For HF Hub cache entries the model directory is the snapshot commit hash
    (e.g. ``models--mlx-community--Qwen3-Reranker-0.6B-4bit/snapshots/<hash>/``),
    so ``model_path.name`` is the hash and carries no model identity. Walk up
    to the ``models--org--repo`` ancestor and decode it; fall back to the
    immediate name for flat local layouts.
    """
    cur = model_path
    for _ in range(4):
        if cur.name.startswith("models--"):
            encoded = cur.name[len("models--") :]
            return encoded.replace("--", "/")
        if cur.parent == cur:
            break
        cur = cur.parent
    return model_path.name


def _is_causal_lm_reranker(model_path: Path) -> bool:
    """
    Heuristic check for CausalLM models fine-tuned as rerankers.

    CausalLM rerankers (e.g., Qwen3-Reranker) use the same architecture as
    their base LLMs but are fine-tuned to output yes/no logits for relevance
    scoring. We detect them by checking the model directory name for "reranker"
    or "rerank" keywords, since config.json is identical to a standard LLM.
    """
    name_lower = _effective_model_name(model_path).lower()
    return "reranker" in name_lower or "rerank" in name_lower


def _is_causal_lm_embedding(model_path: Path) -> bool:
    """
    Heuristic check for CausalLM models fine-tuned as embedding models.

    CausalLM embeddings (e.g., Qwen3-Embedding) use the same architecture as
    their base LLMs but are fine-tuned for embeddings and ship without lm_head
    weights. We detect them by checking the model directory name for "embedding"
    or "embed" keywords, since config.json is identical to a standard LLM.
    """
    name_lower = _effective_model_name(model_path).lower()
    return "embedding" in name_lower or "embed" in name_lower


def _has_sentence_transformers_embedding_pipeline(model_path: Path) -> bool:
    """
    Detect sentence-transformers style embedding exports via modules.json.

    This allows FusionMLX to recognize embedding exports whose base transformer
    architecture is ambiguous (for example gemma3_text) but which include
    sentence-transformers pooling/normalization modules.
    """
    modules_path = model_path / "modules.json"
    if not modules_path.exists():
        return False

    try:
        with open(modules_path) as f:
            modules = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(modules, list):
        return False

    module_types = {
        module.get("type", "") for module in modules if isinstance(module, dict)
    }
    if "sentence_transformers.models.Transformer" not in module_types:
        return False

    return any(
        module_type.startswith("sentence_transformers.models.")
        and module_type != "sentence_transformers.models.Transformer"
        for module_type in module_types
    )


def _looks_like_nemo_asr_config(config: dict) -> bool:
    """Return True for NeMo ASR exports that omit HF ``model_type``.

    NVIDIA Parakeet TDT/CTC MLX conversions keep the original NeMo ASR
    training config instead of a HuggingFace-style ``model_type`` or
    ``architectures`` field.  mlx-audio can load these models by name, but
    FusionMLX must still classify them as STT during discovery or they fall through
    to the LLM engine and fail with a misleading ``'model_type'`` error.

    Only top-level NeMo ASR module targets are considered so multimodal models
    with nested ``audio_config`` sections are not misclassified.
    """
    if not isinstance(config, dict):
        return False

    module_targets: list[str] = []
    for key in ("preprocessor", "encoder", "decoder", "joint"):
        value = config.get(key)
        if isinstance(value, dict):
            target = value.get("_target_")
            if isinstance(target, str):
                module_targets.append(target.lower())

    if not any("nemo.collections.asr" in target for target in module_targets):
        return False

    # NeMo ASR configs include an audio preprocessor plus tokenizer/decoder
    # metadata.  Requiring these keeps the heuristic narrow while covering
    # Parakeet TDT exports whose config has no model_type at all.
    preprocessor = config.get("preprocessor")
    has_audio_preprocessor = isinstance(preprocessor, dict) and (
        "audio" in str(preprocessor.get("_target_", "")).lower()
        or "melspectrogram" in str(preprocessor.get("_target_", "")).lower()
    )
    has_asr_head = isinstance(config.get("decoder"), dict) or isinstance(
        config.get("joint"), dict
    )
    has_tokenizer = isinstance(config.get("tokenizer"), dict)
    return has_audio_preprocessor and has_asr_head and has_tokenizer


def _has_vision_subconfig(config: dict) -> bool:
    """
    Return True if ``config`` carries evidence of a vision sub-config.

    Three keys cover the conventions in the wild:

    - ``vision_config`` — most VLMs (Qwen2-VL, Gemma3, LLaVA-Next, ...).
    - ``vit_config`` — Molmo / Molmo2 family.
    - ``mm_vision_tower`` — older LLaVA family including FastVLM's
      ``llava_qwen2``. The check is non-empty-only: a config-stub text-only
      quant could in principle declare a tower path it doesn't ship weights
      for, but in practice bf16 FastVLM ships a real path string.

    Qwen3.5/3.6 text-only quants carry a vision_config stub with
    ``deepstack_visual_indexes: []`` — these are NOT VLMs. We detect
    this by checking for an empty visual index list.

    Used by the VLM classifier in :func:`detect_model_type` and by other
    paths (``oq``, admin model info) that need to ask "is this a VLM?".
    """
    if "vision_config" in config:
        vcfg = config["vision_config"]
        if isinstance(vcfg, dict):
            idx = vcfg.get("deepstack_visual_indexes")
            if isinstance(idx, list) and len(idx) == 0:
                # deepstack_visual_indexes=[] means deepstack doesn't use visual
                # layers — but the model may still ship a full vision encoder
                # (depth/hidden_size/num_heads present).  Only treat as text-only
                # when the vision_config is truly a stub (no encoder layers).
                has_encoder = (
                    vcfg.get("depth", 0) > 0
                    or vcfg.get("hidden_size", 0) > 0
                    or vcfg.get("num_heads", 0) > 0
                )
                if not has_encoder:
                    return False
        return True
    if "vit_config" in config:
        return True
    if config.get("mm_vision_tower"):
        return True
    return False


_mlx_vlm_support_cache: dict[str, bool] = {}


def mlx_vlm_supports_model_type(model_type: str) -> bool:
    """True when mlx-vlm can resolve this model_type to an architecture.

    Mirrors the import probe in ``mlx_vlm.utils.get_model_and_args``: it
    tries ``mlx_vlm.models.<type>`` then
    ``mlx_vlm.speculative.drafters.<type>`` and fails with
    ``ValueError: Model type <type> not supported`` when neither exists.
    A checkpoint classified as VLM but unsupported by mlx-vlm crashes the
    VLM engine at load (measured: Qwen4-35B-A3B-oQ4e-mtp ships
    ``processor_config.json`` + a ``vision_config``; mlx-vlm has no
    ``qwen4_moe`` module yet, so startup died). Callers use this to serve
    the checkpoint through the text LLM path instead.
    """
    if not model_type:
        return False
    cached = _mlx_vlm_support_cache.get(model_type)
    if cached is not None:
        return cached
    supported = False
    try:
        import importlib

        for pkg in ("mlx_vlm.models", "mlx_vlm.speculative.drafters"):
            try:
                importlib.import_module(f"{pkg}.{model_type}")
                supported = True
                break
            except ImportError as exc:
                if model_type not in str(exc):
                    # Unrelated import failure: treat as supported rather
                    # than silently re-typing a loadable model as text.
                    logger.warning(
                        "mlx_vlm probe for %s raised unrelated ImportError: %s",
                        model_type,
                        exc,
                    )
                    supported = True
                    break
    except Exception as exc:
        logger.warning(
            "mlx_vlm support probe failed for %s (%s); assuming supported",
            model_type,
            exc,
        )
        supported = True
    _mlx_vlm_support_cache[model_type] = supported
    return supported


def _architecture_indicates_causal_lm(architectures: list[str]) -> bool:
    """True when ``architectures`` describe a text causal LM (not mlx-audio STS).

    Liquid LFM text checkpoints (LFM2, LFM2.5 MoE, etc.) use ``lfm*`` model
    types and ``*ForCausalLM`` classes. mlx-audio LFM STS uses ``LFM2AudioModel``
    and is handled earlier via :data:`AUDIO_STS_ARCHITECTURES`.
    """
    return any("causallm" in arch.lower() for arch in architectures)


def detect_model_type(model_path: Path) -> ModelType:
    """
    Detect model type from config.json.

    Checks:
    1. architectures field for reranker-specific classes (SequenceClassification)
    2. CausalLM-based reranker/embedding detection (architecture + directory name)
    3. sentence-transformers pipeline detection via modules.json
    4. architectures field for embedding-specific classes
    5. model_type field against known embedding types (unambiguous only)
    6. VLM detection via architectures, model_type, or vision sub-config
       presence (``vision_config`` / ``vit_config`` / non-empty
       ``mm_vision_tower`` — see :func:`_has_vision_subconfig`)
    7. Audio model detection (STT/TTS/STS)

    Args:
        model_path: Path to model directory

    Returns:
        Model type: "llm", "vlm", "embedding", "reranker", "audio_stt", "audio_tts", or "audio_sts"
    """
    # #1663: explicit model-config.json override wins over detection —
    # ``models.<dir-name>.type`` lets operators pin engine kind (image,
    # video, ...) that weight/config heuristics cannot express.
    from ..config import get_model_type_overrides

    override = get_model_type_overrides().get(model_path.name)
    if override is not None:
        logger.info(
            "model type override from model-config.json: %s -> %s",
            model_path.name,
            override,
        )
        return override
    # #1782: Inkling-2 ships a vision_config (multimodal checkpoint) but
    # mlx_vlm has no inkling2_loop model class — the vendored support
    # (fusion_mlx/patches/inkling2, mlx-lm PR 2086) is text-side only.
    # Classify as LLM so serve dispatches BatchedEngine; vision support
    # is an upstream follow-up.
    try:
        inkling_cfg = json.loads((model_path / "config.json").read_text())
        if inkling_cfg.get("model_type") == "inkling2_loop":
            logger.info("Inkling-2 checkpoint served as text LLM (#1782)")
            return "llm"
    except (OSError, json.JSONDecodeError):
        pass
    # #1663: BiRefNet matting checkpoints (config.json model_type
    # "birefnet") are image models but need MattingEngine, not ImageGen.
    try:
        import json as _json

        with open(model_path / "config.json") as f:
            _cfg = _json.load(f)
        if isinstance(_cfg, dict) and _cfg.get("model_type") == "birefnet":
            return "image_matting"
    except (OSError, ValueError):
        pass
    if _is_image_model(model_path):
        return "image"
    if _is_video_model(model_path):
        return "video"
    # #1086: 3D shape generators (Hunyuan3D-2.1) and MuseTalk lip-sync models
    # are non-text specialty models served by dedicated routes. Without this
    # they fell through to the "llm" default and advertised text_generation.
    if _is_specialty_generative_model(model_path):
        return "image"
    # GLiNER NER models ship gliner_config.json (no config.json); the gliner
    # package reads it directly. Without this, ModelDiscovery skips the dir
    # entirely (_is_model_dir) and the NER route 404s on every gliner model.
    if (model_path / "gliner_config.json").exists():
        return "ner"

    # #1260: spec-decode draft checkpoints are annotated, never standalone-
    # servable. Checked before the LLM fall-through so a draft config whose
    # model_type collides with a chat family cannot land in "llm".
    if _is_draft_model(model_path):
        return "draft"

    config_path = model_path / "config.json"
    if not config_path.exists():
        return "llm"

    try:
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return "llm"

    # Check architectures field for reranker first (more specific)
    architectures = config.get("architectures", [])
    for arch in architectures:
        if arch in RERANKER_ARCHITECTURES:
            return "reranker"

    # Check architectures field for NER models
    for arch in architectures:
        if arch in NER_ARCHITECTURES:
            return "ner"

    # Check for CausalLM-based rerankers (e.g., Qwen3-Reranker).
    # These use a standard CausalLM architecture but are fine-tuned for reranking
    # via yes/no logit scoring. Detected by architecture + model directory name hint.
    for arch in architectures:
        if arch in CAUSAL_LM_RERANKER_ARCHITECTURES:
            if _is_causal_lm_reranker(model_path):
                return "reranker"

    # Check for CausalLM-based embeddings (e.g., Qwen3-Embedding).
    # These use a standard CausalLM architecture but are fine-tuned for embeddings
    # and ship without lm_head weights. Detected by architecture + directory name hint.
    for arch in architectures:
        if arch in CAUSAL_LM_EMBEDDING_ARCHITECTURES:
            if _is_causal_lm_embedding(model_path):
                return "embedding"

    # Check for multimodal (VLM-based) rerankers and embeddings.
    # Same architecture string as VLM chat models; distinguished by the
    # directory name heuristic. Must come before VLM detection below so
    # the reranker/embedding hint wins over default VLM classification.
    for arch in architectures:
        if arch in MULTIMODAL_RERANKER_ARCHITECTURES and _is_causal_lm_reranker(
            model_path
        ):
            return "reranker"
        if arch in MULTIMODAL_EMBEDDING_ARCHITECTURES and _is_causal_lm_embedding(
            model_path
        ):
            return "embedding"

    if _has_sentence_transformers_embedding_pipeline(model_path):
        return "embedding"

    # Check architectures field for embedding (before model_type to avoid
    # false positives from ambiguous model types like qwen3, gemma3-text)
    for arch in architectures:
        if arch in EMBEDDING_ARCHITECTURES:
            return "embedding"

    # Check model_type field for unambiguous embedding types
    model_type = config.get("model_type", "")
    # Normalize: replace hyphens with underscores and lowercase
    normalized_type = model_type.lower().replace("-", "_")

    if normalized_type in EMBEDDING_MODEL_TYPES or model_type in EMBEDDING_MODEL_TYPES:
        return "embedding"

    # Ambiguous embedding types (have both embedding and LLM variants):
    # only classified as embedding if architecture matched above
    if (
        normalized_type in AMBIGUOUS_EMBEDDING_MODEL_TYPES
        or model_type in AMBIGUOUS_EMBEDDING_MODEL_TYPES
    ):
        logger.info(
            f"Model type '{model_type}' has both embedding and LLM variants, "
            f"but architecture {architectures} is not an embedding architecture "
            "— treating as LLM"
        )

    if normalized_type in VLM_NATIVE_TEXT_MODEL_TYPES:
        logger.info(f"{model_type} detected as mlx-vlm native text model")
        return "vlm"

    # Check for VLM: architectures field
    # Some text-only quants (e.g., unsloth/gemma-4-31b-it-MLX-8bit) keep the VLM
    # architecture name but strip vision_config and vision weights.
    # For model families known to have text-only variants, require evidence
    # of a vision sub-config — see :func:`_has_vision_subconfig` for the
    # three keys we accept (``vision_config``, ``vit_config``,
    # ``mm_vision_tower``).
    for arch in architectures:
        if arch in VLM_ARCHITECTURES:
            if normalized_type in VLM_MODEL_TYPES and not _has_vision_subconfig(config):
                logger.info(
                    f"Architecture '{arch}' is a VLM architecture but no "
                    "vision_config / vit_config / mm_vision_tower found — "
                    "treating as LLM (text-only quant)"
                )
                break
            return "vlm"

    # Check for VLM: model_type field (only if vision capabilities are present)
    # Some model families (e.g., qwen3_5_moe) have both VLM and text-only variants.
    # Text-only quants won't carry a vision sub-config. gemma4_unified and
    # diffusion_gemma are exceptions: they are served by mlx-vlm regardless of
    # vision_config presence in config.json.
    if normalized_type in VLM_MODEL_TYPES:
        if normalized_type in {"gemma4_unified", "diffusion_gemma"}:
            logger.info(f"{model_type} detected as VLM (mlx-vlm native model)")
            return "vlm"
        if _has_vision_subconfig(config):
            return "vlm"
        logger.info(
            f"Model type '{model_type}' is in VLM_MODEL_TYPES but no "
            "vision_config / vit_config / mm_vision_tower found — "
            "treating as LLM (text-only quant)"
        )

    # Check for VLM: presence of a vision sub-config (fallback heuristic).
    # Catch-all for VLMs that aren't yet listed in VLM_MODEL_TYPES — but
    # only when mlx-vlm can actually load the model_type. A text-serving
    # checkpoint of a brand-new architecture ships a vision_config +
    # processor_config before mlx-vlm gains the arch; typing it vlm sends
    # it to the VLM engine, which dies with "Model type X not supported"
    # at startup (measured on Qwen4-35B-A3B-oQ4e-mtp / qwen4_moe).
    if _has_vision_subconfig(config):
        if model_type and not mlx_vlm_supports_model_type(model_type):
            logger.info(
                f"Model type '{model_type}' has a vision sub-config but "
                "mlx-vlm cannot load it yet — treating as LLM (text path)"
            )
        else:
            return "vlm"

    # Check for audio models — architectures take priority over model_type.
    # Only top-level architectures/model_type are inspected; nested audio_config
    # inside multimodal models (e.g., MiniCPM-o) does not trigger this path.
    #
    # Architecture check first (unambiguous):
    for arch in architectures:
        if arch in AUDIO_STT_ARCHITECTURES:
            return "audio_stt"

    # NeMo ASR exports such as mlx-community/parakeet-tdt-0.6b-v3 ship a
    # NeMo training config without HF model_type/architectures.  They are
    # still STT models and mlx-audio can load them by directory/repo name.
    if _looks_like_nemo_asr_config(config):
        return "audio_stt"
    for arch in architectures:
        if arch in AUDIO_TTS_ARCHITECTURES:
            return "audio_tts"
    for arch in architectures:
        if arch in AUDIO_STS_ARCHITECTURES:
            return "audio_sts"

    # model_type check (dynamically loaded from mlx-audio when available).
    # Check TTS before STT because some model_type values (e.g. "vibevoice")
    # appear in both sets — TTS is the more common category for these.
    _stt_types, _tts_types, _sts_types = _get_audio_sets()
    if normalized_type in _tts_types or model_type in _tts_types:
        return "audio_tts"
    if normalized_type in _stt_types or model_type in _stt_types:
        return "audio_stt"
    if normalized_type in _sts_types or model_type in _sts_types:
        return "audio_sts"
    # mlx-audio LFM STS may use an "lfm*" model_type without a known architecture
    # string yet. Liquid LFM *text* checkpoints share that prefix — disambiguate
    # with CausalLM architecture names (LFM2 / LFM2.5 MoE, future lfm* LMs).
    if (
        normalized_type.startswith("lfm")
        and normalized_type not in EMBEDDING_MODEL_TYPES
    ):
        if _architecture_indicates_causal_lm(architectures):
            return "llm"
        return "audio_sts"

    # Kokoro TTS ships a custom config (no model_type / architectures) with
    # distinctive istftnet + plbert keys. mlx-audio loads it by repo name;
    # mirror that here so discovery classifies it as audio_tts instead of
    # falling through to "llm" (which makes it unavailable on /v1/audio/speech).
    if "istftnet" in config or "plbert" in config:
        return "audio_tts"
    # DeepFilterNet (speech enhancement / STS) ships a config with df_order /
    # nb_erb / nb_df keys and no model_type/architectures. Without this, it
    # falls through to "llm" -> mlx_lm.load -> KeyError('model_type'). The
    # mlx-audio package loads it by repo name; mirror that here. Use
    # _effective_model_name so HF-cache snapshot hash dirs resolve to the
    # real repo id (e.g. iky1e/DeepFilterNet2-MLX).
    if "df_order" in config or "nb_erb" in config or "nb_df" in config:
        return "audio_sts"
    name_lower = _effective_model_name(model_path).lower()
    if "kokoro" in name_lower or "deepfilternet" in name_lower:
        return "audio_tts" if "kokoro" in name_lower else "audio_sts"

    # ACE-Step1.5 music generation (issue #988): DiT + VAE + external
    # Qwen3-Embedding text encoder. turbo config.json carries
    # audio_acoustic_hidden_dim / num_hidden_layers but no model_type —
    # detect by name so /v1/audio/music routes to MusicGenEngine.
    if "ace-step" in name_lower or "acestep" in name_lower:
        return "audio_music"

    # #1486: Spark-TTS (mlx-community conversions) carries model_type
    # "qwen2" / Qwen2ForCausalLM — the LLM base it shares weights with.
    # Without this name check it classifies as LLM and never appears on
    # /v1/audio/speech.
    if "spark" in name_lower:
        return "audio_tts"

    return "llm"


def detect_thinking_default(model_path: Path) -> bool | None:
    """Detect whether a model's chat template enables thinking by default.

    Inspects the Jinja chat template for ``enable_thinking`` references and
    determines the default behaviour:

    * **True** — model thinks by default (e.g. Qwen 3.x: only suppresses
      thinking when ``enable_thinking is false``).
    * **False** — model suppresses thinking by default (e.g. Gemma 4: only
      enables thinking when ``enable_thinking`` is truthy,
      ``default(false)``).
    * **None** — template does not reference ``enable_thinking`` (model has
      no thinking toggle).
    """
    # Try standalone Jinja file first, then tokenizer_config.json
    template_text = None
    jinja_path = model_path / "chat_template.jinja"
    if jinja_path.exists():
        with contextlib.suppress(OSError):
            template_text = jinja_path.read_text(encoding="utf-8")

    if template_text is None:
        tc_path = model_path / "tokenizer_config.json"
        if tc_path.exists():
            try:
                with open(tc_path) as f:
                    tc = json.load(f)
                template_text = tc.get("chat_template")
            except Exception:
                pass

    if not template_text or "enable_thinking" not in template_text:
        return None

    # Heuristic: if the template only disables thinking when explicitly
    # ``enable_thinking is false``, then thinking is ON by default.
    # If the template requires ``enable_thinking`` to be truthy or uses
    # ``default(false)``, then thinking is OFF by default.
    if "enable_thinking is false" in template_text:
        return True  # ON by default (Qwen pattern)
    if "default(false)" in template_text or "enable_thinking)" in template_text:
        return False  # OFF by default (Gemma pattern)

    return None


# Context-length keys, in priority order. Order mirrors HuggingFace
# Transformers conventions: ``max_position_embeddings`` is the canonical
# field for decoder-only LLMs; ``max_seq_len`` / ``seq_length`` show up on
# Llama / Mistral / Qwen forks; ``n_positions`` is the GPT-2 lineage.
_CONTEXT_LENGTH_KEYS = (
    "max_position_embeddings",
    "max_seq_len",
    "max_seq_length",
    "seq_length",
    "n_positions",
)

# tokenizer_config.json's ``model_max_length`` is Transformers' fallback
# field. Transformers seeds it with ``int(1e30)`` when the tokenizer has
# no real cap, and downstream code distinguishes that sentinel from a
# real long context. Anything above ~1e18 is treated as the sentinel.
_TOKENIZER_MAX_LENGTH_SENTINEL = 10**18


def _read_model_context_length(model_path: Path) -> int | None:
    """Discover the declared context length from a model's config files.

    Resolution order:

    1. Top-level ``config.json`` keys (``max_position_embeddings`` first,
       then the rest of :data:`_CONTEXT_LENGTH_KEYS`).
    2. Nested ``text_config`` / ``language_config`` keys (used by VLM
       wrappers and Qwen-style MoE configs that put the language head in
       a sub-object).
    3. ``tokenizer_config.json``'s ``model_max_length`` — but only when
       it is a finite positive integer, since Transformers seeds it with
       ``int(1e30)`` as a "no cap" sentinel.

    Returns:
        Positive integer context length, or ``None`` when no usable
        value was found in any of the above.
    """
    config_path = model_path / "config.json"
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as f:
                model_config = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.debug(f"Failed to read config.json for {model_path}: {e}")
            model_config = {}

        for key in _CONTEXT_LENGTH_KEYS:
            value = model_config.get(key)
            if isinstance(value, int) and value > 0:
                return value

        for nest_key in ("text_config", "language_config"):
            nested = model_config.get(nest_key)
            if isinstance(nested, dict):
                for key in _CONTEXT_LENGTH_KEYS:
                    value = nested.get(key)
                    if isinstance(value, int) and value > 0:
                        return value

    tc_path = model_path / "tokenizer_config.json"
    if tc_path.exists():
        try:
            with open(tc_path, encoding="utf-8") as f:
                tc = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.debug(f"Failed to read tokenizer_config.json for {model_path}: {e}")
            tc = {}

        value = tc.get("model_max_length")
        if isinstance(value, int) and 0 < value < _TOKENIZER_MAX_LENGTH_SENTINEL:
            return value

    return None


def detect_preserve_thinking(model_path: Path) -> bool | None:
    """Detect whether a model's chat template supports ``preserve_thinking``.

    Qwen 3.6+ templates strip ``<think>`` blocks from historical assistant
    turns by default and only keep them when ``preserve_thinking`` is true.
    Stripping breaks KV prefix cache reuse, so we default to True when the
    template supports this flag.

    Returns:
        True if the template references ``preserve_thinking`` (should be
        enabled), None otherwise (template has no such flag).
    """
    template_text = None
    jinja_path = model_path / "chat_template.jinja"
    if jinja_path.exists():
        with contextlib.suppress(OSError):
            template_text = jinja_path.read_text(encoding="utf-8")

    if template_text is None:
        tc_path = model_path / "tokenizer_config.json"
        if tc_path.exists():
            try:
                with open(tc_path) as f:
                    tc = json.load(f)
                template_text = tc.get("chat_template")
            except Exception:
                pass

    if not template_text or "preserve_thinking" not in template_text:
        return None

    return True


def estimate_model_size(model_path: Path) -> int:
    """
    Estimate model memory usage from safetensors/bin file sizes.

    MLX keeps quantized weights in compressed form, so file size ≈ memory usage.

    Args:
        model_path: Path to model directory

    Returns:
        Estimated memory usage in bytes
    """
    # Collect candidate weight files (path, size). Prefer root-level
    # safetensors; fall back to recursive glob for subdir layouts (Comfy,
    # diffusers); then .bin / .npz.
    candidates: list[tuple[Path, int]] = []
    for f in model_path.glob("*.safetensors"):
        if f.is_file() or f.is_symlink():
            try:
                candidates.append((f, f.stat().st_size))
            except OSError:
                pass
    # H3/multi-component video models: weights in subdir (transformer/,
    # text_encoder/, video_vae/, audio_vae/) but root may have a LoRA
    # .safetensors. If root-level is small AND subdirs have safetensors,
    # merge subdir weights so the size estimate covers all components.
    # Exclude LoRA/adapter files from the base model size — they load
    # on top, not as the model itself.
    _LORA_PATTERNS = ("lora", "adapter", "inversion")
    candidates = [
        (p, sz)
        for p, sz in candidates
        if not any(pat in p.name.lower() for pat in _LORA_PATTERNS)
    ]
    if not candidates:
        for f in model_path.glob("**/*.safetensors"):
            if f.is_file() or f.is_symlink():
                try:
                    candidates.append((f, f.stat().st_size))
                except OSError:
                    pass
    else:
        # Root had non-LoRA safetensors; still check subdirs for multi-
        # component layouts (H3: transformer/ + text_encoder/ + VAEs).
        subdir_files = [
            f
            for f in model_path.glob("**/*.safetensors")
            if (f.is_file() or f.is_symlink())
            and not any(pat in f.name.lower() for pat in _LORA_PATTERNS)
            and f not in {p for p, _ in candidates}
        ]
        for f in subdir_files:
            try:
                candidates.append((f, f.stat().st_size))
            except OSError:
                pass
    if not candidates:
        for f in model_path.glob("*.bin"):
            name_lower = f.name.lower()
            if "optimizer" in name_lower or "training" in name_lower:
                continue
            try:
                candidates.append((f, f.stat().st_size))
            except OSError:
                pass
    if not candidates:
        for f in model_path.glob("*.npz"):
            try:
                candidates.append((f, f.stat().st_size))
            except OSError:
                pass
    if not candidates:
        raise ValueError(f"No model weights found in {model_path}")

    # #979: LTX-2.5 repos ship two mutually-exclusive transformer variants
    # (transformer-distilled + transformer-dev). A single generate_video call
    # loads exactly one, so summing both doubles the footprint and spuriously
    # trips the memory guard 507. Dedup the pair, keeping the larger for a
    # worst-case admission (dev bf16 42GB > distilled q8 38GB typically).
    candidates = _dedup_ltx2_5_alternatives(model_path, candidates)
    candidates = _dedup_dual_layout_transformer(model_path, candidates)

    total_size = sum(sz for _, sz in candidates)

    # Add overhead for runtime buffers (~5%)
    overhead_factor = 1.05

    return int(total_size * overhead_factor)


def _dedup_dual_layout_transformer(
    model_path: Path, candidates: list[tuple[Path, int]]
) -> list[tuple[Path, int]]:
    # #1458: official FLUX repos ship BOTH layouts — a root single-file
    # transformer (flux1-schnell.safetensors) AND the diffusers transformer/
    # subdir shards of the same weights. The root-glob + subdir-merge in
    # estimate_model_size summed both (~57.8GB for a ~34GB model), which
    # inflated the image admission budget to 507-rejecting levels AND the
    # pool's tracked _current_model_memory via entry.estimated_size. Treat a
    # root-level big single file whose size matches the transformer/ subdir
    # total (within 10%) as a duplicate of the subdir and count it once.
    transformer_dir = model_path / "transformer"
    if not transformer_dir.is_dir():
        return candidates
    subdir_total = 0
    for p, sz in candidates:
        if transformer_dir in p.parents:
            subdir_total += sz
    if subdir_total < 1024**3:
        return candidates
    dropped = []
    for p, sz in candidates:
        if p.parent != model_path or sz < 1024**3:
            continue
        if abs(sz - subdir_total) <= 0.10 * max(sz, subdir_total):
            dropped.append((p, sz))
    if not dropped:
        return candidates
    dropped_names = {p.name for p, _ in dropped}
    logger.info(
        "estimate_model_size: dual-layout transformer dedup — root single-file "
        "%s (%d B) duplicates transformer/ subdir total (%d B); counting once (#1458)",
        ",".join(sorted(dropped_names)),
        sum(sz for _, sz in dropped),
        subdir_total,
    )
    return [(p, sz) for p, sz in candidates if p.name not in dropped_names]


def _dedup_ltx2_5_alternatives(
    model_path: Path, candidates: list[tuple[Path, int]]
) -> list[tuple[Path, int]]:
    # #979: LTX-2.5 transformer variants (distilled/dev) are loaded mutually
    # exclusively — one generate_video call loads exactly one. Without dedup
    # the admission footprint sums both and spuriously trips 507. Detect an
    # alternative-transformer pair (flat root-level transformer-*.safetensors,
    # or Comfy diffusion_models/*distilled* + *dev*) and drop the smaller,
    # keeping the larger for worst-case admission. No-op for non-ltx2_5 repos.
    names = {p.name for p, _ in candidates}
    flat_distilled = any(
        n.startswith("transformer-distilled") and n.endswith(".safetensors")
        for n in names
    )
    flat_dev = any(
        n.startswith("transformer-dev") and n.endswith(".safetensors") for n in names
    )
    if flat_distilled and flat_dev:
        return _drop_smaller_alternative(
            candidates,
            lambda p: p.name.startswith("transformer-distilled"),
            lambda p: p.name.startswith("transformer-dev"),
        )
    # Comfy layout: diffusion_models/ltx-2.5-22b-{distilled,dev}-transformer-*
    comfy_distilled = [
        (p, sz) for p, sz in candidates if "distilled-transformer" in p.name
    ]
    comfy_dev = [(p, sz) for p, sz in candidates if "dev-transformer" in p.name]
    if comfy_distilled and comfy_dev and _is_comfy_ltx2_5_layout(model_path):
        return _drop_smaller_alternative(
            candidates,
            lambda p: "distilled-transformer" in p.name,
            lambda p: "dev-transformer" in p.name,
        )
    return candidates


def _drop_smaller_alternative(
    candidates: list[tuple[Path, int]],
    is_a,
    is_b,
) -> list[tuple[Path, int]]:
    # Keep the larger of two mutually-exclusive alternative weight groups;
    # drop the smaller. Worst-case admission = max(alt_a, alt_b).
    a = [(p, sz) for p, sz in candidates if is_a(p)]
    b = [(p, sz) for p, sz in candidates if is_b(p)]
    if not a or not b:
        return candidates
    a_size = sum(sz for _, sz in a)
    b_size = sum(sz for _, sz in b)
    drop = b if a_size >= b_size else a
    dropped_names = {p.name for p, _ in drop}
    logger.info(
        "estimate_model_size: ltx2_5 alternative transformer dedup — "
        "dropped smaller variant (%s, %d B) keeping larger (%d B)",
        ",".join(sorted(dropped_names)),
        min(a_size, b_size),
        max(a_size, b_size),
    )
    return [(p, sz) for p, sz in candidates if p.name not in dropped_names]


def _is_adapter_dir(path: Path) -> bool:
    """Check if a directory contains a LoRA/PEFT adapter (has adapter_config.json)."""
    return (path / "adapter_config.json").exists()


def _is_task_model(path: Path, task: str) -> bool:
    # Shared manifest check for mflux/mlx-video models, which ship a
    # ``configuration.json`` with ``"task": ...`` and diffusers subdirectories
    # instead of a top-level ``config.json``.
    manifest = path / "configuration.json"
    if manifest.exists():
        try:
            with open(manifest) as f:
                data = json.load(f)
            if data.get("task") == task:
                return True
        except (OSError, json.JSONDecodeError):
            pass
    # 方案B (#158): diffusers ``model_index.json`` fallback. Raw diffusers
    # image/video models ship ``model_index.json`` (no ``configuration.json``);
    # map the pipeline ``_class_name`` to a task so discovery does not
    # misclassify them as ``llm``.
    model_index = path / "model_index.json"
    if model_index.exists():
        try:
            with open(model_index) as f:
                data = json.load(f)
            class_name = data.get("_class_name", "")
            if DIFFUSERS_PIPELINE_TASKS.get(class_name) == task:
                return True
        except (OSError, json.JSONDecodeError):
            pass
    return False


def _is_comfy_ltx2_5_layout(path: Path) -> bool:
    # Comfy single-file layout for Lightricks/LTX-2.5 (issue #758): the repo
    # ships diffusion_models/ + vae/ + text_encoders/ + model_patches/ with no
    # top-level configuration.json/model_index.json/config.json, so the task
    # manifest checks above miss it. The ltx2_5 backend resolves exactly these
    # files via get_model_path/resolve_component, so the layout is an
    # unambiguous video-model signature. Gated on the canonical filenames to
    # avoid matching an unrelated dir that happens to have diffusion_models/.
    diff = path / "diffusion_models"
    vae = path / "vae"
    if not (diff.is_dir() or diff.is_symlink()) or not (
        vae.is_dir() or vae.is_symlink()
    ):
        return False
    has_transformer = any(
        p.name.startswith("ltx-2.5-22b-") and p.name.endswith(".safetensors")
        for p in _iter_safetensors_entries(diff)
    )
    has_video_vae = any(
        p.name.startswith("ltx-2.5-video-vae") and p.name.endswith(".safetensors")
        for p in _iter_safetensors_entries(vae)
    )
    return has_transformer and has_video_vae


def _is_flat_ltx2_5_layout(path: Path) -> bool:
    # Flat diffusers layout for quantized LTX-2.5 forks (issue #758, e.g.
    # dgrauet/ltx-2.5-mlx-q8): the repo ships root-level
    # transformer-dev.safetensors / transformer-distilled.safetensors +
    # audio_vae.safetensors / vae_decoder_conv.safetensors + an
    # ``embedded_config.json`` (diffusers nested config, transformer
    # ``_class_name`` = ``AVTransformer3DModel``) and a ``split_model.json``
    # (``recipe`` = ``ltx-2.5``), with no top-level config.json /
    # configuration.json / model_index.json and no Comfy subdirs. The
    # canonical Lightricks/LTX-2.5 Comfy layout is handled by
    # _is_comfy_ltx2_5_layout above; this catches the flat diffusers variant.
    # NOTE: the ltx2_5 backend currently maps Comfy ``model.diffusion_model.``
    # weight keys only, so a flat diffusers repo is discovered as video but
    # NOT yet loadable — tracked in follow-up #762. Discovery is correct
    # regardless: a video model misclassified as an LLM raises
    # "Model type ... not supported" on load, which is worse than a clear
    # backend-format error. Gated on the split_model recipe + the canonical
    # transformer weight files to avoid matching an unrelated dir.
    split_model = path / "split_model.json"
    if not split_model.exists():
        return False
    try:
        with open(split_model) as f:
            if json.load(f).get("recipe") != "ltx-2.5":
                return False
    except (OSError, json.JSONDecodeError):
        return False
    has_transformer = any(
        p.name.startswith("transformer-")
        and p.name.endswith(".safetensors")
        and (p.is_file() or p.is_symlink())
        for p in _iter_root_safetensors_entries(path)
    )
    return has_transformer


def _iter_root_safetensors_entries(dir_path: Path):
    # Yield root-level (non-recursive) entries ending in .safetensors,
    # tolerant of broken symlinks (entry exists but target missing).
    try:
        for p in dir_path.iterdir():
            if p.name.endswith(".safetensors") and (p.is_file() or p.is_symlink()):
                yield p
    except OSError:
        return


def _is_comfy_flux2_layout(path: Path) -> bool:
    # Comfy single-file layout for FLUX.2 checkpoints (issue #758): the repo
    # ships sharded transformer/*.safetensors + vae/*.safetensors with a
    # model.safetensors.index.json shard map but no top-level
    # configuration.json/model_index.json/config.json. The mflux image backend
    # loads FLUX2-klein checkpoints in this shape; FLUX2-dev needs separate
    # backend support (#759) but should still be discovered. Gated on the
    # shard index + both component dirs to avoid false positives: an LLM dir
    # with a stray transformer/ subdir would not also carry a vae/ of
    # safetensors plus a shard index.
    transformer = path / "transformer"
    vae = path / "vae"
    if not (transformer.is_dir() or transformer.is_symlink()) or not (
        vae.is_dir() or vae.is_symlink()
    ):
        return False
    has_shards = any(
        p.suffix == ".safetensors" for p in _iter_safetensors_entries(transformer)
    )
    has_vae = any(p.suffix == ".safetensors" for p in _iter_safetensors_entries(vae))
    has_shard_index = (transformer / "model.safetensors.index.json").exists() or (
        vae / "model.safetensors.index.json"
    ).exists()
    return has_shards and has_vae and has_shard_index


def _iter_safetensors_entries(dir_path: Path):
    # Yield directory entries (files + symlinks) ending in .safetensors,
    # tolerant of broken symlinks (entry exists but target missing).
    try:
        for p in dir_path.iterdir():
            if p.name.endswith(".safetensors") and (p.is_file() or p.is_symlink()):
                yield p
    except OSError:
        return


def _is_specialty_generative_model(path: Path) -> bool:
    # #1086: Hunyuan3D-2.1 (3D shape generation) and MuseTalk (lip-sync)
    # ship a config.json with no LLM architecture/model_type, so
    # detect_model_type defaulted them to "llm" → /v1/models advertised
    # text_generation:true → downstream auto-selection routed
    # /v1/chat/completions traffic to them (400 on every call). They are
    # served by dedicated routes (/v1/3d/generate, /v1/videos/generate
    # musetalk backend), NOT the LLM engine. Treat them as non-text
    # generative models (modality "image", text_generation false) so
    # capability-based client filtering excludes them from chat traffic —
    # mirroring FLUX.1-dev.
    config_path = path / "config.json"
    if not config_path.exists():
        return False
    try:
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    mt = (config.get("model_type") or "").lower()
    if mt.startswith("hunyuan3d"):
        return True
    source = (config.get("source") or "").lower()
    converted_by = (config.get("converted_by") or "").lower()
    if "musetalk" in source or "musetalk" in converted_by:
        return True
    return False


def _is_image_model(path: Path) -> bool:
    if _is_task_model(path, "text-to-image"):
        return True
    # Comfy single-file FLUX.2 layout (#758): no task manifest, recognized by
    # transformer/ + vae/ shard structure.
    return _is_comfy_flux2_layout(path)


def _is_video_model(path: Path) -> bool:
    # Require a diffusers-style subdir (vae/transformer/audio_vae) in addition
    # to the task manifest, so an LLM dir that happens to carry a stray
    # text-to-video configuration.json is not misclassified as a video engine.
    # Real LTX-2/Wan models ship these subdirs; LLM dirs do not.
    # AtomCode fix #139 (2026-07-20): subdir 检测纳入 broken symlink (入口存在但
    # 目标缺失, is_dir() 返回 False), 替代 #122 的目录名关键词兜底. #122 兜底过宽
    # (任意含 ti2v/i2v/t2v 的目录名都误判为 video, 含 test tmp_path), 且真正缺
    # 子目录时即便注册为 video 也会在加载时失败. broken symlink 仍按 video 处理
    # (用户恢复 symlink 后可重载), 真正无子目录入口时诚实返回 False (Rule 12).
    def _has_diffusers_subdir(sub: str) -> bool:
        p = path / sub
        return p.is_dir() or p.is_symlink()

    has_diffusers_subdirs = any(
        _has_diffusers_subdir(sub)
        for sub in ("vae", "transformer", "audio_vae", "dit")
        # Official MiniMaxAI/MiniMax-H3 nests its diffusers layout one level
        # deeper under FL2VA/ (vae/transformer/audio_vae live in that subfolder).
    ) or _has_diffusers_subdir("FL2VA")
    if _is_task_model(path, "text-to-video"):
        # #947: model_index.json-declared diffusers pipeline (e.g. LTX-Video
        # legacy single-file layout, one ltxv-*.safetensors with transformer
        # + vae weights and no vae/transformer subdirs) is a real video
        # model — the subdir gate would wrongly reject it. configuration.json
        # task-manifest models still require the subdir gate (#139: no subdirs
        # + no broken symlinks = not loadable, fail visible).
        if (path / "model_index.json").exists():
            try:
                with open(path / "model_index.json") as f:
                    if json.load(f).get("_class_name", "") in DIFFUSERS_PIPELINE_TASKS:
                        # Stray-manifest guard: a model_index.json alone (no
                        # weights, no subdirs) is not loadable — e.g. an H3
                        # dir that lost its transformer/video_vae subdirs.
                        # Require at least one weight file (.safetensors/.bin)
                        # so the LTX-Video legacy single-file layout (which
                        # ships ltxv-*.safetensors) is accepted but a bare
                        # manifest is rejected (Rule 12, #948 test).
                        has_weights = any(
                            p.suffix in (".safetensors", ".bin")
                            for p in path.iterdir()
                            if p.is_file()
                        )
                        if has_weights:
                            return True
            except (OSError, json.JSONDecodeError):
                pass
        return has_diffusers_subdirs
    # Comfy single-file LTX-2.5 layout (#758): no task manifest and no
    # config.json, recognized by diffusion_models/ + vae/ canonical files.
    if _is_comfy_ltx2_5_layout(path):
        return True
    # Flat diffusers LTX-2.5 layout (#758): quantized fork repos ship root
    # transformer-*.safetensors + split_model.json (recipe=ltx-2.5), no Comfy
    # subdirs. Discovered as video; load tracked in #762.
    if _is_flat_ltx2_5_layout(path):
        return True
    # MiniMax-H3 DiT-only layout (pipenetwork quantized forks): config.json has
    # _class_name="MiniMaxH3DiTModel" but no model_type field, no
    # model_index.json and no diffusers subdirs — without this branch the repo
    # is misdetected as an LLM and mlx_lm raises KeyError('model_type') on load.
    try:
        with open(path / "config.json") as f:
            cfg = json.load(f)
        if cfg.get("_class_name", "").startswith("MiniMaxH3") and any(
            p.suffix == ".safetensors" for p in path.iterdir() if p.is_file()
        ):
            return True
    except (OSError, json.JSONDecodeError):
        pass
    # Wan2.2 models ship config.json with model_type in {t2v, i2v, ti2v} but
    # may omit the configuration.json task manifest. These sub-types are
    # unambiguous video types (no LLM uses them), so accept them when the
    # diffusers subdirs are present. Without this a ti2v model is misdetected
    # as an LLM and mlx-lm raises "Model type ti2v not supported" on load.
    config_path = path / "config.json"
    mt = None
    if config_path.exists():
        try:
            with open(config_path) as f:
                mt = json.load(f).get("model_type", "")
        except (OSError, json.JSONDecodeError):
            mt = None
    if not has_diffusers_subdirs:
        # Flat Wan2.2 MLX layout (#1207): quantized forks (e.g. Anes1032
        # Wan2.2-TI2V-5B-mlx-q8) ship root-level model.safetensors +
        # t5_encoder.safetensors + vae.safetensors + config.json with no
        # diffusers subdirs and no task manifest. The wan2 backend resolves
        # these flat files (_resolve_model_file is flat-first), so the subdir
        # gate misclassifies the repo as an LLM and load fails with "Model
        # type ti2v not supported". Weight-file guard: a bare config.json
        # with no weights is not loadable (stray-manifest equivalent, #948).
        if mt in VIDEO_CONFIG_MODEL_TYPES and any(
            p.suffix in (".safetensors", ".bin") for p in path.iterdir() if p.is_file()
        ):
            return True
        # 无子目录入口 (非 broken symlink) 且无 task manifest -> 非可加载视频模型.
        return False
    if mt is None:
        return False
    return mt in VIDEO_CONFIG_MODEL_TYPES


def _is_model_dir(path: Path) -> bool:
    """Check if a directory contains a valid model (config.json or image manifest)."""
    has_config = (path / "config.json").exists()
    has_gliner_config = (path / "gliner_config.json").exists()
    has_image_manifest = _is_image_model(path)
    has_video_manifest = _is_video_model(path)
    return (
        has_config or has_gliner_config or has_image_manifest or has_video_manifest
    ) and not _is_adapter_dir(path)


def model_directory_access_error(path: Path) -> str | None:
    """Return a user-facing error if a model directory cannot be scanned."""
    try:
        if not path.exists():
            return f"Model directory does not exist: {path}"
        if not path.is_dir():
            return f"Model directory is not a directory: {path}"
        next(path.iterdir(), None)
    except OSError as e:
        return f"Model directory is not readable: {path} ({type(e).__name__}: {e})"
    return None


def model_directory_write_error(path: Path, *, create: bool = False) -> str | None:
    """Return a user-facing error if a model directory cannot be written."""
    try:
        if not path.exists():
            if create:
                path.mkdir(parents=True, exist_ok=True)
            else:
                return f"Model directory does not exist: {path}"
        if not path.is_dir():
            return f"Model directory is not a directory: {path}"
    except OSError as e:
        return f"Model directory is not writable: {path} ({type(e).__name__}: {e})"

    access_error = model_directory_access_error(path)
    if access_error is not None:
        return access_error

    try:
        with tempfile.NamedTemporaryFile(
            prefix=".fusion-mlx-write-test-",
            dir=path,
            delete=True,
        ) as f:
            f.write(b"")
            f.flush()
    except OSError as e:
        return f"Model directory is not writable: {path} ({type(e).__name__}: {e})"

    return None


def _iter_readable_entries(path: Path, context: str) -> list[Path]:
    """Return sorted directory entries, or an empty list when scanning fails."""
    try:
        return sorted(path.iterdir())
    except OSError as e:
        logger.warning(
            "Skipping unreadable %s %s: %s: %s",
            context,
            path,
            type(e).__name__,
            e,
        )
        return []


def _is_readable_dir(path: Path, context: str) -> bool:
    try:
        return path.is_dir()
    except OSError as e:
        logger.warning(
            "Skipping inaccessible %s %s: %s: %s",
            context,
            path,
            type(e).__name__,
            e,
        )
        return False


def _decode_hf_cache_model_id(path: Path) -> tuple[str, str] | None:
    """Decode models--org--repo into (route_safe_id, repo_id)."""
    name = path.name
    if not name.startswith("models--"):
        return None

    encoded = name[len("models--") :]
    if not encoded:
        return None

    parts = encoded.split("--")
    if len(parts) == 1:
        return parts[0], parts[0]

    repo_name = "--".join(parts[1:])
    return f"{parts[0]}--{repo_name}", f"{parts[0]}/{repo_name}"


def _resolve_hf_cache_entry(path: Path) -> HfCacheEntry | None:
    """Resolve an HF Hub cache entry (models--Org--Name/) to its active snapshot.

    Returns an HfCacheEntry or None if not a valid HF model cache entry.
    """
    decoded = _decode_hf_cache_model_id(path)
    if decoded is None:
        return None
    model_id, source_repo_id = decoded

    snapshots_dir = path / "snapshots"
    if not snapshots_dir.is_dir():
        return None

    for ref_name in ("main", "master"):
        try:
            commit_hash = (path / "refs" / ref_name).read_text().strip()
        except OSError:
            continue
        snapshot = snapshots_dir / commit_hash
        if snapshot.is_dir():
            return HfCacheEntry(snapshot, model_id, source_repo_id)

    snapshots = [
        p
        for p in _iter_readable_entries(snapshots_dir, "HF cache snapshots")
        if _is_readable_dir(p, "HF cache snapshot")
    ]
    if not snapshots:
        return None
    if len(snapshots) == 1:
        return HfCacheEntry(snapshots[0], model_id, source_repo_id)

    snapshot = max(snapshots, key=lambda p: p.stat().st_mtime)
    return HfCacheEntry(snapshot, model_id, source_repo_id)


def _safetensors_has_mlx_metadata(path: Path) -> bool:
    """Return True if any model safetensors shard declares MLX format."""
    try:
        from safetensors import safe_open
    except Exception as e:
        logger.debug(f"safetensors import failed while checking {path}: {e}")
        return False

    for shard in sorted(path.glob("model*.safetensors")):
        try:
            with safe_open(str(shard), framework="numpy") as f:
                metadata = f.metadata() or {}
        except Exception as e:
            logger.debug(f"Could not read safetensors metadata from {shard}: {e}")
            continue
        if str(metadata.get("format", "")).lower() == "mlx":
            return True
    return False


_MLX_NAME_RE = re.compile(r"(^|[-_/])mlx($|[-_/])", re.IGNORECASE)


def _indexed_safetensors_complete(model_dir: Path) -> bool:
    """#2042: True if every shard referenced by model.safetensors.index.json
    exists on disk. A snapshot without an index file is trivially complete.
    Guards against registering a partially downloaded HF cache entry."""
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        return True
    try:
        with open(index_path) as f:
            weight_map = json.load(f).get("weight_map", {})
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Unreadable safetensors index in {model_dir}: {e}")
        return False
    for shard in sorted(set(weight_map.values())):
        if not (model_dir / shard).exists():
            logger.info(
                f"HF cache entry missing safetensors shard {shard}: {model_dir}"
            )
            return False
    return True


_KNOWN_EMBEDDING_ARCHITECTURES = frozenset(
    {
        "XLMRobertaModel",
        "BertModel",
        "BertForMaskedLM",
    }
)


def _is_embedding_model_dir(model_dir: Path) -> bool:
    """Check if a model directory is a known embedding architecture."""
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return False
    try:
        import json

        with open(config_path) as f:
            cfg = json.load(f)
        architectures = cfg.get("architectures", [])
        return any(a in _KNOWN_EMBEDDING_ARCHITECTURES for a in architectures)
    except Exception:
        return False


_AUDIO_MODEL_TYPES = frozenset({"audio_stt", "audio_tts", "audio_sts", "audio_music"})


def _has_any_weights(model_dir: Path) -> bool:
    # Audio models (TTS/STT) name weights after the model — e.g. Kokoro's
    # kokoro-v1_0.safetensors / kokoro-v1_0.pth — not model*.safetensors.
    # Accept any common weight format; this helper is only used by the audio
    # acceptance path in _is_hf_cache_mlx_compatible.
    return bool(
        list(model_dir.glob("*.safetensors"))
        or list(model_dir.glob("*.npz"))
        or list(model_dir.glob("*.pth"))
        or list(model_dir.glob("*.bin"))
    )


def _is_hf_cache_mlx_compatible(model_dir: Path, source_repo_id: str) -> bool:
    """Heuristic for HF cache entries that can be loaded without conversion."""
    # #947: diffusers single-file video layouts (e.g. Lightricks/LTX-Video
    # legacy, which ships one ltxv-*.safetensors with transformer+vae weights
    # and NO vae/transformer subdirs and NO config.json) carry
    # model_index.json declaring a known DIFFUSERS_PIPELINE_TASKS pipeline
    # class. _is_model_dir returns False for such layouts (no config.json,
    # no vae/transformer subdir), short-circuiting below before the #843
    # model_index.json check is reached. Accept the pipeline class here,
    # before the _is_model_dir guard, so discovery reaches the video backend,
    # which decides whether the single-file layout is loadable.
    index_json = model_dir / "model_index.json"
    if index_json.exists():
        try:
            with open(index_json) as f:
                class_name = json.load(f).get("_class_name", "")
            if class_name in DIFFUSERS_PIPELINE_TASKS:
                logger.info(
                    f"Accepting HF cache diffusers pipeline layout "
                    f"({class_name}): {source_repo_id}"
                )
                return True
        except (OSError, json.JSONDecodeError):
            logger.debug(
                f"unreadable model_index.json in HF cache entry: {source_repo_id}"
            )

    if not _is_model_dir(model_dir):
        return False

    # Comfy single-file image/video layouts (#758): weights live in
    # transformer/ or diffusion_models/ + vae/, never as a root
    # model*.safetensors, so the LLM-centric glob gate below rejects them.
    # _is_model_dir already classified them as image/video via
    # _is_comfy_*_layout / _is_flat_ltx2_5_layout, so accept before that gate.
    # The flat LTX-2.5 layout carries root transformer-*.safetensors (not
    # model*.safetensors), so the glob gate below would also reject it.
    if (
        _is_comfy_flux2_layout(model_dir)
        or _is_comfy_ltx2_5_layout(model_dir)
        or _is_flat_ltx2_5_layout(model_dir)
    ):
        logger.info(
            f"Accepting HF cache Comfy/flat image/video layout: {source_repo_id}"
        )
        return True

    # Audio models (STT/TTS/STS) are loaded by mlx_audio, which accepts MLX
    # safetensors, MLX .npz, and HF-format safetensors/bin natively. The
    # MLX-metadata / repo-name checks below are LLM-centric and wrongly reject
    # upstream HF-format audio repos (e.g. openai/whisper-tiny, which has a full
    # tokenizer + HF model.safetensors and transcribes correctly via mlx_audio).
    # Check audio type BEFORE the model*.safetensors glob gate below — audio
    # repos often name weights after the model (e.g. Kokoro's
    # kokoro-v1_0.safetensors) and would be rejected by the LLM-centric glob.
    try:
        if detect_model_type(model_dir) in _AUDIO_MODEL_TYPES and _has_any_weights(
            model_dir
        ):
            logger.info(
                f"Accepting HF cache audio model with HF-format weights: {source_repo_id}"
            )
            return True
    except Exception:
        logger.debug(
            f"detect_model_type failed for {source_repo_id}; falling through",
            exc_info=True,
        )

    # GLiNER NER models (gliner_config.json) are loaded by the `gliner` Python
    # package, which accepts HF-format safetensors/bin natively (same as
    # mlx_audio above). The MLX-metadata / repo-name checks below are LLM-centric
    # and wrongly reject upstream GLiNER repos (e.g. gliner-community/*, which
    # ship HF-format model.fp16.safetensors with no MLX metadata).
    if (model_dir / "gliner_config.json").exists() and _has_any_weights(model_dir):
        logger.info(
            f"Accepting HF cache GLiNER NER model with HF-format weights: {source_repo_id}"
        )
        return True

    # #2042: a partially downloaded indexed snapshot must never be
    # registered as loadable, whichever admission path below would take it.
    if not _indexed_safetensors_complete(model_dir):
        logger.info(
            f"Skipping HF cache model with incomplete safetensors shards: "
            f"{source_repo_id}"
        )
        return False

    if not list(model_dir.glob("model*.safetensors")):
        # MLX-native .npz weights (e.g. mlx-community whisper STT checkpoints)
        # are loadable by mlx_audio.stt without conversion — treat as compatible.
        if list(model_dir.glob("*.npz")):
            logger.info(
                f"Accepting HF cache model with MLX .npz weights: {source_repo_id}"
            )
            return True
        has_pytorch = bool(list(model_dir.glob("pytorch_model*.bin")))
        if has_pytorch and _is_embedding_model_dir(model_dir):
            logger.info(
                f"Accepting HF cache embedding model with pytorch weights: {source_repo_id}"
            )
            return True
        logger.debug(
            f"Skipping HF cache model without model*.safetensors: {source_repo_id}"
        )
        return False

    if _safetensors_has_mlx_metadata(model_dir):
        return True

    # Audio models with HF-format safetensors were already accepted above
    # (before the model*.safetensors glob gate). This path only reaches models
    # that have model*.safetensors but no MLX metadata — gate on repo name.

    repo_lower = source_repo_id.lower()
    if repo_lower.startswith("mlx-community/") or _MLX_NAME_RE.search(source_repo_id):
        logger.info(
            f"Treating HF cache model as MLX-compatible by repo name: {source_repo_id}"
        )
        return True

    # #2042: ordinary upstream text checkpoints (e.g. Qwen/Qwen3-8B bf16)
    # ship HF-format safetensors (metadata {"format": "pt"}) and no mlx name
    # marker, but mlx_lm.utils.load_model() loads these architectures
    # natively. Admit causal-LM configs; unsupported/custom pipelines are
    # still rejected by _is_unsupported_model at registration and by
    # detect_model_type classification.
    try:
        is_text_lm = detect_model_type(model_dir) == "llm"
    except Exception:
        logger.debug(
            f"detect_model_type failed for {source_repo_id}; rejecting",
            exc_info=True,
        )
        is_text_lm = False
    if is_text_lm:
        logger.info(
            f"Accepting HF cache text model with HF-format weights: {source_repo_id}"
        )
        return True

    logger.debug(f"Skipping non-MLX HF cache model: {source_repo_id}")
    return False


def _register_model(
    models: dict[str, DiscoveredModel],
    model_dir: Path,
    model_id: str,
    *,
    source_type: str = "local",
    source_repo_id: str | None = None,
) -> None:
    """Try to register a single model directory into the models dict."""
    try:
        if _is_unsupported_model(model_dir):
            logger.info(f"Skipping unsupported model: {model_id}")
            return

        model_type = detect_model_type(model_dir)
        if model_type == "embedding":
            engine_type: EngineType = "embedding"
        elif model_type == "reranker":
            engine_type = "reranker"
        elif model_type == "ner":
            engine_type = "ner"
        elif model_type == "vlm":
            engine_type = "vlm"
        elif model_type == "audio_stt":
            engine_type = "audio_stt"
        elif model_type == "audio_tts":
            engine_type = "audio_tts"
        elif model_type == "audio_sts":
            engine_type = "audio_sts"
        elif model_type == "audio_music":
            engine_type = "audio_music"
        elif model_type == "image":
            engine_type = "image_gen"
        elif model_type == "image_matting":
            engine_type = "image_matting"
        elif model_type == "video":
            engine_type = "video_gen"
        elif model_type == "draft":
            engine_type = "draft"
        else:
            engine_type = "batched"
        estimated_size = estimate_model_size(model_dir)

        # Read raw config model_type for sub-type detection (e.g., OCR models)
        config_model_type = ""
        try:
            import json

            with open(model_dir / "config.json") as f:
                config_model_type = json.load(f).get("model_type", "")
        except Exception:
            pass

        # Issue #256: diffusion_gemma models are discovered as VLM but must
        # route to the DiffusionEngine, not VLMBatchedEngine. Override the
        # engine_type based on config_model_type so the engine pool dispatches
        # correctly.
        if config_model_type.lower().replace("-", "_") == "diffusion_gemma":
            engine_type = "diffusion"

        thinking_default = detect_thinking_default(model_dir)
        preserve_thinking_default = detect_preserve_thinking(model_dir)
        model_context_length = _read_model_context_length(model_dir)

        models[model_id] = DiscoveredModel(
            model_id=model_id,
            model_path=str(model_dir),
            model_type=model_type,
            engine_type=engine_type,
            estimated_size=estimated_size,
            config_model_type=config_model_type,
            thinking_default=thinking_default,
            preserve_thinking_default=preserve_thinking_default,
            model_context_length=model_context_length,
            source_type=source_type,
            source_repo_id=source_repo_id,
        )

        size_gb = estimated_size / (1024**3)
        logger.info(
            f"Discovered model: {model_id} "
            f"(type: {model_type}, engine: {engine_type}, size: {size_gb:.2f}GB)"
        )
    except Exception as e:
        logger.error(f"Failed to discover model {model_id}: {e}")


def discover_models(model_dir: Path) -> dict[str, DiscoveredModel]:
    """
    Scan model directory with two-level discovery.

    Supports both flat and organized directory layouts:

    Flat (one level):
        model_dir/
        ├── llama-3b/          → model_id: "llama-3b"
        │   ├── config.json
        │   └── *.safetensors
        └── qwen-7b/           → model_id: "qwen-7b"

    Organized (two levels):
        model_dir/
        ├── mlx-community/
        │   ├── llama-3b/      → model_id: "llama-3b"
        │   └── qwen-7b/       → model_id: "qwen-7b"
        └── Qwen/
            └── Qwen3-8B/      → model_id: "Qwen3-8B"

    If a first-level subdirectory has config.json, it's treated as a model.
    Otherwise, its children are scanned for models (organization folder).

    Args:
        model_dir: Path to directory containing model subdirectories

    Returns:
        Dictionary mapping model_id to DiscoveredModel
    """
    access_error = model_directory_access_error(model_dir)
    if access_error is not None:
        if "does not exist" in access_error:
            # #1498: a fresh machine has no model directory at all. Zero
            # models is a valid boot state — create the directory and boot
            # with an empty discovery set instead of failing startup.
            try:
                model_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise ValueError(
                    f"Model directory does not exist and cannot be created: "
                    f"{model_dir} ({type(e).__name__}: {e})"
                ) from e
            logger.info(
                "Model directory %s does not exist — created empty; "
                "starting with no models (download via `fusion-mlx pull <model>`)",
                model_dir,
            )
            return {}
        if "not readable" in access_error:
            logger.warning("Skipping directory %s: %s", model_dir, access_error)
            return {}
        raise ValueError(access_error)

    models: dict[str, DiscoveredModel] = {}

    for subdir in _iter_readable_entries(model_dir, "model directory"):
        if not _is_readable_dir(subdir, "model entry") or subdir.name.startswith("."):
            continue

        if _is_adapter_dir(subdir):
            logger.info(
                f"Skipping LoRA adapter: {subdir.name} "
                "(FusionMLX does not support LoRA/PEFT adapters)"
            )
        elif _is_model_dir(subdir):
            # Level 1: direct model folder
            _register_model(models, subdir, subdir.name)
        else:
            # HF Hub cache entry: models--Org--Name/snapshots/<hash>/
            hf_resolved = _resolve_hf_cache_entry(subdir)
            if hf_resolved is not None:
                if _is_hf_cache_mlx_compatible(
                    hf_resolved.snapshot_path,
                    hf_resolved.source_repo_id,
                ):
                    _register_model(
                        models,
                        hf_resolved.snapshot_path,
                        hf_resolved.model_id,
                        source_type="hf_cache",
                        source_repo_id=hf_resolved.source_repo_id,
                    )
                continue

            # Level 2: organization folder — scan children
            has_children = False
            for child in _iter_readable_entries(subdir, "model group"):
                if not _is_readable_dir(
                    child, "model group entry"
                ) or child.name.startswith("."):
                    continue
                if _is_adapter_dir(child):
                    logger.info(
                        f"Skipping LoRA adapter: {child.name} "
                        "(FusionMLX does not support LoRA/PEFT adapters)"
                    )
                elif _is_model_dir(child):
                    has_children = True
                    _register_model(models, child, child.name)

            if not has_children:
                logger.debug(
                    f"Skipping {subdir.name}: no config.json found "
                    f"(not a model or organization folder)"
                )

    # Fallback: if no models found and the directory itself is a model, register it.
    # This supports pointing directly at a single model folder, e.g.:
    #   /Models/Qwen3.5-9B-MLX-4bit/  (contains config.json and weight files)
    if not models and _is_model_dir(model_dir):
        _register_model(models, model_dir, model_dir.name)

    return models


def discover_models_from_dirs(
    model_dirs: list[Path],
) -> dict[str, DiscoveredModel]:
    """
    Scan multiple model directories and merge results.

    Each directory is scanned using discover_models(). On model_id conflicts,
    the first directory's model takes priority (earlier directory wins).

    Args:
        model_dirs: List of paths to directories containing model subdirectories

    Returns:
        Dictionary mapping model_id to DiscoveredModel
    """
    merged: dict[str, DiscoveredModel] = {}

    for model_dir in model_dirs:
        access_error = model_directory_access_error(model_dir)
        if access_error is not None:
            logger.warning(f"Skipping directory {model_dir}: {access_error}")
            continue

        try:
            discovered = discover_models(model_dir)
        except ValueError as e:
            logger.warning(f"Skipping directory {model_dir}: {e}")
            continue

        for model_id, info in discovered.items():
            if model_id in merged:
                logger.warning(
                    f"Duplicate model_id '{model_id}' found in {model_dir}, "
                    f"keeping version from {merged[model_id].model_path}"
                )
                continue
            merged[model_id] = info

    return merged


def format_size(size_bytes: int) -> str:
    """Format byte size as human-readable string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(size_bytes) < 1024.0:
            return f"{size_bytes:.2f}{unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f}PB"


class ModelDiscovery:
    """Wrapper for model discovery from a directory."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir

    def discover(self) -> dict:
        from pathlib import Path

        return (
            discover_models_from_dirs([Path(self.model_dir)])
            if Path(self.model_dir).exists()
            else {}
        )
