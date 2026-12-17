# SPDX-License-Identifier: Apache-2.0
"""/v1/models route surfacing EFFECTIVE parsers (live CLI override /
auto-detect / alias-profile default) - not just static alias defaults.

Lookup order (effective_parsers_for):
  Tier 1 - per-entry live state: registry entry whose matches(id) is True.
           Strict ``is True`` guard rejects truthy-non-bool returns.
  Tier 2 - per-server live state: id is the served model_name / model_alias.
           Reads ServerConfig.tool_call_parser / .reasoning_parser_name. Each side
           independent - no backfill from profile.
  Tier 3 - alias-profile default (profile.tool_call_parser / .reasoning_parser).
  Tier 4 - None.
"""

import logging
from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException

from fusion_mlx.audio.registry import resolve_audio_alias
from fusion_mlx.config import get_config
from fusion_mlx.middleware.auth import verify_api_key
from fusion_mlx.model_aliases import resolve_profile

logger = logging.getLogger(__name__)

router = APIRouter()

_pool: object | None = None

# R11-B-F4 (#505): audio type -> advertised capability tag. TTS aliases
# report ``audio.speech``, STT aliases report ``audio.transcription``.
_AUDIO_TYPE_TO_CAPABILITY: dict[str, str] = {
    "tts": "audio.speech",
    "stt": "audio.transcription",
}

_MODEL_TYPE_TO_MODALITY: dict[str, str] = {
    "llm": "text",
    "vlm": "text",
    "embedding": "text",
    "reranker": "text",
    "ner": "text",
    "audio_stt": "audio",
    "audio_tts": "audio",
    "audio_sts": "audio",
    "image": "image",
    "video": "video",
}


def set_models_context(pool: object | None) -> None:
    global _pool
    _pool = pool


def _is_served_model(model_id: str) -> bool:
    cfg = get_config()
    if cfg.model_name and model_id == cfg.model_name:
        return True
    if cfg.model_alias and model_id == cfg.model_alias:
        return True
    return False


def effective_parsers_for(model_id, profile_tool, profile_reasoning):
    # Tier 1: per-entry live state (registry match). Strict ``is True`` guard.
    cfg = get_config()
    registry = cfg.model_registry
    if registry is not None:
        entry = registry.get_entry(model_id)
        if entry is not None and entry.matches(model_id) is True:
            return (entry.tool_call_parser, entry.reasoning_parser)
    # Tier 2: per-server live state from ServerConfig (#50 globals consolidation).
    # Each side independent - no profile backfill.
    if _is_served_model(model_id):
        return (cfg.tool_call_parser, cfg.reasoning_parser_name)
    # Tier 3/4: alias-profile default, or None.
    return (profile_tool, profile_reasoning)


def _resolve_modality(model_id: str) -> str:
    # R11-B-F4 (#505): audio registry wins — short alias + HF id both
    # resolve via resolve_audio_alias (reverse HF-id index).
    audio_entry = resolve_audio_alias(model_id)
    if audio_entry is not None:
        return "audio"
    profile = resolve_profile(model_id)
    if profile is not None and profile.modality:
        if profile.modality == "text" and getattr(profile, "supports_mllm", False):
            return "image"
        return profile.modality
    registry = get_config().model_registry
    if registry is not None:
        entry = registry.get_entry(model_id)
        if entry is not None and entry.matches(model_id) is True:
            if getattr(entry, "is_mllm", False):
                return "image"
            engine = getattr(entry, "engine", None)
            if engine is not None and getattr(engine, "is_mllm", False):
                return "image"
    if _pool is not None:
        entry = _pool.get_entry(model_id)
        if entry is not None:
            mt = getattr(entry, "model_type", None)
            if mt and mt in _MODEL_TYPE_TO_MODALITY:
                return _MODEL_TYPE_TO_MODALITY[mt]
            engine = getattr(entry, "engine", None)
            if engine is not None and getattr(engine, "is_mllm", False) is True:
                return "image"
    return "text"


def _capabilities_for(model_id: str, profile) -> list[str]:
    # R11-B-F4 (#726): unified capability resolver wired into the live
    # /v1/models listing + retrieve route. Audio aliases (tts/stt) have
    # NO profile — resolve_audio_alias owns their capability tag
    # (``audio.speech`` / ``audio.transcription``), so they no longer
    # ship with an empty ``capabilities=[]`` that drop-in OpenAI clients
    # cannot route. Text models keep ``profile.capabilities``; models
    # with neither profile nor audio entry fall back to ``[]`` (NOT
    # ``["text"]``) — pinned by test_capabilities_field's
    # unregistered-text-path contract.
    audio_entry = resolve_audio_alias(model_id)
    if audio_entry is not None:
        return [_AUDIO_TYPE_TO_CAPABILITY.get(audio_entry.type, "audio")]
    if profile is not None and profile.capabilities:
        return sorted(profile.capabilities)
    return []


def _build_model_info(model_id: str) -> SimpleNamespace:
    # R11-B-F4 (#505/#726): single-id model card builder. Audio aliases
    # (tts/stt) short-circuit to an audio-only capability set — no
    # ``text`` leak. Text models keep ``capabilities=["text"]`` and
    # resolve modality via _resolve_modality. Wired into the live
    # /v1/models/{model_id} retrieve route (separate contract from the
    # listing's _capabilities_for — the single-id card always carries a
    # non-empty capability set, so unregistered text ids report
    # ``["text"]`` here, NOT the listing's ``[]``).
    audio_entry = resolve_audio_alias(model_id)
    if audio_entry is not None:
        cap = _AUDIO_TYPE_TO_CAPABILITY.get(audio_entry.type, "audio")
        return SimpleNamespace(
            id=model_id,
            modality="audio",
            capabilities=[cap],
        )
    return SimpleNamespace(
        id=model_id,
        modality=_resolve_modality(model_id),
        capabilities=["text"],
    )


def _matches_default(model_id: str, default_model: str | None) -> bool:
    # #1511: catalog ids and the resolved default can spell the same model
    # differently (HF repo id "mlx-community/Qwen3.5-4B" vs flattened cache
    # key "mlx-community--Qwen3.5-4B"). Compare on the pool's normalized
    # repo-key form; exact equality alone left default_for_chat None on
    # every entry.
    if not default_model or not model_id:
        return False
    want = default_model.strip().lower().replace("/", "--")
    key = model_id.strip().lower().replace("/", "--")
    return key == want


def _context_window_for(model_id: str, profile=None):
    from ..service.helpers import _FALLBACK_MAX_CONTEXT_TOKENS, get_model_max_context

    try:
        entry = None
        registry = get_config().model_registry
        if registry is not None:
            candidate = registry.get_entry(model_id)
            if candidate is not None and candidate.matches(model_id) is True:
                entry = candidate
        if entry is None and _pool is not None:
            entry = _pool.get_entry(model_id)
        if entry is not None:
            engine = getattr(entry, "engine", None)
        elif _is_served_model(model_id):
            engine = get_config().engine
        else:
            engine = None
        if engine is None:
            return None
        value = get_model_max_context(engine)
        if value is None or value >= _FALLBACK_MAX_CONTEXT_TOKENS:
            return None
        return int(value)
    except Exception:
        logger.warning(
            "routes_internal.models: context window probe failed for %s",
            model_id,
            exc_info=True,
        )
        return None


def _model_extensions(model_id: str, profile) -> dict:
    return {
        "recommended_sampling": (
            dict(profile.recommended_sampling)
            if profile is not None and profile.recommended_sampling
            else None
        ),
        "is_hybrid": getattr(profile, "is_hybrid", None) if profile else None,
        "context_window": _context_window_for(model_id, profile),
    }


def _is_known_model(model_id: str) -> bool:
    cfg = get_config()
    if cfg.model_registry is not None:
        entry = cfg.model_registry.get_entry(model_id)
        if entry is not None and entry.matches(model_id) is True:
            return True
    if _is_served_model(model_id) or model_id == cfg.embedding_model_locked:
        return True
    if _pool is not None and _pool.get_entry(model_id) is not None:
        return True
    return False


def _entry_payload(
    model_id,
    tool,
    reasoning,
    modality="text",
    capabilities=None,
    loaded=True,
    state="loaded",
    default_for_chat=None,
):
    # #577: every entry carries a ``loaded`` bool + ``state`` ("loaded" |
    # "registered") so consumers can distinguish resident-in-memory models
    # from on-disk-registered-but-not-yet-loaded ones. Without this the
    # gateway / studio / design checkers saw a non-empty list and assumed
    # every id was immediately servable — a 502-on-generate "fake green".
    payload = {
        "id": model_id,
        "object": "model",
        "tool_call_parser": tool,
        "reasoning_parser": reasoning,
        "modality": modality,
        "loaded": loaded,
        "state": state,
        "recommended_sampling": None,
        "is_hybrid": None,
        "context_window": None,
    }
    if capabilities is not None:
        payload["capabilities"] = capabilities
    # #1087: mark the resolved default chat model on the entry so clients
    # can see which model auto-selection will pick. None (field omitted)
    # when no default is decidable or this entry is not the default.
    if default_for_chat:
        payload["default_for_chat"] = True
    return payload


@router.get("/v1/models")
async def list_models(_auth: bool = Depends(verify_api_key)):
    cfg = get_config()
    # #1087: resolved default chat model — mark the matching entry so
    # clients can see which model auto-selection will pick.
    default_model: str | None = None
    try:
        from .._cli_base import resolve_default_chat_model

        default_model = resolve_default_chat_model()
    except Exception:
        default_model = None
    data = []
    if cfg.model_registry is not None:
        for entry in cfg.model_registry:
            tool, reasoning = effective_parsers_for(entry.model_name, None, None)
            modality = _resolve_modality(entry.model_name)
            profile = resolve_profile(entry.model_name)
            caps = _capabilities_for(entry.model_name, profile)
            data.append(
                _entry_payload(
                    entry.model_name,
                    tool,
                    reasoning,
                    modality,
                    caps,
                    default_for_chat=_matches_default(entry.model_name, default_model),
                )
            )
    elif cfg.model_name:
        profile = resolve_profile(cfg.model_alias) if cfg.model_alias else None
        profile_tool = profile.tool_call_parser if profile else None
        profile_reasoning = profile.reasoning_parser if profile else None
        tool, reasoning = effective_parsers_for(
            cfg.model_name, profile_tool, profile_reasoning
        )
        modality = _resolve_modality(cfg.model_name)
        caps = _capabilities_for(cfg.model_name, profile)
        data.append(
            _entry_payload(
                cfg.model_name,
                tool,
                reasoning,
                modality,
                caps,
                default_for_chat=_matches_default(cfg.model_name, default_model),
            )
        )
        if cfg.model_alias:
            tool, reasoning = effective_parsers_for(
                cfg.model_alias, profile_tool, profile_reasoning
            )
            alias_modality = _resolve_modality(cfg.model_alias)
            data.append(
                _entry_payload(
                    cfg.model_alias,
                    tool,
                    reasoning,
                    alias_modality,
                    caps,
                    default_for_chat=_matches_default(cfg.model_alias, default_model),
                )
            )
    # H-13: surface the boot-locked embedding model so discovery clients
    # (langchain / llamaindex / openai-python) find an
    # ``capabilities=["embedding"]`` card via client.models.list(). In
    # multi-model pool mode the pool branch below already lists it (the
    # embed model is preloaded into the pool); this single-model branch
    # covers single-route mounts + pool-less boots where the embed model
    # would otherwise be invisible. No-op when no embed model is locked.
    if cfg.embedding_model_locked:
        _listed = {entry["id"] for entry in data}
        if cfg.embedding_model_locked not in _listed:
            _tool, _reasoning = effective_parsers_for(
                cfg.embedding_model_locked, None, None
            )
            data.append(
                _entry_payload(
                    cfg.embedding_model_locked,
                    _tool,
                    _reasoning,
                    _resolve_modality(cfg.embedding_model_locked),
                    ["embedding"],
                )
            )
    # #577: surface on-disk-registered models that are NOT currently loaded
    # (resident in memory) so consumers can tell "registered" from "loaded".
    # The engine pool discovers every model under the configured model dirs;
    # an entry whose ``engine`` is None is registered-but-not-loaded. We only
    # append ids absent from ``data`` (loaded entries already listed above)
    # to avoid duplicates. Skipped when no pool is wired (single-route test
    # mounts) — those callers see only the served model, unchanged.
    if _pool is not None:
        listed_ids = {entry["id"] for entry in data}
        try:
            for model_id in _pool.list_models():
                if model_id in listed_ids:
                    continue
                pool_entry = _pool.get_entry(model_id)
                is_loaded = pool_entry is not None and pool_entry.engine is not None
                tool, reasoning = effective_parsers_for(model_id, None, None)
                modality = _resolve_modality(model_id)
                profile = resolve_profile(model_id)
                caps = _capabilities_for(model_id, profile)
                data.append(
                    _entry_payload(
                        model_id,
                        tool,
                        reasoning,
                        modality,
                        caps,
                        loaded=is_loaded,
                        state="loaded" if is_loaded else "registered",
                        default_for_chat=_matches_default(model_id, default_model),
                    )
                )
                listed_ids.add(model_id)
        except Exception:
            logger.warning(
                "routes_internal.models: pool enumeration failed", exc_info=True
            )
    for entry in data:
        profile = resolve_profile(entry["id"])
        entry.update(_model_extensions(entry["id"], profile))
    logger.info("routes_internal.models: /v1/models listed %d entries", len(data))
    # #1518: deterministic replay provider — test-tier card so consumers
    # can pin structural E2E seats to it; chat-default matching never
    # selects it (replay-dev is not in the alias/registry config).
    from ..api.replay import REPLAY_MODEL_ID

    if REPLAY_MODEL_ID not in {entry["id"] for entry in data}:
        data.append(_entry_payload(REPLAY_MODEL_ID, None, None, "text", ["test"]))
    # #1511: top-level default — catalog id when the resolved default matches
    # a listed entry (normalized, see _matches_default), else the raw
    # resolved id so consumers still see the engine's configured default.
    default_catalog_id = None
    if default_model:
        for entry in data:
            if _matches_default(entry["id"], default_model):
                default_catalog_id = entry["id"]
                break
    return {
        "object": "list",
        "data": data,
        "default": default_catalog_id or default_model,
    }


@router.get("/v1/models/{model_id}")
async def retrieve_model(model_id: str, _auth: bool = Depends(verify_api_key)):
    # R11-B-F4 (#726): single-id retrieve route. Audio aliases advertise
    # their audio capability + modality; text models report ``["text"]``.
    # Mirrors the listing's per-entry shape so clients bootstrapping state
    # via the single-id endpoint see the same envelope (not a stale text
    # card for an audio alias).
    if not _is_known_model(model_id):
        logger.info("routes_internal.models: unknown model %r", model_id)
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    info = _build_model_info(model_id)
    profile = resolve_profile(model_id)
    tool, reasoning = effective_parsers_for(
        model_id,
        getattr(profile, "tool_call_parser", None),
        getattr(profile, "reasoning_parser", None),
    )
    payload = _entry_payload(
        model_id,
        tool,
        reasoning,
        info.modality,
        info.capabilities,
    )
    payload.update(_model_extensions(model_id, profile))
    logger.info(
        "routes_internal.models: /v1/models/%s modality=%s caps=%s",
        model_id,
        info.modality,
        info.capabilities,
    )
    return payload
