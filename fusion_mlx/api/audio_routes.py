# SPDX-License-Identifier: Apache-2.0
"""
Audio API routes for FusionMLX.

This module provides OpenAI-compatible audio endpoints:
- POST /v1/audio/transcriptions  - Speech-to-Text
- WS  /v1/audio/stream/asr       - Incremental ASR partials (#2177)
- POST /v1/audio/speech          - Text-to-Speech
- POST /v1/audio/process         - Speech-to-Speech / audio processing
"""

import asyncio
import base64
import json
import logging
import math
import os
import re
import tempfile
from collections.abc import AsyncIterator

import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import Response, StreamingResponse

from ..engines.audio_utils import wav_bytes_to_pcm_frames, wav_header
from ..middleware.auth import check_rate_limit, verify_api_key
from ..pool import EnginePool
from ..server_metrics import get_server_metrics
from .audio_models import (
    AudioConverseResponse,
    AudioMusicRequest,
    AudioSpeechRequest,
    AudioTranscriptionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_pool: EnginePool | None = None


def set_audio_context(pool: EnginePool) -> None:
    """Inject engine pool into this module."""
    global _pool
    _pool = pool


# Maximum upload size for audio files (100 MB).
MAX_AUDIO_UPLOAD_BYTES = 100 * 1024 * 1024

# Maximum base64-encoded ref_audio size (~15 MB raw audio, enough for ~60s).
MAX_REF_AUDIO_BASE64_BYTES = 20 * 1024 * 1024

# Default native TTS chunk cadence. Keep this below the mlx-audio default to
# improve TTFT while still letting the model process the full input at once.
DEFAULT_NATIVE_TTS_STREAMING_INTERVAL_SECONDS = 0.2
MIN_NATIVE_TTS_STREAMING_INTERVAL_SECONDS = 0.01

# Video container extensions that should be routed through ffmpeg decoding.
# mlx-audio only recognises audio-specific extensions (m4a, aac, ogg, opus),
# so we remap video containers to .m4a before handing off. ffmpeg detects the
# actual format from file content, not the extension.
_VIDEO_CONTAINERS = {".mp4", ".mkv", ".mov", ".m4v", ".webm", ".avi"}


# ---------------------------------------------------------------------------
# Engine pool accessor — patched in tests via fusion_mlx.api.audio_routes._get_engine_pool
# ---------------------------------------------------------------------------


def _get_engine_pool():
    """Return the active EnginePool injected via set_audio_context.

    Can be replaced in tests via patch('fusion_mlx.api.audio_routes._get_engine_pool').
    """
    if _pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return _pool


def _resolve_model(model_id: str, default_model: str | None = None) -> str:
    """Resolve a model alias to its real model ID.

    Audio aliases (short names like ``kokoro`` -> ``mlx-community/Kokoro-82M-bf16``)
    are consulted FIRST via the audio registry, so a colliding LLM alias in
    ``model-config.json`` cannot shadow a TTS/STT alias to the wrong model
    (regression guard for issue #660). Non-audio ids fall through to the same
    ``resolve_model_id`` used by LLM/chat endpoints. Then the #508 HuggingFace
    repo-id structural check 404s malformed slash-bearing ids
    (``foo/bar/baz``, ``////``, ``.git`` suffix, over-length) here instead of
    reaching the engine loader and surfacing as an opaque 500.

    ``"default"`` / empty is the OpenAI-spec placeholder for the modality's
    own default: it maps to ``default_model`` (STT/TTS pass their constant)
    instead of the chat resolver, which would land on the served LLM
    (#1297). Surfaces with no defined default fail visibly with a 400.
    """
    from fusion_mlx.audio.registry import resolve_audio_alias
    from fusion_mlx.routes_internal.audio import _validate_hf_repo_id_or_404

    if not model_id or model_id == "default":
        if not default_model:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "type": "invalid_request_error",
                        "code": "invalid_request_error",
                        "message": "model is required",
                        "param": "model",
                    }
                },
            )
        logger.info("audio model %r -> default %s", model_id, default_model)
        model_id = default_model

    audio_entry = resolve_audio_alias(model_id)
    if audio_entry is not None:
        return _validate_hf_repo_id_or_404(audio_entry.hf_id, "audio")

    from fusion_mlx.server import resolve_model_id

    resolved = resolve_model_id(model_id) or model_id
    return _validate_hf_repo_id_or_404(resolved, "audio")


def _get_settings_manager():
    """Return the active ModelSettingsManager from server state, or None.

    Lazy import + defensive guard so the audio router stays usable in tests
    that don't bring up the full server state.
    """
    try:
        from fusion_mlx.server import _server_state
    except Exception:
        return None
    return getattr(_server_state, "settings_manager", None)


def _record_audio_request(model_id: str) -> None:
    """Record audio request count without treating bytes/chars as tokens."""
    try:
        get_server_metrics().record_request_complete(
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=0,
            model_id=model_id,
        )
    except Exception as exc:
        logger.warning("Failed to record audio metrics for %s: %s", model_id, exc)


def _ensure_audio_executor_healthy() -> None:
    # #1189: fast-fail loudly when the audio executor was poisoned by a
    # prior hung job. The watchdog's on_hang already swapped a fresh worker
    # into the registry (poison_executor); the flag stays set until
    # reset_audio_executor_poison / restart so work still enqueued on the
    # dead worker is never mistaken for live work.
    from ..engine_core import is_audio_executor_poisoned

    if not is_audio_executor_poisoned():
        return
    logger.error(
        "audio route: executor poisoned by a prior hang (#1189); "
        "fast-failing with 503. RESTART fusion-mlx to recover."
    )
    raise HTTPException(
        status_code=503,
        detail=(
            "audio executor poisoned by a prior hang; restart fusion-mlx to recover"
        ),
        headers={"Retry-After": "5"},
    )


async def _read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file in chunks, bailing early if it exceeds the limit."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)  # 1 MB chunks
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_AUDIO_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Audio file exceeds maximum allowed size "
                    f"({MAX_AUDIO_UPLOAD_BYTES} bytes)"
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_ref_audio_base64(request: AudioSpeechRequest) -> bytes | None:
    """Validate and decode optional base64 ref_audio from a TTS request."""
    if request.ref_audio is None:
        return None

    if not request.ref_text:
        raise HTTPException(
            status_code=400,
            detail="'ref_text' is required when 'ref_audio' is provided "
            "(must be the transcript of the reference audio)",
        )
    if len(request.ref_audio) > MAX_REF_AUDIO_BASE64_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"ref_audio exceeds maximum allowed size "
                f"({MAX_REF_AUDIO_BASE64_BYTES} bytes base64, "
                f"~60 seconds of audio)"
            ),
        )
    try:
        return base64.b64decode(request.ref_audio, validate=True)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid base64 encoding in 'ref_audio' field",
        )


def _detect_audio_suffix(audio_bytes: bytes) -> str:
    # Sniff magic bytes to pick the right extension so downstream load_audio()
    # decodes with the correct codec instead of misreading MP3/AAC as WAV.
    if audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb":
        return ".mp3"
    if audio_bytes[:4] == b"fLaC":
        return ".flac"
    if audio_bytes[:4] == b"OggS":
        return ".ogg"
    if len(audio_bytes) >= 12 and audio_bytes[4:8] == b"ftyp":
        return ".m4a"
    return ".wav"


def _write_ref_audio_tempfile(audio_bytes: bytes | None) -> str | None:
    """Persist decoded ref audio to a temp file if present."""
    if audio_bytes is None:
        return None
    suffix = _detect_audio_suffix(audio_bytes)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(audio_bytes)
        return tmp.name
    finally:
        tmp.close()


# Explicit-None sentinel: a caller that passes ``cleanup_path=None`` means
# "the ref audio is not a temp file, delete nothing" (#1383 bundles point at
# a user-owned file under ~/.fusion-mlx/voices).
_NO_CLEANUP_PATH = object()


def _cleanup_tempfile(path: str | None) -> None:
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def _resolve_tts_streaming_interval(request: AudioSpeechRequest) -> float:
    """Return a native TTS streaming interval that is safe for mlx-audio."""
    if request.streaming_interval is None:
        return DEFAULT_NATIVE_TTS_STREAMING_INTERVAL_SECONDS

    interval = request.streaming_interval
    if (
        not math.isfinite(interval)
        or interval < MIN_NATIVE_TTS_STREAMING_INTERVAL_SECONDS
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "'streaming_interval' must be at least "
                f"{MIN_NATIVE_TTS_STREAMING_INTERVAL_SECONDS} seconds"
            ),
        )
    return interval


# #1001: bound pool.get_engine in the audio routes so a reload stuck on the
# settle barrier (blocked mx.synchronize under GPU contention after eviction)
# fails fast with a retryable 503 instead of hanging the client indefinitely.
# Generous default: a cold Kokoro load + clear_cache is ~2-5s; under heavy
# Metal contention (27B LLM prefill) it can stretch, so 120s leaves headroom
# while still being bounded.
_AUDIO_LOAD_TIMEOUT_DEFAULT_S = 120.0


def _audio_load_timeout() -> float:
    raw = os.environ.get("FUSION_AUDIO_LOAD_TIMEOUT")
    if not raw:
        return _AUDIO_LOAD_TIMEOUT_DEFAULT_S
    try:
        val = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid FUSION_AUDIO_LOAD_TIMEOUT=%r, falling back to %.0fs",
            raw,
            _AUDIO_LOAD_TIMEOUT_DEFAULT_S,
        )
        return _AUDIO_LOAD_TIMEOUT_DEFAULT_S
    if val <= 0:
        return _AUDIO_LOAD_TIMEOUT_DEFAULT_S
    return val


def _split_tts_text(text: str, max_chars: int = 300) -> list[str]:
    """Split TTS input into conservative sentence-like chunks."""
    text = text.strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?。！？])\s+|\n+", text)
    sentences = [s.strip() for s in sentences if s and s.strip()]
    if not sentences:
        sentences = [text]

    chunks: list[str] = []
    current = ""

    def flush_current() -> None:
        nonlocal current
        if current:
            chunks.append(current.strip())
            current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            flush_current()
            parts = re.split(r"(?<=[,;:，；：])\s*", sentence)
            parts = [p.strip() for p in parts if p and p.strip()]
            buffer = ""
            for part in parts or [sentence]:
                while len(part) > max_chars:
                    if buffer:
                        chunks.append(buffer.strip())
                        buffer = ""
                    chunks.append(part[:max_chars].strip())
                    part = part[max_chars:].strip()
                if not part:
                    continue
                candidate = f"{buffer} {part}".strip() if buffer else part
                if len(candidate) <= max_chars:
                    buffer = candidate
                else:
                    if buffer:
                        chunks.append(buffer.strip())
                    buffer = part
            if buffer:
                chunks.append(buffer.strip())
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if current and len(candidate) > max_chars:
            flush_current()
            current = sentence
        else:
            current = candidate

    flush_current()
    return chunks or [text]


async def _stream_speech_response(
    engine,
    request: AudioSpeechRequest,
    ref_audio_path: str | None,
    streaming_interval: float,
    cleanup_path: str | None | object = _NO_CLEANUP_PATH,
) -> AsyncIterator[bytes]:
    """Stream sentence-level TTS as a single WAV header plus PCM chunks."""
    try:
        if (
            hasattr(engine, "supports_native_tts_streaming")
            and engine.supports_native_tts_streaming()
            and hasattr(engine, "stream_synthesize_pcm")
        ):
            logger.info(
                "TTS native streaming start: model=%s, text_len=%d, voice=%s",
                request.model,
                len(request.input),
                request.voice,
            )
            stream_format: tuple[int, int, int] | None = None
            try:
                async for (
                    sample_rate,
                    channels,
                    sample_width,
                    pcm_bytes,
                ) in engine.stream_synthesize_pcm(
                    request.input,
                    voice=request.voice,
                    speed=request.speed,
                    instructions=request.instructions,
                    ref_audio=ref_audio_path,
                    ref_text=request.ref_text,
                    temperature=request.temperature,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    repetition_penalty=request.repetition_penalty,
                    max_tokens=request.max_tokens,
                    streaming_interval=streaming_interval,
                ):
                    fmt = (sample_rate, channels, sample_width)
                    if stream_format is None:
                        stream_format = fmt
                        yield wav_header(
                            sample_rate=sample_rate,
                            channels=channels,
                            sample_width=sample_width,
                        )
                    elif fmt != stream_format:
                        raise RuntimeError(
                            "Inconsistent native streaming PCM format: "
                            f"expected {stream_format}, got {fmt}"
                        )
                    if pcm_bytes:
                        yield pcm_bytes
            except NotImplementedError:
                if stream_format is not None:
                    raise
                logger.info(
                    "TTS native streaming unavailable at runtime; falling back "
                    "to segmented synthesis: model=%s",
                    request.model,
                )
            else:
                return

        segments = _split_tts_text(request.input)
        logger.info(
            "TTS streaming start: model=%s, text_len=%d, segments=%d, voice=%s",
            request.model,
            len(request.input),
            len(segments),
            request.voice,
        )

        stream_format: tuple[int, int, int] | None = None
        for idx, segment in enumerate(segments, start=1):
            wav_bytes = await engine.synthesize(
                segment,
                voice=request.voice,
                speed=request.speed,
                instructions=request.instructions,
                ref_audio=ref_audio_path,
                ref_text=request.ref_text,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                max_tokens=request.max_tokens,
            )
            sample_rate, channels, sample_width, pcm_bytes = wav_bytes_to_pcm_frames(
                wav_bytes
            )
            fmt = (sample_rate, channels, sample_width)
            if stream_format is None:
                stream_format = fmt
                yield wav_header(
                    sample_rate=sample_rate,
                    channels=channels,
                    sample_width=sample_width,
                )
            elif fmt != stream_format:
                raise RuntimeError(
                    "Inconsistent WAV format across TTS segments: "
                    f"expected {stream_format}, got {fmt}"
                )
            logger.debug(
                "TTS streaming segment %d/%d: text_len=%d, pcm_bytes=%d",
                idx,
                len(segments),
                len(segment),
                len(pcm_bytes),
            )
            if pcm_bytes:
                yield pcm_bytes
    finally:
        if cleanup_path is _NO_CLEANUP_PATH:
            _cleanup_tempfile(ref_audio_path)
        elif cleanup_path is not None:
            _cleanup_tempfile(cleanup_path)


async def _stream_with_prefetched_chunk(
    first_chunk: bytes,
    stream: AsyncIterator[bytes],
) -> AsyncIterator[bytes]:
    """Yield a chunk fetched before response headers, then the rest of the stream."""
    try:
        yield first_chunk
        async for chunk in stream:
            yield chunk
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/v1/audio/transcriptions",
    response_model=AudioTranscriptionResponse,
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_transcription(
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str | None = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
    max_tokens: int | None = Form(None),
    word_timestamps: bool = Form(False),
):
    """OpenAI-compatible audio transcription endpoint (Speech-to-Text).

    Note: ``response_format`` only ``json`` is implemented (srt/vtt/verbose_json
    return 400). ``temperature`` is accepted for OpenAI API compatibility but
    not yet implemented — non-default values return 422 (#1041).

    ``max_tokens`` is an FusionMLX extension that raises the underlying model's
    output cap. Useful for long audio with models like VibeVoice-ASR whose
    mlx-audio default (8192) truncates ~24 min files. When omitted, the
    model's own default applies.

    ``word_timestamps`` is an FusionMLX extension that exposes mlx-audio's native
    word-level alignment for Whisper models. When True, each segment in the
    response includes a ``words`` array of
    ``{word, start, end, probability}`` objects. Default False preserves the
    existing response shape for every current caller.
    """
    from fusion_mlx.engines.stt import STTEngine
    from fusion_mlx.exceptions import ModelNotFoundError

    # FC-10 (#0907 audit): response_format is accepted for OpenAI
    # compatibility but only ``json`` is implemented (srt/vtt/verbose_json
    # are not). Failing visibly (400) here beats silently returning json to
    # a client that requested subtitles and will feed the wrong shape into a
    # downstream caption workflow.
    if response_format not in ("json",):
        raise HTTPException(
            status_code=400,
            detail=f"response_format='{response_format}' is not supported: "
            "only 'json' is implemented. Convert to srt/vtt client-side from "
            "the returned segments.",
        )

    # #1041: temperature is accepted for OpenAI API compatibility but not yet
    # implemented in the STT engine. Non-default values fail visibly (422)
    # instead of silently swallowing — the client needs to know their sampling
    # preference was ignored.
    if temperature != 0.0:
        raise HTTPException(
            status_code=422,
            detail=f"temperature={temperature} is not supported for transcription: "
            "only greedy decoding (temperature=0.0) is implemented.",
        )

    # #508: validate/resolve the model BEFORE touching the engine pool so
    # a malformed model id 404s cleanly even when the server has not
    # initialized a pool yet (was 503 "Server not initialized").
    _ensure_audio_executor_healthy()
    resolved_model = _resolve_model(model, _DEFAULT_STT_MODEL)
    pool = _get_engine_pool()

    # Load the engine via pool (handles model loading and LRU eviction)
    try:
        engine = await pool.get_engine(resolved_model)
    except ModelNotFoundError as exc:
        avail = ", ".join(exc.available_models) if exc.available_models else "(none)"
        raise HTTPException(
            status_code=404,
            detail=f"Model '{resolved_model}' not found. Available: {avail}",
        ) from exc
    except Exception as exc:
        logger.exception(
            "audio transcription engine load failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    if not isinstance(engine, STTEngine):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{resolved_model}' is not a speech-to-text model",
        )

    # Save uploaded file to a temp path so the engine can open it by path.
    # Remap video container extensions to .m4a so mlx-audio routes them
    # through ffmpeg instead of miniaudio (which can't decode containers).
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    if suffix.lower() in _VIDEO_CONTAINERS:
        suffix = ".m4a"
    tmp_path = None
    try:
        content = await _read_upload(file)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            tmp.write(content)

        # Effective max_tokens precedence: request > per-model setting (if any) >
        # model's own ``generate(max_tokens=...)`` default. The per-model lookup
        # mirrors how chat completions reads ModelSettings.max_tokens for LLMs;
        # for STT, settings.json's ``max_tokens`` (e.g. raised to 65536 for
        # VibeVoice-ASR) becomes the durable default for that model.
        effective_max_tokens = max_tokens
        if effective_max_tokens is None:
            sm = _get_settings_manager()
            if sm is not None:
                try:
                    ms = sm.get_settings(resolved_model)
                    if ms is not None and getattr(ms, "max_tokens", None) is not None:
                        effective_max_tokens = ms.max_tokens
                except Exception:
                    pass

        transcribe_kwargs: dict = {"language": language}
        if effective_max_tokens is not None:
            transcribe_kwargs["max_tokens"] = effective_max_tokens
        if word_timestamps:
            transcribe_kwargs["word_timestamps"] = True
        result = await engine.transcribe(tmp_path, **transcribe_kwargs)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "audio transcription failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    _record_audio_request(resolved_model)

    try:
        from ..telemetry import emit
        from ..telemetry.activation_spec import (
            ACTIVATION_FIRST_DICTATION,
            SURFACE_API,
        )

        _audio_text = result.get("text", "") or ""
        emit.request(
            endpoint="/v1/audio/transcriptions",
            model_alias=resolved_model,
            stream=False,
            tool_call_used=False,
            prompt_tokens=0,
            completion_tokens=len(_audio_text),
            ttft_ms=0.0,
            tps=0.0,
            status=200,
        )
        emit.activation(
            activation_kind=ACTIVATION_FIRST_DICTATION,
            surface=SURFACE_API,
        )
    except Exception:
        logger.debug(
            "telemetry dictation activation emit failed",
            exc_info=True,
        )

    # Build response directly from the dict returned by STTEngine
    segments = result.get("segments") or None

    return AudioTranscriptionResponse(
        text=result.get("text", ""),
        language=result.get("language"),
        duration=result.get("duration"),
        segments=segments,
    )


# Issue #2177: incremental ASR over WebSocket for the fusion-speech duplex
# voice channel. Contract: the client streams 16 kHz mono s16le PCM as
# binary frames; a text frame {"type": "end"} closes the utterance. The
# server emits text frames: {"type": "ready", "model"} once the engine is
# loaded, {"type": "asr.partial", "text", "revision", "stable_prefix"} per
# ~640 ms window with new speech, and {"type": "asr.final", ...} once at
# end. Silent windows are never decoded (whisper would emit phantom text on
# non-speech) and produce at most one empty partial per silence stretch.
# One utterance per connection; the server closes with 1000 after the
# final. Auth mirrors /v1/responses/ws: ?token=<api_key> query param or
# sec-websocket-protocol prefix; rejected handshakes close 4401.
@router.websocket("/v1/audio/stream/asr")
async def stream_asr_ws(websocket: WebSocket):
    from fusion_mlx.engines.stt import STTEngine

    from ..audio.streaming import StreamingSTTSession
    from ..config import get_config

    cfg = get_config()
    api_key = getattr(cfg, "api_key", None) or ""
    token = websocket.query_params.get("token") or ""
    sub = websocket.headers.get("sec-websocket-protocol", "")
    if api_key and token != api_key and not sub.startswith(api_key):
        await websocket.close(code=4401, reason="unauthorized")
        return
    await websocket.accept()

    language = websocket.query_params.get("language") or None
    model_param = websocket.query_params.get("model") or "default"

    async def _fail(reason: str, code: int) -> None:
        try:
            await websocket.send_json({"type": "error", "error": reason})
            await websocket.close(code=code)
        except Exception:
            logger.debug("streaming ASR: client already gone (%s)", reason)

    try:
        _ensure_audio_executor_healthy()
        resolved_model = _resolve_model(model_param, _DEFAULT_STT_MODEL)
        pool = _get_engine_pool()
        engine = await pool.get_engine(resolved_model)
        if not isinstance(engine, STTEngine):
            await _fail(f"Model '{resolved_model}' is not a speech-to-text model", 1008)
            return
    except HTTPException as exc:
        # 5xx (e.g. #1189 poisoned audio executor) is retryable -> 1013.
        code = 1013 if exc.status_code >= 500 else 1008
        detail = exc.detail
        reason = detail if isinstance(detail, str) else json.dumps(detail, default=str)
        await _fail(reason, code)
        return
    except Exception as exc:
        logger.exception(
            "streaming ASR engine load failed for %s: %s", model_param, exc
        )
        await _fail("Internal server error", 1011)
        return

    # Same effective max_tokens precedence as the batch endpoint so the
    # final matches batch accuracy (#2177): per-model settings.json value.
    transcribe_kwargs: dict = {"language": language}
    sm = _get_settings_manager()
    if sm is not None:
        try:
            ms = sm.get_settings(resolved_model)
            if ms is not None and getattr(ms, "max_tokens", None) is not None:
                transcribe_kwargs["max_tokens"] = ms.max_tokens
        except Exception:
            pass

    async def _decode(wav_path: str) -> dict:
        return await engine.transcribe(wav_path, **transcribe_kwargs)

    session = StreamingSTTSession(_decode, language=language)
    logger.info("streaming ASR session ready model=%s", resolved_model)
    try:
        await websocket.send_json({"type": "ready", "model": resolved_model})
    except Exception:
        logger.info("streaming ASR: client left before ready frame")
        return

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                logger.info("streaming ASR: client disconnected before end frame")
                return
            data = msg.get("bytes")
            if data:
                session.feed(data)
                partial = await session.maybe_partial()
                if partial is not None:
                    await websocket.send_json(
                        {
                            "type": "asr.partial",
                            "text": partial.text,
                            "revision": partial.revision,
                            "stable_prefix": partial.stable_prefix,
                        }
                    )
                continue
            raw = msg.get("text")
            if not raw:
                continue
            try:
                control = json.loads(raw)
            except Exception:
                await websocket.send_json(
                    {"type": "error", "error": "invalid JSON control frame"}
                )
                continue
            ctype = control.get("type") if isinstance(control, dict) else None
            if ctype != "end":
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": f"unsupported control frame type {ctype!r}",
                    }
                )
                continue
            final = await session.finish()
            _record_audio_request(resolved_model)
            await websocket.send_json(
                {
                    "type": "asr.final",
                    "text": final.get("text", ""),
                    "language": final.get("language"),
                    "duration": final.get("duration"),
                    "segments": final.get("segments") or [],
                    "revision": final.get("revision"),
                }
            )
            await websocket.close(code=1000)
            return
    except ValueError as exc:
        # feed() over the FUSION_ASR_STREAM_MAX_SECONDS budget -> 1009
        # (message too big); the client must finalize and reconnect.
        await _fail(str(exc), 1009)
    except WebSocketDisconnect:
        logger.info("streaming ASR: client disconnected")
    except Exception as exc:
        logger.exception("streaming ASR session failed: %s", exc)
        await _fail("Internal server error", 1011)


@router.get(
    "/v1/audio/voices",
    dependencies=[Depends(verify_api_key)],
)
async def list_voices():
    """#1085: voice capability metadata — lets clients discover which
    voices support which languages instead of getting silent/garbled
    audio from a mismatched voice."""
    from fusion_mlx.audio.registry import list_audio_aliases

    voices: list[dict] = []
    for entry in list_audio_aliases():
        if entry.type != "tts":
            continue
        voice_info: dict = {
            "model": entry.alias,
            "default_voice": entry.default_voice,
            "languages": (entry.languages.split(",") if entry.languages else None),
            "family": entry.family,
        }
        if entry.family == "kokoro":
            from fusion_mlx.audio.cjk import kokoro_voice_capabilities

            voice_info["mandarin_voices"] = kokoro_voice_capabilities()
        voices.append(voice_info)

    # #1336: trained voice packages are addressable as `voice_ref` on
    # /v1/audio/speech, so list them next to the stock model entries.
    from fusion_mlx.training.voice_service import list_trained_voices

    trained: list[dict] = []
    for manifest in list_trained_voices():
        if not manifest.get("ready"):
            continue
        trained.append(
            {
                "voice_ref": manifest.get("voice_id"),
                "model": manifest.get("base_model"),
                "base_voice": manifest.get("base_voice"),
                "family": manifest.get("family"),
                "tenant_id": manifest.get("tenant_id"),
                "sample_count": manifest.get("sample_count"),
                "audio_seconds": manifest.get("audio_seconds"),
                "quality": manifest.get("quality"),
                "created_at": manifest.get("created_at"),
            }
        )
    # #1383: server-side reference-voice bundles are addressable as `voice`
    # on cloning-capable models, so list them alongside the model entries.
    from fusion_mlx.audio.tts import KOKORO_VOICES
    from fusion_mlx.audio.voice_bundles import list_voice_bundles

    bundles = list_voice_bundles()

    # #1663: flat per-voice catalog for voice casting — every voice the
    # server can address (Kokoro built-ins + cloned packs/bundles) with a
    # uniform {id, name, lang, kind, preview_url} shape.
    def _kokoro_lang(voice_id: str) -> str:
        return {"a": "en-US", "b": "en-GB", "z": "zh-CN"}.get(voice_id[:1], "en-US")

    catalog: list[dict] = []
    for voice_id in KOKORO_VOICES:
        catalog.append(
            {
                "id": voice_id,
                "name": voice_id,
                "lang": _kokoro_lang(voice_id),
                "kind": "builtin",
                "preview_url": None,
            }
        )
    for manifest in list_trained_voices():
        if not manifest.get("ready"):
            continue
        catalog.append(
            {
                "id": manifest.get("voice_id"),
                "name": manifest.get("voice_id"),
                "lang": None,
                "kind": "cloned",
                "preview_url": None,
            }
        )
    for bundle in bundles:
        catalog.append(
            {
                "id": bundle.get("name"),
                "name": bundle.get("name"),
                "lang": None,
                "kind": "cloned",
                "preview_url": None,
            }
        )

    return {
        "voices": voices,
        "trained_voices": trained,
        "voice_bundles": bundles,
        "catalog": catalog,
    }


@router.post(
    "/v1/audio/speech",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_speech(request: AudioSpeechRequest):
    """OpenAI-compatible text-to-speech endpoint."""
    from fusion_mlx.engines.tts import TTSEngine
    from fusion_mlx.exceptions import ModelNotFoundError

    if not request.input or not request.input.strip():
        # R11-B-F2 (#724): OpenAI envelope with ``param="input"`` so SDK
        # error branches can pattern-match (not a bare-string ``detail``).
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_request_error",
                    "param": "input",
                    "message": "'input' field must be non-empty (not blank)",
                }
            },
        )
    streaming_interval = DEFAULT_NATIVE_TTS_STREAMING_INTERVAL_SECONDS
    if request.stream:
        if request.response_format not in (None, "wav"):
            raise HTTPException(
                status_code=400,
                detail="Streaming TTS currently only supports response_format='wav'",
            )
        streaming_interval = _resolve_tts_streaming_interval(request)

    # #1336: a trained voice package resolves to its .safetensors pack, which
    # the kokoro pipeline loads exactly like a stock voice name. Explicit
    # `voice` still wins; an unknown ref is a loud 404 rather than a silent
    # fall back to the default voice. Resolved before any engine work so a
    # bad ref never triggers a model load (or its retryable-503 path).
    if request.voice_ref and not request.voice:
        from fusion_mlx.training.voice_service import resolve_voice_ref

        resolved_ref = resolve_voice_ref(request.voice_ref)
        if resolved_ref is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"voice_ref {request.voice_ref!r} not found; train it with "
                    "POST /admin/api/fine-tune/voice/jobs or list "
                    "GET /admin/api/fine-tune/voice/backends"
                ),
            )
        request.voice = resolved_ref
        logger.info(
            "audio/speech: voice_ref %s resolved to %s",
            request.voice_ref,
            resolved_ref,
        )

    audio_bytes = _decode_ref_audio_base64(request)

    # #508: validate/resolve model before pool init (404 on malformed id).
    _ensure_audio_executor_healthy()
    resolved_model = _resolve_model(request.model, _DEFAULT_TTS_MODEL)
    pool = _get_engine_pool()

    # #1001: after memory_enforcer evicts the TTS model, a reload's settle
    # barrier (mx.synchronize) could block on the contended Metal device and
    # hang the client silently with no engine log. Log entry/exit + bound the
    # get_engine call so a stuck reload fails fast with a retryable 503
    # (route layer maps TimeoutError to 503) instead of hanging forever.
    logger.info(
        "audio/speech: acquiring engine for %r (stream=%s)",
        resolved_model,
        bool(request.stream),
    )
    try:
        load_timeout = _audio_load_timeout()
        engine = await asyncio.wait_for(
            pool.get_engine(resolved_model), timeout=load_timeout
        )
    except ModelNotFoundError as exc:
        avail = ", ".join(exc.available_models) if exc.available_models else "(none)"
        raise HTTPException(
            status_code=404,
            detail=f"Model '{resolved_model}' not found. Available: {avail}",
        ) from exc
    except TimeoutError:
        logger.error(
            "audio/speech: engine load timed out after %.1fs for %r — "
            "reload path stuck (likely Metal device contention after "
            "eviction); returning 503 retryable",
            load_timeout,
            resolved_model,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "error": {
                    "type": "server_error",
                    "code": "engine_load_timeout",
                    "message": (
                        "TTS engine reload timed out — the model was likely "
                        "evicted under memory pressure and the reload is "
                        "blocked on GPU contention. Retry the request."
                    ),
                }
            },
        )
    except Exception as exc:
        logger.exception(
            "audio speech engine load failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc
    logger.info("audio/speech: engine acquired for %r", resolved_model)

    if not isinstance(engine, TTSEngine):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{resolved_model}' is not a text-to-speech model",
        )

    temp_ref_audio_path = _write_ref_audio_tempfile(audio_bytes)
    ref_audio_path = temp_ref_audio_path

    # #1383: server-side reference-voice bundles. A ``voice`` naming
    # ~/.fusion-mlx/voices/<name>/ (ref.wav + ref.txt) resolves to that pair
    # for cloning-capable models, so clients need not ship their own
    # reference audio. An explicit ref_audio in the request always wins, and
    # models without a ref_audio parameter (Kokoro & co.) keep their preset
    # voices untouched.
    if request.voice and temp_ref_audio_path is None:
        from fusion_mlx.audio.voice_bundles import resolve_voice_bundle

        bundle = resolve_voice_bundle(request.voice)
        if bundle is not None:
            if engine.supports_voice_cloning():
                request.voice = None
                request.ref_text = request.ref_text or bundle.ref_text
                ref_audio_path = str(bundle.audio_path)
                logger.info(
                    "audio/speech: voice %r resolved to bundle %s (%s)",
                    bundle.name,
                    bundle.audio_path,
                    resolved_model,
                )
            else:
                logger.warning(
                    "audio/speech: voice %r matches bundle %s but %s does not "
                    "accept ref_audio; using it as a preset voice name",
                    bundle.name,
                    bundle.audio_path,
                    resolved_model,
                )

    # R11-B-F3 (#725): resolve the literal ``voice="default"`` to the
    # registry's ``default_voice`` for the resolved model (short alias OR
    # HF id, both via resolve_audio_alias's reverse index). Non-"default"
    # voices pass through unchanged; unknown models pass "default" through
    # so the engine's family detector still owns the decision. Assign back
    # onto the request so BOTH the streaming path (reads request.voice in
    # _stream_speech_response) and the non-streaming path below see the
    # resolved value.
    if request.voice == "default":
        from fusion_mlx.routes_internal.audio import (
            _resolve_default_voice_literal,
        )

        request.voice = _resolve_default_voice_literal(request.model, request.voice)

    if request.stream:
        # #1192: FD pressure gate — reject NEW streams at >=90% fd usage.
        from ..fd_watchdog import ensure_stream_fd_capacity

        ensure_stream_fd_capacity()
        stream = _stream_speech_response(
            engine,
            request,
            ref_audio_path,
            streaming_interval,
            cleanup_path=temp_ref_audio_path,
        )
        try:
            first_chunk = await stream.__anext__()
        except StopAsyncIteration as exc:
            raise HTTPException(
                status_code=500,
                detail="TTS streaming produced no audio output",
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception(
                "audio speech streaming failed: %s(%s)",
                type(exc).__name__,
                exc,
            )
            raise HTTPException(
                status_code=500, detail="Internal server error"
            ) from exc
        return StreamingResponse(
            _stream_with_prefetched_chunk(first_chunk, stream),
            media_type="audio/wav",
        )

    try:
        wav_bytes = await engine.synthesize(
            request.input,
            voice=request.voice,
            speed=request.speed,
            instructions=request.instructions,
            ref_audio=ref_audio_path,
            ref_text=request.ref_text,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            max_tokens=request.max_tokens,
        )
    except HTTPException:
        raise
    except TimeoutError as exc:
        # asyncio.wait_for in TTSEngine.synthesize raises TimeoutError when the
        # audio executor is starved by concurrent GPU work (LLM prefill / FLUX.2).
        # Surface as 503 (retryable) — not 500 — so downstream callers (e.g.
        # fusion-comfyui voice.py) can retry with backoff (#472).
        logger.warning(
            "audio speech synthesize timed out for %s: %s(%s) — GPU busy, "
            "retry later (raise FUSION_TTS_TIMEOUT to extend the ceiling)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail="TTS synthesis timed out (GPU busy), retry later",
            headers={"Retry-After": "5"},
        ) from exc
    except ValueError as exc:
        # Client-input errors (e.g. unsupported voice on a Base TTS model,
        # invalid ref_audio) are 400, not 500 — the model loaded fine; the
        # request parameters are wrong.
        logger.warning(
            "audio speech bad request for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "audio speech synthesize failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc
    finally:
        _cleanup_tempfile(temp_ref_audio_path)

    _record_audio_request(resolved_model)

    return Response(content=wav_bytes, media_type="audio/wav")


@router.post(
    "/v1/audio/process",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def process_audio(
    file: UploadFile = File(...),
    model: str = Form(...),
):
    """Audio processing endpoint (speech enhancement, source separation, STS).

    Accepts a multipart audio file upload and a model identifier, processes
    the audio through an STS engine (e.g. DeepFilterNet, MossFormer2,
    SAMAudio, LFM2.5-Audio), and returns WAV bytes of the processed audio.
    """
    from fusion_mlx.engines.sts import STSEngine
    from fusion_mlx.exceptions import ModelNotFoundError

    # #508: validate/resolve model before pool init (404 on malformed id).
    _ensure_audio_executor_healthy()
    resolved_model = _resolve_model(model)
    pool = _get_engine_pool()

    # Load the engine via pool (handles model loading and LRU eviction)
    try:
        engine = await pool.get_engine(resolved_model)
    except ModelNotFoundError as exc:
        avail = ", ".join(exc.available_models) if exc.available_models else "(none)"
        raise HTTPException(
            status_code=404,
            detail=f"Model '{resolved_model}' not found. Available: {avail}",
        ) from exc
    except Exception as exc:
        logger.exception(
            "audio sts engine load failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    if not isinstance(engine, STSEngine):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{resolved_model}' is not a speech-to-speech / audio processing model",
        )

    # Save uploaded file to a temp path so the engine can open it by path.
    # Remap video container extensions to .m4a so mlx-audio routes them
    # through ffmpeg instead of miniaudio (which can't decode containers).
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    if suffix.lower() in _VIDEO_CONTAINERS:
        suffix = ".m4a"
    tmp_path = None
    try:
        content = await _read_upload(file)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            tmp.write(content)

        wav_bytes = await engine.process(tmp_path)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "audio sts process failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    _record_audio_request(resolved_model)

    return Response(content=wav_bytes, media_type="audio/wav")


# ---------------------------------------------------------------------------
# POST /v1/audio/converse — end-to-end voice conversation
# (S3.3: audio-in → LLM → audio-out, demo-level chained pipeline)
# ---------------------------------------------------------------------------


_DEFAULT_STT_MODEL = "mlx-community/whisper-large-v3-mlx"
_DEFAULT_TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
_DEFAULT_CONVERSE_MAX_TOKENS = 512
_DEFAULT_CONVERSE_TEMPERATURE = 0.7


@router.post(
    "/v1/audio/converse",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def converse(
    file: UploadFile = File(...),
    model: str = Form(...),
    stt_model: str | None = Form(None),
    tts_model: str | None = Form(None),
    voice: str = Form("default"),
    system_prompt: str | None = Form(None),
    max_tokens: int = Form(_DEFAULT_CONVERSE_MAX_TOKENS),
    temperature: float = Form(_DEFAULT_CONVERSE_TEMPERATURE),
    speed: float = Form(1.0),
    include_metadata: bool = Form(False),
):
    """End-to-end voice conversation: speech-in → LLM → speech-out.

    Chains three engines in one request:
    1. STT: transcribe the uploaded audio → user text
    2. LLM: generate a reply from the transcribed text
    3. TTS: synthesize the LLM reply → audio bytes

    Returns WAV audio (same as /v1/audio/speech). When
    ``include_metadata=true``, returns a JSON envelope with transcript +
    reply + base64-encoded audio.
    """
    from fusion_mlx.engines.stt import STTEngine
    from fusion_mlx.engines.tts import TTSEngine
    from fusion_mlx.exceptions import ModelNotFoundError

    _ensure_audio_executor_healthy()
    pool = _get_engine_pool()

    # --- Stage 1: STT — transcribe user speech ---
    stt_resolved = _resolve_model(stt_model or _DEFAULT_STT_MODEL, _DEFAULT_STT_MODEL)
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    if suffix.lower() in _VIDEO_CONTAINERS:
        suffix = ".m4a"
    stt_tmp_path = None
    try:
        content = await _read_upload(file)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            stt_tmp_path = tmp.name
            tmp.write(content)

        try:
            stt_engine = await pool.get_engine(stt_resolved)
        except ModelNotFoundError as exc:
            avail = (
                ", ".join(exc.available_models) if exc.available_models else "(none)"
            )
            raise HTTPException(
                status_code=404,
                detail=f"STT model '{stt_resolved}' not found. Available: {avail}",
            ) from exc

        if not isinstance(stt_engine, STTEngine):
            raise HTTPException(
                status_code=400,
                detail=f"Model '{stt_resolved}' is not a speech-to-text model",
            )

        stt_result = await stt_engine.transcribe(stt_tmp_path)
        user_text = (stt_result.get("text") or "").strip()
        logger.info(
            "converse STT done: model=%s, text_len=%d",
            stt_resolved,
            len(user_text),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "converse STT failed for %s: %s(%s)",
            stt_resolved,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(500, "Internal server error") from exc
    finally:
        if stt_tmp_path and os.path.exists(stt_tmp_path):
            try:
                os.unlink(stt_tmp_path)
            except OSError:
                pass

    if not user_text:
        raise HTTPException(
            status_code=422,
            detail="Speech transcription returned empty text — no speech detected",
        )

    _record_audio_request(stt_resolved)

    # --- Stage 2: LLM — generate reply ---
    from fusion_mlx.server import resolve_model_id

    llm_resolved = resolve_model_id(model) or model
    try:
        llm_engine = await pool.get_engine(llm_resolved)
    except ModelNotFoundError as exc:
        avail = ", ".join(exc.available_models) if exc.available_models else "(none)"
        raise HTTPException(
            status_code=404,
            detail=f"LLM model '{llm_resolved}' not found. Available: {avail}",
        ) from exc
    except Exception as exc:
        logger.exception(
            "converse LLM load failed for %s: %s(%s)",
            llm_resolved,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(500, "Internal server error") from exc

    from fusion_mlx.engines.batched import BatchedEngine

    if not isinstance(llm_engine, BatchedEngine):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{llm_resolved}' is not a text LLM",
        )

    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})

    try:
        gen = await llm_engine.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        reply_text = (gen.text or "").strip()
        logger.info(
            "converse LLM done: model=%s, reply_len=%d, tokens=%d",
            llm_resolved,
            len(reply_text),
            gen.completion_tokens,
        )
    except Exception as exc:
        logger.exception(
            "converse LLM generate failed for %s: %s(%s)",
            llm_resolved,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(500, "Internal server error") from exc

    if not reply_text:
        raise HTTPException(
            status_code=422,
            detail="LLM generated empty reply",
        )

    # --- Stage 3: TTS — synthesize reply speech ---
    tts_resolved = _resolve_model(tts_model or _DEFAULT_TTS_MODEL, _DEFAULT_TTS_MODEL)
    try:
        tts_engine = await pool.get_engine(tts_resolved)
    except ModelNotFoundError as exc:
        avail = ", ".join(exc.available_models) if exc.available_models else "(none)"
        raise HTTPException(
            status_code=404,
            detail=f"TTS model '{tts_resolved}' not found. Available: {avail}",
        ) from exc

    if not isinstance(tts_engine, TTSEngine):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{tts_resolved}' is not a text-to-speech model",
        )

    if voice == "default":
        from fusion_mlx.routes_internal.audio import _resolve_default_voice_literal

        voice = _resolve_default_voice_literal(tts_resolved, voice)

    try:
        wav_bytes = await tts_engine.synthesize(reply_text, voice=voice, speed=speed)
    except TimeoutError as exc:
        logger.warning(
            "converse TTS timed out for %s: %s(%s) — GPU busy",
            tts_resolved,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail="TTS synthesis timed out (GPU busy), retry later",
            headers={"Retry-After": "5"},
        ) from exc
    except Exception as exc:
        logger.exception(
            "converse TTS failed for %s: %s(%s)",
            tts_resolved,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(500, "Internal server error") from exc

    _record_audio_request(tts_resolved)

    logger.info(
        "converse complete: stt=%s llm=%s tts=%s wav_bytes=%d",
        stt_resolved,
        llm_resolved,
        tts_resolved,
        len(wav_bytes),
    )

    if include_metadata:
        return AudioConverseResponse(
            transcript=user_text,
            reply=reply_text,
            audio=base64.b64encode(wav_bytes).decode("ascii"),
        )

    return Response(content=wav_bytes, media_type="audio/wav")


def _stereo_wav_bytes(wav_np: "np.ndarray", sample_rate: int) -> bytes:
    import io
    import wave

    pcm = (np.clip(wav_np, -1.0, 1.0) * 32767).astype(np.int16)
    if pcm.ndim == 1:
        pcm = np.stack([pcm, pcm], axis=-1)
    elif pcm.shape[-1] == 1:
        pcm = np.concatenate([pcm, pcm], axis=-1)
    interleaved = pcm.reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.tobytes())
    return buf.getvalue()


@router.post(
    "/v1/audio/music",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_music(request: AudioMusicRequest):
    from fusion_mlx.engines.music import MusicGenEngine
    from fusion_mlx.exceptions import ModelNotFoundError

    if not request.caption or not request.caption.strip():
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_request_error",
                    "param": "caption",
                    "message": "'caption' field must be non-empty (not blank)",
                }
            },
        )

    _ensure_audio_executor_healthy()
    resolved_model = _resolve_model(request.model)
    pool = _get_engine_pool()

    # ACE-Step1.5 ships a non-standard repo layout (turbo config under
    # acestep-v15-turbo/, not snapshot root) so discovery does not list it.
    # Ensure a lazy audio_music entry exists so the pool lazy-loads
    # MusicGenEngine via _load_engine on this first request (issue #988).
    if not pool.has_entry(resolved_model):
        pool.register_audio_engine_entry(resolved_model, resolved_model, "audio_music")
        logger.info(
            "registered lazy audio_music entry for %s on first request",
            resolved_model,
        )

    try:
        engine = await pool.get_engine(resolved_model)
    except ModelNotFoundError as exc:
        avail = ", ".join(exc.available_models) if exc.available_models else "(none)"
        raise HTTPException(
            status_code=404,
            detail=f"Model '{resolved_model}' not found. Available: {avail}",
        ) from exc
    except Exception as exc:
        logger.exception(
            "music engine load failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    if not isinstance(engine, MusicGenEngine):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{resolved_model}' is not a music generation model",
        )

    try:
        wav_np, sr = await engine.generate_music(
            caption=request.caption,
            lyrics=request.lyrics,
            duration=request.duration,
            language=request.language,
            bpm=request.bpm,
            timesignature=request.timesignature,
            keyscale=request.keyscale,
            seed=request.seed,
            shift=request.shift,
            infer_method=request.infer_method,
        )
    except TimeoutError as exc:
        logger.warning(
            "music generation timed out for %s: %s(%s) — GPU busy, retry later",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail="Music generation timed out (GPU busy), retry later",
            headers={"Retry-After": "5"},
        ) from exc
    except ValueError as exc:
        logger.warning(
            "music generation bad request for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "music generation failed for %s: %s(%s)",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    _record_audio_request(resolved_model)

    fmt = request.response_format or "wav"
    if fmt != "wav":
        try:
            import io as _io

            import soundfile as sf

            buf = _io.BytesIO()
            sf.write(buf, wav_np, sr, format=fmt.upper() if fmt != "ogg" else "OGG")
            logger.info(
                "music gen responded %s bytes=%d sr=%d dur=%.1fs",
                fmt,
                buf.tell(),
                sr,
                request.duration,
            )
            media = "audio/flac" if fmt == "flac" else f"audio/{fmt}"
            return Response(content=buf.getvalue(), media_type=media)
        except Exception as exc:
            logger.warning(
                "music gen format %s encode failed (%s); falling back to wav",
                fmt,
                exc,
            )

    wav_bytes = _stereo_wav_bytes(wav_np, sr)
    logger.info(
        "music gen responded wav bytes=%d sr=%d dur=%.1fs caption=%r",
        len(wav_bytes),
        sr,
        request.duration,
        request.caption[:60],
    )
    return Response(content=wav_bytes, media_type="audio/wav")
