# SPDX-License-Identifier: Apache-2.0
"""STT (Speech-to-Text) engine for fusion-mlx."""

import asyncio
import gc
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import hf_hub_download

try:
    from mlx_audio.stt.utils import get_model_path
except ImportError:  # mlx_audio may be stubbed in tests; repair resolves lazily
    get_model_path = None

from ..engine_core import get_executor
from .base import BaseNonStreamingEngine

logger = logging.getLogger(__name__)

_ISO_TO_STT_LANG: dict[str, str] = {
    "zh": "chinese",
    "yue": "cantonese",
    "en": "english",
    "de": "german",
    "es": "spanish",
    "fr": "french",
    "it": "italian",
    "pt": "portuguese",
    "ru": "russian",
    "ko": "korean",
    "ja": "japanese",
}


def _normalize_stt_generate_language(language: str | None) -> str | None:
    if not language:
        return None
    n = language.strip()
    if not n:
        return None
    return _ISO_TO_STT_LANG.get(n.lower(), n)


def _missing_processor_hint(model_name: str) -> str:
    return (
        f"STT model '{model_name}' is missing the HuggingFace processor / "
        "feature-extractor configuration. Use an HF-compatible variant or copy "
        "preprocessor_config.json from the upstream repo."
    )


def _wrap_stt_load_error(model_name: str, exc: Exception) -> Exception:
    msg = str(exc).lower()
    if any(
        h in msg
        for h in ("preprocessor_config.json", "feature extractor", "featureextractor")
    ):
        return RuntimeError(
            f"{_missing_processor_hint(model_name)} Original error: {exc}"
        )
    return exc


def _validate_stt_processor(model_name: str, model: Any) -> None:
    module_name = type(model).__module__ or ""
    if "whisper" not in module_name.lower():
        return
    if not hasattr(model, "_processor") or model._processor is not None:
        return
    raise RuntimeError(_missing_processor_hint(model_name))


_TIMESTAMP_GUARD_APPLIED = False


def ensure_whisper_timestamp_guard() -> None:
    # Issue #2100: mlx-audio ApplyTimestampRules.apply crashes on
    # English-only whisper tokenizers whose timestamp_begin == 0
    # (empty text-token slice on the max reduction). Guarded monkeypatch:
    # with no timestamp token range the timestamp rules are vacuous, so
    # apply returns logits unchanged; otherwise delegate untouched.
    # Upstream: Neywa-Labs/mlx-audio#1386.
    try:
        from mlx_audio.stt.models.whisper import decoding as _whisper_decoding
    except ImportError:
        logger.debug("whisper timestamp guard skipped: mlx_audio unavailable")
        return
    current = _whisper_decoding.ApplyTimestampRules.apply
    if getattr(current, "_fusion_timestamp_guard", False):
        return
    _orig_apply = current

    def _guarded_apply(self, logits, tokens):
        try:
            if getattr(self.tokenizer, "timestamp_begin", 1) == 0:
                return logits
        except Exception as exc:
            logger.debug("whisper timestamp guard probe failed: %r", exc)
        return _orig_apply(self, logits, tokens)

    _guarded_apply._fusion_timestamp_guard = True
    _whisper_decoding.ApplyTimestampRules.apply = _guarded_apply
    logger.info("whisper timestamp guard installed (timestamp_begin == 0 tokenizers)")


class STTEngine(BaseNonStreamingEngine):
    def __init__(self, model_name: str, **kwargs):
        super().__init__()
        self._model_name = model_name
        self._model = None
        self._kwargs = kwargs

    @property
    def model_name(self) -> str:
        return self._model_name

    async def start(self) -> None:
        if self._model is not None:
            return
        logger.info(f"Starting STT engine: {self._model_name}")
        try:
            from mlx_audio.stt.utils import load_model as _load_model
        except ImportError as exc:
            raise ImportError(
                'mlx-audio required for STT. Install with: pip install "fusion-mlx[audio]"'
            ) from exc

        model_name = self._model_name

        def _repair_sync():
            resolver = get_model_path
            if resolver is None:
                try:
                    from mlx_audio.stt.utils import (
                        get_model_path as resolver,
                    )
                except ImportError:
                    logger.warning(
                        "whisper processor auto-repair skipped: mlx_audio.stt.utils unavailable"
                    )
                    return
            ensure_whisper_processor_files(model_name, resolver(model_name))

        loop_r = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(
                loop_r.run_in_executor(get_executor("audio"), _repair_sync),
                timeout=120.0,
            )
        except Exception as exc:
            logger.warning("whisper processor auto-repair skipped: %r", exc)

        def _load_sync():
            return _load_model(model_name)

        loop = asyncio.get_running_loop()
        try:
            model = await asyncio.wait_for(
                loop.run_in_executor(get_executor("audio"), _load_sync), timeout=120.0
            )
        except Exception as exc:
            raise _wrap_stt_load_error(model_name, exc) from exc

        _validate_stt_processor(model_name, model)
        self._model = model
        ensure_whisper_timestamp_guard()

    async def stop(self) -> None:
        if self._model is None:
            return
        self._model = None
        gc.collect()
        loop = asyncio.get_running_loop()
        await asyncio.wait_for(
            loop.run_in_executor(
                get_executor("audio"), lambda: (mx.synchronize(), mx.clear_cache())
            ),
            timeout=5.0,
        )

    async def transcribe(
        self, audio_path: str, language: str | None = None, **kwargs
    ) -> dict[str, Any]:
        if self._model is None:
            raise RuntimeError("Engine not started.")
        model = self._model
        t0 = time.monotonic()

        def _normalize_segment(s) -> dict:
            if isinstance(s, dict):
                return s
            import dataclasses

            if dataclasses.is_dataclass(s) and not isinstance(s, type):
                return dataclasses.asdict(s)
            if hasattr(s, "__dict__"):
                return vars(s)
            return {"text": str(s)}

        def _normalize_language(raw_lang):
            if isinstance(raw_lang, list):
                raw_lang = raw_lang[0] if raw_lang else None
            if isinstance(raw_lang, str) and raw_lang.lower() == "none":
                return None
            return raw_lang

        def _transcribe_sync():
            gen_kwargs = dict(kwargs)
            gl = _normalize_stt_generate_language(language)
            if gl is not None:
                gen_kwargs["language"] = gl
            result = model.generate(audio_path, **gen_kwargs)
            if hasattr(result, "text"):
                raw_lang = (
                    _normalize_language(getattr(result, "language", None)) or language
                )
                raw_segs = getattr(result, "segments", None)
                segments = [_normalize_segment(s) for s in raw_segs] if raw_segs else []
                return {
                    "text": result.text or "",
                    "language": raw_lang,
                    "segments": segments,
                    "duration": getattr(result, "total_time", 0.0),
                }
            return {
                "text": str(result),
                "language": language,
                "segments": [],
                "duration": 0.0,
            }

        activity_id = self._begin_activity("transcribing", detail="Transcribing")
        # #1189: audio executor heartbeat watchdog. on_hang →
        # poison_executor("audio"). Media defer reuses the llm watchdog's
        # media-job signal + budget (STT shares the Metal command queue).
        from ..engine_core import is_media_job_active, poison_executor
        from ..executor_watchdog import get_executor_watchdog

        _stt_watchdog = get_executor_watchdog(
            "audio",
            on_hang=lambda _name: poison_executor("audio"),
            defer_check=is_media_job_active,
        )
        _stt_watchdog.begin_job("stt_transcribe")
        _stt_timed_out = False
        try:
            loop = asyncio.get_running_loop()
            # #1061: configurable via FUSION_STT_TIMEOUT (seconds). Default
            # 60s. Under GPU contention (concurrent LLM prefill) the STT
            # executor blocks on the shared Metal device and can exceed the
            # old hardcoded 60s ceiling. The route layer maps TimeoutError
            # to 503 (retryable).
            try:
                timeout = float(os.environ.get("FUSION_STT_TIMEOUT", "60"))
            except ValueError:
                logger.warning(
                    "Invalid FUSION_STT_TIMEOUT=%r, falling back to 60s",
                    os.environ.get("FUSION_STT_TIMEOUT"),
                )
                timeout = 60.0
            result = await asyncio.wait_for(
                loop.run_in_executor(get_executor("audio"), _transcribe_sync),
                timeout=timeout,
            )
            return result
        except TimeoutError:
            # The worker keeps running the stuck transcription — leave the
            # watchdog job inflight so it fires on_hang → poison (#1189).
            _stt_timed_out = True
            raise
        finally:
            if not _stt_timed_out:
                _stt_watchdog.end_job()
            await self._finish_activity(activity_id)

    def get_stats(self) -> dict[str, Any]:
        return {"model_name": self._model_name, "loaded": self._model is not None}

    def __repr__(self) -> str:
        status = "running" if self._model is not None else "stopped"
        return f"<STTEngine model={self._model_name} status={status}>"


# mlx-community whisper checkpoints ship no processor files; mlx-audio
# 0.6.x hard-requires them (get_tokenizer raises without). Fetch the
# missing files from the mapped openai/whisper-* upstream (issue #668
# follow-up; upstream report: Neywa-Labs/mlx-audio#1385).
_UPSTREAM_PROCESSOR_FILES = (
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
)

_WHISPER_LEAF_RE = re.compile(
    r"^whisper-(tiny|base|small|medium|large-v3-turbo|large-v3|large)(\.en)?$"
)


def _upstream_whisper_repo(model_name: str) -> str | None:
    """Map a whisper checkpoint id to its openai/whisper-* upstream.

    Returns None for anything not confidently a known whisper size shape —
    never guess a repo id.
    """
    leaf = model_name.split("/")[-1].lower()
    while True:
        stripped = re.sub(r"-(mlx|q[0-9]+|[0-9]+bit)$", "", leaf)
        if stripped == leaf:
            break
        leaf = stripped
    m = _WHISPER_LEAF_RE.match(leaf)
    if not m:
        return None
    return "openai/whisper-{}{}".format(m.group(1), m.group(2) or "")


def ensure_whisper_processor_files(model_name: str, model_path: Any) -> None:
    """Ensure processor files exist in the local whisper checkpoint dir.

    No-op when preprocessor_config.json is already present or the model
    name is not a mappable whisper checkpoint. Hub failures are logged
    and swallowed — the existing fail-loud validator still surfaces the
    real problem when repair is impossible.
    """
    if _upstream_whisper_repo(model_name) is None:
        return
    upstream = _upstream_whisper_repo(model_name)
    fetched = []
    for filename in _UPSTREAM_PROCESSOR_FILES:
        target = Path(model_path) / filename
        if target.exists():
            continue
        try:
            hf_hub_download(
                repo_id=upstream,
                filename=filename,
                repo_type="model",
                local_dir=model_path,
            )
            fetched.append(filename)
        except Exception as exc:
            logger.warning(
                "whisper processor auto-repair could not fetch %s from %s: %s",
                filename,
                upstream,
                exc,
            )
    logger.info(
        "whisper processor auto-repair model=%s upstream=%s fetched=%d files",
        model_name,
        upstream,
        len(fetched),
    )
