# SPDX-License-Identifier: Apache-2.0
"""Incremental ASR streaming sessions for fusion-mlx (issue #2177).

A StreamingSTTSession accepts 16 kHz mono s16le PCM frames from a duplex
voice client and decodes rolling ~640 ms windows into prefix-consistent
partials (asr.partial) plus a batch-parity final (asr.final).

VAD interaction (#2177): the whole-file VAD pre-trim in
fusion_mlx.audio.stt (_maybe_vad_trim) assumes a complete recording and is
NOT applied per window. Streaming instead uses a per-window RMS silence gate
that reuses the same _VAD_NO_SPEECH_RMS_FLOOR threshold: a silent window
never reaches the model (whisper emits phantom text on non-speech) and
produces an empty partial at most once per silence stretch. The final result
always decodes the full session audio through the engines-layer batch path
(STTEngine.transcribe), so batch accuracy is preserved unchanged.
"""

import logging
import os
import tempfile
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np

from .stt import _VAD_NO_SPEECH_RMS_FLOOR, _rms_above_floor

logger = logging.getLogger(__name__)

# fusion-speech hard contract (issue #2177): 16 kHz mono s16le PCM.
STREAM_SAMPLE_RATE = 16_000
STREAM_BYTES_PER_SAMPLE = 2

# Rolling decode window: a partial is considered once this much NEW audio
# has accumulated since the last decode.
PARTIAL_WINDOW_SECONDS = 0.64
PARTIAL_WINDOW_BYTES = (
    int(PARTIAL_WINDOW_SECONDS * STREAM_SAMPLE_RATE) * STREAM_BYTES_PER_SAMPLE
)

# Cumulative decode context cap: partials decode at most this much trailing
# audio. Keeps per-window decode latency bounded on long sessions; the final
# decode still covers the whole session buffer.
MAX_PARTIAL_CONTEXT_SECONDS = 30.0
_MAX_PARTIAL_CONTEXT_SAMPLES = int(MAX_PARTIAL_CONTEXT_SECONDS * STREAM_SAMPLE_RATE)

_DEFAULT_MAX_SESSION_SECONDS = 300.0


@dataclass
class STTPartial:
    text: str
    revision: int
    stable_prefix: str


def _pcm_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def _write_temp_wav(samples: np.ndarray) -> str:
    fd, path = tempfile.mkstemp(prefix="asr-stream-", suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as f:
            with wave.open(f, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(STREAM_SAMPLE_RATE)
                frames = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
                w.writeframes(frames.tobytes())
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return path


def _max_session_bytes() -> int:
    raw = os.environ.get("FUSION_ASR_STREAM_MAX_SECONDS", "")
    seconds = _DEFAULT_MAX_SESSION_SECONDS
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            logger.warning(
                "Invalid FUSION_ASR_STREAM_MAX_SECONDS=%r, using %ss",
                raw,
                _DEFAULT_MAX_SESSION_SECONDS,
            )
        else:
            if parsed > 0:
                seconds = parsed
    return int(seconds * STREAM_SAMPLE_RATE) * STREAM_BYTES_PER_SAMPLE


class StreamingSTTSession:
    def __init__(self, decode, language: str | None = None):
        # decode: async callable (wav_path: str) -> dict with a "text" key.
        # Wired to the engines-layer STTEngine.transcribe by the route layer
        # so partials and the final share the batch decode path (#2177).
        self._decode = decode
        self._language = language
        self._all_pcm = bytearray()
        self._pending = bytearray()
        self._context = np.zeros(0, dtype=np.float32)
        self._revision = 0
        self._last_text = ""
        self._silence_emitted = False
        self._finished = False
        logger.info("streaming ASR session opened language=%r", language)

    @property
    def revision(self) -> int:
        return self._revision

    def feed(self, pcm: bytes) -> None:
        if self._finished:
            raise RuntimeError("streaming ASR session already finished")
        if not pcm:
            return
        cap = _max_session_bytes()
        if len(self._all_pcm) + len(pcm) > cap:
            logger.warning(
                "streaming ASR session exceeded FUSION_ASR_STREAM_MAX_SECONDS "
                "budget (%d > %d bytes); rejecting further audio",
                len(self._all_pcm) + len(pcm),
                cap,
            )
            raise ValueError(
                "streaming ASR session audio exceeds the configured maximum; "
                "send an end frame and open a new session"
            )
        self._all_pcm.extend(pcm)
        self._pending.extend(pcm)

    async def maybe_partial(self) -> STTPartial | None:
        if self._finished or len(self._pending) < PARTIAL_WINDOW_BYTES:
            return None
        chunk = _pcm_to_float(bytes(self._pending))
        self._pending.clear()
        self._context = np.concatenate((self._context, chunk))
        if self._context.shape[-1] > _MAX_PARTIAL_CONTEXT_SAMPLES:
            self._context = self._context[-_MAX_PARTIAL_CONTEXT_SAMPLES:]

        if not _rms_above_floor(chunk, _VAD_NO_SPEECH_RMS_FLOOR):
            # #2177: silent window — skip decode entirely (whisper emits
            # phantom text on non-speech). One empty partial per silence
            # stretch documents the no-speech behavior; continued silence
            # emits nothing.
            if self._last_text or self._silence_emitted:
                return None
            self._revision += 1
            self._silence_emitted = True
            logger.info(
                "streaming ASR window silent; emitting empty partial rev=%d",
                self._revision,
            )
            return STTPartial(text="", revision=self._revision, stable_prefix="")

        self._silence_emitted = False
        text = await self._decode_context()
        if text == self._last_text:
            return None
        self._revision += 1
        prev = self._last_text
        self._last_text = text
        stable = os.path.commonprefix([text, prev]) if prev else ""
        logger.debug("streaming ASR partial rev=%d chars=%d", self._revision, len(text))
        return STTPartial(text=text, revision=self._revision, stable_prefix=stable)

    async def _decode_context(self) -> str:
        wav_path = _write_temp_wav(self._context)
        try:
            result = await self._decode(wav_path)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
        return self._result_text(result)

    async def finish(self) -> dict:
        if self._finished:
            raise RuntimeError("streaming ASR session already finished")
        self._finished = True
        self._revision += 1
        revision = self._revision
        if not self._all_pcm:
            logger.info("streaming ASR session finished with no audio")
            return {
                "text": "",
                "language": self._language,
                "segments": [],
                "duration": 0.0,
                "revision": revision,
            }
        # Full-session decode via the batch path: identical model + kwargs as
        # POST /v1/audio/transcriptions, so final accuracy matches batch.
        wav_path = _write_temp_wav(_pcm_to_float(bytes(self._all_pcm)))
        try:
            result = await self._decode(wav_path)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
        final = self._normalize_result(result)
        final["revision"] = revision
        logger.info(
            "streaming ASR session finished rev=%d chars=%d",
            revision,
            len(final.get("text", "")),
        )
        return final

    def _normalize_result(self, result: Any) -> dict:
        if isinstance(result, dict):
            base = dict(result)
        else:
            base = {"text": self._result_text(result)}
        base["text"] = str(base.get("text") or "")
        if base.get("language") is None:
            base["language"] = self._language
        if base.get("segments") is None:
            base["segments"] = []
        base.setdefault("duration", 0.0)
        return base

    @staticmethod
    def _result_text(result: Any) -> str:
        if isinstance(result, dict):
            text = result.get("text") or ""
        elif result is not None and hasattr(result, "text"):
            text = result.text or ""
        else:
            text = str(result or "")
        return str(text).strip()
