# SPDX-License-Identifier: Apache-2.0
"""Unit tests for incremental ASR streaming sessions (#2177)."""

import os
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

from fusion_mlx.audio import streaming as st


def _speech_pcm(seconds: float) -> bytes:
    rng = np.random.default_rng(7)
    samples = rng.uniform(-1.0, 1.0, int(seconds * st.STREAM_SAMPLE_RATE))
    return (samples * 32767.0).astype("<i2").tobytes()


def _silence_pcm(seconds: float) -> bytes:
    return bytes(int(seconds * st.STREAM_SAMPLE_RATE) * st.STREAM_BYTES_PER_SAMPLE)


class _DecodeStub:
    def __init__(self, *texts: str):
        self._texts = list(texts)
        self.calls: list[dict] = []

    async def __call__(self, wav_path: str, **kwargs):
        assert os.path.exists(wav_path)
        with wave.open(wav_path, "rb") as w:
            frames = w.getnframes()
            assert w.getframerate() == st.STREAM_SAMPLE_RATE
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
        self.calls.append({"path": wav_path, "frames": frames})
        return {
            "text": self._texts.pop(0) if self._texts else "",
            "language": None,
            "segments": [],
            "duration": 0.0,
        }


async def test_no_partial_before_window():
    stub = _DecodeStub("hello")
    session = st.StreamingSTTSession(stub)
    session.feed(_speech_pcm(0.3))
    assert await session.maybe_partial() is None
    assert stub.calls == []


async def test_partial_after_window():
    stub = _DecodeStub("hello")
    session = st.StreamingSTTSession(stub)
    session.feed(_speech_pcm(0.7))
    partial = await session.maybe_partial()
    assert partial is not None
    assert partial.text == "hello"
    assert partial.revision == 1
    assert partial.stable_prefix == ""
    assert len(stub.calls) == 1
    assert stub.calls[0]["frames"] == int(0.7 * st.STREAM_SAMPLE_RATE)
    assert not os.path.exists(stub.calls[0]["path"])
    assert await session.maybe_partial() is None


async def test_partial_revision_and_stable_prefix():
    stub = _DecodeStub("hello", "hello world")
    session = st.StreamingSTTSession(stub)
    session.feed(_speech_pcm(0.7))
    p1 = await session.maybe_partial()
    assert (p1.text, p1.revision, p1.stable_prefix) == ("hello", 1, "")
    session.feed(_speech_pcm(0.7))
    p2 = await session.maybe_partial()
    assert (p2.text, p2.revision, p2.stable_prefix) == ("hello world", 2, "hello")


async def test_silence_emits_empty_partial_once():
    stub = _DecodeStub()
    session = st.StreamingSTTSession(stub)
    session.feed(_silence_pcm(0.7))
    partial = await session.maybe_partial()
    assert partial is not None
    assert partial.text == ""
    assert partial.revision == 1
    session.feed(_silence_pcm(0.7))
    assert await session.maybe_partial() is None
    assert stub.calls == []


async def test_silence_after_speech_skips_decode():
    stub = _DecodeStub("hi")
    session = st.StreamingSTTSession(stub)
    session.feed(_speech_pcm(0.7))
    assert (await session.maybe_partial()).text == "hi"
    session.feed(_silence_pcm(0.7))
    assert await session.maybe_partial() is None
    assert len(stub.calls) == 1


async def test_no_partial_when_text_unchanged():
    stub = _DecodeStub("hello", "hello")
    session = st.StreamingSTTSession(stub)
    session.feed(_speech_pcm(0.7))
    assert (await session.maybe_partial()).revision == 1
    session.feed(_speech_pcm(0.7))
    assert await session.maybe_partial() is None
    assert session.revision == 1


async def test_finish_decodes_full_session_including_pending():
    stub = _DecodeStub("final text")
    session = st.StreamingSTTSession(stub)
    session.feed(_speech_pcm(0.3))
    assert await session.maybe_partial() is None
    final = await session.finish()
    assert final["text"] == "final text"
    assert final["revision"] == 1
    assert len(stub.calls) == 1
    assert stub.calls[0]["frames"] == int(0.3 * st.STREAM_SAMPLE_RATE)
    assert not os.path.exists(stub.calls[0]["path"])
    with pytest.raises(RuntimeError):
        session.feed(b"\x00\x00")


async def test_finish_empty_session_skips_decode():
    stub = _DecodeStub()
    session = st.StreamingSTTSession(stub)
    final = await session.finish()
    assert final["text"] == ""
    assert stub.calls == []
    assert final["revision"] == 1


async def test_finish_after_partials_covers_full_audio():
    stub = _DecodeStub("hello", "hello world")
    session = st.StreamingSTTSession(stub)
    session.feed(_speech_pcm(0.7))
    await session.maybe_partial()
    session.feed(_speech_pcm(0.3))
    final = await session.finish()
    assert final["revision"] == 2
    assert len(stub.calls) == 2
    assert stub.calls[1]["frames"] == int(1.0 * st.STREAM_SAMPLE_RATE)


async def test_finish_normalizes_missing_fields():
    async def decode(wav_path: str):
        return {"text": "x"}

    session = st.StreamingSTTSession(decode)
    session.feed(_speech_pcm(0.1))
    final = await session.finish()
    assert final["segments"] == []
    assert final["duration"] == 0.0
    assert final["language"] is None


async def test_feed_cap_rejects_oversized_session(monkeypatch):
    monkeypatch.setenv("FUSION_ASR_STREAM_MAX_SECONDS", "0.1")
    stub = _DecodeStub()
    session = st.StreamingSTTSession(stub)
    with pytest.raises(ValueError):
        session.feed(_speech_pcm(0.2))


def _patch_route(monkeypatch, engine, api_key: str = ""):
    import fusion_mlx.api.audio_routes as ar

    class _Pool:
        async def get_engine(self, model_id):
            return engine

    monkeypatch.setattr(ar, "_get_engine_pool", lambda: _Pool())
    monkeypatch.setattr(ar, "_get_settings_manager", lambda: None)
    monkeypatch.setattr(ar, "_ensure_audio_executor_healthy", lambda: None)
    monkeypatch.setattr(
        "fusion_mlx.config.get_config", lambda: SimpleNamespace(api_key=api_key)
    )
    return ar


def _stt_app(monkeypatch, engine, api_key: str = ""):
    ar = _patch_route(monkeypatch, engine, api_key)
    app = FastAPI()
    app.include_router(ar.router)
    return app


def test_ws_stream_asr_happy_path(monkeypatch):
    from fusion_mlx.engines.stt import STTEngine

    engine = STTEngine("fake/stt")

    async def fake_transcribe(path, **kwargs):
        return {"text": "hello", "language": None, "segments": [], "duration": 1.0}

    engine.transcribe = fake_transcribe
    app = _stt_app(monkeypatch, engine)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/audio/stream/asr") as ws:
            ready = ws.receive_json()
            assert ready == {
                "type": "ready",
                "model": "mlx-community/whisper-large-v3-mlx",
            }
            ws.send_bytes(_speech_pcm(0.7))
            partial = ws.receive_json()
            assert partial["type"] == "asr.partial"
            assert partial["text"] == "hello"
            assert partial["revision"] == 1
            assert partial["stable_prefix"] == ""
            ws.send_text('{"type": "end"}')
            final = ws.receive_json()
            assert final["type"] == "asr.final"
            assert final["text"] == "hello"
            assert final["revision"] == 2


def test_ws_stream_asr_rejects_bad_token(monkeypatch):
    from fusion_mlx.engines.stt import STTEngine

    engine = STTEngine("fake/stt")
    app = _stt_app(monkeypatch, engine, api_key="sk-secret")
    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/v1/audio/stream/asr?token=wrong"):
                pass


def test_ws_stream_asr_rejects_non_stt_engine(monkeypatch):
    class _NotSTT:
        pass

    app = _stt_app(monkeypatch, _NotSTT())
    with TestClient(app) as client:
        with client.websocket_connect("/v1/audio/stream/asr") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert "not a speech-to-text model" in msg["error"]
