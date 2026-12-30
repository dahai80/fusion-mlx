# SPDX-License-Identifier: Apache-2.0
"""F-K-* regression tests — Karim's audio routes bundle (0.8.5 dogfood).

Original findings from Karim's r1/r2 probe runs:

* **F-K-WHISPER-500** — ``/v1/audio/transcriptions`` with
  ``model=whisper-large-v3`` 500'd because the mlx-community Whisper
  repos ship only ``weights.npz``/``config.json`` — no processor files
  — so ``mlx_audio.stt.models.whisper.Model.post_load_hook`` silently
  set ``_processor=None`` and the first transcribe raised
  ``ValueError: Processor not found``. The integration-layer fix loads
  the WhisperProcessor from the OpenAI counterpart repo.

* F-K-KOKORO-MISAKI / F-K-TRANSLATIONS-MISSING (#2179 retirement):
  the route-level Kokoro/misaki 503 gate and the /v1/audio/translations
  route no longer exist in this lineage — translations was never
  ported to the MLX stack, and Kokoro's misaki dependency is gated at
  the probe layer (``fusion_mlx.audio.probe.require_kokoro_runtime``,
  covered by test_audio_probe / test_audio_r7_c / test_audio_r8_a).
  The route-level tests pinning those dead contracts were deleted with
  them; the Whisper finding is now pinned at the engine layer (where
  the actionable hint lives) plus route level (pool contract).

* **F-K-CAPABILITIES-OMIT-AUDIO** — the per-lane probe only checked
  that ``mlx_audio`` imports; a torn backend (Whisper without
  processor, Kokoro without misaki) still mounted the route then 5xx'd
  on first use. The fix adds an opt-in deep probe that runs a dry-run
  inference per lane and surfaces the verdict.

Tests stub mlx_audio at the integration layer so they don't need real
weights and run fast in CI.
"""

from __future__ import annotations

import io
import struct
import sys
import types
import wave

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

# ---------------------------------------------------------------------------
# Test fixtures: synthetic WAV + mlx_audio stub
# ---------------------------------------------------------------------------


def _make_tone_wav(duration_s: float = 0.25, freq_hz: float = 440.0) -> bytes:
    """Return a tiny mono 16-kHz WAV — small enough to keep test
    fixtures in-memory without disk I/O."""
    sample_rate = 16000
    n_samples = int(sample_rate * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        import math

        for i in range(n_samples):
            sample = int(8000 * math.sin(2 * math.pi * freq_hz * i / sample_rate))
            w.writeframes(struct.pack("<h", sample))
    return buf.getvalue()


def _install_fake_mlx_audio(monkeypatch):
    """Install a fake ``mlx_audio`` package + sub-modules in
    ``sys.modules`` so the shallow probe's ``find_spec("mlx_audio")``
    succeeds without crashing on a missing ``__spec__``. Used by tests
    that need the shallow lane probe to pass while exercising deeper
    behaviour."""
    import importlib.machinery

    fake_mlx_audio = types.ModuleType("mlx_audio")
    fake_mlx_audio.__path__ = []
    fake_mlx_audio.__spec__ = importlib.machinery.ModuleSpec(
        "mlx_audio", loader=None, is_package=True
    )
    fake_stt = types.ModuleType("mlx_audio.stt")
    fake_stt.__path__ = []
    fake_stt.__spec__ = importlib.machinery.ModuleSpec(
        "mlx_audio.stt", loader=None, is_package=True
    )
    fake_stt_utils = types.ModuleType("mlx_audio.stt.utils")
    fake_stt_utils.__spec__ = importlib.machinery.ModuleSpec(
        "mlx_audio.stt.utils", loader=None
    )
    fake_stt_utils.load_model = lambda *_args, **_kw: None
    fake_tts = types.ModuleType("mlx_audio.tts")
    fake_tts.__path__ = []
    fake_tts.__spec__ = importlib.machinery.ModuleSpec(
        "mlx_audio.tts", loader=None, is_package=True
    )
    fake_tts_generate = types.ModuleType("mlx_audio.tts.generate")
    fake_tts_generate.__spec__ = importlib.machinery.ModuleSpec(
        "mlx_audio.tts.generate", loader=None
    )
    fake_tts_generate.load_model = lambda *_args, **_kw: None
    monkeypatch.setitem(sys.modules, "mlx_audio", fake_mlx_audio)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", fake_stt)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", fake_stt_utils)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts", fake_tts)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.generate", fake_tts_generate)


@pytest.fixture
def _reset_audio_probe():
    """Clear cached probe verdicts + recorded lane statuses between tests."""
    from fusion_mlx.audio import probe

    probe._reset_probe_cache()
    yield
    probe._reset_probe_cache()


def _mount_audio_app() -> tuple[TestClient, callable]:
    """Mount the audio router on a bare FastAPI app, bypassing auth."""
    from fusion_mlx.config import get_config
    from fusion_mlx.routes_internal import audio as audio_route

    app = FastAPI()
    app.include_router(audio_route.router)
    cfg = get_config()
    saved = cfg.api_key
    cfg.api_key = None

    def _restore():
        cfg.api_key = saved

    return TestClient(app), _restore


class _FakeWhisperResult:
    text = "hello world"
    language = "en"
    segments = None


class _FakeWhisperModel:
    """Mimics the surface the legacy ``fusion_mlx.audio.stt.STTEngine``
    touches.

    Pre-fix the real mlx_audio Whisper model had ``_processor=None`` at
    load time (because mlx-community repos lack processor files), so
    ``generate`` raised ``ValueError: Processor not found``. The fake
    mirrors that broken state until the integration layer attaches a
    real processor (the F-K-WHISPER-500 fix) — then ``generate``
    succeeds. This lets us validate the patch helper without needing
    real weights or a network round-trip to HuggingFace.
    """

    def __init__(self):
        self._processor = None  # The bug: processor wasn't attached.

    def generate(self, audio_path, **kwargs):
        if self._processor is None:
            raise ValueError(
                "Processor not found. Make sure the model was loaded "
                "with a HuggingFace processor."
            )
        return _FakeWhisperResult()


class _FakeParakeetResult:
    text = ""
    language = None
    segments = None


class _FakeParakeetModel:
    def generate(self, audio_path, **kwargs):
        return _FakeParakeetResult()


# ---------------------------------------------------------------------------
# F-K-WHISPER-500 — integration-layer processor patch
# ---------------------------------------------------------------------------


class TestWhisperProcessorPatch:
    """The STT engine attaches a WhisperProcessor from the OpenAI repo
    when mlx_audio's own post_load_hook left ``_processor=None``."""

    def test_processor_patched_when_post_load_hook_failed(
        self, monkeypatch, _reset_audio_probe
    ):
        """Simulate the F-K-WHISPER-500 shape: ``load_model`` returns
        a Whisper model with ``_processor=None``. After ``STTEngine.load``
        the processor should be attached (via the OpenAI counterpart
        repo) and ``generate`` should succeed.
        """
        from fusion_mlx.audio import stt as stt_mod

        fake_model = _FakeWhisperModel()
        sentinel_processor = object()

        def _fake_load_model(model_path, **kwargs):
            return fake_model

        # Stub the transformers WhisperProcessor.from_pretrained so the
        # test doesn't reach the network. We treat the returned
        # sentinel as opaque — only the *attachment* is under test.
        class _FakeProcessor:
            @staticmethod
            def from_pretrained(name):
                # Verify the integration layer requested the OpenAI repo,
                # not the broken mlx-community one. This is the
                # behavioral pin.
                assert name.startswith(
                    "openai/whisper"
                ), f"Expected OpenAI counterpart, got {name!r}"
                return sentinel_processor

        # Inject our fakes into the stt module's lazy-import sites.
        fake_mlx_audio_stt_utils = types.SimpleNamespace(load_model=_fake_load_model)
        monkeypatch.setitem(
            sys.modules, "mlx_audio.stt.utils", fake_mlx_audio_stt_utils
        )
        fake_transformers = types.SimpleNamespace(WhisperProcessor=_FakeProcessor)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        engine = stt_mod.STTEngine("mlx-community/whisper-large-v3-mlx")
        engine.load()

        assert engine._loaded is True
        assert fake_model._processor is sentinel_processor, (
            "F-K-WHISPER-500: STTEngine.load must attach a WhisperProcessor "
            "from the OpenAI repo when mlx_audio's post_load_hook left "
            "_processor=None. Pre-fix, _processor stayed None and "
            "transcribe() 500'd with `Processor not found`."
        )

        # Now transcribe should NOT raise.
        result = engine.transcribe("ignored-path.wav")
        assert result.text == "hello world"

    def test_processor_not_overwritten_when_already_present(
        self, monkeypatch, _reset_audio_probe
    ):
        """If mlx_audio's post_load_hook DID attach a processor (e.g.
        a future mlx-community upload ships processor files), the
        patch helper must be a no-op — overwriting would be incorrect."""
        from fusion_mlx.audio import stt as stt_mod

        existing_processor = object()
        fake_model = _FakeWhisperModel()
        fake_model._processor = existing_processor  # post_load_hook succeeded.

        def _fake_load_model(model_path, **kwargs):
            return fake_model

        class _FakeProcessor:
            calls = 0

            @staticmethod
            def from_pretrained(name):
                _FakeProcessor.calls += 1
                return object()

        fake_mlx_audio_stt_utils = types.SimpleNamespace(load_model=_fake_load_model)
        monkeypatch.setitem(
            sys.modules, "mlx_audio.stt.utils", fake_mlx_audio_stt_utils
        )
        fake_transformers = types.SimpleNamespace(WhisperProcessor=_FakeProcessor)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        engine = stt_mod.STTEngine("mlx-community/whisper-large-v3-mlx")
        engine.load()

        assert fake_model._processor is existing_processor, (
            "Patch helper must not overwrite a processor that mlx_audio "
            "already attached — that would mask a future fix upstream."
        )
        assert _FakeProcessor.calls == 0, (
            "Patch helper must not call WhisperProcessor.from_pretrained "
            "when a processor is already present."
        )

    def test_parakeet_skipped_by_patch(self, monkeypatch, _reset_audio_probe):
        """Parakeet engines don't use ``_processor`` — the patch helper
        must skip them (no spurious network fetch)."""
        from fusion_mlx.audio import stt as stt_mod

        fake_model = _FakeParakeetModel()

        def _fake_load_model(model_path, **kwargs):
            return fake_model

        class _FakeProcessor:
            calls = 0

            @staticmethod
            def from_pretrained(name):
                _FakeProcessor.calls += 1
                return object()

        fake_mlx_audio_stt_utils = types.SimpleNamespace(load_model=_fake_load_model)
        monkeypatch.setitem(
            sys.modules, "mlx_audio.stt.utils", fake_mlx_audio_stt_utils
        )
        fake_transformers = types.SimpleNamespace(WhisperProcessor=_FakeProcessor)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        engine = stt_mod.STTEngine("mlx-community/parakeet-tdt-0.6b-v2")
        engine.load()

        assert (
            _FakeProcessor.calls == 0
        ), "Parakeet path must not invoke the Whisper processor patch."


# ---------------------------------------------------------------------------
# F-K-WHISPER-500 (#2179 rewrite) — engine-layer processor hint contract
# ---------------------------------------------------------------------------


class TestSTTProcessorHint:
    # The actionable missing-processor hint lives in the ENGINE layer
    # (fusion_mlx.engines.stt), not the route: the route maps engine
    # failures to a generic 500 while the wrapped RuntimeError carries
    # the hint that lands in the server log. The old route-level 503
    # backend_unavailable envelope was removed with the task-#292
    # predicate gate; these tests pin the contract that replaced it.

    def test_missing_processor_hint_mentions_preprocessor_config(self):
        from fusion_mlx.engines.stt import _missing_processor_hint

        hint = _missing_processor_hint("mlx-community/whisper-large-v3-mlx")
        assert "preprocessor_config.json" in hint
        assert "whisper-large-v3-mlx" in hint

    def test_wrap_stt_load_error_wraps_processor_errors(self):
        from fusion_mlx.engines.stt import _wrap_stt_load_error

        wrapped = _wrap_stt_load_error(
            "mlx-community/whisper-large-v3-mlx",
            ValueError("Processor not found: missing preprocessor_config.json"),
        )
        assert isinstance(wrapped, RuntimeError)
        assert "preprocessor_config.json" in str(wrapped)

    def test_wrap_stt_load_error_passes_unrelated_errors_through(self):
        from fusion_mlx.engines.stt import _wrap_stt_load_error

        original = ValueError("totally unrelated")
        assert _wrap_stt_load_error("m", original) is original

    def test_validate_stt_processor_raises_for_broken_whisper(self):
        from fusion_mlx.engines.stt import _validate_stt_processor

        class _BrokenWhisper:
            _processor = None

        # The gate keys on type(model).__module__ containing "whisper".
        _BrokenWhisper.__module__ = "mlx_audio.stt.models.whisper"
        with pytest.raises(RuntimeError) as exc:
            _validate_stt_processor(
                "mlx-community/whisper-large-v3-mlx", _BrokenWhisper()
            )
        assert "preprocessor_config.json" in str(exc.value)

    def test_validate_stt_processor_skips_non_whisper(self):
        from fusion_mlx.engines.stt import _validate_stt_processor

        class _OtherModel:
            _processor = None

        _OtherModel.__module__ = "mlx_audio.stt.models.parakeet"
        # Must not raise for a non-Whisper model class.
        _validate_stt_processor("mlx-community/parakeet-tdt-0.6b-v2", _OtherModel())


# ---------------------------------------------------------------------------
# #2179 rewrite — transcriptions route against the engine-pool contract
# ---------------------------------------------------------------------------


class _StubPool:
    def __init__(self, engine=None, exc=None):
        self.engine = engine
        self.exc = exc

    async def get_engine(self, model_id):
        if self.exc is not None:
            raise self.exc
        return self.engine


def _patch_pool(monkeypatch, pool):
    from fusion_mlx.api import audio_routes as ar

    # The handler resolves the pool through this accessor (see the
    # comment above it: "patched in tests via
    # fusion_mlx.api.audio_routes._get_engine_pool").
    monkeypatch.setattr(ar, "_get_engine_pool", lambda: pool)


def _fake_stt_engine(monkeypatch, result):
    from fusion_mlx.engines.stt import STTEngine

    # The route does isinstance(engine, STTEngine) against the engines
    # module, so the fake must be a real engine instance with only the
    # transcribe coroutine swapped out.
    engine = STTEngine("fake/stt")

    async def _transcribe(path, **kwargs):
        return dict(result)

    monkeypatch.setattr(engine, "transcribe", _transcribe)
    return engine


def _post_transcription(client, model="whisper"):
    return client.post(
        "/v1/audio/transcriptions",
        data={"model": model},
        files={"file": ("tone.wav", _make_tone_wav(), "audio/wav")},
    )


class TestTranscriptionsRouteEndToEnd:
    # Route-level contract against a stubbed engine pool: the handler
    # resolves the alias offline ("whisper" -> registry HF id), pulls
    # the engine from the pool, and maps pool/engine failures to
    # 503/404/500/400. No real weights, no network.

    def test_transcriptions_returns_200_with_text(self, monkeypatch):
        engine = _fake_stt_engine(
            monkeypatch,
            {
                "text": "hello world",
                "language": "en",
                "duration": 0.25,
                "segments": None,
            },
        )
        _patch_pool(monkeypatch, _StubPool(engine=engine))

        client, restore = _mount_audio_app()
        try:
            r = _post_transcription(client)
        finally:
            restore()

        assert r.status_code == 200, r.text
        body = r.json()
        assert body["text"] == "hello world"
        assert body["language"] == "en"
        assert body["duration"] == 0.25

    def test_pool_not_initialized_returns_503(self, monkeypatch):
        from fusion_mlx.api import audio_routes as ar

        # Force the module-level pool back to None so _get_engine_pool
        # takes its "Server not initialized" branch.
        monkeypatch.setattr(ar, "_pool", None)

        client, restore = _mount_audio_app()
        try:
            r = _post_transcription(client)
        finally:
            restore()

        assert r.status_code == 503, r.text
        assert r.json()["detail"] == "Server not initialized"

    def test_unknown_model_returns_404(self, monkeypatch):
        from fusion_mlx.exceptions import ModelNotFoundError

        _patch_pool(
            monkeypatch,
            _StubPool(exc=ModelNotFoundError("fake/model", ["m1", "m2"])),
        )

        client, restore = _mount_audio_app()
        try:
            r = _post_transcription(client, model="no-such-model")
        finally:
            restore()

        assert r.status_code == 404, r.text
        assert "not found" in r.json()["detail"].lower()

    def test_engine_load_failure_returns_500(self, monkeypatch):
        _patch_pool(monkeypatch, _StubPool(exc=RuntimeError("weights corrupt")))

        client, restore = _mount_audio_app()
        try:
            r = _post_transcription(client)
        finally:
            restore()

        assert r.status_code == 500, r.text
        assert r.json()["detail"] == "Internal server error"

    def test_non_stt_engine_returns_400(self, monkeypatch):
        # A TTS engine fetched from the pool for a transcription
        # request must 400 with an explicit reason, not 500.
        _patch_pool(monkeypatch, _StubPool(engine=object()))

        client, restore = _mount_audio_app()
        try:
            r = _post_transcription(client, model="kokoro")
        finally:
            restore()

        assert r.status_code == 400, r.text
        assert "not a speech-to-text model" in r.json()["detail"]


# ---------------------------------------------------------------------------
# Codex r6 BLOCKING — _ensure_whisper_processor must NOT touch non-Whisper engines
# ---------------------------------------------------------------------------


class TestWhisperProcessorPatchIsWhisperOnly:
    """Codex r6 BLOCKING: the patch helper previously ran for any
    non-Parakeet engine, which would attach a WhisperProcessor to
    Voxtral / future STT backends whose model object happens to expose
    a None-valued ``_processor`` attribute.

    The gate must now be POSITIVE: ``_is_whisper`` true. Anything else
    — including a hypothetical non-Parakeet, non-Whisper engine — must
    leave the model untouched.
    """

    def test_non_whisper_engine_does_not_get_processor_attached(
        self, monkeypatch, _reset_audio_probe
    ):
        """Simulate a future STT engine (``voxtral``) whose model
        object exposes ``_processor=None``. The patch helper must skip
        it entirely so the upstream engine's own error path fires
        without rapid-mlx stapling a Whisper processor on top.
        """
        from fusion_mlx.audio import stt as stt_mod

        class _FakeVoxtralModel:
            def __init__(self):
                # This is the trap from codex r6: a non-Whisper engine
                # could expose _processor=None and the old gate would
                # have wrongly attached a WhisperProcessor.
                self._processor = None

        fake_model = _FakeVoxtralModel()

        def _fake_load_model(model_path, **kwargs):
            return fake_model

        class _FakeProcessor:
            calls = 0

            @staticmethod
            def from_pretrained(name):
                _FakeProcessor.calls += 1
                return object()

        fake_mlx_audio_stt_utils = types.SimpleNamespace(load_model=_fake_load_model)
        monkeypatch.setitem(
            sys.modules, "mlx_audio.stt.utils", fake_mlx_audio_stt_utils
        )
        fake_transformers = types.SimpleNamespace(WhisperProcessor=_FakeProcessor)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        # Use a clearly-non-Whisper, non-Parakeet model id so the
        # positive Whisper gate is what skips the patch.
        engine = stt_mod.STTEngine("mlx-community/voxtral-mini-3b-mlx")
        assert engine._is_whisper is False
        assert engine._is_parakeet is False
        engine.load()

        assert _FakeProcessor.calls == 0, (
            "Codex r6 BLOCKING: _ensure_whisper_processor must NOT run "
            "for non-Whisper engines. The positive ``_is_whisper`` gate "
            "is the load-time guard that prevents accidental processor "
            "attachment to Voxtral / future STT backends."
        )
        # And the fake model's _processor stays None — rapid-mlx did
        # not mutate a non-Whisper engine.
        assert (
            fake_model._processor is None
        ), "Patch must not have attached a processor to a non-Whisper engine."


# ---------------------------------------------------------------------------
# F-K-CAPABILITIES-OMIT-AUDIO — deep probe surfaces degraded backends
# ---------------------------------------------------------------------------


class TestDeepProbeSurfacesDegradedLane:
    """The deep probe runs a dry-run inference per lane and records
    ``degraded`` when the dry-run raises, so a torn backend (Whisper
    without processor) is caught before the first real request 500s.
    """

    def test_dry_run_failure_marks_lane_degraded(self, monkeypatch, _reset_audio_probe):
        from fusion_mlx.audio import probe
        from fusion_mlx.audio import stt as stt_mod

        # Stub STTEngine to raise inside transcribe (mimics
        # F-K-WHISPER-500 — model loads, generate raises).
        class _BrokenEngine:
            def __init__(self, model_name):
                self.model_name = model_name

            def load(self):
                pass

            def transcribe(self, *args, **kwargs):
                raise RuntimeError("simulated processor-missing failure")

        monkeypatch.setattr(stt_mod, "STTEngine", _BrokenEngine)

        # Pretend mlx_audio is available so the shallow probe passes.
        # Use real ``ModuleType`` instances so ``find_spec`` doesn't
        # raise on a missing ``__spec__``.
        _install_fake_mlx_audio(monkeypatch)

        status = probe.deep_probe_audio_lane("stt")
        assert status["status"] == "degraded", status
        assert "simulated processor-missing failure" in (status["reason"] or ""), status

    def test_dry_run_success_marks_lane_ok(self, monkeypatch, _reset_audio_probe):
        from fusion_mlx.audio import probe
        from fusion_mlx.audio import stt as stt_mod

        class _OKEngine:
            def __init__(self, model_name):
                self.model_name = model_name

            def load(self):
                pass

            def transcribe(self, *args, **kwargs):
                return types.SimpleNamespace(
                    text="", language=None, duration=None, segments=None
                )

        monkeypatch.setattr(stt_mod, "STTEngine", _OKEngine)

        _install_fake_mlx_audio(monkeypatch)

        status = probe.deep_probe_audio_lane("stt")
        assert status["status"] == "ok", status
        assert status["reason"] is None

    def test_stt_dry_run_defaults_to_whisper_not_parakeet(
        self, monkeypatch, _reset_audio_probe
    ):
        """Codex r2 BLOCKING #1+#2: the STT dry-run must default to
        the Whisper engine, not Parakeet — the WHOLE POINT of
        F-K-CAPABILITIES-OMIT-AUDIO is to catch the Whisper-specific
        processor wiring failure. Parakeet bypasses the broken code
        path (its tokenizer is bundled), so probing it would always
        report ``ok`` even when ``whisper-large-v3`` requests are
        silently 500'ing.
        """
        from fusion_mlx.audio import probe
        from fusion_mlx.audio import stt as stt_mod
        from fusion_mlx.audio.stt import DEFAULT_WHISPER_MODEL

        observed: list[str] = []

        class _RecordingEngine:
            def __init__(self, model_name):
                observed.append(model_name)
                self.model_name = model_name

            def load(self):
                pass

            def transcribe(self, *args, **kwargs):
                return types.SimpleNamespace(
                    text="", language=None, duration=None, segments=None
                )

        monkeypatch.setattr(stt_mod, "STTEngine", _RecordingEngine)
        _install_fake_mlx_audio(monkeypatch)

        probe.deep_probe_audio_lane("stt")

        assert observed, "STT dry-run should have instantiated an engine"
        assert observed[0] == DEFAULT_WHISPER_MODEL, (
            f"F-K-CAPABILITIES-OMIT-AUDIO regression: STT dry-run probed "
            f"{observed[0]!r} but must default to {DEFAULT_WHISPER_MODEL!r} "
            "so the Whisper-specific processor failure is caught at boot. "
            "Codex r2 BLOCKING #1+#2."
        )

    def test_missing_mlx_audio_marks_lane_missing(
        self, monkeypatch, _reset_audio_probe
    ):
        """Codex r2 NIT #3: when ``mlx_audio`` isn't installed,
        ``deep_probe_audio_lane`` must record ``missing`` status."""
        import importlib.util

        from fusion_mlx.audio import probe

        real_find_spec = importlib.util.find_spec

        def _fake_find_spec(name, *args, **kwargs):
            if name == "mlx_audio":
                return None
            return real_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)

        # Drop any already-imported mlx_audio so the shallow probe
        # genuinely sees a missing extra.
        for name in list(sys.modules):
            if name == "mlx_audio" or name.startswith("mlx_audio."):
                monkeypatch.delitem(sys.modules, name, raising=False)

        status = probe.deep_probe_audio_lane("stt")
        assert status["status"] == "missing", status
        assert "not installed" in (status["reason"] or "").lower(), status


# ---------------------------------------------------------------------------
# Route registration: middleware guards the translations path too
# ---------------------------------------------------------------------------


class TestSTTEngineSignatureAcceptsTask:
    """Pin that ``STTEngine.transcribe`` accepts a ``task`` kwarg so
    the route's ``_run_stt_request(..., task=task)`` call cannot
    regress to ``TypeError: unexpected keyword argument 'task'``.

    Codex r3 BLOCKING #1 noted that route tests using a fake engine
    with ``**kwargs`` wouldn't catch a real-engine signature mismatch.
    This test uses the REAL ``STTEngine`` (not a fake) and inspects
    the signature directly.
    """

    def test_transcribe_signature_has_task_kwarg(self):
        import inspect

        from fusion_mlx.audio.stt import STTEngine

        sig = inspect.signature(STTEngine.transcribe)
        assert "task" in sig.parameters, (
            "STTEngine.transcribe must accept a `task` kwarg — the "
            "transcriptions/translations route shares the helper and "
            "passes task='translate' for translations. Without the "
            "kwarg, real requests fail with TypeError."
        )
        # Default must be ``transcribe`` so existing callers don't break.
        assert sig.parameters["task"].default == "transcribe", (
            "STTEngine.transcribe default for `task` must be 'transcribe' "
            "so calling without the kwarg preserves the original behaviour."
        )

    def test_transcribe_forwards_task_to_model_generate(self, monkeypatch):
        """When task='translate' is passed through, the underlying
        ``model.generate`` call must receive ``task='translate'`` so
        Whisper actually emits English output. Pins the integration
        between STTEngine and the broken-model fake without going
        through the route."""
        from fusion_mlx.audio import stt as stt_mod

        observed: dict = {}

        class _CapturingModel:
            _processor = object()  # non-None so we skip the F-K-WHISPER-500 patch path

            def generate(self, audio_path, **kwargs):
                observed.update(kwargs)
                return types.SimpleNamespace(
                    text="bonjour", segments=None, language="fr"
                )

        def _fake_load_model(model_path, **kwargs):
            return _CapturingModel()

        fake_mlx_audio_stt_utils = types.SimpleNamespace(load_model=_fake_load_model)
        monkeypatch.setitem(
            sys.modules, "mlx_audio.stt.utils", fake_mlx_audio_stt_utils
        )

        engine = stt_mod.STTEngine("mlx-community/whisper-large-v3-mlx")
        result = engine.transcribe("ignored.wav", task="translate")

        assert observed.get("task") == "translate", (
            f"STTEngine.transcribe(task='translate') must forward "
            f"task='translate' to model.generate. Captured kwargs: {observed}"
        )
        assert result.text == "bonjour"


class TestAudioUploadLimit:
    # #2179 rewrite: the audio upload cap lives in _read_upload (413 on
    # overrun), not a middleware class — the AudioBodyLimitMiddleware
    # the old test pinned was never in this lineage. Pin the cap
    # directly against the module constant so a regression that drops
    # the check resurfaces here.

    async def test_read_upload_under_limit(self):
        from fusion_mlx.api import audio_routes as ar

        upload = UploadFile(io.BytesIO(b"abc"))
        assert await ar._read_upload(upload) == b"abc"

    async def test_read_upload_413_over_limit(self, monkeypatch):
        from fastapi import HTTPException

        from fusion_mlx.api import audio_routes as ar

        monkeypatch.setattr(ar, "MAX_AUDIO_UPLOAD_BYTES", 16)
        upload = UploadFile(io.BytesIO(b"x" * 64))
        with pytest.raises(HTTPException) as exc:
            await ar._read_upload(upload)
        assert exc.value.status_code == 413
        assert "maximum allowed size" in exc.value.detail
