# SPDX-License-Identifier: Apache-2.0
"""Audio probe invariants (originally F-D05 regression tests).

History: F-D05 unified the three audio endpoints behind a shared
``require_mlx_audio`` request-time gate so a broken ``mlx_audio``
runtime produced one consistent 503 envelope. That contract was
retired in issue #2179: the routes no longer consult the probe at
request time. The gate moved to BOOT time — ``config_resolve``
calls ``require_audio_or_exit`` when the served model is an audio
alias, so a broken runtime never reaches a listening socket
(covered by ``test_audio_boot_check.py``). At request time the
routes fail through the engine pool (503 not initialized / 404
model not found / 500 load error) and ``/v1/audio/voices`` serves
the static registry catalog unconditionally (200).

What this file still pins — probe-level invariants that survive
the architecture change:

* lane separation: an STT-only breakage must not trip the TTS
  probe and vice versa;
* the probe module keeps ``mlx_audio`` out of its top-level import
  surface (base install must stay importable without [audio]);
* the probe source lists BOTH lane submodules;
* verdict caching (one runtime import per process, resettable).
"""

from __future__ import annotations

import builtins

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def _reset_audio_probe():
    """Clear the cached probe verdict around each test.

    The probe caches at module level so the import check runs at
    most once per process. Tests that monkeypatch the import path
    need to drop the cache so the next call re-probes.
    """
    from fusion_mlx.audio import probe

    probe._reset_probe_cache()
    yield
    probe._reset_probe_cache()


def _mount_audio_app():
    from fusion_mlx.config import get_config
    from fusion_mlx.routes_internal import audio as audio_route

    app = FastAPI()
    app.include_router(audio_route.router)
    cfg = get_config()
    saved_api = cfg.api_key
    cfg.api_key = None

    def _restore():
        cfg.api_key = saved_api

    return TestClient(app), _restore


# ---------------------------------------------------------------------------
# Both routes succeed when mlx_audio is available
# ---------------------------------------------------------------------------


class TestProbeAgreesWhenAvailable:
    """When ``mlx_audio`` is installed and importable cleanly, every
    audio route reachable without a model load returns 200."""

    def test_voices_returns_200_when_probe_ok(self, _reset_audio_probe):
        pytest.importorskip("mlx_audio")
        client, restore = _mount_audio_app()
        try:
            r = client.get("/v1/audio/voices")
        finally:
            restore()
        assert r.status_code == 200, r.text
        body = r.json()
        assert "voices" in body
        assert isinstance(body["voices"], list)
        assert len(body["voices"]) > 0


def _install_missing_mlx_audio(monkeypatch):
    """Force ``find_spec("mlx_audio")`` to return None — simulates the
    extra not being installed."""
    import importlib.util as _ilu

    real_find_spec = _ilu.find_spec

    def _fake_find_spec(name, *args, **kwargs):
        if name == "mlx_audio":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr("importlib.util.find_spec", _fake_find_spec)


class TestProbeModuleLazyImport:
    def test_probe_module_no_top_level_mlx_audio_import(self):
        """The probe itself must not import ``mlx_audio`` at module
        top level — otherwise the base install (no ``[audio]`` extra)
        crashes on ``from fusion_mlx.audio.probe import require_mlx_audio``,
        defeating the whole point of the lazy probe. Mirror the
        invariant H-08's ``test_mlx_embeddings_not_imported_at_module_top_level``
        already pins for embeddings."""
        from pathlib import Path

        probe_file = (
            Path(__file__).resolve().parents[2] / "fusion_mlx" / "audio" / "probe.py"
        )
        for lineno, line in enumerate(probe_file.read_text().splitlines(), 1):
            stripped = line.lstrip()
            if stripped != line:
                # Indented — inside a function, that's the lazy form.
                continue
            assert not stripped.startswith("import mlx_audio"), (
                f"probe.py:{lineno}: top-level ``import mlx_audio`` — "
                "the lazy probe must keep mlx_audio out of the base "
                "install's import surface."
            )
            assert not stripped.startswith("from mlx_audio"), (
                f"probe.py:{lineno}: top-level ``from mlx_audio`` — "
                "same lazy-import constraint as above."
            )


# ---------------------------------------------------------------------------
# Probe covers BOTH TTS and STT sub-modules
# ---------------------------------------------------------------------------


class TestProbeCoversBothLanes:
    """Codex r1 BLOCKING follow-up: the probe must import BOTH the
    TTS sub-module (``mlx_audio.tts.generate``) AND the STT
    sub-module (``mlx_audio.stt.utils``) so a transcription-only
    breakage doesn't pass the probe then 500 inside the STT route
    with a different envelope."""

    def test_stt_submodule_failure_trips_probe(self, monkeypatch, _reset_audio_probe):
        """Simulate an install where ``mlx_audio.tts.generate``
        imports cleanly but ``mlx_audio.stt.utils`` is broken. The
        probe must return ok=False so the transcriptions route
        returns the SAME 503 envelope the speech/voices routes use,
        rather than letting the STT route reach
        ``STTEngine.load()`` and 500 with a different shape.

        Codex r2 BLOCKING: clearing the probe's cached verdict isn't
        enough — if an earlier test imported ``mlx_audio.stt.*``,
        ``__import__("mlx_audio.stt.utils")`` returns the cached
        module without re-running the import machinery and the
        simulated breakage is never exercised. Drop the cached STT
        modules from ``sys.modules`` first so the next ``__import__``
        call has to go through the import system (and therefore hit
        our monkeypatched ``__import__``).
        """
        import sys

        # Evict any cached STT modules so the broken-import monkeypatch
        # actually fires when the probe re-imports.
        for name in list(sys.modules):
            if name == "mlx_audio.stt" or name.startswith("mlx_audio.stt."):
                monkeypatch.delitem(sys.modules, name, raising=False)

        _orig_import = builtins.__import__

        def _broken_stt(name, *args, **kwargs):
            if name == "mlx_audio.stt.utils" or name.startswith("mlx_audio.stt"):
                raise ImportError("simulated stt breakage")
            return _orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _broken_stt)

        from fusion_mlx.audio import probe

        v = probe.mlx_audio_available("stt")
        assert v.ok is False, "STT-only breakage must trip the STT probe — F2 BLOCKING."
        assert (
            "stt" in v.reason.lower()
        ), f"verdict reason should name the failing submodule, got {v.reason!r}"

    def test_stt_breakage_does_not_trip_tts_lane(self, monkeypatch, _reset_audio_probe):
        """Codex r3 BLOCKING: an STT-only breakage must NOT 503 the
        TTS routes. Lane separation closes the regression where a
        torn STT install masked TTS-usable installs as fully broken.
        """
        import sys

        for name in list(sys.modules):
            if name == "mlx_audio.stt" or name.startswith("mlx_audio.stt."):
                monkeypatch.delitem(sys.modules, name, raising=False)

        _orig_import = builtins.__import__

        def _broken_stt_only(name, *args, **kwargs):
            if name == "mlx_audio.stt.utils" or name.startswith("mlx_audio.stt"):
                raise ImportError("simulated stt breakage")
            return _orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _broken_stt_only)

        from fusion_mlx.audio import probe

        # TTS lane must still work — only STT is broken.
        v_tts = probe.mlx_audio_available("tts")
        assert v_tts.ok is True, (
            "Codex r3 regression: STT-only breakage tripped the TTS "
            f"probe (verdict={v_tts}). Lane separation broken."
        )
        # STT lane reports the breakage.
        v_stt = probe.mlx_audio_available("stt")
        assert v_stt.ok is False
        assert "stt" in v_stt.reason.lower()

    def test_tts_breakage_does_not_trip_stt_lane(self, monkeypatch, _reset_audio_probe):
        """Mirror of the previous test: TTS-only breakage must NOT
        503 transcriptions. Lane separation works both directions."""
        import sys

        for name in list(sys.modules):
            if name == "mlx_audio.tts" or name.startswith("mlx_audio.tts."):
                monkeypatch.delitem(sys.modules, name, raising=False)

        _orig_import = builtins.__import__

        def _broken_tts_only(name, *args, **kwargs):
            if name == "mlx_audio.tts.generate" or name.startswith("mlx_audio.tts"):
                raise ImportError("simulated tts breakage")
            return _orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _broken_tts_only)

        from fusion_mlx.audio import probe

        v_stt = probe.mlx_audio_available("stt")
        assert v_stt.ok is True, (
            "Codex r3 regression: TTS-only breakage tripped the STT "
            f"probe (verdict={v_stt}). Lane separation broken."
        )
        v_tts = probe.mlx_audio_available("tts")
        assert v_tts.ok is False
        assert "tts" in v_tts.reason.lower()

    def test_probe_source_lists_both_submodules(self):
        """Source-pin so a future refactor that removes the STT
        sub-module from the probe is caught immediately."""
        from pathlib import Path

        probe_file = (
            Path(__file__).resolve().parents[2] / "fusion_mlx" / "audio" / "probe.py"
        )
        source = probe_file.read_text()
        assert "mlx_audio.tts" in source, "TTS submodule probe missing"
        assert "mlx_audio.stt" in source, "STT submodule probe missing — F2 regression"


# ---------------------------------------------------------------------------
# Probe verdict caching
# ---------------------------------------------------------------------------


class TestProbeCaching:
    """The probe runs the runtime import at most once per process,
    then re-uses the verdict. Tests pin the cache behavior so a
    future refactor that re-imports on every request doesn't quietly
    add per-request import latency."""

    def test_verdict_is_cached_after_first_call(self, _reset_audio_probe):
        pytest.importorskip("mlx_audio")
        from fusion_mlx.audio import probe

        # First call populates the cache for the TTS lane.
        v1 = probe.mlx_audio_available("tts")
        assert v1.ok is True
        # Cache is populated (per-lane dict).
        assert probe._cached_verdict, "lane-keyed cache should be non-empty"
        assert "tts" in probe._cached_verdict
        v2 = probe.mlx_audio_available("tts")
        # Same object (cached, not re-computed).
        assert v1 is v2

    def test_reset_cache_forces_reprobe(self, monkeypatch, _reset_audio_probe):
        from fusion_mlx.audio import probe

        # Force a False verdict to be cached.
        _install_missing_mlx_audio(monkeypatch)
        v1 = probe.mlx_audio_available()
        assert v1.ok is False
        # Reset and let the real find_spec answer this time.
        probe._reset_probe_cache()
        monkeypatch.undo()
        # If mlx_audio isn't installed in this venv, skip — the test
        # is about cache-reset behavior, not the True path.
        pytest.importorskip("mlx_audio")
        v2 = probe.mlx_audio_available()
        assert v2.ok is True
        assert v1 is not v2
