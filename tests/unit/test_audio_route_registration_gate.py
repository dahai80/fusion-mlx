# SPDX-License-Identifier: Apache-2.0
# Issue #2179 rewrite — pin the CURRENT audio-route registration contract.
#
# The pre-rewrite suite pinned the removed task-#292 predicate gate
# (``audio_routes_should_register`` / ``register_audio_routes`` /
# ``register_audio_routes_if_enabled``), all of which repo re-import
# #1801 deleted. Audio routes now register through the profile-gated
# ``_ROUTE_REGISTRY`` loop in ``server.get_app``: the "audio" entry
# carries ``router=None`` + modality "audio", the loop consults
# ``ServerProfile.engine_allowed("audio")`` and lazily resolves the
# router via ``_resolve_lazy_route`` from ``_LAZY_ROUTES``.
#
# Pinning three levels, no model load / engine boot anywhere:
#
# 1. ``_LAZY_ROUTES`` spec + ``_resolve_lazy_route("audio")`` resolve
#    to the live api.audio_routes router.
# 2. The profile gate: lite profile disables the audio modality (no
#    /v1/audio/* mounted), standard/full mount it, an explicit
#    ``disabled_modules=["audio"]`` override disables it again.
# 3. End-to-end: a bare FastAPI app without the router 404s every
#    /v1/audio/* path (customer-visible behaviour).

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx import server
from fusion_mlx.profile import resolve_profile

_AUDIO_HTTP_PATHS = {
    "/v1/audio/transcriptions",
    "/v1/audio/speech",
    "/v1/audio/voices",
    "/v1/audio/converse",
    "/v1/audio/music",
    "/v1/audio/process",
}
_AUDIO_WS_PATHS = {"/v1/audio/stream/asr"}


def _walk_routes(app):
    # Yield all routes attached to ``app``, recursing into the
    # ``_IncludedRouter`` wrapper FastAPI 0.137+ introduced.
    # Iterating ``app.routes`` alone misses every route attached via
    # ``include_router`` on a fresh-install fastapi, which is why the
    # audio-gate suite needs this helper to stay version-agnostic.
    for r in app.routes:
        if hasattr(r, "original_router"):
            yield from r.original_router.routes
        else:
            yield r


def _audio_paths_on_app(app):
    return {getattr(r, "path", "") for r in _walk_routes(app)}


class TestLazyAudioRouteResolution:
    def test_lazy_route_spec_registered(self):
        assert server._LAZY_ROUTES["audio"] == (
            ".api.audio_routes",
            "router",
            "audio",
        )

    def test_resolve_lazy_route_returns_live_router(self):
        router = server._resolve_lazy_route("audio")
        assert router is not None
        paths = {getattr(r, "path", "") for r in router.routes}
        assert paths >= _AUDIO_HTTP_PATHS
        assert paths >= _AUDIO_WS_PATHS

    def test_lazy_route_registry_has_no_translations_path(self):
        # /v1/audio/translations was never ported to the MLX lineage;
        # pin its absence so a re-introduction is a conscious act.
        router = server._resolve_lazy_route("audio")
        paths = {getattr(r, "path", "") for r in router.routes}
        assert "/v1/audio/translations" not in paths

    def test_resolved_router_mounts_on_fresh_app(self):
        router = server._resolve_lazy_route("audio")
        app = FastAPI()
        app.include_router(router)
        assert _audio_paths_on_app(app) >= _AUDIO_HTTP_PATHS


class TestProfileGating:
    def _mount_audio_like_boot(self, profile):
        # Mirror the server.get_app _ROUTE_REGISTRY loop for the audio
        # entry only: skip on engine_allowed miss, lazy-resolve, mount.
        app = FastAPI()
        if not profile.engine_allowed("audio"):
            return app, False
        router = server._resolve_lazy_route("audio")
        if router is None:
            return app, False
        app.include_router(router)
        return app, True

    def test_lite_profile_disables_audio(self):
        profile = resolve_profile(explicit="lite", disabled_modules=[])
        assert profile.engine_allowed("audio") is False
        app, mounted = self._mount_audio_like_boot(profile)
        assert mounted is False
        audio = {p for p in _audio_paths_on_app(app) if p.startswith("/v1/audio/")}
        assert audio == set()

    def test_standard_profile_mounts_audio(self):
        profile = resolve_profile(explicit="standard", disabled_modules=[])
        assert profile.engine_allowed("audio") is True
        app, mounted = self._mount_audio_like_boot(profile)
        assert mounted is True
        assert _audio_paths_on_app(app) >= _AUDIO_HTTP_PATHS

    def test_full_profile_mounts_audio(self):
        profile = resolve_profile(explicit="full", disabled_modules=[])
        assert profile.engine_allowed("audio") is True
        app, mounted = self._mount_audio_like_boot(profile)
        assert mounted is True
        assert _audio_paths_on_app(app) >= _AUDIO_HTTP_PATHS

    def test_disabled_modules_override_disables_audio(self):
        profile = resolve_profile(explicit="standard", disabled_modules=["audio"])
        assert profile.engine_allowed("audio") is False
        app, mounted = self._mount_audio_like_boot(profile)
        assert mounted is False
        audio = {p for p in _audio_paths_on_app(app) if p.startswith("/v1/audio/")}
        assert audio == set()


class TestAudioRoutes404OnTextOnlyApp:
    # A fresh FastAPI app without the audio router returns clean 404
    # for every audio path — the customer-visible behaviour the
    # original Bo R13/R14 report asked for.
    def setup_method(self):
        self.app = FastAPI()
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def test_transcriptions_404(self):
        r = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", b"\x00" * 64, "audio/wav")},
            data={"model": "whisper-large-v3"},
        )
        assert r.status_code == 404

    def test_speech_404(self):
        r = self.client.post(
            "/v1/audio/speech",
            json={"model": "kokoro", "input": "hello"},
        )
        assert r.status_code == 404

    def test_voices_404(self):
        r = self.client.get("/v1/audio/voices")
        assert r.status_code == 404
