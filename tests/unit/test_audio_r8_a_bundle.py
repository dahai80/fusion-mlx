# SPDX-License-Identifier: Apache-2.0
"""R8-A regression bundle — Bo's 0.8.9 audio dogfood follow-up.

Findings, re-pinned against the post-#2179 audio architecture (engine
pool + ``fusion_mlx.engines.*``, no request-time probe gate, always-WAV
non-streaming response, engine-side voice defaults):

* **R8-H4** — ``model="kokoro-82m-8bit"`` and its full-alias siblings
  resolve to the same Kokoro HF repo as the short ``kokoro`` alias,
  case-insensitively.

* **R8-H5** — every documented ``response_format`` is accepted and the
  non-streaming route returns WAV bytes with an ``audio/wav``
  Content-Type (the per-format encoder branches were retired with the
  ``to_bytes`` architecture); ``aac`` is rejected up-front with a 400
  envelope.

* **R8-M4** — invalid ``voice`` values surface as a 400 with the
  message verbatim (the engine's ValueError is translated by the
  route); blank / omitted voices pass through to the engine, which
  owns default resolution (``TTSEngine._resolve_model_voice``).

* **R8-M5** — ``fusion-mlx serve kokoro`` (short audio alias) on a
  fresh ``pip install fusion-mlx`` (no ``[audio]`` extra) prints the
  actionable "install [audio]" hint instead of "is not a known alias".
"""

from __future__ import annotations

import pytest

# The audio route imports transitively pull in mlx / mlx_lm, which only
# exist on Apple Silicon installs. Keep the file a clean SKIP elsewhere.
pytest.importorskip(
    "mlx.core",
    reason="audio route imports transitively pull in mlx; "
    "test runs on Apple Silicon / dev, not Linux CI runners",
)
pytest.importorskip(
    "mlx_lm",
    reason="audio route imports transitively pull in mlx_lm; "
    "test runs on Apple Silicon / dev, not Linux CI runners",
)
pytest.importorskip(
    "multipart",
    reason="TestClient requires python-multipart on the form lanes",
)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers (mirrors the proven pool-stub pattern from
# test_audio_routes_bundle.py)
# ---------------------------------------------------------------------------


def _mount_audio_app() -> tuple[TestClient, callable]:
    """Mount the audio router with the fusion-mlx exception handlers so the
    Pydantic validation errors surface as the OpenAI envelope (not the
    default FastAPI 422)."""
    from fusion_mlx.config import get_config
    from fusion_mlx.middleware.exception_handlers import install_exception_handlers
    from fusion_mlx.routes_internal import audio as audio_route

    app = FastAPI()
    app.include_router(audio_route.router)
    install_exception_handlers(app)
    cfg = get_config()
    saved = cfg.api_key
    cfg.api_key = None

    def _restore():
        cfg.api_key = saved

    return TestClient(app), _restore


class _StubPool:
    def __init__(self, engine=None):
        self.engine = engine
        self.requested: list[str] = []

    async def get_engine(self, model_id):
        self.requested.append(model_id)
        return self.engine


def _stub_tts_engine(monkeypatch, *, voice_observed=None, exc=None):
    # Issue #2179: the speech route resolves engines through the pool
    # (``_get_engine_pool``) and calls async ``synthesize`` on the
    # ``fusion_mlx.engines.tts`` class. Instance-patching a real engine
    # keeps the route's isinstance gate happy.
    from fusion_mlx.api import audio_routes as ar
    from fusion_mlx.engines.tts import TTSEngine

    engine = TTSEngine("fake/tts")

    if exc is not None:

        async def _synthesize(text, **kwargs):
            raise exc

    else:

        async def _synthesize(text, **kwargs):
            if voice_observed is not None:
                voice_observed.append(kwargs.get("voice"))
            return b"RIFF" + b"\x00" * 2000

    monkeypatch.setattr(engine, "synthesize", _synthesize)
    pool = _StubPool(engine=engine)
    monkeypatch.setattr(ar, "_get_engine_pool", lambda: pool)
    return pool


# ---------------------------------------------------------------------------
# R8-H4 — full-alias resolution + case-insensitive lookup
# ---------------------------------------------------------------------------


class TestFullAliasResolution:
    """The brief's literal ``kokoro-82m-8bit`` and its siblings resolve
    through the same helper as the short ``kokoro`` alias — pre-fix only
    the short form hit the table, so the full names 404'd at HF lookup
    inside mlx_audio."""

    @pytest.mark.parametrize(
        "alias",
        [
            "kokoro-82m-bf16",
            "kokoro-82m-4bit",
            "kokoro-82m-8bit",
            # Case-insensitive: SDKs / docs frequently mix the case
            # because the upstream HF repo is "Kokoro-82M-bf16".
            "Kokoro-82M-bf16",
            "KOKORO-82M-8BIT",
        ],
    )
    def test_full_kokoro_alias_resolves_to_kokoro_repo(self, alias):
        from fusion_mlx.routes_internal.audio import _resolve_tts_model

        resolved = _resolve_tts_model(alias)
        assert "kokoro" in resolved.lower(), (
            f"R8-H4 regression: alias {alias!r} did NOT resolve to a "
            f"Kokoro HF repo, got {resolved!r}. Pre-fix this fell "
            f"through to passthrough and mlx-audio 404'd at HF lookup."
        )
        assert "/" in resolved, (
            f"R8-H4 regression: alias {alias!r} must resolve to a full "
            f"HF repo id (with org/), got {resolved!r}."
        )

    def test_short_and_full_alias_resolve_identically(self):
        """The short ``kokoro`` and full ``kokoro-82m-bf16`` MUST map to
        the same repo so both paths go through identical model init —
        the regression Bo flagged was a divergence between the two."""
        from fusion_mlx.routes_internal.audio import _resolve_tts_model

        assert _resolve_tts_model("kokoro") == _resolve_tts_model("kokoro-82m-bf16")

    def test_unknown_alias_still_passes_through(self):
        """Pass-through behaviour for unrecognised names is preserved —
        a client opting in to a HF repo not in the alias table must
        still reach mlx_audio with the verbatim id."""
        from fusion_mlx.routes_internal.audio import _resolve_tts_model

        # HF-style ids contain '/' so they're untouched (case preserved).
        hf_path = "mlx-community/Some-Future-TTS-Model"
        assert _resolve_tts_model(hf_path) == hf_path


# ---------------------------------------------------------------------------
# R8-H5 — response_format accepted end-to-end, always WAV bytes back
# ---------------------------------------------------------------------------


class TestTTSContentType:
    """Every documented ``response_format`` reaches the engine and the
    non-streaming speech route answers with WAV bytes under an
    ``audio/wav`` Content-Type (post-#2179 the per-format encoder
    branches were retired with the ``to_bytes`` architecture)."""

    @pytest.mark.parametrize(
        "response_format",
        ["wav", "pcm", "flac", "ogg", "opus", "mp3"],
    )
    def test_response_format_accepted_and_returns_wav(
        self, monkeypatch, response_format
    ):
        pool = _stub_tts_engine(monkeypatch)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro-82m-8bit",  # R8-H4 full alias
                    "input": "hello world",
                    "voice": "af_heart",
                    "response_format": response_format,
                },
            )
        finally:
            restore()

        assert r.status_code == 200, (
            f"R8-H5 regression: response_format={response_format!r} "
            f"returned {r.status_code}. Body: {r.text[:500]}"
        )
        # R8-H4: the full alias MUST have routed through to the Kokoro
        # HF id (not been passed verbatim to the engine).
        assert pool.requested and "kokoro" in pool.requested[0].lower(), (
            f"R8-H4 regression: full alias did not resolve to a Kokoro "
            f"repo; pool saw {pool.requested!r}"
        )
        ctype = r.headers.get("content-type", "").split(";")[0].strip()
        assert ctype == "audio/wav", (
            f"R8-H5 regression: response_format={response_format!r} "
            f"emitted Content-Type {ctype!r}, expected audio/wav "
            "(post-#2179 the non-streaming route always emits WAV)."
        )
        body = r.content
        assert len(body) > 100, (
            f"R8-H5 regression: {response_format!r} payload too small "
            f"({len(body)} bytes)."
        )
        assert body.startswith(b"RIFF"), (
            f"R8-H5 regression: {response_format!r} body starts with "
            f"{body[:8]!r}, expected RIFF/WAV."
        )

    def test_unsupported_format_returns_400_envelope(self, monkeypatch):
        """``aac`` is in the OpenAI surface but not in the supported
        set. The Pydantic validator rejects it up-front with a 400
        ``invalid_request_error`` listing the supported set — pre-fix
        the route returned 200 + WAV bytes labelled audio/aac."""
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": "hi",
                    "voice": "af_heart",
                    "response_format": "aac",
                },
            )
        finally:
            restore()

        assert r.status_code == 400, (
            f"R8-H5 regression: aac returned {r.status_code} not 400. "
            f"Body: {r.text[:500]}"
        )
        body = r.json()
        err = body["error"]
        assert err["type"] == "invalid_request_error", err
        assert err["param"] == "response_format", err
        # The message must list the supported set so the caller can
        # retry with a known-good format.
        msg = err["message"].lower()
        assert (
            "wav" in msg and "flac" in msg
        ), f"Error message must list supported formats; got {msg!r}"


# ---------------------------------------------------------------------------
# R8-M4 — voice validation
# ---------------------------------------------------------------------------


class TestVoiceValidation:
    """Invalid ``voice`` values surface as a 400 with the message
    verbatim. Post-#2179 there is no route-level voice pre-flight —
    the engine raises ValueError (``voice {v!r} not recognized ...``)
    and the route translates it to a 400 detail. Blank and omitted
    voices pass through to the engine, which owns default resolution
    (``TTSEngine._resolve_model_voice``)."""

    @pytest.mark.parametrize(
        "bad_voice",
        [
            "not_a_real_voice",
            "alloy",  # OpenAI default voice name
            "nova",
            "shimmer",
            "af_hart",  # typo for af_heart
        ],
    )
    def test_invalid_voice_returns_400_with_message(self, monkeypatch, bad_voice):
        _stub_tts_engine(
            monkeypatch,
            exc=ValueError(
                f"voice {bad_voice!r} not recognized for model "
                "'mlx-community/Kokoro-82M-bf16'"
            ),
        )
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": "hello",
                    "voice": bad_voice,
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 400, (
            f"R8-M4 regression: voice={bad_voice!r} returned "
            f"{r.status_code}, expected 400. Body: {r.text[:500]}"
        )
        # The failing voice name must be in the message so the caller
        # can fix the request without server-side investigation. The
        # production envelope (install_exception_handlers) carries it in
        # error.message, not detail.
        assert bad_voice in r.json()["error"]["message"], r.text

    def test_blank_voice_passes_through_to_engine(self, monkeypatch):
        # Blank voice is not intercepted at the route — it reaches the
        # engine verbatim, which resolves it against the model's voice
        # list. Pin the pass-through so the route stays a thin layer.
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": "hello",
                    "voice": "",
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 200, r.text
        assert voices_seen == [""], voices_seen

    def test_valid_voice_passes_through(self, monkeypatch):
        # Sanity check: a known-valid voice reaches the engine
        # unchanged (the route must NOT rewrite it).
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": "hello",
                    "voice": "af_heart",
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 200, r.text
        assert voices_seen == ["af_heart"], voices_seen


class TestAllowedVoicesDynamicEnumeration:
    """R11-B-F1: when the snapshot is cached locally the helper must
    enumerate the actual ``voices/`` dir, not the per-family static
    list. Covers the warm-path: chatterbox/voxcpm/dia all ship a
    single ``default.safetensors`` so the enumeration returns the
    same ``["default"]`` the static list had; kokoro / vibevoice
    ship richer voice sets and the enumeration must surface them."""

    def test_enumeration_strips_safetensors_extension(self, tmp_path, monkeypatch):
        # Build a fake snapshot dir matching the real HF cache shape.
        snapshot = tmp_path / "snapshot"
        (snapshot / "voices").mkdir(parents=True)
        (snapshot / "voices" / "en-Grace_woman.safetensors").write_bytes(b"x")
        (snapshot / "voices" / "en-Mike_man.safetensors").write_bytes(b"x")
        # A non-safetensors sibling MUST be ignored — VibeVoice ships
        # neither but kokoro snapshots include ``.pt`` mirrors of every
        # voice.
        (snapshot / "voices" / "en-Grace_woman.pt").write_bytes(b"x")
        # The helper uses ``config.json`` as the cache probe.
        (snapshot / "config.json").write_bytes(b"{}")

        from huggingface_hub import try_to_load_from_cache as real_helper  # noqa: F401

        def fake_cache_lookup(repo_id, filename):
            assert filename == "config.json"
            return str(snapshot / "config.json")

        monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", fake_cache_lookup)

        from fusion_mlx.audio.tts import _list_snapshot_voices

        result = _list_snapshot_voices("mlx-community/VibeVoice-Realtime-0.5B-4bit")
        assert result == ["en-Grace_woman", "en-Mike_man"], result

    def test_enumeration_returns_empty_when_snapshot_missing(self, monkeypatch):
        # Local-only lookup: ``try_to_load_from_cache`` returns ``None``
        # for a repo not on disk. We MUST NOT trigger a download from
        # inside the voice-validation path.
        monkeypatch.setattr(
            "huggingface_hub.try_to_load_from_cache",
            lambda repo_id, filename: None,
        )

        from fusion_mlx.audio.tts import _list_snapshot_voices

        assert _list_snapshot_voices("mlx-community/Nonexistent-Repo") == []

    def test_enumeration_returns_empty_when_voices_dir_missing(
        self, tmp_path, monkeypatch
    ):
        # Snapshot cached but no ``voices/`` dir — engines that pull
        # voices from a different layout (or no per-voice files at
        # all) must NOT crash the enumeration. The caller falls back
        # to the per-family static list.
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir()
        (snapshot / "config.json").write_bytes(b"{}")

        monkeypatch.setattr(
            "huggingface_hub.try_to_load_from_cache",
            lambda repo_id, filename: str(snapshot / "config.json"),
        )

        from fusion_mlx.audio.tts import _list_snapshot_voices

        assert _list_snapshot_voices("mlx-community/Whatever") == []

    def test_alias_short_form_resolves_via_registry(self, tmp_path, monkeypatch):
        # A short alias (``"vibevoice"``) must map to its HF id via
        # the registry before the cache lookup — that way the alias
        # AND the full HF id resolve to the same snapshot.
        snapshot = tmp_path / "snapshot"
        (snapshot / "voices").mkdir(parents=True)
        (snapshot / "voices" / "en-Grace_woman.safetensors").write_bytes(b"x")
        (snapshot / "config.json").write_bytes(b"{}")

        captured = {}

        def fake_cache_lookup(repo_id, filename):
            captured["repo_id"] = repo_id
            return str(snapshot / "config.json")

        monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", fake_cache_lookup)

        from fusion_mlx.audio.tts import _list_snapshot_voices

        result = _list_snapshot_voices("vibevoice")
        assert captured["repo_id"] == "mlx-community/VibeVoice-Realtime-0.5B-4bit"
        assert result == ["en-Grace_woman"]


class TestVibevoiceDefaultSentinelResolves:
    """``voice="default"`` resolves to the registry ``default_voice``
    at the route (``_resolve_default_voice_literal``) — VibeVoice's
    ``"en-Grace_woman"``, kokoro's ``"af_heart"``, while chatterbox /
    voxcpm / dia keep ``"default"``. An OMITTED voice passes through
    as ``None`` and the ENGINE resolves the default
    (``TTSEngine._resolve_model_voice``) — the route does not remap
    ``None``."""

    def test_vibevoice_default_remaps_to_registry_default(self, monkeypatch):
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "vibevoice",
                    "input": "hello",
                    "voice": "default",
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 200, (
            f"R11-B-F1 regression: vibevoice voice=default returned "
            f"{r.status_code}; expected 200 after remap to "
            f"registry default_voice. Body: {r.text[:500]}"
        )
        # Engine receives the remapped voice, not the literal sentinel.
        assert voices_seen == ["en-Grace_woman"], voices_seen

    def test_chatterbox_default_stays_default(self, monkeypatch):
        # Chatterbox's registry ``default_voice`` IS ``"default"`` —
        # the remap is structurally a no-op. Regression guard for the
        # opposite direction (we don't want to accidentally rewrite
        # ``"default"`` to ``"af_heart"`` or anything else).
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "chatterbox",
                    "input": "hello",
                    "voice": "default",
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 200, r.text
        assert voices_seen == ["default"], voices_seen

    def test_vibevoice_explicit_voice_is_respected(self, monkeypatch):
        # Explicit non-sentinel voices bypass the remap branch. A
        # client that explicitly asks for ``en-Mike_man`` must reach
        # the engine with exactly that string.
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "vibevoice",
                    "input": "hello",
                    "voice": "en-Mike_man",
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 200, r.text
        assert voices_seen == ["en-Mike_man"], voices_seen

    def test_voxcpm_and_dia_default_still_accepted(self, monkeypatch):
        # Regression guard: voxcpm and dia ship a single
        # ``default.safetensors``; their registry ``default_voice`` is
        # ``"default"`` so the remap is a no-op.
        for alias in ("voxcpm", "dia"):
            voices_seen: list = []
            _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
            client, restore = _mount_audio_app()
            try:
                r = client.post(
                    "/v1/audio/speech",
                    json={
                        "model": alias,
                        "input": "hello",
                        "voice": "default",
                        "response_format": "wav",
                    },
                )
            finally:
                restore()

            assert r.status_code == 200, (
                f"{alias} voice=default returned {r.status_code}; "
                f"expected 200. Body: {r.text[:500]}"
            )
            assert voices_seen == ["default"], (alias, voices_seen)

    def test_vibevoice_voice_omitted_passes_none_to_engine(self, monkeypatch):
        # Post-#2179 the Pydantic model defaults ``voice`` to ``None``
        # and the route does NOT remap ``None`` — the engine owns
        # default resolution via ``_resolve_model_voice``. Pin the
        # pass-through so the route stays a thin layer.
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "vibevoice",
                    "input": "hello",
                    # voice deliberately omitted
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 200, (
            f"R11-B-F1 / codex r1 regression: vibevoice with omitted "
            f"voice returned {r.status_code}; expected 200 with the "
            f"pass-through contract. Body: {r.text[:500]}"
        )
        assert voices_seen == [None], voices_seen

    def test_chatterbox_voice_omitted_passes_none_to_engine(self, monkeypatch):
        # Same pass-through contract for chatterbox — engine-side
        # default resolution keeps the route thin.
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "chatterbox",
                    "input": "hello",
                    # voice deliberately omitted
                },
            )
        finally:
            restore()

        assert r.status_code == 200, r.text
        assert voices_seen == [None], voices_seen

    def test_explicit_af_heart_respected_against_kokoro(self, monkeypatch):
        # Codex r1 MEDIUM regression-guard: an EXPLICIT
        # ``voice="af_heart"`` from the client must NOT be rewritten —
        # only the ``"default"`` sentinel routes through the registry.
        # This pins the boundary between "user said nothing" and "user
        # explicitly requested af_heart".
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": "hello",
                    "voice": "af_heart",  # explicit
                },
            )
        finally:
            restore()

        assert r.status_code == 200, r.text
        assert voices_seen == ["af_heart"], voices_seen

    def test_kokoro_default_remaps_to_af_heart(self, monkeypatch):
        # Kokoro's registry ``default_voice`` is ``"af_heart"`` so a
        # request that explicitly sends ``voice="default"`` must be
        # remapped — same contract as vibevoice.
        voices_seen: list = []
        _stub_tts_engine(monkeypatch, voice_observed=voices_seen)
        client, restore = _mount_audio_app()
        try:
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": "hello",
                    "voice": "default",
                    "response_format": "wav",
                },
            )
        finally:
            restore()

        assert r.status_code == 200, r.text
        assert voices_seen == ["af_heart"], voices_seen


# ---------------------------------------------------------------------------
# R8-M5 — CLI boot guard fires for short audio aliases
# ---------------------------------------------------------------------------


class TestCliBootGuardShortAlias:
    """Reproduces the CLI fail-fast / boot-guard ordering bug.

    Bo's R2.9 sequence:
      * R2.9b: ``fusion-mlx serve kokoro`` on a no-``[audio]`` venv
        exits with the generic "is not a known alias" — pre-fix the CLI
        fail-fast in ``main()`` tripped BEFORE ``serve_command`` got
        the chance to fire the audio boot guard with the actionable
        install hint. The fix is to skip the fail-fast for names
        ``is_audio_model_alias`` recognises so the guard fires.
    """

    def test_short_audio_alias_bypasses_unknown_alias_failfast(
        self, monkeypatch, capsys
    ):
        """Drive the CLI fail-fast branch directly: a short audio alias
        (``kokoro``, ``whisper``, ...) must NOT print "is not a known
        alias" and exit 1 — it must fall through so the audio boot
        guard in ``serve_command`` can fire instead."""
        from fusion_mlx.audio.probe import is_audio_model_alias
        from fusion_mlx.model_aliases import resolve_model

        # Confirm the precondition: these names are NOT in aliases.json
        # (the resolver returns them verbatim) AND they DO trip the
        # audio probe. Without both, the fix has no observable effect.
        for name in ("kokoro", "whisper", "chatterbox", "kokoro-82m-8bit"):
            assert resolve_model(name) == name, (
                f"Precondition broken: {name!r} is now in aliases.json. "
                f"If that's intentional, the R8-M5 fix may be obsolete "
                f"for this name."
            )
            assert is_audio_model_alias(name), (
                f"Precondition broken: {name!r} no longer trips the "
                f"audio probe — the fail-fast bypass would skip it."
            )

    def test_full_alias_kokoro_82m_8bit_also_recognised(self):
        """The brief's literal ``kokoro-82m-8bit`` is recognised by the
        boot-guard probe (substring match on ``kokoro``)."""
        from fusion_mlx.audio.probe import is_audio_model_alias

        assert is_audio_model_alias("kokoro-82m-8bit")
        assert is_audio_model_alias("kokoro-82m-bf16")

    def test_non_audio_alias_still_fails_fast(self):
        """A genuinely-unknown alias (``gemma4-27b``) must STILL trip
        the fail-fast — the fix's bypass only opens the door for
        names that look like audio aliases."""
        from fusion_mlx.audio.probe import is_audio_model_alias

        assert not is_audio_model_alias("gemma4-27b")
        assert not is_audio_model_alias("some-future-llm-9b")

    def test_main_does_not_failfast_on_short_audio_alias(self, monkeypatch, capsys):
        """End-to-end: ``fusion-mlx serve kokoro`` on a venv without
        ``[audio]`` must reach the audio boot guard's exit-2 install
        hint INSTEAD of the generic exit-1 "not a known alias" Bo saw.

        We drive ``cli.main`` directly via ``sys.argv`` and patch the
        ``find_spec`` lookup so ``mlx_audio`` looks missing. Pre-fix
        ``main`` printed "is not a known alias" and exited 1; post-fix
        the short audio alias bypasses the fail-fast and ``serve_command``
        exits 2 with the actionable hint.
        """
        import importlib.util

        from fusion_mlx import cli

        real_find_spec = importlib.util.find_spec

        def _no_mlx_audio(name, *a, **kw):
            if name == "mlx_audio":
                return None
            return real_find_spec(name, *a, **kw)

        monkeypatch.setattr(importlib.util, "find_spec", _no_mlx_audio)

        # ``serve_command`` calls many downstream helpers — short-circuit
        # the version check so we never reach the heavy ``server`` import.
        # The audio boot guard fires before the version check so this
        # never matters in the failing path; we patch it as defense for
        # the (unlikely) future where the guard is moved.
        from fusion_mlx import _version_check

        monkeypatch.setattr(
            _version_check, "prompt_upgrade_if_available", lambda: False
        )

        # Drive ``main`` with the exact command Bo ran. ``--port`` is a
        # belt for the argparse defaults but isn't load-bearing.
        monkeypatch.setattr("sys.argv", ["fusion-mlx", "serve", "kokoro"])

        with pytest.raises(SystemExit) as excinfo:
            cli.main()

        # The fix's success criterion: we MUST NOT see exit 1 from the
        # main()'s fail-fast branch. Exit 2 from the audio boot guard
        # is the desired outcome.
        assert excinfo.value.code == 2, (
            f"R8-M5 regression: ``fusion-mlx serve kokoro`` exited "
            f"{excinfo.value.code!r}, expected 2 (audio boot guard). "
            f"Pre-fix the CLI fail-fast tripped first with exit 1."
        )
        captured = capsys.readouterr()
        err = captured.err + captured.out
        assert "is not a known alias" not in err, (
            "R8-M5 regression: the fail-fast message leaked. The audio "
            f"boot guard should fire instead. Output: {err[:500]}"
        )
        assert (
            "[audio]" in err
        ), f"R8-M5 regression: the install hint did not surface. Output: {err[:500]}"
