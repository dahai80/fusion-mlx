"""FastAPI server for fusion-mlx.

Wires together all API routes:
- OpenAI-compatible: /v1/chat/completions, /v1/completions, /v1/models
- Resumable streaming: /v1/stream, /v1/streams/lookup (#801)
- Anthropic-compatible: /v1/messages, /v1/count_tokens
- Audio: /v1/audio/transcriptions, /v1/audio/speech, /v1/audio/process
- Images: /v1/images/generate
- MCP: /v1/mcp/tools, /v1/mcp/servers, /v1/mcp/execute
- OpenClaw Agent: /v1/openclaw/agent/*
- JSON-RPC: /rpc (mlx.set_model, mlx.status)
- Admin: /admin/*
- GC: /api/v1/gc (post-compact KV cache release)
- GUI compatibility: /v1/manager/*, /v1/discover/*, /v1/settings, /admin
"""

import asyncio
import hashlib
import json
import logging
import os
import secrets
import threading
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from ._version import __version__
from .admin.auth import require_admin
from .admin.eval_route import router as eval_router
from .admin.routes import router as admin_router
from .api.anthropic_routes import router as anthropic_router
from .api.anthropic_routes import set_anthropic_context
from .exceptions import (
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelTooLargeError,
)
from .middleware import (
    install_auth_precheck_middleware,
    install_exception_handlers,
    install_internal_key_middleware,
    install_probe_fastpath_middleware,
    install_request_body_depth_middleware,
    install_request_body_limit_middleware,
    install_request_id_middleware,
    install_route_guard_middleware,
    require_model_hub_source,
    scheduler_queue_full_handler,  # noqa: F401  re-exported for handler tests
)

# GUI compatibility layer — A4: deferred to Server boot to avoid eager
# mlx_vlm/mlx_embeddings import at module load. gui_compat pulls in heavy
# VLM deps at module top; importing here keeps them out of the lite path.
get_gui_compat_router = None
get_database_manager = None
close_database = None

from .admin.helpers import (
    set_admin_getters,
    set_hf_downloader,
    set_hf_uploader,
    set_ms_downloader,
    set_oq_manager,
)
from .api.admission_routes import router as admission_router
from .api.decisions_routes import router as decisions_router
from .api.ollama_routes import router as ollama_router
from .api.ollama_routes import set_ollama_context
from .api.openai import router as openai_router
from .api.openai import set_openai_context
from .api.reasoning_routes import router as reasoning_router
from .api.reasoning_routes import set_reasoning_context
from .api.recommend_routes import router as recommend_router
from .api.session_routes import router as sessions_router
from .api.session_routes import set_sessions_context
from .cluster.routes import router as cluster_router
from .config import ServerConfig
from .dispatch import CloudRouter, RequestRouter
from .engine_core import AsyncEngineCore
from .pool import EnginePool, ProcessMemoryEnforcer
from .routes_internal.cache import router as cache_router
from .routes_internal.config_reload import router as config_reload_router
from .routes_internal.gc import router as gc_router
from .routes_internal.health import admin_router as health_admin_router
from .routes_internal.health import probe_router as health_probe_router
from .routes_internal.health import router as health_router
from .routes_internal.metrics import router as metrics_router
from .routes_internal.models import set_models_context
from .routes_internal.parity import router as parity_router
from .routes_internal.responses import router as responses_router
from .routes_internal.responses import set_responses_context
from .routes_internal.responses_store import router as responses_store_router
from .routes_internal.runtime_config import router as runtime_config_router
from .server_metrics import get_server_metrics
from .settings import Settings

_LAZY_ROUTES: dict[str, tuple[str, str, str | None]] = {
    "audio": (".api.audio_routes", "router", "audio"),
    "images": (".api.images", "router", "image"),
    "images_sr": (".api.images_sr", "router", "image"),
    "videos": (".api.videos_routes", "router", "video"),
    "mcp": (".api.mcp_routes", "router", "mcp"),
    "openclaw": (".api.openclaw_routes", "router", "agent"),
    "agent": (".api.agent_routes", "router", "agent"),
    "convert": (".api.convert_routes", "router", "tools"),
    "watermark": (".api.watermark_routes", "router", "tools"),
    "layered_quantize": (".api.layered_quantize_routes", "router", "llm"),
    # #621: PP shard endpoints ride their own "distributed" modality so
    # standard-profile deployments can serve a pipeline shard; only lite
    # (minimal surface) excludes them.
    "distributed": (".api.distributed_routes", "router", "distributed"),
    "bench": (".api.bench_routes", "router", "bench"),
    "harness": (".api.harness_routes", "router", "llm"),
    "spec": (".api.spec_routes", "router", "llm"),
    "embeddings": (".api.embeddings_routes", "router", "embedding"),
    "ner": (".api.ner_routes", "router", "ner"),
    "ocr": (".api.ocr_routes", "router", "ocr"),
    "rerank": (".api.rerank_routes", "router", "reranker"),
    "recommend_batch": (".api.recommend_batch_routes", "router", "llm"),
    "threed": (".api.threed_routes", "router", "threed"),
    # #1489: shell-module manifest endpoints — always-on (modality None),
    # the gateway shell proxy dials the engine for these regardless of
    # whether the optional web bridge is running.
    "shell_module": (".api.shell_module_routes", "router", None),
    # #1779: teacher-forced completion scoring (fusion-trainer #128).
    "score": (".routes_internal.score", "router", "llm"),
}


def _resolve_lazy_route(name: str):
    import importlib

    spec = _LAZY_ROUTES.get(name)
    if spec is None:
        return None
    mod = importlib.import_module(spec[0], __package__)
    return getattr(mod, spec[1])


def _mount_distributed_profile_404(app, profile_name: str) -> None:
    # #1827: answer /distributed/* with a specific 404 when the profile gate
    # skipped the distributed router, so clients can distinguish
    # "disabled by profile" from "unknown route" without parsing prose.
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse

    router = APIRouter(prefix="/distributed")

    @router.api_route(
        "/{rest:path}",
        methods=["GET", "POST", "DELETE", "PUT", "PATCH"],
    )
    async def _dist_disabled(request: Request, rest: str) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": (
                        "/distributed/* routes are disabled by the active "
                        f"server profile '{profile_name}' (modality "
                        "'distributed'). Restart with --profile standard or "
                        "full, or remove 'distributed' from disabled_modules, "
                        "to serve pipeline-parallel shard endpoints."
                    ),
                    "type": "api_error",
                    "code": "route_disabled_by_profile",
                    "profile": profile_name,
                }
            },
        )

    app.include_router(router)
    logger.info(
        "R-7: mounted profile-disabled 404 fallback for /distributed/* " "(profile=%s)",
        profile_name,
    )


logger = logging.getLogger(__name__)


def _resolve_tier_budget_gb(env_value: str | None, config_value: float) -> float:
    # #1194: resolve a VramAllocator tier budget in GB. Env override wins;
    # invalid env values fall back to config with a warning; 0/negative =
    # unbounded (back-compat default).
    if env_value is not None and env_value.strip():
        try:
            return max(0.0, float(env_value))
        except ValueError:
            logger.warning(
                "Invalid tier budget env value %r; using config value %s",
                env_value,
                config_value,
            )
    return config_value


def _install_sighup_reload() -> None:
    # OPS-P4-6 (#0907 audit): SIGHUP hot-reload. Re-reads settings.json and
    # applies the safe reloadable subset (log level, idle timeout, memory
    # tier/ceiling, prefill guard, chunked prefill, route-guard toggles)
    # without restart. Loaded models stay resident. Reload errors are logged
    # but never crash the server (fail-visible, not fatal). Windows lacks
    # SIGHUP — skip silently there.
    import asyncio
    import signal

    try:
        signum = signal.SIGHUP
    except AttributeError:
        logger.debug("SIGHUP not available on this platform — hot-reload disabled")
        return

    loop = asyncio.get_running_loop()

    async def _on_sighup() -> None:
        logger.info("SIGHUP received — hot-reloading settings.json")
        try:
            from .routes_internal.config_reload import reload_config

            result = await reload_config(source="sighup")
            if result.get("errors"):
                logger.warning(
                    "SIGHUP reload completed with errors: %s", result["errors"]
                )
        except Exception:
            logger.error("SIGHUP reload failed — keeping live config", exc_info=True)

    try:
        loop.add_signal_handler(signum, lambda: asyncio.ensure_future(_on_sighup()))
        logger.info("SIGHUP hot-reload handler installed")
    except (NotImplementedError, RuntimeError, ValueError):
        # add_signal_handler unsupported (e.g. non-main thread) — fall back to
        # a plain signal.signal handler that schedules the coroutine.
        import threading

        def _sync_handler(signum, frame):
            if threading.main_thread() != threading.current_thread():
                return
            logger.info("SIGHUP received (fallback handler) — scheduling reload")
            asyncio.ensure_future(_on_sighup())

        try:
            signal.signal(signum, _sync_handler)
            logger.info("SIGHUP hot-reload handler installed (fallback)")
        except (ValueError, OSError):
            logger.warning(
                "SIGHUP handler could not be installed — hot-reload unavailable"
            )


class _ServerState(dict):
    """Dict subclass that also supports attribute access for admin helpers.

    A-P2-3: Thread-safety contract — startup writes are single-threaded
    (pre-serve, safe). At runtime, simple __setitem__/__getitem__ are
    GIL-atomic. Read-modify-write sequences on mutable fields (api_key,
    engine_pool) MUST take _server_state_lock. Concurrent iteration over
    engine_pool._entries from request threads while pool.shutdown() runs
    is NOT protected by _server_state_lock — callers must snapshot via
    list() before iterating. This is a known limitation; a typed singleton
    with __slots__ would be stronger but would break existing attribute
    access patterns in admin helpers.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name)


_server_state = _ServerState()
# #1505: module import happens at process start (pre-serve), so this is a
# serviceable process-start timestamp for /health restart detection.
_server_state["started_at"] = time.time()
_server_instance: "Server | None" = None
# AS-7 (#0907 audit): serialize read-modify-write on mutable _server_state
# fields (notably api_key setup) so two concurrent admin requests cannot
# both pass the "not yet configured" check and clobber each other. Startup
# writes (single-threaded, pre-serve) and simple __setitem__ updates are
# GIL-atomic and do not need this lock; only RMW admin paths take it.
_server_state_lock = asyncio.Lock()
# AS-11 (#0907 audit): serialize first-call Server() construction in
# get_app(). Without this, two concurrent calls both observe
# _server_instance is None, each builds a Server + FastAPI app, and the
# second overwrites the globals while the first's lifespan keeps running —
# two apps, one orphaned. threading.Lock (get_app is sync) with a
# double-checked fast path so warm calls pay no lock cost.
_app_init_lock = threading.Lock()

app = None

# Direct engine handle for the shutdown prefix-cache flush. Set by model
# load paths that hold a single primary engine; when unset, the shutdown
# helper falls back to the runtime save path (config/engine-pool lookup).
_engine = None


async def _shutdown_save_prefix_cache() -> None:
    """Flush the prefix cache to disk during lifespan shutdown.

    The engine flush can take seconds (multi-GB snapshot writes), so the
    engine call runs on a worker thread via ``asyncio.to_thread`` — a
    direct call would block the event loop and stall connection drains.
    """
    engine = globals().get("_engine")
    if engine is None or not callable(getattr(engine, "save_cache_to_disk", None)):
        # No direct handle — resolve through config / engine pool. This
        # part is async (pool lookups); the flush itself still runs on a
        # worker thread below.
        from .config import get_config
        from .runtime.cache import _get_engine

        engine = await _get_engine(get_config())
        if engine is None or not callable(getattr(engine, "save_cache_to_disk", None)):
            return
    from .runtime.cache import (
        _call_save_cache_to_disk,
        _make_should_abort,
        _shutdown_budget_sec,
        get_cache_dir,
    )

    def _flush():
        d = get_cache_dir()
        budget = _shutdown_budget_sec()
        should_abort = _make_should_abort(budget) if budget > 0 else None
        return _call_save_cache_to_disk(engine, d, should_abort)

    try:
        await asyncio.to_thread(_flush)
    except Exception as e:
        logger.warning(
            "shutdown prefix cache save failed (non-fatal): %s", e, exc_info=True
        )


# Module-level server state — cli_serve.py reads/writes these directly
_api_key: str | None = None
# #1381 strict auth: set from --strict-auth / FUSION_MLX_STRICT_AUTH /
# settings.json auth.strict. Refuses to boot without an API key.
_strict_auth: bool = False
# Staged single-model request from ``serve --model <X>``. ``load_model``
# populates this before uvicorn starts; ``Server._startup`` loads + registers
# the engine into the pool once the pool exists. None on the multi-model
# ``--model-dir`` path (which discovers into the pool directly).
_pending_single_model: dict | None = None
# Effective parser state - cli_serve / model_auto_config set these from explicit
# --tool-call-parser / --reasoning-parser flags OR auto-detect. routes_internal.
# models reads them to surface LIVE parsers on /v1/models (not just static
# alias-profile defaults). embedding_model_locked pins the embed model.


def _sync_config() -> None:
    # Propagate CLI-staged api_key to ServerConfig + admin.auth.
    # Other fields (sampling, gc_control, etc.) are written directly
    # to ServerConfig by cli_serve — no longer staged through globals (#50).
    try:
        from .config import get_config

        cfg = get_config()
        cfg.api_key = _api_key
    except Exception:
        logger.warning("_sync_config: failed to set api_key on config", exc_info=True)
    if _api_key:
        try:
            from .admin.auth import set_api_key

            set_api_key(_api_key)
        except Exception:
            logger.debug("set_api_key propagation failed (non-fatal)", exc_info=True)


def configure_logging(log_level: str) -> str:
    """Configure console logging and return the level name for uvicorn.

    Delegates to ``fusion_mlx.logging_config.configure_logging`` (colored
    stderr output, request-id filter, admin-polling access-log suppression,
    third-party noise taming) while preserving the released
    ``-> str`` contract that cli_serve relies on when wiring uvicorn.

    OP-1 (#0907 audit): ``FUSION_LOG_JSON=1`` switches the console formatter
    to the JSON structured formatter so a log aggregator (Loki/ELK/Datadog)
    can ingest records without regex parsing. Default stays the colored
    human-readable formatter for local dev.
    """
    import os

    from .logging_config import configure_logging as _configure_logging

    _json = os.environ.get("FUSION_LOG_JSON", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    _configure_logging(
        level=log_level,
        format_style="json" if _json else "standard",
        # Disable ANSI colors under JSON — color codes corrupt structured
        # parsers. Keep colors for the default human-readable stream.
        colored=not _json,
    )
    return log_level.upper()


def _boot_api_key(argv_api_key: str | None = None) -> str | None:
    global _api_key

    # Staging helper only (argv > staged module global > env): keeps the
    # bearer out of argv/ps for env-only sidecars. Env/settings policy
    # lives in config_seam / fusion_core.config (#1439).
    if argv_api_key:
        return argv_api_key
    if _api_key:
        return _api_key
    from .config_seam import env_api_key

    return env_api_key() or None


def _resolve_strict_auth(cli_value: bool = False) -> bool:
    # Mirrors _boot_api_key's staging: cli_serve sets the module global
    # before Server.__init__, which then enforces it once the effective key is
    # known. The CLI flag wins over env, which wins over settings.json.
    global _strict_auth
    from .middleware.auth import strict_auth_requested

    if cli_value:
        _strict_auth = True
    return _strict_auth or strict_auth_requested()


def _effective_api_key(
    argv_key: str | None = None,
    settings_key: str | None = None,
) -> tuple[str | None, str]:
    # Single source of truth for the startup key priority:
    #   CLI --api-key  >  settings.json auth.api_key
    # ``_boot_api_key`` folds CLI + the INTERNAL sidecar env transport into
    # the module global before ``Server.__init__`` runs, so callers may pass
    # that global as ``argv_key`` (the operator-provided key). Returns
    # ``(key, source)`` where source is one of ``"cli"`` / ``"env"`` /
    # ``"settings"`` / ``"none"`` for the startup log line. The env tier is
    # internal transport only since #1492 (share/sidecar anti-argv-leak) —
    # NOT an operator convention; reads go through config_seam (#1439).
    from .config_seam import env_api_key

    if argv_key:
        if settings_key and settings_key != argv_key:
            logger.warning(
                "api_key from cli overrides settings.json auth.api_key "
                "(they differ); clients sending the settings.json key "
                "will get 401"
            )
        return argv_key, "cli"
    env_key = env_api_key()
    if env_key:
        if settings_key and settings_key != env_key:
            logger.warning(
                "api_key from env (FUSION_MLX_API_KEY) overrides "
                "settings.json auth.api_key (they differ); clients "
                "sending the settings.json key will get 401"
            )
        return env_key, "env"
    if settings_key:
        return settings_key, "settings"
    return None, "none"


def _log_key_provenance(
    effective_key: str | None, key_source: str, settings_key: str | None
) -> None:
    # #2081: the bare "source=cli configured=True" line left operators
    # guessing which key callers must present — an 11-hour gateway 401 was
    # diagnosed only by binary search over configs. Log a sha256[:8]
    # fingerprint (never the key) so caller configs can be matched against
    # server logs, and warn loudly when auth is enforced via a cli/env key
    # while settings.json carries null/empty — the exact drift shape that
    # caused the outage.
    key_fp = "none"
    if effective_key:
        key_fp = hashlib.sha256(effective_key.encode()).hexdigest()[:8]
    if key_source in ("cli", "env") and not settings_key:
        logger.warning(
            "auth: settings.json auth.api_key is null/empty but auth is "
            "enforced via the %s key (sha256_8=%s); callers configured "
            "with any other key will get 401 — align caller configs or "
            "set settings.json auth.api_key",
            key_source,
            key_fp,
        )
    logger.info(
        "auth: effective api_key source=%s configured=%s key_sha256_8=%s",
        key_source,
        bool(effective_key),
        key_fp,
    )


_cors_origins: list[str] | None = None
_cors_mounted: bool = False


def _existing_key_candidates(settings_path: Path) -> list[str]:
    # Collect every location a key may legally live in across the schemas
    # seen in the wild: the released flat Settings model ("api_key"), the
    # legacy top-level "auth" dict, and global_settings.auth. A non-empty
    # value in any of these means the operator already has a key — first-run
    # generation must not fire, and (below) the file must not be rewritten.
    try:
        data = json.loads(settings_path.read_text())
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    candidates = []
    flat = data.get("api_key")
    if isinstance(flat, str) and flat:
        candidates.append(flat)
    for holder_key in ("auth", "global_settings"):
        holder = data.get(holder_key)
        if not isinstance(holder, dict):
            continue
        if holder_key == "global_settings":
            holder = holder.get("auth")
            if not isinstance(holder, dict):
                continue
        key = holder.get("api_key")
        if isinstance(key, str) and key:
            candidates.append(key)
    return candidates


def _bootstrap_first_run_key(
    settings: Any,
    settings_dir: Path,
) -> tuple[str | None, str]:
    # #1965: with no key from any source and no explicit anonymous override,
    # generate one, persist it to settings.json, and log it once. Returns
    # (key, source); (None, "none") when generation is skipped (anonymous
    # override set or persistence unavailable → caller keeps prior behavior).
    # Anonymous mode also consumes stale managed bootstrap so it cannot
    # unexpectedly rotate credentials on the next authenticated launch.
    bootstrap_env = os.environ.get("FUSION_MLX_BOOTSTRAP_AUTH_FILE", "").strip()
    bootstrap_path = (
        Path(bootstrap_env) if bootstrap_env else settings_dir / "bootstrap-auth.json"
    )
    if os.environ.get("FUSION_ALLOW_ANONYMOUS", "").strip():
        from .auth_bootstrap import consume_bootstrap_api_key

        consume_bootstrap_api_key(bootstrap_path)
        return None, "none"
    settings_path = settings_dir / "settings.json"
    if bootstrap_path.exists() or bootstrap_env:
        from .auth_bootstrap import consume_bootstrap_api_key, persist_api_key

        managed_key = consume_bootstrap_api_key(bootstrap_path)
        if settings.api_key:
            logger.info(
                "auth: explicit API key takes precedence; removed stale managed bootstrap"
            )
            return None, "none"
        if managed_key is None:
            raise RuntimeError("auth: managed bootstrap is missing a valid API key")
        if existing_key := _existing_key_candidates(settings_path):
            if managed_key not in existing_key:
                logger.warning("auth: managed bootstrap replaces an existing local key")
        settings.api_key = managed_key
        persist_api_key(settings_path, managed_key)
        return managed_key, "managed"
    existing = _existing_key_candidates(settings_path)
    if existing:
        # A key exists under a schema Settings.load does not map (legacy
        # top-level auth.api_key). Generating a new one here would lock out
        # every client still reading the old location, and persisting via
        # Settings.save would flatten the file and drop the legacy blocks
        # (model_settings included). Leave the file untouched.
        logger.info(
            "auth: existing API key found in %s under a legacy schema; "
            "skipping first-run generation",
            settings_path,
        )
        return None, "none"
    generated = secrets.token_urlsafe(32)
    settings.api_key = generated
    try:
        from .auth_bootstrap import persist_api_key

        persist_api_key(settings_path, generated)
    except Exception:
        # Fail visibly: an unpersisted generated key would lock the operator
        # out on restart with no way to recover it.
        logger.error(
            "auth: failed to persist generated API key to settings.json"
            " — refusing to serve with an unrecoverable key",
            exc_info=True,
        )
        raise
    logger.info(
        "auth: generated first-run API key and wrote %s — clients must send "
        "it as 'Authorization: Bearer <key>'. Set FUSION_ALLOW_ANONYMOUS=true "
        "to serve unauthenticated instead (dev/test only).",
        settings_path,
    )
    return generated, "generated"


class _SpecAlignedCORSMiddleware(CORSMiddleware):
    """L-02 spec-aligned preflight rejection envelope.

    Overrides stock Starlette ``400 Disallowed CORS origin`` with
    ``200 OK`` + no ``Access-Control-Allow-Origin`` + ``Vary: Origin``.
    Browsers block either way (ACAO absent is the only browser-observable
    signal), but the 200+missing-header shape is cleaner in devtools and
    avoids reverse-proxy operators reading a 4xx as "upstream unhealthy".
    Same 200-not-400 shape applies to disallowed-method preflights.

    Wide-open ``*`` default stance (#52) is untouched — this only
    changes the rejection branch when an explicit allowlist is set.
    """

    def preflight_response(self, request_headers):  # type: ignore[override]
        from starlette.responses import PlainTextResponse

        requested_origin = request_headers["origin"]
        requested_method = request_headers["access-control-request-method"]
        requested_headers = request_headers.get("access-control-request-headers")

        headers = dict(self.preflight_headers)
        headers["Vary"] = "Origin"
        failures = []

        if self.is_allowed_origin(origin=requested_origin):
            if self.preflight_explicit_allow_origin:
                headers["Access-Control-Allow-Origin"] = requested_origin
        else:
            failures.append("origin")
            headers.pop("Access-Control-Allow-Origin", None)

        if requested_method not in self.allow_methods:
            failures.append("method")

        if self.allow_all_headers and requested_headers is not None:
            headers["Access-Control-Allow-Headers"] = requested_headers
        elif requested_headers is not None:
            for header in [h.lower() for h in requested_headers.split(",")]:
                if header.strip() not in self.allow_headers:
                    failures.append("headers")
                    break

        if failures:
            logger.debug(
                "CORS preflight rejected (spec-aligned 200): failures=%s origin=%s method=%s",
                failures,
                requested_origin,
                requested_method,
            )
            return PlainTextResponse("OK", status_code=200, headers=headers)

        return PlainTextResponse("OK", status_code=200, headers=headers)


def _resolve_cors_origins(cors_origins) -> list[str] | None:
    # Returns the resolved origin allowlist. Distinguishes three states:
    #   None  → unset (caller falls back to wildcard ``*``)
    #   []    → fail-closed: env was set to whitespace-only CSV (operator
    #           templating bug, e.g. ``" , ,, "``); mount NO middleware so
    #           preflight 405s — the operator-visible signal (#758 3da8230)
    #   [...]  → explicit allowlist
    import os

    if cors_origins:
        origins = [o.strip() for o in cors_origins if o and o.strip()]
        if origins:
            return origins
        return []  # CLI passed whitespace-only → fail-closed
    env_raw = os.environ.get("FUSION_MLX_CORS_ALLOW_ORIGINS", "")
    if env_raw.strip():
        origins = [o.strip() for o in env_raw.split(",") if o.strip()]
        if origins:
            return origins
        return []  # env whitespace-only CSV → fail-closed
    return None


def _resolve_cors_methods() -> list[str]:
    # Narrowed default (POST, GET, OPTIONS) replaces the prior wide-open
    # ``["*"]`` so disallowed-method preflights reject with a 200 + no echo
    # (L-02). Override via FUSION_MLX_CORS_ALLOW_METHODS env CSV. ``*``
    # in the env value expands to all methods.
    import os

    env_raw = os.environ.get("FUSION_MLX_CORS_ALLOW_METHODS", "").strip()
    if env_raw:
        methods = [m.strip().upper() for m in env_raw.split(",") if m.strip()]
        if methods:
            return methods
        # env present but parsed to empty list (e.g. " , ,, ") — operator
        # templating bug. Warn and fall back rather than silently broadening
        # back to the default (#675).
        logger.warning(
            "FUSION_MLX_CORS_ALLOW_METHODS parsed to an empty list — "
            "falling back to default POST,GET,OPTIONS. Check the env "
            "value for a templating bug."
        )
    return ["POST", "GET", "OPTIONS"]


# F-091 narrowed default header allowlist for the env-driven CORS path.
# The legacy ``--cors-origins`` CLI path keeps ``["*"]`` (back-compat).
_DEFAULT_CORS_HEADERS_ENV = ["content-type", "authorization", "x-rapid-mlx-internal"]


def _resolve_cors_headers(env_path: bool) -> list[str]:
    # ``FUSION_MLX_CORS_ALLOW_HEADERS`` env CSV overrides the default.
    # Env unset:
    #   - env-driven path (#675 F-091) → narrowed default header allowlist
    #   - legacy CLI path → wide-open ``["*"]`` (back-compat contract)
    # Env present + non-empty → parsed list. Env present + empty → warn +
    # fall back to the path-appropriate default (#675).
    import os

    default = _DEFAULT_CORS_HEADERS_ENV if env_path else ["*"]
    env_raw = os.environ.get("FUSION_MLX_CORS_ALLOW_HEADERS", "").strip()
    if env_raw:
        headers = [h.strip().lower() for h in env_raw.split(",") if h.strip()]
        if headers:
            return headers
        logger.warning(
            "FUSION_MLX_CORS_ALLOW_HEADERS parsed to an empty list — "
            "falling back to default. Check the env value for a "
            "templating bug."
        )
    return default


def _resolve_cors_max_age() -> int:
    # ``FUSION_MLX_CORS_MAX_AGE`` env (seconds). Bad/empty → warn + default
    # 3600. Default 3600 replaces Starlette's silent 600 so preflight results
    # cache longer and reduce OPTIONS traffic (#675).
    import os

    env_raw = os.environ.get("FUSION_MLX_CORS_MAX_AGE", "").strip()
    if env_raw:
        try:
            value = int(env_raw)
            if value < 0:
                raise ValueError("negative max-age")
            return value
        except ValueError:
            logger.warning(
                "FUSION_MLX_CORS_MAX_AGE=%r is not a non-negative integer — "
                "falling back to default 3600.",
                env_raw,
            )
    return 3600


def _resolve_cors_credentials(origins: list[str] | None) -> bool:
    # ``FUSION_MLX_CORS_ALLOW_CREDENTIALS`` env opts credentials in. Default
    # False (#675: reverses #641's ``bool(_cors_origins)`` which auto-enabled
    # credentials on any explicit origin). Wildcard ``["*"]`` origins force
    # False per the fetch spec (``ACAO: *`` + credentials is illegal).
    import os

    if origins == ["*"]:
        return False
    env_raw = os.environ.get("FUSION_MLX_CORS_ALLOW_CREDENTIALS", "").strip().lower()
    if env_raw in ("true", "1", "yes", "on"):
        return True
    if env_raw in ("false", "0", "no", "off"):
        return False
    return False


def configure_cors_from_env(cors_origins=None, cli_origins=None):
    # ``cli_origins`` is the legacy Rapid-MLX kwarg; accept it as an alias
    # so callers/tests using the old contract still resolve correctly.
    # ``cli_origins`` non-None marks the legacy CLI path which keeps the
    # wide-open ``["*"]`` header default; the env-driven path (cors_origins
    # None and cli_origins None) gets the F-091 narrowed header default.
    if cors_origins is None and cli_origins is not None:
        cors_origins = cli_origins
    env_path = cli_origins is None and cors_origins is None
    global _cors_origins, _cors_mounted
    _cors_origins = _resolve_cors_origins(cors_origins)
    if _cors_origins:
        logger.info("CORS origins pinned to: %s", ", ".join(_cors_origins))
    elif _cors_origins == []:
        logger.warning(
            "CORS origins set to whitespace-only CSV — fail-closed "
            "(no CORS middleware, preflight will 405). Check "
            "FUSION_MLX_CORS_ALLOW_ORIGINS for a templating bug."
        )
    else:
        logger.debug("CORS origins defaulting to wildcard '*'")
    _mount_cors_middleware(env_path=env_path)
    return _cors_origins


def _mount_cors_middleware(env_path: bool = False):
    # Mount the spec-aligned CORS middleware onto the module-global app.
    # Idempotent: skip if already mounted this process. Relocated here from
    # ``Server._create_app`` so CORS config applied via configure_cors_from_env
    # (the test-harness + cli path) takes effect without re-building the app.
    # ``env_path`` selects the F-091 narrowed header default (env origins)
    # vs the legacy wide-open ``["*"]`` default (CLI origins).
    global _cors_mounted
    if _cors_mounted:
        return
    if app is None:
        logger.debug("CORS mount deferred — module-global app not built yet")
        return
    # Fail-closed: empty-CSV origins → mount nothing (preflight 405s).
    if _cors_origins == []:
        _cors_mounted = True
        return
    # P2-25 (#0909 audit): default CORS origins to localhost only — not
    # ["*"]. fusion-mlx is local-first on 127.0.0.1; wildcard origins allow
    # any website to cross-origin call the API (DNS rebinding, malicious
    # browser tab). Override via FUSION_MLX_CORS_ALLOW_ORIGINS env or
    # --cors-origins CLI when remote access is needed.
    if _cors_origins:
        cors_origins = _cors_origins
        cors_origin_regex = None
    else:
        cors_origins = []
        # Starlette does exact-string matching on allow_origins, so
        # http://localhost:3000 would not match. Use a regex to cover
        # any localhost/loopback port.
        cors_origin_regex = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"
    cors_methods = _resolve_cors_methods()
    cors_headers = _resolve_cors_headers(env_path=env_path)
    cors_credentials = _resolve_cors_credentials(_cors_origins)
    cors_max_age = _resolve_cors_max_age()
    app.add_middleware(
        _SpecAlignedCORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=cors_origin_regex,
        allow_methods=cors_methods,
        allow_headers=cors_headers,
        allow_credentials=cors_credentials,
        max_age=cors_max_age,
    )
    _cors_mounted = True
    logger.debug(
        "CORS middleware mounted (spec-aligned): origins=%s methods=%s "
        "headers=%s credentials=%s max_age=%s",
        cors_origins,
        cors_methods,
        cors_headers,
        cors_credentials,
        cors_max_age,
    )


def register_audio_routes_if_enabled(*args, **kwargs):
    pass


def _runtime_base_info(pool) -> dict[str, Any]:
    # Issue #104: base-binding runtime info for Fusion-Model-Hub. Exposes MLX
    # capabilities (Metal, quant formats, GPU) so ecosystem components verify
    # the base before model operations. Honest about mlx limits: gpu_cores and
    # metal_family are NOT reported by mx.device_info, so they stay None rather
    # than fabricated. max_context_length is model-dependent, not a constant.
    try:
        import mlx.core as mx

        metal_available = bool(mx.metal.is_available())
        di = mx.device_info() if metal_available else {}
    except Exception:
        logger.debug("base info: mlx probe failed", exc_info=True)
        metal_available = False
        di = {}
    mem_bytes = di.get("memory_size", 0) if isinstance(di, dict) else 0
    compatible: list[str] = []
    if pool is not None:
        try:
            compatible = list(pool.get_loaded_model_ids())
        except Exception:
            logger.debug("base info: get_loaded_model_ids failed", exc_info=True)
    return {
        "version": __version__,
        "metal_available": metal_available,
        "metal_family": None,
        "kv_cache_supported": True,
        "quantization_formats": [
            "mxfp4",
            "mxfp8",
            "mixed_3_4",
            "quant2",
            "quant2_all",
        ],
        "max_context_length": None,
        "gpu_info": {
            "chip_name": di.get("device_name") if isinstance(di, dict) else None,
            "gpu_cores": None,
            "memory_gb": round(mem_bytes / 1e9, 1) if mem_bytes else None,
        },
        "compatible_models": compatible,
    }


_NODE_PLATFORM_CACHE: str | None = None


def _node_platform() -> str:
    """Cached platform tag for this node (#365).

    Detected once per process via ``cluster.platform.detect_platform`` and
    cached so repeated snapshots don't re-probe torch.cuda.
    """
    global _NODE_PLATFORM_CACHE
    if _NODE_PLATFORM_CACHE is None:
        from .cluster.platform import detect_platform

        _NODE_PLATFORM_CACHE = str(detect_platform())
        logger.info("node platform: %s", _NODE_PLATFORM_CACHE)
    return _NODE_PLATFORM_CACHE


def _node_load_snapshot(pool, config) -> dict[str, Any]:
    # Issue #264: node-level load snapshot for Multi-Node cluster routing.
    # Reuses pool.get_status() + ServerMetrics + psutil; adds system memory
    # and node identity so a Cluster Manager can do load-aware routing in
    # one call. Apple Silicon unified memory => memory.* is the model budget.
    import socket

    metrics = get_server_metrics().to_dict()
    host = getattr(config, "bind_host", None) or getattr(config, "host", "127.0.0.1")
    port = getattr(config, "bind_port", None) or getattr(config, "port", 0)
    try:
        hostname = socket.gethostname()
    except Exception:
        logger.debug("node load: gethostname failed", exc_info=True)
        hostname = host
    node_id = f"{hostname}:{port}"

    mem_total = mem_avail = mem_used = 0
    available_percent = 0.0
    try:
        import psutil

        vm = psutil.virtual_memory()
        mem_total = vm.total
        mem_avail = vm.available
        mem_used = vm.used
        available_percent = round(mem_avail / mem_total * 100, 1) if mem_total else 0.0
    except Exception:
        logger.debug("node load: psutil virtual_memory failed", exc_info=True)

    models: list[dict[str, Any]] = []
    current_model_memory = 0
    final_ceiling = None
    if pool is not None:
        try:
            status = pool.get_status()
            current_model_memory = status.get("current_model_memory", 0)
            final_ceiling = status.get("final_ceiling")
            for m in status.get("models", []):
                models.append(
                    {
                        "id": m.get("id"),
                        "loaded": bool(m.get("loaded")),
                        "is_loading": bool(m.get("is_loading")),
                        "resident_bytes": m.get("estimated_size", 0),
                    }
                )
        except Exception:
            logger.debug("node load: pool.get_status failed", exc_info=True)

    can_load = mem_avail
    if final_ceiling:
        can_load = max(0, final_ceiling - current_model_memory)

    logger.debug(
        "node load snapshot: active=%d models_loaded=%d mem_avail=%d can_load=%d",
        metrics.get("active_requests", 0),
        sum(1 for m in models if m["loaded"]),
        mem_avail,
        can_load,
    )
    return {
        "node_id": node_id,
        "host": host,
        "port": port,
        "platform": _node_platform(),
        "uptime_seconds": round(metrics.get("uptime_seconds", 0.0), 3),
        "active_requests": metrics.get("active_requests", 0),
        "memory": {
            "total_bytes": mem_total,
            "available_bytes": mem_avail,
            "used_bytes": mem_used,
            "available_percent": available_percent,
        },
        "models": models,
        "capacity": {
            "free_memory_bytes": mem_avail,
            "can_load_estimate_bytes": can_load,
        },
        "throughput": {
            "avg_prefill_tps": round(metrics.get("avg_prefill_tps", 0.0), 3),
            "avg_generation_tps": round(metrics.get("avg_generation_tps", 0.0), 3),
        },
    }


def load_embedding_model(*args, **kwargs):
    raise NotImplementedError(
        "Use POST /v1/embeddings with a model already loaded in the pool. "
        "Load an embedding model via POST /v1/chat/completions or the CLI "
        "'fusion load <model>' first. See GET /v1/models for available models."
    )


def get_max_context_window(model_id: str) -> int | None:
    """Return the configured max context window for a model, or None if unset."""
    srv = get_server()
    if srv is None:
        return None
    return getattr(srv.config, "max_context_window", None)


def get_embedding_max_length(model_id: str, max_length: int | None) -> int | None:
    """Resolve per-request embedding token cap.

    Priority: request override > configured context window > None (model resolves).
    """
    if max_length is not None:
        return max_length
    return get_max_context_window(model_id)


def get_app():
    global _server_instance, app
    # AS-11 (#0907 audit): double-checked lock so the first-call Server()
    # construction is serialized — two concurrent callers cannot both
    # build a Server/FastAPI app and orphan one. Warm calls skip the lock.
    if _server_instance is None:
        with _app_init_lock:
            if _server_instance is None:
                # #1299: build from the get_config() singleton, not a fresh
                # ServerConfig(). serve_command stages CLI/settings state
                # (profile, memory tier, the #1288 cache section) onto the
                # singleton BEFORE load_model triggers this construction; a
                # fresh ServerConfig() threw all of it away, so pool-loaded
                # engines booted defaults (1GiB pure-memory prefix cache)
                # while the single-model engine got the real settings.
                from .config import get_config

                _server_instance = Server(get_config())
    if app is None:
        app = _server_instance.app
    return app


def _estimate_single_model_size(model_path: str) -> int:
    # #1194: on-disk weight estimate for the single-model boot gate.
    # ``serve --model <alias>`` passes a bare HF repo id here — the
    # estimate needs the local snapshot dir, so on failure retry the
    # hub-cache layouts before giving up. A silent 0 both bypasses the
    # budget gate and undercounts tier_resident_bytes.
    import os as _os
    from pathlib import Path as _Path

    from .pool.model_discovery import estimate_model_size

    try:
        return int(estimate_model_size(_Path(model_path)))
    except Exception:  # noqa: BLE001
        pass
    _cands: list[_Path] = []
    if "/" in model_path:
        _norm = model_path.replace("/", "--")
        _bases = [
            _Path.home() / ".fusion-mlx" / "models",
            _Path.home() / ".cache" / "huggingface" / "hub",
        ]
        _hf_home = _os.environ.get("HF_HOME")
        if _hf_home:
            _bases.insert(0, _Path(_hf_home))
        for _base in _bases:
            _cands.extend((_base / f"models--{_norm}").glob("snapshots/*"))
    for _c in _cands:
        try:
            return int(estimate_model_size(_c))
        except Exception:  # noqa: BLE001
            continue
    logger.warning(
        "tier budget: size estimate failed for %s; budget check skipped "
        "and tier accounting will undercount",
        model_path,
    )
    return 0


def _resolve_single_model_path(name: str) -> str:
    # Resolve a model name to a loadable path/id. Reuses the fusion-mlx
    # model-discovery advantage: a bare name like ``Qwen3.6-27B-mxfp8``
    # resolves to a local model directory under the standard model dirs
    # instead of falling through to a HuggingFace lookup that 404s (the
    # released ``serve --model Qwen3-4B-Q4_K_M`` form). Exact aliases,
    # slash-names (HF repos), and existing local paths pass through.
    from .model_aliases import resolve_model

    resolved = resolve_model(name)
    if Path(resolved).exists():
        return resolved
    home = Path.home()
    # A slash-name is not proof the model is remote: an alias can map a bare
    # name to an HF repo id that is already mirrored locally (plain dir or
    # models--* snapshot layout). Probe the local store for both forms of the
    # id before giving up — the early "/" return used to skip these checks
    # and send already-cached models into a doomed HF fetch (401/404).
    local_ids = [resolved]
    if "/" in resolved:
        local_ids.append(resolved.replace("/", "--"))
    for local_id in local_ids:
        for cand in (
            home / ".fusion-mlx" / "models" / "mlx-community" / local_id,
            home / ".fusion-mlx" / "models" / local_id,
        ):
            if cand.exists():
                return str(cand)
    hf_cache = home / ".cache" / "huggingface" / "hub"
    for local_id in local_ids:
        for base in (hf_cache, home / ".fusion-mlx" / "models"):
            if not base.exists():
                continue
            for snap in (base / f"models--{local_id}").glob("snapshots/*"):
                return str(snap)
    return resolved


def load_model(
    model_name: str,
    scheduler_config=None,
    stream_interval: int = 1,
    max_tokens: int | None = None,
    gpu_memory_utilization: float = 0.90,
    cloud_model: str | None = None,
    cloud_threshold: int = 20000,
    cloud_api_base: str | None = None,
    cloud_api_key: str | None = None,
    served_model_name: str | None = None,
    mtp: bool = False,
    *,
    cloud_consent: bool = False,
    max_tokens_is_explicit: bool | None = None,
    force_text: bool = False,
    force_hybrid: bool = False,
    no_hybrid: bool = False,
    force_spec_decode: bool = False,
    no_spec_decode: bool = False,
    force_openai_harmony_streaming: bool = False,
    no_openai_harmony_streaming: bool = False,
    lora_path: str | None = None,
    trust_remote_code: bool = False,
):
    # ``serve --model <X>`` single-model entry. The migration left this as a
    # NotImplementedError stub, which broke even full local paths. We stage the
    # resolved model + scheduler config on a module global; ``Server._startup``
    # loads + registers the engine into the pool once the pool exists (it is
    # created in the lifespan, after this call). Routes then resolve the engine
    # through the pool like the multi-model ``--model-dir`` path.
    global _pending_single_model

    resolved = _resolve_single_model_path(model_name)
    from .config import get_config

    cfg = get_config()
    cfg.model_path = resolved
    cfg.model_name = served_model_name or resolved
    if not cfg.model_alias:
        cfg.model_alias = model_name
    # #1301: the SchedulerConfig built by serve_command (with the
    # settings.json cache section already applied) is THE scheduler config.
    # Publish it on the singleton so every reader — runtime/cache.py, the
    # admin surface, the OpenAI request semaphore — sees the values the
    # engine pool will actually run with, instead of a second default
    # instance.
    if scheduler_config is not None:
        cfg.scheduler = scheduler_config
        logger.info(
            "scheduler config published to singleton: ssd_dir=%s "
            "hot_cache_max=%s max_num_seqs=%s",
            getattr(scheduler_config, "paged_ssd_cache_dir", None),
            getattr(scheduler_config, "hot_cache_max_size", None),
            getattr(scheduler_config, "max_num_seqs", None),
        )
    # Wire CLI cloud args into the ServerConfig so Server._startup actually
    # constructs the CloudRouter. Previously these were staged in
    # _pending_single_model but never consumed — --cloud-model enabled
    # nothing and the RT-12 consent gate was unreachable in the live serve
    # path (#0917 flag audit).
    if cloud_model:
        cfg.cloud_router_enabled = True
        cfg.cloud_router_model = cloud_model
        cfg.cloud_router_threshold = cloud_threshold
        cfg.cloud_router_api_key = cloud_api_key
        if cloud_api_base:
            cfg.cloud_router_api_base = cloud_api_base
    _pending_single_model = {
        "model_path": resolved,
        "original_name": model_name,
        "stream_interval": stream_interval,
        "served_model_name": served_model_name,
        "mtp": mtp,
        "force_text": force_text,
        "force_hybrid": force_hybrid,
        "no_hybrid": no_hybrid,
        "force_spec_decode": force_spec_decode,
        "no_spec_decode": no_spec_decode,
        "gpu_memory_utilization": gpu_memory_utilization,
        "cloud_model": cloud_model,
        "cloud_threshold": cloud_threshold,
        "cloud_api_base": cloud_api_base,
        "cloud_api_key": cloud_api_key,
        "cloud_consent": cloud_consent,
        "max_tokens": max_tokens,
        "max_tokens_is_explicit": max_tokens_is_explicit,
        "lora_path": lora_path,
        "trust_remote_code": trust_remote_code,
    }
    # Ensure the singleton Server + app exist so _startup will pick up the
    # staged model when uvicorn starts the lifespan.
    get_app()
    # Stamp cloud args on the LIVE Server instance's config too. get_app()
    # passes the singleton (#1299) so this is usually the same object, but a
    # Server built with its own ServerConfig must still see them (#0917 flag
    # audit: --cloud-model was staged but never consumed by _startup).
    inst = globals().get("_server_instance")
    if inst is not None and scheduler_config is not None:
        # #1301: _startup builds the EnginePool from inst.config, so stamp the
        # serve-built object here too — a private ServerConfig would otherwise
        # leave the pool on its own default scheduler config while the single
        # model ran the settings.json one.
        inst.config.scheduler = scheduler_config
    if inst is not None and (cloud_model or cloud_consent):
        icfg = inst.config
        if cloud_model:
            icfg.cloud_router_enabled = True
            icfg.cloud_router_model = cloud_model
            icfg.cloud_router_threshold = cloud_threshold
            icfg.cloud_router_api_key = cloud_api_key
            if cloud_api_base:
                icfg.cloud_router_api_base = cloud_api_base
        if cloud_consent:
            icfg.cloud_fallback_consent = True
    _sync_config()
    logger.info(
        "load_model: staged single model %s (resolved=%s, served=%s)",
        model_name,
        resolved,
        cfg.model_name,
    )


def resolve_model_id(model_id: str) -> str:
    # "default" delegates to resolve_model("default") so the API path
    # (chat/completions) honors the same settings.json default_model →
    # auto-detect chain as CLI serve (optimization-0914 item 7). Without this,
    # API requests with model="default" fell through to the stale static
    # DEFAULT_ALIASES["default"] entry, which can point at a model not on disk.
    # Falls back to the static alias only when the dynamic resolver cannot
    # decide (ambiguous cache) AND the static target actually exists.
    if model_id == "default":
        try:
            from .model_aliases import resolve_model

            dyn = resolve_model("default")
            logger.info("resolve_model_id(default) -> dynamic: %s", dyn)
            return dyn
        except ValueError:
            # Ambiguous auto-detect + no settings default_model: try the
            # static alias only if its target is actually on disk.
            from .config import DEFAULT_ALIASES

            static = DEFAULT_ALIASES.get("default")
            if static:
                from pathlib import Path

                home = Path.home()
                for cand in (
                    home / ".fusion-mlx" / "models" / static.replace("/", "--"),
                    home / ".fusion-mlx" / "models" / static.replace("/", "_"),
                ):
                    if cand.exists():
                        logger.info(
                            "resolve_model_id(default) -> static fallback: %s",
                            static,
                        )
                        return static
            raise
    from .config import DEFAULT_ALIASES

    resolved = DEFAULT_ALIASES.get(model_id)
    if resolved:
        return resolved
    # #1290: consult the dynamic alias registry (aliases.json) too. The API
    # path only read the static DEFAULT_ALIASES table, so an alias id such as
    # "qwen3.5-9b-4bit" 404'd even though /v1/models lists it. resolve_model
    # returns the input unchanged for exact HF ids and raises ValueError for
    # path-like ids outside the allowed model dirs — fall back to the raw id
    # in both cases.
    try:
        from .model_aliases import resolve_model

        dyn = resolve_model(model_id)
    except Exception as e:
        logger.debug("resolve_model_id(%s): alias lookup failed: %s", model_id, e)
        dyn = model_id
    if dyn and dyn != model_id:
        # model-dir discovery registers pool entries under directory names
        # (e.g. "kimi-linear-48b-a3b-4bit"); the dynamic alias resolver can
        # rewrite such a request to the model's HF repo id from its config,
        # which is NOT a registry key in a model-dir (non-HF-cache) layout.
        # The request then 404s even though the exact directory-name entry
        # exists. If the alias target is not a discovered entry but the raw
        # id is, keep the raw id.
        pool = _server_state.get("engine_pool")
        if pool is not None and hasattr(pool, "list_models"):
            try:
                discovered = set(pool.list_models())
            except Exception:
                discovered = set()
            if model_id in discovered and dyn not in discovered:
                logger.info(
                    "resolve_model_id(%s): alias %s not discovered, "
                    "keeping directory-name entry",
                    model_id,
                    dyn,
                )
                return model_id
        logger.info("resolve_model_id(%s) -> alias: %s", model_id, dyn)
        return dyn
    # Only strip known provider prefixes — preserve HF paths
    for prefix in ["fusion-mlx/", "fusion/"]:
        if model_id.startswith(prefix):
            return model_id[len(prefix) :]
    return model_id


def resolve_unload_key(pool, model_id: str) -> str:
    # #1351: the unload path must probe the same registry key the load path
    # used. get_engine resolves repo-id / bare-name / path spellings through
    # EnginePool._resolve_hf_repo_id, so an unload that only swapped "/" for
    # "--" missed bare names ("Qwen3.5-9B-4bit" ->
    # "mlx-community--Qwen3.5-9B-4bit") and reported on an entry that never
    # held the engine. Falls back to the legacy slash->hyphen probe for
    # duck-typed test pools without resolve_registry_key.
    resolve = getattr(pool, "resolve_registry_key", None)
    if callable(resolve):
        try:
            key = resolve(model_id)
        except Exception:
            logger.debug(
                "unload: registry-key resolve failed for %s", model_id, exc_info=True
            )
            key = None
        # Duck-typed pools (tests) may auto-create a non-str attribute; only a
        # real key string is accepted.
        if isinstance(key, str) and key:
            if key != model_id:
                logger.debug("unload: registry key %s -> %s", model_id, key)
            return key
    if pool.get_entry(model_id) is not None:
        return model_id
    if "/" in model_id:
        hyphen = model_id.replace("/", "--")
        if pool.get_entry(hyphen) is not None:
            logger.debug("unload: slash->hyphen resolve %s -> %s", model_id, hyphen)
            return hyphen
    return model_id


def unload_result_payload(model_id: str, result: Any) -> dict[str, Any]:
    # #1351: HTTP contract for an unload. A no-op must never look like a
    # success: "deferred" (engine still leased) -> 409, "not_loaded" -> 404,
    # and only a real detach returns 200 with status="unloaded".
    status = getattr(result, "status", None) or "unloaded"
    resolved = getattr(result, "model_id", None) or model_id
    if status == "unloaded":
        payload: dict[str, Any] = {"status": "unloaded", "model_id": model_id}
        freed = getattr(result, "freed_bytes", None)
        if freed is not None:
            payload["freed_bytes"] = int(freed)
        return payload
    if status == "deferred":
        reason = getattr(result, "reason", None) or "engine still leased"
        logger.warning("unload %s deferred: %s", resolved, reason)
        raise HTTPException(
            status_code=409,
            detail=f"Model unload deferred ({resolved}): {reason}",
        )
    logger.info("unload %s: not loaded (%s)", resolved, status)
    raise HTTPException(status_code=404, detail=f"Model not loaded: {resolved}")


def resolve_model_with_profile(model_id: str) -> tuple[str, dict[str, Any]]:
    """Resolve model:profile syntax into (resolved_model_id, profile_overrides).

    If model_id contains ':' and the suffix matches an exposed profile,
    returns the base model ID plus a dict of sampling overrides from the
    profile.  Otherwise returns (resolve_model_id(model_id), {}).

    This enables zero-extra-memory profile selection via API calls like:
        POST /v1/chat/completions  {"model": "qwen3:creative", ...}
    """
    if ":" not in model_id:
        return resolve_model_id(model_id), {}

    sm = _server_state.get("settings_manager")
    if sm is None:
        logger.debug(
            "resolve_model_with_profile: no settings_manager, stripping profile"
        )
        base = model_id.split(":", 1)[0]
        return resolve_model_id(base), {}

    result = sm.get_exposed_profile_runtime_settings_for_request(model_id)
    if result is not None:
        base_model_id, profile_settings = result
        overrides = {}
        for fname in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "max_tokens",
            "repetition_penalty",
            "presence_penalty",
        ):
            val = getattr(profile_settings, fname, None)
            if val is not None:
                overrides[fname] = val
        logger.info(
            "resolve_model_with_profile: %s -> base=%s, overrides=%s",
            model_id,
            base_model_id,
            overrides,
        )
        return resolve_model_id(base_model_id), overrides

    # No profile match — treat whole string as model name (colon may be in model ID)
    return resolve_model_id(model_id), {}


def get_settings() -> Any:
    from .settings import Settings

    global _server_instance
    if _server_instance is not None:
        return _server_instance.settings
    return Settings()


def get_server() -> "Server | None":
    return _server_instance


async def init_mcp(config_path: str | None = None, settings: Any = None):
    """Initialize MCP manager from config path (standalone, test-friendly).

    Loads config, creates MCPClientManager, starts it, and wires the
    getter into mcp_routes. Safe to call multiple times — replaces the
    previous manager if any.
    """
    from .api.mcp_routes import set_mcp_manager_getter
    from .mcp import MCPClientManager, load_mcp_config

    try:
        mcp_config = load_mcp_config(config_path, settings=settings)
        if not mcp_config.servers:
            logger.info("init_mcp: no servers configured")
            return
        manager = MCPClientManager(mcp_config)
        await manager.start()
        set_mcp_manager_getter(lambda: manager)
        _server_state["mcp_manager"] = manager
        logger.info("init_mcp: %d servers started", len(mcp_config.servers))
    except FileNotFoundError:
        logger.info("init_mcp: config not found at %s", config_path)
    except ImportError as e:
        logger.info("init_mcp: MCP SDK not installed: %s", e)
    except Exception as e:
        logger.warning("init_mcp: failed: %s", e)


class Server:
    """Main fusion-mlx server with engine pool, routing, and API endpoints."""

    def __init__(self, config: ServerConfig | None = None):
        self.config = config or ServerConfig()
        self.pool: EnginePool | None = None
        self.request_router: RequestRouter | None = None
        self.cloud_router: CloudRouter | None = None
        self.engine_cores: dict[str, AsyncEngineCore] = {}
        self._load_lock = asyncio.Lock()
        self._mdns = None
        self._cluster_lb_monitor = None  # #811 multi-instance LB health monitor
        self._training_services: list = []  # ENG-02: cleanup on shutdown
        self._startup_failures: list[str] = []  # ENG-01: track broken subsystems
        self._shell_registry_task: asyncio.Task | None = None  # #1220 union-web

        # R-7: resolve profile early — route registration in __init__ needs it.
        # Sync from global config singleton (set by _stage_server_config via
        # --profile flag) into self.config so profile_from_config sees it.
        from .config import get_config as _get_global_config
        from .profile import profile_from_config

        _gc = _get_global_config()
        if getattr(_gc, "profile", None) and not self.config.profile:
            self.config.profile = _gc.profile
        self._profile = profile_from_config(self.config)

        warnings.filterwarnings(
            "ignore",
            message="You are using a model of type .* to instantiate",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="resource_tracker: There appear to be .* leaked semaphore",
            category=UserWarning,
        )
        self.settings = Settings.load(Path(self.config.settings_dir) / "settings.json")

        # Daily-rotated file logging — writes {settings_dir}/logs/server.log so
        # the admin /admin/api/logs endpoint has content to serve. Appends a
        # file handler to the root logger; console logging is configured
        # separately by ``configure_logging`` from cli_serve. Best-effort: a
        # filesystem failure here must not block server startup.
        #
        # #899: skip attaching the file handler when running under pytest.
        # Tests that construct Server()/create_app() would otherwise attach a
        # root-logger file handler to the live server's server.log, polluting
        # it with test log lines (httpx testserver, fake enforcer victims)
        # 4-5x duplicated and breaking incident forensics on that file.
        # FUSION_LOG_FILE_DISABLE=1 also disables it for non-pytest use.
        try:
            import os

            if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get(
                "FUSION_LOG_FILE_DISABLE", ""
            ).lower() in ("1", "true", "yes", "on"):
                logger.debug("file logging skipped (pytest or FUSION_LOG_FILE_DISABLE)")
            else:
                from .logging_config import configure_file_logging

                log_dir = Path(self.config.settings_dir) / "logs"
                _json = os.environ.get("FUSION_LOG_JSON", "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                # OPS-P4-8 (#0907 audit): retention was hard-coded to the 7-day
                # default in configure_file_logging. Read it from env, then the
                # settings.json logging.retention_days field, so a long-lived
                # deployment can grow/shrink the rotation window without editing
                # code. Invalid values fall back to 7 loudly.
                _retention = 7
                _raw_retention = os.environ.get("FUSION_LOG_RETENTION_DAYS", "").strip()
                if not _raw_retention and isinstance(self.settings, object):
                    try:
                        _cfg = getattr(self.settings, "as_dict", lambda: {})()
                        _retention_cfg = (_cfg.get("logging", {}) or {}).get(
                            "retention_days"
                        )
                        if _retention_cfg is not None:
                            _raw_retention = str(_retention_cfg)
                    except Exception:  # noqa: BLE001
                        logger.debug(
                            "logging retention read from settings failed", exc_info=True
                        )
                if _raw_retention:
                    try:
                        _retention = int(_raw_retention)
                        if _retention < 1:
                            raise ValueError
                    except (ValueError, TypeError):
                        logger.warning(
                            "FUSION_LOG_RETENTION_DAYS/logging.retention_days=%r is "
                            "not a positive int; falling back to 7-day retention",
                            _raw_retention,
                        )
                        _retention = 7
                # OP-1: mirror the console JSON knob onto the file handler so the
                # rotated server.log stays consistent with the stream format.
                # OPS-FIX: level was hardcoded "INFO", ignoring --log-level DEBUG
                # set via cli_serve/settings.json. Read the root logger's effective
                # level so the file handler matches the console handler.
                import logging as _stdlib_logging

                _root_level = _stdlib_logging.getLogger().getEffectiveLevel()
                _file_level = (
                    _stdlib_logging.getLevelName(_root_level)
                    if _root_level > 0
                    else "INFO"
                )
                configure_file_logging(
                    log_dir=log_dir,
                    level=_file_level,
                    retention_days=_retention,
                    format_style="json" if _json else "standard",
                )
                logger.info("File logging enabled: %s", log_dir / "server.log")
        except Exception:
            logger.debug("configure_file_logging failed (non-fatal)", exc_info=True)

        from .admin.auth import set_api_key

        # Resolve the effective API key ONCE and sync to every read path
        # so the middleware and admin auth agree. Pre-fix this block ran
        # ``if self.settings.api_key: set_api_key(self.settings.api_key)``
        # which OVERWROTE the CLI/env key with the settings.json key AND
        # left ``self.settings.api_key`` (read by _get_configured_api_key
        # via global_settings_getter) as the settings.json value, so an
        # operator passing ``--api-key <X>`` still got 401 "Invalid API
        # key" because the /v1 middleware enforced the settings.json key.
        # Priority: CLI --api-key > settings.json (env tier = internal
        # sidecar transport only, #1492).
        effective_key, key_source = _effective_api_key(
            argv_key=_api_key,
            settings_key=self.settings.api_key,
        )
        # Capture the on-disk settings value before the effective-key sync
        # below overwrites it (#2081 drift warning needs the original).
        _settings_key_at_boot = self.settings.api_key
        # #1965: first-serve bootstrap. With no key from any source and no
        # explicit anonymous override, generate one, persist it, and print it
        # once — the documented posture is "auth enforced by default", and an
        # unauthenticated fresh install contradicts it. FUSION_ALLOW_ANONYMOUS
        # stays the explicit dev/test escape hatch and skips generation.
        bootstrap_key, bootstrap_source = _bootstrap_first_run_key(
            self.settings, Path(self.config.settings_dir)
        )
        if bootstrap_key:
            effective_key, key_source = bootstrap_key, bootstrap_source
        if effective_key:
            self.settings.api_key = effective_key
            set_api_key(effective_key)
            try:
                from .config import get_config

                get_config().api_key = effective_key
            except Exception:
                logger.debug("effective api_key sync to config failed", exc_info=True)
        _log_key_provenance(effective_key, key_source, _settings_key_at_boot)

        from .middleware.auth import enforce_strict_auth

        enforce_strict_auth(effective_key, _strict_auth)

        self.app = self._create_app()

        try:
            from .middleware.auth_audit import log_auth_audit

            log_auth_audit(self.app)
        except Exception:
            logger.error("auth audit failed to run", exc_info=True)

    def _create_app(self) -> FastAPI:
        """Create and configure the FastAPI application."""

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            gen = self._lifespan()
            await gen.__anext__()
            try:
                yield
            finally:
                try:
                    await gen.__anext__()
                except StopAsyncIteration:
                    pass

        app = FastAPI(
            title="fusion-mlx",
            description="Unified local model management for Apple Silicon",
            version=__version__,
            lifespan=lifespan,
        )

        # CORS — wildcard by default for friendly single-machine UX.
        # ``configure_cors_from_env`` (called before Server init in the
        # serve flow) may pin this to specific origins via --cors-origins
        # or FUSION_MLX_CORS_ALLOW_ORIGINS; None falls back to ``*``. When
        # origins are wildcard, do NOT set allow_credentials=True (browser
        # spec forbids credentials + wildcard origins). Uses the L-02
        # spec-aligned subclass so preflight rejections are 200 + no ACAO
        # + Vary: Origin (not stock 400). The module-global ``app`` is not
        # bound yet here, so mount on the local instance directly.
        global _cors_mounted
        if not _cors_mounted:
            if _cors_origins == []:
                # Fail-closed: empty-CSV origins → mount nothing.
                _cors_mounted = True
            else:
                if _cors_origins:
                    cors_origins = _cors_origins
                    cors_origin_regex = None
                else:
                    # P2-25: localhost-only via regex (Starlette exact-match
                    # can't handle port wildcards).
                    cors_origins = []
                    cors_origin_regex = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"
                cors_methods = _resolve_cors_methods()
                # P2-6: route credentials through _resolve_cors_credentials
                # so wildcard ["*"] origins force credentials=False per the
                # fetch spec. bool(_cors_origins) auto-enabled credentials on
                # any explicit origin and never guarded the wildcard case.
                app.add_middleware(
                    _SpecAlignedCORSMiddleware,
                    allow_origins=cors_origins,
                    allow_origin_regex=cors_origin_regex,
                    allow_methods=cors_methods,
                    allow_headers=_resolve_cors_headers(env_path=True),
                    allow_credentials=_resolve_cors_credentials(cors_origins),
                )
                _cors_mounted = True
                logger.debug(
                    "CORS middleware mounted in _create_app (spec-aligned): origins=%s methods=%s",
                    cors_origins,
                    cors_methods,
                )

        # Body-size and depth guards (ASGI-level, run before FastAPI routing).
        # Order matters: Starlette runs the LAST-added middleware outermost.
        # body_depth buffers the body into memory, so body_size MUST be
        # outermost (added last) to reject an oversized body with 413 BEFORE
        # body_depth receives a single chunk — otherwise a 10GiB flat JSON
        # body (depth 2, under the 64 cap) is buffered entirely and OOMs the
        # server before the 8MiB size cap fires (#807 P1-11).
        install_request_body_depth_middleware(app)
        install_request_body_limit_middleware(app)

        # ENG-08 (#0909 audit): auth pre-check runs BEFORE body_limit
        # reads the body. Installed after body_limit (outer to it) but
        # before request_id (inner to it) — so execution order is
        # request_id → auth_precheck → body_limit → body_depth. This
        # means a 401 carries a request-id, and the body is never
        # buffered for unauthenticated requests (closes the memory DoS
        # vector where a bad key + 7.9 MiB body is buffered before the
        # Depends() auth fires).
        install_auth_precheck_middleware(app)

        # Request-ID correlation — stamps the logging ContextVar per request
        # and echoes X-Request-Id on the response. Pure ASGI so the ContextVar
        # propagates into the handler's task.
        install_request_id_middleware(app)

        # #343/#1000: X-Fusion-Route source validation. Standalone (no
        # gateway contract) defaults to warn-only so direct OpenAI clients
        # work; gateway deployments (FUSION_ROUTE_TOKEN/FUSION_TENANT_
        # ISOLATION) or explicit FUSION_ROUTE_ENFORCE enforce -> 403 on
        # missing header. Health probes + CORS preflight stay exempt.
        install_route_guard_middleware(app)

        # #2001: internal shared key (fusion-console v1.6 §5.5). The gateway
        # is the only authorized direct :11434 consumer and presents the
        # shared secret in X-Internal-Key. Unset key = warn-only transition;
        # configured key rejects unauthenticated traffic with 401.
        install_internal_key_middleware(app)

        # Probe fast-path (OUTERMOST — installed last so it runs first)
        install_probe_fastpath_middleware(app)

        # Unified exception handlers (OpenAI/Anthropic envelope shapes)
        install_exception_handlers(app)

        # P1-5 (catch-up G6): event notification hub — SSE subscribers +
        # webhook POST targets from ServerConfig. No-op when no webhooks
        # are configured and nobody subscribes.
        from .config import get_config
        from .notifications import configure_notifier

        # Webhook fields may be staged onto the global config singleton
        # (single-model serve path) instead of the instance config; fall
        # back to the singleton when the instance carries none.
        _cfg_urls = (
            getattr(self.config, "webhook_urls", None) or get_config().webhook_urls
        )
        _notifier = configure_notifier(
            webhook_urls=_cfg_urls,
            webhook_secret=getattr(self.config, "webhook_secret", "") or "",
            webhook_timeout_s=float(
                getattr(self.config, "webhook_timeout_s", 3.0) or 3.0
            ),
        )
        app.state.notifier = _notifier
        if _notifier.webhook_urls:
            logger.info(
                "Event webhooks configured: %d target(s)",
                len(_notifier.webhook_urls),
            )

        # R-7: profile-gated route registration. Each route maps to the
        # modality it requires; disabled modalities' routes are NOT mounted
        # (unreachable = no attack surface). Routes with modality=None always
        # mount (health, metrics, admin infra).
        _profile = self._profile

        _ROUTE_REGISTRY: list[tuple[str, str | None, str | None]] = [
            ("admission", admission_router, None),
            ("ollama", ollama_router, "llm"),
            ("openai", openai_router, "llm"),
            ("anthropic", anthropic_router, "llm"),
            ("responses", responses_router, "llm"),
            ("audio", None, "audio"),
            ("images", None, "image"),
            ("images_sr", None, "image"),
            ("videos", None, "video"),
            ("mcp", None, "mcp"),
            ("openclaw", None, "agent"),
            ("agent", None, "agent"),
            ("convert", None, "tools"),
            ("watermark", None, "tools"),
            ("layered_quantize", None, "llm"),
            ("distributed", None, "distributed"),
            ("recommend", recommend_router, "llm"),
            ("bench", None, "bench"),
            ("harness", None, "llm"),
            ("recommend_batch", None, "llm"),
            ("spec", None, "llm"),
            ("embeddings", None, "embedding"),
            ("rerank", None, "reranker"),
            ("ner", None, "ner"),
            ("ocr", None, "ocr"),
            ("threed", None, "threed"),
            ("reasoning", reasoning_router, "llm"),
            ("sessions", sessions_router, "llm"),
            ("health_probe", health_probe_router, None),
            ("health", health_router, None),
            ("health_admin", health_admin_router, None),
            ("metrics", metrics_router, None),
            ("parity", parity_router, None),
            ("responses_store", responses_store_router, "llm"),
            ("cache", cache_router, None),
            ("gc", gc_router, None),
            ("config_reload", config_reload_router, None),
            ("runtime_config", runtime_config_router, None),
            ("admin", admin_router, None),
            ("eval", eval_router, None),
            ("cluster", cluster_router, None),
            ("decisions", decisions_router, None),
            # #1489: shell-module manifest endpoints — always-on (modality
            # None); the gateway shell proxy dials the engine for these
            # regardless of whether the optional web bridge is running.
            ("shell_module", None, None),
            ("score", None, "llm"),
        ]
        _mounted: list[str] = []
        _skipped: list[str] = []
        for _name, _router, _mod in _ROUTE_REGISTRY:
            if _mod is not None and not _profile.engine_allowed(_mod):
                _skipped.append(f"{_name}(modality={_mod})")
                continue
            if _router is None:
                _router = _resolve_lazy_route(_name)
                if _router is None:
                    _skipped.append(f"{_name}(lazy-import-failed)")
                    continue
            app.include_router(_router)
            _mounted.append(_name)
        # #1827: profile-disabled route groups must not be indistinguishable
        # from unknown routes. A generic Starlette 404 gives cluster
        # schedulers no way to tell "distributed disabled by profile" from a
        # wrong URL. When the distributed router was skipped, mount a
        # fallback under /distributed/* answering with a specific,
        # actionable 404. Registered BEFORE mount_web_static so the SPA
        # catch-all never shadows it.
        _skipped_names = {s.split("(")[0] for s in _skipped}
        if "distributed" in _skipped_names:
            _mount_distributed_profile_404(app, _profile.name)
        logger.info(
            "R-7 profile '%s': mounted %d routes [%s], skipped %d [%s]",
            _profile.name,
            len(_mounted),
            ",".join(_mounted),
            len(_skipped),
            ",".join(_skipped),
        )
        self._profile_mounted_routes = _mounted
        self._profile_skipped_routes = _skipped

        # #1220: web/ monitor SPA assets. The index itself is served by the
        # probe root handler (web_static.web_root_or_json). Mount happens
        # after router includes so /assets never shadows an API route.
        from .web_static import mount_web_static

        mount_web_static(app)

        # #357: /v1/models/status MUST be registered before the gui_compat
        # router's /v1/models/{model_name} catch-all. Starlette matches routes
        # in registration order; a specific path shadowed by a parameter route
        # is unreachable (status was captured as model_name -> 404). Keep
        # specific /v1/models/* routes above the gui_compat include.
        @app.get("/v1/models/status")
        async def models_status(is_admin: bool = Depends(require_admin)):
            if self.pool is None:
                raise HTTPException(status_code=503, detail="Server not initialized")
            status = self.pool.get_status()
            n = len(status.get("models", [])) if isinstance(status, dict) else 0
            logger.debug("GET /v1/models/status -> %d models", n)
            return status

        # P1-5 (catch-up G6): server-sent events stream for server events
        # (request.completed / batch.status / training.status). Same auth
        # contract as the other /v1 routes.
        @app.get("/v1/events")
        async def events_stream(is_admin: bool = Depends(require_admin)):
            from .notifications import get_notifier

            notifier = get_notifier()
            queue = notifier.subscribe()

            async def gen():
                try:
                    yield ": connected\n\n"
                    while True:
                        try:
                            event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        except TimeoutError:
                            yield ": keepalive\n\n"
                            continue
                        data = json.dumps(event.get("data", {}))
                        yield (
                            f"event: {event.get('type', 'message')}\ndata: {data}\n\n"
                        )
                except asyncio.CancelledError:
                    pass
                finally:
                    notifier.unsubscribe(queue)

            return StreamingResponse(
                gen(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        # Register GUI compatibility router (discovery, settings, manager, admin UI)
        # A4: lazy import — gui_compat pulls in mlx_vlm/mlx_embeddings at module
        # top; defer to boot time so lite profile skips heavy VLM deps.
        global get_gui_compat_router, get_database_manager, close_database
        if get_gui_compat_router is None:
            try:
                from fusion_mlx.gui_compat.database import (
                    close_database as _cd,
                )
                from fusion_mlx.gui_compat.database import (
                    get_database_manager as _gdm,
                )
                from fusion_mlx.gui_compat.server import (
                    get_gui_compat_router as _gcr,
                )

                get_gui_compat_router = _gcr
                get_database_manager = _gdm
                close_database = _cd
            except (ImportError, AttributeError):
                pass
        if get_gui_compat_router:
            app.include_router(get_gui_compat_router())

        # Stats endpoint (combined pool + metrics)
        @app.get("/stats")
        async def stats(is_admin: bool = Depends(require_admin)):
            pool_status = self.pool.get_status() if self.pool else {}
            metrics = get_server_metrics().to_dict()
            # #1528: native MTP acceptance counters (single-request path).
            # acceptance_length = accepted/verifies + 1; zeros until the
            # first MTP verify cycle has run.
            try:
                from .patches.mlx_lm_mtp.batch_generator import (
                    snapshot_native_mtp_stats as _mtp_snap,
                )

                snap = _mtp_snap()
                verifies = snap.get("verifies", 0)
                accepted = snap.get("accepted", 0)
                metrics["spec_decode"] = {
                    "mtp_native": {
                        **snap,
                        "acceptance_length": (
                            round(accepted / verifies + 1, 4) if verifies else 0.0
                        ),
                    },
                }
            except Exception:
                logger.debug("stats: mtp_native snapshot failed", exc_info=True)
            # #1610: bucketed spec-decode acceptance per (method, bucket).
            try:
                from .speculative.accept_buckets import get_accept_buckets

                metrics.setdefault("spec_decode", {})[
                    "accept_buckets"
                ] = get_accept_buckets().export()
            except Exception:
                logger.debug("stats: spec accept buckets export failed", exc_info=True)
            return {**pool_status, **metrics}

        # Issue #104: base-binding runtime info (version/Metal/quant/GPU) for
        # Fusion-Model-Hub. Separate from /stats so existing consumers are
        # unaffected; /stats stays the pool+metrics shape.
        @app.get("/v1/base")
        async def base_info(is_admin: bool = Depends(require_admin)):
            return _runtime_base_info(self.pool)

        @app.get("/api/status")
        async def api_status(is_admin: bool = Depends(require_admin)):
            from .pool.model_discovery import format_size

            metrics = get_server_metrics().to_dict()
            models_discovered = 0
            models_loaded = 0
            models_loading = 0
            loaded_models = []
            model_memory_used = 0
            model_memory_max = None
            if self.pool:
                models_discovered = self.pool.model_count
                models_loaded = self.pool.loaded_model_count
                loaded_models = self.pool.get_loaded_model_ids()
                model_memory_used = self.pool.current_model_memory
                enforcer = self.pool.process_memory_enforcer
                if enforcer:
                    try:
                        model_memory_max = enforcer.get_final_ceiling()
                    except Exception:
                        # #82: was a silent pass; log so a broken enforcer
                        # surfaces in debug instead of hiding wrong stats.
                        logger.debug("stats: get_final_ceiling failed", exc_info=True)
                # ENG-03 (#0909 audit): use public loading_count instead of
                # iterating pool._entries directly.
                models_loading = self.pool.loading_count
            return {
                "status": "ok",
                "version": __version__,
                "uptime_seconds": metrics.get("total_requests", 0),
                "models_discovered": models_discovered,
                "models_loaded": models_loaded,
                "models_loading": models_loading,
                "default_model": _server_state.get("default_model"),
                "loaded_models": loaded_models,
                "total_requests": metrics.get("total_requests", 0),
                "total_prompt_tokens": metrics.get("total_prompt_tokens", 0),
                "total_completion_tokens": metrics.get("total_tokens_generated", 0),
                "model_memory_used": model_memory_used,
                "model_memory_max": model_memory_max,
                "model_memory_used_formatted": (
                    format_size(model_memory_used) if model_memory_used else "0B"
                ),
                "model_memory_max_formatted": (
                    format_size(model_memory_max) if model_memory_max else "unlimited"
                ),
            }

        @app.get("/api/stats/alltime")
        async def api_stats_alltime(is_admin: bool = Depends(require_admin)):
            # E-30 (#811): /api/stats/alltime exposed aggregate request
            # counts, token throughput, model-load counts, and uptime
            # with no auth — reconnaissance goldmine for an attacker
            # profiling the instance. Sibling /stats (line 1086) is
            # already require_admin-gated; this was the outlier.
            return get_server_metrics().to_alltime_dict()

        @app.post("/v1/models/{model_id:path}/load")
        async def load_model_public(
            model_id: str,
            is_admin: bool = Depends(require_admin),
            _source: bool = Depends(require_model_hub_source),
        ):
            if self.pool is None:
                raise HTTPException(status_code=503, detail="Server not initialized")
            resolved = resolve_model_id(model_id)
            entry = self.pool.get_entry(resolved)
            if entry is None and "/" in resolved:
                # #0916: pool entry keys use HF-cache double-hyphen naming
                # (models--org--repo). A single "/" -> "-" replace produced
                # "org-repo" and missed the loaded "org--repo" entry, so
                # load/unload of any slash-form id 404'd.
                hyphen = resolved.replace("/", "--")
                hyphen_entry = self.pool.get_entry(hyphen)
                if hyphen_entry is not None:
                    logger.debug(
                        "load: slash->hyphen resolve %s -> %s", resolved, hyphen
                    )
                    resolved = hyphen
                    entry = hyphen_entry
            if entry is None:
                raise HTTPException(
                    status_code=404, detail=f"Model not found: {model_id}"
                )
            if getattr(entry, "engine", None) is not None:
                return {
                    "status": "ok",
                    "model_id": model_id,
                    "message": f"Already loaded: {model_id}",
                }
            try:
                await self.pool.get_engine(resolved)
            except HTTPException:
                raise
            except (ModelLoadingError, ModelBusyError) as e:
                raise HTTPException(
                    status_code=503,
                    detail=str(e),
                    headers={"Retry-After": "5"},
                ) from e
            except (InsufficientMemoryError, ModelTooLargeError) as e:
                raise HTTPException(status_code=503, detail=str(e)) from e
            except Exception as e:
                logger.exception("Load model failed: %s(%s)", type(e).__name__, e)
                raise HTTPException(status_code=500, detail="Internal server error")
            return {
                "status": "ok",
                "model_id": model_id,
                "message": f"Loaded {model_id}",
            }

        async def _unload_model_impl(model_id: str) -> dict:
            if self.pool is None:
                raise HTTPException(status_code=503, detail="Server not initialized")
            resolved = resolve_unload_key(self.pool, resolve_model_id(model_id))
            entry = self.pool.get_entry(resolved)
            if entry is None:
                raise HTTPException(
                    status_code=404, detail=f"Model not found: {model_id}"
                )
            if getattr(entry, "engine", None) is None:
                raise HTTPException(
                    status_code=404, detail=f"Model not loaded: {model_id}"
                )
            # #1351: surface the pool's verdict instead of assuming success —
            # unload_engine_async defers when the engine is still leased.
            result = await self.pool.unload_engine_async(resolved)
            return unload_result_payload(model_id, result)

        @app.post("/v1/models/{model_id:path}/unload")
        async def unload_model_public(
            model_id: str,
            is_admin: bool = Depends(require_admin),
            _source: bool = Depends(require_model_hub_source),
        ):
            return await _unload_model_impl(model_id)

        @app.delete("/v1/models/{model_id:path}")
        async def delete_model_public(
            model_id: str,
            is_admin: bool = Depends(require_admin),
            _source: bool = Depends(require_model_hub_source),
        ):
            logger.info("DELETE /v1/models/%s (alias for unload)", model_id)
            return await _unload_model_impl(model_id)

        @app.post("/v1/set_default_model")
        async def set_default_model(
            request: dict, is_admin: bool = Depends(require_admin)
        ):
            # Issue #277: JSON-RPC-compatible mlx.set_model endpoint.
            # Accepts {"model": "<model_id>"} and sets the default model.
            model_id = request.get("model")
            if not model_id:
                raise HTTPException(status_code=400, detail="Missing 'model' field")
            resolved = resolve_model_id(model_id)
            entry = self.pool.get_entry(resolved) if self.pool else None
            if entry is None:
                raise HTTPException(
                    status_code=404, detail=f"Model not found: {model_id}"
                )
            _server_state["default_model"] = resolved
            logger.info("Default model set to: %s (requested: %s)", resolved, model_id)
            return {"status": "ok", "model": resolved}

        @app.post("/v1/load-model")
        async def load_model_alias(
            request: dict, is_admin: bool = Depends(require_admin)
        ):
            # mlx-serve parity: body-shape load. {"model": "<id>",
            # "default": true} loads a discovered model and optionally makes
            # it the serving default without a restart. Delegates to the
            # path-shape load_model_public logic via the pool directly.
            if self.pool is None:
                raise HTTPException(status_code=503, detail="Server not initialized")
            model_id = request.get("model")
            if not model_id:
                raise HTTPException(status_code=400, detail="Missing 'model' field")
            make_default = bool(request.get("default", False))
            resolved = resolve_model_id(model_id)
            entry = self.pool.get_entry(resolved)
            if entry is None and "/" in resolved:
                hyphen = resolved.replace("/", "--")
                hyphen_entry = self.pool.get_entry(hyphen)
                if hyphen_entry is not None:
                    logger.debug("load-model: slash->hyphen %s -> %s", resolved, hyphen)
                    resolved = hyphen
                    entry = hyphen_entry
            if entry is None:
                raise HTTPException(
                    status_code=404, detail=f"Model not found: {model_id}"
                )
            if getattr(entry, "engine", None) is None:
                try:
                    await self.pool.get_engine(resolved)
                except HTTPException:
                    raise
                except (ModelLoadingError, ModelBusyError) as e:
                    raise HTTPException(
                        status_code=503,
                        detail=str(e),
                        headers={"Retry-After": "5"},
                    ) from e
                except (InsufficientMemoryError, ModelTooLargeError) as e:
                    raise HTTPException(status_code=503, detail=str(e)) from e
                except Exception as e:
                    logger.exception("load-model failed: %s(%s)", type(e).__name__, e)
                    raise HTTPException(status_code=500, detail="Internal server error")
            if make_default:
                _server_state["default_model"] = resolved
                logger.info("load-model default set: %s", resolved)
            return {"status": "ok", "model": resolved, "default": make_default}

        @app.post("/v1/unload-model")
        async def unload_model_alias(
            request: dict, is_admin: bool = Depends(require_admin)
        ):
            # mlx-serve parity: body-shape unload. {"model": "<id>"} frees
            # a loaded model now. Delegates to _unload_model_impl.
            model_id = request.get("model")
            if not model_id:
                raise HTTPException(status_code=400, detail="Missing 'model' field")
            result = await _unload_model_impl(model_id)
            logger.info("unload-model: %s", model_id)
            return result

        @app.post("/rpc")
        async def json_rpc_dispatch(
            request: dict, is_admin: bool = Depends(require_admin)
        ):
            # Issue #277: JSON-RPC 2.0 dispatch endpoint.
            # Supports: mlx.set_model, mlx.start, mlx.stop, mlx.status
            method = request.get("method", "")
            params = request.get("params", {})
            req_id = request.get("id")

            def rpc_result(result):
                resp = {"jsonrpc": "2.0", "result": result}
                if req_id is not None:
                    resp["id"] = req_id
                return resp

            def rpc_error(code, message):
                resp = {
                    "jsonrpc": "2.0",
                    "error": {"code": code, "message": message},
                }
                if req_id is not None:
                    resp["id"] = req_id
                return resp

            if method == "mlx.set_model":
                model_id = params.get("model") if isinstance(params, dict) else None
                if not model_id:
                    return rpc_error(-32602, "Missing 'model' parameter")
                resolved = resolve_model_id(model_id)
                entry = self.pool.get_entry(resolved) if self.pool else None
                if entry is None:
                    return rpc_error(-32602, f"Model not found: {model_id}")
                _server_state["default_model"] = resolved
                logger.info(
                    "JSON-RPC mlx.set_model: %s (requested: %s)",
                    resolved,
                    model_id,
                )
                return rpc_result({"status": "ok", "model": resolved})

            elif method == "mlx.status":
                if self.pool is None:
                    return rpc_error(-32000, "Server not initialized")
                metrics = self.pool.get_metrics()
                return rpc_result(
                    {
                        "status": "ok",
                        "default_model": _server_state.get("default_model"),
                        "models_loaded": self.pool.loaded_model_count,
                        "models_discovered": self.pool.model_count,
                        "uptime_seconds": metrics.get("total_requests", 0),
                    }
                )

            elif method == "mlx.start":
                return rpc_error(
                    -32601,
                    "mlx.start not supported via JSON-RPC; use HTTP /v1/models/{id}/load",
                )

            elif method == "mlx.stop":
                return rpc_error(
                    -32601,
                    "mlx.stop not supported via JSON-RPC; use HTTP /v1/models/{id}/unload",
                )

            else:
                return rpc_error(-32601, f"Method not found: {method}")

        @app.get("/v1/node/load")
        async def node_load(is_admin: bool = Depends(require_admin)):
            # Issue #264: node-level load snapshot for Multi-Node cluster routing.
            return _node_load_snapshot(self.pool, self.config)

        return app

    def _convert_scheduler_config(self):
        # #1301: single source of truth. The serve path builds ONE
        # SchedulerConfig (cli_serve.serve_command), applies the settings.json
        # cache section to it, publishes it on the config singleton, and
        # load_model stamps that same object onto this Server. Returning the
        # object itself keeps every field wired with no field list to
        # maintain — the old field-by-field copy silently dropped anything
        # missing from its hand-maintained tuple (e.g. an on-demand pool load
        # booting the 1GiB pure-memory prefix cache while the boot-time model
        # got the SSD config from settings.json).
        #
        # Per-engine isolation is unchanged: BatchedEngine.start() takes
        # copy.copy() before stamping its own model_name (engines/batched.py),
        # so engines never mutate this shared base object.
        src = self.config.scheduler
        logger.debug(
            "#1301: pool consumes ServerConfig.scheduler (%s, ssd_dir=%s)",
            type(src).__name__,
            getattr(src, "paged_ssd_cache_dir", None),
        )
        return src

    def run(self):
        """Start the server using uvicorn."""
        from pathlib import Path

        from ._cli_base import (
            _cleanup_uds_socket,
            _prepare_uds_socket,
            _uds_path_from_host,
        )
        from .instance_lock import acquire, release

        # #2145: single-instance lock — refuse to start a second live server
        # (orphans from restarts corrupt settings.json auth.api_key). The
        # lock lives next to settings.json so the write guard sees it.
        lock_fd = acquire(Path.home() / ".fusion-mlx" / "server.lock")
        if lock_fd is None:
            logger.error(
                "another fusion-mlx-server instance already holds "
                "~/.fusion-mlx/server.lock — refusing to start a second "
                "instance (#2145)"
            )
            raise SystemExit(1)
        try:
            self._run_uvicorn(_prepare_uds_socket, _cleanup_uds_socket, _uds_path_from_host)
        finally:
            release(lock_fd)

    def _run_uvicorn(self, _prepare_uds_socket, _cleanup_uds_socket, _uds_path_from_host):
        uds_path = _uds_path_from_host(self.config.host)
        if uds_path is not None:
            uds_fd = _prepare_uds_socket(uds_path)
            logger.info("UDS listen mode: %s", uds_path)
            try:
                uvicorn.run(
                    self.app,
                    fd=uds_fd,
                    log_level="info",
                    timeout_graceful_shutdown=15,
                )
            finally:
                _cleanup_uds_socket(uds_path, fd=uds_fd)
        else:
            uvicorn.run(
                self.app,
                host=self.config.host,
                port=self.config.port,
                log_level="info",
                timeout_graceful_shutdown=15,
            )

    def _log_effective_config(self):
        """#1801: one-line "what actually ran" summary at startup.

        Operators and bench harnesses need chunk size, cache modes, spec
        mode, and memory tier visible without log spelunking; start.sh
        status greps this line.
        """
        cfg = self.config
        sched = cfg.scheduler
        mem = getattr(cfg, "memory", None)
        tier = getattr(mem, "tier", "unknown") if mem else "unknown"
        parts = [
            f"chunked_prefill_tokens={sched.chunked_prefill_tokens}",
            f"prefix_cache={sched.enable_prefix_cache}",
            f"spec_decode={sched.spec_decode}",
            f"kv_turboquant={sched.kv_cache_turboquant}",
            f"paged_ssd={bool(sched.paged_ssd_cache_dir)}",
            f"memory_tier={tier}",
        ]
        logger.info("Effective config: %s", " ".join(parts))

    async def _lifespan(self):
        """Startup/shutdown lifecycle."""
        from ._parent_watchdog import (
            clear_crash_counter,
            install_signal_handlers,
            record_crash,
            register_busy_probe,
            remove_pid_file,
            stop_watchdog,
            unregister_busy_probe,
            write_exit_status,
            write_pid_file,
            write_status,
        )

        install_signal_handlers()

        # #1456 guard mode: pool busy probe for SIGTERM deferral. Registered
        # for the whole lifespan; the pool is up after _startup().
        def _pool_busy_probe() -> bool:
            pool = getattr(self, "pool", None)
            if pool is None:
                return False
            try:
                return pool.any_active_requests()
            except Exception:
                logger.debug("pool busy probe failed", exc_info=True)
                return True

        register_busy_probe("engine_pool", _pool_busy_probe)

        # ENG-04: pass the port so the PID file is port-suffixed
        # (server.{port}.pid) for multi-instance safety.
        write_pid_file(port=self.config.port)
        write_status("starting")
        logger.info("fusion-mlx starting up...")
        _startup_ok = False
        try:
            await self._startup()
            write_status("running")
            clear_crash_counter()
            self._log_effective_config()
            _install_sighup_reload()
            yield
            _startup_ok = True
        except Exception as exc:
            record_crash()
            try:
                from .telemetry import emit

                emit.error(
                    category="lifespan_failure",
                    phase="startup",
                    exc=exc,
                )
            except Exception:
                logger.debug("telemetry error emit failed", exc_info=True)
            write_status("crashed")
            write_exit_status("crash")
            raise
        finally:
            unregister_busy_probe("engine_pool")
            from .server_metrics import get_server_metrics

            # ENG-12 (#0909 audit): wrap flush_alltime in try/except so a
            # flush failure (disk full, serialization error) does NOT skip
            # the entire _shutdown() chain — MCP manager, EnginePool, mDNS,
            # prefix cache save, temp file cleanup would all be skipped.
            try:
                get_server_metrics().flush_alltime()
            except Exception:
                logger.error(
                    "flush_alltime() failed — continuing shutdown anyway "
                    "(ENG-12 fail-visible)",
                    exc_info=True,
                )
            # ENG-05 (#0909 audit): stop the watchdog before shutdown so it
            # does not fire SIGKILL during graceful request draining.
            stop_watchdog()
            # Issue #1959: stop shm publisher + close UDS event socket.
            try:
                from .routes_internal.route_snapshot import stop_route_publisher

                stop_route_publisher()
            except Exception:
                logger.debug("route snapshot stop failed", exc_info=True)
            # P1-10: run _shutdown even when _startup raised partway, so MCP
            # manager / engines / mDNS partly initialized get torn down. The
            # method internally None-checks every subsystem it touches.
            # OP-8 (#0907 audit): hard timeout so a slow teardown (engine
            # stop() hanging, in-flight requests not draining) cannot block
            # shutdown indefinitely. A rolling update / SIGTERM must let the
            # old instance exit within a bounded window. Env-tunable; 0
            # disables the guard (legacy behavior) for single-machine dev.
            import asyncio as _asyncio
            import os as _os

            _shutdown_timeout = float(_os.environ.get("FUSION_SHUTDOWN_TIMEOUT", "30"))
            try:
                if _shutdown_timeout > 0:
                    await _asyncio.wait_for(self._shutdown(), timeout=_shutdown_timeout)
                else:
                    await self._shutdown()
            except TimeoutError:
                logger.error(
                    "OP-8: graceful shutdown exceeded hard timeout %.1fs — "
                    "force-canceling remaining teardown (in-flight requests "
                    "may be dropped). Raise FUSION_SHUTDOWN_TIMEOUT if a "
                    "longer drain window is needed.",
                    _shutdown_timeout,
                )
            except Exception:
                logger.debug("shutdown after partial startup failed", exc_info=True)
            # P2-9: remove pid file AFTER shutdown so start.sh status still
            # reports running while the port is held during teardown.
            remove_pid_file()
        if _startup_ok:
            write_exit_status("clean")
            write_status("stopped")

    async def _startup(self):
        """Initialize engine pool, routers, and load models."""
        # Telemetry: check consent state at server startup so we can log
        # the current status for operators auditing their install.
        try:
            from fusion_mlx.telemetry import consent_source, is_enabled

            src = consent_source()
            enabled = is_enabled()
            logger.info("telemetry consent: enabled=%s source=%s", enabled, src)
        except Exception:
            logger.debug("telemetry consent check failed (non-fatal)", exc_info=True)

        # Optional wired-memory floor: keep resident model weights immune
        # to the macOS compressor during idle windows. Without this, a
        # serve that idles long enough gets its weight pages reclaimed and
        # the first request pays a full page-in (measured 17-37s on a
        # pressured 96GB host). Opt-in via FUSION_MLX_WIRED_LIMIT_MB.
        import os

        wired_mb = os.environ.get("FUSION_MLX_WIRED_LIMIT_MB", "")
        if wired_mb:
            try:
                mx.set_wired_limit(int(wired_mb) * 1024 * 1024)
                logger.info("MLX wired limit set to %d MB", int(wired_mb))
            except Exception:
                logger.warning("failed to set wired limit %s", wired_mb, exc_info=True)

        # Optional GPU heartbeat: a tiny periodic submit keeps this
        # process's Metal resources and shader pipelines resident while
        # another GPU process (e.g. a rival runtime) squeezes memory
        # between our requests. Without it the first submit after an
        # interleaved foreign request pays a 0.5-0.7s re-materialization
        # stall (measured on a shared 96GB host). Opt-in via
        # FUSION_MLX_GPU_HEARTBEAT_S (seconds between submits).
        hb_s = os.environ.get("FUSION_MLX_GPU_HEARTBEAT_S", "")
        if hb_s:
            try:
                import threading

                interval = float(hb_s)

                def _heartbeat():
                    while True:
                        time.sleep(interval)
                        try:
                            # Touch a mid-size buffer too: keeps the Metal
                            # allocator cache warm, not just the pipelines.
                            touch = mx.zeros((4 * 1024 * 1024,), mx.float32) + 1.0
                            mx.eval(touch)
                            mx.eval(mx.zeros((16,), mx.float32) + 1.0)
                            try:
                                logger.debug(
                                    "heartbeat cache_mem=%d active=%d",
                                    mx.metal.get_cache_memory(),
                                    mx.metal.get_active_memory(),
                                )
                            except Exception:
                                pass
                        except Exception:
                            pass

                threading.Thread(
                    target=_heartbeat, daemon=True, name="gpu-heartbeat"
                ).start()
                logger.info("GPU heartbeat enabled (every %ss)", interval)
            except Exception:
                logger.warning("failed to start GPU heartbeat", exc_info=True)

        # Set memory limit
        mem_cfg = self.config.memory
        if mem_cfg.ssd_cache_enabled:
            avail_mb = _available_ram_mb()
            limit_mb = (
                mem_cfg.cache_memory_mb
                if mem_cfg.cache_memory_mb
                else int(mem_cfg.cache_memory_percent * avail_mb)
            )
            if limit_mb > 0:
                mx.set_memory_limit(limit_mb)
                logger.info(
                    "MLX memory limit set to %d MB (available: %d MB)",
                    limit_mb,
                    avail_mb,
                )

        # Create engine pool with scheduler config from ServerConfig.
        # R-7: profile gate controls which modalities can load (resolved
        # in __init__ before route registration).
        self.pool = EnginePool(
            scheduler_config=self._convert_scheduler_config(),
            profile=self._profile,
            force_text=self.config.force_text,
            default_trust_remote_code=getattr(self.config, "trust_remote_code", False),
        )

        # Create and wire memory enforcer
        tier_str = getattr(mem_cfg, "tier", "balanced")
        if hasattr(tier_str, "name"):
            tier_str = tier_str.name.lower()
        # E-9 (#811): the config-file custom tier (MemoryConfig.custom_limit_mb)
        # was silently ignored at construction — only the runtime admin route set
        # the custom ceiling. Pass it here so a custom tier in settings.json takes
        # effect at boot. custom_limit_mb is None when unset; leave 0 (disabled).
        custom_ceiling_gb = 0.0
        if tier_str == "custom" and getattr(mem_cfg, "custom_limit_mb", None):
            custom_ceiling_gb = float(mem_cfg.custom_limit_mb) / 1024.0
        # OP-901 regression: some boot paths (start.sh → serve_command builds
        # the Server BEFORE _stage_server_config updates the singleton) reach
        # this point with the ServerConfig default tier ("balanced") even
        # though settings.json declares custom + ceiling — the later singleton
        # update never reaches the enforcer, which is constructed once here.
        # Fall back to settings.json directly so the operator's tier/ceiling
        # always wins at enforcer construction.
        try:
            from ._cli_base import (
                _settings_memory_custom_ceiling_gb,
                _settings_memory_guard_tier,
            )

            _sj_tier = _settings_memory_guard_tier()
            if _sj_tier and _sj_tier != tier_str:
                logger.info(
                    "memory tier override at enforcer construction "
                    "(settings.json): %s -> %s",
                    tier_str,
                    _sj_tier,
                )
                tier_str = _sj_tier
            if tier_str == "custom" and not custom_ceiling_gb:
                _sj_gb = _settings_memory_custom_ceiling_gb()
                if _sj_gb:
                    custom_ceiling_gb = float(_sj_gb)
        except Exception:  # non-fatal: settings read must never block boot
            logger.debug("settings.json memory tier fallback failed", exc_info=True)
        self.pool.set_process_memory_enforcer(
            ProcessMemoryEnforcer(
                engine_pool=self.pool,
                memory_guard_tier=tier_str,
                soft_threshold=mem_cfg.soft_threshold,
                hard_threshold=mem_cfg.hard_threshold,
                memory_guard_custom_ceiling_gb=custom_ceiling_gb,
            )
        )
        self.pool.process_memory_enforcer.start()
        self.pool.set_final_ceiling_callback(
            self.pool.process_memory_enforcer.get_final_ceiling
        )
        # #1187: configure the unified heavy-admission gate from MemoryConfig
        # (once, at boot). Heavy workloads (training/image/video) consult this
        # gate before starting compute; the env var
        # FUSION_MLX_HEAVY_ADMISSION_LINE overrides per-process.
        from .admission import get_heavy_admission_gate

        get_heavy_admission_gate().configure(
            safety_line_fraction=mem_cfg.heavy_admission_safety_line
        )
        # #1194: wire VramAllocator tier budgets from MemoryConfig (0 =
        # unbounded default). Env overrides for ops convenience; both env
        # vars are pure memory-capacity knobs.
        import os

        _p0_gb = _resolve_tier_budget_gb(
            os.environ.get("FUSION_MLX_TIER_BUDGET_P0_GB"),
            mem_cfg.tier_budget_p0_gb,
        )
        _p1_gb = _resolve_tier_budget_gb(
            os.environ.get("FUSION_MLX_TIER_BUDGET_P1_GB"),
            mem_cfg.tier_budget_p1_gb,
        )
        if _p0_gb > 0:
            self.pool.set_tier_budget("P0", int(_p0_gb * 1024**3))
        if _p1_gb > 0:
            self.pool.set_tier_budget("P1", int(_p1_gb * 1024**3))
        logger.info(
            "Tier budgets wired: P0=%.1fGB P1=%.1fGB (0=unbounded)",
            _p0_gb,
            _p1_gb,
        )
        # RC-3 (#811 audit 0906): every unload path funnels through
        # EnginePool._detach_engine, but only Server.unload_model popped
        # engine_cores — LRU eviction / admin route / TTL unloaded via
        # pool.unload_engine_async without popping, leaking a stale
        # AsyncEngineCore (holding MLX weights). Register a callback so the
        # pool keeps engine_cores in sync regardless of the trigger.
        self.pool.set_engine_detached_callback(self._drop_engine_core)

        # Populate _server_state so admin helpers that import it directly
        # (instead of using getter functions) can find engine_pool etc.
        _server_state["engine_pool"] = self.pool
        _server_state["process_memory_enforcer"] = self.pool.process_memory_enforcer
        # Issue #1959: shm routing snapshot + UDS transition events. Pure
        # optimization over HTTP /metrics polling; every failure mode inside
        # is self-disabling, so only the start call is guarded here.
        try:
            from .routes_internal.route_snapshot import start_route_publisher

            start_route_publisher()
        except Exception:
            logger.warning("route snapshot publisher failed to start", exc_info=True)
        # Initialize ModelSettingsManager for per-model settings + profiles
        settings_manager = None
        try:
            from .model_settings import ModelSettingsManager

            settings_path = Path(self.config.settings_dir)
            settings_manager = ModelSettingsManager(settings_path)
            logger.info("ModelSettingsManager initialized at %s", settings_path)
        except Exception as e:
            # ENG-01 (#0909 audit): surface as ERROR, not just warning —
            # a broken ModelSettingsManager silently degrades per-model
            # overrides and profiles.
            logger.error("Failed to initialize ModelSettingsManager: %s", e)
            self._startup_failures.append("ModelSettingsManager")

        _server_state["settings_manager"] = settings_manager
        self.pool.set_settings_manager(settings_manager)
        _server_state["default_model"] = None  # set when a model is marked default
        # Simple namespace for sampling defaults (read by admin helpers)
        import types

        _server_state["sampling"] = types.SimpleNamespace(
            max_context_window=getattr(self.config, "max_context_window", 4096),
            max_tokens=getattr(self.config, "max_tokens", 4096),
            temperature=0.7,
            top_p=0.9,
            top_k=0,
            repetition_penalty=1.0,
        )

        # Create request router
        # RT-12 (#0909 audit): pass cloud_fallback_consent so the
        # RequestRouter consent gate is consistent with SmartRouter.
        self.request_router = RequestRouter(
            cloud_fallback_consent=self.config.cloud_fallback_consent,
        )

        # Create cloud router if enabled
        if self.config.cloud_router_enabled:
            import os

            cloud_model = self.config.cloud_router_model or os.environ.get(
                "FUSION_CLOUD_MODEL"
            )
            if not cloud_model:
                # Fail visibly — CloudRouter requires a target model string.
                # Booting with --cloud-router but no --cloud-model used to crash
                # with a cryptic TypeError (#809 P0).
                raise RuntimeError(
                    "Cloud router enabled but no cloud model configured. "
                    "Pass --cloud-model <litellm-string> or set "
                    "FUSION_CLOUD_MODEL in the environment."
                )
            self.cloud_router = CloudRouter(
                cloud_model=cloud_model,
                api_key=self.config.cloud_router_api_key,
                api_base=getattr(self.config, "cloud_router_api_base", None),
                threshold=self.config.cloud_router_threshold,
            )
            logger.info(
                "CloudRouter enabled: target=%s threshold=%d",
                cloud_model,
                self.config.cloud_router_threshold,
            )
            # Inject cloud_router into request_router so route_chat can
            # use it (was previously created but never connected).
            self.request_router.cloud_router = self.cloud_router

        # Inject context into route modules (only for mounted routes)
        global _server_instance
        _server_instance = self
        _mounted = set(self._profile_mounted_routes)
        # ARCH-02 (#0909 audit): removed duplicate set_ollama_context call
        # (was called at L1721 and L1723 — copy-paste bug exposing implicit
        # call-order dependency).
        set_ollama_context(self.pool)
        set_openai_context(self.pool, self.request_router)
        set_anthropic_context(self.pool)
        set_responses_context(self.pool)
        if "images" in _mounted:
            from .api.images import set_images_context

            set_images_context(self.pool)
        if "images_sr" in _mounted:
            from .api.images_sr import set_images_sr_context

            set_images_sr_context(self.pool)
        if "videos" in _mounted:
            from .api.videos_routes import set_videos_context

            set_videos_context(self.pool)
        if "audio" in _mounted:
            from .api.audio_routes import set_audio_context

            set_audio_context(self.pool)
        if "openclaw" in _mounted or "agent" in _mounted:
            from .api.openclaw_routes import set_openclaw_agent_pool

            set_openclaw_agent_pool(self.pool)
        if "mcp" in _mounted:
            from .api.mcp_routes import set_mcp_manager_getter

            set_mcp_manager_getter(lambda: None)  # placeholder, replaced below

        # Wire MCP client manager
        _mcp_manager = None
        if "mcp" in _mounted:
            try:
                from .mcp import MCPClientManager, load_mcp_config

                mcp_config = load_mcp_config(settings=getattr(self, "settings", None))
                if mcp_config.servers:
                    _mcp_manager = MCPClientManager(mcp_config)
                    await _mcp_manager.start()
                    set_mcp_manager_getter(lambda: _mcp_manager)
                    logger.info(
                        "MCP manager started: %d servers configured",
                        len(mcp_config.servers),
                    )
                else:
                    logger.info("MCP: no servers configured, MCP disabled")
            except FileNotFoundError:
                logger.info("MCP: no config found, MCP disabled")
            except ImportError as e:
                logger.info("MCP SDK not installed, MCP disabled: %s", e)
            except Exception as e:
                # ENG-01 (#0909 audit): surface MCP init failure at ERROR —
                # a broken MCP manager means tool-calling routes silently fail.
                logger.error("MCP init failed: %s", e)
                self._startup_failures.append("MCP")
        _server_state["mcp_manager"] = _mcp_manager
        if "embeddings" in _mounted:
            from .api.embeddings_routes import set_embeddings_context

            set_embeddings_context(self.pool, _server_state)
        if "rerank" in _mounted:
            from .api.rerank_routes import set_rerank_context

            set_rerank_context(self.pool, _server_state)
        if "ner" in _mounted:
            from .api.ner_routes import set_ner_context

            set_ner_context(self.pool, _server_state)
        if "ocr" in _mounted:
            from .api.ocr_routes import set_ocr_context

            set_ocr_context(self.pool)
        if "threed" in _mounted:
            from .api.threed_routes import set_threed_context

            set_threed_context(self.pool, _server_state)
        set_reasoning_context(self.pool)
        set_sessions_context(self.pool, _server_state)
        set_models_context(self.pool)

        # Wire fine-tune service
        from .admin.fine_tune_route import _get_adapter_registry, set_fine_tune_context
        from .training.service import FineTuneService

        _fine_tune_svc = FineTuneService()
        _fine_tune_svc.set_engine_pool(self.pool)
        _fine_tune_svc.set_loop(asyncio.get_running_loop())
        _adapter_registry = _get_adapter_registry()
        set_fine_tune_context(
            self.pool, _fine_tune_svc, adapter_registry=_adapter_registry
        )
        from .api.openai._common import set_openai_adapter_registry

        set_openai_adapter_registry(_adapter_registry)
        self._training_services.append(_fine_tune_svc)

        # Wire activation readout + guarded delta apply (#1751)
        from .admin.activation_route import set_activation_context

        set_activation_context(self.pool)

        # Wire GRPO service (#363)
        from .admin.fine_tune_route import set_grpo_context
        from .training.grpo_service import GRPOService

        _grpo_svc = GRPOService()
        _grpo_svc.set_engine_pool(self.pool)
        _grpo_svc.set_loop(asyncio.get_running_loop())
        set_grpo_context(self.pool, _grpo_svc)
        self._training_services.append(_grpo_svc)

        # Wire RFT (rejection-sampling fine-tuning) service (#9)
        from .admin.fine_tune_route import set_rft_context
        from .training.rft_service import RFTService

        _rft_svc = RFTService()
        _rft_svc.set_engine_pool(self.pool)
        _rft_svc.set_loop(asyncio.get_running_loop())
        set_rft_context(self.pool, _rft_svc)
        self._training_services.append(_rft_svc)

        # Wire VLM (vision-language) fine-tune service (#797)
        from .admin.fine_tune_route import set_vlm_context
        from .training.vlm_service import VLMFineTuneService

        _vlm_svc = VLMFineTuneService()
        _vlm_svc.set_engine_pool(self.pool)
        _vlm_svc.set_loop(asyncio.get_running_loop())
        set_vlm_context(self.pool, _vlm_svc)
        self._training_services.append(_vlm_svc)

        # Wire DPO/ORPO service (#399)
        from .admin.fine_tune_route import set_dpo_context
        from .training.dpo_service import DPOService

        _dpo_svc = DPOService()
        _dpo_svc.set_engine_pool(self.pool)
        _dpo_svc.set_loop(asyncio.get_running_loop())
        set_dpo_context(self.pool, _dpo_svc)
        self._training_services.append(_dpo_svc)

        # Wire reward-model training service (#424)
        from .admin.fine_tune_route import set_reward_context
        from .training.reward_service import RewardService

        _reward_svc = RewardService()
        _reward_svc.set_engine_pool(self.pool)
        _reward_svc.set_loop(asyncio.get_running_loop())
        set_reward_context(self.pool, _reward_svc)
        self._training_services.append(_reward_svc)

        # Wire voice fine-tune service (#1336). No engine pool: Kokoro voice
        # training loads its own model and touches no served engine, so the
        # service is only registered for _process_queue rechecks + shutdown.
        from .admin.fine_tune_route import set_voice_context
        from .training.voice_service import VoiceService

        _voice_svc = VoiceService()
        _voice_svc.set_loop(asyncio.get_running_loop())
        set_voice_context(self.pool, _voice_svc)
        self._training_services.append(_voice_svc)

        # #1187: register every training service as a recheck target so
        # /v1/admission/resume wakes deferred jobs (WeakSet — dead services
        # drop out automatically; configure() already ran at enforcer init).
        from .admission import get_heavy_admission_gate

        _admission_gate = get_heavy_admission_gate()
        for _svc in self._training_services:
            _admission_gate.add_recheck_target(_svc)
        logger.info(
            "heavy admission gate: %d training services registered as recheck targets",
            len(self._training_services),
        )

        # Auto-add adapters dir to FUSION_LORA_ALLOWED_DIRS so trained
        # adapters can be served via EnginePool hot-swap without manual env config
        import os
        from pathlib import Path as _P

        _adapters_dir = str(_P.home() / ".fusion-mlx" / "adapters")
        _allowed = os.environ.get("FUSION_LORA_ALLOWED_DIRS", "")
        if _allowed:
            _dirs = [d.strip() for d in _allowed.split(":") if d.strip()]
        else:
            _dirs = []
        if _adapters_dir not in _dirs:
            _dirs.append(_adapters_dir)
            os.environ["FUSION_LORA_ALLOWED_DIRS"] = ":".join(_dirs)
            logger.info("Added %s to FUSION_LORA_ALLOWED_DIRS", _adapters_dir)

        # Wire admin getters so require_admin can access global settings/auth
        set_admin_getters(
            state_getter=lambda: _server_state,
            pool_getter=lambda: self.pool,
            settings_manager_getter=lambda: _server_state.get("settings_manager"),
            global_settings_getter=lambda: self.settings,
        )

        # Initialize HFDownloader so admin download routes work
        if self.config.model_dir:
            try:
                from .admin.hf_downloader import HFDownloader

                hf_dl = HFDownloader(model_dir=self.config.model_dir)
                set_hf_downloader(hf_dl)
                logger.info(
                    "HFDownloader initialized with model_dir=%s", self.config.model_dir
                )
            except Exception as e:
                # ENG-01 (#0909 audit): surface at ERROR — broken HFDownloader
                # means admin download routes silently fail.
                logger.error("Failed to initialize HFDownloader: %s", e)
                self._startup_failures.append("HFDownloader")

        # Initialize the oQ quantizer, ModelScope downloader, and HF uploader.
        # All three share a refresh callback that re-discovers models in the
        # pool after a download/quantization completes (mirrors fusion-mlx wiring).
        if self.config.model_dir:
            model_dirs = list(self.config.model_dirs or [self.config.model_dir])

            async def _refresh_models_after_task():
                if self.pool is None:
                    return
                await self.pool.discover_models_async(self.config.model_dir)
                logger.info("Model pool refreshed after admin task completion")

            # oQ Quantizer (always available — only needs mlx)
            try:
                from .admin.oq_manager import OQManager

                set_oq_manager(
                    OQManager(
                        model_dirs=model_dirs,
                        on_complete=_refresh_models_after_task,
                        settings_manager=settings_manager,
                    )
                )
                logger.info("oQ Quantizer initialized")
            except Exception as e:
                # ENG-01 (#0909 audit): surface at ERROR — broken oQManager
                # means quantization routes silently fail.
                logger.error("Failed to initialize oQManager: %s", e)
                self._startup_failures.append("oQManager")

            # ModelScope downloader (requires modelscope SDK)
            try:
                from .admin.ms_downloader import MS_SDK_AVAILABLE, MSDownloader

                if MS_SDK_AVAILABLE:
                    set_ms_downloader(
                        MSDownloader(
                            model_dir=self.config.model_dir,
                            on_complete=_refresh_models_after_task,
                        )
                    )
                    logger.info("ModelScope Downloader initialized")
                else:
                    logger.info("ModelScope SDK not installed, MS downloader disabled")
            except Exception as e:
                logger.error("Failed to initialize MSDownloader: %s", e)
                self._startup_failures.append("MSDownloader")

            # HuggingFace uploader (requires huggingface_hub, lazy per-call)
            try:
                from .admin.hf_uploader import HFUploader

                set_hf_uploader(HFUploader(model_dirs=model_dirs))
                logger.info("HF Uploader initialized")
            except Exception as e:
                logger.error("Failed to initialize HFUploader: %s", e)
                self._startup_failures.append("HFUploader")

        # Apply model aliases
        aliases = {**self.config.model_aliases}
        if aliases:
            logger.info("Applied %d model aliases", len(aliases))

        # Auto-discover and register models in pool
        if self.config.model_dir:
            # #1758: scan every configured root (settings.json
            # model.model_dirs), not just the primary model_dir.
            scan_dirs = list(self.config.model_dirs or [self.config.model_dir])
            await self.pool.discover_models_async(scan_dirs)
            logger.info(
                "Discovered %d models in %s",
                self.pool.model_count,
                scan_dirs,
            )

        # Auto-pin locked embedding model so memory enforcer never evicts it
        locked_embed = self.config.embedding_model_locked
        if locked_embed:
            entry = self.pool.get_entry(locked_embed)
            if entry is not None:
                self.pool.set_pinned(locked_embed, True)
                logger.info(
                    "Embedding model %s pinned (embedding_model_locked)", locked_embed
                )
            else:
                logger.warning(
                    "embedding_model_locked=%s not found in pool", locked_embed
                )

        # Single-model ``serve --model <X>`` path: load_model() staged the
        # resolved model on ``_pending_single_model`` before uvicorn started.
        # The pool now exists, so load + register the engine via the same
        # AsyncEngineCore single-engine path the benchmark uses (preserves the
        # rich scheduler config: kv quant, prefix cache, spec-decode knobs).
        if _pending_single_model:
            await self._load_single_model(_pending_single_model)

        # Preload models from PRELOAD_MODELS env var or settings.json
        await self._preload_models()

        # #2081: boot-path reconcile registers persisted adapter state but
        # must NOT eagerly load engines — a persisted adapter for a large
        # base model otherwise pulls tens of GB during startup and gets the
        # boot jetsam-killed under host memory pressure.
        await _adapter_registry.reconcile(self.pool, remount=False)

        # Load prefix cache from disk (best-effort)
        try:
            from .runtime.cache import load_prefix_cache_from_disk

            await load_prefix_cache_from_disk()
        except Exception as e:
            # ENG-01 (#0909 audit): surface at WARNING (not debug) — a failed
            # prefix cache load means cold starts; operator should know.
            logger.warning("prefix cache load failed (non-fatal): %s", e)
            self._startup_failures.append("prefix_cache_load")

        # Initialize GUI database (for compat layer)
        if get_database_manager:
            try:
                get_database_manager()
                logger.info("GUI database initialized")
            except Exception as e:
                logger.warning(f"GUI database init failed (non-fatal): {e}")

        logger.info("fusion-mlx startup complete")

        # Security: warn if running without API key authentication
        try:
            from .middleware.auth import _get_configured_api_key

            if _get_configured_api_key() is None:
                logger.warning(
                    "SECURITY: No API key configured — all endpoints allow "
                    "anonymous access. Set auth.api_key in "
                    "~/.fusion-mlx/settings.json or pass --api-key for "
                    "production deployments."
                )
        except Exception:
            # ENG-01 (#0909 audit): was bare `pass` — a broken auth config
            # check should at least log, not silently disappear.
            logger.error(
                "Failed to check API key configuration for security warning",
                exc_info=True,
            )
            self._startup_failures.append("security_check")

        # mDNS/Bonjour cluster advertising (#264 part 2)
        if getattr(self.config, "cluster_advertise", False):
            # CL-5 (#811 audit 0906): this node serves HTTP plaintext on the
            # advertised port. Node-to-node prompt/completion traffic is
            # unencrypted — an on-subnet sniffer reads prompts. fusion-mlx
            # does not terminate TLS in-process (that is the reverse
            # proxy / fusion-gateway's job). Fail visibly: warn loudly so an
            # operator deploying cluster advertising on a shared subnet
            # knows to put the node behind a TLS-terminating gateway, or set
            # FUSION_CLUSTER_TLS_ACK to acknowledge the plaintext risk.
            if not os.environ.get("FUSION_CLUSTER_TLS_ACK", "").strip():
                logger.warning(
                    "CL-5 (#811 audit 0906): cluster advertising is ON but "
                    "this node serves plaintext HTTP — node-to-node prompt "
                    "traffic is unencrypted and sniffable on the subnet. "
                    "Deploy behind a TLS-terminating gateway (fusion-gateway) "
                    "or set FUSION_CLUSTER_TLS_ACK=1 to acknowledge the risk."
                )
            try:
                from .cluster.mdns import MdnsAdvertiser, build_txt_records

                snapshot = _node_load_snapshot(self.pool, self.config)
                txt = build_txt_records(snapshot)
                self._mdns = MdnsAdvertiser(
                    node_id=snapshot["node_id"],
                    host=snapshot["host"],
                    port=snapshot["port"],
                    txt_records=txt,
                )
                await self._mdns.start(
                    refresh_fn=lambda: _node_load_snapshot(self.pool, self.config)
                )
            except Exception:
                logger.warning(
                    "mDNS: advertising failed to start (non-fatal)", exc_info=True
                )

        # Multi-instance load balancing (#811) — OPT-IN. Bootstrap peers
        # into the NodeRegistry and start a health monitor, activating the
        # dormant cluster self-heal layer for single-host multi-port
        # deployments. With cluster_lb_enabled off (default), this is a no-op
        # and single-instance behavior is unchanged.
        if getattr(self.config, "cluster_lb_enabled", False):
            try:
                from .cluster.peer_lb import bootstrap_peers, start_health_monitor

                count = await bootstrap_peers(self.config)
                if count > 0:
                    self._cluster_lb_monitor = await start_health_monitor(
                        interval=float(
                            getattr(self.config, "cluster_lb_health_interval", 5.0)
                        ),
                        max_missed=int(
                            getattr(self.config, "cluster_lb_health_max_missed", 3)
                        ),
                    )
                    logger.info("cluster_lb (#811): activated with %d peer(s)", count)
                    # PR-D11.1 (L14): weighted round-robin router. Activates
                    # only when cluster_weights is non-empty. Coexists with
                    # the least-loaded LB — supplements, does not replace.
                    from .cluster.router import bootstrap_weighted

                    wcount = await bootstrap_weighted(self.config)
                    if wcount > 0:
                        logger.info(
                            "cluster_router (#D11.1): weighted routing "
                            "activated with %d backend(s)",
                            wcount,
                        )
                else:
                    logger.warning(
                        "cluster_lb (#811): enabled but no valid peers "
                        "configured — running in single-instance mode"
                    )
            except Exception:
                # ENG-01 (#0909 audit): surface at ERROR — a failed cluster
                # LB activation means multi-instance routing silently broken.
                logger.error(
                    "cluster_lb (#811): activation failed (non-fatal)",
                    exc_info=True,
                )
                self._startup_failures.append("cluster_lb")

        # ENG-01 (#0909 audit): if any subsystems failed during startup,
        # log a prominent summary so operators know what is broken before
        # the "startup complete" message. Previously these were all silent.
        if self._startup_failures:
            logger.warning(
                "startup completed with %d failed subsystem(s): %s — "
                "affected features may be unavailable",
                len(self._startup_failures),
                ", ".join(self._startup_failures),
            )

        # #1220: union-web shell module registration + heartbeat (PRD §5.2).
        # Env-gated (FUSION_SHELL_GATEWAY_URL + FUSION_GATEWAY_ADMIN_KEY);
        # a dead gateway is logged per-round-trip, never fatal here.
        try:
            from .shell_registry import run_shell_registry, shell_registration_enabled

            if shell_registration_enabled():
                self._shell_registry_task = asyncio.create_task(
                    run_shell_registry(), name="shell_registry_1220"
                )
                logger.info("shell registry (#1220): heartbeat task started")
        except Exception:
            logger.error("shell registry (#1220): task start failed", exc_info=True)
            self._startup_failures.append("shell_registry")

    async def _shutdown(self):
        """Graceful shutdown."""
        logger.info("fusion-mlx shutting down...")

        # #1220: stop the shell registry heartbeat before anything else —
        # a cancelled gateway poll must not delay engine teardown.
        if self._shell_registry_task is not None:
            self._shell_registry_task.cancel()
            try:
                await self._shell_registry_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("shell registry cancel failed (non-fatal)", exc_info=True)
            self._shell_registry_task = None

        # Stop MCP manager
        _mcp_mgr = _server_state.get("mcp_manager")
        if _mcp_mgr:
            try:
                await _mcp_mgr.stop()
                logger.info("MCP manager stopped")
            except Exception as e:
                logger.debug("MCP manager stop failed (non-fatal): %s", e)

        # mDNS: unregister service before teardown
        if self._mdns is not None:
            try:
                await self._mdns.stop()
                logger.info("mDNS: advertising stopped")
            except Exception:
                logger.debug("mDNS: stop failed (non-fatal)", exc_info=True)
            self._mdns = None

        # Multi-instance LB (#811): stop the health monitor
        if self._cluster_lb_monitor is not None:
            try:
                from .cluster.peer_lb import stop_health_monitor

                await stop_health_monitor(self._cluster_lb_monitor)
                logger.info("cluster_lb (#811): health monitor stopped")
            except Exception:
                logger.debug(
                    "cluster_lb: monitor stop failed (non-fatal)", exc_info=True
                )
            self._cluster_lb_monitor = None

        # Telemetry: fire the session_end hook registered by cli.py.
        # SIGTERM from systemd/Docker/K8s triggers FastAPI lifespan
        # shutdown, NOT atexit, so without this the session_end event
        # would be lost. The latch inside fire_session_end_hook makes
        # the second invocation (atexit fallback) a no-op.
        try:
            from fusion_mlx.telemetry.emit import fire_session_end_hook

            fire_session_end_hook()
        except Exception:
            logger.debug("telemetry session_end hook failed (non-fatal)", exc_info=True)

        # Cleanup GUI resources
        if close_database:
            try:
                from fusion_mlx.gui_compat.inference_queue_manager import (
                    shutdown_inference_manager,
                )
                from fusion_mlx.gui_compat.model_manager import shutdown_model_manager

                shutdown_inference_manager()
                shutdown_model_manager()
                close_database()
                logger.info("GUI resources cleaned up")
            except Exception as e:
                logger.warning(f"GUI cleanup warning: {e}")
        # ENG-02 (#0909 audit): cancel pending training tasks BEFORE
        # pool.shutdown so in-flight training jobs don't outlive the
        # event loop. Previously training services had no cleanup path.
        for svc in self._training_services:
            try:
                await svc.shutdown()
            except Exception:
                logger.debug(
                    "training service shutdown failed (non-fatal)",
                    exc_info=True,
                )
        self._training_services.clear()

        try:
            from .admin.eval_jobs import shutdown_eval_jobs

            await shutdown_eval_jobs()
        except Exception:
            logger.error("Eval job shutdown failed", exc_info=True)

        # ENG-02 (#0909 audit): wrap pool.shutdown() in try/except so a
        # failure here doesn't skip prefix cache save, temp cleanup, and
        # mx.clear_cache() — the entire shutdown chain must complete.
        if self.pool:
            try:
                await self.pool.shutdown()
            except Exception as e:
                logger.error(
                    "pool.shutdown() failed: %s — continuing shutdown "
                    "to save prefix cache and clean temp files (ENG-02)",
                    e,
                )

        # A-P1-5 (#0908 audit): save prefix cache AFTER pool.shutdown Phase 1
        # (abort+drain) completes — no in-flight requests mutating the cache
        # during save → consistent snapshot. The prefix cache is process-level
        # (survives engine unload), so saving post-shutdown is safe.
        try:
            await _shutdown_save_prefix_cache()
        except Exception as e:
            logger.debug("prefix cache save failed (non-fatal): %s", e)
        try:
            from .utils.video import cleanup_all_temp_files

            cleaned = cleanup_all_temp_files()
            if cleaned:
                logger.info("Cleaned up %d temp video files on shutdown", cleaned)
        except Exception:
            logger.debug("temp video file cleanup failed (non-fatal)", exc_info=True)
        try:
            from ._tempfile_safe import _atexit_reap_all

            _atexit_reap_all()
        except Exception:
            logger.debug("tempfile_safe reap failed (non-fatal)", exc_info=True)
        mx.clear_cache()
        logger.info("fusion-mlx shutdown complete")
        # fix-0911 §3: signal the parent-watchdog orphan path that
        # graceful shutdown finished (cache saved, pool torn down) so it
        # skips the SIGKILL fallback instead of truncating serialization.
        try:
            from ._parent_watchdog import signal_shutdown_complete

            signal_shutdown_complete()
        except Exception:
            logger.debug("signal_shutdown_complete wiring failed", exc_info=True)

    async def load_model(self, model_id: str, **kwargs):
        """Dynamically load a model via the engine pool."""
        if self.pool is None:
            raise RuntimeError("Server not started")
        async with self._load_lock:
            resolved = resolve_model_id(model_id)
            engine = await self.pool.get_engine(resolved)
            logger.info(
                "Loaded model %s into pool (engine=%s)", model_id, type(engine).__name__
            )

    async def unload_model(self, model_id: str):
        """Unload a model from the pool."""
        core = self.engine_cores.pop(model_id, None)
        if core:
            await core.stop()
        if self.pool:
            self.pool.unload_engine(model_id)
        logger.info("Unloaded model %s from pool", model_id)

    def _drop_engine_core(self, model_id: str) -> None:
        # RC-3 (#811 audit 0906): pop is idempotent — unload_model already
        # pops and fires this on the same path, so a missing key is normal.
        self.engine_cores.pop(model_id, None)
        logger.debug("RC-3: engine_cores dropped detached model %s", model_id)

    def _canonical_single_model_target(self, served: str, model_path: str):
        # #1347: settings default_model is a HF repo id ("org/name") while the
        # pool registry keys the same weights by their flattened cache-dir name
        # ("org--name"). Registering the boot engine under the raw settings
        # string left the registry entry engine-less, so the first request
        # naming the repo-key form loaded a SECOND engine for weights already
        # resident (2.2GB LM + 2.8GB VLM here; split prefix caches; an extra
        # PagedSSDCacheManager). Adopt the registry entry instead: its key
        # becomes the served name, its model_path the load target (also fixes
        # path-based lookups, which resolved the relative settings string
        # against the server CWD before).
        pool = getattr(self, "pool", None)
        if pool is None:
            return served, model_path
        try:
            canonical = pool._resolve_hf_repo_id(model_path)
        except Exception:
            logger.debug(
                "canonical single-model resolve failed for %s",
                model_path,
                exc_info=True,
            )
            return served, model_path
        if canonical == model_path:
            # #1808: registry miss — try the settings-alias chain so a boot
            # target spelled as a settings alias / model_dirs name still
            # binds to the discovered registry entry. The canonical
            # entry.model_path is what drafter discovery sees; a raw alias
            # would fall through to spec-decode-off (AR-only).
            alias_resolver = getattr(pool, "resolve_model_id", None)
            settings_manager = getattr(pool, "_settings_manager", None)
            if alias_resolver is not None and settings_manager is not None:
                try:
                    by_alias = alias_resolver(served, settings_manager)
                except Exception:
                    logger.debug(
                        "canonical single-model alias resolve failed for %s",
                        served,
                        exc_info=True,
                    )
                    by_alias = served
                if by_alias != served and by_alias in pool._entries:
                    logger.info(
                        "Single-model target %r resolved via settings alias to "
                        "registry entry %r",
                        served,
                        by_alias,
                    )
                    canonical = by_alias
            if canonical == model_path:
                return served, model_path
        entry = pool._entries.get(canonical)
        if entry is None:
            return served, model_path
        if getattr(entry, "engine", None) is not None:
            logger.warning(
                "Single-model target %r maps to registry entry %r which is "
                "already loaded — registering the alias only",
                served,
                canonical,
            )
            return served, model_path
        entry_path = getattr(entry, "model_path", "") or ""
        logger.info(
            "Single-model target %r is the registry entry %r — reusing it "
            "(no duplicate engine), load path %s",
            served,
            canonical,
            entry_path or model_path,
        )
        return canonical, (entry_path or model_path)

    async def _load_single_model(self, pending: dict) -> None:
        # Load the staged single model (``serve --model <X>``) into the pool.
        # Runs in _startup after the pool exists. Dispatches to the correct
        # engine type: DiffusionEngine for diffusion_gemma models,
        # BatchedEngine for everything else. Then registers it under the
        # served name + original name so routes resolve it via the pool
        # exactly like a discovered model.
        model_path = pending["model_path"]
        served = pending.get("served_model_name") or model_path
        served, model_path = self._canonical_single_model_target(served, model_path)
        # #1301: the engine and the pool read the same object — load_model()
        # stamped the serve-built SchedulerConfig onto self.config.scheduler.
        scheduler_config = self.config.scheduler
        stream_interval = pending.get("stream_interval", 1)

        # Issue #256: detect diffusion_gemma from config and route to
        # DiffusionEngine instead of BatchedEngine.
        _is_diffusion = False
        try:
            import json
            from pathlib import Path

            cfg_path = Path(model_path) / "config.json"
            if cfg_path.exists():
                with open(cfg_path) as f:
                    cfg = json.load(f)
                _is_diffusion = (
                    cfg.get("model_type", "").lower().replace("-", "_")
                    == "diffusion_gemma"
                )
        except Exception:  # noqa: BLE001
            # FT-P4-4 (#0907 audit): silent pass here defaulted _is_diffusion
            # to False on any config read/parse error, so a diffusion model
            # whose config.json was corrupt/unreadable loaded via the wrong
            # engine (BatchedEngine) and failed later with a cryptic shape
            # error instead of a clear "could not classify" message. Log the
            # real cause so the operator can fix the config or move the file.
            logger.warning(
                "Failed to read/parse %s/config.json for diffusion "
                "classification — defaulting to non-diffusion (BatchedEngine). "
                "If this model is diffusion_gemma, it will fail to load; "
                "fix the config file or report the path.",
                model_path,
                exc_info=True,
            )

        logger.info(
            "Loading single model: %s (diffusion=%s)", model_path, _is_diffusion
        )
        if pending.get("force_text"):
            logger.info(
                "text-only: force_text=True on single-model load — engine is "
                "BatchedEngine; vision requests will fail (set via "
                "--text-only/--no-mllm)"
            )
        if _is_diffusion:
            from .runtime.diffusion_lane import DiffusionEngine

            engine = DiffusionEngine(
                model_name=model_path,
                scheduler_config=scheduler_config,
            )
        else:
            # Resolve per-model settings (dflash2_disabled, ttl, etc.) so
            # the single-model serve path gets the same settings as the pool
            # load_model path. Without this, model_settings is None and gates
            # like dflash2_disabled never fire for CLI-served models.
            _ms = None
            _sm = getattr(self.pool, "_settings_manager", None)
            if _sm is not None:
                _ms = _sm.get_settings(model_path)
            # #1349: the adopted registry entry is typed by discovery. Loading
            # a BatchedEngine for a vlm-typed entry silently downgraded vision
            # (same weights, but images rejected/ignored) relative to what a
            # lazy pool load produces. Mirror the pool: VLM unless the
            # operator asked for text-only.
            _entry = self.pool._entries.get(served)
            _entry_type = getattr(_entry, "engine_type", "") if _entry else ""
            if _entry_type == "vlm" and not pending.get("force_text"):
                from .engines.vlm import VLMBatchedEngine

                logger.info("Loading model as VLM (registry type=vlm): %s", served)
                engine = VLMBatchedEngine(
                    model_name=model_path,
                    scheduler_config=scheduler_config,
                    stream_interval=stream_interval,
                    model_settings=_ms,
                )
            else:
                from .engines.batched import BatchedEngine

                engine = BatchedEngine(
                    model_name=model_path,
                    trust_remote_code=pending.get("trust_remote_code", False),
                    scheduler_config=scheduler_config,
                    stream_interval=stream_interval,
                    model_settings=_ms,
                    lora_path=pending.get("lora_path"),
                )
        # #1194: close the tier-budget bypass — this path creates engines
        # directly and never went through EnginePool._load_engine. Estimate
        # on-disk weights and enforce the P0 tier budget BEFORE the load;
        # a rejection here is a loud boot failure (default budget 0 =
        # unbounded, so nothing changes for existing deploys).
        _single_size = _estimate_single_model_size(model_path)
        if _single_size > 0:
            _ok, _reason = self.pool.check_tier_budget("P0_DYNAMIC", _single_size)
            if not _ok:
                from .exceptions import ModelTooLargeError

                logger.error(
                    "Single-model load rejected by tier budget for '%s': %s",
                    served,
                    _reason,
                )
                get_server_metrics().record_tier_budget_rejection("P0", served)
                raise ModelTooLargeError(
                    served,
                    _single_size,
                    self.pool._tier_budgets_bytes.get("P0", 0),
                    message=_reason,
                )
        await engine.start()
        self.pool.register_engine(
            served, engine, model_path=model_path, estimated_size=_single_size
        )
        orig = pending.get("original_name")
        aliases = []
        if orig and orig != served:
            aliases.append(orig)
        # #1347: canonicalization may have replaced an explicit
        # --served-model-name with the registry key; keep the operator's name
        # as an alias so requests using it still resolve.
        explicit = pending.get("served_model_name")
        if explicit and explicit != served and explicit not in aliases:
            aliases.append(explicit)
        for alias in aliases:
            # Alias entry: omit estimated_size — the served-name entry already
            # carries the size, and a second entry with the same size would
            # double-count _current_model_memory / tier_resident_bytes.
            # #1592: mark it alias_of=served so reporting layers (/health
            # loaded_models, memory tiers, per-model series) count the
            # resident engine once, under the canonical key.
            self.pool.register_engine(
                alias, engine, model_path=model_path, alias_of=served
            )
        # Track for unload/shutdown (unload_model calls core.stop()).
        self.engine_cores[served] = engine
        logger.info(
            "Single model registered: %s (engine=%s)", served, type(engine).__name__
        )

    async def _preload_models(self) -> None:
        import json as _json
        import os

        # Resolve preload list: PRELOAD_MODELS env > settings.json model.preload
        preload_str = os.environ.get("PRELOAD_MODELS", "").strip()
        if not preload_str:
            # Read model.preload from settings.json directly (same key layout
            # start.sh uses for model.model_dir)
            settings_path = Path(self.config.settings_dir) / "settings.json"
            if settings_path.exists():
                try:
                    raw = _json.loads(settings_path.read_text())
                    model_cfg = raw.get("model", {})
                    if isinstance(model_cfg, dict):
                        preload_val = model_cfg.get("preload")
                        if isinstance(preload_val, list):
                            preload_str = ",".join(preload_val)
                        elif isinstance(preload_val, str):
                            preload_str = preload_val
                except Exception as e:
                    logger.debug("Failed to read model.preload from settings: %s", e)
        if not preload_str:
            return

        model_ids = [m.strip() for m in preload_str.split(",") if m.strip()]
        if not model_ids:
            return

        _server_state["preloading"] = True
        logger.info("Preloading %d model(s): %s", len(model_ids), model_ids)

        loaded = []
        failed = []
        for model_id in model_ids:
            try:
                resolved = resolve_model_id(model_id)
                engine = await self.pool.get_engine(resolved)
                loaded.append(model_id)
                logger.info(
                    "Preloaded model %s (resolved=%s, engine=%s)",
                    model_id,
                    resolved,
                    type(engine).__name__,
                )
            except Exception as e:
                failed.append(model_id)
                logger.error(
                    "Failed to preload model %s: %s: %s",
                    model_id,
                    type(e).__name__,
                    e,
                )

        _server_state["preloading"] = False
        if loaded:
            logger.info(
                "Preload complete: %d loaded, %d failed", len(loaded), len(failed)
            )
        if failed:
            logger.warning("Preload failures: %s", failed)


def _available_ram_mb() -> int:
    """Get truly available system RAM in MB, using psutil."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        # Reserve 4 GB for OS + other processes as a safety margin
        return max(0, int(vm.available // (1024 * 1024)) - 4096)
    except Exception:
        return 16 * 1024  # fallback: 12 GB effective (16 - 4 GB reserve)


def create_app(config: ServerConfig | None = None) -> FastAPI:
    """Create the FastAPI app (convenience function for external use)."""
    server = Server(config)
    return server.app


def main():
    """CLI entry point for `fusion-mlx serve`."""
    import argparse

    parser = argparse.ArgumentParser(description="fusion-mlx server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=11434, help="Port")
    parser.add_argument("--model-dir", default=None, help="Model directory")
    parser.add_argument(
        "--memory-tier",
        choices=["safe", "balanced", "aggressive", "custom", "auto"],
        default="auto",
        help="Memory enforcement tier (auto = derive from unified memory size)",
    )
    parser.add_argument(
        "--ssd-cache", action="store_true", help="Enable SSD cold layer"
    )
    parser.add_argument(
        "--cloud-router", action="store_true", help="Enable cloud fallback"
    )
    parser.add_argument(
        "--cloud-consent",
        action="store_true",
        help="Consent to cloud fallback (RT-12 gate). Prompts above the "
        "cloud router threshold may leave the local process. Required with "
        "--cloud-router for cloud routing to actually trigger.",
    )
    parser.add_argument("--cloud-api-key", default=None, help="Cloud router API key")
    parser.add_argument(
        "--cloud-model",
        default=None,
        help="Cloud router target model (litellm string, e.g. anthropic/claude-sonnet-4-5)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help=(
            "API key for authentication (if not set, falls back to "
            "settings.json auth.api_key; if neither, no auth required)"
        ),
    )
    args = parser.parse_args()

    # Route both the standalone entry and the shared serve command through
    # _boot_api_key so env-only sidecars keep the bearer out of argv/ps.
    global _api_key
    _api_key = _boot_api_key(args.api_key)
    logger.info(
        "server entry: api_key resolved (source=%s)",
        "argv" if args.api_key else "env" if _api_key else "none",
    )

    config = ServerConfig(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
    )
    if args.memory_tier == "auto":
        # OP-901 (defect 4): prefer settings.json memory.memory_guard_tier
        # over auto-detect so an operator's `custom` + ceiling applies at
        # boot without a CLI flag. Explicit --memory-tier still wins.
        from ._cli_base import apply_settings_memory_tier

        apply_settings_memory_tier(config, cli_tier="auto")
    else:
        config.memory.tier = getattr(
            config.memory.tier.__class__, args.memory_tier, config.memory.tier
        )
    config.memory.ssd_cache_enabled = args.ssd_cache
    config.cloud_router_enabled = args.cloud_router
    if args.cloud_consent:
        config.cloud_fallback_consent = True
    if args.cloud_api_key:
        config.cloud_router_api_key = args.cloud_api_key
    if args.cloud_model:
        config.cloud_router_model = args.cloud_model

    server = Server(config)
    server.run()


if __name__ == "__main__":
    main()
