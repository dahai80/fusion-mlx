# SPDX-License-Identifier: Apache-2.0
"""Authentication and rate limiting middleware for fusion-mlx."""

import hashlib
import hmac
import ipaddress
import logging
import os
import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request, WebSocket
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import WebSocketException

logger = logging.getLogger(__name__)

security = HTTPBearer(auto_error=False)

_RATE_LIMIT_HMAC_KEY = secrets.token_bytes(32)


def _tick_rate_limit_reject() -> None:
    # OP-2 (#0907 audit): surface rate-limit 429s as a Prometheus counter so
    # an operator can alert on abuse/a throttle storm instead of grepping logs.
    try:
        from .degradation_metrics import record_rate_limit_rejection

        record_rate_limit_rejection()
    except Exception:
        logger.debug("record_rate_limit_rejection() failed", exc_info=True)


# OP-5 (#0907 audit): counter for rate-limited anonymous-access warnings so a
# production operator who left FUSION_ALLOW_ANONYMOUS=true sees a loud,
# recurring signal instead of a single startup line that scrolls off.
_ANONYMOUS_WARN_COUNT = 0

# P3-4: behind a reverse proxy, request.client.host is the proxy, so the /24
# subnet bucket collapses every co-located client into one rate-limit bucket
# and a single abuser starves them all. When FUSION_TRUSTED_PROXIES is set
# (comma-separated CIDRs, e.g. "10.0.0.0/8,172.16.0.0/12"), trust X-Forwarded-For:
# take the rightmost XFF hop that is NOT in a trusted CIDR as the real client
# IP for bucketing. Without this env var, XFF is ignored (do not trust client
# headers by default — that would let a caller spoof its bucket to evade limits).
_TRUSTED_PROXY_NETWORKS = []
for _cidr in os.environ.get("FUSION_TRUSTED_PROXIES", "").split(","):
    _cidr = _cidr.strip()
    if _cidr:
        try:
            _TRUSTED_PROXY_NETWORKS.append(ipaddress.ip_network(_cidr, strict=False))
        except ValueError:
            logger.warning("FUSION_TRUSTED_PROXIES: ignoring invalid CIDR '%s'", _cidr)


def _xff_client_ip(request: Request) -> str | None:
    if not _TRUSTED_PROXY_NETWORKS:
        return None
    xff = request.headers.get("X-Forwarded-For")
    if not xff:
        return None
    hops = [h.strip() for h in xff.split(",") if h.strip()]
    # Walk right-to-left; the first hop not in a trusted CIDR is the real client.
    for hop in reversed(hops):
        try:
            addr = ipaddress.ip_address(hop)
        except ValueError:
            continue
        if not any(addr in net for net in _TRUSTED_PROXY_NETWORKS):
            return hop
    return None


class RateLimiter:
    """In-memory sliding-window rate limiter with amortized O(1) cleanup."""

    _CLEANUP_DICT_THRESHOLD = 100

    def __init__(self, requests_per_minute: int = 60, enabled: bool = False):
        self.requests_per_minute = requests_per_minute
        self.enabled = enabled
        self.window_size = 60.0
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._last_seen: dict[str, float] = {}
        self._last_cleanup_mono: float = float("-inf")
        self._lock = threading.Lock()

    def _maybe_cleanup(self, window_start: float, client_id: str) -> None:
        if len(self._requests) <= self._CLEANUP_DICT_THRESHOLD:
            return
        now_mono = time.monotonic()
        if now_mono - self._last_cleanup_mono < self.window_size:
            return
        for k in list(self._requests.keys()):
            if k == client_id:
                continue
            last = self._last_seen.get(k)
            if last is None or last <= window_start:
                self._requests.pop(k, None)
                self._last_seen.pop(k, None)
        # #1072: stamp after the scan completes, not preemptively before it —
        # the next-sweep interval then measures from a finished cleanup, so a
        # scan that runs late under sustained traffic cannot defer the next
        # sweep by an extra full window (worst-case expired-bucket linger ~2w).
        self._last_cleanup_mono = time.monotonic()

    def is_allowed(self, client_id: str) -> tuple[bool, int]:
        if not self.enabled:
            return True, 0
        current_time = time.time()
        window_start = current_time - self.window_size
        with self._lock:
            self._maybe_cleanup(window_start, client_id)
            # #57: deque popleft until in-window -> amortized O(1) per hit
            # instead of O(n) list rebuild + min() scan under the lock.
            # Timestamps are append-right and monotonic, so deque[0] is oldest.
            bucket = self._requests[client_id]
            while bucket and bucket[0] <= window_start:
                bucket.popleft()
            if len(bucket) >= self.requests_per_minute:
                oldest = bucket[0]
                retry_after = int(oldest + self.window_size - current_time) + 1
                self._last_seen[client_id] = current_time
                return False, max(1, retry_after)
            bucket.append(current_time)
            self._last_seen[client_id] = current_time
            return True, 0


rate_limiter = RateLimiter(requests_per_minute=60, enabled=True)


def configure_rate_limiter(
    requests_per_minute: int,
    *,
    enabled: bool = True,
) -> RateLimiter:
    logger.info(
        "Configuring rate limiter: rpm=%d enabled=%s", requests_per_minute, enabled
    )
    with rate_limiter._lock:
        rate_limiter.requests_per_minute = requests_per_minute
        rate_limiter.enabled = enabled
        rate_limiter._requests.clear()
        rate_limiter._last_seen.clear()
        rate_limiter._last_cleanup_mono = float("-inf")
    return rate_limiter


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def _bucket_id(raw: str) -> str:
    return hmac.new(_RATE_LIMIT_HMAC_KEY, raw.encode(), hashlib.sha256).hexdigest()[:16]


def _subnet_bucket(host: str) -> str:
    try:
        addr = ipaddress.ip_address(host)
        if isinstance(addr, ipaddress.IPv4Address):
            network = ipaddress.ip_network(f"{addr}/24", strict=False)
        else:
            network = ipaddress.ip_network(f"{addr}/64", strict=False)
        return str(network.network_address)
    except ValueError:
        return host


def _client_subnet_id(request: Request) -> str:
    # Server-observed client identity (XFF-aware) collapsed to a /24 or /64
    # subnet. Cannot be controlled by the caller, unlike the Authorization header.
    if request.client and request.client.host:
        client_ip = _xff_client_ip(request) or request.client.host
        return _subnet_bucket(client_ip)
    return "unknown"


def _rate_limit_client_id(request: Request) -> str:
    # #1045: bucket by IP/subnet, NOT the self-reported Authorization header —
    # rotating random Bearer values would otherwise yield a fresh bucket per
    # request and bypass the limiter (defeats the /admin/api/login brute-force
    # guard, E-32). The client IP is server-observed and cannot be spoofed.
    return _client_subnet_id(request)


def request_principal(request: Request) -> str:
    # #226 IDOR scope: stable per-caller principal id for session tracking.
    # Uses the Authorization header (HMAC of bearer token, else the raw header)
    # so sessions stay isolated per key even in no-key dev mode (subnet
    # fallback). Decoupled from _rate_limit_client_id (#1045) so the rate
    # limiter can bucket by IP without collapsing per-key session isolation.
    authorization = request.headers.get("Authorization")
    if authorization:
        bearer_key = _extract_bearer_token(authorization)
        raw = bearer_key or authorization
        return _bucket_id(raw)
    return _client_subnet_id(request)


async def check_rate_limit(request: Request):
    client_id = _rate_limit_client_id(request)
    allowed, retry_after = rate_limiter.is_allowed(client_id)
    if not allowed:
        logger.warning(
            "Rate limit exceeded for client=%s retry_after=%d",
            client_id[:8],
            retry_after,
        )
        _tick_rate_limit_reject()
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


async def check_rate_limit_or_x_api_key(request: Request):
    # #1045: identical IP/subnet bucketing to check_rate_limit so the anthropic
    # and standard routes share one budget per client. Kept as a distinct name
    # for the anthropic route wiring and any external callers.
    await check_rate_limit(request)


def _config_layer_api_key() -> str | None:
    """Read the config-layer API key (ServerConfig.api_key).

    The config layer is the boot-time source of truth: at startup
    ``_effective_api_key`` resolves CLI > env > settings.json and
    writes the effective key onto BOTH ``self.settings.api_key`` (admin
    layer) and ``get_config().api_key`` (config layer). Runtime admin
    writes (auth_routes initial-setup) mutate the admin layer without
    syncing config — this function reads the config layer only.
    """
    try:
        from ..config import get_config

        cfg = get_config()
        key = getattr(cfg, "api_key", None)
        if key:
            return key
    except Exception:
        logger.debug("Failed to read configured API key from config", exc_info=True)
    return None


def _read_admin_layer_api_key() -> str | None:
    """Read the admin-layer API key (global_settings.auth.api_key)."""
    try:
        from ..admin.helpers import _get_global_settings

        settings = _get_global_settings()
        if settings is not None:
            auth = getattr(settings, "auth", None)
            if auth is not None:
                key = getattr(auth, "api_key", None)
                if key:
                    return key
    except (ImportError, AttributeError):
        logger.debug(
            "admin.helpers not available for API key read; falling back to config",
            exc_info=True,
        )
    except Exception:
        # OP-5 (#0907 audit): a real settings read failure (corrupt
        # settings.json, schema mismatch) previously logged at DEBUG and
        # silently fell back to anonymous. Surface it at ERROR so the
        # operator sees auth was bypassed due to a settings fault, not a
        # silent degradation.
        logger.error(
            "Failed to read configured API key from global settings — "
            "auth may fall back to anonymous if FUSION_ALLOW_ANONYMOUS is set; "
            "investigate settings.json (OP-5 fail-visible)",
            exc_info=True,
        )
    return None


def _write_admin_layer_api_key(key: str) -> None:
    """Re-align the admin layer to the config source of truth."""
    try:
        from ..admin.helpers import _get_global_settings

        settings = _get_global_settings()
        if settings is not None:
            auth = getattr(settings, "auth", None)
            if auth is not None:
                auth.api_key = key
    except Exception:
        logger.debug(
            "Failed to write API key back to admin layer",
            exc_info=True,
        )


def _get_configured_api_key() -> str | None:
    # G-8/T-2 (#0912 audit): API key three-source divergence. The admin
    # layer (global_settings.auth.api_key) and the config layer
    # (get_config().api_key) are synced at boot but can drift when the
    # admin initial-setup route mutates the admin layer without syncing
    # config — "same machine, two instances, two keys". Config is the
    # source of truth (CLI > env > settings.json resolved at boot); if
    # the admin layer disagrees, fail visibly and re-align it.
    resolved = _config_layer_api_key()
    admin_key = _read_admin_layer_api_key()
    if resolved and admin_key and admin_key != resolved:
        logger.error(
            "API key conflict (G-8/T-2 #0912): admin global-settings key "
            "differs from config source of truth (CLI > env > "
            "settings.json). Re-aligning admin layer to the config value "
            "to prevent same-machine multi-instance key divergence."
        )
        _write_admin_layer_api_key(resolved)
        return resolved
    return resolved or admin_key


def _verify_api_key_values(
    *api_keys: str | None, request: Request | None = None
) -> bool:
    configured_key = _get_configured_api_key()
    if configured_key is None:
        if _anonymous_access_allowed(request):
            return True
        logger.warning(
            "Anonymous access rejected - no API key configured host=%s",
            _client_host(request),
        )
        _log_auth_rejection(request, "no key configured on server")
        raise HTTPException(status_code=401, detail="API key required")
    provided_keys = [api_key for api_key in api_keys if api_key]
    if not provided_keys:
        _log_auth_rejection(request, "missing API key")
        raise HTTPException(status_code=401, detail="API key required")
    if not all(
        secrets.compare_digest(api_key, configured_key) for api_key in provided_keys
    ):
        _log_auth_rejection(request, "invalid API key", provided_keys[0])
        raise HTTPException(status_code=401, detail="Invalid API key")
    return True


async def verify_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Verify Bearer token only (OpenAI-compat convention).

    A-P3-5: Use verify_api_key for OpenAI-compat routes that accept only
    ``Authorization: Bearer <key>``. Use verify_api_key_or_x_api_key for
    Anthropic-compat routes that also accept ``x-api-key`` header.
    Both are intentionally per-protocol; do NOT mix them within a single
    route group without documenting the reason.
    """
    bearer_key = credentials.credentials if credentials is not None else None
    return _verify_api_key_values(bearer_key, request=request)


async def verify_api_key_or_x_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Verify Bearer token OR x-api-key header (Anthropic-compat convention)."""
    bearer_key = credentials.credentials if credentials is not None else None
    return _verify_api_key_values(
        bearer_key, request.headers.get("x-api-key"), request=request
    )


async def verify_api_key_ws(websocket: WebSocket):
    # WebSocket-native sibling of verify_api_key: browsers cannot set an
    # Authorization header on the WS handshake, so the key travels as a
    # ``?token=`` query param or the ``sec-websocket-protocol`` prefix
    # (same conventions as /v1/responses/ws). No key configured -> allow
    # (single-machine UX, matches the in-handler gate this replaces).
    from ..config import get_config

    cfg = get_config()
    api_key = getattr(cfg, "api_key", None) or ""
    if not api_key:
        return True
    token = websocket.query_params.get("token") or ""
    sub = websocket.headers.get("sec-websocket-protocol", "")
    token_ok = secrets.compare_digest(token.encode("utf-8"), api_key.encode("utf-8"))
    if token_ok or sub.startswith(api_key):
        return True
    _log_auth_rejection(websocket, "invalid websocket token", token or None)
    raise WebSocketException(code=4401, reason="unauthorized")


_SCOPED_KEY_PREFIXES = {
    "fsb_": "model_manager",
    "model_mgr_": "model_manager",
}
SCOPED_KEY_ROLES = {v for v in _SCOPED_KEY_PREFIXES.values()}


def _extract_scoped_role(api_key: str | None) -> str | None:
    if not api_key:
        return None
    for prefix, role in _SCOPED_KEY_PREFIXES.items():
        if api_key.startswith(prefix):
            return role
    return None


async def verify_scoped_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    required_role: str = "model_manager",
) -> str:
    bearer_key = credentials.credentials if credentials is not None else None
    api_key = bearer_key or request.headers.get("x-api-key")
    if not api_key:
        # #1526: the macOS app (FusionClient) authenticates by logging in
        # once and sending the admin session cookie — it never attaches an
        # Authorization header. Routes guarded by verify_scoped_api_key
        # (/admin/api/models/{id}/load|unload, /admin/api/models) rejected
        # every such request with 401 even though the session was valid
        # (downloads worked because require_admin DOES honor the cookie).
        # Accept a valid admin session here, same policy as require_admin.
        try:
            from ..admin.auth import verify_session_from_request

            if verify_session_from_request(request):
                return "admin"
        except HTTPException:
            raise
        except Exception:
            logger.debug("admin session check unavailable", exc_info=True)
        raise HTTPException(status_code=401, detail="API key required")
    role = _extract_scoped_role(api_key)
    if role is not None:
        if role != required_role:
            raise HTTPException(
                status_code=403,
                detail=f"Scoped key lacks required role '{required_role}'",
            )
        configured_key = _get_configured_api_key()
        if configured_key is None:
            # S-11 (#0907 audit): scoped-key dev-mode bypass was independent
            # of the anonymous-access gate — a client could send
            # `Authorization: Bearer fsb_garbage` on a no-key deployment
            # (even without FUSION_ALLOW_ANONYMOUS) and gain the
            # model_manager role. Mirror the inference path: require
            # FUSION_ALLOW_ANONYMOUS=true to accept scoped keys in dev
            # mode; otherwise fail closed with 401.
            if _anonymous_access_allowed(request):
                logger.debug("No API key configured — scoped key accepted (dev mode)")
                return role
            logger.warning(
                "Scoped key rejected in no-key deploy without "
                "FUSION_ALLOW_ANONYMOUS host=%s (S-11 fail-closed)",
                _client_host(request),
            )
            raise HTTPException(status_code=401, detail="API key required")
        key_body = api_key
        for prefix in _SCOPED_KEY_PREFIXES:
            if api_key.startswith(prefix):
                key_body = api_key[len(prefix) :]
                break
        if not key_body or not secrets.compare_digest(key_body, configured_key):
            raise HTTPException(status_code=401, detail="Invalid scoped API key")
        return role
    _verify_api_key_values(bearer_key, request.headers.get("x-api-key"))
    return "admin"


_LOOPBACK_LITERALS = frozenset({"127.0.0.1", "::1", "localhost"})


def _is_loopback_client(request: Request) -> bool:
    client = request.client
    if client is None or not client.host:
        return False
    forwarded_headers = (
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "forwarded",
        "via",
        "cf-connecting-ip",
        "true-client-ip",
    )
    for h in forwarded_headers:
        if request.headers.get(h):
            return False
    host = client.host
    if host in _LOOPBACK_LITERALS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# #342-#346 security hardening: source validation + anonymous-access gate
# ---------------------------------------------------------------------------

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _client_host(request: Request | None) -> str:
    if request is not None and request.client:
        return request.client.host
    return "unknown"


# ---------------------------------------------------------------------------
# #1381: strict auth mode (gateway as sole entry) + rejection visibility
# ---------------------------------------------------------------------------

_STRICT_ENV = "FUSION_MLX_STRICT_AUTH"
_SETTINGS_PATH = ("~/.fusion-mlx/settings.json",)

# One WARN per (host, path) per window. During a migration window a whole
# fleet still pointing at :11434 would otherwise emit a line per request.
_AUTH_REJECT_WARN_WINDOW_S = 60.0
_auth_reject_last: dict[tuple[str, str], float] = {}
_auth_reject_lock = threading.Lock()


def _log_auth_rejection(
    request: Request | None, reason: str, presented_key: str | None = None
) -> None:
    host = _client_host(request)
    path = request.url.path if request is not None else "unknown"
    now = time.monotonic()
    key = (host, path)
    with _auth_reject_lock:
        last = _auth_reject_last.get(key)
        if last is not None and now - last < _AUTH_REJECT_WARN_WINDOW_S:
            return
        if len(_auth_reject_last) > 512:
            cutoff = now - _AUTH_REJECT_WARN_WINDOW_S
            for stale in [k for k, ts in _auth_reject_last.items() if ts < cutoff]:
                _auth_reject_last.pop(stale, None)
        _auth_reject_last[key] = now
    # #2148: log a truncated hash of the presented key so a credential
    # mismatch (inference key vs management scope) is diagnosable from logs
    # without ever emitting the key itself.
    key_tag = ""
    if presented_key:
        digest = hashlib.sha256(presented_key.encode()).hexdigest()[:8]
        key_tag = f" key_hash_prefix={digest}"
    logger.warning(
        "auth: rejected (%s) host=%s path=%s%s — a caller still using :%s "
        "directly? (one line per %ds per host+path)",
        reason,
        host,
        path,
        key_tag,
        os.environ.get("FUSION_PORT", "11434"),
        int(_AUTH_REJECT_WARN_WINDOW_S),
    )


def _settings_strict_auth() -> bool:
    # settings.json auth.strict, read from disk the same way Settings.load
    # reads auth.api_key (the file's schema is owned by the admin/GUI layer).
    import json
    from pathlib import Path

    try:
        path = Path(os.path.expanduser(_SETTINGS_PATH[0]))
        if not path.exists():
            return False
        data = json.loads(path.read_text())
    except Exception:
        logger.warning(
            "auth: could not read settings.json to resolve auth.strict; "
            "treating strict mode as disabled",
            exc_info=True,
        )
        return False
    auth_data = data.get("auth")
    if isinstance(auth_data, dict) and auth_data.get("strict") is not None:
        return bool(auth_data.get("strict"))
    return bool(data.get("strict_auth", False))


def strict_auth_requested(cli_value: bool = False) -> bool:
    if cli_value:
        return True
    if _env_truthy(_STRICT_ENV):
        return True
    return _settings_strict_auth()


def enforce_strict_auth(configured_key: str | None, cli_value: bool = False) -> bool:
    # Called from Server.__init__ once the effective key is resolved. Refusing
    # to boot is the point: a gateway-fronted deployment that silently served
    # anonymous requests is the failure this mode exists to prevent, so a
    # warning line nobody reads is not an acceptable substitute.
    if not strict_auth_requested(cli_value):
        return False
    if _env_truthy("FUSION_ALLOW_ANONYMOUS"):
        raise RuntimeError(
            "strict auth (#1381) conflicts with FUSION_ALLOW_ANONYMOUS=true: "
            "the anonymous override disables auth on every route. Unset it, or "
            "drop strict mode."
        )
    if not configured_key:
        raise RuntimeError(
            "strict auth (#1381) requires an API key, and none is configured. "
            "Pass --api-key or put auth.api_key in ~/.fusion-mlx/settings.json. "
            "Refusing to start rather than serve "
            "anonymous requests."
        )
    logger.info(
        "auth: strict mode enabled — startup fails without an API key, "
        "anonymous override rejected"
    )
    return True


def _anonymous_access_allowed(request: Request | None) -> bool:
    if _env_truthy("FUSION_ALLOW_ANONYMOUS"):
        # OP-5 (#0907 audit): anonymous access disables auth across ALL routes.
        # A production operator who left FUSION_ALLOW_ANONYMOUS=true would serve
        # every endpoint unauthenticated with no loud signal. Emit a WARNING
        # every Nth anonymous request so it is unmissable in logs, not a single
        # startup line that scrolls off. Rate-limited so high-QPS doesn't flood.
        global _ANONYMOUS_WARN_COUNT
        _ANONYMOUS_WARN_COUNT += 1
        if _ANONYMOUS_WARN_COUNT == 1 or _ANONYMOUS_WARN_COUNT % 1000 == 0:
            logger.warning(
                "AUTH DISABLED: FUSION_ALLOW_ANONYMOUS=true — all routes serve "
                "unauthenticated (request #%d). This is a dev/test override; "
                "unset it in production.",
                _ANONYMOUS_WARN_COUNT,
            )
        return True
    # #350: loopback no longer grants anonymous access. A same-host client
    # (including a co-located gateway) must present a valid api_key, or the
    # deployment sets FUSION_ALLOW_ANONYMOUS=true for dev/test. X-Fusion-Route
    # is routing provenance, not auth (spoofable by any client; see #352), so
    # it is not accepted here. A same-host gateway must forward a valid
    # api_key.
    return False


async def verify_management_access(request: Request) -> bool:
    # #344/#346: FUSION_ALLOW_ANONYMOUS is the documented dev/test override
    # that disables auth across the board (mirrors the inference path in
    # _anonymous_access_allowed). The unit-test conftest sets it because
    # Starlette TestClient uses host "testclient" (not loopback), so the
    # functional /metrics + /v1/status tests would otherwise 401. Production
    # leaves it unset -> management endpoints stay fully gated.
    if _env_truthy("FUSION_ALLOW_ANONYMOUS"):
        return True
    configured_key = _get_configured_api_key()
    bearer = _extract_bearer_token(request.headers.get("authorization"))
    x_api_key = request.headers.get("x-api-key")
    provided = [k for k in (bearer, x_api_key) if k]
    if configured_key is not None and provided:
        if not all(secrets.compare_digest(k, configured_key) for k in provided):
            _log_auth_rejection(request, "invalid API key (management)", provided[0])
            raise HTTPException(status_code=401, detail="Invalid API key")
        return True
    _log_auth_rejection(request, "missing API key (management)")
    # #350: loopback no longer exempts management endpoints from auth. A
    # same-host client must forward a valid api_key (or the deployment sets
    # FUSION_ALLOW_ANONYMOUS=true for dev/test). X-Fusion-Route is not auth
    # (spoofable by any client; see #352). This closes the loopback bypass on
    # /metrics and /v1/status.
    raise HTTPException(status_code=401, detail="Authentication required")


async def require_model_hub_source(request: Request) -> bool:
    source = request.headers.get("x-fusion-source", "").strip().lower()
    if source == "model-hub":
        return True
    # ENG-18 (#0909 audit): loopback no longer bypasses the
    # X-Fusion-Source check unconditionally — a compromised same-host
    # process could unload/load models without the header. Require
    # FUSION_ALLOW_ANONYMOUS=true (the documented dev/test override)
    # for the loopback bypass, mirroring the auth system's policy.
    if _is_loopback_client(request) and _anonymous_access_allowed(request):
        logger.warning(
            "Model management from loopback without X-Fusion-Source "
            "(dev mode, FUSION_ALLOW_ANONYMOUS=true) host=%s",
            _client_host(request),
        )
        return True
    raise HTTPException(
        status_code=403,
        detail="Model management requires X-Fusion-Source: model-hub",
    )
