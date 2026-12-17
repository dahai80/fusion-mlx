# SPDX-License-Identifier: Apache-2.0
"""Internal shared-key enforcement (issue #2001, fusion-console v1.6 §5.5).

Server-side layer of the three-layer defense against direct :11434 access
(build tag + config validation + this key check). The gateway is the only
authorized consumer (fusion-gateway#863) and presents the shared secret in
``X-Internal-Key``.

Key sources, first match wins:
1. ``FUSION_MLX_INTERNAL_KEY`` env var.
2. ``$FUSION_HOME/config/mlx-internal-key`` (fallback
   ``~/.fusion-mlx/config/mlx-internal-key``). The file MUST have 0600
   permissions — a wider mode is treated as unset so a leaked secret is
   never trusted silently.

Transition contract: with no key configured the middleware logs one
throttled warning per interval and allows the request. Once every consumer
migrates, deployment sets the key and unauthenticated traffic is rejected
with 401.

Health probes and CORS preflight are exempt (same probe set as the route
guard) so k8s/load-balancer checks keep working.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TRUTHY = frozenset({"1", "true", "yes", "on"})

_WARN_THROTTLE_S = 300.0
_warn_last_at: dict[str, float] = {}
_warn_lock = threading.Lock()

_KEY_FILE_REL = Path("config") / "mlx-internal-key"


def _warn_due(key: str) -> bool:
    now = time.monotonic()
    with _warn_lock:
        last = _warn_last_at.get(key)
        if last is not None and now - last < _WARN_THROTTLE_S:
            return False
        _warn_last_at[key] = now
        return True


def _key_file_path() -> Path:
    home = os.environ.get("FUSION_HOME", "").strip()
    if home:
        return Path(home) / _KEY_FILE_REL
    return Path.home() / ".fusion-mlx" / _KEY_FILE_REL


def _load_key_file() -> tuple[str | None, str | None]:
    """Return (key, problem). problem describes why the file was skipped."""
    path = _key_file_path()
    try:
        data = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"unreadable ({exc})"
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        return None, f"stat failed ({exc})"
    if mode & (stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH):
        return (
            None,
            f"permissions {oct(mode)} are wider than 0600 — file ignored",
        )
    key = data.strip()
    return (key or None), None


def resolve_internal_key() -> tuple[str | None, str | None]:
    """Return (configured_key, problem).

    problem is set when a key source exists but was rejected (permissive
    file mode). Env var wins over the key file.
    """
    env_key = os.environ.get("FUSION_MLX_INTERNAL_KEY", "").strip()
    if env_key:
        return env_key, None
    return _load_key_file()


class InternalKeyMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app
        self._key, self._problem = resolve_internal_key()

    def _exempt(self, scope: dict[str, Any]) -> bool:
        if scope.get("method") == "OPTIONS":
            return True
        raw = scope.get("raw_path")
        if raw is None:
            raw = (scope.get("path") or "").encode("ascii", "replace")
        qmark = raw.find(b"?")
        if qmark != -1:
            raw = raw[:qmark]
        return raw in {
            b"/",
            b"/health",
            b"/health/ready",
            b"/health/ready/",
            b"/healthz",
            b"/readyz",
            b"/livez",
            b"/openapi.json",
            b"/docs",
            b"/redoc",
            b"/favicon.ico",
        }

    async def _send_reject(self, send) -> None:
        body = json.dumps(
            {
                "error": {
                    "message": "Missing or invalid X-Internal-Key header",
                    "code": "invalid_internal_key",
                }
            },
            separators=(",", ":"),
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or self._exempt(scope):
            return await self.app(scope, receive, send)

        if self._key is None:
            # Transition period: no key configured anywhere. Warn once per
            # interval so operators see the unenforced state without a
            # per-request log flood; a permissive key file explains itself.
            detail = self._problem or "no key source configured"
            if _warn_due(detail):
                logger.warning(
                    "[internal_key] FUSION_MLX_INTERNAL_KEY not enforced (%s) — "
                    "requests are allowed; set the key to reject direct access",
                    detail,
                )
            return await self.app(scope, receive, send)

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", ())
        }
        presented = headers.get("x-internal-key", "")
        if presented and hmac.compare_digest(presented, self._key):
            return await self.app(scope, receive, send)

        client = scope.get("client")
        host = str(client[0]) if client else "unknown"
        logger.warning(
            "[internal_key] rejected: missing or invalid X-Internal-Key "
            "host=%s path=%s",
            host,
            (scope.get("path") or ""),
        )
        await self._send_reject(send)


def install_internal_key_middleware(app: Any) -> None:
    key, problem = resolve_internal_key()
    if key is not None:
        logger.info(
            "[internal_key] enforced mode — X-Internal-Key required " "(source=%s)",
            "env" if os.environ.get("FUSION_MLX_INTERNAL_KEY", "").strip() else "file",
        )
    else:
        logger.info(
            "[internal_key] warn-only mode (%s) — set FUSION_MLX_INTERNAL_KEY "
            "or %s (0600) to enforce",
            problem or "no key configured",
            _key_file_path(),
        )
    app.add_middleware(InternalKeyMiddleware)
