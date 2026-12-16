#!/usr/bin/env python3
"""Tiny HTTP stub used to verify the Swift ServerProcess spawn path.

The real fusion server arrives via the bundled venvstacks runtime that
`apps/fusion-mac/Scripts/build.sh` embeds into the .app. When iterating on
the Swift code without a full venvstacks build, point ServerProcess at
this script via:

    Fusion_PYTHON_OVERRIDE=/usr/bin/python3 \\
    Fusion_DEV_SERVER_SCRIPT=$(pwd)/apps/fusion-mac/Scripts/dev_server.py \\
    apps/fusion-mac/build/Build/Products/Debug/FusionMLX.app/Contents/MacOS/FusionMLX

Then `curl http://127.0.0.1:11434/health` should return 200 with
`{"status":"ok","stub":true}`.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import secrets
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

logger = logging.getLogger("dev_server")


def load_api_key(base_path: Path) -> str | None:
    bootstrap_value = os.environ.get("FUSION_MLX_BOOTSTRAP_AUTH_FILE", "").strip()
    if bootstrap_value:
        bootstrap = Path(bootstrap_value)
        payload = json.loads(bootstrap.read_text())
        key = payload.get("api_key")
        if not isinstance(key, str) or not key:
            raise RuntimeError("Managed bootstrap must contain a non-empty api_key")
        bootstrap.unlink()
        logger.info("Consumed one-time managed auth bootstrap")
    settings_path = base_path / "settings.json"
    if not settings_path.exists():
        return None
    settings = json.loads(settings_path.read_text())
    key = settings.get("auth", {}).get("api_key") or settings.get("api_key")
    if not isinstance(key, str) or not key:
        return None
    logger.info("Loaded managed auth settings from %s", settings_path)
    return key


class StubHTTPServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], base_path: Path) -> None:
        self.base_path = base_path
        self.api_key = load_api_key(base_path)
        self.admin_sessions: set[str] = set()
        super().__init__(address, StubHandler)


class StubHandler(BaseHTTPRequestHandler):
    @property
    def stub_server(self) -> StubHTTPServer:
        return self.server  # type: ignore[return-value]

    def send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 — http.server convention
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "stub": True})
            return
        if self.path == "/admin/api/global-settings":
            authorization = self.headers.get("Authorization", "")
            if authorization.startswith("Bearer ") and hmac.compare_digest(
                authorization[7:], self.stub_server.api_key or ""
            ):
                self.send_settings()
                return
            cookies = SimpleCookie(self.headers.get("Cookie", ""))
            session = cookies.get("fusionmlx_admin_session")
            if session is None or session.value not in self.stub_server.admin_sessions:
                self.send_json(401, {"detail": "Authentication required"})
                return
            self.send_settings()
            return
        self.send_json(404, {"detail": "Not found"})

    def send_settings(self) -> None:
        self.send_json(
            200,
            {
                "base_path": str(self.stub_server.base_path),
                "server": {
                    "host": "127.0.0.1",
                    "port": self.stub_server.server_port,
                    "log_level": "info",
                    "server_aliases": [],
                },
                "auth": {"api_key_set": self.stub_server.api_key is not None},
            },
        )

    def do_POST(self) -> None:  # noqa: N802 — http.server convention
        if self.path != "/admin/api/login":
            self.send_json(404, {"detail": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            supplied_key = payload.get("api_key")
        except (ValueError, json.JSONDecodeError):
            self.send_json(400, {"detail": "Invalid login request"})
            return
        configured_key = self.stub_server.api_key
        if not configured_key or not isinstance(supplied_key, str) or not hmac.compare_digest(
            supplied_key, configured_key
        ):
            logger.warning("Rejected admin login with invalid credentials")
            self.send_json(401, {"detail": "Invalid API key"})
            return
        token = secrets.token_urlsafe(32)
        self.stub_server.admin_sessions.add(token)
        body = json.dumps({"success": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header(
            "Set-Cookie",
            f"fusionmlx_admin_session={token}; Path=/; HttpOnly; SameSite=Lax",
        )
        self.end_headers()
        self.wfile.write(body)
        logger.info("Authenticated admin login")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        logger.info("HTTP " + format, *args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--base-path", default=str(Path.home() / ".fusion-mlx"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="dev_server: %(message)s")

    server = StubHTTPServer((args.host, args.port), Path(args.base_path))
    print(f"dev_server: listening on http://{args.host}:{args.port}/health", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
