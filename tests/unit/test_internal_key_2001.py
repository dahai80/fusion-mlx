# Issue #2001: server-side internal shared key enforcement for the
# fusion-console three-layer defense. FUSION_MLX_INTERNAL_KEY (env) or
# $FUSION_HOME/config/mlx-internal-key (0600 file) enables X-Internal-Key
# validation on every non-probe request. Unset = warn-only transition so
# existing consumers keep working until the gateway migration completes.

from __future__ import annotations

import os
import stat

from fastapi import FastAPI
from fastapi.testclient import TestClient

_KEY = "internal-shared-key-4c1d"


def _app() -> FastAPI:
    from fusion_mlx.middleware.internal_key import install_internal_key_middleware

    app = FastAPI()

    @app.api_route("/{p:path}", methods=["GET", "POST", "OPTIONS"])
    async def _catch_all(p: str):
        return {"ok": True}

    install_internal_key_middleware(app)
    return app


def _clear(monkeypatch, tmp_path) -> None:
    from fusion_mlx.middleware import internal_key as ik

    monkeypatch.delenv("FUSION_MLX_INTERNAL_KEY", raising=False)
    # Point FUSION_HOME at an empty config root instead of unsetting it:
    # unsetting falls back to Path.home()/.fusion-mlx, so a real 0600 key
    # file on the host silently flips these no-key tests into enforced mode.
    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    monkeypatch.setenv("FUSION_HOME", str(empty_home))
    ik._warn_last_at.clear()


def _client(monkeypatch) -> TestClient:
    return TestClient(_app())


def test_no_key_configured_allows_request(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    client = _client(monkeypatch)
    r = client.get("/v1/chat/completions")
    assert r.status_code == 200


def test_no_key_configured_warns_once(monkeypatch, tmp_path, caplog):
    import logging

    _clear(monkeypatch, tmp_path)
    client = _client(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="fusion_mlx.middleware.internal_key"):
        client.get("/v1/chat/completions")
        client.get("/v1/chat/completions")
    # Count only the throttled request warning: the install-time INFO
    # line also contains "internal_key" and leaks into caplog when the
    # root logger is at INFO (e.g. --log-level=INFO or after earlier
    # tests reconfigure logging).
    warns = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.WARNING and "internal_key" in rec.getMessage().lower()
    ]
    assert warns, "expected a transition-period warning"
    assert len(warns) == 1


def test_key_set_missing_header_rejected_401(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_INTERNAL_KEY", _KEY)
    client = _client(monkeypatch)
    r = client.get("/v1/chat/completions")
    assert r.status_code == 401


def test_key_set_wrong_header_rejected_401(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_INTERNAL_KEY", _KEY)
    client = _client(monkeypatch)
    r = client.get("/v1/chat/completions", headers={"X-Internal-Key": "wrong"})
    assert r.status_code == 401


def test_key_set_correct_header_passes(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_INTERNAL_KEY", _KEY)
    client = _client(monkeypatch)
    r = client.get("/v1/chat/completions", headers={"X-Internal-Key": _KEY})
    assert r.status_code == 200


def test_health_exempt_without_header(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_INTERNAL_KEY", _KEY)
    client = _client(monkeypatch)
    assert client.get("/health").status_code == 200
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/livez").status_code == 200


def test_empty_env_value_treated_as_unset(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    monkeypatch.setenv("FUSION_MLX_INTERNAL_KEY", "   ")
    client = _client(monkeypatch)
    assert client.get("/v1/chat/completions").status_code == 200


def test_key_file_0600_used(monkeypatch, tmp_path):
    home = tmp_path / "home"
    cfg = home / "config"
    cfg.mkdir(parents=True)
    key_file = cfg / "mlx-internal-key"
    key_file.write_text(_KEY + "\n")
    os.chmod(key_file, stat.S_IRUSR | stat.S_IWUSR)
    monkeypatch.setenv("FUSION_HOME", str(home))
    monkeypatch.delenv("FUSION_MLX_INTERNAL_KEY", raising=False)
    client = _client(monkeypatch)
    assert client.get("/v1/chat/completions").status_code == 401
    r = client.get("/v1/chat/completions", headers={"X-Internal-Key": _KEY})
    assert r.status_code == 200


def test_key_file_permissive_perms_ignored(monkeypatch, tmp_path, caplog):
    import logging

    home = tmp_path / "home"
    cfg = home / "config"
    cfg.mkdir(parents=True)
    key_file = cfg / "mlx-internal-key"
    key_file.write_text(_KEY)
    os.chmod(
        key_file,
        stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH,
    )
    monkeypatch.setenv("FUSION_HOME", str(home))
    monkeypatch.delenv("FUSION_MLX_INTERNAL_KEY", raising=False)
    client = _client(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="fusion_mlx.middleware.internal_key"):
        r = client.get("/v1/chat/completions")
    assert r.status_code == 200, "over-permissive key file must be ignored"
    assert any("permissions" in rec.getMessage().lower() for rec in caplog.records)


def test_env_key_overrides_file_key(monkeypatch, tmp_path):
    home = tmp_path / "home"
    cfg = home / "config"
    cfg.mkdir(parents=True)
    key_file = cfg / "mlx-internal-key"
    key_file.write_text("file-key")
    os.chmod(key_file, stat.S_IRUSR | stat.S_IWUSR)
    monkeypatch.setenv("FUSION_HOME", str(home))
    monkeypatch.setenv("FUSION_MLX_INTERNAL_KEY", _KEY)
    client = _client(monkeypatch)
    assert client.get("/v1/chat/completions").status_code == 401
    assert (
        client.get(
            "/v1/chat/completions", headers={"X-Internal-Key": "file-key"}
        ).status_code
        == 401
    )
    assert (
        client.get("/v1/chat/completions", headers={"X-Internal-Key": _KEY}).status_code
        == 200
    )


def test_trailing_whitespace_in_file_key_stripped(monkeypatch, tmp_path):
    home = tmp_path / "home"
    cfg = home / "config"
    cfg.mkdir(parents=True)
    key_file = cfg / "mlx-internal-key"
    key_file.write_text(f"  {_KEY}  \n")
    os.chmod(key_file, stat.S_IRUSR | stat.S_IWUSR)
    monkeypatch.setenv("FUSION_HOME", str(home))
    monkeypatch.delenv("FUSION_MLX_INTERNAL_KEY", raising=False)
    client = _client(monkeypatch)
    assert (
        client.get("/v1/chat/completions", headers={"X-Internal-Key": _KEY}).status_code
        == 200
    )


def test_install_logs_enforced_mode(monkeypatch, tmp_path, caplog):
    import logging

    _clear(monkeypatch, tmp_path)
    monkeypatch.setenv("FUSION_MLX_INTERNAL_KEY", _KEY)
    with caplog.at_level(logging.INFO, logger="fusion_mlx.middleware.internal_key"):
        _app()
    assert any("enforced" in rec.getMessage().lower() for rec in caplog.records)
