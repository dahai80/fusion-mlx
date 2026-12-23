import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def persist_api_key(path: Path, api_key: str) -> None:
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("API key must be a non-empty string")
    path = Path(path)
    data: dict[str, Any] = {}
    if path.exists():
        loaded = json.loads(path.read_text())
        if not isinstance(loaded, dict):
            raise ValueError("settings.json must contain a JSON object")
        data = loaded
    auth = data.get("auth", {})
    if not isinstance(auth, dict):
        raise ValueError("settings.json auth must be a JSON object")
    auth["api_key"] = api_key
    data["auth"] = auth
    data.pop("api_key", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".settings-", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        path.chmod(0o600)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    logger.info("auth: persisted API key in %s", path)


def consume_bootstrap_api_key(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        try:
            payload = json.loads(path.read_text())
            api_key = payload.get("api_key") if isinstance(payload, dict) else None
            if not isinstance(api_key, str) or not api_key.strip():
                logger.error("auth: invalid managed bootstrap payload in %s", path)
                return None
            logger.info("auth: consumed managed bootstrap credentials from %s", path)
            return api_key
        except (OSError, UnicodeError, json.JSONDecodeError):
            logger.error(
                "auth: failed to read managed bootstrap file %s", path, exc_info=True
            )
            return None
    finally:
        try:
            path.unlink()
        except OSError:
            logger.error(
                "auth: failed to remove managed bootstrap file %s", path, exc_info=True
            )
