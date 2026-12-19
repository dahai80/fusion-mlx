# SPDX-License-Identifier: Apache-2.0
"""Execution identity primitives for #2018.

An ExecutionIdentity pins the exact loaded base engine and adapter bytes a
request or training run used. ExpectedExecutionIdentity expresses caller
expectations; any supplied field activates identity-pinned execution and
must match before generation. ExecutionIdentityMismatch is fail-closed and
maps to HTTP 409.
"""

import hashlib
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import logging

logger = logging.getLogger(__name__)

MISMATCH_CODE = "execution_identity_mismatch"
ADAPTER_WEIGHTS_FILENAME = "adapters.safetensors"
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_CHUNK_BYTES = 1024 * 1024


def _is_valid_digest(value: str) -> bool:
    return bool(_DIGEST_RE.match(value))


@dataclass(frozen=True)
class ExecutionIdentity:
    model_id: str
    model_path: str
    snapshot_revision: str | None
    engine_generation: str
    base_engine_generation: str | None = None
    adapter_path: str | None = None
    adapter_sha256: str | None = None

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_path": self.model_path,
            "snapshot_revision": self.snapshot_revision,
            "engine_generation": self.engine_generation,
            "base_engine_generation": self.base_engine_generation,
            "adapter_path": self.adapter_path,
            "adapter_sha256": self.adapter_sha256,
        }


@dataclass(frozen=True)
class ExpectedExecutionIdentity:
    expected_model_path: str | None = None
    expected_snapshot_revision: str | None = None
    expected_engine_generation: str | None = None
    expected_adapter_sha256: str | None = None

    def is_pinned(self) -> bool:
        return any(
            value
            for value in (
                self.expected_model_path,
                self.expected_snapshot_revision,
                self.expected_engine_generation,
                self.expected_adapter_sha256,
            )
        )

    def validate_syntax(self) -> None:
        if self.expected_adapter_sha256 is not None and not _is_valid_digest(
            self.expected_adapter_sha256
        ):
            raise ExecutionIdentityMismatch(
                field="adapter_sha256",
                reason="expected_adapter_sha256 must be 64 lowercase hex characters",
            )


@dataclass(frozen=True)
class ExecutionIdentityMismatch(Exception):
    field: str
    reason: str
    status_code: int = 409
    code: str = MISMATCH_CODE

    def __str__(self) -> str:
        return f"execution identity mismatch for {self.field}: {self.reason}"

    def http_detail(self) -> dict:
        return {
            "error": {
                "message": str(self),
                "type": "execution_identity_mismatch",
                "code": self.code,
                "field": self.field,
                "reason": self.reason,
            }
        }


def canonical_model_identity(path: str | Path) -> tuple[str, str | None]:
    """Return (canonical model path, snapshot revision or None)."""
    canonical = Path(path).expanduser().resolve()
    revision: str | None = None
    if canonical.parent.name == "snapshots" and canonical.name:
        revision = canonical.name
    return str(canonical), revision


def adapter_sha256(adapter_dir: str | Path) -> str:
    """Stream-hash the adapter weights file of an adapter directory."""
    weights = Path(adapter_dir).expanduser() / ADAPTER_WEIGHTS_FILENAME
    digest = hashlib.sha256()
    try:
        with weights.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_SHA256_CHUNK_BYTES), b""):
                digest.update(chunk)
    except OSError as exc:
        logger.warning(
            "adapter_sha256: cannot read %s: %s", weights, exc
        )
        raise ExecutionIdentityMismatch(
            field="adapter_sha256",
            reason=f"cannot read adapter weights at {weights}: {exc}",
        ) from exc
    result = digest.hexdigest()
    logger.debug("adapter_sha256: hashed %s -> %s", weights, result)
    return result


def new_engine_generation() -> str:
    return secrets.token_urlsafe(32)
