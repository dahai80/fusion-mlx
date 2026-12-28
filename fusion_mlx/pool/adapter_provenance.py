# SPDX-License-Identifier: Apache-2.0
"""Adapter training-manifest provenance checks (P49 consume side).

Extends the execution-identity pin (adapter bytes) with training
provenance: a content-addressed training_manifest.json emitted by
fusion-trainer beside the adapter. At verified adapter load we verify the
manifest body hash (tamper evidence) and the adapter weights hash, then
classify data sources into policy tiers:

- T0: all sources origin == "static" — provenance-verified static-data adapter.
- T1: any source origin == "live_traffic" or origin missing — live-traffic-
  derived (BubbleTune/P-TAP topology); load requires explicit confirmation.
- T2: manifest missing — legacy adapter; allowed by default for backward
  compatibility (require_manifest=True refuses, future opt-in).

Design note: rsi-research/docs/adapter-provenance-design-note-2026-12-28.md
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_NAME = "training_manifest.json"
ADAPTER_WEIGHTS_FILENAME = "adapters.safetensors"
TIER_STATIC = "T0"
TIER_LIVE_TRAFFIC = "T1"
TIER_MISSING = "T2"


class AdapterProvenanceError(Exception):
    """Fail-closed provenance refusal; maps to HTTP 409 at the route."""

    def __init__(self, field: str, reason: str, status_code: int = 409):
        super().__init__(f"adapter provenance mismatch for {field}: {reason}")
        self.field = field
        self.reason = reason
        self.status_code = status_code
        self.code = "adapter_provenance_mismatch"

    def http_detail(self) -> dict:
        return {
            "error": {
                "message": str(self),
                "type": "adapter_provenance_mismatch",
                "code": self.code,
                "field": self.field,
                "reason": self.reason,
            }
        }


def load_training_manifest(adapter_dir: str | Path) -> dict[str, Any] | None:
    """Return the parsed training manifest, or None when absent/unreadable."""
    path = Path(adapter_dir).expanduser() / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("training manifest unreadable at %s: %s", path, exc)
        raise AdapterProvenanceError(
            field="manifest",
            reason=f"training manifest at {path} is unreadable: {exc}",
        ) from exc
    if not isinstance(manifest, dict):
        raise AdapterProvenanceError(
            field="manifest",
            reason=f"training manifest at {path} is not an object",
        )
    return manifest


def _body_digest(manifest: dict[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    payload = json.dumps(body, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_manifest(adapter_dir: str | Path, manifest: dict[str, Any]) -> str:
    """Verify manifest self-hash + weights hash; return the weights digest."""
    path = Path(adapter_dir).expanduser()
    recorded = manifest.get("manifest_sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        raise AdapterProvenanceError(
            field="manifest",
            reason="training manifest has no valid manifest_sha256",
        )
    if _body_digest(manifest) != recorded:
        raise AdapterProvenanceError(
            field="manifest",
            reason=(
                "manifest body hash mismatch: content changed after the "
                "trainer emitted it"
            ),
        )
    weights = path / ADAPTER_WEIGHTS_FILENAME
    digest = hashlib.sha256()
    try:
        with weights.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise AdapterProvenanceError(
            field="adapter_sha256",
            reason=f"cannot read adapter weights at {weights}: {exc}",
        ) from exc
    actual = digest.hexdigest()
    recorded_weights = manifest.get("adapter_sha256")
    if recorded_weights != actual:
        raise AdapterProvenanceError(
            field="adapter_sha256",
            reason=(
                f"weights hash mismatch: manifest recorded {recorded_weights!r}, "
                f"weights at {weights} hash to {actual}"
            ),
        )
    return actual


def classify_manifest(manifest: dict[str, Any]) -> str:
    """T0 when every source is static; T1 on any live/unknown origin."""
    sources = manifest.get("training_data_sources") or []
    for src in sources:
        if not isinstance(src, dict) or src.get("origin") != "static":
            return TIER_LIVE_TRAFFIC
    return TIER_STATIC


def check_adapter_provenance(
    adapter_dir: str | Path,
    *,
    confirmed: bool = False,
    require_manifest: bool = False,
) -> dict[str, Any]:
    """Full provenance check for an adapter directory.

    Returns a summary dict {tier, verified, confirmed, manifest_sha256,
    adapter_sha256}. Raises AdapterProvenanceError fail-closed on: tampered
    manifest, weights/manifest hash mismatch, T1 without confirmation, or
    missing manifest when require_manifest is set.
    """
    manifest = load_training_manifest(adapter_dir)
    if manifest is None:
        if require_manifest:
            raise AdapterProvenanceError(
                field="manifest",
                reason=(
                    f"no {MANIFEST_NAME} beside the adapter at {adapter_dir} "
                    "and provenance is required"
                ),
            )
        logger.info(
            "adapter provenance: no manifest at %s (legacy adapter, T2)", adapter_dir
        )
        return {"tier": TIER_MISSING, "verified": False, "confirmed": False}
    actual = verify_manifest(adapter_dir, manifest)
    tier = classify_manifest(manifest)
    if tier == TIER_LIVE_TRAFFIC and not confirmed:
        raise AdapterProvenanceError(
            field="data_sources",
            reason=(
                "adapter trained with live-traffic-derived data sources; "
                "explicit operator confirmation is required to load it"
            ),
        )
    summary = {
        "tier": tier,
        "verified": True,
        "confirmed": confirmed,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "adapter_sha256": actual,
    }
    logger.info(
        "adapter provenance verified: dir=%s tier=%s confirmed=%s",
        adapter_dir,
        tier,
        confirmed,
    )
    return summary
