# SPDX-License-Identifier: Apache-2.0
# Issue #2018: adapter content identity. The resident LoRA-delta cache is
# keyed by (base_model_id, adapter_path); rewriting adapters.safetensors in
# place used to leave stale weights resident under the old path key. This
# module exposes the CONTENT identity (SHA-256 of adapters.safetensors) plus
# a cheap filesystem staleness signal (adapter_path_signature), so callers
# can pin an expected hash and the pool can refuse stale path-only hits.
import hashlib
import logging
import threading
from pathlib import Path

from ..cache.model_fingerprint import adapter_path_signature

logger = logging.getLogger(__name__)

ADAPTER_WEIGHT_FILE = "adapters.safetensors"
_SHA_CHUNK = 1024 * 1024
_IDENTITY_CACHE_MAX = 32

# signature (path|size|max_mtime) -> identity dict. The signature changes
# whenever the weight bytes change, so a signature-keyed cache can never
# return the old digest for new bytes.
_identity_cache: dict[str, dict] = {}
_cache_lock = threading.Lock()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_SHA_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def adapter_content_identity(adapter_path: str) -> dict | None:
    """Content identity for a LoRA adapter directory, or None when the
    adapters.safetensors file is missing/unreadable. Cached by the filesystem
    signature; a content rewrite changes the signature and forces recompute."""
    if not adapter_path:
        return None
    signature = adapter_path_signature(adapter_path)
    if not signature or signature == adapter_path:
        # No weight files found under the path (or path itself empty).
        return None
    weight_file = Path(adapter_path) / ADAPTER_WEIGHT_FILE
    try:
        st = weight_file.stat()
    except OSError:
        return None
    # The signature truncates mtime to whole seconds, so a same-size rewrite
    # inside the same second keeps the old signature. Re-validate the exact
    # (size, mtime_ns, inode) tuple on every cache hit: one stat per call,
    # and any byte-level rewrite forces a rehash.
    stat_key = (st.st_size, st.st_mtime_ns, st.st_ino)
    with _cache_lock:
        cached = _identity_cache.get(signature)
    if cached is not None and cached.get("stat_key") == stat_key:
        logger.debug(
            "adapter identity cache hit: path=%s sha256=%s",
            adapter_path,
            cached["sha256"][:12],
        )
        return dict(cached)
    try:
        digest = sha256_file(str(weight_file))
    except OSError:
        logger.warning("adapter identity hash failed: %s", adapter_path)
        return None
    identity = {
        "sha256": digest,
        "signature": signature,
        "weight_bytes": st.st_size,
        "stat_key": stat_key,
        "weight_path": str(weight_file),
    }
    with _cache_lock:
        _identity_cache[signature] = identity
        while len(_identity_cache) > _IDENTITY_CACHE_MAX:
            _identity_cache.pop(next(iter(_identity_cache)))
    logger.info(
        "adapter identity computed: path=%s sha256=%s bytes=%d",
        adapter_path,
        digest[:12],
        identity["weight_bytes"],
    )
    return dict(identity)


def verify_adapter_sha256(adapter_path: str, expected_sha256: str) -> dict:
    """Return the adapter content identity when it matches expected_sha256;
    raise AdapterIdentityMismatchError otherwise (fail closed, #2018)."""
    from ..exceptions import AdapterIdentityMismatchError

    identity = adapter_content_identity(adapter_path)
    if identity is None:
        raise AdapterIdentityMismatchError(str(adapter_path), expected_sha256, None)
    if identity["sha256"].lower() != str(expected_sha256).lower():
        logger.warning(
            "adapter identity mismatch: path=%s expected=%s actual=%s",
            adapter_path,
            expected_sha256[:12],
            identity["sha256"][:12],
        )
        raise AdapterIdentityMismatchError(
            str(adapter_path), expected_sha256, identity["sha256"]
        )
    return identity


__all__ = [
    "ADAPTER_WEIGHT_FILE",
    "adapter_content_identity",
    "sha256_file",
    "verify_adapter_sha256",
]
