# SPDX-License-Identifier: Apache-2.0
"""CS-4 / CS-5 / CS-6 (#811 audit 0906): model/adapter content fingerprint.

The KV prefix cache, boundary snapshot store, and response cache all isolate
entries by a model identity string. That string is the resolved weight *path*
(for paged/boundary caches) or the request *alias* (for the response cache) —
neither is a content revision. Re-pulling, re-quantizing, or retraining weights
*at the same path/alias* leaves the cache key unchanged, so the next request
silently restores stale KV / returns a stale completion built from the OLD
weights. For LoRA adapters the same hole applies: overwriting the adapter
weights at the same path reuses completions computed against the old adapter.

This module computes a cheap filesystem signal — total size of the weight
files plus their max mtime — and folds it into the cache key. A content
change at the same path then yields a different key, so stale entries are
simply never matched (they age out by TTL / eviction rather than poisoning
new requests). When the path cannot be stat'd (non-local id, missing dir,
no weight files) the raw path/alias is returned unchanged so behavior never
regresses relative to the pre-fix keying.
"""

import hashlib
import logging
import os

logger = logging.getLogger(__name__)

_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".npz", ".bin")


def model_path_signature(path: str) -> str:
    """Return a content-aware signature for a model weight directory.

    ``sha256(path + "|" + total_weight_bytes + "|" + max_weight_mtime)`` when
    weight files are found under ``path``; otherwise the raw ``path`` (no
    regression vs. the old path-only key). The walk runs once per cache init,
    not per request.
    """
    if not path:
        return ""
    total, max_mtime = _scan_weight_files(path)
    if total == 0:
        return path
    sig = hashlib.sha256(f"{path}|{total}|{int(max_mtime)}".encode()).hexdigest()
    logger.debug(
        "CS-4/CS-6 model signature %s -> %s (bytes=%d mtime=%d)",
        path,
        sig[:12],
        total,
        int(max_mtime),
    )
    return sig


def adapter_path_signature(adapter_path: str) -> str:
    """Return a content-aware signature for a LoRA adapter path."""
    if not adapter_path:
        return ""
    digest = hashlib.sha256()
    total = 0
    found = False
    try:
        for root, dirs, files in os.walk(adapter_path):
            dirs.sort()
            for filename in sorted(files):
                if not filename.endswith(_WEIGHT_SUFFIXES):
                    continue
                file_path = os.path.join(root, filename)
                relative_path = os.path.relpath(file_path, adapter_path)
                try:
                    with open(file_path, "rb") as handle:
                        digest.update(relative_path.encode())
                        while chunk := handle.read(1024 * 1024):
                            digest.update(chunk)
                            total += len(chunk)
                    found = True
                except OSError:
                    logger.warning("adapter fingerprint read failed: %s", file_path)
    except OSError:
        return adapter_path
    if not found:
        return adapter_path
    signature = digest.hexdigest()
    logger.debug(
        "adapter content signature %s -> %s (bytes=%d)",
        adapter_path,
        signature[:12],
        total,
    )
    return signature


def adapter_model_cache_identity(model_path: str, adapter_path: str = "") -> str:
    base = model_path_signature(model_path)
    if not adapter_path:
        return base
    adapter = adapter_path_signature(adapter_path)
    return hashlib.sha256(f"{base}|lora|{adapter}".encode()).hexdigest()


def _scan_weight_files(path: str) -> tuple[int, float]:
    total = 0
    max_mtime = 0.0
    try:
        for root, _dirs, files in os.walk(path):
            for fn in files:
                if fn.endswith(_WEIGHT_SUFFIXES):
                    try:
                        st = os.stat(os.path.join(root, fn))
                    except OSError:
                        continue
                    total += st.st_size
                    if st.st_mtime > max_mtime:
                        max_mtime = st.st_mtime
    except OSError:
        return 0, 0.0
    return total, max_mtime
