"""Consistency validation for restored prefix caches.

A reconstructed cache whose logical offset does not match its key buffer, or
whose primary KV state does not cover the tokens the block table claims, makes
the next update_and_fetch clamp its destination slice and die with a broadcast
shape error (engine 500). Validation runs right after PREFIX-PREP restore so
the request falls back to a full reprocess instead of crashing the step.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _iter_layer_caches(layers: Any):
    if not isinstance(layers, (list, tuple)):
        return
    for idx, layer in enumerate(layers):
        subs = getattr(layer, "caches", None)
        if isinstance(subs, (list, tuple)):
            for sub_idx, sub in enumerate(subs):
                yield idx, sub_idx, sub, type(sub).__name__
        else:
            yield idx, None, layer, type(layer).__name__


def validate_restored_cache(cache_list: Any, expected_tokens: int) -> list[str]:
    """Return a list of human-readable problems with a restored cache.

    Empty list means the cache is consistent with ``expected_tokens``.
    """
    problems: list[str] = []
    for idx, sub_idx, obj, cls_name in _iter_layer_caches(cache_list):
        if obj is None:
            continue
        # Primary KV state: plain KVCache layers and the first sub-cache of a
        # CacheList (model code unpacks cache[0] as the main KV). Pooled or
        # auxiliary sub-caches legitimately carry fewer entries.
        is_primary = sub_idx is None or sub_idx == 0
        offset = getattr(obj, "offset", None)
        if not isinstance(offset, int):
            continue
        keys = getattr(obj, "keys", None)
        if keys is None:
            if offset > 0:
                problems.append(
                    f"layer {idx} sub {sub_idx} ({cls_name}): offset {offset} "
                    f"with keys=None"
                )
            continue
        shape = getattr(keys, "shape", None)
        if shape is None or len(shape) < 3:
            continue
        if offset > shape[2]:
            problems.append(
                f"layer {idx} sub {sub_idx} ({cls_name}): offset {offset} > "
                f"buffer {shape[2]}"
            )
            continue
        if (
            is_primary
            and cls_name == "KVCache"
            and expected_tokens >= 0
            and offset != expected_tokens
        ):
            problems.append(
                f"layer {idx} sub {sub_idx} ({cls_name}): offset {offset} != "
                f"expected {expected_tokens} tokens (truncated or stale restore)"
            )
    return problems


def log_reject_restored_cache(request_id: str, problems: list[str]) -> None:
    logger.warning(
        "Rejecting restored prefix cache for %s: %s — request will "
        "reprocess from scratch",
        request_id[:8] if request_id else "?",
        "; ".join(problems),
    )
