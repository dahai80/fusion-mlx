# SPDX-License-Identifier: Apache-2.0
"""Paged SSD cache -- cold layer for KV cache blocks."""

import errno
import hashlib
import json
import logging
import os
import queue
import shutil
import struct
import threading
import time
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CACHE_FORMAT_VERSION = "3"
_READABLE_CACHE_FORMAT_VERSIONS = frozenset({"2", "3"})
_MAX_INLINE_UNLINKS_PER_SAVE = 32
# #1030: max batches (lock-hold / unlink cycles) per enforce_size_limit call.
# Batching releases _state_lock between batches, so a flood of concurrent
# saves could keep the cache over limit and the loop spinning; this caps the
# total work so the call always returns (the next call resumes enforcement).
_MAX_ENFORCE_SIZE_LIMIT_ITERATIONS = 1000
# #1029: a failed eviction unlink (index entry removed, file unlink raised)
# orphans the .safetensors file, which _tracked_ssd_size() no longer counts —
# so real disk usage silently exceeds the tracked size. The background writer
# sweeps such orphans every _ORPHAN_SWEEP_INTERVAL_S while running. Only files
# older than _ORPHAN_SWEEP_MIN_AGE_S are swept, so a file mid-write or just
# re-saved (fresh mtime from the rename) is never mistaken for an orphan.
_ORPHAN_SWEEP_INTERVAL_S = 60.0
_ORPHAN_SWEEP_MIN_AGE_S = 30.0

# #1299: live PagedSSDCacheManager count per resolved cache_dir. Multiple
# engines (e.g. a 4B serve model and a pool-loaded 27B VLM) each build their
# own manager over the same directory; each manager only knows its own
# index, so any other manager's freshly stored blocks look orphaned to it
# and the periodic sweep deleted them within a minute (observed: 19 and 23
# blocks removed at 16:35/16:37). With more than one manager on a dir,
# sweeping is disabled — orphan reclaim is a space optimization, deleting
# a live manager's blocks is data loss.
_ACTIVE_MANAGERS_BY_CACHE_DIR: dict[str, int] = {}
# #1428: same reasoning applied to eviction. A live manager's blocks are the
# warm prefix cache its next request depends on — reclaiming them turns a
# delta prefill back into a full cold prefill. Only models with no live
# manager on this cache_dir (a switched-away model) stay reclaimable.
_ACTIVE_MANAGER_MODELS_BY_CACHE_DIR: dict[str, set[str]] = {}
_ACTIVE_MANAGERS_LOCK = threading.Lock()
# #1037: single-hex-char shard subdirs created under the cache dir (see
# __init__). The default cache dir is a shared global path, so the startup
# repair must only touch .tmp files inside our own shard layout.
_HEX_SHARD_DIRS = frozenset("0123456789abcdef")


def _is_hex_blob_name(name: str) -> bool:
    # #1037: our block files/tmp are named {block_hash.hex()} (even-length
    # hex). Foreign files another process drops in the shared cache dir are
    # not, so this distinguishes ours for the orphan-tmp cleanup.
    if len(name) % 2 != 0:
        return False
    try:
        bytes.fromhex(name)
    except ValueError:
        return False
    return True


try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

if HAS_MLX:
    _MX_DTYPE_MAP = {
        "float16": ("F16", 2),
        "float32": ("F32", 4),
        "bfloat16": ("BF16", 2),
        "int8": ("I8", 1),
        "int16": ("I16", 2),
        "int32": ("I32", 4),
        "int64": ("I64", 8),
        "uint8": ("U8", 1),
        "uint16": ("U16", 2),
        "uint32": ("U32", 4),
        "uint64": ("U64", 8),
    }
    _MX_TO_ST_DTYPE = {}
    _ST_TO_MX_DTYPE = {}
    for _dn, (_ss, _) in _MX_DTYPE_MAP.items():
        try:
            _md = getattr(mx, _dn)
            _MX_TO_ST_DTYPE[_md] = _ss
            _ST_TO_MX_DTYPE[_ss] = _md
        except AttributeError:
            pass
else:
    _MX_DTYPE_MAP = {}
    _MX_TO_ST_DTYPE = {}
    _ST_TO_MX_DTYPE = {}


def _canonicalize_layer_cache_types(
    layer_cache_types: list[str] | tuple[str, ...] | None,
) -> list[str] | None:
    if layer_cache_types is None:
        return None
    wrapper_to_canonical = {
        "SizedArraysCache": "ArraysCache",
        "PrefillReadyRotatingKVCache": "RotatingKVCache",
        # P1-4: TurboQuant cold-tier blocks restore to fp16 KVCache layout
        # (prefix_cache _canonical_layer_cache_types collapses the same
        # names); without this the scan rejects every TQ block against a
        # live KVCache signature and post-restart block hits miss.
        "TurboQuantKVCache": "KVCache",
        "BatchTurboQuantKVCache": "KVCache",
        "K8V4TurboQuantKVCache": "KVCache",
    }
    # Issue #2075: make_turboquant_kv_cache mints per-bits subclasses
    # (TurboQuantKVCacheB4, ...); collapse them like their base names.
    canonical = []
    for ct in layer_cache_types:
        if ct in wrapper_to_canonical:
            canonical.append(wrapper_to_canonical[ct])
        elif ct.startswith(("TurboQuantKVCacheB", "BatchTurboQuantKVCacheB")):
            canonical.append("KVCache")
        else:
            canonical.append(ct)
    return canonical


def _layout_scoped_block_hash(
    block_hash: bytes,
    model_name: str,
    layer_cache_types: list[str] | tuple[str, ...] | None,
) -> bytes:
    canonical = _canonicalize_layer_cache_types(layer_cache_types)
    if not canonical:
        return block_hash
    layout = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(
        b"fusion-mlx-ssd-layout-v1\0"
        + block_hash
        + b"\0"
        + (model_name or "").encode("utf-8")
        + b"\0"
        + layout.encode("ascii")
    ).digest()


def _cache_compat_signature(
    *,
    model_name: str = "",
    num_layers: int = 0,
    block_size: int = 0,
    layer_cache_types: list[str] | None = None,
) -> str:
    payload = {
        "model_name": model_name or "",
        "num_layers": int(num_layers or 0),
        "block_size": int(block_size or 0),
        "layer_cache_types": list(
            _canonicalize_layer_cache_types(layer_cache_types) or []
        ),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _compute_max_pending_writes(
    block_size_tokens: int = 256,
    kv_bytes_per_token: int = 200_000,
) -> int:
    _FLOOR = 16
    _CEILING = 256
    _HARD_BUDGET_FRACTION = 0.30
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        total_ram = page_size * phys_pages
    except (ValueError, OSError, AttributeError):
        total_ram = 64 * 1024**3
    bytes_per_slot = max(1, block_size_tokens * kv_bytes_per_token)
    soft_target = max(_FLOOR, total_ram // bytes_per_slot)
    hard_budget = max(_FLOOR, int(total_ram * _HARD_BUDGET_FRACTION / bytes_per_slot))
    cap = min(soft_target, hard_budget)
    return max(_FLOOR, min(cap, _CEILING))


def parse_size(size_str: str) -> int:
    size_str = size_str.strip().upper()
    if not size_str:
        raise ValueError("empty size string")
    factors = {
        "TB": 1024**4,
        "GB": 1024**3,
        "MB": 1024**2,
        "KB": 1024,
        "T": 1024**4,
        "G": 1024**3,
        "M": 1024**2,
        "K": 1024,
    }
    for suffix in sorted(factors.keys(), key=len, reverse=True):
        if size_str.endswith(suffix):
            num_part = size_str[: -len(suffix)]
            if not num_part:
                raise ValueError(f"invalid size format: {size_str!r}")
            try:
                return int(float(num_part) * factors[suffix])
            except ValueError:
                raise ValueError(f"invalid size format: {size_str!r}")
    try:
        return int(size_str)
    except ValueError:
        raise ValueError(f"invalid size format: {size_str!r}")


@dataclass
class PagedSSDBlockMetadata:
    block_hash: bytes = b""
    file_path: Path = field(default_factory=lambda: Path(""))
    file_size: int = 0
    token_count: int = 0
    created_at: float = 0.0
    last_access: float = 0.0
    num_layers: int = 0
    model_name: str = ""
    block_size: int = 0
    cache_signature: str = ""
    content_hash: str = ""
    layer_cache_types: list[str] | None = None
    layer_meta_states: list[tuple[int, ...]] | None = None
    layout_scoped: bool = False
    source_block_hash: bytes = b""

    def touch(self):
        self.last_access = time.time()

    def to_dict(self) -> dict:
        d = {
            "block_hash": self.block_hash.hex(),
            "file_path": str(self.file_path),
            "file_size": self.file_size,
            "token_count": self.token_count,
            "created_at": self.created_at,
            "last_access": self.last_access,
            "num_layers": self.num_layers,
            "model_name": self.model_name,
            "block_size": self.block_size,
            "cache_signature": self.cache_signature,
            "content_hash": self.content_hash,
            "layout_scoped": self.layout_scoped,
            "source_block_hash": self.source_block_hash.hex(),
        }
        if self.layer_cache_types is not None:
            d["layer_cache_types"] = list(self.layer_cache_types)
        if self.layer_meta_states is not None:
            d["layer_meta_states"] = [list(s) for s in self.layer_meta_states]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PagedSSDBlockMetadata":
        return cls(
            block_hash=(
                bytes.fromhex(d["block_hash"])
                if isinstance(d.get("block_hash"), str)
                else d.get("block_hash", b"")
            ),
            file_path=Path(d.get("file_path", "")),
            file_size=d.get("file_size", 0),
            token_count=d.get("token_count", 0),
            created_at=d.get("created_at", 0.0),
            last_access=d.get("last_access", 0.0),
            num_layers=d.get("num_layers", 0),
            model_name=d.get("model_name", ""),
            block_size=d.get("block_size", 0),
            cache_signature=d.get("cache_signature", ""),
            content_hash=d.get("content_hash", ""),
            layout_scoped=d.get("layout_scoped", False),
            source_block_hash=(
                bytes.fromhex(d["source_block_hash"])
                if d.get("source_block_hash")
                else b""
            ),
            layer_cache_types=d.get("layer_cache_types"),
            layer_meta_states=(
                [tuple(s) for s in d["layer_meta_states"]]
                if d.get("layer_meta_states") is not None
                else None
            ),
        )


@dataclass
class PagedSSDCacheIndex:
    max_size_bytes: int = 0
    blocks: OrderedDict[bytes, PagedSSDBlockMetadata] = field(
        default_factory=OrderedDict
    )
    _total_size: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _by_source: dict[bytes, set[bytes]] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if not isinstance(self.blocks, OrderedDict):
            self.blocks = OrderedDict()
        if not isinstance(self._lock, type(threading.RLock())):
            self._lock = threading.RLock()

    @property
    def count(self) -> int:
        return len(self.blocks)

    @property
    def total_size(self) -> int:
        return self._total_size

    @property
    def max_size(self) -> int:
        return self.max_size_bytes

    def add(self, metadata: PagedSSDBlockMetadata):
        with self._lock:
            old = self.blocks.get(metadata.block_hash)
            if old is not None:
                self._total_size = max(0, self._total_size - old.file_size)
                self._remove_source(old)
            self.blocks[metadata.block_hash] = metadata
            self._total_size += metadata.file_size
            source = metadata.source_block_hash or metadata.block_hash
            metadata.source_block_hash = source
            self._by_source.setdefault(source, set()).add(metadata.block_hash)

    def _remove_source(self, metadata: PagedSSDBlockMetadata) -> None:
        source = metadata.source_block_hash or metadata.block_hash
        keys = self._by_source.get(source)
        if keys is None:
            return
        keys.discard(metadata.block_hash)
        if not keys:
            self._by_source.pop(source, None)

    def _protected_keys(self, protected_hashes: set[bytes]) -> set[bytes]:
        with self._lock:
            protected = set(protected_hashes)
            for source in protected_hashes:
                protected.update(self._by_source.get(source, ()))
            return protected

    def get_by_source(self, source_block_hash: bytes):
        with self._lock:
            return [
                (key, self.blocks[key])
                for key in self._by_source.get(source_block_hash, ())
                if key in self.blocks
            ]

    def _resolve_legacy_source(self, block_hash: bytes) -> bytes:
        if block_hash in self.blocks:
            return block_hash
        candidates = [
            key
            for key in self._by_source.get(block_hash, ())
            if key in self.blocks and not self.blocks[key].layout_scoped
        ]
        if len(candidates) == 1:
            return candidates[0]
        return block_hash

    def get(self, block_hash: bytes) -> PagedSSDBlockMetadata | None:
        with self._lock:
            return self.blocks.get(self._resolve_legacy_source(block_hash))

    def remove(self, block_hash: bytes) -> PagedSSDBlockMetadata | None:
        with self._lock:
            block_hash = self._resolve_legacy_source(block_hash)
            meta = self.blocks.pop(block_hash, None)
            if meta is not None:
                self._total_size = max(0, self._total_size - meta.file_size)
                self._remove_source(meta)
            return meta

    def touch(self, block_hash: bytes):
        with self._lock:
            block_hash = self._resolve_legacy_source(block_hash)
            if block_hash in self.blocks:
                self.blocks.move_to_end(block_hash)
                self.blocks[block_hash].touch()

    def get_lru_entries(self, count: int) -> list[PagedSSDBlockMetadata]:
        with self._lock:
            sorted_entries = sorted(self.blocks.values(), key=lambda m: m.last_access)
            return sorted_entries[:count]

    def sort_lru(self) -> None:
        with self._lock:
            sorted_items = sorted(self.blocks.items(), key=lambda kv: kv[1].last_access)
            self.blocks.clear()
            for k, v in sorted_items:
                self.blocks[k] = v

    def evict_until_size(self, target_size: int) -> list[PagedSSDBlockMetadata]:
        evicted = []
        with self._lock:
            while self._total_size > target_size and self.blocks:
                lru_hash = min(
                    self.blocks.keys(), key=lambda h: self.blocks[h].last_access
                )
                meta = self.blocks.pop(lru_hash)
                self._total_size = max(0, self._total_size - meta.file_size)
                self._remove_source(meta)
                evicted.append(meta)
        return evicted

    def contains(self, block_hash: bytes) -> bool:
        with self._lock:
            return self._resolve_legacy_source(block_hash) in self.blocks

    def get_all_hashes(self) -> list[bytes]:
        with self._lock:
            return list(self.blocks.keys())

    def update_file_size(self, block_hash: bytes, new_size: int):
        with self._lock:
            meta = self.blocks.get(block_hash)
            if meta is not None:
                old_size = meta.file_size
                meta.file_size = new_size
                self._total_size = max(0, self._total_size - old_size + new_size)


def _encode_shape(shape: tuple[int, ...]) -> bytes:
    return struct.pack(f">{len(shape)}I", *shape)


def _dtype_to_st_str(dtype) -> str:
    if dtype in _MX_TO_ST_DTYPE:
        return _MX_TO_ST_DTYPE[dtype]
    dtype_name = str(dtype).lower()
    for dn, (ss, _) in _MX_DTYPE_MAP.items():
        if dn in dtype_name:
            return ss
    return "F32"


def _is_bfloat16(dtype) -> bool:
    if dtype in _MX_TO_ST_DTYPE and _MX_TO_ST_DTYPE[dtype] == "BF16":
        return True
    if HAS_MLX and dtype == mx.bfloat16:
        return True
    return "bfloat16" in str(dtype).lower()


def _extract_tensor_bytes(arr) -> tuple[bytes, str, list[int]]:
    if not HAS_MLX:
        return (b"", "F32", [1])
    if hasattr(arr, "nbytes") and hasattr(arr, "dtype"):
        # #1272: caller already batch-eval'd this array (per-block eval in
        # prefix_cache store loop) — skip the mx.array re-wrap + per-tensor
        # eval syncs. memoryview read is sync-free post-eval. bfloat16 path
        # still needs the uint16 view; it re-syncs but only once per tensor.
        dtype_str = _dtype_to_st_str(arr.dtype)
        shape = list(arr.shape)
        try:
            if _is_bfloat16(arr.dtype):
                raw = bytes(memoryview(arr.view(mx.uint16)))
            else:
                raw = bytes(memoryview(arr))
        except TypeError:
            raw = bytes(arr) if hasattr(arr, "__bytes__") else b""
        return raw, dtype_str, shape
    if isinstance(arr, (str, bytes)):
        # #1236: TQ v2 marker strings used to reach mx.array(str) and crash
        # every async store. Fail loud instead of silently killing reuse.
        raise TypeError(
            f"_extract_tensor_bytes expects mx.array, got {type(arr).__name__}; "
            "marker/non-tensor element reached generic tensor path"
        )
    try:
        arr = mx.array(arr)
    except (ValueError, TypeError) as e:
        # Ragged nested lists (variable-shape spec-cache states) cannot form
        # an mx.array; log the element shapes so the owning layer type can be
        # identified and either flattened or skipped upstream.
        summary = []
        try:
            for sub in list(arr):
                summary.append(
                    f"{type(sub).__name__}"
                    f"{getattr(sub, 'shape', len(sub) if hasattr(sub, '__len__') else '?')}"
                )
        except Exception:
            summary = [f"{type(arr).__name__}(unreadable)"]
        raise ValueError(f"non-uniform tensor state: {summary[:8]} ({e})") from e
    mx.eval(arr)
    dtype_str = _dtype_to_st_str(arr.dtype)
    shape = list(arr.shape)
    try:
        if _is_bfloat16(arr.dtype):
            raw = bytes(memoryview(arr.view(mx.uint16)))
        else:
            raw = bytes(memoryview(arr))
    except TypeError:
        raw = bytes(arr) if hasattr(arr, "__bytes__") else b""
    return raw, dtype_str, shape


def _content_signature(tensors_raw: dict[str, tuple[bytes, str, list[int]]]) -> str:
    # #1040: cheap content discriminator for id-derived (block_id) block hashes.
    # Samples the leading bytes of each tensor plus dtype/shape/size so a reused
    # block_id holding different data yields a different signature and is not
    # wrongly deduped. Sample-based to stay cheap on large KV blocks.
    h = hashlib.sha256()
    total = 0
    for key in sorted(tensors_raw):
        raw, dtype, shape = tensors_raw[key]
        total += len(raw)
        h.update(raw[:4096])
        h.update(dtype.encode("ascii"))
        h.update(repr(shape).encode("ascii"))
    h.update(str(total).encode("ascii"))
    h.update(str(len(tensors_raw)).encode("ascii"))
    return h.hexdigest()[:32]


# Composite nstate element support (DeepSeek-V4-Flash CacheList layers).
# A top-level ``__nstate__`` marker's element list may hold not just flat
# ``mx.array`` values but composite sub-states: a 2-tuple of arrays (the
# rotating sub-state), a nested ``__nstate__`` marker with ``None`` sub-
# elements (the pooling sub-state), or a bare ``None``. The pre-fix store
# path assumed every element was a flat array, so ``_extract_tensor_bytes``
# raised on a tuple/str/None and bled the block save. The helpers below
# recursively flatten composite elements into the same ``tensors_raw`` /
# ``file_metadata`` maps the flat path uses, tagged by a ``_kind`` metadata
# key so the load path can rebuild the exact structure. Flat arrays keep
# the legacy untagged key (no ``_kind``), so existing v3 caches stay
# readable and the format version is not bumped.


def _store_nstate_element(
    item,
    key_prefix: str,
    tensors_raw: dict,
    file_metadata: dict,
) -> None:
    kind = _nstate_element_kind(item)
    if kind == "array":
        tensors_raw[key_prefix] = _extract_tensor_bytes(item)
        return
    file_metadata[f"{key_prefix}_kind"] = kind
    if kind == "none":
        return
    if kind == "tuple":
        subs = list(item)
        file_metadata[f"{key_prefix}_count"] = str(len(subs))
        for m, sub in enumerate(subs):
            _store_nstate_element(
                sub, f"{key_prefix}_sub_{m}", tensors_raw, file_metadata
            )
        return
    if kind == "nstate":
        file_metadata[f"{key_prefix}_class"] = str(item[1])
        subs = list(item[2])
        file_metadata[f"{key_prefix}_count"] = str(len(subs))
        for m, sub in enumerate(subs):
            _store_nstate_element(
                sub, f"{key_prefix}_sub_{m}", tensors_raw, file_metadata
            )


def _nstate_element_kind(item) -> str:
    if item is None:
        return "none"
    if isinstance(item, tuple) and len(item) >= 3 and item[0] == "__nstate__":
        return "nstate"
    if isinstance(item, (tuple, list)):
        return "tuple"
    return "array"


def _load_nstate_element(
    key_prefix: str,
    file_metadata: dict,
    get_tensor,
):
    kind = file_metadata.get(f"{key_prefix}_kind", "array")
    if kind == "none":
        return None
    if kind == "array":
        raw = get_tensor(key_prefix)
        return raw
    if kind == "tuple":
        count = int(file_metadata.get(f"{key_prefix}_count", 0))
        return [
            _load_nstate_element(f"{key_prefix}_sub_{m}", file_metadata, get_tensor)
            for m in range(count)
        ]
    if kind == "nstate":
        count = int(file_metadata.get(f"{key_prefix}_count", 0))
        cls = file_metadata.get(f"{key_prefix}_class")
        subs = [
            _load_nstate_element(f"{key_prefix}_sub_{m}", file_metadata, get_tensor)
            for m in range(count)
        ]
        return ("__nstate__", cls, subs)
    return get_tensor(key_prefix)


def _store_tq_state(
    item,
    key_prefix: str,
    tensors_raw: dict,
    file_metadata: dict,
) -> None:
    # TurboQuant v2 quantized states are NamedTuples of mx.arrays (vendored
    # mlx_vlm.turboquant: TurboQuantMSEState, TurboQuantSplitState, ...).
    # Store them structurally — class name per container, arrays as tensors —
    # so the load path can rebuild the exact NamedTuple classes. The prefix
    # cache reconstruct path feeds these to _concat_state, which dispatches
    # on type and raises TypeError on a plain tuple.
    if isinstance(item, mx.array):
        tensors_raw[key_prefix] = _extract_tensor_bytes(item)
        return
    if isinstance(item, (tuple, list)):
        file_metadata[f"{key_prefix}_cls"] = type(item).__name__
        file_metadata[f"{key_prefix}_count"] = str(len(item))
        for m, sub in enumerate(item):
            _store_tq_state(sub, f"{key_prefix}_sub_{m}", tensors_raw, file_metadata)
        return
    raise TypeError(
        f"Unsupported TurboQuant state element at {key_prefix}: {type(item).__name__}"
    )


def _load_tq_state(key_prefix: str, file_metadata: dict, get_tensor):
    cls_name = file_metadata.get(f"{key_prefix}_cls")
    if cls_name is None:
        return get_tensor(key_prefix)
    count = int(file_metadata.get(f"{key_prefix}_count", 0))
    subs = [
        _load_tq_state(f"{key_prefix}_sub_{m}", file_metadata, get_tensor)
        for m in range(count)
    ]
    if cls_name == "tuple":
        return tuple(subs)
    if cls_name == "list":
        return subs
    try:
        from mlx_vlm.turboquant import (
            TurboQuantMSEState,
            TurboQuantPolarProdState,
            TurboQuantPolarState,
            TurboQuantProdState,
            TurboQuantSplitState,
        )
    except ImportError as e:
        raise TypeError(
            f"TurboQuant state class {cls_name} unavailable for SSD reconstruction: {e}"
        ) from e
    classes = {
        "TurboQuantMSEState": TurboQuantMSEState,
        "TurboQuantProdState": TurboQuantProdState,
        "TurboQuantPolarState": TurboQuantPolarState,
        "TurboQuantPolarProdState": TurboQuantPolarProdState,
        "TurboQuantSplitState": TurboQuantSplitState,
    }
    cls = classes.get(cls_name)
    if cls is None:
        raise TypeError(f"Unknown TurboQuant state class: {cls_name}")
    return cls(*subs)


def _has_zero_dim(shape: tuple[int, ...]) -> bool:
    return any(d == 0 for d in shape)


def _restore_tensor_from_bytes(data: bytes, dtype_str: str, shape: list[int]):
    if not HAS_MLX:
        return None
    mx_dtype = _ST_TO_MX_DTYPE.get(dtype_str, mx.float32)
    try:
        if len(shape) > 0 and any(d == 0 for d in shape):
            return mx.zeros(shape, dtype=mx_dtype)
        import numpy as np

        if _is_bfloat16(mx_dtype):
            raw_uint16 = mx.array(np.frombuffer(data, dtype=np.uint16)).reshape(shape)
            arr = raw_uint16.view(mx.bfloat16)
        else:
            np_dtype_map = {
                mx.float32: np.float32,
                mx.float16: np.float16,
                mx.int8: np.int8,
                mx.int16: np.int16,
                mx.int32: np.int32,
                mx.int64: np.int64,
                mx.uint8: np.uint8,
                mx.uint16: np.uint16,
                mx.uint32: np.uint32,
                mx.uint64: np.uint64,
            }
            np_dtype = np_dtype_map.get(mx_dtype)
            if np_dtype is not None:
                arr = mx.array(np.frombuffer(data, dtype=np_dtype)).reshape(shape)
            else:
                arr = mx.array(memoryview(data)).astype(mx_dtype).reshape(shape)
        mx.eval(arr)
        return arr
    except Exception as e:
        logger.warning(
            "Corrupt KV cache tensor (shape=%s, dtype=%s): %s; treating as cache miss",
            shape,
            dtype_str,
            e,
        )
        return None


def _write_safetensors_no_mx(
    path: str,
    tensors: dict[str, tuple[bytes, str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> int:
    header = {}
    offset = 0
    chunks = []
    for name, (raw, dtype_str, sh) in sorted(tensors.items()):
        header[name] = {
            "dtype": dtype_str,
            "shape": sh,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    if metadata:
        header["__metadata__"] = metadata
    header_json = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for chunk in chunks:
            f.write(chunk)
        # R-12 (#811): fsync the temp file before the caller os.rename()s it
        # to its final path. Without this, a power loss after the rename
        # commits in the FS journal but before the data lands on disk leaves
        # a zero-length / truncated file that verify_and_repair_index accepts
        # as valid KV -> silent corruption on recovery.
        try:
            f.flush()
            os.fsync(f.fileno())
        except OSError as e:
            logger.warning("fsync of SSD cache temp file %s failed: %s", path, e)
    try:
        return os.path.getsize(path)
    except OSError:
        return offset + len(header_json) + 8


@dataclass
class _HotCacheBudgetEntry:
    owner: Any
    block_hash: bytes
    size_bytes: int


class SharedHotCacheBudget:
    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self._entries: OrderedDict[tuple[int, bytes], _HotCacheBudgetEntry] = (
            OrderedDict()
        )
        self._total_bytes = 0
        self._lock = threading.RLock()
        # M5: owners being torn down — prevent concurrent save_block() from
        # re-inserting entries for an owner after forget_owner() removed them.
        self._shutting_down_owners: set[int] = set()

    @staticmethod
    def _key(owner: Any, block_hash: bytes) -> tuple[int, bytes]:
        return (id(owner), block_hash)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def remaining_bytes(self) -> int:
        with self._lock:
            return max(0, self.max_bytes - self._total_bytes)

    def touch(self, owner: Any, block_hash: bytes) -> None:
        with self._lock:
            key = self._key(owner, block_hash)
            if key in self._entries:
                self._entries.move_to_end(key)

    def forget(self, owner: Any, block_hash: bytes) -> None:
        with self._lock:
            key = self._key(owner, block_hash)
            entry = self._entries.pop(key, None)
            if entry is not None:
                self._total_bytes = max(0, self._total_bytes - entry.size_bytes)

    def forget_owner(self, owner: Any) -> None:
        owner_id = id(owner)
        with self._lock:
            # M5: mark owner as shutting down so concurrent put() skips it
            self._shutting_down_owners.add(owner_id)
            keys = [key for key in self._entries if key[0] == owner_id]
            for key in keys:
                entry = self._entries.pop(key)
                self._total_bytes = max(0, self._total_bytes - entry.size_bytes)
            # Clean up the marker after removal completes
            self._shutting_down_owners.discard(owner_id)

    def clear_all_owners(self) -> int:
        with self._lock:
            owners = []
            seen = set()
            for entry in self._entries.values():
                if id(entry.owner) not in seen:
                    seen.add(id(entry.owner))
                    owners.append(entry.owner)
        cleared = 0
        for owner in owners:
            fn = getattr(owner, "clear_hot_cache", None)
            if callable(fn):
                try:
                    cleared += fn()
                except Exception:
                    logger.warning(
                        "clear_hot_cache failed for an orphaned owner", exc_info=True
                    )
        return cleared

    def shrink_to(
        self, target_bytes: int, protected_hashes: set[bytes] | None = None
    ) -> int:
        target_bytes = max(0, int(target_bytes))
        protected_hashes = protected_hashes or set()
        with self._lock:
            entries = list(self._entries.items())
            total_bytes = self._total_bytes
        owners = {}
        for _, entry in entries:
            owners.setdefault(id(entry.owner), entry.owner)
        protected_by_owner = {
            owner_id: owner._protected_hot_cache_hashes(protected_hashes)
            for owner_id, owner in owners.items()
        }
        selected: dict[tuple, Any] = {}
        for key, candidate in entries:
            if total_bytes <= target_bytes:
                break
            if candidate.block_hash in protected_by_owner[key[0]]:
                continue
            selected[key] = candidate
            total_bytes = max(0, total_bytes - candidate.size_bytes)
        victims: list[tuple[Any, bytes, int]] = []
        with self._lock:
            for key, candidate in selected.items():
                current = self._entries.get(key)
                if current is not candidate:
                    continue
                self._entries.pop(key)
                self._total_bytes = max(0, self._total_bytes - candidate.size_bytes)
                victims.append(
                    (candidate.owner, candidate.block_hash, candidate.size_bytes)
                )
        freed = 0
        for owner, block_hash, size_bytes in victims:
            evicted = owner._hot_cache_remove(block_hash, update_budget=False)
            if evicted is not None:
                freed += size_bytes
                owner._handle_hot_cache_eviction(block_hash, evicted)
        return freed

    def put(
        self, owner: Any, block_hash: bytes, size_bytes: int
    ) -> list[tuple[Any, bytes]]:
        victims: list[tuple[Any, bytes]] = []
        size_bytes = max(0, int(size_bytes))
        with self._lock:
            # M5: skip insert if owner is being torn down by forget_owner()
            if id(owner) in self._shutting_down_owners:
                return victims
            key = self._key(owner, block_hash)
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_bytes = max(0, self._total_bytes - old.size_bytes)
            self._entries[key] = _HotCacheBudgetEntry(
                owner=owner,
                block_hash=block_hash,
                size_bytes=size_bytes,
            )
            self._total_bytes += size_bytes
            while self._total_bytes > self.max_bytes and self._entries:
                victim_key, victim = self._entries.popitem(last=False)
                if victim_key == key and not self._entries:
                    self._entries[victim_key] = victim
                    break
                self._total_bytes = max(0, self._total_bytes - victim.size_bytes)
                victims.append((victim.owner, victim.block_hash))
        return victims


@dataclass
class _SSDCacheStats:
    hits: int = 0
    misses: int = 0
    saves: int = 0
    saves_deduped: int = 0
    saves_persisted: int = 0
    loads: int = 0
    errors: int = 0
    hot_cache_hits: int = 0
    hot_cache_promotions: int = 0
    hot_cache_evictions: int = 0
    preload_blocks_loaded: int = 0
    preload_calls: int = 0
    preload_time_ms: float = 0.0
    evict_unlink_failures: int = 0
    ssd_write_drops: int = 0
    ssd_inline_write_fallbacks: int = 0
    configured_max_size_bytes: int = 0
    max_size_bytes: int = 0
    total_size_bytes: int = 0
    num_blocks: int = 0
    utilization: float = 0.0

    def reset(self):
        for f in self.__dataclass_fields__:
            setattr(self, f, type(getattr(self, f))())


PagedSSDCacheStats = _SSDCacheStats


class PagedSSDCacheManager:
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        max_size_bytes: int = 100 * 1024**3,
        max_cache_size: int | None = None,
        block_size: int = 0,
        expected_model_name: str = "",
        expected_num_layers: int = 0,
        expected_block_size: int = 0,
        expected_block_size_tokens: int = 0,
        expected_kv_bytes_per_token: int = 200_000,
        expected_layer_cache_types: list[str] | None = None,
        hot_cache_max_bytes: int = 0,
        hot_cache_budget: SharedHotCacheBudget | None = None,
        hot_cache_only: bool = False,
    ):
        if cache_dir is None:
            if hot_cache_only:
                # Pure-memory mode with no SSD dir: keep _cache_dir=None so
                # every disk path is a no-op. (If a caller explicitly passes a
                # cache_dir alongside hot_cache_only, honor it - some unit
                # tests use that hybrid to exercise inline eviction without a
                # writer thread.)
                self._cache_dir = None
            else:
                self._cache_dir = Path("/tmp/fusion_mlx_ssd_cache")
        else:
            self._cache_dir = Path(cache_dir)
        effective_max = max_cache_size if max_cache_size is not None else max_size_bytes
        self._max_size = effective_max
        self._configured_max_size = effective_max
        self._expected_model_name = expected_model_name
        self._expected_num_layers = expected_num_layers
        self._expected_block_size = expected_block_size or expected_block_size_tokens
        self._expected_block_size_tokens = (
            expected_block_size_tokens or expected_block_size
        )
        self._expected_kv_bytes_per_token = expected_kv_bytes_per_token
        self._expected_layer_cache_types = (
            list(expected_layer_cache_types)
            if expected_layer_cache_types is not None
            else None
        )
        self._signature_sweep_completed = False
        # #1299: see _ACTIVE_MANAGERS_BY_CACHE_DIR — sweeps are disabled
        # while another manager shares this cache_dir. The live count is
        # checked at sweep time (not here): the first manager constructed
        # would otherwise stay enabled and delete the second manager's
        # blocks.
        self._cache_dir_key = None
        if self._cache_dir is not None and not hot_cache_only:
            self._cache_dir_key = str(self._cache_dir.resolve())
            with _ACTIVE_MANAGERS_LOCK:
                _ACTIVE_MANAGERS_BY_CACHE_DIR[self._cache_dir_key] = (
                    _ACTIVE_MANAGERS_BY_CACHE_DIR.get(self._cache_dir_key, 0) + 1
                )
                active = _ACTIVE_MANAGERS_BY_CACHE_DIR[self._cache_dir_key]
                if self._expected_model_name:
                    _ACTIVE_MANAGER_MODELS_BY_CACHE_DIR.setdefault(
                        self._cache_dir_key, set()
                    ).add(self._expected_model_name)
            if active > 1:
                logger.warning(
                    "SSD orphan sweep disabled for %s: %d PagedSSDCacheManager "
                    "instances share this cache_dir — sweeping would delete "
                    "another manager's blocks",
                    self._cache_dir,
                    active,
                )
        self._hot_cache_only = hot_cache_only
        self._hot_cache_max_bytes = hot_cache_max_bytes
        self._hot_cache_budget = hot_cache_budget

        self._max_pending_writes = _compute_max_pending_writes(
            block_size_tokens=self._expected_block_size_tokens or 256,
            kv_bytes_per_token=expected_kv_bytes_per_token,
        )
        self._write_queue: queue.Queue = queue.Queue(maxsize=self._max_pending_writes)
        self._pending_write_hashes: set[bytes] = set()
        self._pending_write_hashes_lock = threading.Lock()
        self._pending_writes: dict[bytes, dict] = {}

        self._index = PagedSSDCacheIndex(max_size_bytes=effective_max)
        self._incompatible_index = PagedSSDCacheIndex(max_size_bytes=effective_max)
        self._state_lock = threading.RLock()

        self._stats: dict[str, int | float] = {
            "hits": 0,
            "misses": 0,
            "saves": 0,
            "saves_deduped": 0,
            "saves_persisted": 0,
            "loads": 0,
            "errors": 0,
            "hot_cache_hits": 0,
            "hot_cache_promotions": 0,
            "hot_cache_evictions": 0,
            "preload_blocks_loaded": 0,
            "preload_calls": 0,
            "preload_time_ms": 0.0,
            "evict_unlink_failures": 0,
            "ssd_write_drops": 0,
            "ssd_inline_write_fallbacks": 0,
        }

        self._branch_leases: OrderedDict[
            tuple, tuple[int, float, tuple[bytes, ...]]
        ] = OrderedDict()
        self._branch_protected: set[bytes] = set()
        self._hot_cache: OrderedDict[bytes, dict] = OrderedDict()
        self._hot_cache_lock = threading.RLock()
        self._hot_cache_total_bytes = 0
        # #2188: rate-limit for eviction visibility. Under a hot cache cap
        # below the prompt working set, chain-head blocks evict first and
        # every later prefix hit truncates to zero — silent at DEBUG.
        self._last_hot_evict_log = 0.0

        self._disk_usage_cache_time = 0.0
        self._disk_usage_cache_value: int | None = None
        self._shutting_down = False

        if self._hot_cache_only:
            self._writer_thread = None
            logger.info(
                "paged_ssd_cache hot_cache_only mode: in-memory LRU only, "
                "no disk backing (hot_cache_max_bytes=%s, block_size=%s tokens)",
                self._hot_cache_max_bytes,
                self._expected_block_size_tokens,
            )
            return

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        for char in "0123456789abcdef":
            (self._cache_dir / char).mkdir(parents=True, exist_ok=True)

        self._scan_disk_index()

        self._writer_thread = threading.Thread(
            target=self._background_writer,
            daemon=True,
            name="ssd-cache-writer",
        )
        self._writer_thread.start()

    @property
    def cache_dir(self) -> Path | None:
        return self._cache_dir

    @property
    def cache_path(self) -> Path | None:
        return self._cache_dir

    @property
    def max_size(self) -> int:
        return self._get_effective_max_size()

    @property
    def configured_max_size(self) -> int:
        return self._configured_max_size

    @property
    def size(self) -> int:
        with self._state_lock:
            return self._tracked_ssd_size()

    def _tracked_ssd_size(self) -> int:
        return self._index.total_size + self._incompatible_index.total_size

    def _tracked_ssd_count(self) -> int:
        return self._index.count + self._incompatible_index.count

    def _get_file_path(self, block_hash: bytes) -> Path | None:
        if self._cache_dir is None:
            return None
        hex_str = block_hash.hex()
        sub_dir = hex_str[0]
        return self._cache_dir / sub_dir / f"{hex_str}.safetensors"

    def _layout_scoped_block_hash(self, block_hash: bytes) -> bytes:
        return _layout_scoped_block_hash(
            block_hash,
            self._expected_model_name,
            self._expected_layer_cache_types,
        )

    def _lookup_block_metadata(
        self, block_hash: bytes
    ) -> tuple[bytes, PagedSSDBlockMetadata | None]:
        scoped_hash = self._layout_scoped_block_hash(block_hash)
        with self._state_lock:
            exact = self._index.blocks.get(block_hash)
            if exact is not None and exact.layout_scoped:
                return exact.block_hash, exact
            meta = self._index.blocks.get(scoped_hash)
            if meta is not None and self._is_compatible_block(meta):
                return meta.block_hash, meta
            if self._expected_layer_cache_types:
                candidates = [
                    (key, candidate)
                    for key, candidate in self._index.get_by_source(block_hash)
                    if not candidate.layout_scoped
                ]
                if len(candidates) == 1 and self._is_compatible_block(candidates[0][1]):
                    return candidates[0]
                return scoped_hash, None
            candidates = self._index.get_by_source(block_hash)
            if len(candidates) == 1:
                return candidates[0]
            return scoped_hash, None

    def _is_other_layout_variant(
        self, meta: PagedSSDBlockMetadata, expected_layer_cache_types: list[str] | None
    ) -> bool:
        if not meta.layout_scoped:
            return False
        if (
            not self._expected_model_name
            or meta.model_name != self._expected_model_name
        ):
            return False
        if (
            self._expected_num_layers > 0
            and meta.num_layers != self._expected_num_layers
        ):
            return False
        expected_block_size = (
            self._expected_block_size or self._expected_block_size_tokens
        )
        if (
            expected_block_size > 0
            and meta.block_size > 0
            and meta.block_size != expected_block_size
        ):
            return False
        return _canonicalize_layer_cache_types(meta.layer_cache_types) != (
            _canonicalize_layer_cache_types(expected_layer_cache_types)
        )

    def _metadata_file_path(self, meta: PagedSSDBlockMetadata | None) -> Path | None:
        if meta is None:
            return None
        if meta.file_path:
            return meta.file_path
        return self._get_file_path(meta.block_hash)

    def has_block(self, block_hash: bytes) -> bool:
        return self._lookup_block_metadata(block_hash)[1] is not None

    def get_block_metadata(self, block_hash: bytes) -> PagedSSDBlockMetadata | None:
        return self._lookup_block_metadata(block_hash)[1]

    def has_resident_data(self, block_hash: bytes) -> bool:
        # #1236: True when the block's tensor data is actually retrievable.
        # SSD-backed mode: full compat-checked resolution (unresolvable
        # blocks get re-saved by callers). In hot_cache_only mode the hot
        # LRU is the sole store, so an index entry without a resident hot
        # entry is a stale pointer.
        if not self._hot_cache_only:
            return self.has_block(block_hash)
        block_hash, meta = self._lookup_block_metadata(block_hash)
        return meta is not None and self._hot_cache_get(block_hash) is not None

    def save_block(
        self,
        block_hash: bytes,
        cache_data: list | None = None,
        token_count: int = 0,
        model_name: str = "",
        layer_cache_types: list[str] | None = None,
        layer_meta_states: list[tuple[int, ...]] | None = None,
        verify_content: bool = False,
        **kwargs,
    ) -> bool:
        if block_hash is None:
            return False
        if self._shutting_down:
            logger.debug(
                "save_block rejected: cache dir %s shutting down",
                self.cache_dir,
            )
            return False
        with self._state_lock:
            exact_meta = self._index.blocks.get(block_hash)
            if exact_meta is not None and not exact_meta.layout_scoped:
                exact_meta = None
        source_block_hash = (
            exact_meta.source_block_hash if exact_meta is not None else block_hash
        )
        if layer_cache_types is None:
            layer_cache_types = (
                exact_meta.layer_cache_types
                if exact_meta is not None
                else self._expected_layer_cache_types
            )
        block_hash = _layout_scoped_block_hash(
            source_block_hash,
            model_name or self._expected_model_name,
            layer_cache_types,
        )
        with self._state_lock:
            already = self._index.blocks.get(block_hash)
        layout_scoped = bool(_canonicalize_layer_cache_types(layer_cache_types))
        if already is not None and not verify_content:
            # #1236: in hot_cache_only mode the hot LRU is the sole store.
            # An index entry without resident tensors must be re-saved.
            if self._hot_cache_only and self._hot_cache_get(block_hash) is None:
                logger.debug(
                    "SSD hot-cache-only dedup skipped: index entry has "
                    "no resident hot data, re-saving block %s",
                    block_hash.hex()[:16],
                )
                self._index.remove(block_hash)
            else:
                # Content-derived hash: same hash == same content.
                self._index.touch(block_hash)
                self._stats["saves_deduped"] += 1
                return True

        if cache_data is None:
            return False

        tensors_raw: dict[str, tuple[bytes, str, list[int]]] = {}
        file_metadata: dict[str, str] = {
            "fusion_cache_format_version": _CACHE_FORMAT_VERSION,
            "block_hash": block_hash.hex(),
            "token_count": str(token_count),
            "num_layers": str(len(cache_data)),
            "model_name": model_name or self._expected_model_name,
            "block_size": str(
                self._expected_block_size
                or self._expected_block_size_tokens
                or token_count
            ),
            "created_at": str(time.time()),
            "layout_scoped": "1" if layout_scoped else "0",
            "source_block_hash": source_block_hash.hex(),
        }
        if layer_cache_types is not None:
            file_metadata["layer_cache_types"] = json.dumps(layer_cache_types)
        if layer_meta_states is not None:
            file_metadata["layer_meta_states"] = json.dumps(
                [list(s) for s in layer_meta_states]
            )

        sig = _cache_compat_signature(
            model_name=model_name or self._expected_model_name,
            num_layers=len(cache_data),
            block_size=self._expected_block_size
            or self._expected_block_size_tokens
            or token_count,
            layer_cache_types=layer_cache_types,
        )
        file_metadata["cache_signature"] = sig

        # Materialize the storage views together; evaluating the BF16 slices
        # alone still leaves one lazy uint16 conversion per tensor.
        storage_views = None
        if (
            self._hot_cache_only
            and HAS_MLX
            and os.getenv("FUSION_MLX_BATCH_BF16_STORE") == "1"
            and cache_data
            and layer_cache_types == ["KVCache"] * len(cache_data)
            and all(
                isinstance(pair, (tuple, list))
                and len(pair) == 2
                and all(
                    isinstance(x, mx.array) and x.dtype == mx.bfloat16 for x in pair
                )
                for pair in cache_data
            )
        ):
            storage_views = [x.view(mx.uint16) for pair in cache_data for x in pair]
            mx.eval(*storage_views)
            if not getattr(self, "_logged_bf16_batch", False):
                logger.info("Batched BF16 hot storage views: %d", len(storage_views))
                self._logged_bf16_batch = True

        for i, layer_data in enumerate(cache_data):
            if isinstance(layer_data, tuple) and len(layer_data) == 2:
                marker, sub_list = layer_data
                if marker == "__cache_list__" and isinstance(sub_list, list):
                    total_states = 0
                    for j, sub_state in enumerate(sub_list):
                        # Unwrap __nstate__ marker if present
                        if (
                            isinstance(sub_state, tuple)
                            and len(sub_state) >= 3
                            and isinstance(sub_state[0], str)
                            and sub_state[0] == "__nstate__"
                        ):
                            elements = list(sub_state[2])
                            sub_class = sub_state[1]
                        elif isinstance(sub_state, (list, tuple)):
                            elements = list(sub_state)
                            sub_class = None
                        else:
                            elements = [sub_state]
                            sub_class = None
                        for k, item in enumerate(elements):
                            if item is None:
                                # Optional state slot (e.g. unset message
                                # gate state): persist a flag, not a tensor.
                                file_metadata[f"layer_{i}_sub_{j}_state_{k}_none"] = "1"
                                continue
                            if (
                                isinstance(item, (list, tuple))
                                and item
                                and all(
                                    hasattr(t, "shape") and hasattr(t, "dtype")
                                    for t in item
                                )
                            ):
                                # Nested tensor list (e.g. inkling2 conv window
                                # state riding inside a 3-tuple sub-state):
                                # mixed shapes make mx.array(item) raise
                                # "non-uniform length" and killed every async
                                # store, so prefix reuse never engaged (k14z2
                                # rig). Persist elements under explicit
                                # elem_* keys; loader rebuilds the list.
                                file_metadata[
                                    f"layer_{i}_sub_{j}_state_{k}_elem_count"
                                ] = str(len(item))
                                for e, sub_item in enumerate(item):
                                    tensors_raw[
                                        f"layer_{i}_sub_{j}_state_{k}_elem_{e}"
                                    ] = _extract_tensor_bytes(sub_item)
                                continue
                            tensors_raw[f"layer_{i}_sub_{j}_state_{k}"] = (
                                _extract_tensor_bytes(item)
                            )
                        file_metadata[f"layer_{i}_sub_{j}_state_count"] = str(
                            len(elements)
                        )
                        # Always persist the class slot ("" when the extract
                        # path had no class name) — dropping it makes the
                        # loader emit an empty sub_list for 3+-element
                        # sub-states and silently loses the layer.
                        file_metadata[f"layer_{i}_sub_{j}_class"] = sub_class or ""
                        total_states += len(elements)
                    file_metadata[f"layer_{i}_sub_count"] = str(len(sub_list))
                    file_metadata[f"layer_{i}_state_count"] = str(total_states)
                    continue
            # Handle top-level __nstate__ marker (e.g. MiniMaxM3KVCache)
            if (
                isinstance(layer_data, tuple)
                and len(layer_data) >= 3
                and isinstance(layer_data[0], str)
                and layer_data[0] == "__nstate__"
            ):
                elements = list(layer_data[2])
                for k, item in enumerate(elements):
                    _store_nstate_element(
                        item,
                        f"layer_{i}_state_{k}",
                        tensors_raw,
                        file_metadata,
                    )
                file_metadata[f"layer_{i}_state_count"] = str(len(elements))
                file_metadata[f"layer_{i}_nstate_class"] = str(layer_data[1])
                continue
            # TurboQuant v2 quantized KV (prefix_cache TQ emit path): marker
            # tuple of two NamedTuple states. #1236 — previously fell through
            # to the generic tuple path which fed the marker string to
            # mx.array and crashed every store, so TQ caches never reused.
            if (
                isinstance(layer_data, tuple)
                and len(layer_data) == 2
                and layer_data[0] == "__turboquant_v2__"
            ):
                tq_ks, tq_vs = layer_data[1]
                _store_tq_state(tq_ks, f"layer_{i}_state_0", tensors_raw, file_metadata)
                _store_tq_state(tq_vs, f"layer_{i}_state_1", tensors_raw, file_metadata)
                file_metadata[f"layer_{i}_state_count"] = "2"
                file_metadata[f"layer_{i}_tq_v2"] = "1"
                continue
            if isinstance(layer_data, (list, tuple)):
                state_items = list(layer_data)
                for k, item in enumerate(state_items):
                    key = f"layer_{i}_state_{k}"
                    if storage_views is None:
                        tensors_raw[key] = _extract_tensor_bytes(item)
                    else:
                        view = storage_views[2 * i + k]
                        tensors_raw[key] = (
                            bytes(memoryview(view)),
                            "BF16",
                            list(item.shape),
                        )
                file_metadata[f"layer_{i}_state_count"] = str(len(state_items))

        estimated_file_size = sum(len(r) for r, _, _ in tensors_raw.values())
        content_sig = _content_signature(tensors_raw)
        if already and verify_content:
            # Id-derived hash (store_block): a reused block_id can collide, so
            # verify the stored content actually matches before deduping; a
            # mismatch means new content and must overwrite (#1040).
            with self._state_lock:
                cur = self._index.get(block_hash)
                if cur is not None and cur.content_hash == content_sig:
                    self._index.touch(block_hash)
                    self._stats["saves_deduped"] += 1
                    return True
            logger.debug(
                "SSD save content mismatch, overwriting: block %s",
                block_hash.hex()[:16],
            )
        file_path = self._get_file_path(block_hash)
        block_metadata = PagedSSDBlockMetadata(
            block_hash=block_hash,
            file_path=file_path,
            file_size=estimated_file_size,
            token_count=token_count,
            created_at=time.time(),
            last_access=time.time(),
            num_layers=len(cache_data),
            model_name=model_name or self._expected_model_name,
            block_size=self._expected_block_size
            or self._expected_block_size_tokens
            or token_count,
            cache_signature=sig,
            content_hash=content_sig,
            layer_cache_types=layer_cache_types,
            layer_meta_states=layer_meta_states,
            layout_scoped=layout_scoped,
            source_block_hash=source_block_hash,
        )

        hot_entry = {
            "tensors_raw": tensors_raw,
            "file_metadata": file_metadata,
            "num_layers": len(cache_data),
            "layer_cache_types": layer_cache_types,
            "block_metadata": block_metadata,
            "dirty": False,
        }
        if self._hot_cache_only:
            hot_entry["cache_data_ref"] = cache_data
        with self._pending_write_hashes_lock:
            existing_pending = self._pending_writes.get(block_hash)
            if existing_pending is not None:
                pending_metadata = existing_pending.get("block_metadata")
                if (
                    pending_metadata is not None
                    and pending_metadata.content_hash == content_sig
                ):
                    self._stats["saves_deduped"] += 1
                    return True
        self._hot_cache_put(block_hash, hot_entry)

        if self._hot_cache_only:
            with self._state_lock:
                replaced_meta = self._index.blocks.get(block_hash)
                self._index.add(block_metadata)
                self._stats["saves"] += 1
            self._retire_replaced_legacy_file(block_metadata, replaced_meta)
            return True

        with self._pending_write_hashes_lock:
            self._pending_write_hashes.add(block_hash)
            self._pending_writes[block_hash] = hot_entry
        with self._state_lock:
            replaced_meta = self._index.blocks.get(block_hash)
            self._index.add(block_metadata)
            self._stats["saves"] += 1
        self._retire_replaced_legacy_file(block_metadata, replaced_meta)

        if not self._try_queue_write(
            block_hash, tensors_raw, file_metadata, block_metadata
        ):
            logger.debug(
                "SSD write queue full, writing block inline: %s", block_hash.hex()[:16]
            )
            self._stats["ssd_inline_write_fallbacks"] += 1
            self._write_block_inline(
                block_hash, tensors_raw, file_metadata, block_metadata
            )

        self._enforce_size_limit_for_new_block()
        return True

    def _persist_block_file(
        self, block_hash, tensors_raw, file_metadata, block_metadata
    ):
        # Audit 1019 L17: the write-temp-then-rename sequence plus the index
        # size bookkeeping existed in the inline and background paths with
        # slightly different cleanup. One implementation, and the caller
        # keeps its own error policy. Raises on failure.
        file_path = self._get_file_path(block_hash)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = file_path.with_suffix(f".{id(block_metadata):x}.tmp")
        try:
            actual_size = _write_safetensors_no_mx(
                str(temp_path), tensors_raw, file_metadata
            )
            temp_path.replace(file_path)
        except BaseException:
            # P1-09 (#0910 audit): never leave a residual .tmp behind.
            with suppress(FileNotFoundError, OSError):
                temp_path.unlink(missing_ok=True)
            raise
        with self._state_lock:
            old_meta = self._index.get(block_hash)
            if old_meta is not None:
                self._index.update_file_size(block_hash, actual_size)
            else:
                block_metadata.file_size = actual_size
        return True

    def _write_block_inline(
        self, block_hash, tensors_raw, file_metadata, block_metadata
    ):
        try:
            persisted = self._persist_block_file(
                block_hash, tensors_raw, file_metadata, block_metadata
            )
            if persisted:
                self._stats["saves_persisted"] += 1
        except Exception as e:
            logger.error(
                "Inline write failed for block %s: %s", block_hash.hex()[:16], e
            )
            self._stats["errors"] += 1
            with self._state_lock:
                if self._index.blocks.get(block_hash) is block_metadata:
                    self._index.remove(block_hash)
        finally:
            with self._pending_write_hashes_lock:
                pending = self._pending_writes.get(block_hash)
                if (
                    pending is not None
                    and pending.get("block_metadata") is block_metadata
                ):
                    self._pending_write_hashes.discard(block_hash)
                    self._pending_writes.pop(block_hash, None)

    def load_block(self, block_hash: bytes) -> list | None:
        block_hash, meta_obj = self._lookup_block_metadata(block_hash)
        with self._pending_write_hashes_lock:
            pending = self._pending_writes.get(block_hash)
            if pending is not None:
                meta_obj = pending.get("block_metadata") or meta_obj
        if pending is None and not self._hot_cache_only and meta_obj is None:
            self._stats["misses"] += 1
            return None
        if pending is not None:
            # The block is also resident in the hot cache (save_block put it
            # there before enqueuing the SSD write). A load — even one served
            # from the pending-write buffer fast path — is an access and must
            # refresh the hot-cache LRU position, otherwise the block can be
            # evicted as "stale" right after being touched (issue #583, a
            # timing flake where load_block hit pending before the writer
            # thread drained). _hot_cache_get does move_to_end + budget.touch
            # only (no stat counters), and returns None (no-op) if the block
            # was already evicted, so this is safe either way.
            self._hot_cache_get(block_hash)
            self._stats["loads"] += 1
            self._stats["hits"] += 1
            return self._restore_from_pending(pending)

        hot = self._hot_cache_get(block_hash)
        if hot is not None and meta_obj is not None:
            hot_meta = hot.get("block_metadata")
            if hot_meta is not None and hot_meta.block_hash != meta_obj.block_hash:
                hot = None
        if hot is not None:
            self._stats["loads"] += 1
            self._stats["hot_cache_hits"] += 1
            self._stats["hits"] += 1
            return self._restore_from_pending(hot)

        file_path = self._metadata_file_path(meta_obj)
        if file_path is None:
            self._stats["misses"] += 1
            return None
        if not file_path.exists():
            logger.debug(
                "SSD cache miss (file missing): block %s", block_hash.hex()[:16]
            )
            with self._state_lock:
                self._index.remove(block_hash)
            self._stats["misses"] += 1
            return None

        try:
            raw_result = self._load_safetensors_raw(str(file_path))
            if raw_result is not None:
                tensors_raw, file_metadata = raw_result
                loaded = self._reconstruct_from_raw(tensors_raw, file_metadata)
                if loaded is not None:
                    meta_obj = self._index.get(block_hash)
                    hot_entry = {
                        "tensors_raw": tensors_raw,
                        "file_metadata": file_metadata,
                        "num_layers": int(file_metadata.get("num_layers", len(loaded))),
                        "layer_cache_types": None,
                        "block_metadata": meta_obj,
                        "dirty": False,
                        "_estimated_bytes": sum(
                            len(r) for r, _, _ in tensors_raw.values()
                        ),
                    }
                    if "layer_cache_types" in file_metadata:
                        try:
                            hot_entry["layer_cache_types"] = json.loads(
                                file_metadata["layer_cache_types"]
                            )
                        except (json.JSONDecodeError, TypeError):
                            pass
                    self._hot_cache_put(block_hash, hot_entry)
                    self._stats["loads"] += 1
                    self._stats["hot_cache_promotions"] += 1
                    self._stats["hits"] += 1
                    self._index.touch(block_hash)
                    return loaded
                # P2-24 (#0910 audit): raw data loaded but reconstruction
                # failed — file is corrupt. Don't retry with
                # _load_safetensors_file (second full read = IO storm in
                # corruption scenario). Drop the block and recover.
                logger.warning(
                    "SSD block %s reconstruct failed (corrupt), dropping",
                    block_hash.hex()[:16],
                )
                self._recover_from_block_error(block_hash)
                self._stats["errors"] += 1
                self._stats["misses"] += 1
                return None
            # raw_result is None: file missing, header unreadable, or
            # truncated (EF-3). #1031: do NOT fall back to
            # _load_safetensors_file (mx.load) — that is a second full read
            # of the same bad file, the IO storm P2-24 set out to avoid, and
            # on a truncated file mx.load can zero-pad the missing bytes and
            # return a corrupt block that defeats the EF-3 reject. Fail
            # visibly and drop the block (matches the reconstruct-failed and
            # exception branches above); removing the index entry also stops
            # future loads from re-reading the corrupt file.
            logger.warning(
                "SSD block %s raw read failed (missing/corrupt), dropping",
                block_hash.hex()[:16],
            )
            self._recover_from_block_error(block_hash)
            self._stats["errors"] += 1
            self._stats["misses"] += 1
            return None
        except Exception as e:
            logger.warning("Failed to load block from SSD: %s", e)
            self._recover_from_block_error(block_hash)
            self._stats["errors"] += 1
            self._stats["misses"] += 1
            return None

    def load_block_with_metadata(
        self, block_hash: bytes
    ) -> tuple[list | None, dict | None]:
        block_hash, meta_obj = self._lookup_block_metadata(block_hash)
        with self._pending_write_hashes_lock:
            pending = self._pending_writes.get(block_hash)
            if pending is not None:
                meta_obj = pending.get("block_metadata") or meta_obj
        if pending is not None:
            data = self._restore_from_pending(pending)
            meta = self._metadata_from_pending(pending)
            return data, meta

        hot = self._hot_cache_get(block_hash)
        if hot is not None:
            data = self._restore_from_pending(hot)
            meta = self._metadata_from_pending(hot)
            return data, meta

        if meta_obj is None:
            return None, None

        if self._hot_cache_only:
            # Pure-memory mode: hot_cache miss with metadata present means the
            # tensor was evicted by LRU and there is no disk backing. Drop the
            # now-stale metadata so the index does not grow unbounded, and
            # report a miss (avoids crashing in _get_file_path on cache_dir=None).
            with self._state_lock:
                self._index.remove(block_hash)
            self._stats["misses"] += 1
            return None, None

        data = self.load_block(block_hash)
        if data is None:
            return None, None

        metadata_dict = {
            "num_layers": meta_obj.num_layers,
            "token_count": meta_obj.token_count,
            "model_name": meta_obj.model_name,
            "block_size": meta_obj.block_size,
            "cache_signature": meta_obj.cache_signature,
            "layer_cache_types": meta_obj.layer_cache_types,
            "layer_meta_states": meta_obj.layer_meta_states,
        }
        return data, metadata_dict

    def _metadata_from_pending(self, entry: dict) -> dict:
        fm = entry.get("file_metadata", {})
        return {
            "num_layers": int(fm.get("num_layers", 0)),
            "token_count": int(fm.get("token_count", 0)),
            "model_name": fm.get("model_name", ""),
            "block_size": int(fm.get("block_size", 0)),
            "cache_signature": fm.get("cache_signature", ""),
            "layer_cache_types": (
                json.loads(fm["layer_cache_types"])
                if "layer_cache_types" in fm
                else None
            ),
            "layer_meta_states": (
                [tuple(s) for s in json.loads(fm["layer_meta_states"])]
                if "layer_meta_states" in fm
                else None
            ),
        }

    def _normalize_cache_data_ref(self, ref, entry):
        layer_cache_types = entry.get("layer_cache_types") or []
        layers = []
        for i, layer_data in enumerate(ref):
            is_cache_list = (
                i < len(layer_cache_types) and layer_cache_types[i] == "CacheList"
            )
            if is_cache_list and isinstance(layer_data, tuple) and len(layer_data) == 2:
                marker, sub_list = layer_data
                if marker == "__cache_list__" and isinstance(sub_list, list):
                    normalized = []
                    for sub_state in sub_list:
                        if (
                            isinstance(sub_state, tuple)
                            and len(sub_state) >= 3
                            and isinstance(sub_state[0], str)
                            and sub_state[0] == "__nstate__"
                        ):
                            normalized.append(sub_state)
                        elif isinstance(sub_state, (list, tuple)):
                            normalized.append(tuple(sub_state))
                        else:
                            normalized.append(sub_state)
                    layers.append(normalized)
                    continue
            layers.append(layer_data)
        return layers

    def _restore_from_pending(self, entry: dict) -> list | None:
        if not HAS_MLX:
            return None
        ref = entry.get("cache_data_ref")
        if ref is not None:
            return self._normalize_cache_data_ref(ref, entry)
        tensors_raw = entry.get("tensors_raw", {})
        file_metadata = entry.get("file_metadata", {})
        num_layers = entry.get("num_layers", 0)
        layer_cache_types = None
        if "layer_cache_types" in file_metadata:
            try:
                layer_cache_types = json.loads(file_metadata["layer_cache_types"])
            except (json.JSONDecodeError, TypeError):
                pass
        return self._reconstruct_layers(
            tensors_raw, file_metadata, num_layers, layer_cache_types
        )

    def _reconstruct_layers(
        self, tensors_raw, file_metadata, num_layers, layer_cache_types=None
    ):
        if not HAS_MLX:
            return None
        layers = []
        for i in range(num_layers):
            is_cache_list = False
            if layer_cache_types and i < len(layer_cache_types):
                is_cache_list = layer_cache_types[i] == "CacheList"

            if is_cache_list:
                sub_count = int(file_metadata.get(f"layer_{i}_sub_count", 0))
                if sub_count > 0:
                    sub_list = []
                    for j in range(sub_count):
                        sub_state_count = int(
                            file_metadata.get(f"layer_{i}_sub_{j}_state_count", 2)
                        )
                        sub_class = file_metadata.get(f"layer_{i}_sub_{j}_class")
                        items = []
                        for k in range(sub_state_count):
                            if file_metadata.get(f"layer_{i}_sub_{j}_state_{k}_none"):
                                items.append(None)
                                continue
                            elem_count = file_metadata.get(
                                f"layer_{i}_sub_{j}_state_{k}_elem_count"
                            )
                            if elem_count is not None:
                                # Nested tensor list saved under elem_* keys
                                # (paged_ssd_cache save-side nesting for
                                # mixed-shape window states).
                                nested = []
                                for e in range(int(elem_count)):
                                    nraw = tensors_raw.get(
                                        f"layer_{i}_sub_{j}_state_{k}_elem_{e}"
                                    )
                                    if not nraw:
                                        return None
                                    narr = _restore_tensor_from_bytes(*nraw)
                                    if narr is None:
                                        return None
                                    nested.append(narr)
                                items.append(nested)
                                continue
                            raw = tensors_raw.get(f"layer_{i}_sub_{j}_state_{k}")
                            if raw:
                                arr = _restore_tensor_from_bytes(*raw)
                                if arr is not None:
                                    items.append(arr)
                                else:
                                    return None
                        if sub_state_count >= 3:
                            sub_list.append(("__nstate__", sub_class or "", items))
                        elif len(items) == 2:
                            sub_list.append((items[0], items[1]))
                        elif len(items) == 1:
                            sub_list.append((items[0],))
                    layers.append(sub_list)
                else:
                    state_count = int(file_metadata.get(f"layer_{i}_state_count", 2))
                    items = []
                    for k in range(state_count):
                        raw = tensors_raw.get(f"layer_{i}_state_{k}")
                        if raw:
                            arr = _restore_tensor_from_bytes(*raw)
                            if arr is not None:
                                items.append(arr)
                            else:
                                logger.debug(
                                    "SSD reconstruct: layer %d state %d tensor "
                                    "restore failed",
                                    i,
                                    k,
                                )
                                return None
                        else:
                            logger.debug(
                                "SSD reconstruct: layer %d state %d tensor "
                                "missing (cache-list sub-state path)",
                                i,
                                k,
                            )
                            return None
                    if len(items) == 2:
                        layers.append((items[0], items[1]))
            else:
                state_count = int(file_metadata.get(f"layer_{i}_state_count", 2))
                nstate_class = file_metadata.get(f"layer_{i}_nstate_class")

                def _get_tensor_raw(key):
                    raw = tensors_raw.get(key)
                    if not raw:
                        return None
                    return _restore_tensor_from_bytes(*raw)

                # TurboQuant v2 quantized state pair (#1236)
                if file_metadata.get(f"layer_{i}_tq_v2") == "1":
                    ks = _load_tq_state(
                        f"layer_{i}_state_0", file_metadata, _get_tensor_raw
                    )
                    vs = _load_tq_state(
                        f"layer_{i}_state_1", file_metadata, _get_tensor_raw
                    )
                    layers.append(("__turboquant_v2__", (ks, vs)))
                    continue

                items = []
                for k in range(state_count):
                    elem = _load_nstate_element(
                        f"layer_{i}_state_{k}", file_metadata, _get_tensor_raw
                    )
                    if (
                        elem is None
                        and file_metadata.get(f"layer_{i}_state_{k}_kind") != "none"
                    ):
                        logger.debug(
                            "SSD reconstruct: layer %d state %d element load "
                            "failed (kind=%s, nstate_class=%s)",
                            i,
                            k,
                            file_metadata.get(f"layer_{i}_state_{k}_kind"),
                            nstate_class,
                        )
                        return None
                    items.append(elem)
                if nstate_class:
                    layers.append(("__nstate__", nstate_class, items))
                elif len(items) == 2:
                    layers.append((items[0], items[1]))
                elif len(items) == 1:
                    layers.append((items[0],))
        return layers if layers else None

    def _load_safetensors_file(self, path: str) -> list | None:
        if not HAS_MLX:
            return None
        try:
            loaded_arrays, loaded_meta = mx.load(path, return_metadata=True)
            format_ver = loaded_meta.get("fusion_cache_format_version")
            if format_ver is None:
                logger.debug("Rejecting unversioned block: %s", path)
                return None
            if format_ver not in _READABLE_CACHE_FORMAT_VERSIONS:
                logger.debug(
                    "Rejecting block with unsupported format %s: %s",
                    format_ver,
                    path,
                )
                return None
            num_layers = int(loaded_meta.get("num_layers", 0))
            layer_cache_types = None
            if "layer_cache_types" in loaded_meta:
                try:
                    layer_cache_types = json.loads(loaded_meta["layer_cache_types"])
                except (json.JSONDecodeError, TypeError):
                    pass
            return self._reconstruct_layers_from_arrays(
                loaded_arrays, loaded_meta, num_layers, layer_cache_types
            )
        except Exception as e:
            logger.debug("Failed to load safetensors file %s: %s", path, e)
            return None

    def _reconstruct_layers_from_arrays(
        self, arrays, meta, num_layers, layer_cache_types=None
    ):
        layers = []
        for i in range(num_layers):
            is_cache_list = False
            if layer_cache_types and i < len(layer_cache_types):
                is_cache_list = layer_cache_types[i] == "CacheList"

            if is_cache_list:
                sub_count = int(meta.get(f"layer_{i}_sub_count", 0))
                if sub_count > 0:
                    sub_list = []
                    for j in range(sub_count):
                        sub_state_count = int(
                            meta.get(f"layer_{i}_sub_{j}_state_count", 2)
                        )
                        sub_class = meta.get(f"layer_{i}_sub_{j}_class")
                        items = []
                        for k in range(sub_state_count):
                            key = f"layer_{i}_sub_{j}_state_{k}"
                            if key in arrays:
                                items.append(arrays[key])
                        if sub_state_count >= 3:
                            sub_list.append(("__nstate__", sub_class or "", items))
                        elif len(items) == 2:
                            sub_list.append((items[0], items[1]))
                        elif len(items) == 1:
                            sub_list.append((items[0],))
                    layers.append(sub_list)
                else:
                    state_count = int(meta.get(f"layer_{i}_state_count", 2))
                    items = []
                    for k in range(state_count):
                        key = f"layer_{i}_state_{k}"
                        if key in arrays:
                            items.append(arrays[key])
                    if len(items) == 2:
                        layers.append((items[0], items[1]))
            else:
                # TurboQuant v2 quantized state pair (#1236)
                if meta.get(f"layer_{i}_tq_v2") == "1":
                    ks = _load_tq_state(
                        f"layer_{i}_state_0", meta, lambda k2: arrays.get(k2)
                    )
                    vs = _load_tq_state(
                        f"layer_{i}_state_1", meta, lambda k2: arrays.get(k2)
                    )
                    layers.append(("__turboquant_v2__", (ks, vs)))
                    continue
                state_count = int(meta.get(f"layer_{i}_state_count", 2))
                nstate_class = meta.get(f"layer_{i}_nstate_class")
                items = []
                for k in range(state_count):
                    key = f"layer_{i}_state_{k}"
                    elem = _load_nstate_element(key, meta, lambda k2: arrays.get(k2))
                    if elem is None and meta.get(f"{key}_kind") != "none":
                        return None
                    items.append(elem)
                if nstate_class:
                    layers.append(("__nstate__", nstate_class, items))
                elif len(items) == 2:
                    layers.append((items[0], items[1]))
                elif len(items) == 1:
                    layers.append((items[0],))
        return layers if layers else None

    def _load_safetensors_header_only(self, path: str) -> dict | None:
        """Read only the safetensors header metadata, skip tensor data.

        P1-08 (#0910 audit): _scan_disk_index only needs file_metadata
        (block_hash, token_count, etc.) — reading all tensor data into
        memory for a 10GB cache causes a massive startup memory spike.
        """
        try:
            with open(path, "rb") as f:
                header_size = struct.unpack("<Q", f.read(8))[0]
                if header_size < 1 or header_size > 100 * 1024 * 1024:
                    return None
                header_json = f.read(header_size).decode("utf-8")
                header = json.loads(header_json)
                file_metadata = header.pop("__metadata__", {})
                return file_metadata
        except FileNotFoundError:
            logger.debug("SSD safetensors vanished mid-read (evicted?): %s", path)
            return None
        except Exception as e:
            logger.debug("Failed to read header %s: %s", path, e)
            return None

    def _load_safetensors_raw(self, path: str) -> tuple[dict, dict] | None:
        # E-38 (#811): read header AND all tensor data from a single open
        # handle. The old code reopened the file once per tensor; between
        # opens an eviction could unlink the file, so the second open
        # raised FileNotFoundError mid-loop. One handle, one atomic read.
        try:
            with open(path, "rb") as f:
                header_size = struct.unpack("<Q", f.read(8))[0]
                if header_size < 1 or header_size > 100 * 1024 * 1024:
                    return None
                header_json = f.read(header_size).decode("utf-8")
                header = json.loads(header_json)
                file_metadata = header.pop("__metadata__", {})
                tensors_raw = {}
                data_base = 8 + header_size
                for name, info in sorted(header.items()):
                    dtype_str = info["dtype"]
                    shape = info["shape"]
                    data_offsets = info["data_offsets"]
                    data_len = data_offsets[1] - data_offsets[0]
                    f.seek(data_base + data_offsets[0])
                    raw = f.read(data_len)
                    # EF-3 (#0907 audit): a truncated/half-written SSD cold
                    # layer block (crash mid-write) returns fewer bytes than
                    # data_len. Without this check the short buffer is fed
                    # to _restore_tensor_from_bytes and silently produces a
                    # corrupt KV block — recovery loads garbage instead of
                    # failing visibly and dropping the block. Reject short
                    # reads so the caller falls through to block recovery.
                    if len(raw) != data_len:
                        logger.warning(
                            "SSD safetensors %s truncated: tensor %s "
                            "expected %d bytes, got %d — dropping block (EF-3)",
                            path,
                            name,
                            data_len,
                            len(raw),
                        )
                        return None
                    tensors_raw[name] = (raw, dtype_str, shape)
            return tensors_raw, file_metadata
        except FileNotFoundError:
            logger.debug("SSD safetensors vanished mid-read (evicted?): %s", path)
            return None
        except Exception as e:
            logger.debug("Failed to read raw safetensors %s: %s", path, e)
            return None

    def _reconstruct_from_raw(
        self, tensors_raw: dict, file_metadata: dict
    ) -> list | None:
        if not HAS_MLX:
            return None
        arrays = {}
        for name, (raw, dtype_str, shape) in tensors_raw.items():
            arr = _restore_tensor_from_bytes(raw, dtype_str, shape)
            if arr is not None:
                arrays[name] = arr
            else:
                return None
        if not arrays:
            return None
        num_layers = int(file_metadata.get("num_layers", 0))
        if num_layers == 0:
            return None
        layer_cache_types = None
        if "layer_cache_types" in file_metadata:
            try:
                layer_cache_types = json.loads(file_metadata["layer_cache_types"])
            except (json.JSONDecodeError, TypeError):
                pass
        return self._reconstruct_layers_from_arrays(
            arrays, file_metadata, num_layers, layer_cache_types
        )

    def delete_block(self, block_hash: bytes) -> bool:
        block_hash, _ = self._lookup_block_metadata(block_hash)
        with self._state_lock:
            meta = self._index.remove(block_hash)
            if meta is None:
                return False
            if not self._hot_cache_only:
                file_path = self._metadata_file_path(meta)
                try:
                    if file_path.exists():
                        file_path.unlink()
                except OSError as e:
                    logger.debug("Failed to unlink %s: %s", file_path, e)
            self._hot_cache_remove(block_hash)
        with self._pending_write_hashes_lock:
            self._pending_write_hashes.discard(block_hash)
            self._pending_writes.pop(block_hash, None)
        logger.debug("delete_block purged pending buffer for %s", block_hash.hex()[:16])
        return True

    def evict_block(self, block_hash: bytes) -> bool:
        return self.delete_block(block_hash)

    def forget_block(self, block_hash: bytes) -> bool:
        block_hash, _ = self._lookup_block_metadata(block_hash)
        with self._state_lock:
            meta = self._index.remove(block_hash)
            if meta is None:
                return False
            self._incompatible_index.add(meta)
            return True

    def evict(self, key: bytes) -> bool:
        return self.delete_block(key)

    def fetch(self, key: bytes) -> tuple[Any, bool]:
        data = self.load_block(key)
        if data is not None:
            return data, True
        return None, False

    def clear(self) -> int:
        count = 0
        with self._state_lock:
            if self._hot_cache_only:
                count = len(self._index.blocks) + len(self._incompatible_index.blocks)
            else:
                for block_hash, meta in list(self._index.blocks.items()):
                    file_path = self._metadata_file_path(meta)
                    try:
                        if file_path.exists():
                            file_path.unlink()
                            count += 1
                    except OSError as e:
                        logger.debug("Failed to unlink during clear: %s", e)
                for block_hash, meta in list(self._incompatible_index.blocks.items()):
                    file_path = self._metadata_file_path(meta)
                    try:
                        if file_path.exists():
                            file_path.unlink()
                            count += 1
                    except OSError as e:
                        logger.debug(
                            "Failed to unlink incompatible during clear: %s", e
                        )
            self._index = PagedSSDCacheIndex(max_size_bytes=self._max_size)
            self._incompatible_index = PagedSSDCacheIndex(max_size_bytes=self._max_size)
        with self._hot_cache_lock:
            self._hot_cache.clear()
            self._branch_leases.clear()
            self._branch_protected.clear()
            self._hot_cache_total_bytes = 0
        return count

    def clear_hot_cache(self) -> int:
        with self._hot_cache_lock:
            count = len(self._hot_cache)
            self._hot_cache.clear()
            self._branch_leases.clear()
            self._branch_protected.clear()
            self._hot_cache_total_bytes = 0
        if self._hot_cache_budget is not None:
            self._hot_cache_budget.forget_owner(self)
        return count

    def close(self):
        self._shutting_down = True
        if self._cache_dir_key is not None:
            with _ACTIVE_MANAGERS_LOCK:
                remaining = (
                    _ACTIVE_MANAGERS_BY_CACHE_DIR.get(self._cache_dir_key, 1) - 1
                )
                if remaining > 0:
                    _ACTIVE_MANAGERS_BY_CACHE_DIR[self._cache_dir_key] = remaining
                else:
                    _ACTIVE_MANAGERS_BY_CACHE_DIR.pop(self._cache_dir_key, None)
                live_models = _ACTIVE_MANAGER_MODELS_BY_CACHE_DIR.get(
                    self._cache_dir_key
                )
                if live_models is not None:
                    live_models.discard(self._expected_model_name or "")
                    if not live_models:
                        _ACTIVE_MANAGER_MODELS_BY_CACHE_DIR.pop(
                            self._cache_dir_key, None
                        )
            logger.debug(
                "SSD manager deregistered for %s (%d active)",
                self._cache_dir,
                max(remaining, 0),
            )
        if self._hot_cache_budget is not None:
            self._hot_cache_budget.forget_owner(self)
        if self._writer_thread is not None:
            try:
                self._write_queue.put(None, timeout=5.0)
            except queue.Full:
                pass
            if self._writer_thread.is_alive():
                self._writer_thread.join(timeout=10.0)
        # M3: drain any _pending_writes that the writer didn't process
        # (e.g. items queued after the sentinel but before _shutting_down
        # was checked, or items whose inline-write fallback also failed).
        with self._pending_write_hashes_lock:
            leaked = len(self._pending_writes)
            self._pending_writes.clear()
            self._pending_write_hashes.clear()
        if leaked:
            logger.info(
                "PagedSSDCacheManager closed (drained %d pending writes)", leaked
            )
        else:
            logger.info("PagedSSDCacheManager closed")

    def get_stats(self) -> _SSDCacheStats:
        effective = self._get_effective_max_size()
        total = self._tracked_ssd_size()
        num = self._tracked_ssd_count()
        util = total / effective if effective > 0 else 0.0
        return _SSDCacheStats(
            hits=self._stats["hits"],
            misses=self._stats["misses"],
            saves=self._stats["saves"],
            saves_deduped=self._stats["saves_deduped"],
            saves_persisted=self._stats["saves_persisted"],
            loads=self._stats["loads"],
            errors=self._stats["errors"],
            hot_cache_hits=self._stats["hot_cache_hits"],
            hot_cache_promotions=self._stats["hot_cache_promotions"],
            hot_cache_evictions=self._stats["hot_cache_evictions"],
            preload_blocks_loaded=self._stats["preload_blocks_loaded"],
            preload_calls=self._stats["preload_calls"],
            preload_time_ms=self._stats["preload_time_ms"],
            evict_unlink_failures=self._stats["evict_unlink_failures"],
            ssd_write_drops=self._stats["ssd_write_drops"],
            ssd_inline_write_fallbacks=self._stats["ssd_inline_write_fallbacks"],
            configured_max_size_bytes=self._configured_max_size,
            max_size_bytes=effective,
            total_size_bytes=total,
            num_blocks=num,
            utilization=util,
        )

    def get_stats_dict(self) -> dict:
        effective = self._get_effective_max_size()
        total = self._tracked_ssd_size()
        return {
            "cache_dir": str(self._cache_dir),
            "configured_max_size": self._configured_max_size,
            "max_size": effective,
            "total_size": total,
            "num_files": self._tracked_ssd_count(),
            "utilization": total / effective if effective > 0 else 0.0,
        }

    def get_all_metadata(self) -> list[PagedSSDBlockMetadata]:
        with self._state_lock:
            return list(self._index.blocks.values())

    def get_stats_for_model(self, model_name: str) -> _SSDCacheStats:
        normalized_name = model_name.rstrip("/")
        basename = os.path.basename(normalized_name) if normalized_name else ""

        def _matches(candidate: str) -> bool:
            candidate = candidate.rstrip("/")
            if not candidate:
                return False
            if candidate == normalized_name:
                return True
            if basename and os.path.basename(candidate) == basename:
                return True
            return False

        with self._state_lock:
            indexed_entries = [
                meta
                for meta in self._index.blocks.values()
                if _matches(meta.model_name)
            ]
            indexed_size = sum(meta.file_size for meta in indexed_entries)
            indexed_count = len(indexed_entries)

            with self._hot_cache_lock:
                hot_count = 0
                hot_size = 0
                for entry in self._hot_cache.values():
                    blk_meta = entry.get("block_metadata")
                    if blk_meta is None or not _matches(blk_meta.model_name):
                        continue
                    hot_count += 1
                    hot_size += entry.get("_estimated_bytes", 0)

            effective = self._get_effective_max_size()
            util = indexed_size / effective if effective > 0 else 0.0
            return _SSDCacheStats(
                hits=self._stats["hits"],
                misses=self._stats["misses"],
                saves=self._stats["saves"],
                saves_deduped=self._stats["saves_deduped"],
                saves_persisted=self._stats["saves_persisted"],
                loads=self._stats["loads"],
                errors=self._stats["errors"],
                hot_cache_hits=self._stats["hot_cache_hits"],
                hot_cache_promotions=self._stats["hot_cache_promotions"],
                hot_cache_evictions=self._stats["hot_cache_evictions"],
                preload_blocks_loaded=self._stats["preload_blocks_loaded"],
                preload_calls=self._stats["preload_calls"],
                preload_time_ms=self._stats["preload_time_ms"],
                evict_unlink_failures=self._stats["evict_unlink_failures"],
                ssd_write_drops=self._stats["ssd_write_drops"],
                ssd_inline_write_fallbacks=self._stats["ssd_inline_write_fallbacks"],
                configured_max_size_bytes=self._configured_max_size,
                max_size_bytes=effective,
                total_size_bytes=indexed_size,
                num_blocks=indexed_count,
                utilization=util,
            )

    def _effective_hot_cache_max_bytes(self) -> int:
        if self._hot_cache_budget is not None:
            return self._hot_cache_budget.max_bytes
        return self._hot_cache_max_bytes

    def _hot_cache_available_bytes(self) -> int:
        if self._hot_cache_budget is not None:
            return self._hot_cache_budget.remaining_bytes
        # P2-21 (#0910 audit): read _hot_cache_total_bytes under lock
        with self._hot_cache_lock:
            return max(0, self._hot_cache_max_bytes - self._hot_cache_total_bytes)

    def _hot_cache_entry_size(self, entry: dict) -> int:
        return entry.get("_estimated_bytes", 0)

    def _protected_hot_cache_hashes(self, protected_hashes: set[bytes]) -> set[bytes]:
        with self._state_lock:
            protected = self._index._protected_keys(protected_hashes)
            protected.update(self._incompatible_index._protected_keys(protected_hashes))
        protected.update(protected_hashes)
        with self._hot_cache_lock:
            for block_hash, entry in self._hot_cache.items():
                metadata = entry.get("block_metadata")
                if (
                    metadata is not None
                    and metadata.source_block_hash in protected_hashes
                ):
                    protected.add(block_hash)
        return protected

    def shrink_hot_cache_to(
        self,
        target_bytes: int,
        protected_hashes: set[bytes] | None = None,
    ) -> int:
        target_bytes = max(0, int(target_bytes))
        protected_hashes = self._protected_hot_cache_hashes(protected_hashes or set())

        if self._hot_cache_budget is not None:
            return self._hot_cache_budget.shrink_to(
                target_bytes, protected_hashes=protected_hashes
            )

        evicted_entries: list[tuple[bytes, dict, int]] = []
        with self._hot_cache_lock:
            while self._hot_cache_total_bytes > target_bytes and self._hot_cache:
                victim_hash = None
                for block_hash in self._hot_cache:
                    if block_hash not in protected_hashes:
                        victim_hash = block_hash
                        break
                if victim_hash is None:
                    break

                evicted = self._hot_cache.pop(victim_hash)
                size = self._hot_cache_entry_size(evicted)
                self._hot_cache_total_bytes = max(0, self._hot_cache_total_bytes - size)
                evicted_entries.append((victim_hash, evicted, size))
            if evicted_entries and self._branch_protected:
                self._refresh_branch_protection(time.monotonic())

        freed = 0
        for block_hash, evicted, size in evicted_entries:
            freed += size
            self._handle_hot_cache_eviction(block_hash, evicted)

        if freed:
            logger.info("Shrank hot cache by %d bytes", freed)
        return freed

    def sort_lru_by_last_access(self) -> None:
        with self._state_lock:
            self._index.sort_lru()

    def __repr__(self) -> str:
        return f"PagedSSDCacheManager(cache_dir={self._cache_dir}, blocks={self._tracked_ssd_count()})"

    def _hot_cache_get(self, block_hash: bytes) -> dict | None:
        with self._hot_cache_lock:
            entry = self._hot_cache.get(block_hash)
            if entry is not None:
                self._hot_cache.move_to_end(block_hash)
                if self._hot_cache_budget is not None:
                    self._hot_cache_budget.touch(self, block_hash)
            return entry

    def _refresh_branch_protection(self, now: float) -> None:
        while (
            self._branch_leases and next(iter(self._branch_leases.values()))[1] <= now
        ):
            self._branch_leases.popitem(last=False)
        protected = set()
        remaining = self._hot_cache_max_bytes // 2
        for _, _, hashes in reversed(self._branch_leases.values()):
            for key in hashes:
                if key in protected:
                    continue
                entry = self._hot_cache.get(key)
                if entry is None or entry["_estimated_bytes"] > remaining:
                    break
                remaining -= entry["_estimated_bytes"]
                protected.add(key)
        self._branch_protected = protected

    def branch_writer(self, paged, key: tuple, version: int):
        # Reserve before enqueue. A clear, end, rebind or capacity eviction
        # must invalidate even a worker that has not started yet.
        ticket = self.update_branch(key, version, [])
        if ticket is None:
            return None
        hashes = []
        remaining = self._hot_cache_max_bytes // 2
        finished = False

        def observe(table, final=False):
            nonlocal remaining, finished
            if finished:
                return True
            try:
                if not paged.is_current_table(table):
                    finished = True
                    return True
                # Publish once, before a long write can evict its own head.
                for i in range(len(hashes), min(len(table.block_ids), 256)):
                    block = paged.allocated_blocks.get(table.block_ids[i])
                    if (
                        not paged.validate_table_block_claim(table, i, block)
                        or not block.block_hash
                    ):
                        break
                    meta = self.get_block_metadata(block.block_hash)
                    if (
                        not meta
                        or not meta.layer_cache_types
                        or any(t != "KVCache" for t in meta.layer_cache_types)
                    ):
                        break
                    with self._hot_cache_lock:
                        entry = self._hot_cache.get(meta.block_hash)
                        if not entry or entry["_estimated_bytes"] > remaining:
                            break
                        remaining -= entry["_estimated_bytes"]
                    hashes.append(meta.block_hash)
                    # A full KV block cannot fit into the residual allowance.
                    # Publish before the next write competes with older leases.
                    if remaining < entry["_estimated_bytes"]:
                        break
                else:
                    if not final and remaining and len(hashes) < 256:
                        return False
                with self._hot_cache_lock:
                    now = time.monotonic()
                    if self._branch_leases.get(key) is ticket and ticket[1] > now:
                        self._branch_leases[key] = (version, ticket[1], tuple(hashes))
                        self._refresh_branch_protection(now)
                        logger.debug("KV branch stored: blocks=%d", len(hashes))
            except Exception:
                logger.warning(
                    "KV branch update failed; preserving normal cache store",
                    exc_info=True,
                )
            finished = True
            return True

        return observe

    def update_branch(
        self, key: tuple, version: int, hashes: list[bytes]
    ) -> tuple | None:
        if (
            not self._hot_cache_only
            or self._hot_cache_budget is not None
            or os.getenv("FUSION_MLX_BRANCH_RETENTION") == "0"
        ):
            return
        with self._hot_cache_lock:
            now = time.monotonic()
            old = self._branch_leases.get(key)
            if old and old[1] > now and version <= old[0]:
                return
            # Empty updates are short-lived tombstones against delayed writes.
            self._branch_leases[key] = (version, now + 120.0, tuple(hashes[:256]))
            self._branch_leases.move_to_end(key)
            if len(self._branch_leases) > 64:
                self._branch_leases.popitem(last=False)
            self._refresh_branch_protection(now)
            logger.debug(
                "KV branch update: blocks=%d protected=%d",
                len(hashes),
                len(self._branch_protected),
            )
            return self._branch_leases[key]

    def _hot_victim(self) -> bytes:
        oldest = next(iter(self._hot_cache))
        if not self._branch_leases or os.getenv("FUSION_MLX_BRANCH_RETENTION") == "0":
            return oldest
        now = time.monotonic()
        if next(iter(self._branch_leases.values()))[1] <= now:
            self._refresh_branch_protection(now)
        return next(
            (key for key in self._hot_cache if key not in self._branch_protected),
            oldest,
        )

    def _hot_cache_put(self, block_hash: bytes, entry: dict):
        with self._hot_cache_lock:
            old = self._hot_cache.pop(block_hash, None)
            if old is not None:
                est = old.get("_estimated_bytes", 0)
                self._hot_cache_total_bytes = max(0, self._hot_cache_total_bytes - est)
            tensors_raw = entry.get("tensors_raw", {})
            est_bytes = sum(len(r) for r, _, _ in tensors_raw.values())
            entry["_estimated_bytes"] = est_bytes
            self._hot_cache[block_hash] = entry
            self._hot_cache_total_bytes += est_bytes
            if block_hash in self._branch_protected and old and est != est_bytes:
                self._refresh_branch_protection(time.monotonic())

            if self._hot_cache_budget is not None:
                victims = self._hot_cache_budget.put(self, block_hash, est_bytes)
                for victim_owner, victim_hash in victims:
                    evicted = victim_owner._hot_cache_remove(
                        victim_hash, update_budget=False
                    )
                    if evicted is not None:
                        victim_owner._handle_hot_cache_eviction(victim_hash, evicted)
                        victim_owner._stats["hot_cache_evictions"] += 1

            while (
                self._hot_cache_max_bytes > 0
                and self._hot_cache_total_bytes > self._hot_cache_max_bytes
                and len(self._hot_cache) > 1
            ):
                evict_hash = self._hot_victim()
                evict_entry = self._hot_cache.pop(evict_hash)
                self._hot_cache_total_bytes = max(
                    0,
                    self._hot_cache_total_bytes
                    - evict_entry.get("_estimated_bytes", 0),
                )
                self._stats["hot_cache_evictions"] += 1
                now = time.monotonic()
                if now - self._last_hot_evict_log >= 60.0:
                    self._last_hot_evict_log = now
                    logger.info(
                        "hot cache LRU evicted block %s (entry_bytes=%s, "
                        "hot_bytes=%s/%s, entries=%s); hot_cache_only mode: "
                        "evicted data is not recoverable, prompts larger "
                        "than the hot cache cap lose prefix reuse",
                        (
                            evict_hash.hex()[:16]
                            if isinstance(evict_hash, bytes)
                            else evict_hash
                        ),
                        evict_entry.get("_estimated_bytes", 0),
                        self._hot_cache_total_bytes,
                        self._hot_cache_max_bytes,
                        len(self._hot_cache),
                    )
                if self._hot_cache_budget is not None:
                    self._hot_cache_budget.forget(self, evict_hash)

    def _hot_cache_remove(
        self, block_hash: bytes, update_budget: bool = True
    ) -> dict | None:
        with self._hot_cache_lock:
            entry = self._hot_cache.pop(block_hash, None)
            if block_hash in self._branch_protected:
                self._refresh_branch_protection(time.monotonic())
            if entry is not None:
                self._hot_cache_total_bytes = max(
                    0, self._hot_cache_total_bytes - entry.get("_estimated_bytes", 0)
                )
        if update_budget and entry is not None and self._hot_cache_budget is not None:
            self._hot_cache_budget.forget(self, block_hash)
        return entry

    def _handle_hot_cache_eviction(self, block_hash: bytes, entry: dict):
        self._stats["hot_cache_evictions"] = (
            self._stats.get("hot_cache_evictions", 0) + 1
        )
        logger.debug(
            "hot cache evicted block_hash=%s (total evictions=%s)",
            block_hash.hex()[:16] if isinstance(block_hash, bytes) else block_hash,
            self._stats["hot_cache_evictions"],
        )

    def _try_queue_write(
        self, block_hash, tensors_raw, file_metadata, block_metadata
    ) -> bool:
        # Audit 1019 L17: three copies of the queue.put(timeout=1.0) call with
        # three different Full policies. One put, callers own the policy.
        try:
            self._write_queue.put(
                (block_hash, tensors_raw, file_metadata, block_metadata),
                timeout=1.0,
            )
            return True
        except queue.Full:
            return False

    def _enqueue_ssd_write(
        self, block_hash, tensors_raw, file_metadata, block_metadata
    ):
        if not self._try_queue_write(
            block_hash, tensors_raw, file_metadata, block_metadata
        ):
            logger.debug(
                "SSD write queue full on enqueue, dropping: %s", block_hash.hex()[:16]
            )
            self._stats["ssd_write_drops"] += 1

    def _background_writer(self):
        last_orphan_sweep = 0.0
        while True:
            try:
                item = self._write_queue.get(timeout=1.0)
            except queue.Empty:
                # #1029: opportunistically sweep orphaned .safetensors files
                # (from failed eviction unlinks) while the queue is idle, so
                # _tracked_ssd_size() stays honest and the orphaned space is
                # reclaimed. Only runs when there is no pending write, so it
                # never delays a save; the interval bounds how often the (slow)
                # disk scan happens.
                now = time.time()
                if now - last_orphan_sweep >= _ORPHAN_SWEEP_INTERVAL_S:
                    last_orphan_sweep = now
                    self._sweep_orphaned_files()
                if self._shutting_down:
                    break
                continue
            if item is None:
                break
            block_hash = None
            try:
                # #1390: unpack inside the guarded block. A malformed item
                # used to raise here, outside any handler, and kill the
                # writer thread — every later SSD write was then queued and
                # never persisted.
                block_hash, tensors_raw, file_metadata, block_metadata = item
                persisted = self._persist_block_file(
                    block_hash, tensors_raw, file_metadata, block_metadata
                )
                if persisted:
                    self._stats["saves_persisted"] += 1
            except Exception as e:
                # Audit 1019 L17: one failure policy for the writer thread.
                # ENOSPC is an operational condition (warn + drop), anything
                # else is a bug (error). _persist_block_file already removed
                # the residual .tmp before re-raising.
                if block_hash is None:
                    logger.error(
                        "SSD write queue item is malformed, dropping: item_type=%s",
                        type(item).__name__,
                    )
                elif isinstance(e, OSError) and e.errno == errno.ENOSPC:
                    logger.warning(
                        "SSD cache disk full, dropping block write: %s",
                        block_hash.hex()[:16],
                    )
                else:
                    logger.error(
                        "Background write failed for block %s: %s",
                        block_hash.hex()[:16],
                        e,
                    )
                if block_hash is not None:
                    with self._state_lock:
                        if self._index.blocks.get(block_hash) is block_metadata:
                            self._index.remove(block_hash)
                self._stats["errors"] += 1
            finally:
                if block_hash is not None:
                    with self._pending_write_hashes_lock:
                        pending = self._pending_writes.get(block_hash)
                        if (
                            pending is not None
                            and pending.get("block_metadata") is block_metadata
                        ):
                            self._pending_write_hashes.discard(block_hash)
                            self._pending_writes.pop(block_hash, None)
                self._write_queue.task_done()

    def _scan_disk_index(self):
        target_index = self._index
        target_incompatible_index = self._incompatible_index
        scanned = 0
        skipped_incompatible = 0
        for hex_dir in sorted("0123456789abcdef"):
            dir_path = self._cache_dir / hex_dir
            if not dir_path.is_dir():
                continue
            for f in sorted(dir_path.glob("*.safetensors"), reverse=True):
                if not f.is_file():
                    continue
                scanned += 1
                try:
                    file_metadata = self._load_safetensors_header_only(str(f))
                    if file_metadata is None:
                        continue
                    fmt_ver = file_metadata.get("fusion_cache_format_version")
                    if fmt_ver is None:
                        self._add_to_incompatible_index(
                            f, file_metadata, target_incompatible_index
                        )
                        skipped_incompatible += 1
                        continue
                    block_hash_hex = file_metadata.get("block_hash", "")
                    if not block_hash_hex:
                        continue
                    try:
                        block_hash = bytes.fromhex(block_hash_hex)
                    except ValueError:
                        continue
                    try:
                        st = f.stat()
                        scan_file_size = st.st_size
                        scan_last_access = max(
                            st.st_mtime,
                            float(file_metadata.get("last_access", 0)),
                        )
                    except OSError:
                        scan_file_size = 0
                        scan_last_access = float(
                            file_metadata.get("last_access", time.time())
                        )
                    meta = PagedSSDBlockMetadata(
                        block_hash=block_hash,
                        file_path=f,
                        file_size=scan_file_size,
                        token_count=int(file_metadata.get("token_count", 0)),
                        created_at=float(file_metadata.get("created_at", 0)),
                        last_access=scan_last_access,
                        num_layers=int(file_metadata.get("num_layers", 0)),
                        model_name=file_metadata.get("model_name", ""),
                        block_size=int(file_metadata.get("block_size", 0)),
                        cache_signature=file_metadata.get("cache_signature", ""),
                        layer_cache_types=(
                            json.loads(file_metadata["layer_cache_types"])
                            if "layer_cache_types" in file_metadata
                            else None
                        ),
                        layer_meta_states=(
                            [
                                tuple(s)
                                for s in json.loads(file_metadata["layer_meta_states"])
                            ]
                            if "layer_meta_states" in file_metadata
                            else None
                        ),
                        layout_scoped=file_metadata.get("layout_scoped") == "1",
                        source_block_hash=bytes.fromhex(
                            file_metadata.get("source_block_hash", block_hash_hex)
                        ),
                    )
                    if not self._is_compatible_block(meta) and not (
                        meta.layout_scoped
                        and self._is_other_layout_variant(
                            meta, self._expected_layer_cache_types
                        )
                    ):
                        self._add_to_incompatible_index(
                            f, file_metadata, target_incompatible_index
                        )
                        skipped_incompatible += 1
                        continue
                    existing = target_index.blocks.get(meta.block_hash)
                    if existing is None:
                        target_index.add(meta)
                        continue
                    if existing.layout_scoped == meta.layout_scoped:
                        continue
                    if existing.layout_scoped:
                        self._retire_replaced_legacy_file(existing, meta)
                    else:
                        target_index.add(meta)
                        self._retire_replaced_legacy_file(meta, existing)
                except Exception as e:
                    logger.debug("Failed to scan SSD cache file %s: %s", f, e)

        self._enforce_incompatible_at_startup(target_index, target_incompatible_index)

        logger.info(
            "SSD cache scan complete: %d compatible, skipped_incompatible=%d blocks",
            target_index.count,
            skipped_incompatible,
        )

        # P3 (#811): verify_and_repair_index was never auto-called, so
        # orphan .tmp files from a crashed write and stale index entries
        # whose backing file was deleted out-of-band accumulated across
        # restarts. Run it once now (disk mode only — _scan_disk_index is
        # not reached in hot_cache_only mode) so each boot starts clean.
        try:
            repair = self.verify_and_repair_index(target_index)
            if repair["orphaned_files_removed"] or repair["stale_entries_evicted"]:
                logger.info(
                    "SSD cache startup repair: removed %d orphan files, evicted %d stale entries",
                    repair["orphaned_files_removed"],
                    repair["stale_entries_evicted"],
                )
        except Exception:
            logger.debug(
                "SSD cache startup verify_and_repair_index failed", exc_info=True
            )

    def _add_to_incompatible_index(
        self, file_path: Path, file_metadata: dict, target_index=None
    ):
        block_hash_hex = file_metadata.get("block_hash", "")
        if not block_hash_hex:
            return
        try:
            block_hash = bytes.fromhex(block_hash_hex)
        except ValueError:
            return
        try:
            st = file_path.stat()
            file_size = st.st_size
            last_access = max(
                st.st_mtime,
                float(file_metadata.get("last_access", 0)),
            )
        except OSError:
            file_size = 0
            last_access = float(file_metadata.get("last_access", time.time()))
        meta = PagedSSDBlockMetadata(
            block_hash=block_hash,
            file_path=file_path,
            file_size=file_size,
            token_count=int(file_metadata.get("token_count", 0)),
            created_at=float(file_metadata.get("created_at", 0)),
            last_access=last_access,
            num_layers=int(file_metadata.get("num_layers", 0)),
            model_name=file_metadata.get("model_name", ""),
            layer_cache_types=(
                json.loads(file_metadata["layer_cache_types"])
                if "layer_cache_types" in file_metadata
                else None
            ),
            layout_scoped=file_metadata.get("layout_scoped") == "1",
            source_block_hash=bytes.fromhex(
                file_metadata.get("source_block_hash", block_hash_hex)
            ),
        )
        (target_index or self._incompatible_index).add(meta)

    def _enforce_incompatible_at_startup(
        self, target_index=None, target_incompatible=None
    ):
        if target_index is None:
            target_index = self._index
        if target_incompatible is None:
            target_incompatible = self._incompatible_index
        effective = self._get_effective_max_size()
        while (
            target_index.total_size + target_incompatible.total_size > effective
            and target_incompatible.count > 0
        ):
            victim = self._pick_reclaimable_incompatible(target_incompatible)
            if victim is None:
                logger.info(
                    "SSD startup reclaim stopped: %d incompatible blocks all "
                    "belong to another live model sharing this cache_dir "
                    "(expected=%s)",
                    target_incompatible.count,
                    (self._expected_model_name or "<unset>")[:12],
                )
                break
            file_path = self._metadata_file_path(victim)
            try:
                # #681: _get_file_path returns None in pure-memory mode.
                if file_path is not None and file_path.exists():
                    file_path.unlink()
            except OSError as e:
                # #1029: index entry removed below, so a failed unlink orphans
                # the file; the orphan sweep reclaims it. Warn + count.
                logger.warning("SSD startup unlink failed: %s: %s", file_path, e)
                self._stats["evict_unlink_failures"] += 1
            target_incompatible.remove(victim.block_hash)

    def _reclaimable_incompatible(
        self, count: int, target_index=None
    ) -> list[PagedSSDBlockMetadata]:
        # Several models share one cache_dir. A block stamped with the
        # fingerprint of a model that still has a live manager here is that
        # model's warm prefix cache — deleting it forces its next request into
        # a full cold prefill. Model-switch reclaim (no live manager for the
        # stamp) stays allowed, otherwise a switched-away model's disk usage
        # would be pinned forever.
        live_foreign = self._live_foreign_models()
        entries = (target_index or self._incompatible_index).get_lru_entries(
            max(1, count)
        )
        return [
            meta
            for meta in entries
            if not meta.model_name or meta.model_name not in live_foreign
        ]

    def _live_foreign_models(self) -> set[str]:
        key = self._cache_dir_key
        if key is None:
            return set()
        with _ACTIVE_MANAGERS_LOCK:
            live = set(_ACTIVE_MANAGER_MODELS_BY_CACHE_DIR.get(key, ()))
        live.discard(self._expected_model_name or "")
        return live

    def _pick_reclaimable_incompatible(
        self, target_index=None
    ) -> PagedSSDBlockMetadata | None:
        index = target_index or self._incompatible_index
        victims = self._reclaimable_incompatible(max(1, index.count), index)
        return victims[0] if victims else None

    def _is_compatible_block(self, meta: PagedSSDBlockMetadata) -> bool:
        if not self._expected_model_name:
            return True
        if (
            self._expected_num_layers > 0
            and meta.num_layers != self._expected_num_layers
        ):
            return False
        if (
            self._expected_model_name
            and meta.model_name
            and meta.model_name != self._expected_model_name
        ):
            return False
        expected_block_size = (
            self._expected_block_size or self._expected_block_size_tokens
        )
        if (
            expected_block_size > 0
            and meta.block_size > 0
            and meta.block_size != expected_block_size
        ):
            return False
        if (
            self._expected_layer_cache_types
            and meta.layer_cache_types is not None
            and not meta.layout_scoped
        ):
            # Recompute BOTH sides under the current canonicalization
            # instead of comparing the stored signature verbatim: blocks
            # saved before a canonicalization change (e.g. P1-4 TQ
            # collapse) carry stale raw-name signatures and would be
            # wrongly rejected forever. model/layer/block-size checks
            # above still guard genuine configuration drift.
            expected_sig = _cache_compat_signature(
                model_name=self._expected_model_name,
                num_layers=self._expected_num_layers or meta.num_layers,
                block_size=expected_block_size or meta.block_size,
                layer_cache_types=self._expected_layer_cache_types,
            )
            meta_sig = _cache_compat_signature(
                model_name=meta.model_name or self._expected_model_name,
                num_layers=meta.num_layers,
                block_size=meta.block_size or expected_block_size,
                layer_cache_types=meta.layer_cache_types,
            )
            return meta_sig == expected_sig
        return True

    def _get_effective_max_size(self) -> int:
        if self._cache_dir is None:
            return self._max_size
        now = time.time()
        if (
            self._disk_usage_cache_value is not None
            and (now - self._disk_usage_cache_time) < 30.0
        ):
            cached = self._disk_usage_cache_value
        else:
            try:
                usage = shutil.disk_usage(self._cache_dir)
                disk_available = self._tracked_ssd_size() + usage.free
                disk_limit = int(disk_available * 0.99)
                cached = min(self._max_size, disk_limit)
            except OSError as e:
                logger.warning("Failed to check disk usage: %s", e)
                cached = self._max_size
            self._disk_usage_cache_value = cached
            self._disk_usage_cache_time = now
        return cached

    def _enforce_size_limit_for_new_block(self):
        effective = self._get_effective_max_size()
        if effective < self._configured_max_size * 0.10:
            logger.warning(
                "SSD cache disk pressure: disk nearly full, effective max %d < 10%% of configured %d",
                effective,
                self._configured_max_size,
            )
        # E-37 (#811): gather victim file paths under the lock, unlink
        # AFTER release — holding _state_lock across unlink stalls every
        # SSD op on a slow disk. Index entries are removed under the lock
        # so they can't be re-selected; the file unlink is best-effort.
        victims: list[Path] = []
        with self._state_lock:
            if self._tracked_ssd_size() <= effective:
                return
            unlinks_done = 0
            while self._tracked_ssd_size() > effective:
                if self._incompatible_index.count > 0:
                    victim = self._pick_reclaimable_incompatible()
                    if victim is not None:
                        victims.append(self._metadata_file_path(victim))
                        self._incompatible_index.remove(victim.block_hash)
                        continue
                if self._index.count == 0:
                    break
                if unlinks_done >= _MAX_INLINE_UNLINKS_PER_SAVE:
                    break
                lru = self._index.get_lru_entries(1)
                if not lru:
                    break
                victim = lru[0]
                victims.append(self._metadata_file_path(victim))
                self._index.remove(victim.block_hash)
                unlinks_done += 1

        for file_path in victims:
            try:
                # #681: _get_file_path returns None in pure-memory mode.
                if file_path is not None and file_path.exists():
                    file_path.unlink()
            except OSError as e:
                # #1029: index entry already removed above — failed unlink
                # orphans the file. Warn (not debug) + count; the orphan
                # sweep reclaims it.
                logger.warning("SSD inline unlink failed: %s: %s", file_path, e)
                self._stats["evict_unlink_failures"] += 1

    def enforce_size_limit(self) -> int:
        effective = self._get_effective_max_size()
        freed = 0
        # E-37 (#811) + #1030: batch the victim collection and release
        # _state_lock between batches. The old single with-block held the lock
        # across the whole eviction loop — one O(n log n) get_lru_entries(1)
        # sort per victim, uncapped — so a large over-limit cache stalled every
        # SSD op. Now each batch evicts at most _MAX_INLINE_UNLINKS_PER_SAVE
        # victims (incompatible first, then compatible — aligning with the
        # per-save cap in _enforce_size_limit_for_new_block), releases the
        # lock, unlinks the batch, and re-checks the limit. Full enforcement
        # is preserved; only the lock hold time is bounded. The iteration cap
        # guards against a livelock if concurrent saves keep the cache over
        # the limit between batches.
        iterations = 0
        while True:
            if iterations >= _MAX_ENFORCE_SIZE_LIMIT_ITERATIONS:
                logger.warning(
                    "SSD enforce_size_limit hit iteration cap %d; cache may "
                    "still be over limit under sustained pressure",
                    _MAX_ENFORCE_SIZE_LIMIT_ITERATIONS,
                )
                break
            iterations += 1
            victims: list[Path] = []
            batch_freed = 0
            unlinks_done = 0
            with self._state_lock:
                # Prefer incompatible (other-model) blocks — safe to drop
                # before the current model's blocks.
                if (
                    self._tracked_ssd_size() > effective
                    and self._incompatible_index.count > 0
                ):
                    for victim in self._reclaimable_incompatible(
                        _MAX_INLINE_UNLINKS_PER_SAVE
                    ):
                        if (
                            self._tracked_ssd_size() <= effective
                            or unlinks_done >= _MAX_INLINE_UNLINKS_PER_SAVE
                        ):
                            break
                        batch_freed += victim.file_size
                        victims.append(self._metadata_file_path(victim))
                        self._incompatible_index.remove(victim.block_hash)
                        unlinks_done += 1
                # Then compatible (current-model) blocks if still over.
                if (
                    self._tracked_ssd_size() > effective
                    and unlinks_done < _MAX_INLINE_UNLINKS_PER_SAVE
                    and self._index.count > 0
                ):
                    remaining = _MAX_INLINE_UNLINKS_PER_SAVE - unlinks_done
                    for victim in self._index.get_lru_entries(remaining):
                        if (
                            self._tracked_ssd_size() <= effective
                            or unlinks_done >= _MAX_INLINE_UNLINKS_PER_SAVE
                        ):
                            break
                        batch_freed += victim.file_size
                        victims.append(self._metadata_file_path(victim))
                        self._index.remove(victim.block_hash)
                        unlinks_done += 1
            if not victims:
                break
            for file_path in victims:
                try:
                    # #681: _get_file_path returns None in pure-memory mode.
                    if file_path is not None and file_path.exists():
                        file_path.unlink()
                except OSError as e:
                    # #1029: the index entry was already removed, so a failed
                    # unlink orphans the file — _tracked_ssd_size() no longer
                    # counts it. Warn + count; the background writer's periodic
                    # orphan sweep reclaims it.
                    logger.warning("SSD enforce unlink failed: %s: %s", file_path, e)
                    self._stats["evict_unlink_failures"] += 1
            freed += batch_freed
            if self._tracked_ssd_size() <= effective:
                break
        return freed

    def preload_matched_blocks(self, block_hashes: list[bytes]) -> int:
        if not block_hashes or self._hot_cache_max_bytes == 0:
            return 0
        cold_hashes = []
        for bh in block_hashes:
            resolved_hash, meta = self._lookup_block_metadata(bh)
            if meta is None:
                continue
            if self._hot_cache_get(resolved_hash) is not None:
                continue
            cold_hashes.append(resolved_hash)
        if len(cold_hashes) < 4:
            return 0
        # P2-21: read under lock
        with self._hot_cache_lock:
            remaining = self._hot_cache_max_bytes - self._hot_cache_total_bytes
        if remaining <= 0:
            return 0
        loaded = 0
        t0 = time.time()
        for bh in cold_hashes:
            meta = self._index.get(bh)
            if meta is None:
                continue
            # P2-21: read under lock
            with self._hot_cache_lock:
                current_total = self._hot_cache_total_bytes
            if current_total + meta.file_size > self._hot_cache_max_bytes:
                break
            if self._hot_cache_budget is not None:
                if self._hot_cache_budget.remaining_bytes < meta.file_size:
                    break
            file_path = self._metadata_file_path(meta)
            if file_path is None or not file_path.exists():
                continue
            result = self._load_safetensors_raw(str(file_path))
            if result is None:
                continue
            tensors_raw, file_metadata = result
            entry = {
                "tensors_raw": tensors_raw,
                "file_metadata": file_metadata,
                "num_layers": int(file_metadata.get("num_layers", 0)),
                "layer_cache_types": (
                    json.loads(file_metadata["layer_cache_types"])
                    if "layer_cache_types" in file_metadata
                    else None
                ),
                "block_metadata": meta,
                "dirty": False,
            }
            self._hot_cache_put(bh, entry)
            self._stats["hot_cache_promotions"] += 1
            loaded += 1
        elapsed_ms = (time.time() - t0) * 1000
        self._stats["preload_blocks_loaded"] += loaded
        self._stats["preload_calls"] += 1
        self._stats["preload_time_ms"] += elapsed_ms
        return loaded

    def adopt_layer_signature_if_unset(
        self, layer_cache_types: list[str] | None
    ) -> bool:
        if not layer_cache_types:
            return False
        if self._expected_layer_cache_types is not None:
            return False
        self._expected_layer_cache_types = list(layer_cache_types)
        self._signature_sweep_completed = False
        return True

    def invalidate_stale_layer_signature(self) -> int:
        if not self._expected_layer_cache_types:
            return 0
        if not self._expected_model_name:
            return 0
        if self._signature_sweep_completed:
            return 0
        dropped = 0
        with self._state_lock:
            for block_hash in list(self._index.blocks.keys()):
                meta = self._index.get(block_hash)
                if meta is None:
                    continue
                if not meta.model_name or meta.model_name != self._expected_model_name:
                    continue
                if meta.layer_cache_types is None:
                    continue
                if not self._signatures_match(
                    meta.layer_cache_types, self._expected_layer_cache_types
                ):
                    if meta.layout_scoped:
                        continue
                    self._index.remove(block_hash)
                    dropped += 1
        self._signature_sweep_completed = True
        return dropped

    def set_expected_layer_signature(self, layer_cache_types: list[str] | None) -> bool:
        if not layer_cache_types:
            return False
        current_canon = (
            _canonicalize_layer_cache_types(self._expected_layer_cache_types)
            if self._expected_layer_cache_types
            else None
        )
        new_canon = _canonicalize_layer_cache_types(layer_cache_types)
        is_canonical_match = current_canon == new_canon
        self._expected_layer_cache_types = list(layer_cache_types)
        if is_canonical_match:
            return False
        self._signature_sweep_completed = False
        return True

    def _retire_replaced_legacy_file(self, new_meta, replaced_meta) -> None:
        if (
            replaced_meta is None
            or replaced_meta.layout_scoped
            or not new_meta.layout_scoped
            or replaced_meta.file_path is None
            or replaced_meta.file_path == new_meta.file_path
        ):
            return
        self._incompatible_index.add(replaced_meta)
        logger.warning(
            "SSD cache has both scoped and legacy representations for one "
            "derived key; keeping legacy file for safe reclamation: %s",
            replaced_meta.file_path,
        )

    def _signatures_match(self, a: list[str], b: list[str]) -> bool:
        return _canonicalize_layer_cache_types(a) == _canonicalize_layer_cache_types(b)

    def _recover_from_block_error(self, block_hash: bytes):
        with self._state_lock:
            meta = self._index.get(block_hash)
        file_path = (
            self._metadata_file_path(meta)
            if meta is not None
            else self._get_file_path(block_hash)
        )
        if file_path is None:
            with self._state_lock:
                self._index.remove(block_hash)
            return
        temp_path = file_path.with_suffix(".tmp")
        identity_temp_path = None
        if meta is not None:
            identity_temp_path = file_path.with_suffix(f".{id(meta):x}.tmp")
        try:
            if file_path.exists():
                file_path.unlink()
            if temp_path.exists():
                temp_path.unlink()
            if identity_temp_path is not None and identity_temp_path.exists():
                identity_temp_path.unlink()
        except OSError as e:
            logger.debug("Failed to clean up block files: %s", e)
        with self._state_lock:
            self._index.remove(block_hash)

    def store_block(
        self, block_id: int, layers: list[Any], metadata: dict | None = None
    ) -> bool:
        if not layers:
            return False
        block_hash = str(block_id).encode().ljust(20, b"_")[:20]
        # #1040: block_id-derived hash is not content-derived, so a reused
        # block_id holding different data would be wrongly deduped. Verify the
        # content before trusting an existing entry.
        return self.save_block(
            block_hash=block_hash, cache_data=layers, token_count=0, verify_content=True
        )

    def _sweep_orphaned_files(self) -> int:
        """#1029: remove .safetensors files that have no index entry.

        A failed eviction unlink (index entry removed, file unlink raised
        OSError) orphans the file, which _tracked_ssd_size() no longer counts
        — so real disk usage silently exceeds the tracked size and the cache
        stops evicting, letting the disk fill up. This sweep reclaims those
        orphans. It runs periodically from the background writer (off the hot
        path), not just at startup.

        Safety: only touches our own shard layout (0-f dirs, hex blob names —
        #1037); only files older than _ORPHAN_SWEEP_MIN_AGE_S (a file
        mid-write or just re-saved has a fresh mtime from the rename, so it is
        never mistaken for an orphan); and only files with no index entry in
        either _index or _incompatible_index.
        """
        if self._cache_dir is None:
            return 0
        if self._cache_dir_key is not None:
            # #1299: another manager shares this cache_dir; our index cannot
            # distinguish its live blocks from orphans.
            with _ACTIVE_MANAGERS_LOCK:
                active = _ACTIVE_MANAGERS_BY_CACHE_DIR.get(self._cache_dir_key, 1)
            if active > 1:
                logger.debug(
                    "SSD orphan sweep skipped: shared cache_dir %s", self._cache_dir
                )
                return 0
        indexed: set[Path] = set()
        with self._state_lock:
            for index in (self._index, self._incompatible_index):
                for metadata in index.blocks.values():
                    if metadata.file_path:
                        indexed.add(metadata.file_path)
        candidates: list[Path] = []
        for shard in _HEX_SHARD_DIRS:
            shard_dir = self._cache_dir / shard
            if not shard_dir.is_dir():
                continue
            for f in shard_dir.glob("*.safetensors"):
                if not f.is_file() or not _is_hex_blob_name(f.stem):
                    continue
                if f in indexed:
                    continue
                # Orphan candidate (no index entry in the snapshot). Only sweep
                # files that have been on disk a while, so a file mid-write or
                # just re-saved (fresh mtime) is never deleted.
                try:
                    if time.time() - f.stat().st_mtime < _ORPHAN_SWEEP_MIN_AGE_S:
                        continue
                except OSError:
                    continue
                candidates.append(f)
        # Re-check actual index paths before unlink to close the race with a
        # concurrent layout rescan or save (single pass, no per-file rescan).
        with self._state_lock:
            current_paths = {
                metadata.file_path
                for index in (self._index, self._incompatible_index)
                for metadata in index.blocks.values()
                if metadata.file_path
            }
        to_remove = [f for f in candidates if f not in current_paths]
        removed = 0
        for f in to_remove:
            try:
                f.unlink()
                removed += 1
            except OSError as e:
                logger.debug("SSD orphan sweep unlink failed: %s: %s", f, e)
        if removed:
            logger.warning("SSD orphan sweep removed %d orphaned file(s)", removed)
        return removed

    def verify_and_repair_index(self, target_index=None) -> dict[str, int]:
        report = {"orphaned_files_removed": 0, "stale_entries_evicted": 0}
        if target_index is None:
            target_index = self._index
        if self._cache_dir is None:
            return report
        for f in self._cache_dir.rglob("*.tmp"):
            if not f.is_file():
                continue
            # #1037: the default cache dir is a shared global path; only
            # remove our own tmp files (in a 0-f shard dir with a hex stem),
            # never foreign files another process left there.
            if f.parent.name not in _HEX_SHARD_DIRS:
                continue
            if not _is_hex_blob_name(f.name.removesuffix(".tmp").split(".", 1)[0]):
                continue
            # Age gate (same rule as _sweep_orphaned_files): a fresh .tmp
            # belongs to an in-flight background write of another active
            # manager sharing this cache_dir (#1037/#1299). Startup repair of
            # a new manager must not unlink it — that raced the writer's
            # temp_path.replace() into ENOENT and dropped a live block
            # (observed: block 17dd4716f518b61a, 2026-10-26). Only
            # crashed-write orphans older than the sweep age are removed.
            try:
                if time.time() - f.stat().st_mtime < _ORPHAN_SWEEP_MIN_AGE_S:
                    continue
            except OSError:
                continue
            try:
                f.unlink()
                report["orphaned_files_removed"] += 1
            except OSError:
                pass
        with self._state_lock:
            for block_hash in list(target_index.blocks.keys()):
                meta = target_index.get(block_hash)
                if meta and meta.file_path and not meta.file_path.exists():
                    target_index.remove(block_hash)
                    report["stale_entries_evicted"] += 1
        return report
