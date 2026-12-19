# SPDX-License-Identifier: Apache-2.0
# #1982: bounded resident LoRA-delta cache with non-blocking prefetch.
import asyncio
import hashlib
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx

from fusion_mlx.pool.execution_identity import ExecutionIdentityMismatch

logger = logging.getLogger(__name__)

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class LoRAAdapter:
    adapter_id: str
    path: str
    weights: dict
    memory_bytes: int
    last_used: int = 0
    # #2018: SHA-256 of the exact adapters.safetensors bytes loaded into
    # resident weights. lets callers pin execution to observed content.
    adapter_sha256: str = ""


@dataclass
class _ResidentState:
    adapters: OrderedDict = field(default_factory=OrderedDict)
    tasks: dict = field(default_factory=dict)
    tick: int = 0


class AdapterPool:
    def __init__(
        self,
        base_model_path: str | None = None,
        max_resident_adapters: int = 4,
        memory_budget_mb: int = 8192,
    ):
        self.base_model_path = base_model_path
        self.max_resident_adapters = max(1, int(max_resident_adapters))
        self.memory_budget_bytes = max(0, int(memory_budget_mb)) * 1024**2
        self._states: dict[str, _ResidentState] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._default_lock = asyncio.Lock()

    def _lock(self, base_model_id: str) -> asyncio.Lock:
        return self._locks.setdefault(base_model_id, self._default_lock)

    def _state(self, base_model_id: str) -> _ResidentState:
        return self._states.setdefault(base_model_id, _ResidentState())

    @property
    def resident_count(self) -> int:
        return sum(len(state.adapters) for state in self._states.values())

    @property
    def memory_usage_mb(self) -> float:
        return (
            sum(
                adapter.memory_bytes
                for state in self._states.values()
                for adapter in state.adapters.values()
            )
            / 1024**2
        )

    def get(
        self,
        base_model_id: str,
        adapter_path: str,
        expected_adapter_sha256: str | None = None,
    ) -> LoRAAdapter | None:
        state = self._states.get(base_model_id)
        if state is None:
            return None
        adapter = state.adapters.get(adapter_path)
        if adapter is not None:
            if expected_adapter_sha256 is not None:
                self._validate_expected_digest(expected_adapter_sha256)
                current = self._hash_weights_file(adapter_path)
                if current and current != expected_adapter_sha256:
                    raise ExecutionIdentityMismatch(
                        field="adapter_sha256",
                        reason=(
                            "adapter bytes changed at the cached path "
                            f"{adapter_path}; current digest {current} does "
                            f"not match expected {expected_adapter_sha256}"
                        ),
                    )
                if adapter.adapter_sha256 != current:
                    raise ExecutionIdentityMismatch(
                        field="adapter_sha256",
                        reason=(
                            "resident weights were loaded from bytes that no "
                            f"longer match the file at {adapter_path}"
                        ),
                    )
            state.tick += 1
            adapter.last_used = state.tick
            state.adapters.move_to_end(adapter_path)
        return adapter

    async def get_adapter(
        self,
        base_model_id: str,
        adapter_path: str,
        expected_adapter_sha256: str | None = None,
    ) -> LoRAAdapter:
        if expected_adapter_sha256 is not None:
            self._validate_expected_digest(expected_adapter_sha256)
        adapter = self.get(
            base_model_id,
            adapter_path,
            expected_adapter_sha256=expected_adapter_sha256,
        )
        if adapter is not None:
            return adapter
        async with self._lock(base_model_id):
            adapter = self.get(
                base_model_id,
                adapter_path,
                expected_adapter_sha256=expected_adapter_sha256,
            )
            if adapter is not None:
                return adapter
            adapter = self._load(base_model_id, adapter_path)
            if (
                expected_adapter_sha256 is not None
                and adapter.adapter_sha256 != expected_adapter_sha256
            ):
                raise ExecutionIdentityMismatch(
                    field="adapter_sha256",
                    reason=(
                        f"adapter at {adapter_path} hashes to "
                        f"{adapter.adapter_sha256}, expected "
                        f"{expected_adapter_sha256}"
                    ),
                )
            self._insert(base_model_id, adapter)
            return adapter

    def prefetch(self, base_model_id: str, adapter_path: str) -> asyncio.Task:
        state = self._state(base_model_id)
        if self.get(base_model_id, adapter_path) is not None:
            return state.tasks.setdefault(
                adapter_path, asyncio.create_task(asyncio.sleep(0))
            )
        task = state.tasks.get(adapter_path)
        if task is None or task.done():
            task = asyncio.create_task(self._prefetch_one(base_model_id, adapter_path))
            state.tasks[adapter_path] = task
            task.add_done_callback(
                lambda _t, p=adapter_path, b=base_model_id: self._done(b, p)
            )
        return task

    async def _prefetch_one(self, base_model_id: str, adapter_path: str) -> None:
        try:
            adapter = await asyncio.to_thread(self._load, base_model_id, adapter_path)
            async with self._lock(base_model_id):
                if self.get(base_model_id, adapter_path) is None:
                    self._insert(base_model_id, adapter)
                logger.info(
                    "adapter prefetch ready: base=%s adapter=%s bytes=%d",
                    base_model_id,
                    adapter_path,
                    adapter.memory_bytes,
                )
        except Exception:
            logger.exception("adapter prefetch failed: %s", adapter_path)
            raise

    def _done(self, base_model_id: str, adapter_path: str) -> None:
        state = self._states.get(base_model_id)
        if state is not None:
            state.tasks.pop(adapter_path, None)

    async def evict(self, base_model_id: str, adapter_path: str) -> bool:
        async with self._lock(base_model_id):
            state = self._state(base_model_id)
            return state.adapters.pop(adapter_path, None) is not None

    async def close(self) -> None:
        for state in self._states.values():
            for task in state.tasks.values():
                task.cancel()
            if state.tasks:
                await asyncio.gather(*state.tasks.values(), return_exceptions=True)
        self._states.clear()

    def _insert(self, base_model_id: str, adapter: LoRAAdapter) -> None:
        state = self._state(base_model_id)
        state.tick += 1
        adapter.last_used = state.tick
        state.adapters[adapter.adapter_id] = adapter
        evicted = []
        while (
            len(state.adapters) > self.max_resident_adapters
            or self.memory_usage_mb * 1024**2 > self.memory_budget_bytes
        ) and len(state.adapters) > 1:
            key, victim = state.adapters.popitem(last=False)
            evicted.append(key)
        if evicted:
            logger.info("adapter LRU evicted: base=%s paths=%s", base_model_id, evicted)

    def _validate_expected_digest(self, expected_adapter_sha256: str) -> None:
        if not _DIGEST_RE.match(expected_adapter_sha256):
            raise ExecutionIdentityMismatch(
                field="adapter_sha256",
                reason=(
                    "expected_adapter_sha256 must be 64 lowercase hex "
                    "characters"
                ),
            )

    def _hash_weights_file(self, adapter_path: str) -> str:
        weights_file = Path(adapter_path) / "adapters.safetensors"
        if not weights_file.is_file():
            logger.warning(
                "adapter digest skipped: no weights file at %s", weights_file
            )
            return ""
        digest = hashlib.sha256()
        with weights_file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _load(self, base_model_id: str, adapter_path: str) -> LoRAAdapter:
        path = str(Path(adapter_path).resolve())
        if not (Path(path) / "adapter_config.json").is_file():
            raise FileNotFoundError(f"missing adapter_config.json: {path}")
        weights_file = Path(path) / "adapters.safetensors"
        weights = mx.load(str(weights_file))
        mx.eval(*weights.values())
        size = sum(value.nbytes for value in weights.values())
        digest = self._hash_weights_file(path)
        logger.info(
            "adapter delta loaded: path=%s bytes=%d sha256=%s",
            path,
            size,
            digest,
        )
        return LoRAAdapter(path, path, weights, size, adapter_sha256=digest)


__all__ = ["AdapterPool", "LoRAAdapter"]
