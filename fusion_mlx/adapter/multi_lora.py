"""Hot multi-LoRA registry (digest res_2026-12-14 item 10, BV-RSI).

A registry of hot-mountable LoRA adapters: each entry carries the adapter
path, the base model it targets, the canary traffic share, and the
lifecycle state (registered -> active -> retired). The engine pool
consults the registry to decide which adapter to mount for a request;
the canary gate writes the share after each nightly round.

Pure stdlib; the registry is a dict with persistence to jsonl."""

import asyncio
import json
import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)


def _default_registry_path() -> str:
    return os.path.expanduser("~/.fusion-mlx/adapters/registry.jsonl")


class LazyDefaultRegistry:
    def __init__(self):
        self._registry = None
        self._path = None

    def _get(self) -> "MultiLoRARegistry":
        path = _default_registry_path()
        if self._registry is None or self._path != path:
            self._registry = MultiLoRARegistry(path)
            self._path = path
        return self._registry

    def __getattr__(self, name):
        return getattr(self._get(), name)


DEFAULT_REGISTRY = LazyDefaultRegistry()


class AdapterState:
    REGISTERED = "registered"
    ACTIVE = "active"
    RETIRED = "retired"


class LoRAEntry:
    def __init__(
        self,
        adapter_id: str,
        adapter_path: str,
        base_model: str,
        traffic_share: float = 0.0,
        state: str = AdapterState.REGISTERED,
    ):
        self.adapter_id = adapter_id
        self.adapter_path = adapter_path
        self.base_model = base_model
        self.traffic_share = traffic_share
        self.state = state
        self.registered_at = time.time()
        self.activated_at: float | None = None
        self.retired_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "adapter_path": self.adapter_path,
            "base_model": self.base_model,
            "traffic_share": self.traffic_share,
            "state": self.state,
            "registered_at": self.registered_at,
            "activated_at": self.activated_at,
            "retired_at": self.retired_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LoRAEntry":
        e = cls(
            adapter_id=d["adapter_id"],
            adapter_path=d["adapter_path"],
            base_model=d["base_model"],
            traffic_share=d["traffic_share"],
            state=d["state"],
        )
        e.registered_at = d.get("registered_at", e.registered_at)
        e.activated_at = d.get("activated_at")
        e.retired_at = d.get("retired_at")
        return e


class MultiLoRARegistry:
    """Hot-mount registry for LoRA adapters. State machine: registered ->
    active (on first canary assignment) -> retired (on rollback)."""

    def __init__(self, path: str | None = None):
        self._path = path
        self._entries: dict[str, LoRAEntry] = {}
        self._lifecycle_lock = asyncio.Lock()
        if path:
            try:
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        e = LoRAEntry.from_dict(json.loads(line))
                        self._entries[e.adapter_id] = e
            except FileNotFoundError:
                logger.info("multi-lora-registry: no existing registry at %s", path)
        self._migrate_legacy_adapters()

    def _migrate_legacy_adapters(self) -> None:
        from pathlib import Path

        from ..training import service as training_service

        root = Path(training_service.ADAPTER_BASE_DIR)
        if not root.is_dir():
            return
        migrated = False
        for weights in sorted(root.glob("**/adapters.safetensors")):
            adapter_dir = weights.parent
            relative = adapter_dir.relative_to(root)
            if len(relative.parts) < 2:
                continue
            adapter_id = adapter_dir.name
            base_model = relative.parent.as_posix()
            if adapter_id in self._entries:
                existing = self._entries[adapter_id]
                if existing.base_model != base_model or existing.adapter_path != str(
                    adapter_dir
                ):
                    logger.error(
                        "multi-lora-registry: conflicting legacy adapter %s: %s / %s versus %s / %s",
                        adapter_id,
                        existing.base_model,
                        existing.adapter_path,
                        base_model,
                        adapter_dir,
                    )
                    continue
                continue
            entry = LoRAEntry(adapter_id, str(adapter_dir), base_model)
            self._entries[adapter_id] = entry
            migrated = True
            logger.info(
                "multi-lora-registry: migrated legacy adapter %s for %s",
                adapter_id,
                base_model,
            )
        if migrated:
            self._persist()

    def snapshot(self, adapter_id: str) -> dict[str, Any]:
        entry = self._entries.get(adapter_id)
        return {"entry": entry.to_dict() if entry is not None else None}

    def restore(self, snapshot: dict[str, Any]) -> None:
        payload = snapshot.get("entry")
        if payload is None:
            return
        self._entries[payload["adapter_id"]] = LoRAEntry.from_dict(payload)
        self._persist()

    async def remove_live(self, pool: Any, adapter_id: str) -> None:
        async with self._lifecycle_lock:
            entry = self._entries.pop(adapter_id, None)
            if entry is None:
                return
            try:
                await pool.unload_engine_async(self._engine_key(entry))
            finally:
                self._persist()
            logger.info("multi-lora-registry: removed %s", adapter_id)

    async def remount(self, pool: Any, snapshot: dict[str, Any]) -> LoRAEntry:
        payload = snapshot.get("entry")
        if payload is None:
            raise ValueError("cannot remount absent adapter")
        entry = LoRAEntry.from_dict(payload)
        await pool.get_engine(entry.base_model, adapter_path=entry.adapter_path)
        self._entries[entry.adapter_id] = entry
        self._persist()
        logger.info("multi-lora-registry: restored mounted %s", entry.adapter_id)
        return entry

    async def reconcile(
        self, pool: Any, strict: bool = False, remount: bool = True
    ) -> None:
        if pool is None:
            raise RuntimeError("Engine pool not initialized")
        async with self._lifecycle_lock:
            for entry in self._entries.values():
                if entry.state == AdapterState.RETIRED:
                    continue
                if pool.get_entry(entry.base_model) is None:
                    if strict:
                        raise ValueError(f"base model not loaded: {entry.base_model}")
                    logger.warning(
                        "multi-lora-registry: skipped %s; base model not loaded: %s",
                        entry.adapter_id,
                        entry.base_model,
                    )
                    continue
                if pool.get_entry(self._engine_key(entry)) is None:
                    if not remount:
                        # #2081: boot-path callers pass remount=False — a
                        # persisted adapter for a large base (e.g. a 27B
                        # VLM) otherwise gets pulled into memory during
                        # server startup and jetsam-kills the boot on a
                        # memory-pressured host. Register state only;
                        # the engine loads on first request.
                        logger.info(
                            "multi-lora-registry: deferred %s; engine loads "
                            "on first request (boot remount skipped)",
                            entry.adapter_id,
                        )
                        continue
                    await pool.get_engine(
                        entry.base_model, adapter_path=entry.adapter_path
                    )
                    logger.info(
                        "multi-lora-registry: remounted persisted %s", entry.adapter_id
                    )

    def register(
        self, adapter_id: str, adapter_path: str, base_model: str
    ) -> LoRAEntry:
        if adapter_id in self._entries:
            raise ValueError(f"adapter {adapter_id} already registered")
        e = LoRAEntry(adapter_id, adapter_path, base_model)
        self._entries[adapter_id] = e
        self._persist()
        logger.info("multi-lora-registry: registered %s", adapter_id)
        return e

    def activate(self, adapter_id: str, traffic_share: float) -> None:
        if not 0.0 <= traffic_share <= 1.0:
            raise ValueError("traffic_share must be between 0 and 1")
        e = self._entries[adapter_id]
        e.state = AdapterState.ACTIVE
        e.traffic_share = traffic_share
        e.activated_at = time.time()
        self._persist()
        logger.info(
            "multi-lora-registry: activated %s (share=%.3f)", adapter_id, traffic_share
        )

    def retire(self, adapter_id: str) -> None:
        e = self._entries[adapter_id]
        e.state = AdapterState.RETIRED
        e.retired_at = time.time()
        self._persist()
        logger.info("multi-lora-registry: retired %s", adapter_id)

    def get(self, adapter_id: str) -> LoRAEntry | None:
        return self._entries.get(adapter_id)

    def list_adapters(self) -> list[LoRAEntry]:
        return list(self._entries.values())

    def resolve(
        self, base_model: str, adapter_id: str | None = None
    ) -> LoRAEntry | None:
        candidates = self.active_for_model(base_model)
        if adapter_id:
            entry = self.get(adapter_id)
            if entry is None or entry not in candidates:
                raise ValueError(
                    f"active adapter {adapter_id} not found for {base_model}"
                )
            return entry
        selected = [entry for entry in candidates if entry.traffic_share > 0]
        if len(selected) > 1:
            raise ValueError(f"ambiguous adapter selection for {base_model}")
        if selected:
            return selected[0]
        return None

    async def mount(
        self,
        pool: Any,
        adapter_id: str,
        adapter_path: str,
        base_model: str,
    ) -> LoRAEntry:
        async with self._lifecycle_lock:
            if pool is None:
                raise RuntimeError("Engine pool not initialized")
            real_path = os.path.realpath(os.path.expanduser(adapter_path or ""))
            if not os.path.isdir(real_path) or not os.path.isfile(
                os.path.join(real_path, "adapters.safetensors")
            ):
                raise ValueError(f"adapter path or weights missing: {adapter_path}")
            if pool.get_entry(base_model) is None:
                raise ValueError(f"base model not loaded: {base_model}")
            existing = self._entries.get(adapter_id)
            if existing is not None:
                if (
                    existing.state == AdapterState.RETIRED
                    or existing.base_model != base_model
                    or existing.adapter_path != real_path
                ):
                    raise ValueError(f"adapter {adapter_id} already registered")
                # #2162: _migrate_legacy_adapters pre-registers on-disk
                # adapters at registry init; re-mounting the identical
                # (base_model, adapter_path) is an idempotent no-op that
                # still ensures the engine — raising here made POST
                # .../serve return 404 for every legacy-migrated adapter.
                # A RETIRED entry still needs explicit re-registration.
                await pool.get_engine(base_model, adapter_path=real_path)
                logger.info("multi-lora-registry: mount idempotent for %s", adapter_id)
                return existing
            entry = LoRAEntry(adapter_id, real_path, base_model)
            self._entries[adapter_id] = entry
            try:
                await pool.get_engine(base_model, adapter_path=real_path)
                self._persist()
            except Exception:
                self._entries.pop(adapter_id, None)
                derived_key = f"{base_model}::lora::{real_path}"
                try:
                    await pool.unload_engine_async(derived_key)
                except Exception:
                    logger.exception(
                        "multi-lora-registry: mount rollback failed for %s", adapter_id
                    )
                raise
            logger.info("multi-lora-registry: mounted %s", adapter_id)
            return entry

    async def activate_live(
        self, pool: Any, adapter_id: str, traffic_share: float
    ) -> LoRAEntry:
        async with self._lifecycle_lock:
            entry = self._entries[adapter_id]
            if pool.get_entry(self._engine_key(entry)) is None:
                raise RuntimeError(f"mounted engine missing for {adapter_id}")
            previous = (entry.state, entry.traffic_share, entry.activated_at)
            try:
                self.activate(adapter_id, traffic_share)
            except Exception:
                entry.state, entry.traffic_share, entry.activated_at = previous
                self._persist()
                raise
            return entry

    async def retire_live(self, pool: Any, adapter_id: str) -> LoRAEntry:
        async with self._lifecycle_lock:
            entry = self._entries[adapter_id]
            previous = (entry.state, entry.retired_at)
            try:
                await pool.unload_engine_async(self._engine_key(entry))
                self.retire(adapter_id)
            except Exception:
                entry.state, entry.retired_at = previous
                self._persist()
                raise
            return entry

    @staticmethod
    def _engine_key(entry: LoRAEntry) -> str:
        return f"{entry.base_model}::lora::{entry.adapter_path}"

    def active_for_model(self, base_model: str) -> list[LoRAEntry]:
        return [
            e
            for e in self._entries.values()
            if e.base_model == base_model and e.state == AdapterState.ACTIVE
        ]

    def _persist(self) -> None:
        if not self._path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self._path)), exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as fh:
            for e in self._entries.values():
                fh.write(json.dumps(e.to_dict(), sort_keys=True) + "\n")
