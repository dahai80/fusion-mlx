"""Hot multi-LoRA registry (digest res_2026-12-14 item 10, BV-RSI).

A registry of hot-mountable LoRA adapters: each entry carries the adapter
path, the base model it targets, the canary traffic share, and the
lifecycle state (registered -> active -> retired). The engine pool
consults the registry to decide which adapter to mount for a request;
the canary gate writes the share after each nightly round.

Pure stdlib; the registry is a dict with persistence to jsonl."""

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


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

    def active_for_model(self, base_model: str) -> list[LoRAEntry]:
        return [
            e
            for e in self._entries.values()
            if e.base_model == base_model and e.state == AdapterState.ACTIVE
        ]

    def _persist(self) -> None:
        if not self._path:
            return
        with open(self._path, "w", encoding="utf-8") as fh:
            for e in self._entries.values():
                fh.write(json.dumps(e.to_dict(), sort_keys=True) + "\n")
