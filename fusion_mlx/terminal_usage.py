# SPDX-License-Identifier: Apache-2.0
# #1985: bounded terminal usage reconciliation for downstream disconnects.
import logging
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TerminalUsageRecord:
    request_id: str
    engine_instance_id: str
    state: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_prompt_tokens: int | None
    reasoning_tokens: int | None
    usage_completeness: str
    started_at: float
    terminal_at: float
    terminal_monotonic: float
    usage_sequence: int
    usage_source: str
    incomplete_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "engine_request_id": self.request_id,
            "engine_instance_id": self.engine_instance_id,
            "state": self.state,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "usage_completeness": self.usage_completeness,
            "started_at": self.started_at,
            "terminal_at": self.terminal_at,
            "usage_sequence": self.usage_sequence,
            "usage_source": self.usage_source,
            "incomplete_reason": self.incomplete_reason,
        }
        if self.prompt_tokens is not None and self.completion_tokens is not None:
            result["total_tokens"] = self.prompt_tokens + self.completion_tokens
        else:
            result["total_tokens"] = None
        return result


class TerminalUsageRegistry:
    def __init__(self, max_entries: int = 4096, ttl_s: float = 300.0, scheduler=None):
        self._lock = threading.Lock()
        self._records: OrderedDict[str, TerminalUsageRecord] = OrderedDict()
        self._started: dict[str, float] = {}
        self._expired: OrderedDict[str, float] = OrderedDict()
        self._instance_id = uuid.uuid4().hex
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._scheduler = scheduler
        self.evictions_total = 0

    def start(self, request_id: str) -> None:
        with self._lock:
            self._sweep(time.monotonic())
            self._started.setdefault(request_id, time.time())
            self._expired.pop(request_id, None)

    def finalize(
        self,
        request_id: str,
        *,
        state: str,
        output=None,
        incomplete_reason: str | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._sweep(now)
            previous = self._records.get(request_id)
            if previous is not None and previous.usage_completeness == "exact":
                return previous.to_dict()
            prompt = self._count(getattr(output, "prompt_tokens", None))
            completion = self._count(getattr(output, "completion_tokens", None))
            cached = self._count(getattr(output, "cached_tokens", None))
            reasoning = self._count(getattr(output, "reasoning_tokens", None))
            request = getattr(self._scheduler, "requests", {}).get(request_id)
            if request is not None:
                prompt = self._count(getattr(request, "num_prompt_tokens", prompt))
                completion = self._count(
                    getattr(request, "num_output_tokens", completion)
                )
                cached = self._count(getattr(request, "cached_tokens", cached))
            known = prompt is not None or completion is not None
            completeness = "partial" if known else "unknown"
            if state in ("completed", "length_stopped"):
                completeness = "exact"
            sequence = (previous.usage_sequence + 1) if previous is not None else 1
            if previous is not None:
                prompt = prompt if prompt is not None else previous.prompt_tokens
                completion = (
                    completion if completion is not None else previous.completion_tokens
                )
                cached = cached if cached is not None else previous.cached_prompt_tokens
                reasoning = (
                    reasoning if reasoning is not None else previous.reasoning_tokens
                )
            if cached is not None and prompt is not None:
                cached = min(cached, prompt)
            if reasoning is not None and completion is not None:
                reasoning = min(reasoning, completion)
            record = TerminalUsageRecord(
                request_id=request_id,
                engine_instance_id=self._instance_id,
                state=state,
                finish_reason=getattr(output, "finish_reason", None),
                prompt_tokens=prompt,
                completion_tokens=completion,
                cached_prompt_tokens=cached,
                reasoning_tokens=reasoning,
                usage_completeness=completeness,
                started_at=self._started.get(request_id, time.time()),
                terminal_at=time.time(),
                terminal_monotonic=now,
                usage_sequence=sequence,
                usage_source="scheduler_request_counts",
                incomplete_reason=incomplete_reason,
            )
            self._records[request_id] = record
            self._records.move_to_end(request_id)
            self._expired.pop(request_id, None)
            self._trim_locked(now)
            logger.info(
                "terminal usage: request=%s state=%s completeness=%s sequence=%d",
                request_id,
                state,
                completeness,
                sequence,
            )
            return record.to_dict()

    def mark_disconnected(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._sweep(time.monotonic())
            record = self._records.get(request_id)
            if record is None or record.state != "cancelled":
                return None
            record.state = "disconnected"
            record.incomplete_reason = "downstream_disconnect_abort"
            record.usage_sequence += 1
            logger.info(
                "terminal usage: request=%s state=disconnected sequence=%d",
                request_id,
                record.usage_sequence,
            )
            return record.to_dict()

    def lookup(self, request_id: str, after_sequence: int = 0) -> dict[str, Any]:
        with self._lock:
            self._sweep(time.monotonic())
            record = self._records.get(request_id)
            if record is not None:
                if record.usage_sequence <= after_sequence:
                    return {"status": "unchanged", "record": record.to_dict()}
                return {"status": "terminal", "record": record.to_dict()}
            if request_id in self._started:
                return {"status": "pending", "engine_instance_id": self._instance_id}
            expired = self._expired.get(request_id)
            if expired is not None:
                return {
                    "status": "expired",
                    "reason": "terminal usage retention expired",
                    "expired_at": expired,
                }
            return {
                "status": "not_found",
                "reason": "unknown request or prior engine instance",
            }

    def _trim_locked(self, now: float) -> None:
        while len(self._records) > self.max_entries:
            key, _ = self._records.popitem(last=False)
            self._expired[key] = time.time()
            self._expired.move_to_end(key)
            self.evictions_total += 1

    def _sweep(self, now: float) -> None:
        stale = [
            key
            for key, record in self._records.items()
            if now - record.terminal_monotonic >= self.ttl_s
        ]
        for key in stale:
            self._records.pop(key, None)
            self._started.pop(key, None)
            self._expired[key] = time.time()
            self.evictions_total += 1
        while len(self._expired) > self.max_entries:
            self._expired.popitem(last=False)

    @staticmethod
    def _count(value) -> int | None:
        if value is None:
            return None
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return None
