# SPDX-License-Identifier: Apache-2.0
"""#2096: KV demand-aware admission gate.

The existing admission controls react to signals that engage late: the
phys-memory pause (``_admission_paused``) fires only after the process
crosses its soft threshold, and the per-request KV-headroom guard bounds
one request's ``max_tokens`` against current headroom without accounting
for the aggregate demand of already-open sessions. Under a burst of
arrivals, aggregate KV demand grows superlinearly (every open session
keeps accumulating while new ones prefill), the paged pool exhausts,
prefix blocks get evicted, and the forced re-prefills add transient KV
and residency — a positive feedback loop that outlives the burst.

This gate trips earlier, on demand: it projects each open session's
worst-case KV footprint (current tokens + remaining generation bound)
against the paged pool's token capacity and defers NEW admissions while
the projection sits at or above a high watermark. A lower watermark with
a latch provides hysteresis so admission does not oscillate around the
threshold. The gate only delays new admissions — in-flight requests keep
generating, and the idle seed rule (admit one when nothing is in flight)
stays with the scheduler loop, not here.

Fail-open: without a usable pool the gate defers nothing.
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

ENV_DISABLE = "FUSION_MLX_KV_DEMAND_ADMISSION"
ENV_HIGH = "FUSION_MLX_KV_DEMAND_HIGH"
ENV_LOW = "FUSION_MLX_KV_DEMAND_LOW"

DEFAULT_HIGH_WATERMARK = 0.9
DEFAULT_LOW_WATERMARK = 0.75


class KVDemandGate:
    def __init__(
        self,
        pool=None,
        high_watermark: float | None = None,
        low_watermark: float | None = None,
    ):
        self._pool = pool
        self._lock = threading.Lock()
        self._latched = False
        self._high = self._resolve_fraction(ENV_HIGH, DEFAULT_HIGH_WATERMARK)
        self._low = self._resolve_fraction(ENV_LOW, DEFAULT_LOW_WATERMARK)
        if high_watermark is not None:
            self._high = float(high_watermark)
        if low_watermark is not None:
            self._low = float(low_watermark)
        self._enabled = self._resolve_enabled()

    @staticmethod
    def _resolve_fraction(env_name: str, default: float) -> float:
        raw = os.environ.get(env_name, "").strip()
        if raw:
            try:
                return max(0.05, min(1.0, float(raw)))
            except ValueError:
                logger.warning(
                    "invalid %s=%r; using default %.2f", env_name, raw, default
                )
        return default

    @staticmethod
    def _resolve_enabled() -> bool:
        raw = os.environ.get(ENV_DISABLE, "").strip().lower()
        return raw not in ("off", "0", "false")

    def _pool_capacity_tokens(self) -> int:
        if self._pool is None:
            return 0
        max_blocks = getattr(self._pool, "max_blocks", 0) or 0
        block_size = getattr(self._pool, "block_size", 0) or 0
        return int(max_blocks) * int(block_size)

    def projected_demand_tokens(self, open_sessions) -> int:
        # Worst case per session: current KV tokens plus the remaining
        # generation bound (max_tokens - generated, never negative).
        total = 0
        for req in open_sessions:
            current = int(getattr(req, "num_prompt_tokens", 0) or 0) + int(
                getattr(req, "num_output_tokens", 0) or 0
            )
            remaining = int(getattr(req, "max_tokens", 0) or 0) - int(
                getattr(req, "num_output_tokens", 0) or 0
            )
            total += current + max(0, remaining)
        return total

    def should_defer(self, open_sessions, new_prompt_tokens: int) -> bool:
        if not self._enabled:
            return False
        capacity = self._pool_capacity_tokens()
        if capacity <= 0:
            return False
        demand = self.projected_demand_tokens(open_sessions) + max(
            0, int(new_prompt_tokens)
        )
        high_line = capacity * self._high
        low_line = capacity * self._low
        with self._lock:
            if self._latched:
                if demand < low_line:
                    self._latched = False
                    logger.info(
                        "kv demand gate released: demand=%d < low line=%d "
                        "(capacity=%d)",
                        demand,
                        low_line,
                        capacity,
                    )
            elif demand >= high_line:
                self._latched = True
                self._record(deferred=True)
                logger.warning(
                    "kv demand gate engaged: demand=%d >= high line=%d "
                    "(capacity=%d); deferring new admissions",
                    demand,
                    high_line,
                    capacity,
                )
            else:
                self._record(deferred=False)
            return self._latched

    def _record(self, deferred: bool) -> None:
        try:
            from ..server_metrics import get_server_metrics

            get_server_metrics().record_admission(
                "kv_demand", admitted=not deferred, deferred=deferred
            )
        except Exception:
            logger.debug("kv demand gate metric record failed", exc_info=True)

    def snapshot(self) -> dict:
        with self._lock:
            latched = self._latched
        return {
            "enabled": self._enabled,
            "latched": latched,
            "high_watermark": self._high,
            "low_watermark": self._low,
            "pool_capacity_tokens": self._pool_capacity_tokens(),
        }
