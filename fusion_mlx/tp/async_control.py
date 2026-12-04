# SPDX-License-Identifier: Apache-2.0
"""Async step control: GPU slot table, dynamic watchdog, heartbeat.

M2 contract (plan v4 §六):
- slot_next_token[max_slots]: persistent GPU int32 table indexed by
  slot_id. The scheduler writes sampled tokens by slot (never by batch
  position), so batch reordering/insertion can never cross-wire tokens.
- Watchdog: independent OS daemon thread watching a monotonic heartbeat
  timestamp. When a rank dies (SIGKILL) the survivors block inside C++
  Metal/RDMA waits where Python exceptions never fire — the watchdog
  thread is the only code still running, so it must fast-fail with
  os._exit(1) and let the outer supervisor restart the process.
- Timeout is dynamic: long prefill chunks and SSD swap-ins legitimately
  take longer, so a static threshold would kill healthy steps
  (timeout = base + k1 * sum(chunk_lens) + k2 * n_ssd_swap_in).
"""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)


def dynamic_step_timeout(
    base_s: float,
    chunk_lens,
    n_ssd_swap_in: int,
    k1: float = 0.002,
    k2: float = 0.5,
) -> float:
    # k1: per prefill token budget (rough 2ms/token covers a 32B 4-bit
    # chunk at well below expected throughput); k2: per SSD swap-in.
    if base_s <= 0:
        raise ValueError(f"base_s must be positive, got {base_s}")
    if k1 < 0 or k2 < 0:
        raise ValueError("k1/k2 must be non-negative")
    return base_s + k1 * sum(chunk_lens) + k2 * n_ssd_swap_in


class SlotTokenTable:
    # Persistent GPU table slot_id -> last sampled token. All ops are GPU
    # ops; NOTHING here may call .item()/mx.eval() (async pipeline rule).
    def __init__(self, max_slots: int):
        if max_slots <= 0:
            raise ValueError(f"max_slots must be positive, got {max_slots}")
        import mlx.core as mx

        self.max_slots = max_slots
        self._table = mx.zeros((max_slots,), mx.int32)

    def write(self, slots, tokens):
        # slots/tokens: equal-length sequences (or mx arrays) of slot ids
        # and sampled token ids.
        import mlx.core as mx

        if len(slots) != len(tokens):
            raise ValueError(f"slots {len(slots)} != tokens {len(tokens)}")
        s = mx.array(list(slots), mx.int32)
        t = mx.array(list(tokens), mx.int32)
        self._table[s] = t

    def gather(self, slots):
        import mlx.core as mx

        return self._table[mx.array(list(slots), mx.int32)]

    def clear_slots(self, slots):
        import mlx.core as mx

        self._table[mx.array(list(slots), mx.int32)] = 0


class StepWatchdog:
    # Daemon thread: if now - last_step_done_ts exceeds the dynamic
    # timeout, invoke on_timeout (default os._exit(1)). start() begins
    # watching from "now"; heartbeat() stamps a completed step.
    def __init__(self, timeout_fn, on_timeout=None, poll_interval_s: float = 1.0):
        self._timeout_fn = timeout_fn
        self._on_timeout = on_timeout or os._exit
        self._poll = poll_interval_s
        self._last_done_ts = time.monotonic()
        self._stop = threading.Event()
        self._fired = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            raise RuntimeError("watchdog already started")
        self._thread = threading.Thread(
            target=self._run, name="tp-step-watchdog", daemon=True
        )
        self._thread.start()
        logger.info("tp: step watchdog started (poll %.1fs)", self._poll)

    def heartbeat(self):
        self._last_done_ts = time.monotonic()

    def stop(self):
        self._stop.set()

    def wait_fired(self, timeout: float | None = None) -> bool:
        # Test hook: blocks until on_timeout has been invoked.
        return self._fired.wait(timeout)

    def _run(self):
        while not self._stop.is_set():
            waited = time.monotonic() - self._last_done_ts
            limit = self._timeout_fn()
            if waited > limit:
                logger.error(
                    "tp: watchdog TIMEOUT waited=%.1fs limit=%.1fs -> fast exit",
                    waited,
                    limit,
                )
                self._fired.set()
                self._on_timeout(1)
                return
            self._stop.wait(self._poll)
