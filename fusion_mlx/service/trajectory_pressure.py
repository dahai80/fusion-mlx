# SPDX-License-Identifier: Apache-2.0
"""Trajectory-aware KV pressure signal (issue #1999, serving slice 1).

Long-horizon tool-using agents keep full trajectories in resident
context; exploratory reasoning + tool observations typically occupy the
majority of it (arXiv 2612.22802, KV-Cheese). Before the proactive
eviction hook (slice 2, needs live co-resident acceptance), the serving
side must at least SEE these sessions: this module keeps per-session
trajectory accounting — output tokens, tool-turn tokens (the
observation-driven share), turn counts — so pressure accounting and
ops dashboards can surface long agent sessions the way the #1911 lease
plane surfaces training jobs (#1943 gauge pattern).

A "tool turn" is a completion that emitted tool calls; its completion
tokens are the serving-side proxy for observation-driven context
growth (the model's call payload) — the tool RESULT tokens enter on
the NEXT request's prompt side, which the per-session prompt counter
also accumulates.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Bounded top-sessions list in snapshots (memory flat under load).
TRAJECTORY_TOP_SESSIONS = 20

# Default session TTL: agent sessions outliving this are pruned on the
# next record/snapshot. Long-horizon runs stay hot by activity.
DEFAULT_TTL_SECONDS = 6 * 3600


@dataclass
class SessionTrajectory:
    session_key: str
    turns: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    tool_turns: int = 0
    tool_turn_tokens: int = 0
    last_active: float = 0.0


class TrajectoryPressureRegistry:
    """Process-global per-session trajectory accounting (#1999)."""

    def __init__(self, ttl_seconds: int = DEFAULT_TTL_SECONDS):
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionTrajectory] = {}
        self._ttl_seconds = max(1, int(ttl_seconds))

    def record(
        self,
        session_key: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        tool_turn: bool,
    ) -> None:
        if not session_key:
            # Anonymous traffic has no session to govern; skip (blank keys
            # must not collapse into one synthetic bucket).
            return
        now = time.monotonic()
        with self._lock:
            st = self._sessions.get(session_key)
            if st is None:
                st = SessionTrajectory(session_key=session_key, last_active=now)
                self._sessions[session_key] = st
            st.turns += 1
            st.prompt_tokens += max(0, int(prompt_tokens or 0))
            st.output_tokens += max(0, int(completion_tokens or 0))
            if tool_turn:
                st.tool_turns += 1
                st.tool_turn_tokens += max(0, int(completion_tokens or 0))
            st.last_active = now
            self._prune_locked(now)

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            sessions = list(self._sessions.values())
        output_total = sum(s.output_tokens for s in sessions)
        tool_total = sum(s.tool_turn_tokens for s in sessions)
        top = sorted(sessions, key=lambda s: s.output_tokens, reverse=True)[
            :TRAJECTORY_TOP_SESSIONS
        ]
        return {
            "sessions": len(sessions),
            "output_tokens_total": output_total,
            "tool_turn_tokens_total": tool_total,
            "tool_turns_total": sum(s.tool_turns for s in sessions),
            "turns_total": sum(s.turns for s in sessions),
            "prompt_tokens_total": sum(s.prompt_tokens for s in sessions),
            "tool_share": (tool_total / output_total) if output_total > 0 else 0.0,
            "max_session_output_tokens": max(
                (s.output_tokens for s in sessions), default=0
            ),
            "top_sessions": [
                {
                    "session_key": s.session_key,
                    "turns": s.turns,
                    "prompt_tokens": s.prompt_tokens,
                    "output_tokens": s.output_tokens,
                    "tool_turns": s.tool_turns,
                    "tool_turn_tokens": s.tool_turn_tokens,
                    "idle_seconds": round(max(0.0, now - s.last_active), 3),
                }
                for s in top
            ],
        }

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()

    def _prune_locked(self, now: float) -> None:
        # Caller holds the lock. Drop sessions idle past the TTL so the
        # registry stays bounded without a background sweeper.
        stale = [
            k
            for k, s in self._sessions.items()
            if now - s.last_active > self._ttl_seconds
        ]
        for k in stale:
            del self._sessions[k]
        if stale:
            logger.debug("trajectory registry pruned %d stale sessions", len(stale))


REGISTRY = TrajectoryPressureRegistry()


def record_trajectory_turn(
    session_key: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    tool_turn: bool,
) -> None:
    # Thin wrapper so call sites do not import the class; failures must
    # never affect the serving path.
    try:
        REGISTRY.record(
            session_key,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_turn=tool_turn,
        )
    except Exception:
        logger.debug("trajectory record failed", exc_info=True)
