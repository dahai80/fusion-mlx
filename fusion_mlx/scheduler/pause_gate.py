import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_ENV_FLAG = "FUSION_MLX_PAUSE_RECOMPUTE"


@dataclass
class PauseCandidate:
    uid: int
    cache_tokens: int
    last_snapshot_tc: int
    remaining_output: int


def _enabled() -> bool:
    return os.environ.get(_ENV_FLAG, "") == "1"


class PauseGate:
    _instance = None

    def __init__(self) -> None:
        self._lock_free_note = "pure logic; counters live in ServerMetrics"

    @classmethod
    def get(cls) -> "PauseGate":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    @staticmethod
    def enabled() -> bool:
        return _enabled()

    @staticmethod
    def tail_cost(cand: PauseCandidate) -> int:
        # #2111: tokens that would need recompute on resume — the cache
        # content after the last safe snapshot point.
        return max(0, cand.cache_tokens - cand.last_snapshot_tc)

    def select_victim(self, candidates: list[PauseCandidate]) -> PauseCandidate | None:
        if not self.enabled() or not candidates:
            return None
        best: PauseCandidate | None = None
        best_key: tuple[int, int] | None = None
        for cand in candidates:
            cost = self.tail_cost(cand)
            if cost <= 0:
                # Pausing a row with no recomputable tail frees nothing new.
                continue
            key = (cost, cand.remaining_output)
            if best_key is None or key < best_key:
                best = cand
                best_key = key
        if best is not None:
            logger.info(
                "pause gate selected uid=%d tail_cost=%d remaining=%d",
                best.uid,
                best_key[0],
                best.remaining_output,
            )
        return best
