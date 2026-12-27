"""#2135: tail block walk for extended-prompt prefix hits.

Hybrid per-block cache entries need a real boundary snapshot at every
block boundary, but large prefill chunks (#1259) skip interior
boundaries. The tail after the last chunk-end snapshot therefore stores
no usable blocks and any prompt extending a cached one re-prefills the
whole tail. Fix: walk the FINAL prefill chunk block-by-block (gated to
short prompts for snapshot-memory bounds) and eviction-protect those
tail snapshots so the stored chain stays contiguous. Exact repeats keep
hitting the N-1 terminal partial via the store override.
"""

from unittest.mock import patch

from fusion_mlx.scheduler.sched_boundary import (
    _TAIL_WALK_KEEP_BLOCKS,
    _TAIL_WALK_MAX_CTX,
    _tail_chain_emit,
    _tail_walk_active,
)


class TestTailWalkGate:
    def test_active_for_short_prompts(self):
        assert _tail_walk_active(2877) is True
        assert _tail_walk_active(_TAIL_WALK_MAX_CTX) is True

    def test_inactive_for_long_prompts_and_degenerate(self):
        assert _tail_walk_active(_TAIL_WALK_MAX_CTX + 1) is False
        assert _tail_walk_active(0) is False
        assert _tail_walk_active(-1) is False


class TestTailChainKeepWindow:
    def test_keeps_only_last_blocks(self):
        block = 64
        keep = _TAIL_WALK_KEEP_BLOCKS * block
        assert _tail_chain_emit(2877, 2816, block) is True
        assert _tail_chain_emit(2877, 2877 - keep, block) is True
        assert _tail_chain_emit(2877, 2877 - keep - block, block) is False
        assert _tail_chain_emit(2877, 2048, block) is False

    def test_inactive_when_walk_off(self):
        assert _tail_chain_emit(_TAIL_WALK_MAX_CTX + 1, 8128, 64) is False

    def test_zero_block_size_disabled(self):
        assert _tail_chain_emit(2877, 2816, 0) is False


class TestTailWalkChunking:
    def _walk_steps(self, total_length, block_size, step_size):
        """Mirror the external-loop chunking math for one request."""
        steps = []
        cur = 0
        while cur < total_length:
            remaining = total_length - cur
            n = min(step_size, remaining)
            n = ((n + block_size - 1) // block_size) * block_size
            n = min(n, remaining)
            n = max(1, n)
            if (
                remaining > block_size
                and min(step_size, remaining) >= remaining
                and _tail_walk_active(total_length)
            ):
                keep_span = (_TAIL_WALK_KEEP_BLOCKS + 1) * block_size
                if remaining > keep_span:
                    big = ((remaining - keep_span) // block_size) * block_size
                    n = big if big > 0 else min(n, block_size)
                else:
                    n = min(n, block_size)
            steps.append(n)
            cur += n
        return steps

    def test_final_chunk_big_step_then_kept_walk(self):
        # prompt 2877, block 64, step 2048: first chunk 2048 (fast path),
        # one big aligned step skips to the keep window, then the kept
        # tail walks in 64-token steps so only ~keep-window boundaries
        # are visited (write-queue flood fix).
        steps = self._walk_steps(2877, 64, 2048)
        assert steps[0] == 2048
        assert sum(steps) == 2877
        # only the keep window is walked at 64-token granularity
        walked = [s for s in steps[1:] if s == 64]
        assert len(walked) <= _TAIL_WALK_KEEP_BLOCKS + 2
        # every step lands on a block boundary except the ragged last one
        pos = 0
        for s in steps[:-1]:
            pos += s
            assert pos % 64 == 0
        pos += steps[-1]
        assert pos == 2877
        # last walked boundary reaches the final full block before end
        assert 2877 - (pos - steps[-1] % 64) <= (_TAIL_WALK_KEEP_BLOCKS + 1) * 64

    def test_long_prompt_keeps_fast_path(self):
        # above the walk gate: chunking unchanged (2 big chunks + ragged)
        steps = self._walk_steps(2877 + _TAIL_WALK_MAX_CTX, 64, 2048)
        assert steps[0] == 2048
        assert steps[1] == 2048
        assert all(s > 64 for s in steps)

    def test_exact_repeat_store_point_unchanged(self, mock_model, mock_tokenizer):
        from fusion_mlx.scheduler.config import SchedulerConfig
        from fusion_mlx.scheduler.core import Scheduler

        config = SchedulerConfig(paged_cache_block_size=64)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        # prompt 2877 tokens + 8 output tokens = 2885; prompt-end snapshots
        # at chunk boundaries (2048, 2112, ..., 2816) and N-1 (2876). The
        # store override must keep preferring N-1 for exact repeats.
        for tc in [2048, 2112, 2816, 2876]:
            scheduler._boundary_cache_snapshots.setdefault("req-2135", {})[tc] = "s"
            scheduler._boundary_prompt_end_tcs.setdefault("req-2135", set()).add(tc)
        with patch.object(
            scheduler,
            "_extract_cache_states",
            return_value=([{"state": "tail"}], "tail-config"),
        ):
            result = scheduler._get_boundary_store_override(
                "req-2135", list(range(2885))
            )
        assert result is not None
        token_sequence, cache, config_out, _provider = result
        assert len(token_sequence) == 2876
        assert cache == [{"state": "tail"}]
        assert config_out == "tail-config"

    def test_tail_chain_snapshots_survive_eviction(self, mock_model, mock_tokenizer):
        from fusion_mlx.scheduler.config import SchedulerConfig
        from fusion_mlx.scheduler.core import Scheduler

        config = SchedulerConfig(paged_cache_block_size=64)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        # more in-memory snapshots than the cap: non-protected ones evict,
        # prompt-end and tail-chain entries survive.
        for tc in range(100, 1000, 100):
            scheduler._boundary_cache_snapshots.setdefault("req-evict", {})[tc] = "s"
        scheduler._boundary_prompt_end_tcs.setdefault("req-evict", set()).add(900)
        scheduler._boundary_tail_tcs.setdefault("req-evict", set()).update(
            [100, 300, 500, 700]
        )
        from fusion_mlx.scheduler.sched_boundary import (
            _evict_in_memory_boundary_snapshots,
        )

        _evict_in_memory_boundary_snapshots(scheduler, "req-evict")
        remaining = set(scheduler._boundary_cache_snapshots["req-evict"].keys())
        assert {100, 300, 500, 700, 900} <= remaining
        assert len(remaining) <= 4 + 5
