# SPDX-License-Identifier: Apache-2.0
"""KV demand-aware admission gate (#2096).

Unit tests for the gate decision logic (watermark, hysteresis, fail-open,
env disable) plus one wiring test through the real ``_schedule_waiting``
loop asserting a deferred admission keeps the request queued. The seed
rule (idle -> one admit) is also exercised here against the loop.
"""

from collections import OrderedDict, deque
from unittest.mock import MagicMock

from fusion_mlx.scheduler import Scheduler
from fusion_mlx.scheduler.kv_demand_gate import KVDemandGate


def _pool(max_blocks=100, block_size=256):
    pool = MagicMock()
    pool.max_blocks = max_blocks
    pool.block_size = block_size
    return pool


def _session(rid, prompt, output, max_tokens):
    r = MagicMock()
    r.request_id = rid
    r.num_prompt_tokens = prompt
    r.num_output_tokens = output
    r.max_tokens = max_tokens
    r.output_token_ids = [0] * output
    return r


def _bare_gate(max_blocks=100, block_size=256):
    return KVDemandGate(pool=_pool(max_blocks, block_size))


class TestKVDemandGateDecision:
    def test_fail_open_without_pool(self):
        gate = KVDemandGate(pool=None)
        assert gate.should_defer(open_sessions=[], new_prompt_tokens=10) is False

    def test_admits_below_high_watermark(self):
        gate = _gate = _bare_gate(max_blocks=100, block_size=256)  # 25600 tokens
        gate = _gate
        sessions = [_session("a", prompt=1000, output=100, max_tokens=200)]
        assert gate.should_defer(sessions, new_prompt_tokens=100) is False

    def test_defers_at_high_watermark(self):
        gate = _bare_gate(max_blocks=100, block_size=256)  # 25600 tokens
        # One session whose worst case (prompt + remaining) is 24000 tokens
        # >= 0.9 * 25600 = 23040.
        sessions = [_session("a", prompt=1000, output=0, max_tokens=23000)]
        assert gate.should_defer(sessions, new_prompt_tokens=10) is True

    def test_hysteresis_latches_until_low_watermark(self):
        gate = _bare_gate(max_blocks=100, block_size=256)
        big = [_session("a", prompt=1000, output=0, max_tokens=23000)]
        assert gate.should_defer(big, 10) is True
        # Demand drops but stays above the low watermark (0.75 * 25600 =
        # 19200): the latch must hold.
        mid = [_session("a", prompt=1000, output=0, max_tokens=20000)]
        assert gate.should_defer(mid, 10) is True
        # Demand below the low watermark: the latch releases.
        small = [_session("a", prompt=1000, output=0, max_tokens=2000)]
        assert gate.should_defer(small, 10) is False

    def test_remaining_bound_never_negative(self):
        gate = _bare_gate(max_blocks=100, block_size=256)
        # output already exceeded max_tokens: remaining clamps to 0, so
        # projected = prompt only.
        done = [_session("a", prompt=100, output=500, max_tokens=10)]
        assert gate.should_defer(done, 10) is False

    def test_env_disable(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_KV_DEMAND_ADMISSION", "off")
        gate = _bare_gate()
        big = [_session("a", prompt=1000, output=0, max_tokens=23000)]
        assert gate.should_defer(big, 10) is False

    def test_metrics_recorded_on_defer(self):
        gate = _bare_gate()
        recorded = []
        gate._record = lambda deferred: recorded.append(deferred)
        big = [_session("a", prompt=1000, output=0, max_tokens=23000)]
        gate.should_defer(big, 10)
        assert recorded == [True]


def _bare_scheduler_with_gate(gate, max_batched_tokens=65536, max_num_seqs=8):
    s = Scheduler.__new__(Scheduler)
    s.config = MagicMock(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_batched_tokens,
    )
    s.waiting = deque()
    s.requests = {}
    s.prefilling = deque()
    s._prefill_states = {}
    s.running = {}
    s._admission_paused = False
    s._paused_requests = OrderedDict()  # #2111: resume hook reads this pre-loop
    s._store_cache_gate = None
    s._pending_async_removes = []
    s._prefill_memory_guard = False
    s._memory_limit_bytes = 0
    s._memory_hard_limit_bytes = 0
    s._serialize_llama4_requests = False
    s._generation_overflow_recovery_ids = set()
    s._kv_demand_gate = gate
    s._vlm_mtp_drafter = None
    s._specprefill_active_request_id = None
    s.model = MagicMock()
    s._pending_vlm_mtp = deque()
    s._should_defer_for_cache_freshness = MagicMock(return_value=False)
    s._stream = MagicMock()
    return s


def _req(rid, n_tokens, max_tokens=16):
    r = MagicMock()
    r.request_id = rid
    r.prompt = "x"
    r.prompt_token_ids = list(range(n_tokens))
    r.remaining_tokens = list(range(n_tokens))
    r.num_prompt_tokens = n_tokens
    r.output_token_ids = []
    r.num_output_tokens = 0
    r.max_tokens = max_tokens
    r.cached_tokens = 0
    r.sampling_params = MagicMock()
    r.sampling_params.max_tokens = max_tokens
    r.is_vlm = False
    r.is_specprefill = False
    return r


class TestKVDemandGateWiring:
    def test_loop_defers_when_demand_over_watermark(self):
        gate = _bare_gate(max_blocks=10, block_size=256)  # 2560 tokens
        s = _bare_scheduler_with_gate(gate)
        # One running session with a large worst case fills the pool.
        runner = _req("run", 2000, max_tokens=500)
        s.running = {"run": runner}
        s.waiting.append(_req("w1", 10))
        scheduled, _ = s._schedule_waiting()
        assert scheduled == []
        assert len(s.waiting) == 1

    def test_loop_admits_when_demand_below_watermark(self):
        gate = _bare_gate(max_blocks=100, block_size=256)  # 25600 tokens
        s = _bare_scheduler_with_gate(gate)
        s.waiting.append(_req("w1", 10))
        try:
            s._schedule_waiting()
        except AttributeError:
            # Deep admit path needs model wiring we don't stub; the gate
            # already passed (request was popped from waiting).
            pass
        assert len(s.waiting) == 0

    def test_seed_admits_one_when_idle_under_pressure(self):
        gate = _bare_gate(max_blocks=10, block_size=256)  # 2560 tokens
        s = _bare_scheduler_with_gate(gate)
        # Nothing in flight: the seed rule admits one request even though
        # its own worst case exceeds the watermark.
        s.waiting.append(_req("w1", 2000, max_tokens=2000))
        try:
            s._schedule_waiting()
        except AttributeError:
            pass
        assert len(s.waiting) == 0
