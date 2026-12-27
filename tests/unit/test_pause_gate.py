import pytest

from fusion_mlx.scheduler.pause_gate import PauseCandidate, PauseGate


@pytest.fixture(autouse=True)
def _reset_singleton():
    PauseGate.reset()
    yield
    PauseGate.reset()


def test_env_gate_default_off(monkeypatch):
    monkeypatch.delenv("FUSION_MLX_PAUSE_RECOMPUTE", raising=False)
    assert PauseGate.enabled() is False


def test_env_gate_on(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    assert PauseGate.enabled() is True


def test_env_gate_bad_value_is_off(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "yes-please")
    assert PauseGate.enabled() is False


def test_select_victim_prefers_cheapest_tail(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    gate = PauseGate()
    candidates = [
        PauseCandidate(
            uid=1, cache_tokens=4000, last_snapshot_tc=2000, remaining_output=50
        ),
        PauseCandidate(
            uid=2, cache_tokens=9000, last_snapshot_tc=8800, remaining_output=500
        ),
        PauseCandidate(
            uid=3, cache_tokens=1000, last_snapshot_tc=0, remaining_output=10
        ),
    ]
    victim = gate.select_victim(candidates)
    # uid=2 recomputes only 200 tokens; uid=1 recomputes 2000; uid=3 has the
    # shortest remaining output but a 1000-token tail. Cost first.
    assert victim is not None and victim.uid == 2


def test_select_victim_tiebreak_on_remaining_output(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    gate = PauseGate()
    candidates = [
        PauseCandidate(
            uid=7, cache_tokens=5000, last_snapshot_tc=3000, remaining_output=200
        ),
        PauseCandidate(
            uid=8, cache_tokens=5000, last_snapshot_tc=3000, remaining_output=10
        ),
    ]
    victim = gate.select_victim(candidates)
    assert victim is not None and victim.uid == 8


def test_select_victim_empty_or_invalid():
    gate = PauseGate()
    assert gate.select_victim([]) is None
    # tail cost must be positive; a row with no recomputable tail is not a
    # useful victim (nothing would be freed by pausing it).
    candidates = [
        PauseCandidate(
            uid=9, cache_tokens=100, last_snapshot_tc=100, remaining_output=5
        )
    ]
    assert gate.select_victim(candidates) is None


def test_victim_tail_cost_and_saved_tokens():
    gate = PauseGate()
    cand = PauseCandidate(
        uid=4, cache_tokens=8000, last_snapshot_tc=6000, remaining_output=100
    )
    cost = gate.tail_cost(cand)
    assert cost == 2000


def test_pause_lifecycle_counters():
    from fusion_mlx.server_metrics import ServerMetrics

    sm = ServerMetrics()
    sm.record_pause_event(paused=1)
    sm.record_pause_event(resumed=1, tokens_recomputed=350)
    sm.record_pause_event(saved_request=1)

    assert sm.pause_paused_total == 1
    assert sm.pause_resumed_total == 1
    assert sm.pause_tokens_recomputed_total == 350
    assert sm.pause_requests_saved_total == 1
