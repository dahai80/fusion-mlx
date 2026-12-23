# #1911: training memory lease protocol — acquire/heartbeat/release,
# TTL + dead-pid recovery, directive ladder, in-process step gate.

import os
import time
from types import SimpleNamespace

import pytest

from fusion_mlx.admin.memory_lease import (
    MANAGER,
    MemoryLeaseManager,
    MemoryLeasePreempted,
    gate_for_job,
)

_GB = 1024**3


def _mgr(free_gb: float, ttl: float = 30.0) -> MemoryLeaseManager:
    return MemoryLeaseManager(free_headroom_fn=lambda: int(free_gb * _GB), ttl_s=ttl)


def test_acquire_grants_requested_when_free(fresh_manager):
    m = _mgr(free_gb=64.0)
    rec = m.acquire("job-a", requested_gb=32.0, min_gb=16.0, pid=os.getpid())
    assert rec.granted_gb == 32.0
    assert m.active_count() == 1


def test_acquire_grants_free_when_less_than_requested(fresh_manager):
    m = _mgr(free_gb=20.0)
    rec = m.acquire("job-a", requested_gb=32.0, min_gb=16.0, pid=os.getpid())
    assert rec.granted_gb == 20.0


def test_acquire_denied_below_min(fresh_manager):
    m = _mgr(free_gb=8.0)
    with pytest.raises(Exception) as exc:
        m.acquire("job-a", requested_gb=32.0, min_gb=16.0, pid=os.getpid())
    assert getattr(exc.value, "status_code", None) == 503
    assert m.active_count() == 0


def test_heartbeat_run_throttle_preempt_ladder(fresh_manager):
    holder = {"free_gb": 64.0}
    m = MemoryLeaseManager(
        free_headroom_fn=lambda: int(holder["free_gb"] * _GB), ttl_s=30.0
    )
    rec = m.acquire("job-a", requested_gb=32.0, min_gb=16.0, pid=os.getpid())

    holder["free_gb"] = 64.0
    out = m.heartbeat(rec.lease_id, step=1)
    assert out["directive"] == "RUN"

    holder["free_gb"] = 20.0
    out = m.heartbeat(rec.lease_id, step=2)
    assert out["directive"] == "THROTTLE"
    assert out["throttle_ms"] > 0

    holder["free_gb"] = 2.0
    out = m.heartbeat(rec.lease_id, step=3)
    assert out["directive"] in ("SOFT_PAUSE", "PREEMPT")


def test_ttl_expiry_auto_releases(fresh_manager):
    m = _mgr(free_gb=64.0, ttl=0.05)
    rec = m.acquire("job-a", requested_gb=8.0, min_gb=4.0, pid=os.getpid())
    assert m.active_count() == 1
    time.sleep(0.08)
    assert m.active_count() == 0
    with pytest.raises(Exception) as exc:
        m.heartbeat(rec.lease_id, step=1)
    assert getattr(exc.value, "status_code", None) == 410


def test_dead_pid_auto_releases(fresh_manager, monkeypatch):
    m = _mgr(free_gb=64.0)

    def fake_kill(pid, sig):
        raise ProcessLookupError(os.errno.ESRCH if hasattr(os, "errno") else 3)

    monkeypatch.setattr("fusion_mlx.admin.memory_lease.os.kill", fake_kill)
    rec = m.acquire("job-a", requested_gb=8.0, min_gb=4.0, pid=999999)
    assert m.active_count() == 0
    with pytest.raises(Exception):
        m.heartbeat(rec.lease_id, step=1)


def test_release_round_trip(fresh_manager):
    m = _mgr(free_gb=64.0)
    rec = m.acquire("job-a", requested_gb=8.0, min_gb=4.0, pid=os.getpid())
    assert m.release(rec.lease_id) is True
    assert m.release(rec.lease_id) is False
    assert m.active_count() == 0


def test_concurrent_leases_independent(fresh_manager):
    m = _mgr(free_gb=64.0)
    a = m.acquire("job-a", requested_gb=8.0, min_gb=4.0, pid=os.getpid())
    b = m.acquire("job-b", requested_gb=8.0, min_gb=4.0, pid=os.getpid())
    assert a.lease_id != b.lease_id
    assert m.active_count() == 2
    m.release(a.lease_id)
    assert m.heartbeat(b.lease_id, step=2)["directive"] in ("RUN", "THROTTLE")


def test_gate_no_lease_is_noop():
    # No lease for this job id: the gate must not raise or sleep.
    gate_for_job("no-such-job-1911")


def test_gate_throttle_sleeps(fresh_manager, monkeypatch):
    holder = {"free_gb": 64.0}
    m = MemoryLeaseManager(
        free_headroom_fn=lambda: int(holder["free_gb"] * _GB), ttl_s=30.0
    )
    monkeypatch.setattr("fusion_mlx.admin.memory_lease.MANAGER", m)
    rec = m.acquire("job-t", requested_gb=32.0, min_gb=4.0, pid=os.getpid())
    holder["free_gb"] = 20.0  # below granted, above min -> THROTTLE
    start = time.monotonic()
    gate_for_job("job-t")
    assert time.monotonic() - start >= 0.05
    m.release(rec.lease_id)


def test_gate_preempt_raises(fresh_manager, monkeypatch):
    holder = {"free_gb": 64.0}
    m = MemoryLeaseManager(
        free_headroom_fn=lambda: int(holder["free_gb"] * _GB), ttl_s=30.0
    )
    monkeypatch.setattr("fusion_mlx.admin.memory_lease.MANAGER", m)
    rec = m.acquire("job-p", requested_gb=32.0, min_gb=16.0, pid=os.getpid())
    holder["free_gb"] = 1.0
    with pytest.raises(MemoryLeasePreempted):
        gate_for_job("job-p")
    m.release(rec.lease_id)


def test_gate_soft_pause_recovers(fresh_manager, monkeypatch):
    # Acquire succeeds at 20 GB; free then drops below min (cache covers the
    # gap -> SOFT_PAUSE) and recovers while paused -> THROTTLE exit.
    seq = [20.0, 1.0, 1.0, 20.0]
    m = MemoryLeaseManager(free_headroom_fn=lambda: int(seq.pop(0) * _GB), ttl_s=30.0)
    monkeypatch.setattr("fusion_mlx.admin.memory_lease.MANAGER", m)
    monkeypatch.setattr(
        "fusion_mlx.admin.memory_lease._reclaimable_cache_bytes",
        lambda: 20 * _GB,
    )
    monkeypatch.setattr("fusion_mlx.admin.memory_lease._PAUSE_POLL_S", 0.01)
    rec = m.acquire("job-s", requested_gb=20.0, min_gb=16.0, pid=os.getpid())
    gate_for_job("job-s")  # pauses twice, exits on recovery
    m.release(rec.lease_id)


def test_step_gate_hooks_progress_callback(fresh_manager, monkeypatch):
    # The in-process fine-tune callback calls gate_for_job between steps.
    import fusion_mlx.training.service as svc

    called = {"n": 0}

    def fake_gate(job_id, step=None):
        called["n"] += 1

    monkeypatch.setattr("fusion_mlx.admin.memory_lease.gate_for_job", fake_gate)
    loop = SimpleNamespace(call_soon_threadsafe=lambda fn: None)
    cb = svc._ProgressCallback.__new__(svc._ProgressCallback)
    job = SimpleNamespace(job_id="job-x", events=[])
    cb._job = job
    cb._loop = loop
    cb._push({"type": "train_loss", "step": 1})
    assert called["n"] == 1


@pytest.fixture
def fresh_manager():
    # Isolate the module-level MANAGER between tests.
    saved = dict(MANAGER._leases)
    MANAGER._leases.clear()
    yield
    MANAGER._leases.clear()
    MANAGER._leases.update(saved)
