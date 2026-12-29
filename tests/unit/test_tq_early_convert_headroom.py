from __future__ import annotations

from types import SimpleNamespace

from fusion_mlx.scheduler import sched_batch


class _FakeKV:
    pass


def _make_state(monkeypatch):
    import mlx_lm.models.cache as lm_cache

    # The function's convertible check does isinstance against mlx_lm's
    # KVCache; patch the class so a plain sentinel passes it.
    monkeypatch.setattr(lm_cache, "KVCache", _FakeKV)
    return SimpleNamespace(
        cache=[_FakeKV()],
        request=SimpleNamespace(request_id="r1"),
    )


def _make_sched(monkeypatch, active_bytes, limit_bytes, hard_bytes):
    calls = {"convert": 0, "materialize": 0, "outlier": 0}
    s = SimpleNamespace(
        _turboquant_kv_bits=4,
        _memory_limit_bytes=limit_bytes,
        _memory_hard_limit_bytes=hard_bytes,
        _stream=None,
        _turboquant_eligible=lambda cache: True,
        _apply_turboquant_kv_convert=lambda cache: (
            calls.__setitem__("convert", calls["convert"] + 1),
            3,
        )[1],
    )
    monkeypatch.setattr(sched_batch.mx, "get_active_memory", lambda: active_bytes)
    monkeypatch.setattr(sched_batch, "get_phys_footprint", lambda: 0)
    monkeypatch.setattr(sched_batch, "_sync_and_clear_cache", lambda stream: None)
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_cache._materialize_cache_storage",
        lambda cache: calls.__setitem__("materialize", calls["materialize"] + 1),
    )
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_token._turboquant_kv_outlier_layers",
        lambda sched, cache: calls.__setitem__("outlier", calls["outlier"] + 1) or [],
    )
    return s, calls


def test_early_convert_skipped_at_soft_limit(monkeypatch, caplog):
    # #2152: the early conversion materializes the full first-chunk fp16 KV
    # and quantizes it with a 10-20x transient peak, all inside one
    # scheduler step with no memory probe. At/above the soft limit that
    # spike crosses the jetsam threshold and SIGKILLs the process with no
    # log trace. Skip the conversion instead; decode continues fp16 under
    # the existing hard-limit reject + throttle regime.
    s, calls = _make_sched(
        monkeypatch, active_bytes=100, limit_bytes=100, hard_bytes=150
    )
    state = _make_state(monkeypatch)
    with caplog.at_level("WARNING"):
        sched_batch._maybe_early_tq_convert(s, state)
    assert state._tq_early_converted is True
    assert calls["convert"] == 0
    assert calls["materialize"] == 0
    assert "memory" in caplog.text.lower()


def test_early_convert_proceeds_below_limit(monkeypatch):
    s, calls = _make_sched(
        monkeypatch, active_bytes=50, limit_bytes=100, hard_bytes=150
    )
    state = _make_state(monkeypatch)
    sched_batch._maybe_early_tq_convert(s, state)
    assert state._tq_early_converted is True
    assert calls["convert"] == 1
    assert calls["materialize"] == 1
    assert calls["outlier"] == 1


def test_early_convert_runs_when_no_limit_configured(monkeypatch):
    # memory_limit_bytes=0 means "no limit configured" - the gate must not
    # block conversion for operators who disabled the memory guard.
    s, calls = _make_sched(monkeypatch, active_bytes=0, limit_bytes=0, hard_bytes=0)
    state = _make_state(monkeypatch)
    sched_batch._maybe_early_tq_convert(s, state)
    assert calls["convert"] == 1
