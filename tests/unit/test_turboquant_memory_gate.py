import logging
from types import SimpleNamespace

from fusion_mlx.config import SchedulerConfig
from fusion_mlx.engines.batched import BatchedEngine
from fusion_mlx.model_settings import ModelSettings


def _config(
    ctx=8192,
    kv_heads=8,
    head_dim=128,
    n_layers=8,
    layer_types=None,
    interval=None,
):
    cfg = SimpleNamespace(
        max_position_embeddings=ctx,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        num_hidden_layers=n_layers,
    )
    if layer_types is not None:
        cfg.layer_types = layer_types
    if interval is not None:
        cfg.full_attention_interval = interval
    return cfg


def _model(config):
    return SimpleNamespace(config=config)


def _engine(**kw):
    return BatchedEngine(
        model_name="dummy",
        scheduler_config=SchedulerConfig(**kw.pop("sched", {})),
        model_settings=ModelSettings(**kw),
    )


def _mem(monkeypatch, available):
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=available)
    )


def test_small_kv_stands_down_auto_enable(monkeypatch, caplog):
    engine = _engine()
    engine._model = _model(_config())
    _mem(monkeypatch, 100 * 1024**3)
    with caplog.at_level(logging.INFO):
        assert engine._turboquant_should_enable() is False
    assert any("#2139" in r.message for r in caplog.records)


def test_large_kv_under_pressure_keeps_auto_enable(monkeypatch):
    engine = _engine()
    engine._model = _model(_config(ctx=262144, kv_heads=4, head_dim=256, n_layers=32))
    est = 32 * 4 * 256 * 2 * 2 * 262144
    _mem(monkeypatch, int(est / 0.3))
    assert engine._turboquant_should_enable() is True


def test_explicit_override_beats_memory_gate(monkeypatch):
    engine = _engine(turboquant_kv_enabled=True)
    engine._model = _model(_config(ctx=262144, kv_heads=4, head_dim=256, n_layers=32))
    est = 32 * 4 * 256 * 2 * 2 * 262144
    _mem(monkeypatch, int(est / 0.05))
    assert engine._turboquant_should_enable() is True


def test_hybrid_layers_count_only_full_attention(monkeypatch):
    types = ["full_attention" if i % 4 == 0 else "linear" for i in range(32)]
    engine = _engine()
    engine._model = _model(
        _config(ctx=262144, kv_heads=4, head_dim=256, n_layers=32, layer_types=types)
    )
    full = sum(1 for t in types if t == "full_attention")
    est = full * 4 * 256 * 2 * 2 * 262144
    _mem(monkeypatch, int(est / 0.2))
    assert engine._turboquant_should_enable() is True
    assert engine._turboquant_kv_fp16_bytes() == est


def test_full_attention_interval_fallback(monkeypatch):
    engine = _engine()
    engine._model = _model(
        _config(ctx=262144, kv_heads=4, head_dim=256, n_layers=32, interval=4)
    )
    assert engine._turboquant_kv_fp16_bytes() == 8 * 4 * 256 * 2 * 2 * 262144


def test_no_model_returns_none_estimate():
    engine = _engine()
    assert engine._turboquant_kv_fp16_bytes() is None


def test_head_dim_fallback_from_hidden_size():
    cfg = SimpleNamespace(
        max_position_embeddings=8192,
        num_key_value_heads=8,
        num_hidden_layers=8,
        num_attention_heads=32,
        hidden_size=4096,
    )
    engine = _engine()
    engine._model = _model(cfg)
    assert engine._turboquant_kv_fp16_bytes() == 8 * 8 * 128 * 2 * 2 * 8192


def test_text_config_fallback():
    inner = _config(ctx=8192, kv_heads=4, head_dim=128, n_layers=8)
    engine = _engine()
    engine._model = _model(SimpleNamespace(text_config=inner))
    assert engine._turboquant_kv_fp16_bytes() == 8 * 4 * 128 * 2 * 2 * 8192
