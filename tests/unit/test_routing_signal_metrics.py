# SPDX-License-Identifier: Apache-2.0
"""Issue #1958: routing-decision gauges on /metrics."""

import pytest

from fusion_mlx.routes_internal import metrics


@pytest.fixture()
def clean_state(monkeypatch):
    import fusion_mlx.server as server_mod

    state = {}
    monkeypatch.setattr(server_mod, "_server_state", state)
    monkeypatch.delenv("FUSION_MLX_WIRED_LIMIT_MB", raising=False)
    return state


def _parse(lines):
    out = {}
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        name, value = line.rsplit(" ", 1)
        out.setdefault(name.split("{")[0], []).append((name, float(value)))
    return out


def test_pressure_level_maps_ok_to_normal(clean_state):
    enforcer = types_stub = __import__("types").SimpleNamespace(
        get_status=lambda: {"pressure_level": "ok"}
    )
    clean_state["process_memory_enforcer"] = enforcer
    out = _parse(metrics._render_routing_signals())
    series = dict(out["fusion_mlx_memory_pressure_level"])
    assert series['fusion_mlx_memory_pressure_level{level="normal"}'] == 1.0
    assert series['fusion_mlx_memory_pressure_level{level="elevated"}'] == 0.0
    assert series['fusion_mlx_memory_pressure_level{level="critical"}'] == 0.0


def test_pressure_level_maps_hard_to_critical(clean_state):
    import types

    enforcer = types.SimpleNamespace(get_status=lambda: {"pressure_level": "hard"})
    clean_state["process_memory_enforcer"] = enforcer
    out = _parse(metrics._render_routing_signals())
    series = dict(out["fusion_mlx_memory_pressure_level"])
    assert series['fusion_mlx_memory_pressure_level{level="critical"}'] == 1.0


def test_absent_subsystems_render_explicit_zero(clean_state):
    out = _parse(metrics._render_routing_signals())
    assert (
        dict(out["fusion_mlx_queued_prompt_tokens"])["fusion_mlx_queued_prompt_tokens"]
        == 0.0
    )
    assert (
        dict(out["fusion_mlx_kv_hot_blocks_free"])["fusion_mlx_kv_hot_blocks_free"]
        == 0.0
    )
    assert (
        dict(out["fusion_mlx_kv_cold_tier_usage"])["fusion_mlx_kv_cold_tier_usage"]
        == 0.0
    )
    assert (
        dict(out["fusion_mlx_metal_wired_limit_bytes"])[
            "fusion_mlx_metal_wired_limit_bytes"
        ]
        == 0.0
    )


def test_queued_tokens_weight_by_prompt_length(clean_state):
    import types

    def _req(n_tokens, arrival=None):
        return types.SimpleNamespace(
            prompt_token_ids=list(range(n_tokens)),
            arrival_time=arrival,
        )

    sched = types.SimpleNamespace(
        waiting=[_req(32000), _req(256)],
        prefilling=[_req(1000)],
        paged_cache_manager=None,
        paged_ssd_cache_manager=None,
        block_aware_cache=None,
    )
    engine = types.SimpleNamespace(scheduler=sched)
    clean_state["engine_pool"] = types.SimpleNamespace(
        _entries={"m": types.SimpleNamespace(engine=engine)}
    )
    out = _parse(metrics._render_routing_signals())
    assert (
        dict(out["fusion_mlx_queued_prompt_tokens"])["fusion_mlx_queued_prompt_tokens"]
        == 33256.0
    )


def test_head_of_line_wait_quantiles(clean_state):
    import time as time_mod
    import types

    now = time_mod.monotonic()
    sched = types.SimpleNamespace(
        waiting=[
            types.SimpleNamespace(prompt_token_ids=[1], arrival_time=now - 0.1),
            types.SimpleNamespace(prompt_token_ids=[1], arrival_time=now - 0.2),
            types.SimpleNamespace(prompt_token_ids=[1], arrival_time=now - 0.3),
            types.SimpleNamespace(prompt_token_ids=[1], arrival_time=now - 2.0),
        ],
        prefilling=[],
        paged_cache_manager=None,
        paged_ssd_cache_manager=None,
        block_aware_cache=None,
    )
    engine = types.SimpleNamespace(scheduler=sched)
    clean_state["engine_pool"] = types.SimpleNamespace(
        _entries={"m": types.SimpleNamespace(engine=engine)}
    )
    out = _parse(metrics._render_routing_signals())
    pairs = dict(out["fusion_mlx_head_of_line_wait_ms"])
    p95 = pairs['fusion_mlx_head_of_line_wait_ms{quantile="0.95"}']
    assert 1900.0 <= p95 <= 2100.0, "p95 should track the ~2000ms oldest wait"


def test_wired_limit_from_env(clean_state, monkeypatch):
    monkeypatch.setenv("FUSION_MLX_WIRED_LIMIT_MB", "36864")
    out = _parse(metrics._render_routing_signals())
    assert (
        dict(out["fusion_mlx_metal_wired_limit_bytes"])[
            "fusion_mlx_metal_wired_limit_bytes"
        ]
        == 36864 * 1024 * 1024
    )
