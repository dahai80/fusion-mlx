# SPDX-License-Identifier: Apache-2.0
# #1914: GET /api/memory/limits readout contract.

from fusion_mlx.admin.memory_route import get_memory_limits


async def test_memory_limits_readout_shape():
    out = await get_memory_limits(is_admin=True)
    assert out["total_ram_bytes"] > 0
    assert out["available_bytes"] > 0
    # Kernel sysctl leg: 0 = unset (Apple default applies), else bytes.
    assert isinstance(out["iogpu_wired_limit_bytes"], int)
    assert out["iogpu_wired_limit_bytes"] >= 0
    # Effective cap must be positive on Apple Silicon.
    assert out["effective_metal_cap_bytes"] > 0
    # Engine wired limit: None = not yet applied / unavailable.
    assert out["engine_wired_limit_bytes"] is None or isinstance(
        out["engine_wired_limit_bytes"], int
    )
    # Config contracts tooling reads.
    assert out["wired_headroom_env"] == "FUSION_MLX_WIRED_HEADROOM_GB"
    assert out["wired_headroom_bytes"] == int(
        out["wired_headroom_gib"] * 1024**3
    )
    assert out["ssd_cold_kv_config"]["settings_key"] == "cache.paged_ssd_cache_dir"


async def test_effective_cap_matches_sysctl_leg():
    from fusion_mlx.pool.memory_enforcer import (
        get_effective_metal_cap_bytes,
        get_iogpu_wired_limit_bytes,
    )

    sysctl = get_iogpu_wired_limit_bytes()
    cap = get_effective_metal_cap_bytes()
    if sysctl > 0:
        assert cap == sysctl
    else:
        assert cap > 0
