# SPDX-License-Identifier: Apache-2.0
"""#2071: host-relative scaling of training memory floors.

Absolute floors (4GiB ACT headroom, 4GB generation free floor) are
structurally inadmissible on small CI runners (7GB host, ~2.4GB free
mid-GRPO): every tiny-model job aborts at preflight or at the first
train step. Floors scale with host size: min(cap, max(1GiB, 30% of
physical)). Big-host behavior is unchanged (cap still wins at 4GiB).
"""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fusion_mlx.training import abort as ta
from fusion_mlx.training import mem_preflight as mp


def _fake_psutil(total_gb: float):
    vm = types.SimpleNamespace(total=int(total_gb * 1024**3))
    mod = types.ModuleType("psutil")
    mod.virtual_memory = lambda: vm
    return mod


class TestActHeadroomFloor:
    def test_big_host_unchanged_4gib(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(192))
        assert mp.act_headroom_floor_bytes() == 4 * 1024**3

    def test_small_host_scales_down(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(7))
        # min(4GiB, max(1GiB, 0.30*7GB)) = 2.1GB
        assert mp.act_headroom_floor_bytes() == int(0.30 * 7 * 1024**3)

    def test_never_below_1gib(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(2))
        assert mp.act_headroom_floor_bytes() == 1024**3

    def test_psutil_absent_falls_back_to_cap(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", None)
        assert mp.act_headroom_floor_bytes() == 4 * 1024**3

    def test_tiny_model_preflight_admissible_on_small_host(self, monkeypatch, tmp_path):
        # Regression: 2GB-4bit model + 7GB host must project under a
        # 6GB budget instead of being rejected by the 4GiB floor.
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(7))
        monkeypatch.setattr(
            mp, "estimate_model_size", lambda p: 2 * 1024**3, raising=False
        )
        import fusion_mlx.pool.model_discovery as md

        monkeypatch.setattr(md, "estimate_model_size", lambda p: 2 * 1024**3)
        peak = mp.estimate_training_peak_bytes(tmp_path, needs_reference=False)
        assert peak <= 6 * 1024**3


class TestGenerationFloor:
    def test_big_host_unchanged_4gb(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(192))
        monkeypatch.delenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", raising=False)
        assert ta._auto_generation_floor_gb() == 4.0

    def test_small_host_scales_down(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(7))
        monkeypatch.delenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", raising=False)
        assert ta._auto_generation_floor_gb() == pytest.approx(2.1)

    def test_never_below_1gb(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(2))
        monkeypatch.delenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", raising=False)
        assert ta._auto_generation_floor_gb() == 1.0

    def test_psutil_absent_falls_back_to_4gb(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psutil", None)
        monkeypatch.delenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", raising=False)
        assert ta._auto_generation_floor_gb() == 4.0
