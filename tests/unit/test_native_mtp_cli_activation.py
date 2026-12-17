# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from fusion_mlx.engines.batched import BatchedEngine
from fusion_mlx.model_settings import ModelSettings


def test_spec_decode_mtp_cli_overrides_model_settings():
    engine = object.__new__(BatchedEngine)
    engine._scheduler_config = SimpleNamespace(spec_decode="mtp", lsa_enabled=False)
    engine._model_settings = ModelSettings(mtp_enabled=False, lsa_enabled=False)
    settings = engine._overlay_scheduler_lsa()
    assert settings.mtp_enabled is True


def test_native_mtp_enabled_creates_default_settings():
    engine = object.__new__(BatchedEngine)
    engine._scheduler_config = SimpleNamespace(spec_decode="mtp", lsa_enabled=False)
    engine._model_settings = None
    assert engine._overlay_scheduler_lsa().mtp_enabled is True


def test_non_mtp_settings_passthrough():
    engine = object.__new__(BatchedEngine)
    engine._scheduler_config = SimpleNamespace(spec_decode="none", lsa_enabled=False)
    engine._model_settings = SimpleNamespace(mtp_enabled=False)
    assert engine._overlay_scheduler_lsa() is engine._model_settings
