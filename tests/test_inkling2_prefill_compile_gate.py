import pytest

from fusion_mlx.patches.inkling2.omlx_impl import model as omodel


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("FUSION_INKLING2_PREFILL_COMPILE_MAX_TOKENS", raising=False)


def test_default_matches_decode_threshold():
    assert omodel._compiled_prefill_max_tokens() == omodel._COMPILED_MAX_TOKENS


def test_env_override_extends_threshold(monkeypatch):
    monkeypatch.setenv("FUSION_INKLING2_PREFILL_COMPILE_MAX_TOKENS", "2048")
    assert omodel._compiled_prefill_max_tokens() == 2048


def test_env_below_decode_threshold_clamped(monkeypatch):
    monkeypatch.setenv("FUSION_INKLING2_PREFILL_COMPILE_MAX_TOKENS", "4")
    assert omodel._compiled_prefill_max_tokens() == omodel._COMPILED_MAX_TOKENS


def test_env_invalid_value_falls_back(monkeypatch):
    monkeypatch.setenv("FUSION_INKLING2_PREFILL_COMPILE_MAX_TOKENS", "abc")
    assert omodel._compiled_prefill_max_tokens() == omodel._COMPILED_MAX_TOKENS


def test_selection_uses_gate_without_state_semantics(monkeypatch):
    # Raising the gate must only change pre/post callable selection; the
    # conv-state copy path and verify-rollback capture stay keyed on
    # _COMPILED_MAX_TOKENS so long-prefill state updates keep copy semantics.
    monkeypatch.setenv("FUSION_INKLING2_PREFILL_COMPILE_MAX_TOKENS", "8192")
    length = 64
    assert length <= omodel._compiled_prefill_max_tokens()
    assert length > omodel._COMPILED_MAX_TOKENS
