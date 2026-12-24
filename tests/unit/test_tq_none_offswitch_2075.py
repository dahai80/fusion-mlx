"""Issue #2075: --kv-cache-turboquant none off-switch is unreachable.

resolve_turboquant_mode_default handles raw == "none" (explicit off even
when the model alias carries turboquant_tier), but the argparse definition
restricted choices to ["v4", "k8v4"], so passing ``none`` exited with
"invalid choice" before the resolver ever ran.
"""

import sys

import pytest


def test_serve_parser_accepts_turboquant_none(monkeypatch):
    from fusion_mlx import cli as cli_mod

    captured = {}

    def _fake_serve(args):
        captured["kv_cache_turboquant"] = args.kv_cache_turboquant
        raise SystemExit(0)

    monkeypatch.setattr(cli_mod, "serve_command", _fake_serve)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fusion-mlx",
            "serve",
            "--kv-cache-turboquant",
            "none",
            "mlx-community/Llama-3.1-8B-Instruct-4bit",
        ],
    )
    with pytest.raises(SystemExit):
        cli_mod.main()
    assert captured["kv_cache_turboquant"] == "none"


def test_resolve_turboquant_mode_default_none_overrides_alias_tier(monkeypatch):
    import fusion_mlx.model_auto_config as mac
    from fusion_mlx.turboquant import resolve_turboquant_mode_default

    class Args:
        kv_cache_turboquant = "none"
        kv_cache_dtype = "int4"

    def _must_not_run(model_name):
        raise AssertionError(
            "alias detection must be skipped for the explicit off-switch"
        )

    monkeypatch.setattr(mac, "detect_model_config", _must_not_run)
    mode = resolve_turboquant_mode_default(Args(), model_name="some-model")
    assert mode is None
