# SPDX-License-Identifier: Apache-2.0
"""--preserve-mtp flag on `fusion-mlx convert`.

The vendored mlx_lm_mtp patch attaches the native MTP head at model
construction; with the flag set, mlx-lm's convert must run with the
construction flag active so mtp.* tensors survive sanitize + quantization,
and the flag must be reset afterwards so later in-process loads stay
MTP-free unless opted in.
"""

import types

import fusion_mlx.cli_convert as cc
from fusion_mlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active


def test_flag_activates_mtp_during_convert_and_resets(monkeypatch, tmp_path):
    seen = {}
    calls = []

    def fake_run_convert(hf_path, **kwargs):
        seen["active"] = is_mtp_active()
        calls.append(hf_path)
        return kwargs["mlx_path"]

    monkeypatch.setattr(cc, "_run_convert", fake_run_convert)
    monkeypatch.setattr(
        cc,
        "_activate_mtp_for_convert",
        lambda: set_mtp_active(True),
    )
    monkeypatch.setattr("fusion_mlx.model_aliases.resolve_model", lambda m: m)

    args = types.SimpleNamespace(
        model="dummy/model",
        out=str(tmp_path / "out"),
        quant_bits=4,
        quant_group_size=64,
        quant_mode="affine",
        dtype=None,
        upload_repo=None,
        dequantize=False,
        trust_remote_code=False,
        force=True,
        preserve_mtp=True,
    )
    rc = cc.convert_command(args)
    assert rc == 0
    assert seen["active"] is True, "MTP construction flag must be on during convert"
    assert is_mtp_active() is False, "flag must reset after convert"


def test_flag_off_keeps_mtp_inactive(monkeypatch, tmp_path):
    seen = {}

    def fake_run_convert(hf_path, **kwargs):
        seen["active"] = is_mtp_active()
        return kwargs["mlx_path"]

    monkeypatch.setattr(cc, "_run_convert", fake_run_convert)
    monkeypatch.setattr("fusion_mlx.model_aliases.resolve_model", lambda m: m)

    args = types.SimpleNamespace(
        model="dummy/model",
        out=str(tmp_path / "out"),
        quant_bits=4,
        quant_group_size=64,
        quant_mode="affine",
        dtype=None,
        upload_repo=None,
        dequantize=False,
        trust_remote_code=False,
        force=True,
        preserve_mtp=False,
    )
    rc = cc.convert_command(args)
    assert rc == 0
    assert seen["active"] is False


def test_dequantize_ignores_preserve_mtp(monkeypatch, tmp_path):
    seen = {}

    def fake_run_convert(hf_path, **kwargs):
        seen["active"] = is_mtp_active()
        return kwargs["mlx_path"]

    monkeypatch.setattr(cc, "_run_convert", fake_run_convert)
    monkeypatch.setattr("fusion_mlx.model_aliases.resolve_model", lambda m: m)

    args = types.SimpleNamespace(
        model="dummy/model",
        out=str(tmp_path / "out"),
        quant_bits=None,
        quant_group_size=64,
        quant_mode="affine",
        dtype=None,
        upload_repo=None,
        dequantize=True,
        trust_remote_code=False,
        force=True,
        preserve_mtp=True,
    )
    rc = cc.convert_command(args)
    assert rc == 0
    assert seen["active"] is False, "dequantize path must not touch the MTP flag"


def test_reset_on_convert_failure(monkeypatch, tmp_path):
    def fake_run_convert(hf_path, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(cc, "_run_convert", fake_run_convert)
    monkeypatch.setattr(
        cc,
        "_activate_mtp_for_convert",
        lambda: set_mtp_active(True),
    )
    monkeypatch.setattr("fusion_mlx.model_aliases.resolve_model", lambda m: m)

    args = types.SimpleNamespace(
        model="dummy/model",
        out=str(tmp_path / "out"),
        quant_bits=4,
        quant_group_size=64,
        quant_mode="affine",
        dtype=None,
        upload_repo=None,
        dequantize=False,
        trust_remote_code=False,
        force=True,
        preserve_mtp=True,
    )
    rc = cc.convert_command(args)
    assert rc == 1
    assert is_mtp_active() is False, "flag must reset even when convert fails"
