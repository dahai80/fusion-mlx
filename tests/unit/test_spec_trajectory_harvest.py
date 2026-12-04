# SPDX-License-Identifier: Apache-2.0
# Opt-in trajectory harvest (M-S1 step 1): pure record builder + JSONL
# append semantics. Serving must never break on harvest failure.

import json

from fusion_mlx.speculative.inkling2.harvest import (
    append_harvest_record,
    build_harvest_record,
    harvest_dir,
)


def test_harvest_dir_unset_returns_none(monkeypatch):
    monkeypatch.delenv("FUSION_MLX_SPEC_HARVEST_PATH", raising=False)
    assert harvest_dir() is None


def test_harvest_dir_set_returns_path(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_MLX_SPEC_HARVEST_PATH", str(tmp_path))
    assert harvest_dir() == tmp_path


def test_build_record_separates_drafter_and_copier_cycles():
    cycles = [
        {"proposed": [10, 11, 12, 13], "accepted": 4, "copied": False},
        {"proposed": [20, 21, 22], "accepted": 1, "copied": True},
        {"proposed": [30, 31], "accepted": 0, "copied": False},
    ]
    rec = build_harvest_record([1, 2, 3], [10, 11, 12, 13, 20, 30], cycles)
    assert rec["n_cycles"] == 3
    assert rec["drafter_cycles"] == 2
    assert rec["proposed_total"] == 6
    assert rec["accepted_total"] == 4
    assert rec["prompt_ids"] == [1, 2, 3]
    assert rec["output_ids"][0] == 10


def test_append_writes_jsonl_and_is_fatal_free(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_MLX_SPEC_HARVEST_PATH", str(tmp_path))
    rec = build_harvest_record(
        [5], [6], [{"proposed": [6], "accepted": 1, "copied": False}]
    )
    assert append_harvest_record(rec) is True
    lines = (tmp_path / "trajectories.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["prompt_ids"] == [5]
    assert append_harvest_record(rec) is True
    assert len((tmp_path / "trajectories.jsonl").read_text().splitlines()) == 2


def test_append_disabled_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("FUSION_MLX_SPEC_HARVEST_PATH", raising=False)
    assert append_harvest_record({"x": 1}) is False


def test_append_oversized_record_dropped(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_MLX_SPEC_HARVEST_PATH", str(tmp_path))
    big = {"prompt_ids": [0] * (9 * 1024 * 1024)}
    assert append_harvest_record(big) is False
    assert not (tmp_path / "trajectories.jsonl").exists()
