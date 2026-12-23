# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import pytest

_BENCH_PATH = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "mixed_prefill_decode_bench.py"
)


def _load_bench_module():
    spec = importlib.util.spec_from_file_location(
        "mixed_prefill_decode_bench", _BENCH_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metric_family_delta_sums_across_engine_labels():
    module = _load_bench_module()
    delta = {
        'fusion_mlx_sched_mixed_merges_total{engine="a"}': 5.0,
        'fusion_mlx_sched_mixed_merges_total{engine="/path/a"}': 7.0,
        'fusion_mlx_sched_decode_steps_total{engine="a"}': 100.0,
    }
    assert (
        module._metric_family_delta(delta, "fusion_mlx_sched_mixed_merges_total")
        == 12.0
    )


def test_metric_family_delta_handles_bare_and_missing_keys():
    module = _load_bench_module()
    assert module._metric_family_delta({}, "fusion_mlx_sched_mixed_merges_total") == 0.0
    assert (
        module._metric_family_delta(
            {"fusion_mlx_sched_mixed_merges_total": 3.0},
            "fusion_mlx_sched_mixed_merges_total",
        )
        == 3.0
    )


def _run_record(arm: str, mixed_delta: float) -> dict:
    token_events = [{"token_id": 1, "relative_s": 0.0}]
    return {
        "iteration": 0,
        "arm": arm,
        "decode": {
            "finish_reason": "length",
            "error": None,
            "output": "x",
            "token_events": token_events,
        },
        "long": {
            "finish_reason": "length",
            "error": None,
            "output": "y",
            "token_events": token_events,
        },
        "scheduler_metric_delta": {
            'fusion_mlx_sched_mixed_merges_total{engine="a"}': mixed_delta,
        },
    }


def test_validate_runs_accepts_labeled_mixed_step_delta():
    module = _load_bench_module()
    records = {
        "iterations": 1,
        "runs": [
            _run_record("mixed", 5.0),
            _run_record("sequential", 0.0),
        ],
    }
    module._validate_runs(records)


def test_validate_runs_rejects_zero_mixed_merge_delta():
    module = _load_bench_module()
    records = {
        "iterations": 1,
        "runs": [
            _run_record("mixed", 0.0),
            _run_record("sequential", 0.0),
        ],
    }
    with pytest.raises(RuntimeError, match="no mixed merged forwards"):
        module._validate_runs(records)


def _divergent_pair() -> dict:
    mixed = _run_record("mixed", 5.0)
    sequential = _run_record("sequential", 0.0)
    mixed["decode"]["token_events"] = [
        {"token_id": t, "relative_s": 0.0} for t in (311, 264, 3681, 421, 4714)
    ]
    sequential["decode"]["token_events"] = [
        {"token_id": t, "relative_s": 0.0} for t in (311, 3681, 421, 4714)
    ]
    mixed["decode"]["output"] = "to a previous version"
    sequential["decode"]["output"] = "to previous version"
    return {"iterations": 1, "runs": [mixed, sequential]}


def test_validate_runs_records_cross_arm_near_tie_divergence():
    module = _load_bench_module()
    records = _divergent_pair()
    module._validate_runs(records)
    divergences = records["greedy_divergences"]
    assert len(divergences) == 1
    entry = divergences[0]
    assert entry["iteration"] == 0
    assert entry["kind"] == "decode"
    assert entry["first_divergence_index"] == 1
    assert entry["mixed_tokens"] == [311, 264, 3681, 421, 4714]
    assert entry["sequential_tokens"] == [311, 3681, 421, 4714]


def test_validate_runs_still_rejects_structural_mismatch():
    import pytest

    module = _load_bench_module()
    records = _divergent_pair()
    records["runs"][0]["decode"]["finish_reason"] = "stop"
    with pytest.raises(RuntimeError, match="unexpected finish"):
        module._validate_runs(records)


def test_metric_family_delta_collapses_duplicate_engine_labels():
    module = _load_bench_module()
    delta = {
        'fusion_mlx_sched_mixed_merges_total{engine="model-id"}': 5.0,
        'fusion_mlx_sched_mixed_merges_total{engine="/path/snapshot"}': 5.0,
        'fusion_mlx_sched_decode_steps_total{engine="model-id"}': 122.0,
        'fusion_mlx_sched_decode_steps_total{engine="/path/snapshot"}': 244.0,
    }
    assert (
        module._metric_family_delta(delta, "fusion_mlx_sched_mixed_merges_total") == 5.0
    )
    assert (
        module._metric_family_delta(delta, "fusion_mlx_sched_decode_steps_total")
        == 366.0
    )


def test_validate_runs_accepts_cost_gated_mixed_arm():
    module = _load_bench_module()
    mixed = _run_record("mixed", 0.0)
    mixed["scheduler_metric_delta"] = {
        'fusion_mlx_sched_mixed_declines_total{engine="a"}': 12.0,
        'fusion_mlx_sched_decode_steps_total{engine="a"}': 244.0,
    }
    records = {"iterations": 1, "runs": [mixed, _run_record("sequential", 0.0)]}
    module._validate_runs(records)


def test_validate_runs_accepts_sequential_control_with_expected_declines():
    # The sequential control arm latches _fusion_mixed_fallback=True, so the
    # scheduler declines every mixed evaluation ("fallback latch set"); the
    # declines counter counts those honestly. Only a nonzero mixed-steps
    # delta is a control leak.
    module = _load_bench_module()
    sequential = _run_record("sequential", 0.0)
    sequential["scheduler_metric_delta"] = {
        'fusion_mlx_sched_mixed_declines_total{engine="a"}': 129.0,
        'fusion_mlx_sched_decode_steps_total{engine="a"}': 244.0,
    }
    records = {"iterations": 1, "runs": [_run_record("mixed", 3.0), sequential]}
    module._validate_runs(records)


def test_validate_runs_rejects_sequential_control_with_mixed_merges():
    module = _load_bench_module()
    sequential = _run_record("sequential", 2.0)
    records = {"iterations": 1, "runs": [_run_record("mixed", 3.0), sequential]}
    with pytest.raises(RuntimeError, match="sequential control leaked"):
        module._validate_runs(records)


def test_validate_runs_rejects_mixed_arm_without_merges_or_declines():
    import pytest

    module = _load_bench_module()
    records = {
        "iterations": 1,
        "runs": [_run_record("mixed", 0.0), _run_record("sequential", 0.0)],
    }
    with pytest.raises(RuntimeError, match="no mixed merged forwards"):
        module._validate_runs(records)
