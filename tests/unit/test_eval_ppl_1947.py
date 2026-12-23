# SPDX-License-Identifier: Apache-2.0
# #1914 part 3 (#1947): ppl eval + quant-variant discovery contracts.

import json
import math
from unittest.mock import patch

import mlx.core as mx
import pytest

from fusion_mlx import eval_ppl
from fusion_mlx.eval_ppl import (
    _BUILTIN_DATASET_LABEL,
    compute_ppl,
    discover_quant_variants,
    load_dataset_text,
)


class _StubTokenizer:
    def encode(self, text):
        # Deterministic stream; 512 tokens = 8 full 64-token windows for
        # the 4000-char fixture, so the trailing window is never partial.
        return [(i * 7 + 3) % 100 for i in range(min(len(text) // 4, 512))]


def test_uniform_logits_give_ppl_equal_to_vocab():
    # log_softmax over uniform logits = -log(V) everywhere, so the mean
    # NLL must be exactly log(V) and ppl exactly V — checks the whole
    # window/sum/exp pipeline on controlled math.
    vocab = 100
    model = lambda src: mx.zeros((1, src.shape[1], vocab))
    out = compute_ppl(model, _StubTokenizer(), "x" * 4000, window=64)
    # 512 ids → 8 windows of 65 (window+1 lookahead); the trailing window
    # holds 64 ids = 63 targets, so 7*64 + 63 = 511 evaluated tokens.
    assert out["windows"] == 8
    assert out["tokens_evaluated"] == 511
    assert out["nll_per_token"] == pytest.approx(math.log(vocab), abs=1e-5)
    assert out["ppl"] == pytest.approx(float(vocab), rel=1e-4)


def test_dataset_default_and_override(tmp_path):
    text, label = load_dataset_text(None)
    assert label == _BUILTIN_DATASET_LABEL
    assert len(text) > 100000  # vendored prefix is ~300k chars

    p = tmp_path / "custom.txt"
    p.write_text("hello world dataset")
    text2, label2 = load_dataset_text(str(p))
    assert text2 == "hello world dataset"
    assert label2 == f"path:{p}"


def test_dataset_too_short_raises():
    with pytest.raises(ValueError):
        compute_ppl(lambda s: s, _StubTokenizer(), "ab")


def test_quant_variant_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_ppl, "_MODELS_ROOT", tmp_path)
    base = "Qwen3-0.6B"
    # Quantized variant.
    q = tmp_path / f"{base}-4bit-fused"
    q.mkdir()
    (q / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64}})
    )
    # Unquantized sibling.
    b = tmp_path / f"org--{base}"
    b.mkdir()
    (b / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    # Broken config must be skipped, not fatal.
    bad = tmp_path / f"{base}-8bit"
    bad.mkdir()
    (bad / "config.json").write_text("{not json")
    # Non-matching stem must be excluded.
    other = tmp_path / "BAAI--bge-reranker-v2-m3"
    other.mkdir()
    (other / "config.json").write_text("{}")

    variants = discover_quant_variants(f"{base}-4bit-fused")
    names = {v["name"] for v in variants}
    assert names == {f"{base}-4bit-fused", f"org--{base}"}
    quant = next(v for v in variants if v["quantized"])
    assert quant["bits"] == 4
    assert quant["group_size"] == 64
    bare = next(v for v in variants if not v["quantized"])
    assert bare["quantized"] is False


def test_compute_ppl_reports_each_completed_window():
    steps = []
    compute_ppl(
        lambda src: mx.zeros((1, src.shape[1], 100)),
        _StubTokenizer(),
        "x" * 4000,
        window=64,
        max_windows=2,
        progress_callback=steps.append,
    )
    assert steps == [1, 2]


async def test_ppl_endpoint_plumbing(tmp_path, monkeypatch):
    # Endpoint contract: lease acquired + released, weights really loaded
    # via mlx_lm.load, dataset labeled, counters surfaced.
    from fusion_mlx.admin import eval_jobs, eval_route
    from fusion_mlx.admin.memory_lease import MANAGER

    service = eval_jobs.EvalJobService(
        store_path=tmp_path / "eval-jobs.json", worker=eval_jobs.run_ppl_worker
    )
    eval_jobs.set_eval_job_service(service)
    try:
        fake_model = lambda src: mx.zeros((1, src.shape[1], 100))
        fake_tok = _StubTokenizer()
        with patch("mlx_lm.load", return_value=(fake_model, fake_tok)) as fake_load:
            resp = await eval_route.run_ppl_eval(
                eval_route.PplEvalRequest(
                    model="Qwen3-0.6B-4bit-fused",
                    max_windows=2,
                    window=64,
                    lease_gb=1.0,
                ),
                is_admin=True,
            )
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)
    assert fake_load.called
    assert fake_load.call_args[0][0] == "Qwen3-0.6B-4bit-fused"
    assert resp["model"] == "Qwen3-0.6B-4bit-fused"
    assert resp["dataset"] == _BUILTIN_DATASET_LABEL
    assert resp["windows"] == 2
    assert resp["lease_id"]
    # Lease released in the finally path.
    assert MANAGER.leases_for_job(resp["job_id"]) == []


async def test_ppl_endpoint_denied_lease_propagates_503(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from fusion_mlx.admin import eval_jobs, eval_route

    class _DeniedManager:
        def acquire(self, *args, **kwargs):
            raise eval_route.LeaseDenied(
                status_code=503, detail={"error": "insufficient_memory"}
            )

        def release(self, lease_id):
            return True

    service = eval_jobs.EvalJobService(
        store_path=tmp_path / "eval-jobs.json",
        worker=eval_jobs.run_ppl_worker,
        manager=_DeniedManager(),
    )
    eval_jobs.set_eval_job_service(service)
    try:
        with pytest.raises(HTTPException) as exc:
            await eval_route.run_ppl_eval(
                eval_route.PplEvalRequest(model="m", lease_gb=1.0),
                is_admin=True,
            )
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)
    assert exc.value.status_code == 503
    assert exc.value.detail == {"error": "insufficient_memory"}
