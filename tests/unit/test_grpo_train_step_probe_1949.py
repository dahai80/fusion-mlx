# SPDX-License-Identifier: Apache-2.0
"""#1949: GRPO train_step memory probes + enforcer fatal-grace coverage.

Regression: the #1877 in-iteration probe only ran inside the rollout token
loop. Ref-logprob scoring, gradient graph construction and the optimizer
eval allocate the bulk of a step's working set unprobed, and a pending
cooperative-abort request sat unread until the next iteration boundary —
after the enforcer had already fatal-exited the whole engine (the #1205
grace window only covered the fine-tune service, not GRPO).
"""

import pytest

import fusion_mlx.training.abort as ta
from fusion_mlx.training.grpo import GRPOConfig, GRPOTrainer


def _fake_free_gb(monkeypatch, gb):
    import psutil

    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("VM", (), {"available": gb * 2**30, "total": 128 * 2**30})(),
    )


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", raising=False)
    monkeypatch.delenv("FUSION_MLX_TRAIN_HARD_STOP_RSS_GB", raising=False)
    with ta._lock:
        ta._active.clear()
        ta._rss_strikes.clear()
    yield
    with ta._lock:
        ta._active.clear()
        ta._rss_strikes.clear()


def _make_trainer(job_id="job-1949"):
    tok = type(
        "T",
        (),
        {
            "eos_token_id": None,
            "decode": lambda self, ids: "x",
            "encode": lambda self, s: [1, 2, 3],
        },
    )()
    cfg = GRPOConfig(temperature=0.0, repetition_penalty=1.0)
    model = type(
        "M",
        (),
        {
            "parameters": lambda self: {},
            "trainable_parameters": lambda self: {},
            "update": lambda self, params: None,
        },
    )()
    return GRPOTrainer(
        model=model, tokenizer=tok, model_path="", config=cfg, job_id=job_id
    )


def _stub_step(trainer, monkeypatch, record):
    # Stub every phase around the two new probe sites; record when the
    # gradient graph would be built vs when the optimizer eval would run.
    import mlx.core as mx

    import fusion_mlx.training.grpo as gmod

    trainer._sample_completions = lambda prompt, group: [[1, 2]] * group
    trainer._compute_rewards = lambda prompt, comps: [1.0] * len(comps)
    trainer._advantages = lambda rewards: [0.0] * len(rewards)
    trainer._ref_logprob_detail = lambda prompt, comp: (0.0, [0.0] * len(comp))

    monkeypatch.setattr(
        ta, "check_generation_memory", lambda jid, floor=0.0: record.append("probe")
    )

    def _fake_value_and_grad(model, fn):
        def call(m, samples):
            record.append("graph")
            return (mx.array(0.0), mx.array(0.0)), None

        return call

    monkeypatch.setattr(gmod.nn, "value_and_grad", _fake_value_and_grad)
    monkeypatch.setattr(trainer.optimizer, "update", lambda *a: None)
    monkeypatch.setattr(
        gmod, "_eval_train_step", lambda *a: record.append("eval") or None
    )


class TestTrainStepProbes:
    def test_probe_before_graph_and_before_eval(self, monkeypatch):
        record = []
        trainer = _make_trainer()
        _stub_step(trainer, monkeypatch, record)
        trainer.train_step(["p"])
        # Exactly two in-step probes: one after sample collection / before
        # the gradient graph, one after optimizer.update / before the eval.
        assert record == ["probe", "graph", "probe", "eval"]

    def test_pending_abort_lands_before_gradient_graph(self, monkeypatch):
        # A cooperative-abort requested mid-step must raise at the new probe
        # instead of waiting for the next iteration boundary.
        record = []
        trainer = _make_trainer()
        _stub_step(trainer, monkeypatch, record)
        monkeypatch.setattr(
            ta,
            "check_generation_memory",
            lambda jid, floor=0.0: ta.check_abort(jid),
        )
        ta.register_job(trainer.job_id, "grpo")
        ta.request_abort(trainer.job_id, "#1949 test abort")
        try:
            with pytest.raises(ta.TrainingAbortedError, match="#1949 test abort"):
                trainer.train_step(["p"])
            assert "graph" not in record, "gradient graph must not build post-abort"
        finally:
            ta.deregister_job(trainer.job_id)

    def test_floor_breach_between_update_and_eval_aborts(self, monkeypatch):
        from fusion_mlx.training.abort import (
            check_generation_memory as real_probe,
        )

        record = []
        trainer = _make_trainer()
        _stub_step(trainer, monkeypatch, record)
        monkeypatch.setattr(
            ta,
            "check_generation_memory",
            lambda jid, floor=0.0: real_probe(jid, floor),
        )
        _fake_free_gb(monkeypatch, 0.5)
        with pytest.raises(ta.TrainingAbortedError, match="#1877"):
            trainer.train_step(["p"])
        assert "eval" not in record, "optimizer eval must not run past the breach"


class TestEnforcerGraceCoversRegistryJobs:
    # #1949: the #1205 fatal-grace window only consulted the fine-tune
    # service; a running GRPO job got no grace, so fatal-exit raced the
    # cooperative abort flag and killed the engine. Registry jobs must now
    # defer fatal-exit and be marked cancelled pre-exit.

    def test_grace_and_pre_exit_mark(self, monkeypatch, tmp_path):
        from fusion_mlx.admin import fine_tune_route
        from fusion_mlx.pool import memory_enforcer as me
        from fusion_mlx.training import grpo_service as gsvc
        from fusion_mlx.training.service import JobStatus
        from fusion_mlx.utils import fatal as fatal_mod

        monkeypatch.setattr(gsvc, "ADAPTER_BASE_DIR", tmp_path)
        svc = gsvc.GRPOService()
        job_ctor = gsvc.GRPOJob
        job = job_ctor(job_id="gj", model_id="m")
        job.status = JobStatus.RUNNING
        svc._jobs["gj"] = job
        monkeypatch.setattr(fine_tune_route, "_grpo_service", svc, raising=False)
        monkeypatch.setattr(me, "_fine_tune_service_if_running", lambda: None)

        ta.register_job("gj", "grpo")
        try:
            enforcer = me.ProcessMemoryEnforcer.__new__(me.ProcessMemoryEnforcer)
            enforcer._unrecoverable_polls = 0
            enforcer._drain_flipped = False
            enforcer._training_grace_logged = False
            exited = []
            monkeypatch.setattr(
                fatal_mod, "fatal_exit", lambda reason: exited.append(reason)
            )
            threshold = (
                me._UNRECOVERABLE_POLL_THRESHOLD
                + me._UNRECOVERABLE_FATAL_THRESHOLD
                + me._TRAINING_GRACE_POLLS
            )
            for _ in range(threshold + 5):
                enforcer._unrecoverable_polls += 1
                enforcer._maybe_escalate_unrecoverable(1, 2)
            assert exited, "fatal_exit must fire after the grace window"
            fatal_mod._run_fatal_hooks()
            assert job.status == JobStatus.CANCELLED
            assert job.terminal is True
        finally:
            ta.deregister_job("gj")
            if getattr(fine_tune_route, "_grpo_service", None) is svc:
                fine_tune_route._grpo_service = None

    def test_interrupt_active_jobs_marks_and_persists(self, monkeypatch, tmp_path):
        from fusion_mlx.training import grpo_service as gsvc
        from fusion_mlx.training.service import JobStatus

        monkeypatch.setattr(gsvc, "ADAPTER_BASE_DIR", tmp_path)
        svc = gsvc.GRPOService()
        running = gsvc.GRPOJob(job_id="r1", model_id="m")
        running.status = JobStatus.RUNNING
        queued = gsvc.GRPOJob(job_id="q1", model_id="m")
        svc._jobs["r1"] = running
        svc._jobs["q1"] = queued
        svc._current_job_id = "r1"
        assert svc.interrupt_active_jobs() == 1
        assert running.status == JobStatus.CANCELLED
        assert running.terminal is True
        assert svc._current_job_id is None
        # Queued job untouched — no queue pull during pre-exit marking.
        assert queued.status == JobStatus.QUEUED
        assert (tmp_path / "grpo_jobs.json").exists()
