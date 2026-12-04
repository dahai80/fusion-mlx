# SPDX-License-Identifier: Apache-2.0
"""trainer#151 contract: GRPOJob.to_dict() must include the events array.

The trainer's _JobEventCursor streams grpo_step rewards from the polled
`events` array. GRPOJob recorded events internally but to_dict() omitted
them, so the trainer-side reward_trajectory stayed permanently empty.
"""

from fusion_mlx.training.grpo_service import GRPOJob


def test_to_dict_includes_events():
    job = GRPOJob(job_id="j1", model_id="m")
    job.events.append({"type": "grpo_step", "iter": 0, "mean_reward": 1.0})
    d = job.to_dict()
    assert d["events"] == [{"type": "grpo_step", "iter": 0, "mean_reward": 1.0}]


def test_to_dict_events_defaults_empty():
    job = GRPOJob(job_id="j2", model_id="m")
    assert job.to_dict()["events"] == []


def test_to_dict_events_is_snapshot_copy():
    job = GRPOJob(job_id="j3", model_id="m")
    d = job.to_dict()
    job.events.append({"type": "done"})
    assert d["events"] == []


def test_events_survive_persist_reload_roundtrip(tmp_path, monkeypatch):
    # #1833: events were persisted (to_dict carried them) but _load_jobs
    # never restored them — a restart silently dropped the grpo_step
    # history and polling returned an empty events array.
    import fusion_mlx.training.grpo_service as gs

    monkeypatch.setattr(gs, "ADAPTER_BASE_DIR", tmp_path)
    svc = gs.GRPOService()
    job = gs.GRPOJob(job_id="jr1", model_id="m", status=gs.JobStatus.COMPLETED)
    job.events.append({"type": "grpo_step", "iter": 0, "mean_reward": 0.5})
    job.terminal = True
    svc._jobs[job.job_id] = job
    svc._persist_jobs()

    svc2 = gs.GRPOService()
    restored = svc2._jobs["jr1"]
    assert restored.events == [{"type": "grpo_step", "iter": 0, "mean_reward": 0.5}]
