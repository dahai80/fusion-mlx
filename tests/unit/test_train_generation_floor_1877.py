# SPDX-License-Identifier: Apache-2.0
# #1877: in-iteration generation memory floor. The #1480 enforcer only
# reacts between training iterations; a GRPO rollout (group_size x
# max_completion_len tokens) can drive the host to 0% free mid-iteration
# and swap-thrash the box. The probe runs inside the token loop and aborts
# cooperatively before host-level damage.

import pytest

from fusion_mlx.training import abort as ta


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


def _fake_free_gb(monkeypatch, gb):
    import psutil

    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("VM", (), {"available": gb * 2**30, "total": 128 * 2**30})(),
    )


class TestFloorResolution:
    def test_config_override_wins(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", "2.0")
        assert ta.generation_free_floor_gb(8.0) == 8.0

    def test_env_value(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", "6.5")
        assert ta.generation_free_floor_gb() == 6.5

    def test_env_zero_opts_out(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", "0")
        assert ta.generation_free_floor_gb() == 0.0

    def test_env_invalid_disables_with_warning(self, monkeypatch, caplog):
        monkeypatch.setenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", "abc")
        with caplog.at_level("WARNING"):
            assert ta.generation_free_floor_gb() == 0.0
        assert "FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB" in caplog.text

    def test_auto_floor_at_least_4gb(self, monkeypatch):
        # #2071: 4GB cap applies on workstation-class hosts; pin the host
        # size so the assertion holds on small CI runners too.
        _fake_free_gb(monkeypatch, 100.0)
        assert ta.generation_free_floor_gb() >= 4.0


class TestCheckGenerationMemory:
    def test_below_floor_raises(self, monkeypatch):
        _fake_free_gb(monkeypatch, 1.0)
        with pytest.raises(ta.TrainingAbortedError) as ei:
            ta.check_generation_memory("job-1")
        assert "#1877" in str(ei.value)

    def test_above_floor_no_raise(self, monkeypatch):
        _fake_free_gb(monkeypatch, 64.0)
        ta.check_generation_memory("job-1")

    def test_disabled_never_raises(self, monkeypatch):
        _fake_free_gb(monkeypatch, 0.0)
        monkeypatch.setenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", "0")
        ta.check_generation_memory("job-1")

    def test_config_floor_used_over_env(self, monkeypatch):
        _fake_free_gb(monkeypatch, 5.0)
        monkeypatch.setenv("FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB", "2.0")
        with pytest.raises(ta.TrainingAbortedError):
            ta.check_generation_memory("job-1", floor_gb=8.0)

    def test_requested_abort_lands_mid_generation(self, monkeypatch):
        _fake_free_gb(monkeypatch, 64.0)
        ta.register_job("job-9", "grpo")
        ta.request_abort("job-9", "operator cancel")
        with pytest.raises(ta.TrainingAbortedError, match="operator cancel"):
            ta.check_generation_memory("job-9")


class TestRolloutProbeWiring:
    def _trainer(self, config, job_id="job-77"):
        from fusion_mlx.training.grpo import GRPOTrainer

        tok = type("T", (), {"eos_token_id": None})()
        return GRPOTrainer(
            model=None, tokenizer=tok, model_path="", config=config, job_id=job_id
        )

    def _fake_generate_step(self, monkeypatch, n_tokens):
        # NOTE: `import mlx_lm.generate` binds the re-exported generate
        # FUNCTION (shadows the submodule, same trap grpo_service.py:377
        # documents) — resolve the real module via importlib.
        import importlib

        mod = importlib.import_module("mlx_lm.generate")
        calls = {"n": 0}

        def step(prompt_arr, model, max_tokens, sampler=None, logits_processors=None):
            for i in range(max_tokens):
                calls["n"] += 1
                yield i, None

        monkeypatch.setattr(mod, "generate_step", step)
        return calls

    def test_probe_fires_every_64_tokens(self, monkeypatch):
        from fusion_mlx.training.grpo import GRPOConfig

        self._fake_generate_step(monkeypatch, 200)
        seen = []
        monkeypatch.setattr(
            ta, "check_generation_memory", lambda jid, floor=0.0: seen.append(jid)
        )
        cfg = GRPOConfig(
            temperature=0.0, repetition_penalty=1.0, max_completion_len=200
        )
        completions = self._trainer(cfg)._sample_completions([1, 2, 3], group_size=1)
        assert len(completions[0]) == 200
        # 200 tokens / 64 cadence = 3 probes, all carrying the job id.
        assert seen == ["job-77"] * 3

    def test_floor_breach_inside_rollout_aborts(self, monkeypatch):
        from fusion_mlx.training.grpo import GRPOConfig

        self._fake_generate_step(monkeypatch, 200)
        _fake_free_gb(monkeypatch, 0.5)
        cfg = GRPOConfig(
            temperature=0.0,
            repetition_penalty=1.0,
            max_completion_len=200,
            generation_free_floor_gb=4.0,
        )
        with pytest.raises(ta.TrainingAbortedError, match="#1877"):
            self._trainer(cfg)._sample_completions([1, 2, 3], group_size=1)
