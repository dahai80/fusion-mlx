import inspect
from types import SimpleNamespace

import pytest


class TestTrainingPreloadPatches:
    def test_execute_training_core_applies_preload_patches(self, monkeypatch, tmp_path):
        # Training loads via mlx_lm.utils.load directly (thread path AND
        # spawned child share execute_training_core), so vendored model
        # registrations (qwen4_moe / qwen4_exp) never happen and load fails
        # with "Model type qwen4_moe not supported." The core must run the
        # same pre-load patch dispatch the serving path uses, BEFORE load.
        import fusion_mlx.training.service as svc
        import fusion_mlx.utils.model_loading as ml

        calls = []

        def fake_preload(model_name, model_settings=None, for_vlm=False):
            calls.append(("preload", model_name))

        def fake_load(model_path, **kwargs):
            calls.append(("load", model_path))
            raise RuntimeError("stop before real load")

        monkeypatch.setattr(ml, "maybe_apply_pre_load_patches", fake_preload)
        monkeypatch.setattr("mlx_lm.utils.load", fake_load)

        cfg = SimpleNamespace(
            validate=lambda: None,
            fine_tune_type="lora",
            quant_bits=4,
            quantize_base=False,
            batch_size=1,
            iters=1,
            val_batches=0,
            steps_per_report=1,
            steps_per_eval=0,
            steps_per_save=0,
            max_seq_length=64,
            grad_checkpoint=True,
            gradient_checkpointing=True,
            grad_accumulation_steps=1,
            lora_rank=8,
            lora_layers=4,
            lora_scale=1.0,
            use_dora=False,
            learning_rate=1e-4,
            lr_schedule=None,
            optimizer="adamw",
            weight_decay=0.0,
            seed=0,
            data_path=str(tmp_path),
            to_mlx_args=lambda **kw: SimpleNamespace(**kw),
        )
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with pytest.raises(RuntimeError, match="stop before real load"):
            svc.execute_training_core(
                cfg=cfg,
                model_path=str(model_dir),
                dataset_path=str(tmp_path),
                adapter_path=str(tmp_path / "adapter"),
                callback=lambda event: None,
            )

        kinds = [c[0] for c in calls]
        assert "preload" in kinds, "pre-load patches never ran in training path"
        assert kinds.index("preload") < kinds.index("load"), (
            "pre-load patches must run BEFORE mlx_lm load"
        )
        assert calls[kinds.index("preload")][1] == str(model_dir)

    def test_both_execution_modes_share_core(self):
        # The spawned child (execute_training_spec) and the thread path must
        # both route through execute_training_core so the fix covers both.
        import fusion_mlx.training.service as svc

        assert "execute_training_core" in inspect.getsource(svc.execute_training_spec)
        assert "execute_training_core" in inspect.getsource(
            svc.FineTuneService._run_training_thread
        )
