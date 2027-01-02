from pathlib import Path


class TestMergeBaseResolution:
    def test_local_dir_passes_through(self, tmp_path, monkeypatch):
        from fusion_mlx.api import convert_routes

        monkeypatch.setattr(convert_routes, "_merge_base_local_candidates", lambda: [])
        assert convert_routes._resolve_merge_base(str(tmp_path)) == str(tmp_path)

    def test_bare_id_resolves_under_allowed_model_dirs(self, tmp_path, monkeypatch):
        from fusion_mlx.api import convert_routes

        models_dir = tmp_path / "models"
        model_dir = models_dir / "My-Model-4bit"
        model_dir.mkdir(parents=True)
        monkeypatch.setattr(
            convert_routes,
            "_merge_base_local_candidates",
            lambda: [models_dir],
        )
        resolved = convert_routes._resolve_merge_base("My-Model-4bit")
        assert Path(resolved).is_dir()
        assert Path(resolved).name == "My-Model-4bit"

    def test_unknown_name_returns_original_for_hf_path(self, tmp_path, monkeypatch):
        from fusion_mlx.api import convert_routes

        monkeypatch.setattr(
            convert_routes, "_merge_base_local_candidates", lambda: [tmp_path]
        )
        assert (
            convert_routes._resolve_merge_base("mlx-community/Qwen3-0.6B-4bit")
            == "mlx-community/Qwen3-0.6B-4bit"
        )

    def test_first_matching_dir_wins(self, tmp_path, monkeypatch):
        from fusion_mlx.api import convert_routes

        d1 = tmp_path / "a"
        d2 = tmp_path / "b"
        want = d1 / "M"
        want.mkdir(parents=True)
        (d2 / "M").mkdir(parents=True)
        monkeypatch.setattr(
            convert_routes,
            "_merge_base_local_candidates",
            lambda: [d1, d2],
        )
        assert Path(convert_routes._resolve_merge_base("M")) == want

    def test_merge_route_uses_resolver(self):
        # Pin: the merge-adapter route must resolve the base through
        # _resolve_merge_base so bare model ids discovered under
        # <models> dirs become local paths before mlx_lm.load.
        import inspect

        from fusion_mlx.api import convert_routes

        src = inspect.getsource(convert_routes.merge_adapter)
        assert "_resolve_merge_base(resolve_model(" in src


class TestMergePreloadPatches:
    def test_run_merge_sync_applies_preload_patches_before_load(self, monkeypatch):
        import mlx_lm.utils

        from fusion_mlx.api import convert_routes

        calls = []

        def fake_patches(path):
            calls.append(("patches", path))

        def fake_load(*args, **kwargs):
            calls.append(("load", args[0], kwargs))
            raise RuntimeError("stop before real load")

        monkeypatch.setattr(
            "fusion_mlx.utils.model_loading.maybe_apply_pre_load_patches",
            fake_patches,
        )
        monkeypatch.setattr(mlx_lm.utils, "load", fake_load)

        try:
            convert_routes._run_merge_sync(
                "/tmp/fake-base", "/tmp/fake-adapter", "/tmp/fake-out", False, None
            )
        except RuntimeError as exc:
            assert "stop before real load" in str(exc)

        assert calls[0] == ("patches", "/tmp/fake-base")
        assert calls[1][0] == "load" and calls[1][1] == "/tmp/fake-base"
        # Worker thread cannot run the transformers trust-remote-code SIGALRM
        # prompt; the merge load must opt in explicitly like the serving path.
        assert calls[1][2].get("tokenizer_config", {}).get("trust_remote_code") is True


class TestMergeLastkvAuxWeights:
    def test_copies_lastkv_alphas_from_base_dir(self, tmp_path):
        import shutil as _shutil

        from fusion_mlx.api.convert_routes import _copy_lastkv_aux_weights

        base = tmp_path / "base"
        out = tmp_path / "out"
        base.mkdir()
        out.mkdir()
        (base / "lastkv_alphas.safetensors").write_bytes(b"alphas")
        config = {"lastkv_alphas_path": "lastkv_alphas.safetensors"}

        _copy_lastkv_aux_weights(str(base), config, out)

        assert (out / "lastkv_alphas.safetensors").read_bytes() == b"alphas"
        assert _shutil
        assert config["lastkv_alphas_path"] == "lastkv_alphas.safetensors"

    def test_noop_without_lastkv_key(self, tmp_path):
        from fusion_mlx.api.convert_routes import _copy_lastkv_aux_weights

        base = tmp_path / "base"
        out = tmp_path / "out"
        base.mkdir()
        out.mkdir()

        _copy_lastkv_aux_weights(str(base), {}, out)

        assert list(out.iterdir()) == []

    def test_warns_and_skips_when_base_file_missing(self, tmp_path):
        from fusion_mlx.api.convert_routes import _copy_lastkv_aux_weights

        base = tmp_path / "base"
        out = tmp_path / "out"
        base.mkdir()
        out.mkdir()
        config = {"lastkv_alphas_path": "lastkv_alphas.safetensors"}

        _copy_lastkv_aux_weights(str(base), config, out)

        assert list(out.iterdir()) == []
