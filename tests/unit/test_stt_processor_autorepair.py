# SPDX-License-Identifier: Apache-2.0
"""Whisper processor auto-repair for STT engines (follow-up to #668).

mlx-audio 0.6.x requires WhisperProcessor files (preprocessor_config.json
+ tokenizer files) in the checkpoint directory, but every mlx-community
whisper repo ships only config/weights — the processor load fails and
`get_tokenizer()` raises on every transcription (upstream: Neywa-Labs/
mlx-audio#1385). The engine repairs this deterministically: fetch the
processor files from the mapped openai/whisper-* upstream into the local
checkpoint dir before load.
"""

from unittest.mock import patch

import pytest

from fusion_mlx.engines.stt import (
    _UPSTREAM_PROCESSOR_FILES,
    _upstream_whisper_repo,
    ensure_whisper_processor_files,
)


class TestUpstreamMapping:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("mlx-community/whisper-tiny.en-mlx-q4", "openai/whisper-tiny.en"),
            ("mlx-community/whisper-tiny.en-mlx", "openai/whisper-tiny.en"),
            ("openai/whisper-tiny", "openai/whisper-tiny"),
            ("mlx-community/whisper-large-v3-turbo", "openai/whisper-large-v3-turbo"),
            (
                "mlx-community/whisper-large-v3-turbo-q4",
                "openai/whisper-large-v3-turbo",
            ),
            ("mlx-community/whisper-base.en-mlx", "openai/whisper-base.en"),
        ],
    )
    def test_known_mappings(self, name, expected):
        assert _upstream_whisper_repo(name) == expected

    @pytest.mark.parametrize(
        "name",
        [
            "mlx-community/whisper-custom-x",
            "qwen/qwen2-audio",
            "whisper",
            "mlx-community/kitten-tts-nano",
        ],
    )
    def test_unknown_shapes_refuse_to_guess(self, name):
        assert _upstream_whisper_repo(name) is None


class TestEnsureProcessorFiles:
    def _model_path(self, tmp_path, files):
        for f in files:
            (tmp_path / f).write_text("{}")
        return tmp_path

    def test_noop_when_all_files_present(self, tmp_path):
        self._model_path(tmp_path, list(_UPSTREAM_PROCESSOR_FILES))
        with patch("fusion_mlx.engines.stt.hf_hub_download") as dl:
            ensure_whisper_processor_files(
                "mlx-community/whisper-tiny.en-mlx", tmp_path
            )
        dl.assert_not_called()

    def test_downloads_mapped_files_when_missing(self, tmp_path):
        calls = []

        def fake_download(repo_id, filename, local_dir, repo_type):
            calls.append((repo_id, filename, local_dir, repo_type))
            return str(local_dir / filename)

        with (
            patch("fusion_mlx.engines.stt.get_model_path", return_value=tmp_path),
            patch("fusion_mlx.engines.stt.hf_hub_download", side_effect=fake_download),
        ):
            ensure_whisper_processor_files(
                "mlx-community/whisper-tiny.en-mlx-q4", tmp_path
            )
        repos = {c[0] for c in calls}
        assert repos == {"openai/whisper-tiny.en"}
        names = {c[1] for c in calls}
        assert names == set(_UPSTREAM_PROCESSOR_FILES)
        assert all(c[3] == "model" for c in calls)
        assert all(c[2] == tmp_path for c in calls)

    def test_non_whisper_name_never_downloads(self, tmp_path):
        with (
            patch("fusion_mlx.engines.stt.get_model_path", return_value=tmp_path),
            patch("fusion_mlx.engines.stt.hf_hub_download") as dl,
        ):
            ensure_whisper_processor_files("qwen/qwen2-audio", tmp_path)
        dl.assert_not_called()

    def test_hub_failure_is_logged_not_fatal(self, tmp_path, caplog):
        with (
            patch("fusion_mlx.engines.stt.get_model_path", return_value=tmp_path),
            patch(
                "fusion_mlx.engines.stt.hf_hub_download",
                side_effect=OSError("mirror down"),
            ),
            caplog.at_level("WARNING"),
        ):
            ensure_whisper_processor_files(
                "mlx-community/whisper-tiny.en-mlx", tmp_path
            )
        assert any("whisper" in r.message.lower() for r in caplog.records)

    def test_existing_files_skipped_individually(self, tmp_path):
        (tmp_path / "preprocessor_config.json").write_text("{}")
        calls = []

        def fake_download(repo_id, filename, local_dir, repo_type):
            calls.append(filename)
            return str(local_dir / filename)

        with (
            patch("fusion_mlx.engines.stt.get_model_path", return_value=tmp_path),
            patch("fusion_mlx.engines.stt.hf_hub_download", side_effect=fake_download),
        ):
            ensure_whisper_processor_files(
                "mlx-community/whisper-tiny.en-mlx", tmp_path
            )
        assert "preprocessor_config.json" not in calls
        assert len(calls) == len(_UPSTREAM_PROCESSOR_FILES) - 1
