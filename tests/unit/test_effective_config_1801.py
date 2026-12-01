# SPDX-License-Identifier: Apache-2.0
import logging
import unittest
from unittest.mock import patch

from fusion_mlx.config import MemoryConfig, ServerConfig


class TestEffectiveConfigLog(unittest.TestCase):
    def _make_server(self, config):
        from fusion_mlx.server import Server

        server = Server.__new__(Server)
        server.config = config
        return server

    def test_log_effective_config_fields(self):
        config = ServerConfig()
        config.scheduler.chunked_prefill_tokens = 512
        config.scheduler.spec_decode = "auto"
        config.scheduler.kv_cache_turboquant = True
        config.scheduler.paged_ssd_cache_dir = "/tmp/ssd"
        config.memory = MemoryConfig(tier="balanced")
        server = self._make_server(config)
        with self.assertLogs("fusion_mlx.server", level=logging.INFO) as captured:
            server._log_effective_config()
        line = [r for r in captured.output if "Effective config:" in r][0]
        self.assertIn("chunked_prefill_tokens=512", line)
        self.assertIn("prefix_cache=True", line)
        self.assertIn("spec_decode=auto", line)
        self.assertIn("kv_turboquant=True", line)
        self.assertIn("paged_ssd=True", line)
        self.assertIn("memory_tier=balanced", line)

    def test_log_effective_config_headless_defaults(self):
        config = ServerConfig()
        config.memory = MemoryConfig(tier="safe")
        server = self._make_server(config)
        with self.assertLogs("fusion_mlx.server", level=logging.INFO) as captured:
            server._log_effective_config()
        line = [r for r in captured.output if "Effective config:" in r][0]
        self.assertIn("paged_ssd=False", line)
        self.assertIn("kv_turboquant=False", line)


class TestInkling2DrafterDiscoveryWarnings(unittest.TestCase):
    def _make_engine(self, model_name):
        from fusion_mlx.engines.batched import BatchedEngine

        engine = BatchedEngine.__new__(BatchedEngine)
        engine._model_name = model_name
        engine._model_settings = None
        return engine

    def test_unresolvable_path_warns_loudly(self):
        engine = self._make_engine("no/such/local-or-cache-model")
        with patch(
            "huggingface_hub.snapshot_download",
            side_effect=Exception("not a local dir and not in cache"),
        ):
            with self.assertLogs(
                "fusion_mlx.engines.batched", level=logging.WARNING
            ) as captured:
                result = engine._resolve_inkling2_dspark_path()
        self.assertIsNone(result)
        self.assertTrue(
            any("spec decode off" in r for r in captured.output),
            captured.output,
        )

    def test_local_dir_without_mtp_warns(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp)
            with patch(
                "fusion_mlx.speculative.inkling2.dspark_drafter."
                "bundled_inkling2_dspark_path",
                return_value=None,
            ):
                with self.assertLogs(
                    "fusion_mlx.engines.batched", level=logging.WARNING
                ) as captured:
                    result = engine._resolve_inkling2_dspark_path()
            self.assertIsNone(result)
            self.assertTrue(
                any("no bundled mtp.safetensors" in r for r in captured.output),
                captured.output,
            )
            self.assertTrue(Path(tmp).is_dir())


if __name__ == "__main__":
    unittest.main()
