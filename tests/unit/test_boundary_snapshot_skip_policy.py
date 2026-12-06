# SPDX-License-Identifier: Apache-2.0
"""Short-prompt boundary snapshot skip policy (#1879 follow-up).

Request-scoped snapshots for short prompts are almost pure waste: the
inference-thread extract plus a ~50MB writer item is usually cancelled by
cleanup_request before the writer lands it. The policy skips the snapshot
entirely when the prompt re-prefills cheaper than the pipeline costs.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

from fusion_mlx.config import SchedulerConfig
from fusion_mlx.scheduler import sched_boundary
from fusion_mlx.scheduler.sched_boundary import _boundary_snapshot_skip_short_prompt


def _req(prompt_tokens: int, request_id: str = "r1"):
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=list(range(prompt_tokens)),
        num_tokens=prompt_tokens,
    )


class TestSkipShortPromptGate:
    def test_threshold_zero_never_skips(self):
        self_like = SimpleNamespace(
            config=SimpleNamespace(boundary_snapshot_min_prompt_tokens=0)
        )
        assert _boundary_snapshot_skip_short_prompt(self_like, _req(10)) is False

    def test_none_request_not_skipped(self):
        self_like = SimpleNamespace(
            config=SimpleNamespace(boundary_snapshot_min_prompt_tokens=100)
        )
        assert _boundary_snapshot_skip_short_prompt(self_like, None) is False

    def test_short_prompt_skipped(self):
        self_like = SimpleNamespace(
            config=SimpleNamespace(boundary_snapshot_min_prompt_tokens=100)
        )
        assert _boundary_snapshot_skip_short_prompt(self_like, _req(50)) is True

    def test_long_prompt_not_skipped(self):
        self_like = SimpleNamespace(
            config=SimpleNamespace(boundary_snapshot_min_prompt_tokens=100)
        )
        assert _boundary_snapshot_skip_short_prompt(self_like, _req(100)) is False
        assert _boundary_snapshot_skip_short_prompt(self_like, _req(200)) is False

    def test_missing_prompt_ids_not_skipped(self):
        self_like = SimpleNamespace(
            config=SimpleNamespace(boundary_snapshot_min_prompt_tokens=100)
        )
        req = SimpleNamespace(request_id="r2", prompt_token_ids=None, num_tokens=64)
        assert _boundary_snapshot_skip_short_prompt(self_like, req) is False

    def test_config_without_field_not_skipped(self):
        # Bare config objects (older fakes) must keep current behavior.
        self_like = SimpleNamespace(config=SimpleNamespace())
        assert _boundary_snapshot_skip_short_prompt(self_like, _req(10)) is False

    def test_skip_logs_debug(self, caplog):
        self_like = SimpleNamespace(
            config=SimpleNamespace(boundary_snapshot_min_prompt_tokens=100)
        )
        with caplog.at_level(
            logging.DEBUG, logger="fusion_mlx.scheduler.sched_boundary"
        ):
            _boundary_snapshot_skip_short_prompt(self_like, _req(50))
        assert any("Skipping boundary snapshot" in r.message for r in caplog.records)


class TestCapturePathGating:
    def _make_self(self, threshold: int, extract_calls: list):
        s = SimpleNamespace(
            block_aware_cache=object(),
            config=SimpleNamespace(
                paged_cache_block_size=32,
                boundary_snapshot_min_prompt_tokens=threshold,
                boundary_prefix_persist=False,
                model_name="test-model",
            ),
            _boundary_cache_snapshots={},
            _boundary_prompt_end_tcs={},
            _extract_calls=extract_calls,
        )
        s._extract_boundary_snapshot = lambda uid: extract_calls.append(uid) or [
            {"x": 1}
        ]
        s._boundary_snapshot_skip_short_prompt = (
            lambda request: _boundary_snapshot_skip_short_prompt(s, request)
        )
        s._detect_boundary_snapshot_need = lambda: True
        return s

    def test_decode_capture_skipped_before_extract(self, monkeypatch):
        calls: list = []
        s = self._make_self(100, calls)
        monkeypatch.setattr(
            sched_boundary, "_detect_boundary_snapshot_need", lambda self: True
        )
        sched_boundary._maybe_capture_boundary_snapshot(s, _req(50), uid=7)
        assert calls == []
        assert s._boundary_cache_snapshots == {}

    def test_skip_with_prefix_persist_still_extracts_and_persists(self):
        calls: list = []
        s = self._make_self(100, calls)
        s.config.boundary_prefix_persist = True
        prefix_saves: list = []
        s._boundary_snapshot_store = SimpleNamespace(
            save=lambda *a, **kw: True,
            save_prefix=lambda *a, **kw: prefix_saves.append(a),
            compute_prefix_chain_hashes=lambda *a, **kw: [b"h"],
        )
        s._extract_cache_states = lambda cache: ([{"x": 1}], None)

        import contextlib

        s._phase_timer = lambda name: contextlib.nullcontext()
        req = _req(50)
        req.num_tokens = 32
        req.vlm_extra_keys_for_cache = None
        s._model_cache_sig = ""
        sched_boundary._maybe_capture_boundary_snapshot(s, req, uid=7)
        assert calls == [7]
        assert not s._boundary_cache_snapshots.get(
            "r1"
        ), "no request-scoped entry expected"
        assert prefix_saves, "prefix persist must survive the skip"

    def test_decode_capture_runs_for_long_prompt(self, monkeypatch):
        calls: list = []
        s = self._make_self(100, calls)
        s._boundary_snapshot_store = SimpleNamespace(
            save=lambda *a, **kw: True,
            save_prefix=lambda *a, **kw: True,
            compute_prefix_chain_hashes=lambda *a, **kw: [b"h"],
        )
        s._extract_cache_states = lambda cache: ([{"x": 1}], None)

        import contextlib

        s._phase_timer = lambda name: contextlib.nullcontext()
        req = _req(200)
        req.num_tokens = 64
        req.vlm_extra_keys_for_cache = None
        sched_boundary._maybe_capture_boundary_snapshot(s, req, uid=7)
        assert calls == [7]

    def test_prefill_emit_skipped(self):
        calls: list = []

        class FakeSched:
            config = SimpleNamespace(boundary_snapshot_min_prompt_tokens=100)

            def _boundary_snapshot_skip_short_prompt(self, request):
                return sched_boundary._boundary_snapshot_skip_short_prompt(
                    self, request
                )

            def _on_prefill_boundary_snapshot(self, *a, **kw):
                calls.append(a)

        fs = FakeSched()
        sched_thinking = __import__(
            "fusion_mlx.scheduler.sched_thinking",
            fromlist=["_emit_prefill_boundary_snapshot"],
        )
        sched_thinking._emit_prefill_boundary_snapshot(
            fs, _req(50), [{"cache": 1}], total_tokens=32
        )
        assert calls == []


class TestConfigEnv:
    def test_env_sets_threshold_when_default(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS", "256")
        cfg = SchedulerConfig()
        assert cfg.boundary_snapshot_min_prompt_tokens == 256

    def test_invalid_env_stays_disabled(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS", "abc")
        cfg = SchedulerConfig()
        assert cfg.boundary_snapshot_min_prompt_tokens == 0

    def test_negative_env_clamped_to_zero(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS", "-5")
        cfg = SchedulerConfig()
        assert cfg.boundary_snapshot_min_prompt_tokens == 0

    def test_explicit_constructor_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS", "256")
        cfg = SchedulerConfig(boundary_snapshot_min_prompt_tokens=512)
        assert cfg.boundary_snapshot_min_prompt_tokens == 512

    def test_default_disabled(self, monkeypatch):
        monkeypatch.delenv(
            "FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS", raising=False
        )
        cfg = SchedulerConfig()
        assert cfg.boundary_snapshot_min_prompt_tokens == 0
