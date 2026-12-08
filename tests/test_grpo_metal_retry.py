# Bounded retry for macOS Metal "ImpactingInteractivity" command-buffer
# kills in the GRPO train step (GPU contention with WindowServer).

from unittest.mock import patch

import pytest

from fusion_mlx.training.grpo import _eval_with_metal_retry


class TestMetalRetryEval:
    def test_first_try_success(self):
        calls = []
        with patch(
            "fusion_mlx.training.grpo.mx.eval", side_effect=lambda *a: calls.append(a)
        ):
            _eval_with_metal_retry("x")
        assert len(calls) == 1

    def test_transient_kill_retries_then_succeeds(self):
        import mlx.core as mx

        attempts = []

        def flaky(*args):
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError(
                    "[METAL] Command buffer execution failed: "
                    "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)"
                )

        with (
            patch.object(mx, "eval", side_effect=flaky),
            patch("fusion_mlx.training.grpo.time.sleep") as slept,
        ):
            _eval_with_metal_retry("x")
        assert len(attempts) == 3
        assert slept.call_count == 2

    def test_non_metal_error_raises_immediately(self):
        import mlx.core as mx

        with (
            patch.object(mx, "eval", side_effect=RuntimeError("boom")),
            patch("fusion_mlx.training.grpo.time.sleep") as slept,
        ):
            with pytest.raises(RuntimeError, match="boom"):
                _eval_with_metal_retry("x")
        assert slept.call_count == 0

    def test_persistent_kill_exhausts_and_raises(self):
        import mlx.core as mx

        err = RuntimeError(
            "[METAL] Command buffer execution failed: Impacting Interactivity"
        )

        def always(*args):
            raise err

        with (
            patch.object(mx, "eval", side_effect=always),
            patch("fusion_mlx.training.grpo.time.sleep"),
        ):
            with pytest.raises(RuntimeError, match="Impacting Interactivity"):
                _eval_with_metal_retry("x", attempts=3)
