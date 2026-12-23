# Bounded cold re-prefill when macOS kills a prefill command buffer with
# kIOGPUCommandBufferCallbackErrorImpactingInteractivity (GPU contended by
# WindowServer). Counterpart of the GRPO train-step retry (#1923), but the
# partial cache is discarded and the request re-admitted from scratch.

from unittest.mock import patch

import pytest

from fusion_mlx.request import RequestStatus
from fusion_mlx.scheduler.sched_batch import (
    _PREFILL_INTERACTIVITY_RETRIES,
    _requeue_prefill_after_metal_kill,
)
from tests.unit.test_scheduler_chunked_prefill import (
    _make_prefill_state,
    _make_request,
    _make_scheduler,
)

_KILL = (
    "[METAL] Command buffer execution failed: Impacting Interactivity "
    "(0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)."
)


@pytest.fixture(autouse=True)
def _no_gpu_side_effects():
    with (
        patch("fusion_mlx.scheduler.sched_batch._sync_and_clear_cache"),
        patch("fusion_mlx.scheduler.sched_schedule._sync_and_clear_cache"),
        patch("fusion_mlx.scheduler.sched_batch.time.sleep") as slept,
    ):
        yield slept


def _admitted(n_tokens, chunked=True, step_size=4):
    sched = _make_scheduler(chunked_prefill=chunked, step_size=step_size)
    req = _make_request("r1", n_tokens=n_tokens)
    sched.add_request(req)
    return sched, req


class TestRequeueHelper:
    def test_non_metal_error_not_retried(self):
        sched = _make_scheduler()
        req = _make_request()
        assert not _requeue_prefill_after_metal_kill(
            sched, req, RuntimeError("kernel panic")
        )
        assert req.prefill_interactivity_retries == 0
        assert req not in sched.waiting

    def test_kill_resets_cache_and_requeues_cold(self, _no_gpu_side_effects):
        sched = _make_scheduler()
        req = _make_request(n_tokens=10)
        req.prompt_cache = ["stale"]
        req.cached_tokens = 6
        req.prefix_id = "spec-hash"
        req.cached_prefix_tokens = 96
        sched._prefix_cache_prepared.add(req.request_id)
        req.remaining_tokens = list(range(6, 10))
        req.status = RequestStatus.RUNNING
        with patch.object(sched, "_release_paged_cache_for_request") as rel:
            assert _requeue_prefill_after_metal_kill(sched, req, RuntimeError(_KILL))
        rel.assert_called_once_with(req.request_id)
        assert req.prompt_cache is None
        assert req.block_table is None
        assert req.cached_tokens == 0
        assert req.cached_prefix_tokens == 0
        assert req.request_id not in sched._prefix_cache_prepared
        assert req.remaining_tokens == req.prompt_token_ids
        assert req.status == RequestStatus.WAITING
        assert req.prefill_interactivity_retries == 1
        assert sched.waiting[0] is req
        _no_gpu_side_effects.assert_called_once()

    def test_exhausted_budget_not_retried(self):
        sched = _make_scheduler()
        req = _make_request()
        req.prefill_interactivity_retries = _PREFILL_INTERACTIVITY_RETRIES
        assert not _requeue_prefill_after_metal_kill(sched, req, RuntimeError(_KILL))
        assert req not in sched.waiting

    def test_vlm_and_specprefill_not_retried(self):
        sched = _make_scheduler()
        req = _make_request()
        req.vlm_inputs_embeds = object()
        assert not _requeue_prefill_after_metal_kill(sched, req, RuntimeError(_KILL))
        req.vlm_inputs_embeds = None
        req.specprefill_indices = [0]
        assert not _requeue_prefill_after_metal_kill(sched, req, RuntimeError(_KILL))


class TestChunkedPrefillRetry:
    def test_mid_prefill_kill_requeues_instead_of_error(self):
        sched = _make_scheduler()
        req = _make_request("mid")
        sched.requests[req.request_id] = req
        sched.prefilling.append(req)
        sched._prefill_states[req.request_id] = _make_prefill_state(sched, req)
        with patch.object(
            sched, "_step_prefill_chunk", side_effect=RuntimeError(_KILL)
        ):
            scheduled, rejected = [], []
            sched._advance_chunked_prefills(scheduled, rejected)
        assert rejected == []
        assert req.request_id not in sched._prefill_states
        assert req not in sched.prefilling
        assert sched.requests[req.request_id] is req
        assert sched.waiting[0] is req

    def test_mid_prefill_kill_exhausted_surfaces_error(self):
        sched = _make_scheduler()
        req = _make_request("mid")
        req.prefill_interactivity_retries = _PREFILL_INTERACTIVITY_RETRIES
        sched.requests[req.request_id] = req
        sched.prefilling.append(req)
        sched._prefill_states[req.request_id] = _make_prefill_state(sched, req)
        with patch.object(
            sched, "_step_prefill_chunk", side_effect=RuntimeError(_KILL)
        ):
            scheduled, rejected = [], []
            sched._advance_chunked_prefills(scheduled, rejected)
        assert len(rejected) == 1
        assert rejected[0].finish_reason == "error"
        assert "ImpactingInteractivity" in rejected[0].error
        assert req.request_id not in sched.requests
        assert req not in sched.waiting

    def test_first_chunk_kill_then_success(self):
        sched, req = _admitted(n_tokens=10)
        states = []

        def begin(*a, **k):
            states.append(_make_prefill_state(sched, req))
            return states[-1]

        with (
            patch.object(sched, "_begin_prefill", side_effect=begin),
            patch.object(
                sched, "_step_prefill_chunk", side_effect=[RuntimeError(_KILL), False]
            ),
        ):
            scheduled, rejected = sched._schedule_waiting()
        assert rejected == []
        assert len(states) == 2
        assert req.prefill_interactivity_retries == 1
        assert req in sched.prefilling
        assert sched._prefill_states[req.request_id] is states[-1]
        assert req not in sched.waiting


class TestExternalPrefillRetry:
    def test_kill_then_success(self):
        sched, req = _admitted(n_tokens=3)
        with patch.object(
            sched,
            "_do_external_prefill",
            side_effect=[RuntimeError(_KILL), ([], [0])],
        ) as ep:
            scheduled, rejected = sched._schedule_waiting()
        assert ep.call_count == 2
        assert rejected == []
        assert req.prefill_interactivity_retries == 1
        assert req not in sched.waiting
        assert id(req) not in sched.uid_to_request_id

    def test_persistent_kill_bounded_then_error(self, _no_gpu_side_effects):
        sched, req = _admitted(n_tokens=3)
        with patch.object(
            sched, "_do_external_prefill", side_effect=RuntimeError(_KILL)
        ) as ep:
            scheduled, rejected = sched._schedule_waiting()
        assert ep.call_count == _PREFILL_INTERACTIVITY_RETRIES + 1
        assert _no_gpu_side_effects.call_count == _PREFILL_INTERACTIVITY_RETRIES
        assert len(rejected) == 1
        assert rejected[0].finish_reason == "error"
        assert req.request_id not in sched.requests
        assert req.request_id not in sched.request_id_to_uid
        assert id(req) not in sched.uid_to_request_id
