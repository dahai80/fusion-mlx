# SPDX-License-Identifier: Apache-2.0
"""#2162: boundary capture defers under concurrent load.

Boundary capture runs inline on the inference thread: the mx.synchronize
drain plus the extract_cache deep copy monopolize the generation loop for
tens of seconds on long prompts, starving concurrent decode streams until
clients cancel (observed in fusion-eval#131: ~58s loop monopoly from
boundary_capture_extract=24.7s + boundary_capture_sync=33.5s). While other
requests are actively running, capture must stand down and leave the
snapshot to a later uncontended boundary.
"""

from __future__ import annotations

from types import SimpleNamespace

from fusion_mlx.scheduler import sched_boundary


def _req(prompt_tokens: int, request_id: str = "r1"):
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=list(range(prompt_tokens)),
        num_tokens=prompt_tokens,
    )


def _make_self(extract_calls: list, running, waiting=None):
    s = SimpleNamespace(
        block_aware_cache=object(),
        config=SimpleNamespace(
            paged_cache_block_size=32,
            boundary_snapshot_min_prompt_tokens=0,
            boundary_prefix_persist=False,
            model_name="test-model",
        ),
        _boundary_cache_snapshots={},
        _boundary_prompt_end_tcs={},
        running=running,
        waiting=waiting if waiting is not None else [],
        _extract_calls=extract_calls,
    )
    s._extract_boundary_snapshot = lambda uid: extract_calls.append(uid) or [
        {"x": 1}
    ]
    s._boundary_snapshot_skip_short_prompt = lambda request: False
    s._detect_boundary_snapshot_need = lambda: True
    s._boundary_snapshot_store = SimpleNamespace(
        save=lambda *a, **kw: True,
        save_prefix=lambda *a, **kw: [b"h"] and None,
        compute_prefix_chain_hashes=lambda *a, **kw: [b"h"],
    )
    s._extract_cache_states = lambda cache: ([{"x": 1}], None)

    import contextlib

    s._phase_timer = lambda name: contextlib.nullcontext()
    return s


class TestCaptureDeferUnderConcurrency:
    def test_deferred_when_other_requests_running(self):
        calls: list = []
        s = _make_self(calls, running={"r1": _req(64, "r1"), "r2": _req(64, "r2")})
        req = _req(200)
        req.num_tokens = 64
        req.vlm_extra_keys_for_cache = None
        sched_boundary._maybe_capture_boundary_snapshot(s, req, uid=7)
        assert calls == [], "capture must not run while another request is active"
        assert s._boundary_cache_snapshots == {}

    def test_proceeds_when_sole_active_request(self):
        calls: list = []
        s = _make_self(calls, running={"r1": _req(64, "r1")})
        req = _req(200)
        req.num_tokens = 64
        req.vlm_extra_keys_for_cache = None
        sched_boundary._maybe_capture_boundary_snapshot(s, req, uid=7)
        assert calls == [7], "sole-request capture must be untouched"

    def test_deferred_when_waiting_queue_backed_up(self):
        calls: list = []
        s = _make_self(
            calls,
            running={"r1": _req(64, "r1")},
            waiting=[_req(64, "r3")],
        )
        req = _req(200)
        req.num_tokens = 64
        req.vlm_extra_keys_for_cache = None
        sched_boundary._maybe_capture_boundary_snapshot(s, req, uid=7)
        assert calls == [], "capture must not run while requests wait for the loop"

    def test_missing_running_attr_proceeds(self):
        # Fake schedulers (and non-standard deployments) without the attr
        # keep the legacy unconditional behavior.
        calls: list = []
        s = _make_self(calls, running={"r1": _req(64, "r1")})
        del s.running
        req = _req(200)
        req.num_tokens = 64
        req.vlm_extra_keys_for_cache = None
        sched_boundary._maybe_capture_boundary_snapshot(s, req, uid=7)
        assert calls == [7]

    def test_deferred_capture_not_recorded_as_saved(self):
        calls: list = []
        s = _make_self(calls, running={"r1": _req(64, "r1"), "r2": _req(64, "r2")})
        req = _req(200)
        req.num_tokens = 64
        req.vlm_extra_keys_for_cache = None
        sched_boundary._maybe_capture_boundary_snapshot(s, req, uid=7)
        assert s._boundary_cache_snapshots == {}, (
            "no snapshot entry may exist for a deferred boundary — a later "
            "uncontended boundary must capture it fresh"
        )
