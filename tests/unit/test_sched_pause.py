from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler.pause_gate import PauseCandidate


class _FakeBatchGen:
    def __init__(self):
        self.removed = []

    def remove(self, uids, return_prompt_caches=False):
        self.removed.extend(uids)
        return {}


class _FakeBoundaryStore:
    def __init__(self):
        self.loaded = []

    def has_prefix(self, *a, **k):
        return False


def _mk_sched(running_requests, snapshots, uid_map):
    from types import SimpleNamespace

    s = SimpleNamespace()
    s.running = running_requests
    s.requests = {rid: req for rid, req in running_requests.items()}
    s._boundary_cache_snapshots = snapshots
    s.request_id_to_uid = uid_map
    s.uid_to_request_id = {u: r for r, u in uid_map.items()}
    s.batch_generator = _FakeBatchGen()
    s._boundary_snapshot_store = None
    s._paused_requests = {}
    s._stream = None
    s.model = SimpleNamespace(unregister_rope_delta=lambda uid: None)
    s.config = SimpleNamespace(paged_cache_block_size=256)
    from fusion_mlx.server_metrics import ServerMetrics

    sm = ServerMetrics()

    s._sm = sm
    s._get_sm = lambda: sm
    return s


def _mk_req(rid, num_tokens, uid=1):
    req = Request(request_id=rid, prompt="hi", sampling_params=SamplingParams())
    req.prompt_token_ids = [1] * num_tokens
    req.num_computed_tokens = num_tokens
    req.status = RequestStatus.RUNNING
    req.batch_uid = uid
    return req


def test_gather_candidates_only_rows_with_snapshot():
    from fusion_mlx.scheduler.sched_pause import _gather_pause_candidates

    req_a = _mk_req("a", 4000, uid=1)
    req_b = _mk_req("b", 900, uid=2)
    s = _mk_sched(
        running_requests={"a": req_a, "b": req_b},
        snapshots={"a": {2048: None}},
        uid_map={"a": 1, "b": 2},
    )
    cands = _gather_pause_candidates(s)
    assert cands == [
        PauseCandidate(
            uid=1, cache_tokens=4000, last_snapshot_tc=2048, remaining_output=0
        )
    ]


def test_do_pause_request_removes_row_and_records(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    from fusion_mlx import server_metrics as sm_mod

    test_sm = sm_mod.ServerMetrics()
    monkeypatch.setattr(sm_mod, "get_server_metrics", lambda: test_sm)
    from fusion_mlx.scheduler import sched_pause as sp

    req = _mk_req("a", 4000, uid=1)
    s = _mk_sched(
        running_requests={"a": req},
        snapshots={"a": {2048: None}},
        uid_map={"a": 1},
    )
    # stub the abort-style row teardown pieces the pause path calls
    s._remove_uid_from_active_batch = lambda uid: None
    s._cleanup_detokenizer = lambda rid: None

    ok = sp._do_pause_request(s, "a")
    assert ok is True
    assert s.batch_generator.removed == [1]
    assert "a" in s._paused_requests
    assert "a" not in s.running
    assert test_sm.pause_paused_total == 1


def test_do_pause_request_refused_without_snapshot(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    from fusion_mlx.scheduler import sched_pause as sp

    req = _mk_req("a", 4000, uid=1)
    s = _mk_sched(running_requests={"a": req}, snapshots={}, uid_map={"a": 1})

    ok = sp._do_pause_request(s, "a")
    assert ok is False
    assert s.batch_generator.removed == []


def test_pause_victim_for_pressure_picks_and_pauses(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    from fusion_mlx.scheduler import sched_pause as sp

    req_a = _mk_req("a", 4000, uid=1)
    req_b = _mk_req("b", 9000, uid=2)
    s = _mk_sched(
        running_requests={"a": req_a, "b": req_b},
        snapshots={"a": {2048: None}, "b": {8192: None}},
        uid_map={"a": 1, "b": 2},
    )
    s._remove_uid_from_active_batch = lambda uid: None
    s._cleanup_detokenizer = lambda rid: None

    paused_rid = sp._pause_victim_for_pressure(s)
    # b has the smaller tail (9000-8192=808 vs 4000-2048=1952)
    assert paused_rid == "b"
    assert s.batch_generator.removed == [2]


def test_resume_reenqueues_with_warm_start_shape(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    from fusion_mlx.scheduler import sched_pause as sp

    req = _mk_req("a", 4000, uid=1)
    req.output_token_ids = [5] * 1000
    s = _mk_sched(running_requests={}, snapshots={"a": {2048: None}}, uid_map={})
    s._paused_requests["a"] = req
    s.requests["a"] = req
    # in-memory snapshot state for tc=2048
    fake_caches = [object(), object()]
    s._boundary_cache_snapshots["a"] = {2048: ["state-a", "state-b"]}
    s._build_cache_from_full_states = lambda loaded, tc: fake_caches if loaded else None
    reenqueued = []
    s.waiting = _WaitingList(reenqueued)

    n = sp._resume_paused_requests(s)
    assert n == 1
    assert list(s.waiting) == ["a"]
    assert req.prompt_token_ids == [1] * 4000 + [5] * 1000
    assert req.prompt_cache == fake_caches
    assert req.cached_tokens == 2048
    assert req.remaining_tokens == [1] * 1952 + [5] * 1000
    assert req.status == RequestStatus.WAITING
    assert "a" not in s._paused_requests


def test_resume_skips_when_snapshot_unloadable(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RECOMPUTE", "1")
    from fusion_mlx.scheduler import sched_pause as sp

    req = _mk_req("a", 4000, uid=1)
    req.output_token_ids = [5] * 100
    s = _mk_sched(running_requests={}, snapshots={"a": {2048: None}}, uid_map={})
    s._paused_requests["a"] = req
    s.requests["a"] = req
    s._boundary_cache_snapshots["a"] = {2048: None}  # SSD-offloaded
    s._boundary_snapshot_store = None  # ...but no store to reload from
    reenqueued = []
    s.waiting = _WaitingList(reenqueued)

    n = sp._resume_paused_requests(s)
    assert n == 0
    assert "a" in s._paused_requests
    assert reenqueued == []


class _WaitingList(list):
    def append(self, item):
        super().append(item.request_id)


def test_metrics_render_pause_recompute_sparse_and_nonzero(monkeypatch):
    from fusion_mlx.routes_internal import metrics as metrics_mod
    from fusion_mlx.server_metrics import ServerMetrics

    sm = ServerMetrics()
    monkeypatch.setattr(metrics_mod, "get_server_metrics", lambda: sm)
    # Zeroed: sparse render emits nothing.
    assert metrics_mod._render_pause_recompute_metrics() == []
    sm.pause_paused_total = 2
    sm.pause_resumed_total = 2
    sm.pause_tokens_recomputed_total = 37
    sm.pause_requests_saved_total = 1
    rendered = "\n".join(metrics_mod._render_pause_recompute_metrics())
    assert "fusion_mlx_pause_paused_total" in rendered
    assert " 2" in rendered
    assert "fusion_mlx_pause_resumed_total" in rendered
    assert "fusion_mlx_pause_tokens_recomputed_total" in rendered
    assert " 37" in rendered
    assert "fusion_mlx_pause_requests_saved_total" in rendered
