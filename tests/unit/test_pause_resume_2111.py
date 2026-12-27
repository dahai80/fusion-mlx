# Issue #2111: execution-plane pause-and-partial-recompute. When an
# allocation failure would kill a request, a running victim is paused
# instead (boundary snapshot + KV checkpoint), then auto-resumed by
# re-admission with the prompt extended by its already-delivered output
# tokens, reusing the persisted checkpoint so only the tail recomputes.
# Env-gated default off (FUSION_MLX_PAUSE_RESUME / config knob).

from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler.config import SchedulerConfig
from fusion_mlx.scheduler.core import Scheduler


def _make_scheduler(enable_pause: bool = False) -> Scheduler:
    from unittest.mock import MagicMock

    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8,
        chunked_prefill=False,
        chunked_prefill_tokens=0,
        paged_cache_block_size=0,
        enable_pause_resume=enable_pause,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    mock_bg = MagicMock()
    # extract_cache returns Dict[uid, (cache_list, tokens_list)]
    mock_bg.extract_cache.return_value = {42: ([], [1, 2, 3, 4, 5])}
    mock_bg.insert.return_value = [42]
    mock_bg.next_generated.return_value = iter([])
    scheduler.batch_generator = mock_bg
    scheduler._current_sampler_params = ()
    return scheduler


def _make_request(request_id: str = "req-1", prompt=None) -> Request:
    req = Request(
        request_id=request_id,
        prompt=prompt or [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=64),
    )
    req.prompt_token_ids = list(prompt or [1, 2, 3])
    req.num_prompt_tokens = len(req.prompt_token_ids)
    return req


def _running(scheduler: Scheduler, request: Request, uid: int = 42) -> None:
    scheduler.add_request(request)
    request.status = RequestStatus.RUNNING
    scheduler.request_id_to_uid[request.request_id] = uid
    scheduler.uid_to_request_id[uid] = request.request_id
    scheduler.running[request.request_id] = request


def test_pause_disabled_by_default():
    s = _make_scheduler(enable_pause=False)
    victim = _make_request("req-v")
    _running(s, victim)
    assert s._pause_victim_for_pressure("req-a") is False
    assert victim.status == RequestStatus.RUNNING
    assert s._paused_requests == {}


def test_pause_pauses_victim_and_spares_failing(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RESUME", "1")
    s = _make_scheduler(enable_pause=True)
    victim = _make_request("req-v", prompt=[1, 2, 3])
    _running(s, victim, uid=42)
    victim.output_token_ids.extend([7, 8])
    failing = _make_request("req-a")
    _running(s, failing, uid=43)

    assert s._pause_victim_for_pressure("req-a") is True
    # Victim: paused, not finished, still registered for resume.
    assert list(s._paused_requests) == ["req-v"]
    assert victim.status == RequestStatus.PREEMPTED
    assert victim.is_finished() is False
    assert "req-v" in s.requests
    # Victim left the running set (batch teardown ran).
    assert "req-v" not in s.running
    # The failing request was not touched.
    assert failing.status == RequestStatus.RUNNING


def test_pause_skips_failing_request_and_picks_victim(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RESUME", "1")
    s = _make_scheduler(enable_pause=True)
    failing = _make_request("req-a")
    _running(s, failing, uid=43)
    assert s._pause_victim_for_pressure("req-a") is False
    assert failing.status == RequestStatus.RUNNING


def test_resume_requeues_with_extended_prompt(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RESUME", "1")
    s = _make_scheduler(enable_pause=True)
    victim = _make_request("req-v", prompt=[1, 2, 3])
    _running(s, victim, uid=42)
    victim.output_token_ids.extend([7, 8])
    assert s._pause_victim_for_pressure("req-a") is True

    resumed = s._resume_paused_requests()
    assert resumed == 1
    assert list(s._paused_requests) == []
    assert victim.status == RequestStatus.WAITING
    assert victim in s.waiting
    assert victim.prompt_token_ids == [1, 2, 3, 7, 8]
    assert victim.num_prompt_tokens == 5


def test_resume_holds_while_admission_paused(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RESUME", "1")
    s = _make_scheduler(enable_pause=True)
    victim = _make_request("req-v", prompt=[1, 2, 3])
    _running(s, victim, uid=42)
    victim.output_token_ids.extend([7, 8])
    s._pause_victim_for_pressure("req-a")

    # Simulate the demand gate / admission pause holding.
    s._admission_paused = True
    assert s._resume_paused_requests() == 0
    assert list(s._paused_requests) == ["req-v"]
    assert victim.status == RequestStatus.PREEMPTED


def test_resume_drops_missing_request(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PAUSE_RESUME", "1")
    s = _make_scheduler(enable_pause=True)
    s._paused_requests["gone"] = True
    assert s._resume_paused_requests() == 0
    assert list(s._paused_requests) == []


def test_metrics_render_sparse_when_idle(monkeypatch):
    from fusion_mlx.routes_internal import metrics as metrics_mod
    from fusion_mlx.server_metrics import ServerMetrics

    sm = ServerMetrics()
    monkeypatch.setattr(metrics_mod, "get_server_metrics", lambda: sm)
    # Zeroed: sparse render emits nothing.
    assert metrics_mod._render_pause_resume_metrics() == []
    sm.requests_paused_total = 2
    sm.requests_resumed_total = 2
    sm.tokens_recomputed_on_resume_total = 37
    rendered = "\n".join(metrics_mod._render_pause_resume_metrics())
    assert "fusion_mlx_requests_paused_total" in rendered
    assert " 2" in rendered
    assert "fusion_mlx_requests_resumed_total" in rendered
    assert "fusion_mlx_tokens_recomputed_on_resume_total" in rendered
    assert " 37" in rendered
