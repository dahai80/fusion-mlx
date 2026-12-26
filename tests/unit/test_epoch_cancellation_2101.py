# Issue #2101 Gap 2: steer-in-place epoch cancellation. A new request
# carrying session_id + epoch_id aborts any in-flight request of the same
# session with a lower epoch, before admission. Reuses the existing
# abort machinery; aborted requests never emit a late payload because
# they leave the running set immediately.
from unittest.mock import MagicMock

from fusion_mlx.request import Request, RequestStatus, SamplingParams
from fusion_mlx.scheduler.config import SchedulerConfig
from fusion_mlx.scheduler.core import Scheduler


def _make_scheduler() -> Scheduler:
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8,
        chunked_prefill=False,
        chunked_prefill_tokens=0,
        paged_cache_block_size=0,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    mock_bg = MagicMock()
    mock_bg.insert.return_value = [42]
    mock_bg.next_generated.return_value = iter([])
    scheduler.batch_generator = mock_bg
    scheduler._current_sampler_params = ()
    return scheduler


def _make_request(
    request_id: str = "req-1",
    session_id: str | None = None,
    epoch_id: int | None = None,
) -> Request:
    req = Request(
        request_id=request_id,
        prompt=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=8),
        session_id=session_id,
        epoch_id=epoch_id,
    )
    req.prompt_token_ids = [1, 2, 3]
    req.num_prompt_tokens = 3
    return req


def _running(scheduler: Scheduler, request: Request) -> None:
    scheduler.add_request(request)
    request.status = RequestStatus.RUNNING


def test_lower_epoch_same_session_is_aborted():
    s = _make_scheduler()
    _running(s, _make_request("req-a", session_id="gui-1", epoch_id=0))
    assert s.requests["req-a"].status == RequestStatus.RUNNING

    s.add_request(_make_request("req-b", session_id="gui-1", epoch_id=1))

    # The aborted request is torn down entirely — it can never emit a late
    # payload to the caller.
    assert "req-a" not in s.requests
    assert s.requests["req-b"].status == RequestStatus.WAITING


def test_equal_epoch_does_not_abort():
    s = _make_scheduler()
    _running(s, _make_request("req-a", session_id="gui-1", epoch_id=1))

    s.add_request(_make_request("req-b", session_id="gui-1", epoch_id=1))

    assert s.requests["req-a"].status == RequestStatus.RUNNING
    assert s.requests["req-b"].status == RequestStatus.WAITING


def test_different_session_does_not_abort():
    s = _make_scheduler()
    _running(s, _make_request("req-a", session_id="gui-1", epoch_id=0))

    s.add_request(_make_request("req-b", session_id="gui-2", epoch_id=5))

    assert s.requests["req-a"].status == RequestStatus.RUNNING


def test_no_session_id_does_not_abort_anything():
    s = _make_scheduler()
    _running(s, _make_request("req-a", session_id="gui-1", epoch_id=0))

    s.add_request(_make_request("req-b"))

    assert s.requests["req-a"].status == RequestStatus.RUNNING


def test_finished_requests_not_aborted():
    s = _make_scheduler()
    _running(s, _make_request("req-a", session_id="gui-1", epoch_id=0))
    s.requests["req-a"].status = RequestStatus.FINISHED_STOPPED

    s.add_request(_make_request("req-b", session_id="gui-1", epoch_id=1))

    assert s.requests["req-a"].status == RequestStatus.FINISHED_STOPPED


def test_chat_request_model_accepts_epoch_fields():
    from fusion_mlx.api.openai_models import ChatCompletionRequest

    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        session_id="gui-1",
        epoch_id=3,
    )
    assert req.session_id == "gui-1"
    assert req.epoch_id == 3

    bare = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )
    assert bare.session_id is None
    assert bare.epoch_id is None
