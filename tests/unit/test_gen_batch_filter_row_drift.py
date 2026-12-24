from mlx_lm.generate import GenerationBatch

from fusion_mlx.scheduler import monkeypatches as mp


class _RowIndexable(list):
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return _RowIndexable(list(self)[i] for i in idx)
        return super().__getitem__(idx)


class _FakeGenBatch:
    def __init__(self, uids, current_tokens, current_logprobs):
        self.uids = list(uids)
        self.prompt_cache = []
        self.tokens = [[1] for _ in uids]
        self.samplers = [None] * len(uids)
        self.logits_processors = [[] for _ in uids]
        self.max_tokens = [16] * len(uids)
        self.stop_sequences = [None] * len(uids)
        self._current_tokens = _RowIndexable(current_tokens)
        self._current_logprobs = list(current_logprobs)
        self._next_tokens = _RowIndexable(current_tokens)
        self._next_logprobs = (list(current_logprobs) + [None] * len(uids))[: len(uids)]
        self._token_context = [None] * len(uids)
        self._num_tokens = [0] * len(uids)
        self._matchers = [None] * len(uids)


def test_filter_row_drift_logprobs_shorter_than_tokens_does_not_crash():
    gen = _FakeGenBatch(
        uids=["a", "b"],
        current_tokens=[10, 11],
        current_logprobs=[0.5],
    )
    mp._patched_generation_batch_filter(gen, [1])
    assert gen.uids == ["b"]
    assert gen._current_tokens == [11]
    assert len(gen._current_logprobs) == len(gen._current_tokens)


def test_filter_row_drift_logprobs_longer_than_tokens_does_not_crash():
    gen = _FakeGenBatch(
        uids=["a", "b"],
        current_tokens=[10],
        current_logprobs=[0.5, 0.25, 0.125],
    )
    mp._patched_generation_batch_filter(gen, [0])
    assert gen.uids == ["a"]
    assert gen._current_tokens == [10]
    assert len(gen._current_logprobs) == len(gen._current_tokens)


def test_filter_consistent_rows_keeps_aligned_logprobs():
    gen = _FakeGenBatch(
        uids=["a", "b"],
        current_tokens=[10, 11],
        current_logprobs=[0.5, 0.25],
    )
    mp._patched_generation_batch_filter(gen, [0])
    assert gen.uids == ["a"]
    assert gen._current_tokens == [10]
    assert gen._current_logprobs == [0.5]


def test_filter_row_drift_logs_warning(caplog):
    import logging

    gen = _FakeGenBatch(
        uids=["a", "b"],
        current_tokens=[10, 11],
        current_logprobs=[0.5],
    )
    with caplog.at_level(logging.WARNING, logger="fusion_mlx.scheduler.monkeypatches"):
        mp._patched_generation_batch_filter(gen, [1])
    assert any("row drift" in r.message for r in caplog.records)


def test_filter_empty_keep_clears_current_state():
    gen = _FakeGenBatch(
        uids=["a"],
        current_tokens=[10],
        current_logprobs=[0.5],
    )
    mp._patched_generation_batch_filter(gen, [])
    assert gen.uids == []
    assert gen._current_tokens is None
    assert gen._current_logprobs == []


def test_filter_patch_installed_on_generation_batch():
    assert getattr(GenerationBatch.filter, "_fusion_patched", False)
