# Tests for #2037 paired-interference benchmark statistics helpers.
#
# The benchmark (tests/benchmark_interference_2037.py) records per-token
# arrival timestamps for each streaming request and reduces them to ITL
# (inter-token latency) distributions. These tests pin the reduction:
# median/p95/p99 ITL, maximum stall, TTFT, and aggregate tokens/s.

import statistics

import pytest

from tests.benchmark_interference_2037 import (
    max_stall_ms,
    percentiles_ms,
    request_itls_ms,
    request_ttft_ms,
    tokens_per_second,
)


def _ts(*offsets_ms):
    return [t / 1000.0 for t in offsets_ms]


def test_request_ttft_ms_first_token_gap():
    ts = _ts(1000, 1040, 1080)
    assert request_ttft_ms(ts) == pytest.approx(40.0)


def test_request_ttft_ms_empty_and_single():
    assert request_ttft_ms([]) is None
    assert request_ttft_ms([1.0]) is None


def test_request_itls_ms_gaps_between_tokens():
    ts = _ts(1000, 1040, 1100, 1101)
    assert request_itls_ms(ts) == pytest.approx([40.0, 60.0, 1.0])


def test_percentiles_ms_median_p95_p99():
    itls = [float(i) for i in range(1, 101)]
    med, p95, p99 = percentiles_ms(itls)
    assert med == statistics.median(itls)
    assert p95 >= med
    assert p99 >= p95


def test_percentiles_ms_empty():
    assert percentiles_ms([]) == (None, None, None)


def test_max_stall_ms_is_largest_gap():
    assert max_stall_ms([[1.0, 2.0, 9.0], [0.0, 5.0]]) == 7000.0


def test_tokens_per_second_output_tokens_over_span():
    ts = _ts(0, 1000, 2000, 3000)
    assert tokens_per_second([ts]) == 4.0 / 3.0


def test_tokens_per_second_skips_empty_requests():
    assert tokens_per_second([[], [0.0, 1.0]]) == 2.0 / 1.0
