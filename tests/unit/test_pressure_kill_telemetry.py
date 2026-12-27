import threading

import pytest

from fusion_mlx.server_metrics import ServerMetrics


@pytest.fixture()
def sm():
    return ServerMetrics()


def test_record_pressure_kill_increments_total_and_scope(sm):
    sm.record_request_pressure_kill("cow")
    sm.record_request_pressure_kill("cow")
    sm.record_request_pressure_kill("prefill_oom")

    assert sm.request_pressure_kill_total == 3
    assert sm.request_pressure_kill_by_scope == {"cow": 2, "prefill_oom": 1}


def test_record_pressure_kill_thread_safe(sm):
    def worker():
        for _ in range(200):
            sm.record_request_pressure_kill("cow")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sm.request_pressure_kill_total == 1600
    assert sm.request_pressure_kill_by_scope == {"cow": 1600}


def test_pressure_kill_rendered_in_metrics():
    from fusion_mlx.server_metrics import get_server_metrics

    sm = get_server_metrics()
    sm.record_request_pressure_kill("cow")
    sm.record_request_pressure_kill("prefill_oom")

    from fusion_mlx.routes_internal.metrics import render_prometheus_metrics

    text = render_prometheus_metrics()
    assert "fusion_mlx_request_pressure_kill_total" in text
    assert 'scope="cow"' in text
    assert 'scope="prefill_oom"' in text
