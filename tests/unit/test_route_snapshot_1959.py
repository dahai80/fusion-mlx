import json
import os
import socket
import time

from fusion_mlx.routes_internal import route_snapshot as rs


def _fake_snapshot(**overrides):
    snap = dict(rs.EMPTY_SNAPSHOT)
    snap.update(overrides)
    return snap


def test_route_paths_share_configured_port_without_env(monkeypatch):
    from fusion_mlx.config import reset_config

    monkeypatch.delenv("FUSION_MLX_PORT", raising=False)
    cfg = reset_config()
    cfg.port = 12345
    assert rs._default_snapshot_path() == "/tmp/fusion-mlx-route-snapshot-12345.bin"
    assert rs._default_event_path() == "/tmp/fusion-mlx-route-events-12345.sock"
    assert "-0.sock" not in rs._default_event_path()


def test_route_path_env_is_explicit_override(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PORT", "12444")
    assert rs._default_snapshot_path().endswith("-12444.bin")
    assert rs._default_event_path().endswith("-12444.sock")


def test_seqlock_roundtrip_real_shm():
    path = "/tmp/fusion-mlx-test-1959-a.bin"
    w = rs.SeqLockShmWriter(path)
    try:
        w.write(_fake_snapshot(pressure_level=2, queued_prompt_tokens=1234))
        snap = rs.read_snapshot(path)
        assert snap is not None
        assert snap["pressure_level"] == 2
        assert snap["queued_prompt_tokens"] == 1234
        assert snap["seq"] == 2
        first_ts = snap["monotonic_ns"]
        w.write(_fake_snapshot(pressure_level=0))
        snap2 = rs.read_snapshot(path)
        assert snap2["seq"] == 4
        assert snap2["monotonic_ns"] > first_ts
    finally:
        w.close()
        os.unlink(path)


def test_seqlock_writer_fresh_timestamp_per_write():
    path = "/tmp/fusion-mlx-test-1959-b.bin"
    w = rs.SeqLockShmWriter(path)
    try:
        w.write(_fake_snapshot())
        time.sleep(0.002)
        # Issue #2189: an identical payload must NOT re-publish (no seq
        # bump, no page re-dirty). Only a changed payload bumps seq.
        w.write(_fake_snapshot(queued_prompt_tokens=99))
        snap = rs.read_snapshot(path)
        assert snap is not None
        assert snap["monotonic_ns"] > 0
        assert snap["queued_prompt_tokens"] == 99
        assert snap["seq"] == 4
    finally:
        w.close()
        os.unlink(path)


def test_reader_rejects_wrong_magic():
    path = "/tmp/fusion-mlx-test-1959-c.bin"
    w = rs.SeqLockShmWriter(path)
    try:
        w.write(_fake_snapshot())
        with open(path, "r+b") as f:
            f.seek(0)
            f.write(b"XXXX")
        assert rs.read_snapshot(path) is None
    finally:
        w.close()
        os.unlink(path)


def test_reader_missing_file_returns_none():
    assert rs.read_snapshot("/tmp/fusion-mlx-test-1959-absent.bin") is None


def test_publisher_emits_pressure_transition(tmp_path):
    name = "/tmp/fusion-mlx-test-1959-d.bin"
    sock = "/tmp/fusion-mlx-test-1959-d.sock"
    w = rs.SeqLockShmWriter(name)
    states = [_fake_snapshot(pressure_level=0), _fake_snapshot(pressure_level=2)]
    calls = {"n": 0}

    def collector():
        i = min(calls["n"], len(states) - 1)
        calls["n"] += 1
        return states[i]

    pub = rs.RouteSnapshotPublisher(
        interval_ms=5, collector=collector, event_path=sock, writer=w
    )
    pub.start()
    try:
        client = _connect_client(sock)
        deadline = time.time() + 5
        line = b""
        while time.time() < deadline:
            client.settimeout(0.5)
            try:
                chunk = client.recv(4096)
            except TimeoutError:
                continue
            if chunk:
                line += chunk
                break
        ev = json.loads(line.decode())
        assert ev["event"] == "pressure_level_change"
        assert ev["from"] == 0
        assert ev["to"] == 2
        client.close()
    finally:
        pub.stop()
        os.unlink(name)


def test_model_reload_uses_public_pool_accessor():
    import fusion_mlx.server as server_mod

    class PublicPool:
        @staticmethod
        def get_loaded_model_ids():
            return ["loaded-model"]

    pub = object.__new__(rs.RouteSnapshotPublisher)
    orig_state = server_mod._server_state
    server_mod._server_state = {"engine_pool": PublicPool()}
    try:
        assert pub._loaded_models() == {"loaded-model"}
    finally:
        server_mod._server_state = orig_state


def test_missing_pool_accessor_logs_and_disables_transitions(caplog):
    import fusion_mlx.server as server_mod

    pub = object.__new__(rs.RouteSnapshotPublisher)
    orig_state = server_mod._server_state
    server_mod._server_state = {"engine_pool": object()}
    try:
        with caplog.at_level("WARNING", logger=rs.logger.name):
            assert pub._loaded_models() == set()
        assert "model_reload transitions disabled" in caplog.text
    finally:
        server_mod._server_state = orig_state


def test_publisher_emits_model_reload(tmp_path):
    import fusion_mlx.server as server_mod

    name = "/tmp/fusion-mlx-test-1959-e.bin"
    sock = "/tmp/fusion-mlx-test-1959-e.sock"
    w = rs.SeqLockShmWriter(name)

    class FakePool:
        @staticmethod
        def get_loaded_model_ids():
            return ["m1"]

    class FakePool2:
        @staticmethod
        def get_loaded_model_ids():
            return ["m1", "m2"]

    orig_state = server_mod._server_state
    server_mod._server_state = {"engine_pool": FakePool()}
    states = [
        _fake_snapshot(pressure_level=0),
        _fake_snapshot(pressure_level=0),
    ]
    calls = {"n": 0}

    def collector():
        i = min(calls["n"], len(states) - 1)
        calls["n"] += 1
        return states[i]

    pub = rs.RouteSnapshotPublisher(
        interval_ms=5, collector=collector, event_path=sock, writer=w
    )
    try:
        pub.start()
        server_mod._server_state = {"engine_pool": FakePool2()}
        client = _connect_client(sock)
        deadline = time.time() + 5
        buf = b""
        got = None
        while time.time() < deadline:
            client.settimeout(0.5)
            try:
                chunk = client.recv(4096)
            except TimeoutError:
                continue
            if not chunk:
                break
            buf += chunk
            try:
                got = json.loads(buf.decode())
                break
            except json.JSONDecodeError:
                continue
        assert got is not None
        assert got["event"] == "model_reload"
        assert got["added"] == ["m2"]
        client.close()
    finally:
        server_mod._server_state = orig_state
        pub.stop()
        os.unlink(name)


def test_publisher_stale_timestamp_freezes_when_stopped():
    name = "/tmp/fusion-mlx-test-1959-f.bin"
    w = rs.SeqLockShmWriter(name)
    pub = rs.RouteSnapshotPublisher(
        interval_ms=5,
        collector=lambda: _fake_snapshot(),
        event_path="/tmp/fusion-mlx-test-1959-f.sock",
        writer=w,
    )
    pub.start()
    time.sleep(0.08)
    pub.stop()
    snap1 = rs.read_snapshot(name)
    time.sleep(0.08)
    snap2 = rs.read_snapshot(name)
    assert snap1 is not None and snap2 is not None
    assert snap1["monotonic_ns"] == snap2["monotonic_ns"]
    os.unlink(name)


def test_writer_fallback_when_writer_open_fails(monkeypatch, tmp_path):
    def boom(self):
        raise OSError("open failed")

    monkeypatch.setattr(rs.SeqLockShmWriter, "_open", boom)
    sock = "/tmp/fusion-mlx-test-1959-g.sock"
    pub = rs.RouteSnapshotPublisher(
        interval_ms=5,
        collector=lambda: _fake_snapshot(),
        event_path=sock,
    )
    pub.start()
    try:
        assert pub._writer is None
        time.sleep(0.05)
        client = _connect_client(sock)
        client.close()
    finally:
        pub.stop()


def _connect_client(path: str, timeout: float = 5.0) -> socket.socket:
    deadline = time.time() + timeout
    last: Exception | None = None
    while time.time() < deadline:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            c.connect(path)
            return c
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            last = exc
            c.close()
            time.sleep(0.05)
    assert last is not None
    raise last


def test_write_latency_budget():
    path = "/tmp/fusion-mlx-test-1959-h.bin"
    w = rs.SeqLockShmWriter(path)
    try:
        snap = _fake_snapshot()
        w.write(snap)
        n = 2000
        t0 = time.perf_counter_ns()
        for _ in range(n):
            w.write(snap)
        per_call_us = (time.perf_counter_ns() - t0) / n / 1000.0
        assert per_call_us < 1000.0
    finally:
        w.close()
