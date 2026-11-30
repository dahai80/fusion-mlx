import importlib.util
import json
import os

import pytest

_SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "..", "scripts", "distributed_drill.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("distributed_drill", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def drill():
    return _load()


class TestLossParity:
    def test_identical_losses_pass(self, drill):
        sinks = {
            0: [{"step": 1, "train_loss": 4.2}, {"step": 2, "train_loss": 3.9}],
            1: [{"step": 1, "train_loss": 4.2}, {"step": 2, "train_loss": 3.9}],
        }
        out = drill.loss_parity(sinks, tol=0.0)
        assert out["parity_ok"] is True
        assert out["max_abs_diff"] == 0.0
        assert out["steps_compared"] == [1, 2]

    def test_divergent_losses_fail(self, drill):
        sinks = {
            0: [{"step": 1, "train_loss": 4.2}],
            1: [{"step": 1, "train_loss": 4.7}],
        }
        out = drill.loss_parity(sinks, tol=0.0)
        assert out["parity_ok"] is False
        assert out["max_abs_diff"] == pytest.approx(0.5)

    def test_empty_sinks_fail(self, drill):
        assert drill.loss_parity({}, tol=0.0)["parity_ok"] is False

    def test_partial_steps_intersect(self, drill):
        # rank 1 joined one step later — only shared steps compare.
        sinks = {
            0: [{"step": 1, "train_loss": 4.0}, {"step": 2, "train_loss": 3.0}],
            1: [{"step": 2, "train_loss": 3.0}],
        }
        out = drill.loss_parity(sinks, tol=0.0)
        assert out["steps_compared"] == [2]
        assert out["parity_ok"] is True


class TestPortFree:
    def test_closed_port_is_free(self, drill):
        assert drill.port_free("127.0.0.1", 49999) is True

    def test_bound_port_is_busy(self, drill):
        import socket

        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            assert drill.port_free("127.0.0.1", port) is False
        finally:
            srv.close()


class TestHttpJson:
    def test_drill_error_carries_status(self, drill):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"nope")

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with pytest.raises(drill.DrillError) as e:
                drill.http_json("GET", f"http://127.0.0.1:{srv.server_port}/x")
            assert "404" in str(e.value)
        finally:
            srv.shutdown()

    def test_post_body_roundtrip(self, drill):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        seen = {}

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen["json"] = json.loads(body)
                seen["auth"] = self.headers.get("Authorization")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            out = drill.http_json(
                "POST",
                f"http://127.0.0.1:{srv.server_port}/x",
                token="tok123",
                body={"a": 1},
            )
            assert out == {"ok": True}
            assert seen["json"] == {"a": 1}
            assert seen["auth"] == "Bearer tok123"
        finally:
            srv.shutdown()


class TestDatasetStaging:
    def test_local_node_copies_train_jsonl(self, drill, tmp_path):
        src = tmp_path / "src.jsonl"
        src.write_text('{"text": "a"}\n{"text": "b"}\n')

        class Args:
            remote_data_dir = str(tmp_path / "data")
            dataset = str(src)

        nodes = [{"host": "127.0.0.1", "port": 1, "ssh_target": ""}]
        dirs = drill.fanout_dataset(nodes, Args(), job_tag="t1")
        staged = os.path.join(dirs[0], "train.jsonl")
        assert os.path.isfile(staged)
        assert open(staged).read() == src.read_text()

    def test_rank_dirs_are_per_rank(self, drill, tmp_path, monkeypatch):
        src = tmp_path / "src.jsonl"
        src.write_text("{}\n")

        class Args:
            remote_data_dir = str(tmp_path / "data")
            dataset = str(src)

        nodes = [
            {"host": "127.0.0.1", "port": 1, "ssh_target": ""},
            {"host": "10.0.0.2", "port": 1, "ssh_target": "user@host"},
        ]
        # Mock the ssh/scp boundary: this test pins the per-rank directory
        # layout only; remote copy correctness is E2E territory.
        calls = []

        def fake_run(argv, **kw):
            calls.append(argv)

            class R:
                returncode = 0
                stdout = ""
                stderr = ""

            return R()

        monkeypatch.setattr(drill.subprocess, "run", fake_run)
        dirs = drill.fanout_dataset(nodes, Args(), job_tag="t2")
        assert dirs[0].endswith("rank0") and dirs[1].endswith("rank1")
        assert os.path.isfile(os.path.join(dirs[0], "train.jsonl"))
        assert any(
            argv[0] == "scp" and argv[-1].endswith("rank1/train.jsonl")
            for argv in calls
        )


class TestBuildNodes:
    def _args(self, drill, node, ssh):
        ap = drill.build_argparser()
        argv = []
        for n in node:
            argv += ["--node", n]
        for s in ssh:
            argv += ["--ssh-target", s]
        argv += ["--model", "m", "--dataset", "d"]
        return ap.parse_args(argv)

    def test_ok(self, drill):
        args = self._args(
            drill,
            ["127.0.0.1:11434", "10.0.0.2:11434"],
            ["", "kongweibu@192.168.43.24"],
        )
        nodes = drill.build_nodes(args)
        assert nodes[0]["host"] == "127.0.0.1" and nodes[0]["port"] == 11434
        assert nodes[0]["ssh_target"] == ""
        assert nodes[1]["ssh_target"] == "kongweibu@192.168.43.24"

    def test_single_node_rejected(self, drill):
        with pytest.raises(drill.DrillError):
            drill.build_nodes(self._args(drill, ["127.0.0.1:11434"], []))

    def test_ssh_count_mismatch_rejected(self, drill):
        with pytest.raises(drill.DrillError):
            drill.build_nodes(
                self._args(
                    drill,
                    ["127.0.0.1:11434", "10.0.0.2:11434"],
                    ["", "", "extra"],
                )
            )
