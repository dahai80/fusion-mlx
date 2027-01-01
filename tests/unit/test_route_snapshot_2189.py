# SPDX-License-Identifier: Apache-2.0
# Issue #2189: idle-server page churn — identical snapshot writes must not
# re-dirty the shared mmap page (no seq bump, skipped-writes counter).

import os

import fusion_mlx.routes_internal.route_snapshot as rs


def _fake_snapshot(**overrides):
    snap = dict(rs.EMPTY_SNAPSHOT)
    snap.update(overrides)
    return snap


def test_identical_payload_write_skips_seq_bump():
    path = "/tmp/fusion-mlx-test-2189-a.bin"
    w = rs.SeqLockShmWriter(path)
    try:
        w.write(_fake_snapshot(pressure_level=1))
        w.write(_fake_snapshot(pressure_level=1))
        w.write(_fake_snapshot(pressure_level=1))
        snap = rs.read_snapshot(path)
        assert snap is not None
        assert snap["seq"] == 2
        assert w.skipped_writes == 2
        assert w.published_writes == 1
    finally:
        w.close()
        os.unlink(path)


def test_changed_payload_write_bumps_seq():
    path = "/tmp/fusion-mlx-test-2189-b.bin"
    w = rs.SeqLockShmWriter(path)
    try:
        w.write(_fake_snapshot(pressure_level=0))
        w.write(_fake_snapshot(pressure_level=1))
        w.write(_fake_snapshot(pressure_level=1))
        w.write(_fake_snapshot(pressure_level=1, queued_prompt_tokens=7))
        snap = rs.read_snapshot(path)
        assert snap is not None
        assert snap["seq"] == 6
        assert snap["pressure_level"] == 1
        assert snap["queued_prompt_tokens"] == 7
        assert w.skipped_writes == 1
        assert w.published_writes == 3
    finally:
        w.close()
        os.unlink(path)


def test_float_field_change_bumps_seq():
    path = "/tmp/fusion-mlx-test-2189-c.bin"
    w = rs.SeqLockShmWriter(path)
    try:
        w.write(_fake_snapshot(prefix_cache_hit_ratio=0.5))
        w.write(_fake_snapshot(prefix_cache_hit_ratio=0.6))
        snap = rs.read_snapshot(path)
        assert snap is not None
        assert snap["seq"] == 4
        assert snap["prefix_cache_hit_ratio"] == 0.6
    finally:
        w.close()
        os.unlink(path)
