# SPDX-License-Identifier: Apache-2.0
"""Tests for #1843: start.sh restart drops forwarded serve arguments.

The command dispatcher called `do_restart` without "$@", so
`./start.sh restart --disable-prefix-cache` silently restarted with the
old configuration. Regression: dispatcher forwards "$@" and do_restart
hands every flag through to do_start.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

START_SH = Path(__file__).resolve().parents[2] / "start.sh"

HARNESS = r"""
set -eu
START_SH="$1"
CASE_LINE="$2"
shift 2

# Truncate start.sh before the top-level command dispatch (its case
# block would execute on source and touch real state).
head -n $((CASE_LINE - 1)) "$START_SH" > "$TMPDIR/s1843_trunc.sh"
# shellcheck disable=SC1090
source "$TMPDIR/s1843_trunc.sh"

# Recording stubs defined AFTER the source: they win the dispatch-time
# function lookup.
do_stop()  { echo "STOP"; }
do_start() { echo "START_ARGS:$*"; }
log_step() { :; }
log_warn() { :; }
log_error() { :; }
sleep() { :; }

do_restart "$@"
"""


def _run_do_restart(args: list[str]) -> str:
    lines = START_SH.read_text().splitlines()
    case_line = next(
        i
        for i, line in enumerate(lines, start=1)
        if line.startswith('case "${cmd}" in')
    )
    # start.sh's own `cmd="${1:-help}"` / `shift || true` prologue sits
    # two lines above the case block; it would eat a positional flag at
    # source time — truncate before it.
    cmd_line = next(
        i
        for i, line in enumerate(lines, start=1)
        if line.startswith('cmd="${1:-help}"')
    )
    assert cmd_line < case_line, "unexpected start.sh prologue layout"
    proc = subprocess.run(
        ["bash", "-c", HARNESS, "harness", str(START_SH), str(cmd_line - 1), *args],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_restart_forwards_boolean_and_valued_flags_to_start():
    out = _run_do_restart(["--disable-prefix-cache", "--port", "1234"])
    assert "STOP" in out
    assert "START_ARGS:--disable-prefix-cache --port 1234" in out


def test_restart_without_args_reaches_start_cleanly():
    out = _run_do_restart([])
    assert "START_ARGS:" in out


def test_dispatcher_forwards_args_to_restart():
    # The dispatcher line itself must pass "$@" (the #1843 root cause).
    lines = START_SH.read_text().splitlines()
    case_line = next(
        i
        for i, line in enumerate(lines, start=1)
        if line.startswith('case "${cmd}" in')
    )
    dispatch = "\n".join(lines[case_line - 1 :])
    assert 'restart)           do_restart "$@" ;;' in dispatch
