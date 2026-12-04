#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# #1827: operator helper for the sanctioned cross-node activation transport.
#
# fusion-mlx engines are loopback-only (#1492) — cross-machine pipeline
# parallelism joins node pairs with bidirectional ssh tunnels so every bind
# stays on loopback. Topology validated in the 2-Mac drill (#1765); full
# docs: docs/distributed-pipeline.md ("Cross-node activation transport").
#
# Usage:
#   distributed_tunnel.sh <user@worker-host> [--engine-port 11434] [--local-port 11501]
#                         [--reverse <remote-port>:<local-port>] [--dry-run]
#
# - Forward (-L): lets THIS machine call the remote engine's loopback port
#   as http://127.0.0.1:<local-port> — the shard-to-shard activation path.
# - Reverse (-R, repeatable): lets the REMOTE machine call an engine on
#   THIS machine (e.g. when the next shard dials back to this node).
#
# All nodes must share the same API key: the caller forwards its own
# Authorization header through the tunnel (see drill doc auth notes).

set -euo pipefail

usage() {
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

WORKER=""
ENGINE_PORT="11434"
LOCAL_PORT="11501"
REVERSES=()
DRY_RUN="0"

while [ $# -gt 0 ]; do
    case "$1" in
        --engine-port) ENGINE_PORT="$2"; shift 2 ;;
        --local-port) LOCAL_PORT="$2"; shift 2 ;;
        --reverse) REVERSES+=("$2"); shift 2 ;;
        --dry-run) DRY_RUN="1"; shift ;;
        -h|--help) usage ;;
        *) if [ -z "$WORKER" ]; then WORKER="$1"; shift; else usage; fi ;;
    esac
done

[ -z "$WORKER" ] && usage
command -v ssh >/dev/null || { echo "ssh not found" >&2; exit 2; }

ARGS=(-N -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3
      -o ExitOnForwardFailure=yes
      -L "${LOCAL_PORT}:127.0.0.1:${ENGINE_PORT}")

for r in "${REVERSES[@]:-}"; do
    [ -z "$r" ] && continue
    case "$r" in
        *:*) ARGS+=(-R "$r") ;;
        *) echo "--reverse wants <remote-port>:<local-port>, got '$r'" >&2; exit 2 ;;
    esac
done

echo "# tunnel: ${WORKER}  engine 127.0.0.1:${ENGINE_PORT} -> local 127.0.0.1:${LOCAL_PORT}"
for r in "${REVERSES[@]:-}"; do
    [ -z "$r" ] && continue
    echo "# reverse: ${r} (remote -> this machine)"
done
echo "# then address the remote shard as http://127.0.0.1:${LOCAL_PORT}/distributed/..."
echo "# preflight: curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:${LOCAL_PORT}/v1/health"

if [ "$DRY_RUN" = "1" ]; then
    echo "# dry-run: ssh ${ARGS[*]} ${WORKER}"
    exit 0
fi

exec ssh "${ARGS[@]}" "$WORKER"
