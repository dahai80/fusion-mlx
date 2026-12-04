# SPDX-License-Identifier: Apache-2.0
"""StepPlan delivery adapters. step_plan.py stays a pure codec; the wire
lives here. Two adapters over one interface:

- broadcast_step_plan(): mx.distributed send/recv, root-unicasts each peer
  (mlx 0.32 has NO broadcast collective). Fine for the M1/M2 milestone;
  runs on the CPU stream so it never splits a Metal command buffer.
- TcpControlChannel(): M2 replacement — independent TCP_NODELAY +
  SO_RCVTIMEO long connection on the management link. Rationale (review
  round 4): sharing the jaccl communicator for control traffic contends
  the same transport queues and has no kernel-level timeout; a dedicated
  socket also detects peer death BEFORE the rank blocks in a GPU
  collective. Same pack/unpack codec, so switching adapters touches no
  StepPlan tests.
"""

from __future__ import annotations

import logging
import socket
import struct

from .step_plan import StepPlan

logger = logging.getLogger(__name__)

_LEN = struct.Struct("!I")


def broadcast_step_plan(plan: StepPlan, ctx) -> StepPlan:
    # mx.distributed adapter: root unicast-serializes; peers recv. ctx is a
    # TPContext (singleton placeholder group on tp=1 — local plan returned
    # unchanged).
    import mlx.core as mx
    import numpy as np

    if ctx.size == 1 or ctx.group is None:
        return plan
    if ctx.is_primary():
        buf = plan.pack()
        for peer in range(1, ctx.size):
            size = mx.array(np.frombuffer(_LEN.pack(len(buf)), dtype=np.uint8))
            body = mx.array(np.frombuffer(buf, dtype=np.uint8))
            # Force the lazy send ops onto the wire NOW: if they stay
            # queued behind later GPU work the peer deadlocks in recv
            # (ring backend sends only execute at stream sync).
            mx.eval(mx.distributed.send(size, peer, group=ctx.group))
            mx.eval(mx.distributed.send(body, peer, group=ctx.group))
        return plan
    size_arr = mx.distributed.recv([4], mx.uint8, 0, group=ctx.group)
    n = int.from_bytes(bytes(size_arr.tolist()), "big")
    body = mx.distributed.recv([n], mx.uint8, 0, group=ctx.group)
    return StepPlan.unpack(bytes(body.tolist()))


class TcpControlChannel:
    # M2: independent control-plane socket. Not yet wired into the
    # scheduler; the class fixes the interface (send_plan/recv_plan) and
    # the socket hardening now so M2 flips transports without codec churn.
    def __init__(self, sock: socket.socket):
        self._sock = sock
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, _pack_timeval(5))

    def send_plan(self, plan: StepPlan) -> None:
        buf = plan.pack()
        self._sock.sendall(_LEN.pack(len(buf)) + buf)

    def recv_plan(self) -> StepPlan:
        header = _recv_exact(self._sock, _LEN.size)
        n = _LEN.unpack(header)[0]
        return StepPlan.unpack(_recv_exact(self._sock, n))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    while n > 0:
        chunk = sock.recv(min(n, 65536))
        if not chunk:
            raise ConnectionError("control channel closed by peer")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _pack_timeval(seconds: int) -> bytes:
    import struct as _s

    return _s.pack("ll", seconds, 0)
