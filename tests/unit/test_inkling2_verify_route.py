# SPDX-License-Identifier: Apache-2.0
import types

import mlx.core as mx

from fusion_mlx.speculative.inkling2.omlx_generator import Inkling2OmlxGenerator


class _FakeOut:
    def __init__(self, hidden, logits):
        self.hidden_states = hidden
        self.logits = logits


def _fake_gen(row_exact_mode, props, accepts):
    gen = object.__new__(Inkling2OmlxGenerator)
    gen.VERIFY_QMM_ROUTE = row_exact_mode
    gen._caches = object()
    gen._capture_ids = [5, 23]
    gen.cycle_accepts = []
    gen.cycle_depths = []
    gen._add_rows = lambda visits, final, n: None

    k = len(props)
    # Logits argmax matches the proposals for the first `accepts` rows.
    am = list(props[:accepts]) + [props[0] + 100] * (k + 1 - accepts)
    rows = []
    for a in am:
        rows.append(
            mx.array([10.0 if j == a else -1e9 for j in range(256)], dtype=mx.float32)
        )
    out = _FakeOut(
        [mx.zeros((1, k + 1, 2), dtype=mx.float16) for _ in range(2)],
        mx.stack(rows)[None],
    )

    def forward(tokens, caches, capture_layer_ids=None, return_hidden=False):
        return out

    gen.model = types.SimpleNamespace(
        forward=forward,
        mtp_partial_rollback=lambda caches, ms, depth: True,
    )
    return gen


def _run(gen, props):
    recorded = {}
    import fusion_mlx.speculative.inkling2.omlx_generator as mod

    orig = mod.set_verify_qmm_armed

    def spy(armed, row_exact=False):
        if not armed:
            return
        recorded["row_exact"] = row_exact
        recorded["armed"] = armed

    mod.set_verify_qmm_armed = spy
    try:
        gen._verify_cycle(mx.array(props, dtype=mx.int32), int(props[0]))
    finally:
        mod.set_verify_qmm_armed = orig
    return recorded


def test_verify_route_mode_disarms_row_exact():
    props = [5, 6, 7]
    gen = _fake_gen("route", props, accepts=2)
    recorded = _run(gen, props)
    assert recorded["armed"] is True
    assert recorded["row_exact"] is False
    # Accepted prefix 2 + correction token = 3 committed tokens.
    assert gen.cycle_accepts == [2]


def test_verify_default_row_exact_keeps_decode_exactness():
    props = [5, 6, 7]
    gen = _fake_gen("row_exact", props, accepts=2)
    recorded = _run(gen, props)
    assert recorded["armed"] is True
    assert recorded["row_exact"] is True
    assert gen.cycle_accepts == [2]
