# SPDX-License-Identifier: Apache-2.0
# Tests for the --spec-decode none CLI master switch predicate (#1789).
# The Inkling-2 bundled drafter ships mtp.safetensors inside the
# checkpoint, so it auto-attaches unless the master switch disables it.

import argparse
from types import SimpleNamespace

from fusion_mlx.engines.batched import _spec_decode_disabled_by_master_switch


def test_none_disables():
    cfg = SimpleNamespace(spec_decode="none", enable_suffix_decoding=False)
    assert _spec_decode_disabled_by_master_switch(cfg)


def test_none_with_suffix_decoding_stays_on():
    # Same coexistence semantics as the n-gram gate: suffix decoding is a
    # separate opt-in that survives spec-decode=none.
    cfg = SimpleNamespace(spec_decode="none", enable_suffix_decoding=True)
    assert not _spec_decode_disabled_by_master_switch(cfg)


def test_explicit_method_stays_on():
    for method in ("mtp", "dspark", "dflash2", "auto", "ngram"):
        cfg = SimpleNamespace(spec_decode=method, enable_suffix_decoding=False)
        assert not _spec_decode_disabled_by_master_switch(cfg), method


def test_missing_attrs_default_to_disabled():
    # argparse default: spec_decode="none", suffix decoding unset.
    cfg = argparse.Namespace(spec_decode="none")
    assert _spec_decode_disabled_by_master_switch(cfg)
    assert _spec_decode_disabled_by_master_switch(SimpleNamespace())


def test_inkling2_gate_wired_to_predicate():
    # The Inkling-2 attach block must consult the master-switch predicate,
    # not re-implement (or drop) the check.
    import inspect

    import fusion_mlx.engines.batched as batched_mod

    src = inspect.getsource(batched_mod.BatchedEngine.start)
    inkling_block = src.split("if self._model_is_inkling2():", 1)[1]
    inkling_block = inkling_block.split("# DSpine", 1)[0]
    assert "_spec_decode_disabled_by_master_switch(scheduler_config)" in inkling_block
