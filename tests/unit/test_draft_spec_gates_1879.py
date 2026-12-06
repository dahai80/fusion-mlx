# SPDX-License-Identifier: Apache-2.0
# #1879: draft-model speculation gates. The default draft_model method
# loaded a hardcoded small Qwen3 draft against ANY target — cross-family
# targets got ~0% acceptance and same-size targets paid as much per draft
# forward as the target itself (~6 ms/token overhead). Gates: model_type
# family match + 8x size asymmetry. Needs real mlx (nbytes on arrays).

import pytest

mx = pytest.importorskip("mlx.core", reason="real mlx required")

from fusion_mlx.scheduler.spec_decode import draft_spec_incompatibility_reason


class _FakeModel:
    def __init__(self, model_type, nbytes_total, n_tensors=4):
        self.model_type = model_type
        per = max(nbytes_total // max(n_tensors, 1), 1)
        self._tree = {f"w{i}": mx.zeros((per,), mx.float32) for i in range(n_tensors)}

    def parameters(self):
        return self._tree


def test_cross_family_draft_rejected():
    draft = _FakeModel("qwen3", 1024)
    target = _FakeModel("kimi_linear", 1024 * 64)
    reason = draft_spec_incompatibility_reason(draft, target)
    assert reason is not None
    assert "qwen3" in reason and "kimi_linear" in reason


def test_same_family_same_size_rejected():
    # 0.6B draft on a 0.6B target: speculation can only lose.
    draft = _FakeModel("qwen3", 1024)
    target = _FakeModel("qwen3", 1024)
    reason = draft_spec_incompatibility_reason(draft, target)
    assert reason is not None
    assert "8x" in reason


def test_same_family_small_draft_allowed():
    # Classic pairing: 0.6B draft against an 8B+ target.
    draft = _FakeModel("qwen3", 1024)
    target = _FakeModel("qwen3", 1024 * 64)
    assert draft_spec_incompatibility_reason(draft, target) is None


def test_unknown_model_type_rejected():
    draft = _FakeModel("", 1024)
    target = _FakeModel("qwen3", 1024 * 64)
    reason = draft_spec_incompatibility_reason(draft, target)
    assert reason is not None
    assert "unknown model_type" in reason
