# Issue #2100: ApplyTimestampRules.apply crashes on English-only whisper
# tokenizers whose timestamp_begin == 0 (empty text-token slice on the
# max reduction). The engine installs a guarded monkeypatch; these tests
# pin the guard wiring and the tb==0 bypass.
import sys
import types

import pytest


def _install_fake_mlx_audio_chain(timestamp_begin=1, calls=None):
    """Inject a stub mlx_audio module chain into sys.modules.

    Mirrors the upstream ApplyTimestampRules.apply shape closely enough
    to exercise delegation, without depending on a real mlx_audio install.
    """
    mod = types.ModuleType("mlx_audio")
    mod.__path__ = []
    stt = types.ModuleType("mlx_audio.stt")
    stt.__path__ = []
    models = types.ModuleType("mlx_audio.stt.models")
    models.__path__ = []
    whisper = types.ModuleType("mlx_audio.stt.models.whisper")
    whisper.__path__ = []
    decoding = types.ModuleType("mlx_audio.stt.models.whisper.decoding")

    class FakeTokenizer:
        pass

    class ApplyTimestampRules:
        def __init__(self, tokenizer, sample_begin, max_initial_timestamp_index):
            self.tokenizer = tokenizer
            self.sample_begin = sample_begin
            self.max_initial_timestamp_index = max_initial_timestamp_index

        def apply(self, logits, tokens):
            if calls is not None:
                calls.append("apply")
            if not hasattr(self.tokenizer, "timestamp_begin"):
                raise AssertionError("stub self.tokenizer missing timestamp_begin")
            # Simulate the upstream empty-slice failure for tb == 0.
            if self.tokenizer.timestamp_begin == 0:
                raise ValueError("[max] Cannot max reduce over axis 1 with size 0.")
            return logits

    decoding.FakeTokenizer = FakeTokenizer
    decoding.ApplyTimestampRules = ApplyTimestampRules

    sys.modules["mlx_audio"] = mod
    sys.modules["mlx_audio.stt"] = stt
    sys.modules["mlx_audio.stt.models"] = models
    sys.modules["mlx_audio.stt.models.whisper"] = whisper
    sys.modules["mlx_audio.stt.models.whisper.decoding"] = decoding
    mod.stt = stt
    stt.models = models
    models.whisper = whisper
    whisper.decoding = decoding
    return decoding


def test_guard_bypasses_apply_when_timestamp_begin_zero():
    calls = []
    decoding = _install_fake_mlx_audio_chain(calls=calls)
    from fusion_mlx.engines import stt as stt_mod

    stt_mod.ensure_whisper_timestamp_guard()

    tok = decoding.FakeTokenizer()
    tok.timestamp_begin = 0
    filt = decoding.ApplyTimestampRules(
        tok, sample_begin=1, max_initial_timestamp_index=None
    )
    sentinel = object()
    assert filt.apply(sentinel, tokens=None) is sentinel
    assert calls == []


def test_guard_delegates_when_timestamp_begin_positive():
    calls = []
    decoding = _install_fake_mlx_audio_chain(calls=calls)
    from fusion_mlx.engines import stt as stt_mod

    stt_mod.ensure_whisper_timestamp_guard()

    tok = decoding.FakeTokenizer()
    tok.timestamp_begin = 151649
    filt = decoding.ApplyTimestampRules(
        tok, sample_begin=1, max_initial_timestamp_index=None
    )
    sentinel = object()
    assert filt.apply(sentinel, tokens=None) is sentinel
    assert calls == ["apply"]


def test_guard_install_is_idempotent():
    calls = []
    decoding = _install_fake_mlx_audio_chain(calls=calls)
    from fusion_mlx.engines import stt as stt_mod

    stt_mod.ensure_whisper_timestamp_guard()
    first = decoding.ApplyTimestampRules.apply
    stt_mod.ensure_whisper_timestamp_guard()
    assert decoding.ApplyTimestampRules.apply is first


@pytest.mark.skipif(
    not pytest.importorskip(
        "mlx_audio.stt.models.whisper.decoding", reason="mlx_audio not installed"
    ),
    reason="real mlx_audio required",
)
def test_guard_fixes_real_mlx_audio_empty_slice():
    pytest.importorskip("mlx.core")
    import mlx.core as mx

    try:
        from mlx_audio.stt.models.whisper import decoding as real_decoding
    except Exception:
        pytest.skip("real mlx_audio decoding unavailable")
        return
    if sys.modules.get("mlx_audio.stt.models.whisper.decoding") is not real_decoding:
        pytest.skip("stub mlx_audio chain installed by earlier test")
        return

    from fusion_mlx.engines import stt as stt_mod

    stt_mod.ensure_whisper_timestamp_guard()

    class _Tok:
        timestamp_begin = 0

    filt = real_decoding.ApplyTimestampRules(
        _Tok(), sample_begin=1, max_initial_timestamp_index=None
    )
    logits = mx.zeros((1, 8))
    tokens = mx.zeros((1, 2), dtype=mx.int32)
    out = filt.apply(logits, tokens)
    assert out.shape == logits.shape
