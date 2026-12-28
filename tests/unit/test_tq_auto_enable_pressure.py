from types import SimpleNamespace

from fusion_mlx.scheduler import sched_batch


def _fake_scheduler(**overrides):
    base = dict(
        batch_generator=SimpleNamespace(_generation_batch=None),
        model=None,
        config=SimpleNamespace(spec_decode="none", kv_cache_turboquant=False),
        _vlm_mtp_active=False,
        prefilling=(),
        waiting=(),
        _prefill_states={},
        _turboquant_kv_bits=4.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_mixed_decline_reason_labels_live_auto_enabled_turboquant():
    # #2139 residual: the decline-reason labeler read the CLI config flag,
    # which stays False when TurboQuant is auto-enabled post-load - the
    # "turboquant" decline reason could never fire for auto-enabled runs.
    # It must read the live scheduler attribute the enable block sets.
    assert sched_batch._mixed_decline_reason(_fake_scheduler()) == "turboquant"


def test_mixed_decline_reason_none_when_turboquant_absent():
    sched = _fake_scheduler(_turboquant_kv_bits=None)
    assert sched_batch._mixed_decline_reason(sched) is None


def test_mixed_decline_reason_respects_explicit_config_flag():
    sched = _fake_scheduler(_turboquant_kv_bits=None)
    sched.config.kv_cache_turboquant = True
    assert sched_batch._mixed_decline_reason(sched) == "turboquant"
