from fusion_mlx.engine.batched._mtp_dispatch import (
    _DISPATCH_ATTACHED,
    _has_native_mtp_head,
    _run_dispatch_mtp_inject,
)


class _Inner:
    def __init__(self, enabled: bool, has_head: bool) -> None:
        self._fusion_mlx_mtp_decode_enabled = enabled
        if has_head:
            self.mtp = object()


class _Outer:
    def __init__(self, inner: _Inner | None = None) -> None:
        if inner is not None:
            self.language_model = inner


def test_native_head_on_inner_language_model() -> None:
    model = _Outer(_Inner(enabled=True, has_head=True))
    assert _has_native_mtp_head(model)


def test_native_head_on_outer_model() -> None:
    model = _Outer()
    model._fusion_mlx_mtp_decode_enabled = True
    model.mtp = object()
    assert _has_native_mtp_head(model)


def test_marker_without_head_is_not_native() -> None:
    model = _Outer(_Inner(enabled=True, has_head=False))
    assert not _has_native_mtp_head(model)


def test_head_without_marker_is_not_native() -> None:
    model = _Outer(_Inner(enabled=False, has_head=True))
    assert not _has_native_mtp_head(model)


def test_plain_model_is_not_native() -> None:
    assert not _has_native_mtp_head(_Outer())


def test_dispatch_short_circuits_on_native_head(
    monkeypatch, caplog
) -> None:
    model = _Outer(_Inner(enabled=True, has_head=True))
    installed = []

    def _fail_inject(*args, **kwargs):
        raise AssertionError("sidecar inject must not run for a native head")

    monkeypatch.setattr(
        "fusion_mlx.speculative.mtp.dispatch.dispatch_mtp_inject", _fail_inject
    )
    monkeypatch.setattr(
        "fusion_mlx.engine.batched._mtp_dispatch._install_mtp_hot_loop",
        lambda: installed.append(True),
    )
    result = _run_dispatch_mtp_inject(model, "qwen3_5")
    assert result == _DISPATCH_ATTACHED
    assert installed == [True]
