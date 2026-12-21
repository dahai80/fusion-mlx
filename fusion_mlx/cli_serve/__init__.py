# SPDX-License-Identifier: Apache-2.0
"""cli_serve package — serve/bench CLI commands, split from the original
cli_serve.py monolith (139K) into responsibility-focused submodules.

Public surface preserved: ``serve_command``, ``bench_command`` and the
helpers downstream code/tests import.
"""

import importlib

_LAZY_EXPORTS = {
    "_display_host": (".audio_mode", "_display_host"),
    "_load_embedding_model_or_exit": (".audio_mode", "_load_embedding_model_or_exit"),
    "_serve_audio_mode": (".audio_mode", "_serve_audio_mode"),
    "bench_command": (".bench_command", "bench_command"),
    "_add_pflash_args": (".config_resolve", "_add_pflash_args"),
    "_apply_mtp_cli_model_type_reconciliation": (
        ".config_resolve",
        "_apply_mtp_cli_model_type_reconciliation",
    ),
    "_autoconfig_parsers": (".config_resolve", "_autoconfig_parsers"),
    "_boot_guard_checks": (".config_resolve", "_boot_guard_checks"),
    "_build_benchmark_context": (".config_resolve", "_build_benchmark_context"),
    "_print_profile_banner": (".config_resolve", "_print_profile_banner"),
    "_print_startup_banner": (".config_resolve", "_print_startup_banner"),
    "_serve_from_model_dir": (".config_resolve", "_serve_from_model_dir"),
    "_stage_server_config": (".config_resolve", "_stage_server_config"),
    "_ensure_model_downloaded": (".model_download", "_ensure_model_downloaded"),
    "_try_mirror_prefetch": (".model_download", "_try_mirror_prefetch"),
    "_check_disk_space": (".preflight", "_check_disk_space"),
    "_check_memory_capacity": (".preflight", "_check_memory_capacity"),
    "_gather_kv_cache_dtype_inputs": (".preflight", "_gather_kv_cache_dtype_inputs"),
    "serve_command": (".serve_command", "serve_command"),
    "_run_submit_flow": (".submit_flow", "_run_submit_flow"),
    "_run_tier_submit_flow": (".submit_flow", "_run_tier_submit_flow"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
