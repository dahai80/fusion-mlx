# SPDX-License-Identifier: Apache-2.0
"""Server config staging: pflash args, profile banner, serve-from-model-dir,
boot guards, autoconfig parsers, server config staging, startup banner,
MTP CLI model-type reconciliation."""

import logging
import os
import sys

from fusion_mlx._cli_base import (
    _apply_body_receive_timeout_env,
    _auth_feature_str,
    _port_preflight_or_die,
    _run_uvicorn,
    _uds_path_from_host,
)

from .audio_mode import _display_host

logger = logging.getLogger(__name__)


def _load_settings_cache_section(settings_dir: str | None) -> dict:
    """Read the ``cache`` section of settings.json (admin panel surface)."""
    import json
    from pathlib import Path

    if not settings_dir:
        settings_dir = str(Path.home() / ".fusion-mlx")
    path = Path(settings_dir) / "settings.json"
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    section = data.get("cache")
    return section if isinstance(section, dict) else {}


def _resolve_block_size_tier(cache_sj: dict) -> int:
    """P2-3 block-size tier: explicit user value for paged_cache_block_size.

    Sources (env wins): FUSION_MLX_PAGED_BLOCK_SIZE, then settings.json
    cache.paged_cache_block_size. Purpose: ArraysCache hybrids auto-enlarge
    the block to 2048 (sched_cache), which makes every sub-2048 prompt reuse
    zero blocks (whole-block matching; GDN state is not sliceable). An
    explicit smaller tier (e.g. 512) trades more boundary snapshots for
    prefix reuse on short prompts. Returns 0 when unset; invalid values are
    warned and ignored. The value also feeds
    SchedulerConfig.paged_cache_block_size_override so the auto-enlarge
    never overrides a deliberate tier.
    """
    raw = os.environ.get("FUSION_MLX_PAGED_BLOCK_SIZE", "").strip()
    source = "env"
    if not raw:
        raw = str(cache_sj.get("paged_cache_block_size") or "").strip()
        source = "settings"
    if not raw:
        return 0
    try:
        val = int(float(raw))
    except ValueError:
        logger.warning(
            "cache settings: ignoring invalid paged_cache_block_size=%r", raw
        )
        return 0
    if val < 8 or val > 32768:
        logger.warning(
            "cache settings: paged_cache_block_size=%s out of range [8, 32768], ignored (%s)",
            val,
            source,
        )
        return 0
    logger.info(
        "cache settings: paged block size tier %s set via %s",
        val,
        source,
    )
    return val


def _parse_size_to_bytes(value) -> int | None:
    """Parse ``"20GB"`` / ``"512MiB"`` / int-bytes into bytes."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().upper().replace(" ", "")
    units = (
        ("KIB", 1024),
        ("MIB", 1024**2),
        ("GIB", 1024**3),
        ("TIB", 1024**4),
        ("KB", 1000),
        ("MB", 1000**2),
        ("GB", 1000**3),
        ("TB", 1000**4),
        ("K", 1024),
        ("M", 1024**2),
        ("G", 1024**3),
        ("T", 1024**4),
    )
    for suffix, factor in units:
        if text.endswith(suffix):
            body = text[: -len(suffix)]
            try:
                return int(float(body) * factor)
            except ValueError:
                return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _add_pflash_args(parser) -> None:
    """Attach PFlash long-prompt-compression CLI flags to an argparse parser.

    Used by both ``serve`` and ``bench`` so the flag surface stays in
    sync. The default for ``--pflash`` is intentionally ``None``
    (sentinel for "user passed nothing") so the per-alias resolver in
    ``pflash.resolve_pflash_mode_default`` can switch the engine to
    ``always`` for ``pflash_tier="verified"`` aliases (Qwen3.5 /
    Qwen3.6 family per #287) without breaking the explicit-override
    contract: passing ``--pflash off`` still wins.
    """
    parser.add_argument(
        "--pflash",
        choices=["off", "auto", "always"],
        default=None,
        help="Enable PFlash long-prompt prefill compression "
        "(off, auto, always). Default: 'always' for verified aliases "
        "(Qwen3.5 / Qwen3.6 family per #287), 'off' for everything else.",
    )
    parser.add_argument(
        "--pflash-threshold",
        type=int,
        default=32_768,
        help="Minimum prompt tokens before --pflash auto compresses (default: 32768).",
    )
    parser.add_argument(
        "--pflash-keep-ratio",
        type=float,
        default=0.20,
        help="Fraction of prompt tokens to keep when compressing "
        "(default: 0.20 — matches the bench-validated profile in PR #649: "
        "TTFT 3.87x-8.5x, needle recall 5/5 across tested cells).",
    )
    parser.add_argument(
        "--pflash-min-keep-tokens",
        type=int,
        default=2_048,
        help="Minimum tokens to keep when compressing (default: 2048).",
    )
    parser.add_argument(
        "--pflash-sink-tokens",
        type=int,
        default=256,
        help="Leading prompt tokens always kept by PFlash (default: 256).",
    )
    parser.add_argument(
        "--pflash-tail-tokens",
        type=int,
        default=2_048,
        help="Trailing prompt tokens always kept by PFlash (default: 2048).",
    )
    parser.add_argument(
        "--pflash-block-size",
        type=int,
        default=128,
        help="Middle-token scoring block size (default: 128).",
    )
    parser.add_argument(
        "--pflash-query-window",
        type=int,
        default=512,
        help="Trailing query window used to score middle blocks (default: 512).",
    )
    parser.add_argument(
        "--pflash-stride-blocks",
        type=int,
        default=8,
        help="Keep every Nth middle block as an anchor during scoring "
        "(0 disables anchors, default: 8).",
    )
    parser.add_argument(
        "--pflash-include-tools",
        action="store_true",
        help="Allow PFlash compression on prompts with tool definitions. "
        "By default tool prompts are skipped for tool-call reliability.",
    )


def _print_profile_banner(server_module) -> None:
    """§4.4: print profile capability list at startup.

    Shows the operator what's actually enabled: profile name, mounted
    routes, skipped routes, spec-decode status, memory watermarks, and
    wired limit. The commercial ops first need is "what is this machine
    actually running?"
    """
    try:
        from ..config import get_config as _get_config

        _cfg = _get_config()
        _profile_name = getattr(_cfg, "profile", None) or "standard"
        _srv = getattr(server_module, "_server", None) or getattr(
            server_module, "server", None
        )
        _mounted = getattr(_srv, "_profile_mounted_routes", []) or []
        _skipped = getattr(_srv, "_profile_skipped_routes", []) or []

        from ..profile import _PRESET_SPEC_DEFAULT

        _spec_default = _PRESET_SPEC_DEFAULT.get(_profile_name, True)
        _spec_flag = getattr(_cfg, "spec_decode_enabled", None)
        if _spec_flag is not None:
            _spec_status = "ON" if _spec_flag else "OFF"
        else:
            _spec_status = "ON(default)" if _spec_default else "OFF(default)"

        _mem_cfg = getattr(_cfg, "memory", None)
        _mem_tier = getattr(_mem_cfg, "tier", "balanced") if _mem_cfg else "balanced"
        _hard_limit = getattr(_mem_cfg, "hard_limit_gb", None) if _mem_cfg else None

        lines = [
            f"  Profile: {_profile_name}  (modalities: {len(_mounted)} routes mounted, {len(_skipped)} skipped)",
        ]
        if _mounted:
            lines.append(f"    Mounted: {', '.join(sorted(_mounted))}")
        if _skipped:
            lines.append(f"    Skipped: {', '.join(sorted(_skipped))}")
        lines.append(f"    Spec decode: {_spec_status}")
        lines.append(
            f"    Memory tier: {_mem_tier}"
            + (f"  (hard limit: {_hard_limit}G)" if _hard_limit else "")
        )

        import os

        _wired = os.environ.get("MTL_WIRED_LIMIT_MB", "")
        if _wired:
            lines.append(
                f"    Wired limit: {int(_wired) // 1024}G (MTL_WIRED_LIMIT_MB={_wired})"
            )

        print()
        print("\n".join(lines))
        print()
    except Exception as e:
        logging.getLogger(__name__).debug("profile banner skipped: %s", e)


def _build_benchmark_context(target_tokens: int) -> str:
    """Build a deterministic long-context filler for the bench command.

    Used by ``--long-prompt-tokens`` to construct repeatable long
    prompts for TTFT replication runs without depending on a real
    long-context corpus. The block is intentionally generic so the
    measurement targets prefill cost, not semantic difficulty.
    """
    if target_tokens <= 0:
        return ""
    block = (
        "Reference context for long prompt benchmarking. "
        "Fusion MLX evaluates prompt prefill latency, prefix cache behavior, "
        "tool instructions, JSON schema preservation, and model output quality. "
        "The assistant must preserve system instructions and answer only the "
        "final user request after reviewing all reference material. "
    )
    approx_block_tokens = max(1, len(block.split()))
    repeats = max(1, target_tokens // approx_block_tokens)
    return (block * repeats).strip()


def _serve_from_model_dir(args):
    # Released --model-dir multi-model server path (1.0/2.0/3.0 contract).
    # Boots the engine-pool server that auto-discovers every model in the
    # directory via create_app(ServerConfig(model_dir)). Mirrors the
    # pre-Rapid-MLX-migration serve_command; kept as the compat path so
    # existing docs/scripts (`serve --model-dir <dir>`) keep working while
    # the Rapid-MLX single-model path (`serve <model>`) remains the default
    # for explicit model selection.
    import logging

    logger = logging.getLogger(__name__)

    host = getattr(args, "host", "0.0.0.0") or "0.0.0.0"
    # Honor an explicit --port 0 (OS-assigned ephemeral port, valid for
    # uvicorn). `or 11434` would collapse 0 -> 11434 since 0 is falsy, so only
    # fall back to the default when the flag was not provided at all.
    # (code-review #75)
    port_raw = getattr(args, "port", None)
    port = 11434 if port_raw is None else int(port_raw)

    # Probe the port BEFORE importing the server: the import chain builds
    # Server() (preload/pinning, model discovery) and this is the path
    # start.sh runs in production, so a stale process holding the port cost a
    # full app boot before uvicorn reported EADDRINUSE. Same skip rules as the
    # single-model serve path — --listen-fd and --host unix: have no TCP port.
    if getattr(args, "listen_fd", None) is None and _uds_path_from_host(host) is None:
        _port_preflight_or_die(host, port, model=args.model_dir)

    from .. import server
    from ..config import ServerConfig

    # Issue #636: stage the CLI --api-key into the server module global
    # BEFORE create_app constructs Server(), whose __init__ auth-sync reads
    # the bare ``_api_key`` global (server.py:696). The text/audio paths
    # stage it via ``server._api_key = server._boot_api_key(args.api_key)``
    # (cli_serve.py:102/1154); this model-dir path previously imported only
    # ``create_app`` and skipped the staging, so ``--api-key X`` was dropped
    # and auth fell through to settings.json — /v1/* rejected X with 401.
    server._api_key = server._boot_api_key(args.api_key)
    server._strict_auth = server._resolve_strict_auth(
        getattr(args, "strict_auth", False)
    )
    create_app = server.create_app

    # Issue #692: --rate-limit 0 must disable the limiter on the model-dir
    # path too. The module-level RateLimiter defaults to enabled=True @ 60rpm
    # (middleware/auth.py). #637 patched only _serve_audio_mode and
    # _stage_server_config; this path built the app directly without calling
    # configure_rate_limiter, so the module default leaked and throttled
    # bursty workloads despite the documented-disable flag. Configure
    # unconditionally and gate on the flag (0 = disabled), matching the
    # other two paths — before create_app, since the limiter is read during
    # app construction the same way server._api_key is (#636 ordering).
    from ..middleware.auth import configure_rate_limiter

    configure_rate_limiter(args.rate_limit, enabled=args.rate_limit > 0)

    config = ServerConfig(
        host=host,
        port=port,
        model_dir=args.model_dir,
        trust_remote_code=getattr(args, "trust_remote_code", False),
    )
    # P1-5 (catch-up G6): event webhook targets from CLI args.
    _webhook_urls = getattr(args, "webhook_url", None) or []
    if _webhook_urls:
        config.webhook_urls = list(_webhook_urls)
        logger.info("Event webhooks configured: %d target(s)", len(_webhook_urls))
    _webhook_secret = getattr(args, "webhook_secret", "") or ""
    if _webhook_secret:
        config.webhook_secret = _webhook_secret
    _webhook_timeout = getattr(args, "webhook_timeout", None)
    if _webhook_timeout is not None:
        config.webhook_timeout_s = float(_webhook_timeout)
    # Tensor-parallel size (plan v4 §六). >1 requires mlx.launch ring.
    _tp_size = getattr(args, "tp_size", None)
    if _tp_size is not None and int(_tp_size) > 1:
        config.scheduler.tp_size = int(_tp_size)
        logger.info("tp_size=%d from --tp-size flag", config.scheduler.tp_size)
    # R-7: profile gate — --profile flag > settings.json profile field > hardware auto-detect.
    # _serve_from_model_dir bypasses _stage_server_config, so replicate the
    # settings.json fallback here too — otherwise start.sh (which runs
    # `serve --model-dir` without --profile) never sees settings.json profile,
    # and Server.__init__ falls through to hardware auto-detect (standard on
    # 128GB), skipping image/video routes.
    _profile = getattr(args, "profile", None)
    if _profile:
        config.profile = _profile
        logger.info("profile from --profile flag: %s", _profile)
    else:
        from .._cli_base import _settings_profile as _sp

        _sp_val = _sp()
        if _sp_val:
            config.profile = _sp_val
            logger.info("profile from settings.json: %s", _sp_val)
    # Sync into the global config singleton so Server.__init__ (which reads
    # get_config().profile as a fallback) and downstream subsystems see it.
    from ..config import get_config as _get_config

    if config.profile:
        _get_config().profile = config.profile
    # §6.3: disabled_modules from settings.json
    from .._cli_base import _settings_disabled_modules as _sdm

    _sdm_val = _sdm()
    if _sdm_val:
        _get_config().disabled_modules = _sdm_val
        logger.info("disabled_modules from settings.json: %s", _sdm_val)

    # OP-901 (defect 4/5): apply memory tier (CLI > settings.json > auto).
    from .._cli_base import apply_settings_memory_tier as _apply_mem

    _apply_mem(config, cli_tier=getattr(args, "memory_tier", "auto"))
    _get_config().memory.tier = config.memory.tier
    _get_config().memory.custom_limit_mb = config.memory.custom_limit_mb

    # --text-only/--no-mllm (#393 escape hatch): map to ServerConfig.force_text
    # so the engine pool loads VLM-family models as BatchedEngine (vision
    # requests fail loudly instead of loading a broken vision tower).
    if getattr(args, "no_mllm", False):
        config.force_text = True
        logger.info(
            "text-only: --text-only/--no-mllm set — pool will load VLM-family "
            "models as text-only BatchedEngine (vision requests will fail)"
        )

    # #2038: capture --prefix-cache/--no-prefix-cache so it can be re-applied
    # after _sched replaces config.scheduler below. The single-model serve
    # path (serve_command.py:604) already reads args.prefix_cache into
    # SchedulerConfig(enable_prefix_cache=...), but the --model-dir discovery
    # path built ServerConfig with defaults and dropped the flag, so
    # --no-prefix-cache was silently ignored.
    _prefix_cache = getattr(args, "prefix_cache", None)

    # Profile-driven spec-decode default (#efficiency, PR#1143 follow-up).
    # The single-model serve_command path resolves profile default-on ->
    # auto at line ~702. But start.sh runs in --model-dir discovery mode
    # (it reads settings.json model.default, which is often unset, falling
    # to discovery), so _serve_from_model_dir is the path that actually
    # runs in production. Without this bridge, every discovery-mode serve
    # ran stock decode with spec decode silently off despite the banner
    # printing "Spec decode: ON(default)". Same argv-explicit detection as
    # serve_command: an explicit --spec-decode none must still win.
    if getattr(args, "spec_decode", "none") == "none":
        import sys as _sys

        _spec_explicit = any(
            a == "--spec-decode" or a.startswith("--spec-decode=") for a in _sys.argv
        )
        if not _spec_explicit:
            _prof_for_spec = config.profile or "standard"
            from ..profile import resolve_spec_decode_from_profile

            _resolved_spec = resolve_spec_decode_from_profile(
                getattr(args, "spec_decode", "none"), _prof_for_spec
            )
            if _resolved_spec is not None:
                args.spec_decode = _resolved_spec
                logger.info(
                    "spec-decode: profile %s default-on -> auto "
                    "(discovery mode; pass --spec-decode none to opt out)",
                    _prof_for_spec,
                )
    # --spec-decode auto: resolve to a concrete method via SpecAutoRouter.
    # Discovery mode serves multiple models, so we can't probe a single
    # model's config.json at boot. Instead, enable n-gram suffix (zero GPU
    # cost, safe for all models) as the default auto resolution. MTP is
    # handled per-model at load time via the BatchedEngine dispatch gate
    # (mtp_model_type reconciliation in serve_command single-model path).
    if getattr(args, "spec_decode", "none") == "auto":
        args.spec_decode = "none"
        args.suffix_decoding = True
        if not getattr(args, "suffix_max_draft", 0):
            args.suffix_max_draft = 8
            args.suffix_max_suffix_len = 4
            args.suffix_min_confidence = 0.3
            args.suffix_min_draft_len = 2
        logger.info(
            "spec-decode: auto -> n-gram suffix (discovery mode, "
            "per-model MTP handled at load time)"
        )
    # Pass spec-decode / dflash2 / dspark CLI flags through to the engine
    # pool's scheduler_config. Without this, --enable-dflash2 +
    # --dflash2-drafter-path are silently dropped in --model-dir mode:
    # _convert_scheduler_config reads ServerConfig.scheduler, which defaults
    # to an empty SchedulerConfig, so VLMBatchedEngine._apply_dflash2 /
    # BatchedEngine._apply_dflash2 see an empty drafter path and skip
    # loading. The single-model serve_command path builds scheduler_config
    # at line ~1856; this mirrors the dflash2/dspark/suffix fields for the
    # multi-model path.
    from ..scheduler.config import SchedulerConfig as _SchedCfg

    _sched = _SchedCfg(
        model_name="",
        spec_decode=getattr(args, "spec_decode", "none"),
        dflash_drafter_path=getattr(args, "dflash_drafter_path", "") or "",
        dflash2_drafter_path=getattr(args, "dflash2_drafter_path", "") or "",
        dflash2_block_size=getattr(args, "dflash2_block_size", 5) or 5,
        dflash2_draft_bits=getattr(args, "dflash2_draft_bits", 4),
        dspark_drafter_path=getattr(args, "dspark_drafter_path", "") or "",
        dspine_drafter_path=getattr(args, "dspine_drafter_path", "") or "",
        dspine_block_size=getattr(args, "dspine_block_size", 16) or 16,
        dspark_draft_quant_bits=getattr(args, "dspark_draft_quant_bits", 8),
        enable_suffix_decoding=getattr(args, "suffix_decoding", False),
        suffix_max_draft=getattr(args, "suffix_max_draft", 0),
        suffix_max_suffix_len=getattr(args, "suffix_max_suffix_len", 0),
        suffix_min_confidence=getattr(args, "suffix_min_confidence", 0.0),
        suffix_min_draft_len=getattr(args, "suffix_min_draft_len", 0),
        chunked_prefill=(getattr(args, "chunked_prefill_tokens", 0) or 0) > 0,
        prefill_step_size=getattr(args, "chunked_prefill_tokens", 4096) or 4096,
        max_cache_blocks=getattr(args, "max_cache_blocks", None),
    )
    # Cache section of settings.json (admin panel writes it here). Without
    # this the --model-dir path always ran the pure-memory prefix cache
    # (cache_dir=None, hot_cache_only=True, 1GiB hot LRU default), so a
    # 128k-token KV working set was evicted before the next request could
    # reconstruct it — cache hit logged, then "paged cache reconstruction
    # failed" and a full re-prefill (cached_tokens=0).
    cache_sj = _load_settings_cache_section(getattr(config, "settings_dir", None))
    # #2169: resident KV byte budget; env wins over settings.json. Read
    # unconditionally — must work when settings.json has no cache section.
    _kv_budget_raw = os.environ.get("FUSION_MLX_RESIDENT_KV_BUDGET", "").strip()
    if not _kv_budget_raw:
        _kv_budget_raw = str(cache_sj.get("resident_kv_budget_bytes") or "").strip()
    if _kv_budget_raw:
        try:
            _sched.resident_kv_budget_bytes = int(float(_kv_budget_raw))
            logger.info(
                "cache settings: resident_kv_budget_bytes=%d (source=%s)",
                _sched.resident_kv_budget_bytes,
                (
                    "env"
                    if os.environ.get("FUSION_MLX_RESIDENT_KV_BUDGET", "").strip()
                    else "settings"
                ),
            )
        except ValueError:
            logger.warning(
                "cache settings: ignoring invalid resident_kv_budget_bytes=%r",
                _kv_budget_raw,
            )
    if cache_sj:
        _ssd_dir = cache_sj.get("paged_ssd_cache_dir") or cache_sj.get("ssd_cache_dir")
        if _ssd_dir:
            _sched.paged_ssd_cache_dir = str(_ssd_dir)
        _hot = _parse_size_to_bytes(cache_sj.get("hot_cache_max_size"))
        if _hot:
            _sched.hot_cache_max_size = _hot
        if "hot_cache_only" in cache_sj:
            _sched.hot_cache_only = bool(cache_sj["hot_cache_only"])
        if cache_sj.get("initial_cache_blocks"):
            _sched.initial_cache_blocks = int(cache_sj["initial_cache_blocks"])
        _ssd_max = _parse_size_to_bytes(cache_sj.get("ssd_cache_max_size"))
        if _ssd_max:
            _sched.paged_ssd_cache_max_size = _ssd_max
        if "boundary_prefix_persist" in cache_sj:
            _sched.boundary_prefix_persist = bool(cache_sj["boundary_prefix_persist"])
        _bp_max = _parse_size_to_bytes(cache_sj.get("boundary_prefix_max_bytes"))
        if _bp_max:
            _sched.boundary_prefix_max_bytes = _bp_max
        _blk_tier = _resolve_block_size_tier(cache_sj)
        if _blk_tier > 0:
            _sched.paged_cache_block_size = _blk_tier
            _sched.paged_cache_block_size_override = _blk_tier
        logger.info(
            "cache settings applied from settings.json: ssd_dir=%s "
            "hot_cache_max=%s hot_cache_only=%s initial_blocks=%s "
            "boundary_prefix_persist=%s",
            _sched.paged_ssd_cache_dir,
            _sched.hot_cache_max_size,
            _sched.hot_cache_only,
            _sched.initial_cache_blocks,
            _sched.boundary_prefix_persist,
        )
    config.scheduler = _sched

    # #2038: apply --prefix-cache/--no-prefix-cache onto both the local
    # ServerConfig.scheduler (consumed by create_app -> Server.config ->
    # EnginePool -> BatchedEngine) and the process-wide config singleton
    # (consumed by /props and other readers). The _SchedCfg(...) constructor
    # above does not take enable_prefix_cache, so the CLI flag would be
    # silently dropped without this re-stamp.
    if _prefix_cache is not None:
        config.scheduler.enable_prefix_cache = bool(_prefix_cache)
        _gc = _get_config()
        _gc.scheduler.enable_prefix_cache = bool(_prefix_cache)
        logger.info(
            "prefix_cache from --prefix-cache flag: %s",
            _prefix_cache,
        )

    logger.info(
        "serve --model-dir=%s host=%s port=%d (multi-model engine-pool server)",
        args.model_dir,
        host,
        port,
    )
    logger.info("serving models from %s on %s:%s", args.model_dir, host, port)

    log_level = getattr(args, "log_level", "INFO")
    if not isinstance(log_level, str):
        log_level = "INFO"
    uvicorn_log_level = log_level.lower()

    from ..server import configure_logging as _configure_logging

    _configure_logging(log_level)

    app = create_app(config)

    _print_profile_banner(server)

    # #569: route --model-dir through the same UDS-aware dispatch the
    # single-model serve path uses (_run_uvicorn → Server.run()), instead
    # of a bare uvicorn.run that treats ``unix:/path`` as a TCP host and
    # fails with Errno 8. Mirror the bind-config stamp so the lifespan
    # "Ready:" banner reports the real listener (uds/host/fd).
    listen_fd = getattr(args, "listen_fd", None)
    host_display, uds_path = _display_host(args.host)

    if uds_path is not None:
        print(
            f"  Starting server on unix socket: {uds_path} "
            "(warming up - this can take a few seconds)"
        )
    elif listen_fd is not None:
        print(
            f"  Starting server on inherited fd {listen_fd} "
            "(warming up — this can take a few seconds)"
        )
    else:
        print(
            f"  Starting server on http://{host_display}:{port} "
            "(warming up — this can take a few seconds)"
        )

    from ..config import get_config

    _cfg = get_config()
    _cfg.bind_host = None
    _cfg.bind_port = None
    _cfg.bind_listen_fd = None
    _cfg.bind_uds = None
    if uds_path is not None:
        _cfg.bind_uds = uds_path
    elif listen_fd is None:
        _cfg.bind_host = host_display
        _cfg.bind_port = port
    else:
        _cfg.bind_listen_fd = listen_fd

    sys.stdout.flush()
    _run_uvicorn(app, args, uvicorn_log_level)


def _boot_guard_checks(args, effective_max_tokens):
    """Run early boot-guard checks (watchdog, extras, dspark fork).

    Returns True if an early fork was taken and the caller should return.
    Calls sys.exit on validation failures.
    """
    import sys

    from .._parent_watchdog import install_parent_watchdog, resolve_expected_ppid

    install_parent_watchdog(resolve_expected_ppid(getattr(args, "watchdog_ppid", None)))

    # [embeddings] extra guard
    if getattr(args, "embedding_model", None):
        from ..embedding import require_mlx_embeddings_or_exit

        require_mlx_embeddings_or_exit()

    # [audio] extra guard
    from ..audio.probe import is_audio_model_alias, require_audio_or_exit

    if is_audio_model_alias(getattr(args, "model", None)):
        require_audio_or_exit(args.model)

    # [dflash] extra guard
    _wants_dflash = getattr(args, "enable_dflash", False) or (
        getattr(args, "spec_decode", "none") == "dflash"
    )
    if _wants_dflash:
        from ..speculative.dflash.eligibility import have_runtime

        if not have_runtime():
            print(
                "\n  Error: --enable-dflash (and --spec-decode dflash) "
                "requires mlx-vlm 0.5.0+ for the DFlash drafter hooks. "
                "Install with: ``pip install 'fusion-mlx[dflash]'``.\n"
            )
            sys.exit(1)

    # [dflash2] extra guard — official z-lab dflash pip pkg (Qwen3.8).
    _wants_dflash2 = getattr(args, "enable_dflash2", False) or (
        getattr(args, "spec_decode", "none") == "dflash2"
    )
    if _wants_dflash2:
        from ..speculative.dflash2 import have_runtime as _dflash2_have_runtime

        if not _dflash2_have_runtime():
            print(
                "\n  Error: --enable-dflash2 (and --spec-decode dflash2) "
                "requires the official dflash pkg. Install with: "
                "``pip install 'fusion-mlx[dflash2]'``.\n"
            )
            sys.exit(1)

        _dflash2_drafter = getattr(args, "dflash2_drafter_path", "")
        if not _dflash2_drafter:
            print(
                "\n  Error: --enable-dflash2 requires --dflash2-drafter-path "
                "(HF id or local path of the DFlash2 draft repo, e.g. "
                "z-lab/Qwen3.8-27B-DFlash2).\n"
            )
            sys.exit(1)

    # [dspark] early fork
    _wants_dspark = getattr(args, "enable_dspark", False) or (
        getattr(args, "spec_decode", "none") == "dspark"
    )
    if _wants_dspark:
        from ..speculative.dspark.eligibility import (
            have_runtime as _dspark_have_runtime,
        )

        if not _dspark_have_runtime():
            print(
                "\n  Error: --enable-dspark (and --spec-decode dspark) requires "
                "dspark-metal (DeepSeek DeepSpec MLX port). Install with "
                "`pip install -e /path/to/dspark-metal` or `uv add dspark-metal`.\n"
            )
            sys.exit(1)

        _dspark_drafter = getattr(args, "dspark_drafter_path", "")
        if not _dspark_drafter:
            print(
                "\n  Error: --enable-dspark requires --dspark-drafter-path "
                "<path-to-converted-mlx-draft>. Convert one with:\n"
                "    dspark-metal-convert deepseek-ai/dspark_qwen3_8b_block7 "
                "--target mlx-community/Qwen3-8B-bf16\n"
            )
            sys.exit(1)

        from ..speculative.dspark.server import run_dspark_server

        if not hasattr(args, "_original_alias") or args._original_alias is None:
            args._original_alias = args.model
        run_dspark_server(
            target_model_repo=args.model,
            drafter_path=_dspark_drafter,
            draft_quant_bits=getattr(args, "dspark_draft_quant_bits", 8),
            host=args.host,
            port=args.port,
            served_model_name=args._original_alias or args.model,
            default_max_tokens=effective_max_tokens,
            uvicorn_log_level=getattr(args, "log_level", "info"),
            enable_thinking=False,
            vlm_dev=getattr(args, "vlm_dev", False),
        )
        return True

    return False


def _autoconfig_parsers(args, logger):
    """Auto-detect tool/reasoning parsers from model name.

    Modifies args.tool_call_parser, args.reasoning_parser, and
    args.enable_auto_tool_choice in place. Calls sys.exit on conflicts.
    """
    import sys

    _opt_out_tool = getattr(args, "no_tool_call_parser", False)
    _opt_out_reasoning = getattr(args, "no_reasoning_parser", False)
    if args.tool_call_parser and _opt_out_tool:
        print(
            "error: --tool-call-parser and --no-tool-call-parser are "
            "mutually exclusive — pick one to override auto-detection.",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.reasoning_parser and _opt_out_reasoning:
        print(
            "error: --reasoning-parser and --no-reasoning-parser are "
            "mutually exclusive — pick one to override auto-detection.",
            file=sys.stderr,
        )
        sys.exit(2)

    _user_explicit_tool_call_parser = bool(args.tool_call_parser)
    if not args.tool_call_parser or not args.reasoning_parser:
        try:
            from ..model_auto_config import detect_model_config

            auto_config = detect_model_config(args.model)
            if auto_config is None:
                # R-27 (#811): detect_model_config returns None for any
                # model whose path matches no alias profile and no regex
                # family pattern. The branches below treat None as "skip",
                # so tool_call_parser / reasoning_parser stay unset — the
                # server boots and serves, but tool calls come back empty
                # and reasoning tags leak into content, which users
                # misread as the model getting dumber. Surface this loudly
                # at startup so the operator knows the model was not
                # classified and tool/reasoning parsing is OFF unless they
                # pass --tool-call-parser / --reasoning-parser explicitly.
                logger.warning(
                    "Auto-config could not classify model '%s' — "
                    "tool-call-parser and reasoning-parser are UNSET. "
                    "Tool calling will silently return empty tool_calls "
                    "and reasoning tags will not be separated. If this "
                    "model supports tool calls or thinking, pass "
                    "--tool-call-parser <name> / --reasoning-parser "
                    "<name> explicitly.",
                    args.model,
                )
            if auto_config:
                if (
                    not args.tool_call_parser
                    and not _opt_out_tool
                    and auto_config.tool_call_parser
                ):
                    args.tool_call_parser = auto_config.tool_call_parser
                    args.enable_auto_tool_choice = True
                    logger.info(
                        f"Auto-configured --tool-call-parser {auto_config.tool_call_parser}"
                    )
                if (
                    not args.reasoning_parser
                    and not _opt_out_reasoning
                    and not args.no_thinking
                    and auto_config.reasoning_parser
                ):
                    args.reasoning_parser = auto_config.reasoning_parser
                    logger.info(
                        f"Auto-configured --reasoning-parser {auto_config.reasoning_parser}"
                    )
        except Exception as e:
            logger.debug(f"Auto-detection failed (non-fatal): {e}")
    if _opt_out_tool:
        logger.info(
            "Tool-call parser auto-detection disabled via --no-tool-call-parser"
        )
    if _opt_out_reasoning:
        logger.info(
            "Reasoning parser auto-detection disabled via --no-reasoning-parser"
        )

    # Misbind check for deepseek_v3 parsers
    try:
        from ..model_auto_config import warn_misbound_deepseek_v3_parser

        misbind_warning = warn_misbound_deepseek_v3_parser(
            args.model, args.tool_call_parser
        )
        if misbind_warning:
            logger.warning(misbind_warning, stacklevel=2)
            if not _user_explicit_tool_call_parser:
                logger.warning(
                    "  Auto-detect note: this binding came from "
                    "AUTO-DETECT, not an explicit --tool-call-parser "
                    "flag. The detect_model_config() regex was fooled "
                    "by the path. Override with --tool-call-parser "
                    "hermes (or whatever your checkpoint actually "
                    "emits) to recover tool-call capability."
                )
    except Exception as e:
        logger.debug(f"deepseek_v3 misbind check failed (non-fatal): {e}")


def _stage_server_config(args, server, logger):
    """Stage all server configuration from CLI args into singletons.

    Returns (cors_origins, gc_control).
    """
    import os
    import sys

    from fusion_mlx.config import get_config as _get_config

    # Alias info for /v1/models
    _get_config().model_alias = getattr(args, "_original_alias", None)

    # R-7: profile gate — --profile flag > settings.json profile field
    _profile_arg = getattr(args, "profile", None)
    if _profile_arg:
        _get_config().profile = _profile_arg
        logger.info("profile from --profile flag: %s", _profile_arg)
    else:
        from .._cli_base import _settings_profile as _sp

        _sp_val = _sp()
        if _sp_val:
            _get_config().profile = _sp_val
            logger.info("profile from settings.json: %s", _sp_val)

    # §6.3: disabled_modules from settings.json
    from .._cli_base import _settings_disabled_modules as _sdm

    _sdm_val = _sdm()
    if _sdm_val:
        _get_config().disabled_modules = _sdm_val
        logger.info("disabled_modules from settings.json: %s", _sdm_val)

    # OP-901 (defect 4/5): apply memory tier (CLI > settings.json > auto).
    from .._cli_base import apply_settings_memory_tier as _apply_mem

    _apply_mem(_get_config(), cli_tier=getattr(args, "memory_tier", "auto"))

    # API key
    server._api_key = server._boot_api_key(args.api_key)
    server._strict_auth = server._resolve_strict_auth(
        getattr(args, "strict_auth", False)
    )

    # P1-5 (catch-up G6): event webhook targets. Stage onto the global
    # config singleton — the single-model serve path constructs Server()
    # without an explicit config, so the singleton is what _create_app
    # falls back to when instance fields are empty.
    _webhook_urls = getattr(args, "webhook_url", None) or []
    if _webhook_urls:
        _get_config().webhook_urls = list(_webhook_urls)
        logger.info("Event webhooks configured: %d target(s)", len(_webhook_urls))
    _webhook_secret = getattr(args, "webhook_secret", "") or ""
    if _webhook_secret:
        _get_config().webhook_secret = _webhook_secret
    _webhook_timeout = getattr(args, "webhook_timeout", None)
    if _webhook_timeout is not None:
        _get_config().webhook_timeout_s = float(_webhook_timeout)

    # Body-size cap
    _max_body_arg = getattr(args, "max_request_bytes", None)
    if _max_body_arg is not None:
        _get_config().max_request_bytes = max(0, int(_max_body_arg))
    else:
        _env_name = "FUSION_MLX_MAX_REQUEST_BYTES"
        _env = os.environ.get(_env_name, "").strip()
        if _env:
            try:
                _get_config().max_request_bytes = max(0, int(_env))
            except ValueError:
                _get_config().max_request_bytes = 8 * 1024 * 1024
                logger.warning(
                    "%s=%r is not an integer; falling back to the 8 MiB default",
                    _env_name,
                    _env,
                )

    # SSE keepalive
    _sse_env_name = "FUSION_MLX_SSE_KEEPALIVE_SECONDS"
    _sse_env = os.environ.get(_sse_env_name, "").strip()
    if _sse_env:
        try:
            _get_config().sse_keepalive_seconds = max(0.0, float(_sse_env))
        except ValueError:
            logger.warning(
                "%s=%r is not a number; falling back to the 20 s default",
                _sse_env_name,
                _sse_env,
            )
            _get_config().sse_keepalive_seconds = 20.0

    # Body-receive idle timeout
    _apply_body_receive_timeout_env(server, logger=logger)

    # CORS
    cors_origins = server.configure_cors_from_env(args.cors_origins)

    # Rate limit
    from ..middleware.auth import configure_rate_limiter

    # Issue #635: configure unconditionally so 0 disables the limiter.
    configure_rate_limiter(args.rate_limit, enabled=args.rate_limit > 0)

    # GC control
    # Audit L23: --gc-control is a BooleanOptionalAction (--no-gc-control
    # is generated by argparse, not a separate flag).
    gc_control = args.gc_control
    _get_config().gc_control = gc_control

    # mDNS/Bonjour cluster advertising
    _cluster_adv = getattr(args, "cluster_advertise", False)
    _cluster_env = os.environ.get("FUSION_MLX_CLUSTER_ADVERTISE", "").strip()
    if _cluster_env.lower() in ("1", "true", "yes"):
        _cluster_adv = True
    _get_config().cluster_advertise = _cluster_adv

    # No-thinking flag
    _get_config().no_thinking = args.no_thinking

    # System prompt pinning
    _get_config().pin_system_prompt = args.pin_system_prompt

    # Tool calling
    if args.enable_auto_tool_choice and args.tool_call_parser:
        _get_config().enable_auto_tool_choice = True
        _get_config().tool_call_parser = args.tool_call_parser
    else:
        _get_config().enable_auto_tool_choice = False
        _get_config().tool_call_parser = None

    # Generation defaults
    if args.default_temperature is not None:
        _get_config().default_temperature = args.default_temperature
    if args.default_top_p is not None:
        _get_config().default_top_p = args.default_top_p
    if args.default_top_k is not None:
        _get_config().default_top_k = args.default_top_k
    if args.default_min_p is not None:
        _get_config().default_min_p = args.default_min_p
    if args.default_min_tokens is not None:
        _get_config().default_min_tokens = args.default_min_tokens
    if args.default_repetition_penalty is not None:
        _get_config().default_repetition_penalty = args.default_repetition_penalty
    if args.default_presence_penalty is not None:
        _get_config().default_presence_penalty = args.default_presence_penalty
    if args.default_frequency_penalty is not None:
        _get_config().default_frequency_penalty = args.default_frequency_penalty

    # Reasoning parser
    if args.reasoning_parser:
        try:
            from ..reasoning import get_parser

            parser_cls = get_parser(args.reasoning_parser)
            _get_config().reasoning_parser = parser_cls()
            _get_config().reasoning_parser_name = args.reasoning_parser
            logger.info(f"Reasoning parser enabled: {args.reasoning_parser}")
        except KeyError as e:
            print(f"Error: {e}")
            sys.exit(1)
        except ImportError as e:
            print(f"Error: Failed to import reasoning module: {e}")
            sys.exit(1)
        except Exception as e:
            print(
                f"Error: Failed to initialize reasoning parser "
                f"'{args.reasoning_parser}': {e}"
            )
            sys.exit(1)
    else:
        _get_config().reasoning_parser = None

    return cors_origins, gc_control


def _print_startup_banner(args, cors_origins, gc_control, logger):
    """Print the startup banner with feature summary."""
    features = []
    if args.enable_auto_tool_choice:
        features.append(f"tools: {args.tool_call_parser}")
    if args.reasoning_parser:
        features.append(f"reasoning: {args.reasoning_parser}")
    auth_feature = _auth_feature_str(args.api_key)
    if auth_feature:
        features.append(auth_feature)
    if args.rate_limit > 0:
        features.append(f"rate-limit: {args.rate_limit}/min")
    if args.cloud_model:
        features.append(f"cloud: {args.cloud_model}")
    if gc_control:
        features.append("gc-control")
    if args.pin_system_prompt:
        features.append("pin-system-prompt")
    if cors_origins:
        features.append(f"cors: {', '.join(cors_origins)}")
    if args.enable_dflash:
        features.append("dflash: single-user")
    if getattr(args, "enable_dflash2", False):
        features.append("dflash2: single-user")
    _profile = getattr(args, "profile", None)
    if not _profile:
        from .._cli_base import _settings_profile as _sp

        _profile = _sp() or "standard"
    features.append(f"profile: {_profile}")
    print()
    print("  🐆 Fusion-MLX")
    print("  ─────────")
    if features:
        print(f"  Features: {', '.join(features)}")
    print(f"  Model: {args.model}")
    # #1929: first-run key UX. Since #350 loopback is NOT anonymous — a serve
    # boot with no configured key 401s every request with no hint. If the
    # effective key (argv > staged > env > settings.json auth.api_key) is
    # absent and anonymous mode is off, print the fix inline so the very
    # first curl succeeds without reading docs.
    if not auth_feature and os.environ.get(
        "FUSION_ALLOW_ANONYMOUS", ""
    ).strip().lower() not in ("1", "true", "yes"):
        print("  Auth: no API key configured — requests will be rejected (401).")
        print("        Set one in ~/.fusion-mlx/settings.json:")
        print(
            '          { "auth": { "api_key": "<output of: openssl rand -hex 32>" } }'
        )
        print("        Then call:")
        print("          curl -s http://127.0.0.1:11434/v1/chat/completions \\")
        print('            -H "Authorization: Bearer $FUSION_MLX_KEY" \\')
        print("            -H 'Content-Type: application/json' \\")
        print(
            '            -d \'{"model":"<model>","messages":'
            '[{"role":"user","content":"hi"}]}\''
        )
    if args.mcp_config:
        print(f"MCP config: {args.mcp_config}")
        os.environ["FUSION_MLX_MCP_CONFIG"] = args.mcp_config


def _apply_mtp_cli_model_type_reconciliation(
    scheduler_config,
    hf_config,
    *,
    has_external_sidecar: bool = False,
):
    # Promote the MTP-eligibility read into scheduler_config.mtp_model_type
    # so the BatchedEngine dispatch gate (dispatch_mtp_inject) sees the vetted
    # target type. Native Qwen3.5/3.6 -> CHAIN promotes model_type; the gemma4
    # sidecar path keys dispatch on the gemma4_unified backbone. Hard-fail when
    # MTP is active but no supported model_type can be resolved - silent
    # fallback would dispatch on an unknown type and crash mid-generation.
    import logging

    logger = logging.getLogger(__name__)
    from fusion_mlx.speculative.mtp.detect import (
        MTPEligibility,
        _detect_mtp_eligibility_verbose,
    )

    # Probe the backbone with has_external_sidecar=False so the real model_type
    # is recovered even when a sidecar overrides eligibility to TREE.
    backbone = _detect_mtp_eligibility_verbose(hf_config, has_external_sidecar=False)
    _CHAIN_SIDECAR_TYPES = {"qwen3_5", "qwen3_5_moe"}
    if has_external_sidecar:
        if backbone.model_type == "gemma4_unified":
            scheduler_config.mtp_model_type = backbone.model_type
            logger.info(
                "MTP sidecar reconciled -> backbone %s (%s)",
                backbone.model_type,
                backbone.reason,
            )
            return
        if backbone.model_type in _CHAIN_SIDECAR_TYPES:
            scheduler_config.mtp_model_type = backbone.model_type
            logger.info(
                "MTP sidecar reconciled -> backbone %s (%s, chain+sidecar)",
                backbone.model_type,
                backbone.reason,
            )
            return
        print(
            "error: --mtp-sidecar requires a gemma4_unified or "
            f"qwen3_5/qwen3_5_moe backbone, "
            f"got model_type={backbone.model_type!r} ({backbone.reason}).",
            file=sys.stderr,
        )
        sys.exit(2)
    if backbone.eligibility is MTPEligibility.CHAIN:
        scheduler_config.mtp_model_type = backbone.model_type
        logger.info(
            "MTP model_type reconciled -> %s (%s)",
            backbone.model_type,
            backbone.reason,
        )
        return
    print(
        "error: MTP enabled but the model is not MTP-eligible "
        "(need a Qwen3.5/3.6 checkpoint with mtp_num_hidden_layers >= 1, "
        f"or --mtp-sidecar <dir>). {backbone.reason}",
        file=sys.stderr,
    )
    sys.exit(2)
