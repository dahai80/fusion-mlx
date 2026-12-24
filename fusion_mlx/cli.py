#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
# SPDX-License-Identifier: Apache-2.0
"""CLI for fusion-mlx.

Commands:
    fusion-mlx serve <model> --port 11434    Start OpenAI-compatible server
    fusion-mlx bench <model>                Run benchmark
    fusion-mlx chat <model>                 Interactive chat REPL

Usage:
    fusion-mlx serve qwen3.5-4b-4bit --port 11434
    fusion-mlx bench qwen3.5-4b-4bit --num-prompts 10
    fusion-mlx chat qwen3.5-4b-4bit
"""

import argparse
import os
import sys

from fusion_mlx._cli_base import (
    _auto_detect_single_cached_model,
    _listen_fd_arg,
    _local_model_dir_exists,
    _log_level_choice,
    _port_arg,
    _print_unknown_model_help,
    _settings_default_model,
)
from fusion_mlx._completion import alias_completer
from fusion_mlx.cli_commands import (
    agents_command,
    chat_command,
    doctor_command,
    info_command,
    models_command,
    ps_command,
    pull_command,
    rm_command,
    telemetry_command,
    upgrade_command,
    web_serve_command,
)
from fusion_mlx.cli_serve import (
    _add_pflash_args,
    bench_command,
    serve_command,
)

_PRIMARY_COMMANDS = ("serve", "chat", "pull", "models", "ps")


def _print_primary_help(parser) -> None:
    """§6.1: print a reduced help screen showing only the 5 primary
    commands + a hint about --help-advanced. Keeps muscle-memory commands
    visible while demoting bench/doctor/convert/cuda-node/etc. to the
    advanced page so the first screen stays scannable.
    """
    from importlib.metadata import version as pkg_version

    try:
        _v = pkg_version("fusion-mlx")
    except Exception:
        _v = "dev"
    print(f"fusion-mlx {_v} — AI inference for Apple Silicon\n")
    print("Primary commands:")
    _help_map = {
        "serve": "Start OpenAI-compatible server",
        "chat": "Interactive chat REPL with a model",
        "pull": "Download a model to the HuggingFace cache",
        "models": "List available model aliases",
        "ps": "List running fusion-mlx servers",
    }
    for _cmd in _PRIMARY_COMMANDS:
        _h = _help_map.get(_cmd, "")
        print(f"  fusion-mlx {_cmd:<10} {_h}")
    print()
    print("Run `fusion-mlx <command> --help` for command-specific options.")
    print("Run `fusion-mlx --help-advanced` to see all advanced subcommands.")


def main():
    from importlib.metadata import version as pkg_version

    try:
        _version = pkg_version("fusion-mlx")
    except Exception:
        _version = "dev"

    parser = argparse.ArgumentParser(
        description="Fusion-MLX: AI inference for Apple Silicon",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  fusion-mlx chat                                      # interactive REPL (defaults to qwen3.5-4b-4bit)
  fusion-mlx chat qwen3.5-9b-4bit --think                   # larger model, surface reasoning
  fusion-mlx serve qwen3.5-9b-4bit --port 11434              # OpenAI-compatible server
  fusion-mlx serve mlx-community/Qwen3.5-9B-4bit       # full HF repo also works
  fusion-mlx models                                    # list all aliases
  fusion-mlx info qwen3.5-9b-4bit                           # show per-alias profile
""",
    )
    parser.add_argument(
        "--version", "-V", action="version", version=f"fusion-mlx {_version}"
    )
    parser.add_argument(
        "--no-telemetry",
        action="store_true",
        help="Disable anonymous usage telemetry for this run "
        "(equivalent to FUSION_MLX_TELEMETRY=0).",
    )
    # §6.1: --help-advanced shows ALL subcommands; default --help shows only
    # the 5 primary commands (serve/chat/pull/models/ps). Intercept before
    # parse_args so argparse's built-in -h/--help never fires.
    parser.add_argument(
        "--help-advanced",
        action="store_true",
        default=False,
        help="Show all subcommands including advanced ones "
        "(bench/doctor/convert/cuda-node/info/agents/...)",
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Serve command. ``allow_abbrev=False`` blocks unique-prefix matches
    # like ``--no-thin`` resolving silently to ``--no-thinking``: with the
    # hidden ``--no-think`` cross-alias added in D4, both flags share the
    # ``--no-thi`` prefix and prefix matching becomes ambiguous (an
    # ambiguity which argparse does NOT report by default for hidden
    # aliases). Force users to type the flag in full.
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start OpenAI-compatible server",
        allow_abbrev=False,
    )
    serve_parser.add_argument(
        "model",
        nargs="?",
        type=str,
        default=None,
        help="Model to serve (alias or HF repo). Omit when using --model-dir.",
    ).completer = alias_completer
    # Released 1.0/2.0/3.0 contract: `serve --model-dir <dir>` boots the
    # multi-model engine-pool server that auto-discovers every model in
    # <dir> via create_app(ServerConfig(model_dir)). Mutually exclusive
    # with the positional <model> (Rapid-MLX single-model path). Restored
    # after the Rapid-MLX migration rerouted `serve` to `serve <model>`;
    # existing docs/scripts keep working.
    serve_parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory containing MLX models (multi-model server). "
        "Mutually exclusive with positional <model>.",
    )
    # FusionMLX macOS app / fusion-mlx-style launch: the app spawns
    # `serve --base-path <dir> --port <port>` where <dir> is the app's data
    # home (default ~/.fusion-mlx). Models live at <base-path>/models, so this
    # is an alias for `--model-dir <base-path>/models` routed to the
    # multi-model engine-pool server. Restored after the Rapid-MLX migration
    # dropped it; without it argparse (allow_abbrev=False) rejects --base-path
    # and the app cannot start its server subprocess.
    serve_parser.add_argument(
        "--base-path",
        default=None,
        help="Base data directory (FusionMLX app / fusion-mlx style); serves "
        "<base-path>/models via the multi-model server. Mutually exclusive "
        "with <model>/--model/--model-dir.",
    )
    # Released 1.0/2.0/3.0 contract: `serve --model <name>` (docs/cli-reference.md
    # documents `fusion-mlx serve --model Qwen3-4B-Q4_K_M`). The Rapid-MLX
    # migration replaced this with a positional <model>; keep both so released
    # scripts and the positional form both work. dest=model_flag avoids clashing
    # with the positional's dest=model; serve_command folds them together.
    serve_parser.add_argument(
        "--model",
        dest="model_flag",
        default=None,
        help="Model to serve (alias or HF repo). Released 1.0/2.0/3.0 "
        "contract; positional <model> is also accepted.",
    )
    serve_parser.add_argument(
        "--served-model-name",
        type=str,
        default=None,
        help="The model name used in the API. If not specified, the model argument is used.",
    )
    serve_parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=["lite", "standard", "full", "turbo"],
        help=(
            "Server profile: lite (LLM text only), standard (LLM + audio + "
            "embeddings + ner + rerank + ocr + spec + mcp), full (everything "
            "including image/video/agent), turbo (full + aggressive cache/spec/"
            "quant defaults). Default: standard (or settings.json profile "
            "field). Controls which routes/engines are mounted."
        ),
    )
    serve_parser.add_argument(
        "--beginner",
        action="store_true",
        default=False,
        help=(
            "One-click beginner preset: lite profile + a small recommended "
            "4-bit model + port 11434. Overrides --profile to lite and, if no "
            "model is given, loads the default beginner model. Safe default "
            "for first-time local LLM use on a 16GB+ Mac."
        ),
    )
    serve_parser.add_argument(
        "--force-disk-check",
        action="store_true",
        help=(
            "Skip the pre-flight disk-space check that aborts when the model "
            "is larger than free disk. Use only if you know the HF cache lives "
            "on a different filesystem (e.g. external drive via HF_HOME)."
        ),
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help=(
            "Host to bind (default: 127.0.0.1). Loopback-only by design "
            "(#1492 iron law): a non-loopback host is refused at startup — "
            "share inference via fusion-gateway (:11432), see "
            "docs/gateway-sole-entry.md. `--host unix:/path` listens on a "
            "Unix domain socket instead of TCP."
        ),
    )
    serve_parser.add_argument("--port", type=int, default=11434, help="Port to bind")
    # Socket activation — let an external supervisor (launchd, systemd,
    # parent process) bind the listening socket and execve into
    # ``fusion-mlx`` with the pre-bound fd. This closes the bind→auth
    # TOCTOU window described in issue #574: no co-located process can
    # land an unauthenticated request between socket bind and FastAPI
    # auth dependency registration, because by the time
    # ``fusion-mlx serve`` runs, the app (with auth dependencies wired
    # into chat/embeddings/audio/models routers) is already constructed
    # before ``uvicorn.run`` starts ``accept()``-ing on the fd.
    #
    # When ``--listen-fd`` is set, ``--host``/``--port`` are IGNORED:
    # the supervisor controls the bind address. The "Ready:" banner
    # prints the inherited fd shape (``Ready: inherited fd N``) — NOT
    # the user-supplied host/port, since those don't reflect the
    # supervisor's actual bind. Setting both ``--listen-fd`` and a
    # non-default ``--port`` is allowed but the port has no effect;
    # the active listener is the inherited fd.
    serve_parser.add_argument(
        "--listen-fd",
        type=_listen_fd_arg,
        default=None,
        metavar="FD",
        help=(
            "File descriptor of a pre-bound listening socket (3-1023). "
            "Used for socket activation (launchd/systemd/parent-process "
            "supervision) — supervisor binds the loopback socket, "
            "validates auth secret, then execve's into fusion-mlx. "
            "When set, --host/--port are ignored for binding."
        ),
    )
    serve_parser.add_argument(
        "--log-level",
        type=_log_level_choice,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level for Python logging and uvicorn (case-insensitive)",
    )
    serve_parser.add_argument(
        "--cluster-advertise",
        action="store_true",
        default=False,
        help=(
            "Advertise this node via mDNS/Bonjour for LAN auto-discovery "
            "(also: FUSION_MLX_CLUSTER_ADVERTISE=1). Off by default to "
            "avoid network broadcast on single-node setups."
        ),
    )
    serve_parser.add_argument(
        "--guard-mode",
        action="store_true",
        default=False,
        help=(
            "Defer SIGTERM shutdown while requests are in flight, until "
            "they drain or the max defer window passes (default 900s; "
            "also: FUSION_MLX_GUARD_MODE=1, "
            "FUSION_MLX_GUARD_MAX_DEFER_SEC). A second SIGTERM overrides "
            "and shuts down immediately (#1456)."
        ),
    )
    serve_parser.add_argument(
        "--max-num-seqs", type=int, default=256, help="Max concurrent sequences"
    )
    serve_parser.add_argument(
        "--max-concurrent-requests",
        type=int,
        default=256,
        help=(
            "Admission cap on in-flight requests (queued + running). When "
            "exceeded, new requests return HTTP 503 with Retry-After. "
            "Default 256; operators on memory-constrained devices may want "
            "to set this near ``--max-num-seqs`` to limit queue depth."
        ),
    )
    serve_parser.add_argument(
        "--prefill-batch-size", type=int, default=8, help="Prefill batch size"
    )
    serve_parser.add_argument(
        "--completion-batch-size", type=int, default=32, help="Completion batch size"
    )
    serve_parser.add_argument(
        "--memory-tier",
        choices=["safe", "balanced", "aggressive", "custom", "auto"],
        default="auto",
        help=(
            "Memory enforcement tier (auto = settings.json "
            "memory.memory_guard_tier if set, else derive from unified "
            "memory size). Mirrors the `python -m fusion_mlx.server` flag "
            "so both entry points accept the same core options (#901)."
        ),
    )
    # Audit L23: --enable-prefix-cache was a store_true/default=True no-op
    # (it could never turn the cache off). One explicit on/off pair now, with
    # the old spellings still accepted on the same destination.
    serve_parser.add_argument(
        "--prefix-cache",
        dest="prefix_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefix caching for repeated prompts (default: enabled)",
    )
    serve_parser.add_argument(
        "--enable-prefix-cache",
        dest="prefix_cache",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Deprecated alias for --prefix-cache",
    )
    serve_parser.add_argument(
        "--disable-prefix-cache",
        dest="prefix_cache",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Deprecated alias for --no-prefix-cache",
    )
    serve_parser.add_argument(
        "--prefix-cache-size",
        type=int,
        default=100,
        help="Max entries in prefix cache (default: 100, legacy mode only)",
    )
    # Memory-aware cache options (recommended for large models)
    serve_parser.add_argument(
        "--cache-memory-mb",
        type=int,
        default=None,
        help="Cache memory limit in MB (default: auto-detect ~20%% of RAM)",
    )
    serve_parser.add_argument(
        "--cache-memory-percent",
        type=float,
        default=0.20,
        help="Fraction of available RAM for cache if auto-detecting (default: 0.20)",
    )
    serve_parser.add_argument(
        "--no-memory-aware-cache",
        action="store_true",
        help="Disable memory-aware cache, use legacy entry-count based cache",
    )
    # R15-P1 (task #303): radix-tree prefix-cache index. Default ``radix``
    # accelerates lookup and accounts for cross-request prefix dedup on
    # shared-system-prompt workloads. ``hash`` is the legacy bisect path,
    # kept as an escape hatch if a regression is found in production.
    serve_parser.add_argument(
        "--prefix-cache-index",
        type=str,
        default="radix",
        choices=("radix", "hash"),
        help=(
            "Prefix-cache lookup index: 'radix' (default, R15-P1) uses a "
            "token trie for O(prefix_len) lookups and surfaces dedup-bytes-"
            "saved on /metrics; 'hash' falls back to the legacy bisect-over-"
            "sorted-keys path."
        ),
    )
    # KV cache quantization options
    # ``--kv-cache-dtype`` (R15 task #300) is the canonical knob: int4 is
    # the new default because Apple Silicon decode is memory-bandwidth-
    # bound and a 4×-smaller KV cache cuts bandwidth proportionally
    # (mlx#3134 UMA discussion, Feb 2026 — Phi-3.5-mini +1.1%
    # throughput, 3.2× more context room on Qwen2.5-14B). The
    # safelist in :mod:`fusion_mlx.kv_cache_dtype` auto-downgrades
    # sliding-window (Gemma 3, GPT-OSS) and MLA (DeepSeek V3+,
    # Kimi-K2.5) families to bf16 where int4 breaks decode quality.
    # ``--reasoning`` pins to int8 for AIME-class hard math where
    # sub-4-bit drops -20pt on thinking variants.
    #
    # Qwen3.5-9B-4bit bench (M3, 292-tok prompt, 5×400-tok decode median):
    # int4 113.6 tok/s / 119 ms TTFT / 5388 MB RSS vs bf16 113.7 tok/s /
    # 120 ms TTFT / 5392 MB RSS — int4 is a free swap at this size; the
    # +1.1 % / 3.2× headroom land at multi-k contexts (PR #910 comment).
    serve_parser.add_argument(
        "--kv-cache-dtype",
        type=str,
        default="int4",
        choices=["bf16", "int8", "int4"],
        help=(
            "KV cache dtype (R15 #300, default: int4). Apple Silicon decode "
            "is memory-bandwidth-bound; int4 yields ~4× less bandwidth per "
            "decode step with 97-98%% quality retention. Sliding-window "
            "(Gemma 3, GPT-OSS) and MLA (DeepSeek V3+, Kimi K2.5) models "
            "auto-downgrade to bf16. Use --reasoning for AIME / hard math."
        ),
    )
    serve_parser.add_argument(
        "--reasoning",
        action="store_true",
        default=False,
        help=(
            "Reasoning profile: pins --kv-cache-dtype to int8 regardless of "
            "the dtype flag (sub-4-bit drops -20pt on AIME-class math for "
            "Qwen3 thinking variants)."
        ),
    )
    # LSA (latent sparse attention) decode for qwen3_5 checkpoints
    # (Qwen3.8 family). --lsa-map is the distilled d-lsa projection map
    # (safetensors, validated fail-loud at boot); conflicts with
    # --kv-cache-turboquant (enforced in serve_command).
    serve_parser.add_argument(
        "--enable-lsa",
        action="store_true",
        default=False,
        help="Enable LSA sparse decode for qwen3_5 full-attention layers "
        "(top-p bucket selection + sink + window). Requires --lsa-map.",
    )
    serve_parser.add_argument(
        "--lsa-map",
        dest="lsa_map_path",
        type=str,
        default=None,
        help="Path to the LSA projection map (safetensors) distilled for "
        "this checkpoint. Required when --enable-lsa is set.",
    )
    serve_parser.add_argument(
        "--tier-weights",
        dest="tier_weights_path",
        type=str,
        default=None,
        help="Path to trained three-tier prefill weights (safetensors). "
        "When set with --enable-lsa, full-attention layer prefill above the "
        "tier threshold runs the three-tier kernel instead of dense SDPA.",
    )
    serve_parser.add_argument(
        "--tier-latent-clamp",
        dest="tier_latent_clamp",
        type=float,
        default=None,
        help="Clamp on three-tier latent logits. Counteracts latent-collapse "
        "extrapolation on long-context prefill; None disables clamping.",
    )
    # TurboQuant KV cache compression (experimental, R15 Phase 4).
    #
    # Accepts an optional mode value:
    #   --kv-cache-turboquant              → V-only legacy (v4)
    #   --kv-cache-turboquant v4           → V-only explicit
    #   --kv-cache-turboquant k8v4         → K-8bit + V-4bit mix (R15 Phase 4)
    #   --kv-cache-turboquant none         → explicit off-switch (#2075):
    #       disables TurboQuant even when the model alias carries a
    #       turboquant_tier default (resolved in serve_command).
    #
    # The bare-flag form preserves PR #157 backward compatibility.
    serve_parser.add_argument(
        "--kv-cache-turboquant",
        nargs="?",
        const="v4",
        default=None,
        choices=["v4", "k8v4", "none"],
        help="TurboQuant KV-cache compression mode. ``v4`` (default when "
        "the flag is bare) is V-only 3-4 bit Lloyd-Max with K in FP16; "
        "``k8v4`` is the R15 Phase 4 mix — K at 8-bit Walsh-Hadamard + V at "
        "4-bit Lloyd-Max (~4.6x KV compression on dense models); ``none`` "
        "explicitly disables TurboQuant even when the model alias defaults "
        "it on. Experimental — the compression modes take over the V cache, "
        "so pair them with --kv-cache-dtype bf16 rather than a quantized "
        "dtype.",
    )
    serve_parser.add_argument(
        "--kv-cache-turboquant-bits",
        type=int,
        default=None,
        choices=[3, 4],
        help="V-side bit width for TurboQuant (default: auto-select by head_dim — "
        "3-bit for head_dim>=96, 4-bit for head_dim=64). Ignored when "
        "--kv-cache-turboquant=k8v4 (V is pinned to 4-bit there).",
    )
    serve_parser.add_argument(
        "--kv-cache-turboquant-group-size",
        type=int,
        default=32,
        help="Group size for TurboQuant V-side quantization (default: 32)",
    )
    serve_parser.add_argument(
        "--paged-ssd-turboquant",
        action="store_true",
        default=False,
        help="Compress paged SSD cold-tier blocks to TurboQuant packed states "
        "before the disk write (~3x smaller on disk; E1 measured restore "
        "faster than fp16). Restore dequantizes through the existing "
        "__turboquant_v2__ path. Only affects blocks saved to the SSD "
        "cold tier while the flag is on.",
    )
    # R15-P1 (task #296): disk-backed KV checkpointing at 256-tok boundaries.
    # 0 disables the feature entirely (no scheduler-hot-path cost, no
    # ~/.cache/fusion-mlx/kv_checkpoints/ directory creation); the default
    # 256 matches MLX-LM's KVCache.step and LMCache's external-chunk size
    # so the on-disk shape aligns with the in-memory shape on reload.
    serve_parser.add_argument(
        "--kv-disk-checkpoint-interval",
        type=int,
        default=256,
        help=(
            "Token interval at which the scheduler snapshots KV state to "
            "~/.cache/fusion-mlx/kv_checkpoints/ for resume / shared-prefix "
            "reload (R15 #296, default 256). 0 disables. Pairs with the "
            "FUSION_MLX_KV_CHECKPOINT_MAX_BYTES env var (default 20 GiB) "
            "for the oldest-first disk-cap eviction policy."
        ),
    )
    serve_parser.add_argument(
        "--stream-interval",
        type=int,
        default=1,
        help="Tokens to batch before streaming (1=smooth, higher=throughput)",
    )
    serve_parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Default max tokens for generation (default: 32768)",
    )
    # Audit L23: store_true/default=True meant the flag could never turn
    # batching off, and nothing reads the value. Accepted-and-warned instead
    # of silently lying about a knob that does not exist.
    serve_parser.add_argument(
        "--continuous-batching",
        dest="continuous_batching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Continuous batching is always enabled; --no-continuous-batching "
            "is accepted for compatibility and ignored."
        ),
    )
    # DFlash — block-diffusion drafter speculative decoding (z-lab / mlx-vlm).
    # Currently single-user serial mode; runs a dedicated DFlash server that
    # bypasses BatchedEngine. Eligible aliases declare ``supports_dflash=true``
    # in aliases.json (dense, ≥8-bit, drafter available — qwen3.5-27b-8bit
    # is the only validated one today). PoC: 1.83–2.18× on Qwen3.5-27B-8bit.
    serve_parser.add_argument(
        "--enable-dflash",
        action="store_true",
        default=False,
        help="Enable DFlash speculative decoding (block-diffusion drafter, "
        "single-user serial mode). Requires a DFlash-eligible alias "
        "(see ``fusion-mlx info <alias>``). Loads the drafter from the "
        "alias's ``dflash_draft_model`` field. Install with "
        "``pip install 'fusion-mlx[dflash]'``.",
    )
    serve_parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Fraction of device memory for Metal allocation limit and emergency "
        "cache clear threshold (0.0-1.0, default: 0.90). Increase to 0.95 for "
        "large models (200GB+) that need more memory headroom.",
    )
    # Paged cache options (experimental)
    serve_parser.add_argument(
        "--paged-cache-block-size",
        type=int,
        default=64,
        help="Tokens per cache block (default: 64)",
    )
    serve_parser.add_argument(
        "--max-cache-blocks",
        type=int,
        default=1000,
        help="Maximum number of cache blocks (default: 1000)",
    )
    # Chunked prefill
    serve_parser.add_argument(
        "--chunked-prefill-tokens",
        type=int,
        default=0,
        help="Max prefill tokens per scheduler step (0=disabled). "
        "Breaks large prompts into chunks to prevent concurrent requests from starving. "
        "Recommended for Claude Code and agentic workloads with large tool schemas: "
        "--chunked-prefill-tokens 2048",
    )
    # Task #292: opt-in for ``/v1/audio/*`` routes on a text-only server.
    # The audio-mode boot path (``fusion-mlx serve kokoro`` etc.) auto-
    # enables the routes via the registry hit — this flag is the
    # escape hatch for operators who want the audio router mounted
    # alongside a text engine (e.g. side-car deployments that proxy the
    # audio paths to a separate process). Mirrors the ``--enable-mtp``
    # / ``--enable-dflash`` pattern so the surface stays consistent.
    serve_parser.add_argument(
        "--enable-audio",
        action="store_true",
        default=False,
        help="Mount the ``/v1/audio/*`` routes even when the loaded model "
        "is text-only. Useful for side-car deployments that proxy audio "
        "requests to a separate process. Audio-capable models "
        "(kokoro / whisper / parakeet / chatterbox / vibevoice / voxcpm) "
        "auto-mount the routes — this flag is only needed on text-mode boots.",
    )
    # MTP (Multi-Token Prediction)
    serve_parser.add_argument(
        "--enable-mtp",
        action="store_true",
        default=False,
        help="Enable MTP (Multi-Token Prediction) for models with built-in MTP heads. "
        "Uses cache snapshot/restore for speculative generation.",
    )
    serve_parser.add_argument(
        "--mtp-num-draft-tokens",
        type=int,
        default=1,
        help="Number of draft tokens per MTP step (default: 1)",
    )
    serve_parser.add_argument(
        "--mtp-optimistic",
        action="store_true",
        default=False,
        help="Skip MTP acceptance check for maximum speed. "
        "~5-10%% wrong tokens. Best for chat, not for code.",
    )
    serve_parser.add_argument(
        "--mtp-sidecar",
        dest="mtp_sidecar",
        default=None,
        help="Path to an MTP assistant-drafter sidecar directory (gemma4 "
        "unified MTP). When set, MTP dispatch keys on the gemma4_unified "
        "backbone and the sidecar supplies the draft heads. Mutually "
        "exclusive with native Qwen3.5/3.6 MTP (--spec-decode mtp).",
    )
    # R15-P1 #302: native Qwen3.5/3.6 MTP via vendored mlx-lm PR #990.
    # Lives next to the existing ``--enable-mtp`` (Qwen3-Next runtime
    # injection) rather than replacing it because the two paths target
    # DIFFERENT architectures — Qwen3-Next uses a hybrid Gated-DeltaNet
    # + attention layout that the existing ``_install_mtp`` patches
    # at the BatchGenerator level, while Qwen3.5/3.6 uses a
    # GatedDeltaNet + MTP-head split that needs the PR #990
    # ``mtp_generate_step`` loop (cache rollback, n_confirmed split,
    # probabilistic acceptance). Coexistence keeps existing dogfood
    # users on ``--enable-mtp`` working while the new path is opt-in.
    #
    # Default ``none`` because the lossless contract has not yet been
    # verified end-to-end against a converted Qwen3.5/3.6 checkpoint
    # (R15-P1 follow-up bench is GPU-contended with Stage B Viterbi
    # conversion). The CLI rejects ``--spec-decode mtp`` at boot if
    # the loaded model's ``config.json`` lacks
    # ``mtp_num_hidden_layers >= 1`` so an operator who passes the
    # flag against a non-eligible model sees a clear error rather
    # than silent fallback.
    serve_parser.add_argument(
        "--spec-decode",
        dest="spec_decode",
        choices=["none", "mtp", "dflash", "dflash2", "dspark", "auto"],
        default="none",
        help=(
            "R15-P1 model-side speculative decode. "
            "``none`` (default) disables; ``mtp`` enables Qwen3.5/3.6 "
            "native MTP via vendored mlx-lm PR #990 — requires a "
            "checkpoint converted with the PR #990 sanitize() path "
            "that preserves ``mtp.*`` weights; ``dflash`` enables the "
            "block-diffusion drafter from arxiv 2410.04097 (R15-P1 "
            "#313) for Qwen3.5/3.6 with a bound drafter (default "
            "block size 16); ``dflash2`` enables the official z-lab "
            "DFlash2 pkg (block-diffusion + CandidateSelector) for "
            "Qwen3.8 dense targets — requires --dflash2-drafter-path; "
            "``dspark`` enables DeepSeek DeepSpec lossless block "
            "speculative decode; ``auto`` asks SpecAutoRouter to pick "
            "at boot from the model's shape and drafter flags — "
            "MTP-eligible checkpoints get ``mtp``, everything else "
            "gets n-gram suffix decoding (zero GPU cost). "
            "Drafter-backed methods (dflash/dflash2/dspark) stay "
            "operator-selected even under ``auto``. Rejects at boot "
            "if the model doesn't qualify so misuse fails loud."
        ),
    )
    serve_parser.add_argument(
        "--mtp-chain-k",
        dest="mtp_chain_k",
        type=int,
        default=2,
        help=(
            "AWSD Phase A: MTP autoregressive chain-of-K depth. "
            "K=2 (default, production) drafts 2 tokens by applying "
            "the MTP head twice "
            "serially (no GPU sync tax, unlike EAGLE/Medusa parallel "
            "heads), then verifies all 3 positions in one backbone "
            "forward — amortises the 14GB weight read over ~3 tokens. "
            "Only active with --spec-decode mtp on the singleton "
            "(single-request) text path; hybrid GDN models use "
            "per-position SSM snapshots for partial-accept rollback. "
            "Clamped to [1, 4]. Lossless: rejected drafts roll back."
        ),
    )
    # R15-P1 #313: DFlash drafter HF path override. Empty by default
    # so the side-registry's per-alias binding wins; an operator who
    # wants to swap the default drafter for a fine-tuned variant can
    # pass this without editing the registry.
    serve_parser.add_argument(
        "--dflash-drafter-path",
        dest="dflash_drafter_path",
        default="",
        help=(
            "Override the per-alias DFlash drafter HF path. "
            "Defaults to the empty string, in which case "
            "fusion_mlx.speculative.dflash.drafter_registry resolves "
            "the drafter for the loaded alias. Only consulted when "
            "--spec-decode dflash is set; ignored otherwise."
        ),
    )
    # DFlash2 — block-diffusion speculative decoding via the official z-lab
    # dflash pip pkg (DFlash2DraftModel + CandidateSelector). Self-contained
    # generator runs the full propose->verify->rollback loop; the scheduler
    # pulls accepted tokens via dflash2_spec_step. Primary target: Qwen3.8-27B
    # (15->~70 t/s). Block size capped at 5 for MLX quantized verify. Install
    # with ``pip install 'fusion-mlx[dflash2]'``.
    serve_parser.add_argument(
        "--enable-dflash2",
        action="store_true",
        default=False,
        help="Enable DFlash2 block-diffusion speculative decoding (z-lab dflash "
        "pkg, single-user serial mode). Requires a Qwen3.8 dense target and a "
        "DFlash2 draft repo passed via --dflash2-drafter-path. Install with "
        "``pip install 'fusion-mlx[dflash2]'``.",
    )
    serve_parser.add_argument(
        "--dflash2-drafter-path",
        dest="dflash2_drafter_path",
        default="",
        help="HF id or local path of the DFlash2 draft repo (e.g. "
        "z-lab/Qwen3.8-27B-DFlash2). Required when --enable-dflash2 is set.",
    )
    serve_parser.add_argument(
        "--dflash2-block-size",
        dest="dflash2_block_size",
        type=int,
        default=5,
        help="DFlash2 block size — candidates per draft forward (default 5). "
        "Capped at 8 (dflash_config.block_size); larger verify widths are "
        "matmul-inefficient on MLX quantized weights.",
    )
    serve_parser.add_argument(
        "--dflash2-draft-bits",
        dest="dflash2_draft_bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="Quantization bits for the DFlash2 draft model (default 4, the "
        "official z-lab MLX recommendation). 4-bit halves draft weight "
        "traffic with no measurable acceptance loss.",
    )
    # DSpark — DeepSeek DeepSpec lossless block speculative decoder.
    # Self-contained DSparkGenerator loads its own target + converted MLX
    # draft (drafter taps the target's own hidden states) and runs a
    # propose→verify loop with distribution-preserving rejection sampling
    # (lossless). Draft checkpoints: deepseek-ai/dspark_qwen3_{4b,8b,14b}
    # _block7; targets must be Qwen3 4B/8B/14B bf16. Early-forks the serve
    # path into a dedicated single-user-serial DSpark server (like audio
    # mode). PoC target: ~1.7x on Qwen3-8B-bf16 + q8 draft.
    serve_parser.add_argument(
        "--enable-dspark",
        action="store_true",
        default=False,
        help="Enable DSpark speculative decoding (DeepSeek DeepSpec lossless "
        "block spec-decode, single-user serial mode). Requires a Qwen3 "
        "bf16 target (4B/8B/14B) and a converted MLX draft — pass "
        "--dspark-drafter-path. Convert a draft with "
        "``dspark-metal-convert deepseek-ai/dspark_qwen3_8b_block7 "
        "--target mlx-community/Qwen3-8B-bf16``.",
    )
    serve_parser.add_argument(
        "--dspark-drafter-path",
        dest="dspark_drafter_path",
        default="",
        help="Path to the converted MLX DSpark draft directory (produced by "
        "dspark-metal-convert). Required when --enable-dspark is set.",
    )
    # DSpine — Tencent parallel-drafter spec decode over target intermediate
    # layer hiddens (#1549). Qwen3-family dense targets only; greedy (T=0)
    # requests. Draft checkpoint: tencent/Qwen3-8B-DSpine-b16.
    serve_parser.add_argument(
        "--dspine-drafter-path",
        dest="dspine_drafter_path",
        default="",
        help="Local path to the DSpine draft checkpoint (e.g. "
        "tencent/Qwen3-8B-DSpine-b16). Enables DSpine parallel-drafter "
        "speculative decoding for Qwen3 dense targets; greedy requests "
        "only.",
    )
    serve_parser.add_argument(
        "--dspine-block-size",
        dest="dspine_block_size",
        type=int,
        default=16,
        help="DSpine draft block size — candidates per draft round "
        "(default 16, matching the -b16 checkpoints).",
    )
    # Boot-time LoRA adapter (Phase B LoRA slice 1). Applies a PEFT LoRA
    # adapter at model load via mlx_lm.load(adapter_path=...). Single-model
    # ``serve --model`` path only; multi-model ``--model-dir`` per-model LoRA
    # is a follow-up. Per-request runtime hot-swap IS supported via the
    # request ``adapters`` field (engine_pool per-request adapter dispatch).
    serve_parser.add_argument(
        "--lora-path",
        dest="lora_path",
        default=None,
        help="Path to a PEFT LoRA adapter directory (adapter_config.json) to "
        "apply at boot. Fuses the adapter into the base model weights via "
        "mlx_lm.load(adapter_path=...). Single-model ``serve --model`` only; "
        "ignored by multi-model ``--model-dir``. Per-request adapter hot-swap "
        "is supported at runtime via the request ``adapters`` field "
        "(see engine_pool per-request adapter dispatch).",
    )
    serve_parser.add_argument(
        "--dspark-draft-quant-bits",
        dest="dspark_draft_quant_bits",
        type=int,
        default=8,
        help="Quantization bits for the DSpark draft model (default 8). "
        "Lower bits speed the drafter forward at some acceptance cost.",
    )
    serve_parser.add_argument(
        "--vlm-dev",
        dest="vlm_dev",
        action="store_true",
        default=False,
        help="[.dev/experimental] Enable multimodal (image) input on the DSpark "
        "server's /v1/chat/completions. Only takes effect under --enable-dspark "
        "with a qwen3_vl target; images are dropped (with a warning) otherwise. "
        "Also honored via the DSPARK_VLM_DEV=1 env var.",
    )
    # SuffixDecoding — drafter-free spec-decode using a suffix tree over
    # generated tokens. Big wins on agent/tool/JSON workloads (3-5x);
    # ~zero overhead on free-form chat. Pure-attention only.
    serve_parser.add_argument(
        "--suffix-decoding",
        action="store_true",
        default=False,
        help="Enable SuffixDecoding spec-decode (drafter-free, statistical). "
        "Speedup is workload-dependent: 3-5x on tool-call/JSON/code-edit, "
        "~1x on free-form chat. Auto-disabled on hybrid models "
        "(Qwen3.5/3.6, Granite4, Mamba/Jamba/RWKV).",
    )
    serve_parser.add_argument(
        "--suffix-max-draft",
        type=int,
        default=8,
        help="Max draft tokens per verify step (default: 8). "
        "Verify forward cost grows linearly with this.",
    )
    serve_parser.add_argument(
        "--suffix-max-suffix-len",
        type=int,
        default=4,
        help="Max k-gram length indexed for suffix matching (default: 4).",
    )
    serve_parser.add_argument(
        "--suffix-min-confidence",
        type=float,
        default=0.3,
        help="Vote confidence floor for draft truncation (default: 0.3). "
        "Lower → more optimistic drafts; higher → fewer but more reliable.",
    )
    serve_parser.add_argument(
        "--suffix-min-draft-len",
        type=int,
        default=2,
        help="Skip the verify forward when drafter returns fewer than "
        "this many tokens (default: 2). Protects free-form chat from "
        "verify overhead on weak 1-token drafts. Set to 1 to verify "
        "every draft (more aggressive; can regress chat).",
    )
    # Prefill step size
    serve_parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=2048,
        help="Chunk size for prompt prefill processing. Larger values use more memory "
        "but can improve prefill throughput. (default: 2048)",
    )
    # MCP options
    serve_parser.add_argument(
        "--mcp-config",
        type=str,
        default=None,
        help="Path to MCP configuration file (JSON/YAML) for tool integration",
    )
    # Security options
    # ``--api-key`` accepts an inline value OR falls back to settings.json
    # auth.api_key (via _boot_api_key, which also admits the internal
    # sidecar env transport so a bearer never lands in argv/ps — that
    # path is internal plumbing, NOT an operator convention, #1492).
    # Inline value still works for backwards-compat with existing
    # scripts; if both are set, the inline value wins.
    serve_parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help=(
            "API key for authentication (if not set, falls back to "
            "settings.json auth.api_key; if neither, no auth required)"
        ),
    )
    serve_parser.add_argument(
        "--strict-auth",
        action="store_true",
        default=False,
        help=(
            "Refuse to start unless an API key is configured (--api-key or "
            "settings.json auth.api_key), and reject "
            "FUSION_ALLOW_ANONYMOUS. For gateway-fronted deployments where "
            ":11434 must never serve anonymous requests (#1381). Also "
            "FUSION_MLX_STRICT_AUTH=1 / settings.json auth.strict."
        ),
    )
    serve_parser.add_argument(
        "--cors-origins",
        type=str,
        nargs="+",
        default=None,
        metavar="ORIGIN",
        help=(
            "Allowed CORS origins (default: * for all origins). "
            "Example: --cors-origins http://localhost:3000 https://myapp.com"
        ),
    )
    serve_parser.add_argument(
        "--rate-limit",
        type=int,
        default=0,
        help="Rate limit requests per minute per client (0 = disabled)",
    )
    # P1-5 (catch-up G6): event webhooks + SSE.
    serve_parser.add_argument(
        "--webhook-url",
        type=str,
        action="append",
        default=None,
        metavar="URL",
        help=(
            "Event webhook POST target (repeatable). Receives JSON event "
            "bodies signed with HMAC-SHA256 in X-Fusion-Signature"
        ),
    )
    serve_parser.add_argument(
        "--webhook-secret",
        type=str,
        default="",
        help="HMAC-SHA256 secret for webhook event signatures",
    )
    serve_parser.add_argument(
        "--webhook-timeout",
        type=float,
        default=3.0,
        help="Webhook POST timeout in seconds (default: 3.0)",
    )
    # Hard cap on per-request body size — DoS defense.
    # See ``fusion_mlx/middleware/body_size.py`` for the rationale (pre-fix:
    # a 10 MB body silently ran a ~60 s full prefill on a 27B alias before
    # the client timed out; rapid-desktop#273 + #463). Default 8 MiB fits
    # a 128k-token prompt with tool schemas; 0 disables the cap.
    serve_parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=None,
        help=(
            "Maximum HTTP request body size in bytes (default: 8 MiB = "
            "8388608). Requests over this cap are rejected with HTTP 413 "
            "before JSON parsing or tokenization runs. 0 disables the cap. "
            "Falls back to the FUSION_MLX_MAX_REQUEST_BYTES env var if unset."
        ),
    )
    # Tool calling options
    serve_parser.add_argument(
        "--enable-auto-tool-choice",
        action="store_true",
        help="Enable auto tool choice for supported models. Use --tool-call-parser to specify which parser to use.",
    )
    serve_parser.add_argument(
        "--tool-call-parser",
        type=str,
        default=None,
        # Choices NOT enforced at argparse level — the canonical set is the
        # ToolParserManager registry, which has ~39 entries (canonical
        # names + per-family aliases like ``deepseek_v31``, ``llama4``,
        # ``moonshot`` for kimi, ``nous`` for hermes). The argparse hard-
        # coded list drifted to 19 over multiple releases and rejected
        # legitimate aliases users discovered via ``fusion-mlx info``.
        # Validation now happens post-parse in
        # ``_validate_tool_call_parser_choice`` against the live registry.
        # v0.6.63 onboarding sweep finding #1.
        help=(
            "Select the tool call parser for the model. Canonical options: "
            "auto (auto-detect), mistral, qwen/qwen3/qwen3_xml (reasoning models, "
            "<tool_call>JSON</tool_call> format), qwen3_coder/qwen3_coder_xml "
            "(Coder model, <function=NAME> XML format), llama/llama3/llama4, "
            "hermes/nous, deepseek/deepseek_v3/deepseek_v31, kimi/moonshot/kimi_k2, "
            "granite/granite3, nemotron/nemotron3, xlam, functionary/meetkai, "
            "glm47/glm4, minimax/minimax_m2, harmony/gpt-oss/gpt_oss, "
            "gemma4/gemma_4, seed_oss/seed. "
            "Run `python -c 'from fusion_mlx.tool_parsers import ToolParserManager;"
            "print(sorted(ToolParserManager.tool_parsers))'` for the live list. "
            "Required for --enable-auto-tool-choice."
        ),
    )
    # Tool logits bias (jump-forward decoding for tool call structural tokens)
    serve_parser.add_argument(
        "--enable-tool-logits-bias",
        action="store_true",
        default=False,
        help="Bias logits toward structural tool call tokens for faster generation. "
        "Only active when --tool-call-parser is also set. Currently supports minimax.",
    )
    # Reasoning parser options - choices loaded dynamically from registry
    from .reasoning import list_parsers

    reasoning_choices = list_parsers()
    serve_parser.add_argument(
        "--reasoning-parser",
        type=str,
        default=None,
        choices=reasoning_choices,
        help=(
            "Enable reasoning content extraction with specified parser. "
            "Extracts <think>...</think> tags into reasoning_content field. "
            f"Options: {', '.join(reasoning_choices)}."
        ),
    )
    serve_parser.add_argument(
        "--no-thinking",
        action="store_true",
        default=False,
        help=(
            "Disable reasoning/thinking parser even if auto-detected. "
            "Thinking tokens will appear as regular content. "
            "Useful for faster responses when chain-of-thought is not needed."
        ),
    )
    # Hidden cross-alias mirroring ``chat --no-thinking`` (see the chat
    # parser for the full rationale). ``serve --no-think`` lands on the
    # same ``no_thinking`` destination so users who reach for the shorter
    # name don't get an ``unrecognized arguments`` error.
    serve_parser.add_argument(
        "--no-think",
        dest="no_thinking",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    serve_parser.add_argument(
        "--no-tool-call-parser",
        dest="no_tool_call_parser",
        action="store_true",
        default=False,
        help=(
            "Force-disable tool-call parser auto-detection from the alias "
            "profile. Escape hatch (SOP §10) when AliasProfile's auto-"
            "selected parser misfires for a specific deployment. Mutually "
            "exclusive with --tool-call-parser."
        ),
    )
    serve_parser.add_argument(
        "--no-reasoning-parser",
        dest="no_reasoning_parser",
        action="store_true",
        default=False,
        help=(
            "Force-disable reasoning parser auto-detection from the alias "
            "profile. Distinct from --no-thinking (which also suppresses "
            "the chain-of-thought prompt template) — this flag ONLY skips "
            "the auto-config step. Mutually exclusive with --reasoning-parser."
        ),
    )
    # SOP §10 profile-override escape hatches. Pair every binary
    # auto-routing field with both force-on and force-off CLI flags so
    # users always have an override path when the AliasProfile
    # auto-detection misfires. Registered in
    # tests/test_no_mllm_flag.py::test_auto_routing_flags_have_force_on_and_force_off_pair.
    serve_parser.add_argument(
        "--force-hybrid",
        dest="force_hybrid",
        action="store_true",
        default=False,
        help=(
            "Force-treat the model as a hybrid (linear-attention / Mamba) "
            "architecture even when AliasProfile says otherwise. Disables "
            "spec/suffix decode paths that are unsound on hybrids. "
            "Mutually exclusive with --no-hybrid."
        ),
    )
    serve_parser.add_argument(
        "--no-hybrid",
        dest="no_hybrid",
        action="store_true",
        default=False,
        help=(
            "Force-treat the model as non-hybrid (full attention) even when "
            "AliasProfile says it's hybrid. Use when the profile mis-labels "
            "your model and you want spec/suffix decode enabled. "
            "Mutually exclusive with --force-hybrid."
        ),
    )
    serve_parser.add_argument(
        "--force-spec-decode",
        dest="force_spec_decode",
        action="store_true",
        default=False,
        help=(
            "Force-enable speculative-decode eligibility even when "
            "AliasProfile says the model doesn't support it. Risky on "
            "hybrid models — use only when you've verified the profile "
            "is wrong. Mutually exclusive with --no-spec-decode."
        ),
    )
    serve_parser.add_argument(
        "--no-spec-decode",
        dest="no_spec_decode",
        action="store_true",
        default=False,
        help=(
            "Force-disable speculative-decode eligibility (suffix / MTP / "
            "DFlash) even when AliasProfile says the model supports it. "
            "Mutually exclusive with --force-spec-decode."
        ),
    )
    # #516 — HarmonyStreamingRouter auto-upgrade escape hatches (G11).
    # PR #515 introduced an auto-upgrade from the legacy harmony state
    # machine to openai-harmony's StreamableParser for matched-vocab
    # gpt-oss tokenizers. The auto-detection is conservative (three-layer
    # compat check) but the SOP requires every binary auto-routing
    # decision expose both force-on and force-off CLI flags.
    serve_parser.add_argument(
        "--force-openai-harmony-streaming",
        dest="force_openai_harmony_streaming",
        action="store_true",
        default=False,
        help=(
            "Force-on: construct HarmonyStreamingRouter even when the "
            "compat gate would reject. Use to debug a regression in the "
            "gate itself; production should leave this off. Mutually "
            "exclusive with --no-openai-harmony-streaming."
        ),
    )
    serve_parser.add_argument(
        "--no-openai-harmony-streaming",
        dest="no_openai_harmony_streaming",
        action="store_true",
        default=False,
        help=(
            "Force-off: skip the HarmonyStreamingRouter upgrade and use "
            "the legacy custom harmony state machine even on matched-vocab "
            "gpt-oss tokenizers. Escape hatch for a hypothetical false "
            "positive in the compat gate. Mutually exclusive with "
            "--force-openai-harmony-streaming."
        ),
    )
    # GC control (Tier 0 optimization). Audit L23: --gc-control was a
    # store_true/default=True no-op paired with a separate --no-gc-control;
    # one BooleanOptionalAction now generates both spellings.
    serve_parser.add_argument(
        "--gc-control",
        dest="gc_control",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Python GC pausing during generation to avoid latency spikes (default: enabled)",
    )
    # Pinned prefix cache (Tier 0 optimization)
    serve_parser.add_argument(
        "--pin-system-prompt",
        action="store_true",
        default=False,
        help="Auto-pin system prompt in prefix cache to prevent eviction under memory pressure",
    )
    # Multimodal option
    serve_parser.add_argument(
        "--no-mllm",
        "--text-only",
        dest="no_mllm",
        action="store_true",
        help="Force load model as text-only LLM even when auto-detection would route it to the multimodal/VLM path. Escape hatch for incomplete vision-tower checkpoints (#393) and text-only forks of multimodal architectures whose config.json still declares vision_config.",
    )
    # Remote-code models (e.g. Kimi-Linear) need explicit opt-in at both
    # the model auto-class and the tokenizer load.
    serve_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Trust remote code (custom modeling/tokenizer code from the repo)",
    )
    # Generation defaults
    serve_parser.add_argument(
        "--default-temperature",
        type=float,
        default=None,
        help="Override default temperature for all requests (default: use model default)",
    )
    serve_parser.add_argument(
        "--default-top-p",
        type=float,
        default=None,
        help="Override default top_p for all requests (default: use model default)",
    )
    serve_parser.add_argument(
        "--default-top-k",
        type=int,
        default=None,
        help="Override default top_k for all requests (default: use model default)",
    )
    serve_parser.add_argument(
        "--default-min-p",
        type=float,
        default=None,
        help="Override default min_p for all requests (default: use model default)",
    )
    serve_parser.add_argument(
        "--default-min-tokens",
        type=int,
        default=None,
        help=(
            "Suppress EOS until N tokens were generated for all requests "
            "(default: 0 = disabled). Guards against empty greedy responses "
            "on near-tie first-token distributions (#1690)"
        ),
    )
    serve_parser.add_argument(
        "--default-repetition-penalty",
        type=float,
        default=None,
        help="Override default repetition_penalty for all requests (default: use model default)",
    )
    serve_parser.add_argument(
        "--default-presence-penalty",
        type=float,
        default=None,
        help="Override default presence_penalty for all requests (default: use model default)",
    )
    serve_parser.add_argument(
        "--default-frequency-penalty",
        type=float,
        default=None,
        help="Override default frequency_penalty for all requests (default: use model default)",
    )
    # Cloud routing options
    serve_parser.add_argument(
        "--cloud-model",
        type=str,
        default=None,
        help="Cloud model string for litellm (e.g. 'anthropic/claude-sonnet-4-5-20250929'). "
        "When set, large-context requests are routed to the cloud provider.",
    )
    serve_parser.add_argument(
        "--cloud-threshold",
        type=int,
        default=20000,
        help="New token threshold to trigger cloud routing (default: 20000). "
        "Only requests with more new (uncached) tokens than this are routed.",
    )
    serve_parser.add_argument(
        "--cloud-api-base",
        type=str,
        default=None,
        help="Custom API base URL for cloud model (for OpenAI-compatible providers like Zhipu).",
    )
    serve_parser.add_argument(
        "--cloud-api-key",
        type=str,
        default=None,
        help="API key for cloud model (overrides environment variable).",
    )
    serve_parser.add_argument(
        "--cloud-consent",
        action="store_true",
        help="Consent to cloud fallback (RT-12 gate). Prompts above "
        "--cloud-threshold may leave the local process. Without this flag, "
        "--cloud-model routes nothing to the cloud and only logs suppressed "
        "fallbacks.",
    )
    # Embedding model option
    serve_parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help=(
            "Pre-load an embedding model at startup (e.g. "
            "mlx-community/embeddinggemma-300m-6bit). Requires the "
            "[embeddings] extra: pip install 'fusion-mlx[embeddings]'."
        ),
    )
    # Parent-PID watchdog (rapid-desktop issue #449). When set, the
    # sidecar polls ``os.getppid()`` every 2 s and self-terminates if
    # the parent dies (re-parent to launchd / init on macOS/Linux). The
    # supervisor passes its own PID at spawn so a SIGKILL on the desktop
    # cannot leave a 30 GB orphan holding the model + port. ``0`` /
    # negative / unset disables. The ``FUSION_MLX_WATCHDOG_PPID`` env var
    # is honoured as a fallback when the CLI flag is omitted; the flag
    # wins when both are present.
    serve_parser.add_argument(
        "--watchdog-ppid",
        type=int,
        default=None,
        metavar="PID",
        help=(
            "Self-terminate when the parent with this PID dies (defeats "
            "orphan-sidecar after SIGKILL on the supervisor). Honors "
            "$FUSION_MLX_WATCHDOG_PPID as a fallback. Set to 0 / unset to "
            "disable."
        ),
    )
    # Tensor-parallel size (plan v4 §六). Must run under mlx.launch when >1.
    serve_parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Tensor-parallel degree for sharded serving. 1 (default) = "
            "plain tp1 path. Values >1 require the process to run under "
            "mlx.launch with the sharded checkpoint (tp_manifest)."
        ),
    )
    # PFlash long-prompt prefill compression (#287). Off by default; see
    # fusion_mlx/pflash.py for the design and the prefix-cache bypass.
    _add_pflash_args(serve_parser)
    # O5.6: regroup serve --help into categories (Core/Memory/Scheduler/...)
    # without touching the add_argument calls.
    from fusion_mlx._cli_grouping import regroup_serve_help

    regroup_serve_help(serve_parser)
    # Bench command
    bench_parser = subparsers.add_parser("bench", help="Run benchmark")
    # O4.2: MFA per-shape tuning microbench -> JSON tuning table loaded by
    # dispatch_policy._tuning_lookup (env FUSION_MFA_TUNING_TABLE).
    tune_parser = subparsers.add_parser(
        "tune-mfa",
        help="Micro-benchmark attention backends per shape -> tuning table",
    )
    tune_parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output JSON path (default ~/.fusion-mlx/mfa_tuning_table.json)",
    )
    bench_parser.add_argument(
        "model", type=str, help="Model to benchmark"
    ).completer = alias_completer
    bench_parser.add_argument(
        "--force-disk-check",
        action="store_true",
        help=(
            "Skip the pre-flight disk-space check that aborts when the model "
            "is larger than free disk. Use only if you know the HF cache lives "
            "on a different filesystem (e.g. external drive via HF_HOME)."
        ),
    )
    bench_parser.add_argument(
        "--num-prompts", type=int, default=10, help="Number of prompts"
    )
    # #1588 thermal protocol: pre-run GPU idle window. Default 0 keeps
    # quick benches quick; comparative runs should pass 600 (10 min) so
    # cool-vs-heat-soaked numbers are never mixed.
    bench_parser.add_argument(
        "--thermal-idle-s",
        type=float,
        default=0.0,
        help=(
            "GPU idle seconds before the run (thermal protocol, #1588). "
            "Use 600 for comparative runs; results record idle_before_s "
            "and per-window decode ms/step drift."
        ),
    )
    bench_parser.add_argument(
        "--thermal-warmup-s",
        type=float,
        default=0.0,
        help=(
            "Sustained GPU warm-up seconds after idle, before measurement "
            "(clock-phase protocol). A bench that starts cold lands in the "
            "ramp phase (141-153 tok/s class) while the same engine peaks "
            "at 165-169 in the boost window — standardize the phase so "
            "comparative runs match. Results record warmup_before_s and a "
            "phase tag (ramping/steady/throttling, near_best flag)."
        ),
    )
    bench_parser.add_argument(
        "--max-tokens", type=int, default=100, help="Max tokens per prompt"
    )
    bench_parser.add_argument(
        "--max-num-seqs", type=int, default=32, help="Max concurrent sequences"
    )
    bench_parser.add_argument(
        "--prefill-batch-size", type=int, default=8, help="Prefill batch size"
    )
    bench_parser.add_argument(
        "--completion-batch-size", type=int, default=16, help="Completion batch size"
    )
    # Audit L23: same no-op pair as serve; one on/off switch plus the legacy
    # spellings on the same destination.
    bench_parser.add_argument(
        "--prefix-cache",
        dest="prefix_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefix caching (default: enabled)",
    )
    bench_parser.add_argument(
        "--enable-prefix-cache",
        dest="prefix_cache",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Deprecated alias for --prefix-cache",
    )
    bench_parser.add_argument(
        "--disable-prefix-cache",
        dest="prefix_cache",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Deprecated alias for --no-prefix-cache",
    )
    bench_parser.add_argument(
        "--prefix-cache-size",
        type=int,
        default=100,
        help="Max entries in prefix cache (default: 100, legacy mode only)",
    )
    # Memory-aware cache options (recommended for large models)
    bench_parser.add_argument(
        "--cache-memory-mb",
        type=int,
        default=None,
        help="Cache memory limit in MB (default: auto-detect ~20%% of RAM)",
    )
    bench_parser.add_argument(
        "--cache-memory-percent",
        type=float,
        default=0.20,
        help="Fraction of available RAM for cache if auto-detecting (default: 0.20)",
    )
    bench_parser.add_argument(
        "--no-memory-aware-cache",
        action="store_true",
        help="Disable memory-aware cache, use legacy entry-count based cache",
    )
    # Paged cache options (experimental)
    bench_parser.add_argument(
        "--paged-cache-block-size",
        type=int,
        default=64,
        help="Tokens per cache block (default: 64)",
    )
    bench_parser.add_argument(
        "--max-cache-blocks",
        type=int,
        default=1000,
        help="Maximum number of cache blocks (default: 1000)",
    )
    # Community benchmark submission. Mutually-exclusive with the
    # freeform bench above — when --submit is set the standardized
    # B=1 runner takes over and every other knob is ignored.
    bench_parser.add_argument(
        "--submit",
        action="store_true",
        help=(
            "Run the standardized B=1 community benchmark and open a PR to "
            "community-benchmarks/. Locks every comparability knob; ignores "
            "the freeform --num-prompts / --max-tokens / --max-num-seqs args."
        ),
    )
    bench_parser.add_argument(
        "--sampled",
        action="store_true",
        help=(
            "With --submit, run the bench at temp=0.7/top_p=0.9 instead of "
            "greedy. Stored as a separate 'sampled' bucket — useful for "
            "comparing against Artificial Analysis-style real-world numbers."
        ),
    )
    bench_parser.add_argument(
        "--notes",
        type=str,
        default=None,
        help=(
            "Optional free-text annotation attached to the submission "
            "(e.g. 'on battery', 'fresh boot'). Max 200 chars."
        ),
    )
    bench_parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help=(
            "Path to the Fusion-MLX git checkout. Defaults to the current "
            "working directory. The --submit flow writes the JSON file and "
            "opens the PR from this checkout."
        ),
    )
    # --tier: user-facing tier dispatcher (PR #2). Mutually-exclusive
    # with --submit (PR #3 will consolidate them, but for now the two
    # are independent code paths).
    bench_parser.add_argument(
        "--tier",
        type=str,
        choices=["smoke", "speed", "harness", "all"],
        default=None,
        help=(
            "Run one of the standardized validation tiers: "
            "'smoke' (boot + 1 prompt), "
            "'speed' (B=1 perf probe), "
            "'harness' (5 first-class agent harnesses: "
            "codex/opencode/hermes/aider/langchain), "
            "'all' (smoke → speed → harness sequentially, abort on smoke "
            "fail). Boots the model server exactly once per invocation."
        ),
    )
    bench_parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help=(
            "For --tier: attach to an already-running server at this URL "
            "(e.g. http://localhost:11434) instead of booting one. Used by "
            "release_check_m3.sh G7b to reuse the gauntlet's server."
        ),
    )
    bench_parser.add_argument(
        "--long-prompt-tokens",
        type=int,
        default=0,
        help="Approximate reference-context tokens to prepend to each "
        "benchmark prompt. Used with --pflash auto/always for "
        "long-prompt TTFT replication (#287).",
    )
    _add_pflash_args(bench_parser)

    # Convert — HF -> MLX conversion + weight quantization (wraps mlx-lm
    # convert). fusion-mlx had no convert command; users had to call
    # ``python -m mlx_lm convert`` directly. Adds model-alias resolution so
    # ``fusion-mlx convert qwen3.5-9b --quant-bits 4`` works the same way as
    # every other fusion-mlx subcommand. Note: this is WEIGHT quantization
    # (saved to disk); TurboQuant KV-cache compression is a separate runtime
    # knob (``--kv-cache-turboquant``) and is not a weight format.
    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert a HuggingFace model to MLX format (optionally quantized)",
    )
    convert_parser.add_argument(
        "model",
        help="Model alias (e.g. qwen3.5-9b) or HF repo (org/name)",
    ).completer = alias_completer
    convert_parser.add_argument(
        "--out",
        "-o",
        default=None,
        help="Output directory (default: ./<model-basename>)",
    )
    convert_parser.add_argument(
        "--quant-bits",
        type=int,
        default=None,
        choices=[2, 3, 4, 6, 8],
        help="Quantize weights to N bits (enables quantization). "
        "Omit for a plain MLX (bf16) conversion.",
    )
    convert_parser.add_argument(
        "--quant-group-size",
        type=int,
        default=64,
        help="Group size for weight quantization (default: 64)",
    )
    convert_parser.add_argument(
        "--quant-mode",
        type=str,
        default="affine",
        choices=["affine", "mxfp4", "nvfp4", "mxfp8"],
        help="Quantization mode (default: affine). affine uses --quant-bits/--quant-group-size. "
        "mxfp4/nvfp4/mxfp8 are fixed-width float modes (mlx main) that ignore "
        "--quant-bits/--quant-group-size and use per-mode defaults; setting one of "
        "these modes enables quantization on its own.",
    )
    convert_parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["bf16", "fp16", "fp32"],
        help="Cast weights to this dtype (default: keep source dtype)",
    )
    convert_parser.add_argument(
        "--dequantize",
        action="store_true",
        default=False,
        help="Dequantize a quantized model back to float",
    )
    convert_parser.add_argument(
        "--preserve-mtp",
        action="store_true",
        default=False,
        help="Keep the checkpoint's native MTP head in the converted model. "
        "Loads the source through the vendored MTP-patched model class so "
        "the mtp.* tensors survive sanitize + quantization (stock mlx-lm "
        "convert strips them when the model class carries no head). "
        "Required before serving with --spec-decode mtp.",
    )
    convert_parser.add_argument(
        "--upload-repo",
        default=None,
        help="Upload the converted model to this HF repo (e.g. org/name)",
    )
    convert_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Allow custom modeling code from the source repo",
    )
    convert_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite the output directory if it already exists and is not empty",
    )

    # Models command. ``ls`` is registered as a top-level alias that
    # defaults to ``models --cached`` (the locally-cached view) — two
    # muscle-memory entry points, one underlying impl.
    models_parser = subparsers.add_parser("models", help="List available model aliases")
    models_parser.add_argument(
        "--cached",
        action="store_true",
        default=False,
        help="Only list models that are downloaded to the local HuggingFace "
        "cache (alias, HF repo, size on disk, last modified).",
    )
    # Released 1.0/2.0/3.0 `models` contract (docs/cli-reference.md): the
    # default view queries the running server's /v1/models, so --host/--port
    # target it. Restored after the Rapid-MLX migration dropped them; defaults
    # match the released parser (localhost:11434).
    models_parser.add_argument(
        "--host", default="localhost", help="Server host (default: localhost)"
    )
    models_parser.add_argument(
        "--port", type=int, default=11434, help="Server port (default: 11434)"
    )
    subparsers.add_parser(
        "ls",
        help="List models in the local HuggingFace cache (alias for `models --cached`)",
    )

    # CUDA node (#365) — vLLM-powered Windows CUDA backend node.
    cuda_node_parser = subparsers.add_parser(
        "cuda-node",
        help="Start vLLM Windows CUDA backend node (OpenAI-compatible, heavy LLM)",
    )
    cuda_node_parser.add_argument(
        "model", help="Heavy model to serve (HF repo, e.g. Qwen/Qwen2.5-72B-Instruct)"
    )
    cuda_node_parser.add_argument(
        "--host", default="127.0.0.1", help="Bind host (default loopback)"
    )
    cuda_node_parser.add_argument("--port", type=int, default=11434, help="Bind port")
    cuda_node_parser.add_argument(
        "--api-key",
        default=None,
        help="API key gating inference routes. "
        "REQUIRED when --host is non-loopback (CL-2 #811 audit 0906).",
    )
    cuda_node_parser.add_argument(
        "--tensor-parallel-size", "-tp", type=int, default=1, help="vLLM TP size"
    )
    cuda_node_parser.add_argument(
        "--gpu-memory-utilization", type=float, default=0.90, help="vLLM GPU mem util"
    )
    cuda_node_parser.add_argument(
        "--quantization", default=None, help="fp8 / awq / gptq / None"
    )
    cuda_node_parser.add_argument(
        "--max-model-len", type=int, default=None, help="Max model context length"
    )
    cuda_node_parser.add_argument(
        "--trust-remote-code", action="store_true", help="Trust remote code"
    )
    cuda_node_parser.add_argument(
        "--no-cluster-advertise",
        action="store_true",
        help="Disable mDNS cluster advertising",
    )

    # Version + help — utility commands that mirror the existing flags but
    # are scriptable as plain subcommands.
    subparsers.add_parser("version", help="Show version number")
    help_parser = subparsers.add_parser("help", help="Show help for a subcommand")
    help_parser.add_argument(
        "subcommand", nargs="?", help="Subcommand to show help for (omit for top-level)"
    )

    # Pull / rm / ps — Ollama-style cache and process management.
    pull_parser = subparsers.add_parser(
        "pull", help="Download a model to the HuggingFace cache (no server)"
    )
    pull_parser.add_argument(
        "model", help="Model alias (e.g. qwen3.5-4b-4bit) or HF repo (org/name)"
    ).completer = alias_completer
    rm_parser = subparsers.add_parser(
        "rm", help="Remove a cached model from the HuggingFace cache"
    )
    rm_parser.add_argument(
        "model", help="Model alias (e.g. qwen3.5-4b-4bit) or HF repo (org/name)"
    ).completer = alias_completer
    rm_parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip the confirmation prompt and remove the model immediately.",
    )
    subparsers.add_parser("ps", help="List running fusion-mlx servers")

    # Lifecycle — managed background server control (macOS app / Homebrew).
    # Delegates to the FusionMLX.app control socket or `brew services`.
    for _name, _help_text in (
        ("start", "Start fusion-mlx as a managed background server"),
        ("stop", "Stop the managed background fusion-mlx server"),
        ("restart", "Restart the managed background fusion-mlx server"),
    ):
        _lifecycle_parser = subparsers.add_parser(
            _name,
            help=_help_text,
            description=_help_text,
        )
        _lifecycle_parser.add_argument(
            "--timeout",
            type=float,
            default=60.0,
            help="Seconds to wait for the macOS app/server to reach the requested state",
        )
        if _name in {"start", "restart"}:
            _lifecycle_parser.add_argument(
                "--no-wait",
                action="store_true",
                help="Return after sending the request without waiting for server health",
            )

    # Upgrade — detect install method and run the right upgrade command
    upgrade_parser = subparsers.add_parser(
        "upgrade",
        help="Upgrade fusion-mlx to the latest version (brew / pip / install.sh)",
    )
    upgrade_parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip the confirmation prompt and run the upgrade immediately.",
    )
    upgrade_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Print the detected install method and the upgrade command, "
            "then exit without running it."
        ),
    )

    # Chat — interactive REPL backed by a (spawned or existing) server.
    # ``run`` is exposed as a subparser alias purely for Ollama-muscle-memory
    # parity (``ollama run <model>``). Both names route to ``chat_command``.
    chat_parser = subparsers.add_parser(
        "chat",
        aliases=["run"],
        help="Interactive chat REPL with a model",
        description=(
            "Interactive chat REPL with a model.\n\n"
            "Note: 'fusion-mlx run' is an alias for 'chat' (Ollama compatibility)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # See serve_parser for the rationale: ``--think``/``--no-think`` +
        # ``--thinking``/``--no-thinking`` cross-aliases create ambiguous
        # prefixes that argparse silently resolves to whichever flag was
        # added first.
        allow_abbrev=False,
    )
    chat_parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Model alias (e.g. qwen3.5-4b-4bit) or HF repo (org/name). "
        "Omit to use default_model from settings.json, or qwen3.5-4b-4bit.",
    ).completer = alias_completer
    chat_parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="System prompt prepended to the conversation",
    )
    chat_parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable thinking/reasoning mode (default: off in chat REPL — "
        "reasoning models like Qwen3.5 otherwise leak raw chain-of-thought "
        "and can loop until max-tokens). Use --think to surface reasoning, "
        "--no-think is also accepted for back-compat.",
    )
    # Hidden cross-alias for users who picked up the ``--no-thinking`` muscle
    # memory from ``fusion-mlx serve``. ``serve --no-thinking`` and
    # ``chat --no-think`` mean different things internally (server-side
    # parser disable vs. per-request ``enable_thinking=false``), but the
    # flag-name difference trips users. We accept the wrong-side name as
    # an alias for the right-side semantics: ``chat --no-thinking`` simply
    # forwards to the same destination as ``--no-think``.
    chat_parser.add_argument(
        "--no-thinking",
        dest="think",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    chat_parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max tokens per assistant response (default: 2048; raised to "
        "4096 when --think is set so reasoning + answer fit the budget).",
    )
    chat_parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    chat_parser.add_argument(
        "--port",
        type=_port_arg,
        default=None,
        help="Connect to existing server on 127.0.0.1:<port> instead of spawning",
    )
    chat_parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Connect to existing server URL (e.g. http://host:11434) "
        "instead of spawning. Overrides --port.",
    )
    chat_parser.add_argument(
        "--ready-timeout",
        type=int,
        default=600,
        help="Seconds to wait for the spawned server to become ready (default: 600)",
    )
    chat_parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for a key-protected server (falls back to "
        "settings.json auth.api_key)",
    )
    chat_parser.add_argument(
        "--response-timeout",
        type=int,
        default=600,
        help="Seconds to wait for a single assistant response (default: 600)",
    )

    # Info command — show the per-model profile (parsers + capability gates)
    info_parser = subparsers.add_parser(
        "info",
        help="Show the per-model profile for a model name or alias",
    )
    info_parser.add_argument(
        "model",
        help="Model alias (e.g. qwen3.5-4b-4bit) or HF repo (e.g. mlx-community/SmolLM3-3B-4bit)",
    ).completer = alias_completer

    # Agents command
    agents_parser = subparsers.add_parser(
        "agents", help="List, configure, and test agent integrations"
    )
    agents_parser.add_argument(
        "agent_name",
        nargs="?",
        default=None,
        help="Agent name (e.g. hermes, goose, aider). Omit to list all.",
    )
    agents_parser.add_argument(
        "--setup",
        action="store_true",
        help="Auto-configure the agent to point at this server",
    )
    agents_parser.add_argument(
        "--test",
        action="store_true",
        help="Run integration tests for this agent",
    )
    agents_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model to use (default: auto-detect from running server)",
    ).completer = alias_completer
    agents_parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:11434/v1",
        help="Fusion-MLX server URL (default: http://localhost:11434/v1)",
    )
    agents_parser.add_argument(
        "--agent-version",
        type=str,
        default=None,
        help="Agent version for version-specific config (e.g. 0.8.5)",
    )

    # Doctor command — pure env-health probe (≤5 s, no model load, no server).
    # Model-validation tiers (smoke/check/full/benchmark) moved to
    # ``fusion-mlx bench --tier ...`` as of v0.7.22.
    #
    # The legacy positional ``tier`` plus ``--model``, ``--models``, and
    # ``--update-baselines`` are intentionally retained (SUPPRESSed from
    # --help) for one release so users hitting the old form
    # ``fusion-mlx doctor check --model qwen3.5-9b-4bit`` get the actionable
    # bench redirect from ``doctor_command`` instead of an argparse
    # ``unrecognized arguments`` wall. Codex review round 1 flagged this:
    # rejecting at argparse-time defeated the redirect. Drop these in a
    # future release once telemetry confirms no one's still calling them.
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Check environment health (Python, packages, HF cache, network, ...)",
    )
    doctor_parser.add_argument(
        "tier",
        nargs="?",
        default=None,
        choices=["smoke", "check", "full", "benchmark"],
        help=argparse.SUPPRESS,
    )
    doctor_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print the underlying probe detail for each check",
    )
    doctor_parser.add_argument(
        "--fix",
        action="store_true",
        help="Attempt automatic fixes for detected issues "
        "(mirror fallback, port conflict, cache quota)",
    )
    # Legacy compatibility shims — accepted-but-ignored so the redirect
    # message in ``doctor_command`` can fire (see comment above).
    doctor_parser.add_argument(
        "--model",
        default=None,
        help=argparse.SUPPRESS,
    )
    doctor_parser.add_argument(
        "--models",
        default=None,
        help=argparse.SUPPRESS,
    )
    doctor_parser.add_argument(
        "--update-baselines",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    # Web module serve (#1276) — web/dist static + engine API reverse proxy
    # + shell gateway registration. Lives in admin/webserve.py.
    web_serve_parser = subparsers.add_parser(
        "web-serve",
        help="Serve the web monitor UI (web/dist) + engine API proxy on :11471",
    )
    web_serve_parser.add_argument(
        "--port",
        type=int,
        default=11471,
        help="Port for the web module bridge (default: 11471)",
    )
    web_serve_parser.add_argument(
        "--host",
        default=None,
        help="Bind address (default: FUSION_BIND_HOST or 127.0.0.1)",
    )

    # Telemetry subcommand — opt-in anonymous usage data (Issue #236).
    # See fusion_mlx/telemetry/ for what we collect / don't collect, and
    # the README "Telemetry" section for the user-facing summary.
    telemetry_parser = subparsers.add_parser(
        "telemetry",
        help="Manage anonymous usage telemetry (opt-in)",
    )
    telemetry_subparsers = telemetry_parser.add_subparsers(
        dest="telemetry_action",
        help="Telemetry actions",
    )
    telemetry_subparsers.add_parser(
        "status", help="Show whether telemetry is enabled and why"
    )
    telemetry_subparsers.add_parser(
        "enable", help="Opt in to anonymous usage telemetry"
    )
    telemetry_subparsers.add_parser(
        "disable", help="Opt out of anonymous usage telemetry"
    )
    telemetry_subparsers.add_parser(
        "preview",
        help="Print a sample payload showing exactly what telemetry would send",
    )
    telemetry_subparsers.add_parser(
        "reset",
        help="Delete the consent + client-id files (next run re-prompts)",
    )

    # Share subcommand — expose a local serve behind a public fusionmlx.com URL.
    try:
        from fusion_mlx.share.cli import register as _register_share

        _register_share(subparsers)
    except ModuleNotFoundError:
        pass

    # Launch subcommand — one-shot bootstrap that patches IDE/agent
    # client configs (Cline, Claude Code, Continue, Cursor) to route
    # at the local fusion-mlx server. See GH issue #566 for motivation.
    # Registered AFTER share so the help-text ordering reads
    # serve→…→share→launch, matching the rough "more common first" flow.
    try:
        from fusion_mlx.launch.cli import register as _register_launch

        _register_launch(subparsers)
    except ModuleNotFoundError:
        pass

    # D2.7/G12: ppl — perplexity on oq calibration corpus, quant-cost label.
    from fusion_mlx.cli_ppl import add_ppl_parser

    add_ppl_parser(subparsers)

    # Shell tab completion via argcomplete. Must fire before parse_args:
    # when the shell completion handler invokes us with the
    # ``_ARGCOMPLETE`` env var set, this function short-circuits before
    # any heavy import paths or model resolution runs, so the user gets
    # snappy ``fusion-mlx chat gemma-4-<TAB>`` even on a cold shell.
    #
    # ``_action_conflicts`` and ``_seen_non_default_actions`` are
    # populated by argcomplete inside ``IntrospectiveArgumentParser._
    # parse_known_args`` — but option completion (``finders.py:_
    # action_allowed``) reads them before parsing has run on a
    # subparser, raising ``AttributeError`` on the first Tab. We
    # pre-walk the parser tree and seed empty containers so completion
    # works at the very first keystroke. Issue tracked upstream at
    # kislyuk/argcomplete (no mutex groups → conflict set is just
    # empty; this is the documented null-init).
    def _preinit_argcomplete_state(p: argparse.ArgumentParser) -> None:
        if not hasattr(p, "_action_conflicts"):
            p._action_conflicts = {}  # type: ignore[attr-defined]
        if not hasattr(p, "_seen_non_default_actions"):
            p._seen_non_default_actions = set()  # type: ignore[attr-defined]
        if not hasattr(p, "active_actions"):
            p.active_actions = []  # type: ignore[attr-defined]
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    if isinstance(sub, argparse.ArgumentParser):
                        _preinit_argcomplete_state(sub)

    _preinit_argcomplete_state(parser)
    try:
        import argcomplete
    except ModuleNotFoundError as exc:
        # Best-effort: tab completion silently no-ops if argcomplete is
        # missing. Listed as a required dep in ``pyproject.toml`` so
        # this path only fires in minimal test envs or stripped images.
        # Narrow the swallow to the top-level argcomplete package — if a
        # transitive import inside argcomplete is missing we want that
        # to surface, not get mistaken for "argcomplete not installed".
        if exc.name != "argcomplete":
            raise
    else:
        argcomplete.autocomplete(parser)

    # §6.1: --help-advanced shows all subcommands; default --help shows
    # only the 5 primary commands. Intercept BEFORE parse_args so
    # argparse's built-in -h/--help (which would print everything) never
    # fires. ``--help-advanced`` falls through to parser.print_help() which
    # lists every registered subparser.
    #
    # Only intercept when --help/-h appears at the TOP LEVEL (before any
    # subcommand). ``fusion-mlx serve --help`` must still show serve's own
    # help via the subparser — so stop scanning at the first recognized
    # subcommand name.
    _argv = sys.argv[1:]
    _sub_names = set(subparsers.choices.keys()) | {"run"}
    _top_help = False
    _top_help_advanced = False
    for _tok in _argv:
        if _tok in _sub_names:
            break
        if _tok in ("--help-advanced", "--help-all"):
            _top_help_advanced = True
            break
        if _tok in ("--help", "-h"):
            _top_help = True
            break
    if _top_help_advanced:
        parser.print_help()
        sys.exit(0)
    if _top_help:
        _print_primary_help(parser)
        sys.exit(0)

    args = parser.parse_args()

    # §6.1: zero-arg serve/chat — resolve default_model from settings.json
    # before alias resolution and dispatch. Falls back to auto-detect
    # (single cached model) for serve, or the legacy qwen3.5-4b-4bit for
    # chat when neither settings.json nor auto-detect yields a model.
    if (
        getattr(args, "command", None) in ("serve", "chat", "run")
        and not getattr(args, "model", None)
        # #1353 (H8): --model lands in model_flag, not model. Without this
        # guard a configured settings.json default_model overwrote the
        # explicit flag and serve_command then died on "mutually exclusive".
        and not getattr(args, "model_flag", None)
        and not getattr(args, "model_dir", None)
        and not getattr(args, "base_path", None)
    ):
        _dm = _settings_default_model()
        if _dm:
            args.model = _dm
            print(f"  Using default_model from settings.json: {_dm}")
        elif args.command == "serve":
            _auto = _auto_detect_single_cached_model()
            if _auto:
                args.model = _auto
                print(f"  Using only cached model: {_auto}")
        elif args.command in ("chat", "run"):
            args.model = "qwen3.5-4b-4bit"

    # First-run consent prompt — fires at most once per machine, only on
    # interactive subcommands when stdin is a tty. Safe no-op otherwise.
    # Must run *before* heavy subcommand work so the user sees the
    # disclosure before any model load logs scroll past.
    _just_collected_consent = False
    if getattr(args, "command", None) is not None:
        from fusion_mlx.telemetry import maybe_prompt_for_consent
        from fusion_mlx.telemetry.state import set_cli_kill_switch

        # ``--no-telemetry`` is a per-run override; thread it into the
        # process-level kill switch so every emit site sees it without
        # having to plumb the flag through every signature.
        set_cli_kill_switch(getattr(args, "no_telemetry", False))

        _just_collected_consent = maybe_prompt_for_consent(
            args.command,
            cli_no_telemetry=getattr(args, "no_telemetry", False),
        )

    # Telemetry session lifecycle — emit session_start once we know what
    # subcommand we're dispatching, register an atexit hook for
    # session_end so the duration covers the whole interactive run
    # (including ``fusion-mlx chat`` REPLs and ``serve`` processes that
    # only exit on Ctrl-C). emit.* helpers are individually guarded by
    # ``is_enabled()`` — when telemetry is off the calls are cheap
    # no-ops, no payload constructed.
    #
    # The ``telemetry`` subcommand itself is excluded: ``telemetry
    # disable`` / ``reset`` would otherwise queue an event on the way to
    # turning telemetry OFF — a small but ugly "phone home before
    # silencing the phone" surprise that codex round 1 caught. ``status``
    # / ``preview`` / ``enable`` are excluded for consistency; their
    # observability value is near zero.
    #
    # ``_just_collected_consent`` skips the run that JUST collected
    # first-time opt-in (round 3 codex catch): the disclosure copy
    # promises "nothing from before this prompt or from a session you
    # opted out of", and the current invocation's argv was determined
    # BEFORE the user said yes. The next run starts the contract clean.
    #
    # ``_session_models_requested`` is hoisted outside the conditional so
    # the alias-resolution block below can append to it unconditionally
    # without a NameError when telemetry was skipped. The closure
    # passed to ``session_end`` reads the same list, so populate-then-
    # emit is naturally ordered.
    #
    # Round 19 codex catch on the naming: this list captures models
    # the user's invocation REQUESTED -- the alias passed argparse
    # validation -- NOT models the loader confirmed it loaded. A
    # declined auto-pull or a load failure later in the subcommand
    # handler still leaves the entry here, which the lifecycle event
    # surfaces verbatim. Phase 2.2 will replace this with confirmed
    # load events emitted from ``fusion_mlx/engine/loader.py``; until
    # then, the field semantics is "alias the session was for" and the
    # helper docstring spells this out.
    _session_models_requested: list[str] = []
    if (
        getattr(args, "command", None) is not None
        and args.command != "telemetry"
        and not _just_collected_consent
    ):
        import atexit as _atexit
        import sys as _sys
        import time as _time

        from fusion_mlx.telemetry import emit as _telemetry_emit

        _session_subcommand = args.command
        _session_started_at = _time.monotonic()
        # Round 19 codex catch: extract flag names HERE so raw argv
        # tokens (which include flag VALUES) never cross into the
        # telemetry helper signatures. The disclosure promise "values
        # are never even read" is now literally true at the function-
        # call boundary.
        from fusion_mlx.telemetry.redact import (
            hash_flag_names as _telemetry_extract_flag_names,
        )

        _session_flag_names = _telemetry_extract_flag_names(_sys.argv[1:])
        # Round 19 codex NIT: session_start sees an empty IMMUTABLE
        # snapshot of models_loaded so it does not depend on whether
        # ``emit.session_start()`` eagerly copies its input. The closure-
        # captured list keeps mutating until session_end takes its own
        # snapshot below.
        _telemetry_emit.session_start(
            subcommand=_session_subcommand,
            flag_names=_session_flag_names,
            models_loaded=(),
        )

        def _emit_session_end() -> None:
            try:
                # Snapshot the closure-captured list to an immutable
                # tuple so the payload reflects the exact state at this
                # call (round 19 NIT).
                _models_snapshot = tuple(_session_models_requested)
                _telemetry_emit.session_end(
                    subcommand=_session_subcommand,
                    duration_seconds=int(_time.monotonic() - _session_started_at),
                    models_loaded=_models_snapshot,
                )
                # Round 5 codex review caught that the atexit handler
                # for the queue's ``shutdown`` is registered inside
                # ``session_start`` (LIFO → runs after this handler),
                # but relying on that ordering is fragile. Force a
                # synchronous drain here so ``session_end`` actually
                # lands regardless of atexit ordering quirks. Idempotent
                # — the queue's own ``shutdown`` will be a no-op when
                # it runs later.
                #
                # ``session_end`` is best-effort by design (round 7
                # codex catch): the queue's own ``SHUTDOWN_BUDGET_S``
                # (2 s) caps user-visible exit latency. A slow or
                # blackholed collector drops the event — that is the
                # right trade-off, because making the user wait
                # ~12 s on every ``serve`` Ctrl-C just to file a
                # better stat is hostile UX.
                #
                # Round 19 codex review closed the previous round-17
                # SIGTERM gap: ``register_session_end_hook`` is wired
                # below so the FastAPI lifespan shutdown in
                # ``fusion_mlx.server`` calls this same function on
                # SIGTERM (systemd / Docker / Kubernetes graceful
                # stop). The latch inside the emit module makes the
                # second invocation a no-op so the event lands exactly
                # once regardless of which path fires first.
                #
                # ``_queue is None`` (telemetry was disabled, so
                # ``session_end`` no-op'd and never instantiated the
                # singleton) skips ``get_queue()`` — round 7 catch —
                # otherwise we'd spawn a daemon thread during
                # interpreter shutdown for nothing.
                try:
                    if _telemetry_emit._queue is not None:
                        _telemetry_emit._queue.shutdown()
                except BaseException:
                    pass
            except BaseException:
                # atexit handlers are run during interpreter shutdown;
                # anything that fires here — including a stray
                # ``KeyboardInterrupt`` or ``SystemExit`` raised inside
                # redaction / queue code mid-teardown — is purely noise
                # at this point because the process is already exiting.
                # Round 9 codex review caught the previous ``Exception``
                # catch as too narrow for an atexit context.
                return

        # Register the same callable for both teardown paths. The
        # latch in ``fire_session_end_hook`` ensures it runs once
        # regardless of which path (FastAPI lifespan shutdown OR cli
        # atexit fallback) fires first.
        _telemetry_emit.register_session_end_hook(_emit_session_end)
        _atexit.register(_telemetry_emit.fire_session_end_hook)

    # Resolve model aliases before dispatch.
    #
    # The doctor subcommand is exempt for historical reasons (and as a
    # belt-and-suspenders guard now that doctor doesn't take ``--model``):
    # an env-health probe should never trigger an alias→path lookup.
    if (
        hasattr(args, "model")
        and args.model
        and getattr(args, "command", None) != "doctor"
    ):
        from fusion_mlx.model_aliases import resolve_model

        resolved = resolve_model(args.model)
        if resolved != args.model:
            print(f"  Alias: {args.model} → {resolved}")
            args._original_alias = args.model
            args.model = resolved
        elif "/" not in args.model and not os.path.exists(args.model):
            # R8-M5 (Bo 0.8.9 dogfood): short audio aliases (``kokoro``,
            # ``whisper``, ``parakeet``, ``chatterbox``, ``vibevoice``,
            # ``voxcpm``) and their full-form siblings (``kokoro-82m-
            # 8bit``) are NOT in ``aliases.json`` — the resolver returns
            # them unchanged, then this fail-fast branch trips with
            # "is not a known alias or HuggingFace path" BEFORE
            # ``serve_command`` can run the audio boot guard. On a
            # fresh ``pip install fusion-mlx`` (no ``[audio]`` extra)
            # that means the operator sees a generic "unknown alias"
            # instead of the actionable "install fusion-mlx[audio]"
            # hint, and on a healthy install with ``[audio]`` the
            # short alias resolves at request time inside the audio
            # routes (``TTS_MODEL_ALIASES`` / ``STT_MODEL_ALIASES``)
            # but the CLI exits before serve_command ever runs.
            #
            # Skip the fail-fast for audio aliases so:
            #   - missing-extra installs reach the audio boot guard
            #     in ``serve_command`` (rc=2 + install hint).
            #   - healthy installs reach the audio routes' alias
            #     resolution and serve correctly.
            # The substring check matches the same alias surface the
            # serve-command boot guard uses (``_AUDIO_ALIAS_TOKENS``)
            # so a name that trips one trips the other — no risk of a
            # text/vision alias accidentally bypassing the fail-fast.
            from .audio.probe import is_audio_model_alias

            if not is_audio_model_alias(args.model) and not _local_model_dir_exists(
                args.model
            ):
                # Not an alias, not a HuggingFace org/name path, not a
                # local directory, not an audio alias — fail fast with
                # suggestions instead of letting the request hit
                # HuggingFace and 404 with a 30-line stack trace.
                print(
                    f"\n  Error: '{args.model}' is not a known alias or HuggingFace path."
                )
                _print_unknown_model_help(
                    args.model, full_path_example="mlx-community/Qwen3.5-9B-4bit"
                )
                sys.exit(1)
        # Round 16 codex catch: record the resolved (or already-canonical)
        # model so ``session_end`` can report what this invocation loaded.
        # ``normalize_model_path`` inside the emit helper redacts local
        # paths to the literal ``<local>`` token, so we don't need to
        # filter here. Captured after the error-fail path so we never
        # record a model that failed validation.
        _session_models_requested.append(args.model)

    # --- BEGIN B2: auto-pull confirmation gate -------------------------
    # For subcommands that may trigger a first-time download of a large
    # repo (chat/run/serve/pull/bench), warn the user before kicking off
    # a multi-GB transfer. Cached repos and small downloads pass through
    # invisibly. Env override: FUSION_MLX_AUTO_PULL=1. See
    # ``fusion_mlx/_download_gate.py`` for the policy.
    #
    # Codex round 1 surfaced two ordering issues:
    #   (a) the chat REPL spawns its own ``serve`` subprocess after the
    #       parent already gated; without FUSION_MLX_CHAT_SPAWN=1 in the
    #       child env, the second main() would re-prompt (or worse,
    #       deadlock on a non-TTY child stdin path that doesn't reach
    #       the early-return).
    #   (b) the env / TTY checks belong *before* the 5-second HF
    #       metadata fetch — otherwise every CI run that sets
    #       FUSION_MLX_AUTO_PULL=1 still pays the network round-trip.
    # Single-use marker: pop the env var as soon as we observe it so a
    # grandchild ``fusion-mlx`` spawn (e.g. a nested invocation from a
    # user hook, a doctor self-probe, or some future hub helper) does
    # NOT inherit the bypass. Codex round-2 BLOCKING #2.
    _chat_spawn_child = os.environ.pop("FUSION_MLX_CHAT_SPAWN", "") == "1"

    _GATED_COMMANDS = {"chat", "run", "serve", "pull", "bench"}
    if (
        getattr(args, "command", None) in _GATED_COMMANDS
        and hasattr(args, "model")
        and args.model
        and "/" in args.model  # only HF-style repo ids; local paths skip
        and not os.path.exists(args.model)
        and not _chat_spawn_child
    ):
        # Cheap checks first: env override and non-TTY both short-circuit
        # without touching the HF API. ``confirm_or_abort`` re-checks
        # both internally; we mirror them here so we can skip the size
        # estimate as well.
        _env_val = os.environ.get("FUSION_MLX_AUTO_PULL", "").strip().lower()
        _auto_yes = _env_val in {"1", "true", "yes"}
        _interactive = sys.stdin.isatty()
        if not _auto_yes and _interactive:
            from fusion_mlx._download_gate import (
                confirm_or_abort,
                estimate_repo_size_bytes,
                is_repo_cached,
            )

            if not is_repo_cached(args.model):
                confirm_or_abort(
                    args.model,
                    estimate_repo_size_bytes(args.model),
                )
    # --- END B2 --------------------------------------------------------

    if args.command == "serve":
        serve_command(args)
    elif args.command == "bench":
        bench_command(args)
    elif args.command == "tune-mfa":
        from fusion_mlx.custom_kernels.mfa.tune_bench import run_tuning_bench

        run_tuning_bench(getattr(args, "output", None))
    elif args.command == "convert":
        from fusion_mlx.cli_convert import convert_command

        sys.exit(convert_command(args))
    elif args.command == "models":
        models_command(args)
    elif args.command == "ls":
        # `ls` is a top-level alias for `models --cached`. Synthesize the
        # missing flag so models_command's branch fires without having to
        # know which command name it was invoked under.
        args.cached = True
        models_command(args)
    elif args.command == "cuda-node":
        from fusion_mlx.backends.cuda_node import CudaNodeConfig, run_cuda_node

        node_cfg = CudaNodeConfig(
            model=args.model,
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            quantization=args.quantization,
            max_model_len=args.max_model_len,
            trust_remote_code=args.trust_remote_code,
            cluster_advertise=not args.no_cluster_advertise,
        )
        run_cuda_node(node_cfg)
    elif args.command == "version":
        print(f"fusion-mlx {_version}")
    elif args.command == "help":
        target = getattr(args, "subcommand", None)
        if not target:
            parser.print_help()
        elif target in subparsers.choices:
            subparsers.choices[target].print_help()
        else:
            import difflib

            print(f"Unknown subcommand: {target}")
            matches = difflib.get_close_matches(
                target, list(subparsers.choices.keys()), n=3, cutoff=0.6
            )
            if matches:
                print(f"  Did you mean: {', '.join(matches)}?")
            print("Run `fusion-mlx help` for the list of subcommands.")
            sys.exit(1)
    elif args.command == "pull":
        pull_command(args)
    elif args.command == "rm":
        rm_command(args)
    elif args.command == "ps":
        ps_command(args)
    elif args.command in ("start", "stop", "restart"):
        from fusion_mlx.cli_lifecycle import lifecycle_command

        sys.exit(lifecycle_command(args))
    elif args.command == "upgrade":
        upgrade_command(args)
    elif args.command in ("chat", "run"):
        # ``run`` is exposed as a subparser alias for Ollama compatibility;
        # argparse routes via ``aliases=`` but reports the user-typed name
        # on ``args.command``. Both names land here.
        chat_command(args)
    elif args.command == "info":
        info_command(args)
    elif args.command == "agents":
        agents_command(args)
    elif args.command == "doctor":
        doctor_command(args)
    elif args.command == "web-serve":
        web_serve_command(args)
    elif args.command == "telemetry":
        telemetry_command(args)
    elif args.command == "share":
        from fusion_mlx.share.cli import share_command

        share_command(args)
    elif args.command == "launch":
        from fusion_mlx.launch.cli import launch_command

        launch_command(args)
    elif args.command == "ppl":
        # D2.7/G12: ppl subcommand registered via add_ppl_parser (sets
        # func=ppl_command), but this dispatch chain routes on
        # args.command — wire the branch or the parser silently prints help
        # instead of computing perplexity.
        from fusion_mlx.cli_ppl import ppl_command

        sys.exit(ppl_command(args))
    else:
        _print_primary_help(parser)
        sys.exit(1)


if __name__ == "__main__":
    main()
