---
doc_id: fusion-mlx/config-reference
product: fusion-mlx
class: core
entry: service
doc_type: config-reference
title: { zh: "配置参考", en: "Configuration" }
audience: engineer
status: draft
version: 0.10.52
updated: 2026-11-07
owner: "@dahai"
source_of_truth:
  - docs/config-reference.md
---

# Configuration

fusion-mlx is configured through CLI flags and the `ServerConfig` dataclass. All settings live in `fusion_mlx/config.py`.

## Install Extras (Modality Packaging)

Since v0.8.82 the default install is **slim** — only the text-LM serving path
(`mlx`, `mlx-lm`, `fastapi`, `uvicorn`, `pydantic`, `httpx`). Modality deps are
optional extras so a bare `pip install fusion-mlx` boots `fusion-mlx serve` for
text LMs without pulling ~300 MB of vision/audio/video packages.

```bash
pip install "fusion-mlx[full]"        # every modality (pre-v0.8.82 behavior)
pip install "fusion-mlx[vlm]"         # vision-language models only
pip install "fusion-mlx[audio]"       # TTS / STT / STS
pip install "fusion-mlx[image]"       # image generation (vendored wheel)
pip install "fusion-mlx[video]"       # video generation
pip install "fusion-mlx[embeddings]"  # embedding + reranker
pip install "fusion-mlx[vision]"      # OCR / vision preprocessing
```

See the README "Optional Modality Extras" table for the full list. Heavy
modality imports are all function-scope lazy, so the server starts on a slim
install and absent-modality routes fail visibly with an install hint.

## Memory Tiers

Control how much system RAM the server can use for model inference:

| Tier | RAM Reserved for OS | Model Budget | Use Case |
|------|---------------------|---------------|----------|
| `safe` | 75% | 25% | Shared workstations, background serving |
| `balanced` | 50% | 50% | **Default** — good for dedicated inference |
| `aggressive` | 75% | 25% | Maximum model capacity, dedicated machines |
| `custom` | User-defined | User-defined | Precise control via `--custom-limit-mb` |

```bash
# Use balanced (default)
fusion-mlx serve

# Use aggressive — maximize model capacity
fusion-mlx serve --memory-tier aggressive

# Custom: limit to 16 GB
fusion-mlx serve --memory-tier custom --custom-limit-mb 16384
```

## Typed Executor Pools

MLX operations run on dedicated thread pools to prevent cross-modality blocking:

| Pool | Workers | Purpose |
|------|---------|---------|
| `llm` | 1 | LLM inference, embedding, reranking — single worker to avoid Metal device conflicts |
| `image` | 1 | Image generation (Flux 2) — isolated from text inference |
| `audio` | 2 | STT, TTS, STS — concurrent audio processing |
| `io` | 2 | Model loading, file I/O — non-blocking loads |

All `run_in_executor` calls are wrapped with `asyncio.wait_for()` for timeout protection:
- Model loading: 120s
- Inference: 30s (LLM), 60s (audio), 120s (image)
- Sync/clear: 5s

## Scheduler Settings

The `SchedulerConfig` dataclass controls batching, caching, and decoding:

### Concurrency

| Setting | Default | Description |
|---------|---------|-------------|
| `max_num_seqs` | 256 | Maximum concurrent sequences |
| `max_num_batched_tokens` | 65536 | Max tokens per batch step |

### Batching

| Setting | Default | Description |
|---------|---------|-------------|
| `prefill_batch_size` | 8 | Max sequences to start per prefill step |
| `completion_batch_size` | 32 | Max sequences in decoding batch |
| `prefill_step_size` | 2048 | Tokens processed per prefill step |

### Chunked Prefill

Splits long prompts into smaller chunks to avoid memory spikes and allow preemption:

| Setting | Default | Description |
|---------|---------|-------------|
| `chunked_prefill` | `True` | Enable chunked prefill |
| `chunked_prefill_tokens` | 2048 | Tokens per chunk (0 = disabled) |
| `mid_prefill_save_interval` | 8192 | Save cache snapshot every N tokens |

<<<<<<< HEAD
The 2048-token default bounds each prefill chunk while allowing decode-prioritized mixed forwards on compatible models and caches. Actual chunk size is also capped by the remaining `max_num_batched_tokens` capacity after decode rows are reserved.

Mixed scheduling is default-on with a padding-waste cost gate (merges are declined when decode-row padding waste exceeds 256 positions, falling back to the sequential path). Set environment variable `FUSION_MLX_MIXED_PREFILL_DECODE=0` to disable mixed prefill/decode merging entirely. Declined merges are counted in the `fusion_mlx_sched_mixed_declines_total` metric.
=======
The 2048-token default balances between prefill overhead and REALTIME request latency. At 2048 tokens, a 4K prompt takes ~2 chunks, each yielding an interleave point for high-priority requests.
>>>>>>> origin/main

### TurboQuant KV Cache

4-bit KV cache quantization that reduces memory traffic ~4× for KV reads:

| Setting | Default | Description |
|---------|---------|-------------|
| `kv_cache_quant_enabled` | `True` | Enable quantized KV cache |
| `kv_cache_quant_bits` | 4 | Bits per value (4 or 8) |
| `kv_cache_quant_group_size` | 64 | Quantization group size |
| `kv_cache_quant_min_tokens` | 256 | Minimum tokens before quantizing |

TurboQuant is enabled by default and is a key contributor to fusion-mlx's 2× concurrent throughput advantage. It compresses V-only KV cache to 4-bit with minimal quality loss.

### Paged Cache

Block-based KV cache with dynamic allocation:

| Setting | Default | Description |
|---------|---------|-------------|
| `paged_cache_enabled` | `True` | Enable paged KV cache |
| `paged_cache_block_size` | 64 | Tokens per block |
| `paged_cache_max_blocks` | 1000 | Maximum blocks |

### Prefix Cache

Copy-on-write prefix sharing for common prompts:

| Setting | Default | Description |
|---------|---------|-------------|
| `prefix_cache_enabled` | `True` | Enable prefix cache |
| `prefix_cache_max_size` | 100 | Maximum cached prefixes |
| `paged_ssd_cache_dir` | `None` | SSD cache dir; `None` = pure-memory mode (default) |
| `hot_cache_max_size` | `0` | In-memory KV budget bytes; `0` = 1 GiB in pure-memory mode |

**Cross-request reuse (#798)**: Prefix KV cache is shared across requests by default. `BlockAwarePrefixCache` builds a chain-hash block index (256 tokens per block) so a second request whose token prefix matches a prior request hits the cached blocks and only prefills the suffix — no recomputation. This is what makes long-context sessions (repeated system prompt, multi-turn chat, agent loops) cheap: the shared prefix is paid once, reused across every subsequent request in the session.

**Pure-memory mode (#158)**: When `prefix_cache_enabled=True` and `paged_ssd_cache_dir` is unset (the default), prefix-cache hits reconstruct KV tensors from an in-memory LRU store instead of always reporting `cached_tokens=0`. KV tensors are kept in `hot_cache` bounded by `hot_cache_max_size` (1 GiB default when unset); evicted blocks are dropped cleanly with no disk backing. This is the default `serve` behavior - no extra flags required.

**Radix-tree cache (optional)**: Set env `FUSION_MLX_PREFIX_CACHE=radix` to use `RadixPrefixCache` instead of the default `BlockAwarePrefixCache`. The radix variant organizes prefixes in a radix tree for exact-match prefix lookup; the default chain-hash variant is block-granular and COW-friendly. Both provide cross-request reuse.

To opt into SSD offload for larger working sets, set `paged_ssd_cache_dir` (a `SchedulerConfig` field, advanced/internal):

```python
# Programmatic: enable SSD-backed prefix cache
config.paged_ssd_cache_dir = "~/.fusion-mlx/ssd-cache"
config.hot_cache_max_size = 4 * 1024 ** 3  # 4 GiB hot layer
```

## SmartRouter

Phase-aware routing with benchmark-based backend selection. Configured via `RouterConfig`:

| Setting | Default | Description |
|---------|---------|-------------|
| `phase_split_threshold` | 8192 | Split prefill/decode when uncached tokens exceed this |
| `cloud_fallback_threshold` | 32768 | Route to cloud when uncached tokens exceed this |
| `enable_benchmark_routing` | `True` | Use EMA-smoothed benchmarks to select backends |
| `ema_alpha` | 0.7 | EMA smoothing factor (higher = more weight on history) |
| `prefill_chunk_size` | 512 | Tokens per prefill chunk for soft-preemption |
| `default_priority` | `BATCH` | Default task priority when no `task_tag` is provided |
| `warmup_batch_sizes` | `[1, 4, 8]` | Batch sizes to pre-compile compute graphs for |

**Priority levels** (determined by `task_tag`):
- `REALTIME` — Claude Code, interactive tools. Skips benchmark routing for lowest latency.
- `BATCH` — OpenClaw agents, batch processing. Uses benchmark routing for highest throughput.
- `BACKGROUND` — Embedding, reranking, offline tasks. Lowest priority, preemptible.

**Phase split example**: A 16K-token prompt with 20% cache hit rate:
- Prefill runs on fusion-mlx (strong matmul for large batches)
- Decode runs on Rapid-MLX (lightweight KV operations)
- KV cache is zero-copy transferred via `PhaseHandoff`

## Model Aliases

Map friendly names to full model IDs:

```python
# Default aliases in config.py
DEFAULT_ALIASES = {
     "claude-4.6-sonnet": "BeastCode/Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit",
     "claude-4.5-sonnet": "Qwen/Qwen3-32B-A3B-Think-2512-MLX",
     "gpt-4o": "Qwen/Qwen3-32B-A3B-Think-2512-MLX",
     "gpt-4.5": "BeastCode/Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit",
}
```

Custom aliases via `aliases.json` in `~/.fusion-mlx/`:
```json
{
     "my-model": "Qwen/Qwen2.5-7B-Instruct-MLX"
}
```

## Language Capability Metadata (#1416)

Every `/v1/models` entry carries a `languages` array (ISO 639-1 codes) so
downstream consumers (fusion-gateway language-aware routing, fusion-bench
`run arabic`) can discover per-model language capability without
hardcoding. Empty `[]` means unknown — the field always exists, the value
may not.

Resolution order:

1. **Alias-declared** — a `languages` list on the alias entry in
   `fusion_mlx/aliases.json` (validated: lowercase 2-letter codes, no
   duplicates; a malformed entry rejects the whole alias loudly).
2. **Family hints** — conservative curated table in
   `fusion_mlx/model_languages.py` (`jais`/`allam`/`acegpt` → `["ar","en"]`,
   `qwen`/`gemma` → `["en","zh"]`). Only families whose multilingual
   support is documented; never guessed.
3. `[]` — unknown.

```json
{
  "jais3-7b-4bit": {
    "hf_path": "IFM/Jais-3-7B-MLX-4bit",
    "modality": "text",
    "languages": ["ar", "en"],
    "description": "Jais-3 7B Arabic-English bilingual LLM, 4-bit MLX build."
  }
}
```

### Arabic-capable optional model

`jais3-7b-4bit` (Inception Jais-3 7B, Arabic-English bilingual, 4-bit MLX)
is the optional Arabic-capable model for the ai-speech-exam Arabic
scenarios. It is not loaded by default — pull it on demand (downloads go
through the configured mirror, default `https://hf-mirror.com`):

```bash
fusion-mlx pull jais3-7b-4bit
fusion-mlx serve jais3-7b-4bit
```

Once registered, `/v1/models` advertises `"languages": ["ar", "en"]` for it.

## Cloud Router

Automatically route large-context requests to cloud providers:

| Setting | Default | Description |
|---------|---------|-------------|
| `cloud_router_enabled` | `False` | Enable cloud fallback |
| `cloud_router_api_key` | `""` | Cloud provider API key |
| `cloud_router_threshold` | 32768 | Token threshold to trigger cloud routing |
| `cloud_router_api_base` | `None` | Custom API base for OpenAI-compatible providers |

```python
config = ServerConfig(
    cloud_router_enabled=True,
    cloud_router_api_key="sk-...",
    cloud_router_threshold=16384,    # Route to cloud at 16K+ tokens
)
```

**Circuit breaker**: After 5 consecutive local inference failures, the circuit opens and all requests route to cloud. A single local success closes the circuit.

**Streaming support**: Both streaming and non-streaming requests are routed to cloud when the threshold is exceeded. The cloud router uses litellm for provider-agnostic calls.

## SSD Cache

Offload inactive KV cache blocks to SSD:

| Setting | Default | Description |
|---------|---------|-------------|
| `ssd_cache_enabled` | `False` | Enable SSD cold layer |
| `ssd_cache_dir` | `~/.fusion-mlx/ssd-cache` | Cache directory |
| `ssd_cache_max_bytes` | 20 GB | Maximum disk usage |

```bash
# Enable via CLI
fusion-mlx serve --enable-ssd-cache
```

### SSD Prefix Reconstruct Cap

Top-level `settings.json` key (env `FUSION_MLX_SSD_RECONSTRUCT_MAX_TOKENS`
wins), in tokens:

| Value | Behavior |
|-------|----------|
| `0` (default) | No cap — any cached prefix is reconstructed from SSD |
| `N > 0` | Prefixes longer than `N` tokens re-prefill instead |

The default is unlimited because the batch-eval tiered store reconstructs
roughly 65x faster than chunked re-prefill (measured: 38912 tokens in ~1.5s
vs 69k tokens in ~236s). Set a positive cap only if your hardware measured
a slower reconstruct path. Reconstructs of 8192+ tokens log
`PREFIX-PREP reconstruct done <id> tokens=... elapsed=... tok_per_s=...`.

```json
{ "ssd_reconstruct_max_tokens": 0 }
```

### Cross-Restart Prefix Snapshot Persistence (#257 / #1537)

Opt-in persistence of prefix-keyed KV snapshots (block-chain plus the tail
snapshot for non-block-aligned hybrid prompts) to
`<paged_ssd_cache_dir>/_prefix_snapshots/`, recovered at boot
(`Recovered N prefix snapshots` log line). Repeats warm-start with
`cached_tokens = prompt_len - 1` (4.4k-token prompt: TTFT 28ms after
restart vs 0.7s cold). Keys: `cache.boundary_prefix_persist`
(default `false`; env `FUSION_MLX_BOUNDARY_PREFIX_PERSIST=1` when unset)
and `cache.boundary_prefix_max_bytes` (default `0` = 20 GiB store cap,
LRU-evicted). Default off: writes KV tensors to disk on prefill.

## OpenClaw Sessions

Agent session storage configuration:

| Setting | Default | Description |
|---------|---------|-------------|
| `_SESSION_TTL_SECONDS` | 3600 (1h) | Seconds before inactive session expiry |
| `_SESSION_MAX_COUNT` | 1000 | Maximum concurrent sessions (LRU eviction) |

Sessions are evicted in LRU order when the cap is reached. The TTL timer resets on every turn, tool-result submission, or session GET.

## MCP Tool Servers (#1442)

MCP is on-demand: `fusion-mlx-server` no longer spawns `fusion-plugin-server`
just because the binary sits on PATH. Enable it in
`~/.fusion-mlx/settings.json`:

```json
{
  "mcp": {
    "enabled": true,
    "auto_discover": true
  }
}
```

| Key | Default | Description |
|-----|---------|-------------|
| `mcp.enabled` | `true` | Master switch. `false` skips MCP entirely — no config file parsed, no child processes spawned. |
| `mcp.auto_discover` | `false` | Register `fusion-plugin-server` (stdio) when it is on PATH. |

Explicitly configured servers in `~/.config/fusion-mlx/mcp.json` (or
`FUSION_MLX_MCP_CONFIG`) still load when `mcp.enabled` is `true`; the toggle
only gates the implicit plugin-server discovery.

Environment overrides win over settings.json:

```bash
FUSION_MLX_MCP_ENABLED=0        # same as mcp.enabled=false
FUSION_MLX_MCP_AUTO_DISCOVER=1  # same as mcp.auto_discover=true
```

## Per-Model Settings

Each model can have custom settings stored in `~/.fusion-mlx/settings/`:

```json
{
     "Qwen3-4B-Q4_K_M": {
         "pinned": true,
         "ttl_seconds": 3600,
         "stream_interval": 1,
         "specprefill_enabled": false,
         "turboquant_kv_enabled": true,
         "dflash_enabled": false,
         "mtp_enabled": false,
         "vlm_mtp_enabled": false
     }
}
```

| Setting | Description |
|---------|-------------|
| `pinned` | Prevent LRU eviction |
| `ttl_seconds` | Seconds before idle unload (0 = never) |
| `stream_interval` | Tokens between stream updates (1 = every token) |
| `specprefill_enabled` | Enable speculative prefill |
| `turboquant_kv_enabled` | Enable TurboQuant 4-bit V-only KV compression (default: true) |
| `dflash_enabled` | Enable DFlash speculative decoding |
| `mtp_enabled` | Enable native MTP (Qwen3.5/3.6, DeepSeek-V4) |
| `vlm_mtp_enabled` | Enable VLM MTP with gemma4_assistant drafter |

> The speculative-decoding settings above (`specprefill_enabled`, `dflash_enabled`, `mtp_enabled`, `vlm_mtp_enabled`) map onto the `serve` flags for the methods that expose one (`--enable-dflash`, `--enable-mtp`; the deprecated `--specprefill*` CLI group was removed in #1354). For the full method matrix, selection guide, the boot-time loading constraint, and the `SpecAutoRouter` API, see [Speculative Decoding](speculative-decoding.md).

## Model Type Overrides (#1663)

`model-config.json` supports a `models.<name>.type` field that **pins the
engine kind**, winning over auto-detection:
`{"models": {"flux2-klein-9b-4bit": {"type": "image"}}}`. Allowed values:
`llm`, `vlm`, `embedding`, `reranker`, `ner`, `audio_stt`/`tts`/`sts`/`music`,
`image`, `image_matting`, `video`, `draft`. The key must match the local
model **directory name**. Unrecognized `type` values log a warning and fall back to auto-detection.

## Agent Client Reliability

Agent clients (Claude Code, OpenClaw, anything driving tool loops through an Anthropic-to-OpenAI converter such as fusion-gateway) have two serving-layer guards, both env-gated and default-on:

| Env | Default | Description |
|-----|---------|-------------|
| `FUSION_MLX_CC_THINKING_FORCE` | `1` | Claude Code requests (detected by system-prompt signature) get `enable_thinking=True` forced and temperature capped at 0.6. Without thinking, thinking-family models degenerate to terse echoes on long agent contexts. An explicit client `enable_thinking=False` still wins. |
| `FUSION_MLX_AGENT_DEGENERATE_RETRY` | `1` | On the non-stream chat route, a degenerate agent turn — tools attached, `finish_reason=stop`, no tool calls, post-thinking content under 256 chars — is logged at WARNING with the raw evidence and retried once. Long genuine answers and non-tool requests are never retried. Set `0` to disable. |

## Concurrent Multi-Model Serving (#796)

fusion-mlx keeps multiple models resident at once and serves them concurrently — a Fast model (small, low-latency) and a Slow model (large, high-quality) can both stay loaded and handle interleaved requests without evicting each other. This is the Fast+Slow pattern: route trivial/interactive turns to the fast model and heavy reasoning to the slow model.

How residency is protected:

- **Pin** a model (`"pinned": true` in per-model settings, or the admin model-manager API) to exclude it from LRU eviction. Pin both the Fast and Slow models to keep them resident.
- **In-use lease**: every request acquires a lease (`EnginePool.acquire`) that prevents the model from being unloaded mid-request, even if unpinned.
- **Idle-only unload**: `unload_if_idle_unpinned` refuses to unload any model that is pinned or has an in-flight lease, so a concurrent request on the other model cannot trigger eviction of the busy one.

Memory permitting, any number of models can be resident concurrently; LRU eviction only kicks in under memory pressure, and pinned models are never chosen as victims. Use `ttl_seconds` (per-model) or leave models unpinned to let the pool reclaim idle models automatically when memory is tight.

## Server Config Summary

```python
ServerConfig(
    host="0.0.0.0",
    port=8000,
    model_dir="~/.fusion-mlx/models",
    memory=MemoryConfig(tier="balanced"),
    scheduler=SchedulerConfig(
        chunked_prefill=True,
        chunked_prefill_tokens=2048,
        kv_cache_quant_enabled=True,
        kv_cache_quant_bits=4,
        max_num_batched_tokens=65536,
    ),
    model_aliases=DEFAULT_ALIASES,
    admin_enabled=True,
    cloud_router_enabled=False,
)
```

## Mirror Configuration

For users in regions where HuggingFace is slow or blocked, configure a mirror source for model downloads.

### Via settings.json

Edit `~/.fusion-mlx/settings.json`:

```json
{
  "huggingface": {
    "endpoint": "https://hf-mirror.com"
  }
}
```

`start.sh` reads this on startup and sets `HF_ENDPOINT` automatically. Run `start.sh tune` to generate defaults.

### Via environment variable

```bash
# One-time override
HF_MIRROR=https://hf-mirror.com fusion-mlx pull Qwen3-4B

# Persistent
export HF_MIRROR=https://hf-mirror.com
```

### Priority

1. `HF_MIRROR` env var (highest)
2. `huggingface.endpoint` in `~/.fusion-mlx/settings.json`
3. Built-in default: `https://hf-mirror.com`
