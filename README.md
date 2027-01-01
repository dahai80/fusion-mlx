---
doc_id: fusion-mlx/readme
product: fusion-mlx
class: core
entry: service
doc_type: readme
title: { zh: "fusion-mlx 总览", en: "fusion-mlx" }
audience: engineer
status: draft
version: 0.10.52
updated: 2026-11-07
owner: "@dahai"
source_of_truth:
  - README.md
---

<div align="center">

# fusion-mlx

**Unified local model serving for Apple Silicon**

Drop-in replacement for Ollama / vLLM - runs natively on Metal via MLX

Local LLM inference engine for macOS: OpenAI-compatible API, vision and multimodal serving, fine-tuning, speculative decoding and Radix Cache - fully local, no cloud, no telemetry.


[![Version](https://img.shields.io/pypi/v/fusion-mlx?label=version&color=blue)](https://pypi.org/project/fusion-mlx/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-431%20files%20%7C%208742%20items-success.svg)](tests/)
[![CI](https://github.com/dahai80/fusion-mlx/actions/workflows/ci.yml/badge.svg)](https://github.com/dahai80/fusion-mlx/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/dahai80/fusion-mlx?style=social)](https://github.com/dahai80/fusion-mlx/stargazers)

[English](README.md) | [Chinese](README_CN.md)

[Get Started](#quick-start) · [Download App](https://github.com/dahai80/fusion-mlx/releases) · [Benchmarks](https://bench.dpdns.org/) · [Documentation](docs/)

</div>

> **Scope & maturity**: macOS / Apple Silicon only (MLX-native). Beta —
> single-maintainer project, [seeking contributors](CONTRIBUTING.md). See
> [ROADMAP.md](ROADMAP.md) for the full-modality plan and supported models.

---

## Why fusion-mlx?

fusion-mlx doesn't just port existing runtimes to Metal - it builds capabilities
that are only possible on Apple Silicon's unified memory (UMA) and that the
x86+CUDA stack structurally cannot match. These are **landed and running today**:

- **Vendored Qwen4 QSA index (#2180)** - stores one vector per token instead
  of two. Aligned block ends hold pooled keys; other positions retain raw keys
  for partial-block rollback. This halves index tensor bytes, not total memory.
  The `qsa-packed-v2` paged prefix namespace prevents reuse of legacy blocks.
  Disconnect checkpoints retain full-width lanes for older readers and are
  repacked on resume; their disk size is not halved.
  Rolling back the build selects the previous cache layout. No model conversion
  or LastKV checkpoint is involved.
- **UMA Radix text-KV cache (#178)** - radix-tree + LRU + pin/unpin over
  diffusion text encoders (UMT5/CLIP) with zero-copy reuse. Repeated prompts
  across multi-shot pipelines encode once; `/v1/cache/stats` surfaces it.
- **DSpark speculative decode, vendored for MLX (#190)** - 1.47× validated
  end-to-end on real 14B (`serve --enable-dspark`); the speculative win the LLM
  side already has.
- **DFlash2 block-diffusion spec decode (z-lab `dflash` pkg)** - 2.47× validated
  on real `Qwen3.8-27B-4bit` (`serve --enable-dflash2`); accept avg 3.56,
  greedy lossless; reads target hidden states, no forked server.
- **Speculative denoise (#177) — FALSIFIED, default off**: the diffusion analog of
  speculative decoding was tested on real 14B DiT and honestly **falsified**
  (0% acceptance, 0.42× slower, quality breaks). The machinery remains
  env-gated off for future research; the negative result is documented in
  `SPECULATIVE_DENOISE.md`.
- **DSA shared-expert activation cache (#803)** — DeepSeek-V3.2/GLM-MoE-DSA and
  DeepSeek-V4 MoE layers run a token-determined shared-expert MLP every layer;
  a batch with duplicate input rows recomputes an identical activation. Opt-in
  cache (`FUSION_MOE_SHARED_CACHE=1`, default OFF) dedups by exact input-row
  content with zero output drift and exposes the per-layer hit rate at
  `/metrics` (`fusion_mlx_moe_shared_cache_*`). Scope is intra-call only;
  cross-layer/cross-forward reuse are semantically invalid. The MLA latent-KV
  half of #803 is already satisfied (compressed latent stored, not expanded).
- **Raw-diffusers HF-cache discovery (#843)** — `fusion-mlx pull`-cached repos
  with the canonical diffusers layout (`model_index.json` + `transformer/` /
  `vae/` subdirs, e.g. `black-forest-labs/FLUX.1-dev`) were wrongly rejected
  as unloadable by the LLM-centric discovery heuristic. The heuristic now
  reads `model_index.json` and accepts entries whose `_class_name` is a known
  diffusers pipeline class loadable natively by the image/video backends.
- **Fusion-ComfyUI Stage API + `on_step` (#170-172)** - 10 stage methods across
  text-encoder / DiT / VAE plus a thread->async `on_step` bridge; native ComfyUI
  integration no other MLX server offers.
- **SkyReels-V3 full family + upstream arch fixes (#164/#168/#193)** -
  R2V/V2V/A2V/A2W all run end-to-end on real 14B weights; fixed upstream config
  bugs (cross_attn_type routing, norm affine) that otherwise broke the model.
- **Flux2 Klein + `mx.compile` (#166)** - 1.9× (1.56s/step) with raw-diffusers
  Flux2 auto-detect.
- **SD3-Medium native MLX (#369)** - from-scratch MMDiT + AutoencoderKL +
  CLIP-L/CLIP-G/T5-XXL tri-encoder pipeline (reuses mflux T5+CLIP-L). See
  [docs/sd3-image.md](docs/sd3-image.md).
- **SDXL native MLX (#371)** - from-scratch UNet2DConditionModel +
  AutoencoderKL + dual CLIP-L/OpenCLIP-G encoders (2048 cross-attn dim),
  Euler-discrete epsilon scheduler. Covers sdxl / cosxl / sdxs variants.
  See [docs/sdxl-image.md](docs/sdxl-image.md).
- **Stable Cascade native MLX (#370)** - from-scratch Würstchen 3-stage
  pipeline: prior → decoder (unified `StableCascadeUNet` by
  `switch_level`) → VQGAN, DDPM-Würstchen scheduler, CLIP-ViT-bigG.
  See [docs/cascade-image.md](docs/cascade-image.md).
- **Windows CUDA backend node (#365)** - optional vLLM-powered OpenAI-compatible
  node for heavy LLM inference (DeepSeek 70B / Qwen 72B FP8) on Windows CUDA,
  self-registering `platform=windows-cuda` over mDNS for fusion-gateway
  platform routing. See [docs/cuda-node.md](docs/cuda-node.md).
- **Metal Flash Attention (MFA) (#86)** - vendored Metal kernels for DiT
  attention (LTX-2, Wan2).

**Phase-2 LANDED: UMA Radix *Latent* cache** - the radix cache extends
from text KV to video frame latents. Phase-1: repeat I2V requests reuse the
input-image's VAE-encoded latent with zero-copy `mx.array` pointer sharing,
skipping the VAE load + forward (LTX-2, Wan2.2). Phase-2: multi-shot
pipeline's previous tail-frame latent is reused as the next shot's first-frame
latent, skipping VAE decode→re-encode on UMA. `session_id` parameter on
`/v1/videos/generate` enables multi-shot continuity. See
[cache/LATENT_CACHE.md](fusion_mlx/cache/LATENT_CACHE.md).
Env: `FUSION_SESSION_TAIL_CACHE=1` (default OFF until E2E validated).

**Benchmark** (Qwen3.6-27B, Apple M2 Ultra 137GB):

| Quantization | Model Size | bpw | Decode Speed | vs mxfp8 | vs mixed_3_4 | PPL cost |
|---|---|---|---|---|---|---|
| mxfp8 | 26 GB | 8.0 | 18.5 tok/s | baseline | - | baseline |
| mxfp4 | 13 GB | 4.0 | 32.3 tok/s | **+75%** | - | — |
| mixed_4_6 | 15 GB | 4.85 | 29.0 tok/s | **+57%** | - | — |
| mixed_3_4 | 12 GB | 3.68 | 36.2 tok/s | **+96%** | baseline | — |
| mixed_2_6 | 10 GB | 3.25 | 39.3 tok/s | **+112%** | +9% | — |
| mixed_2_4 | 9.3 GB | 2.95 | 42.8 tok/s | **+131%** | +18% | — |
| quant2 | 8.5 GB | 2.72 | 45.1 tok/s | **+144%** | +25% | — |
| quant2-g128 | 7.8 GB | 2.46 | 48.2 tok/s | **+161%** | +33% | — |
| quant2-all | 7.5 GB | 2.37 | 48.5 tok/s | **+162%** | **+34%** | — |
| quant2-flat | 7.1 GB | 2.25 | 49.4 tok/s | **+167%** | +36%* | — |

*\*quant2-flat: max speed but 2-bit embeddings degrade quality. Use quant2-all for best quality/speed tradeoff.*

**PPL cost** — perplexity delta vs the mxfp8 baseline measures the quality tax
of each quant mode. Run:

```bash
fusion-mlx ppl <model-alias> --quant <mode>            # e.g. --quant mixed_2_4
```

Outputs `overall_ppl` + per-category (code/en/zh/ja/ko/tool_calling/reasoning)
NLL on the offline `oq_calibration_data.json` corpus. Lower = better. A 4-bit
mode should show measurably higher ppl than its bf16/mxfp8 parent.

Real measurements (Qwen3.8-27B, Apple M2 Ultra 137GB, 3 samples/category,
14911 tokens):

| Quantization | overall_ppl | Δ vs mxfp8 | Notes |
|---|---|---|---|
| mxfp8 (8bit) | 6.10 | baseline | HF pre-quant `Qwen3.8-27B-8bit` |
| mixed_3_4 (4bit) | 6.34 | +0.24 | HF pre-quant `Qwen3.8-27B-4bit`; 4-bit shows measurably higher ppl as expected |
| mxfp4 / mixed_4_6 / mixed_2_6 / mixed_2_4 / quant2* | — | — | needs turboquant run on matching base model — gate: download each quant variant |

The `—` cells in the speed table above need `fusion-mlx ppl` run on each
turboquant mode variant of the same base model; HF pre-quant and turboquant
modes are not directly comparable, so only matching-base rows are filled.

Key optimizations: quant2/quant2_128/quant2_flat ultra-aggressive 2-bit quantization recipes, mixed-bit quantization (bandwidth reduction), greedy decode fast path (skip logsumexp for argmax), fused QKV/gate projections, fused decode sampler, async_eval double-buffering, GatedDeltaNet linear attention fast path, StreamingJSONEncoder, B=1 fast path.

## Start Here

Pick one path — each ends at a verified result, not a status message.

**Path 0 — App (~1 min)**

Download the latest `.app` from [Releases](https://github.com/dahai80/fusion-mlx/releases), walk the hardware wizard, send your first chat in-app.

**Path A — Serve (≤ 2 min, model download excluded)**

```bash
# 1. Install (any one — see "Quick Start" below for all options)
brew install dahai80/fusion-mlx/fusion-mlx

# 2. Pull a model that fits your Mac (see the memory table below)
fusion-mlx pull qwen3.5-9b-4bit

# 3. Serve (loopback only, port 11434)
fusion-mlx serve qwen3.5-9b-4bit

# 4. One-time: set an API key in ~/.fusion-mlx/settings.json
#    Generate one with: openssl rand -hex 32
#    { "auth": { "api_key": "<your-key>" } }
#    (a fresh serve boot with no key generates one for you, writes it to
#    settings.json, and prints it once — use that, or set your own)

# 5. Verified result — a real model token:
KEY=<your-key> curl -s http://127.0.0.1:11434/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-9b-4bit","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```

**Path B — Agent**

Point any OpenAI-compatible agent at `http://127.0.0.1:11434/v1` (Bearer = your `auth.api_key`). Gateway/routing recipes: [docs/api-reference.md](docs/api-reference.md).

### Will it run on my Mac?

| Your Mac | What it runs |
|----------|--------------|
| M-series, 16 GB unified memory | 9B coding models + 27B quantized (quant2-flat ≈ 7.1 GB weights) |
| M-series, 32–64 GB | 27B full matrix + 131K context |
| M-series, 64 GB+ | TurboQuant, video generation, fine-tuning |

> Unified memory is shared with macOS — the table lists model weight
> footprint, not free memory. The setup wizard and `fusion-mlx doctor`
> detect your actual capacity; defer to them. Intel Macs are not supported.

## Features

- **9 engine types** - LLM, VLM, Embedding, Reranker, STT, TTS, STS, ImageGen (Flux 2), VideoGen (LTX-2, Wan2, SkyReels-V3)
- **OpenAI + Anthropic API** - one server, two API flavors, fully compatible
- **Continuous batching** - vLLM-style scheduler with chunked prefill, preemption, priority queues; compatible long prefills share decode-prioritized mixed forwards by default, reserving decode capacity before prefill tokens
- **Speculative decoding** - SuffixDecoding, DFlash, DSpark, MTP, VLM MTP, Eagle3 (2–5× faster generation). Published production routing benchmark: 45.7k real routing decisions over 61 days with per-strategy acceptance rates — [docs/benchmarks/spec-route-benchmark.md](docs/benchmarks/spec-route-benchmark.md)
- **Inkling-2 loop-architecture serving (oMLX-layout backend)** - raw oQ checkpoint loading (no conversion pass), block-level markov-chain drafter with per-depth compiled chains (shallow cycles never pay dead draft steps), per-request state reset, row-exact verify with bit-exact proposal validation, and adaptive depth policy with a time-aware circuit breaker. See [Inkling-2 serving](#inkling-2-loop-architecture-serving)
- **Serve robustness under memory pressure and co-tenancy** - optional wired-memory floor (`FUSION_MLX_WIRED_LIMIT_MB`) keeps weights immune to the macOS compressor across idle windows; optional GPU heartbeat (`FUSION_MLX_GPU_HEARTBEAT_S`) keeps Metal resources resident when another GPU process runs between requests; per-session spec telemetry harvest (`spec_session_summary` cycles/accept/proposed)
- **TurboQuant KV** - 4-bit KV cache quantization, 4× less memory traffic
- **40+ quant formats** - GGUF (Q2_K -> Q8_0), Imatrix (IQ1_M -> IQ4_XS), TurboQuant (TQ1_0/TQ2_0), MLX (mxfp4/mxfp8/6bit/4bit/8bit/F16/BF16/F32)
- **Paged KV cache** - SSD cold layer, block-aware prefix caching with COW sharing
- **Fused sampler** - skip logsumexp, eliminate GPU sync, batched sampling
- **SmartRouter** - phase-aware routing with benchmark-based backend selection and EMA smoothing
- **Priority scheduling** - `policy=PRIORITY` admits requests by `Request.priority` (lower int = higher priority), FIFO within the same priority; soft priority with anti-starvation rotation
- **4-tier memory enforcer** - safe / balanced / aggressive / custom hard limits with deadlock-free eviction
- **Multi-model concurrency** - EnginePool with LRU eviction, pinning, and TTL
- **MCP tool support** - list, discover, and execute MCP tools via API; `fusion-plugin-server` (stdio) is auto-discovered on PATH only when `mcp.auto_discover` is enabled in `settings.json`
- **Agent compatibility harness** - 10 first-class agent profiles (Codex, OpenCode, Qwen Code, Kilo Code, Hermes, Aider, LangChain, PydanticAI, SmolAgents, OpenHands) with an in-tree integration test suite; published compatibility matrix: 79 PASS / 0 FAIL on production. See [docs/agent-compatibility.md](docs/agent-compatibility.md)
- **LoRA / DORA fine-tuning** - train adapters on Apple Silicon via mlx_lm; job queue, SSE progress, adapter management
- **Admin web panel** - model management, live chat, HuggingFace downloads, online quantization
- **macOS native app** - SwiftUI with menu bar, auto-update, benchmark, fine-tune, model management, **hardware-aware setup wizard**
- **SkyReels-V3 video generation** - Pure-MLX port of the strongest open-source video model; all three branches (R2V/V2V/A2V) run end-to-end on real weights, with M5 Max dFlash attention + NF4 quantization keeping a 19B model at 720P under 14 GB resident memory
- **PyTorch -> MLX full-model converter** - `convert_skyreels_v3.py` one-shot converts SkyReels-V3's three branches (DiT + T5 + VAE + CLIP + audio) PyTorch weights to MLX safetensors, supporting bfloat16/float16/float32 + NF4 quantization with incremental per-shard writes to avoid unified-memory spikes
- **UMA Radix Latent cache** - repeat I2V requests skip the VAE-encode (model load + forward) via zero-copy `mx.array` reuse on Apple Silicon unified memory; extends the #178 radix cache from text KV to video frame latents (Phase-1: input-image latents, LTX-2 + Wan2.2). The UMA advantage the discrete-GPU CUDA stack cannot replicate. See [cache/LATENT_CACHE.md](fusion_mlx/cache/LATENT_CACHE.md)
- **Distributed pipeline parallelism** - split a transformer forward at a layer boundary across nodes; `/distributed/load_shard`, `/distributed/pipeline_step`, `/distributed/decode`, `/distributed/sync_weights` endpoints with bit-exact activation serialization (base64 `.npy`), final norm + lm_head decode (#630), and path-traversal confinement. See [docs/distributed-pipeline.md](docs/distributed-pipeline.md)
- **Public API boundary** - CI guard (`scripts/check_public_api_boundary.py`) that stops internal `fusion_mlx.*` modules from leaking into the public `fusion_mlx` import surface, with a grandparented whitelist for existing comfyui pairs. See [docs/public-api-boundary.md](docs/public-api-boundary.md)
- **Shim enhancement layer** - opt-in llama.cpp-capability modules under `fusion_mlx/shim/` (fused RoPE/RMSNorm, quantized KV, imatrix/IQ, grammar ring, MoE dispatch, Mamba SSD scan) with per-feature `FUSION_SHIM_*` degrade switches defaulting OFF; C++ extension (hardware probe, memory sentinel) built via `scripts/build_shim.sh`. See [docs/shim.md](docs/shim.md)

### Advanced Feature Recommendations

When you launch the macOS app for the first time, the **6-step Welcome wizard** auto-detects your Mac hardware and recommends optimal settings:

| Use Case | Recommended Models (selectable list) | DFlash | DSpark | TurboQuant | Max Context |
|----------|--------------------------------------|--------|--------|------------|-------------|
| 🤖 Agent (OpenClaw) | DeepSeek-V4-Flash, Qwen3.6-27B | ✅ | ❌ | ✅ (≥64GB) | 65K |
| 💻 Coding | Qwen3.5-9B, DeepSeek-Coder-V2 | ❌ | ✅ | ✅ (≥64GB) | 131K |
| 💬 Chat | Qwen3.5-9B, Gemma-4-31B | ❌ | ❌ | ✅ (≥64GB) | 32K |

Recommendations are based on real-time hardware detection (CPU cores, unified memory, GPU bandwidth, disk space). All settings are editable with validation warnings for out-of-range values.

## Quick Start

### Install

```bash
# Option 1: curl one-liner (auto-detects RAM, recommends model)
curl -fsSL https://raw.githubusercontent.com/dahai80/fusion-mlx/main/scripts/install.sh | bash

# Option 2: Homebrew (one-line install)
brew install dahai80/fusion-mlx/fusion-mlx

# Option 3: uv (fastest)
uv tool install fusion-mlx

# Option 4: pip
pip install fusion-mlx
```

> **Slim default install (v0.8.82+):** a bare `pip install fusion-mlx` installs
> only the text-LM serving path (mlx, mlx-lm, fastapi, uvicorn, pydantic,
> httpx) — about 300 MB lighter than before. Vision (VLM), audio, image-gen,
> video, embeddings, dflash, and document ingestion are now **optional extras**.
> Install everything with `pip install "fusion-mlx[full]"`, or pick one modality
> (see the table below). The server boots on a slim install; modality routes
> fail visibly with an install hint if their extra is absent.

### Optional Modality Extras

| Extra | What it enables | Install |
|-------|-----------------|---------|
| `[full]` | Every modality (pre-v0.8.82 behavior) | `pip install "fusion-mlx[full]"` |
| `[vlm]` | Vision-language models (mlx-vlm, transformers) | `pip install "fusion-mlx[vlm]"` |
| `[embeddings]` | Embedding + reranker serving (mlx-embeddings) | `pip install "fusion-mlx[embeddings]"` |
| `[audio]` | TTS / STT / STS (mlx-audio) | `pip install "fusion-mlx[audio]"` |
| `[image]` | Image generation (mflux-fusion, vendored wheel) | `pip install "fusion-mlx[image]"` |
| `[video]` | Video generation (opencv, librosa, imageio) | `pip install "fusion-mlx[video]"` |
| `[vision]` | OCR / vision preprocessing (opencv, torch, torchvision) | `pip install "fusion-mlx[vision]"` |
| `[dflash]` | DFlash speculative-decode draft model | `pip install "fusion-mlx[dflash]"` |
| `[dflash2]` | DFlash2 block-diffusion speculative decode | `pip install "fusion-mlx[dflash2]"` |
| `[document]` | PDF/DOCX/PPTX ingestion (markitdown) | `pip install "fusion-mlx[document]"` |
| `[grammar]` / `[llguidance]` | Grammar-constrained decoding backends | `pip install "fusion-mlx[grammar]"` |
| `[mcp]` | MCP server routes | `pip install "fusion-mlx[mcp]"` |
| `[threed]` | Hunyuan3D-2.1 3D generation (xatlas UV unwrap, trimesh GLB) | `pip install "fusion-mlx[threed]"` |

### First Run

```bash
# 1. Check your environment (no model load, <5s)
fusion-mlx doctor

# 2. Chat right away — spawns a server, picks a model by RAM
fusion-mlx chat

# 3. Or serve a specific model on port 11434
fusion-mlx serve qwen3.5-9b-4bit

# 4. List all available model aliases
fusion-mlx models

# 5. Upgrade to the latest version
fusion-mlx upgrade
```

### Authentication

API access requires a key set once in `~/.fusion-mlx/settings.json`:

```json
{ "auth": { "api_key": "<output of: openssl rand -hex 32>" } }
```

Loopback requests are **not** anonymous — every call needs
`Authorization: Bearer <key>` (or `x-api-key`). A serve boot with no key
configured generates one, writes it to `~/.fusion-mlx/settings.json`, and
prints it once in the startup log. For dev/test only,
`FUSION_ALLOW_ANONYMOUS=true` disables auth entirely (and skips generation).

### Chat API

```bash
curl http://localhost:11434/v1/chat/completions \
   -H "Authorization: Bearer $FUSION_MLX_KEY" \
   -H "Content-Type: application/json" \
   -d '{
     "model": "Qwen3-4B-Q4_K_M",
     "messages": [{"role": "user", "content": "What is 2+2?"}],
     "max_tokens": 64
   }'
```

OpenAI Python client:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="local")
resp = client.chat.completions.create(
    model="Qwen3-4B-Q4_K_M",
    messages=[{"role": "user", "content": "What is 2+2?"}],
    max_tokens=64,
)
print(resp.choices[0].message.content)
```

Anthropic API:

```python
import anthropic
client = anthropic.Anthropic(base_url="http://localhost:11434/v1", api_key="local")
resp = client.messages.create(
    model="Qwen3-4B-Q4_K_M",
    max_tokens=64,
    messages=[{"role": "user", "content": "What is 2+2?"}],
)
print(resp.content[0].text)
```

## CLI Reference

All subcommands support `--help` for full flag documentation. Shell tab completion is available (see [Tab Completion](#tab-completion)).

### Core Commands

| Command | Description |
|---------|-------------|
| `fusion-mlx serve <model>` | Start OpenAI/Anthropic-compatible server |
| `fusion-mlx chat [model]` | Interactive chat REPL (alias: `run`) |
| `fusion-mlx models` | List available model aliases |
| `fusion-mlx models --cached` | List only locally-downloaded models (alias: `ls`) |
| `fusion-mlx info <model>` | Show per-model profile (parsers, capability gates) |
| `fusion-mlx bench <model>` | Run benchmark |
| `fusion-mlx convert <model>` | Convert HuggingFace model to MLX format |
| `fusion-mlx doctor` | Check environment health (Python, packages, HF cache, network, native kernels) |

### Model Management

| Command | Description |
|---------|-------------|
| `fusion-mlx pull <model>` | Download a model to HuggingFace cache (no server needed) |
| `fusion-mlx rm <model>` | Remove a cached model (`-y` skips confirmation) |
| `fusion-mlx ps` | List running fusion-mlx servers |

### Server Lifecycle

Managed background server control (macOS app / Homebrew):

| Command | Description |
|---------|-------------|
| `fusion-mlx start` | Start as a managed background server |
| `fusion-mlx stop` | Stop the managed background server |
| `fusion-mlx restart` | Restart the managed background server |

All accept `--timeout <seconds>` (default 60). `start`/`restart` also accept `--no-wait`.

> **Configuration reload:** editing `~/.fusion-mlx/settings.json` by hand does **not** hot-reload — most fields (memory tier, scheduler caps, idle timeout, port/host) are read once at boot. Use the admin panel (`/admin` → Settings, `POST /api/settings`) for the subset of fields that apply at runtime (log level, model dirs, cache toggles), or run `fusion-mlx restart` to pick up everything else.

### Chat REPL

```bash
# Default model (qwen3.5-4b-4bit)
fusion-mlx chat

# Specific model with reasoning mode
fusion-mlx chat qwen3.5-9b-4bit --think

# Custom system prompt and temperature
fusion-mlx chat qwen3.5-9b-4bit --system "You are a poet." --temperature 0.9

# Connect to an existing server instead of spawning one
fusion-mlx chat qwen3.5-9b-4bit --port 11434
fusion-mlx chat qwen3.5-9b-4bit --base-url http://192.168.1.100:11434
```

| Flag | Description |
|------|-------------|
| `--think` | Enable thinking/reasoning mode (default: off) |
| `--system <prompt>` | System prompt prepended to conversation |
| `--max-tokens <N>` | Max tokens per response (default: 2048; 4096 with --think) |
| `--temperature <T>` | Sampling temperature (default: 0.7) |
| `--port <PORT>` | Connect to existing server on 127.0.0.1:PORT |
| `--base-url <URL>` | Connect to existing server at URL |
| `--ready-timeout <S>` | Seconds to wait for spawned server (default: 600) |
| `--response-timeout <S>` | Seconds to wait per response (default: 600) |

### Serve

```bash
# Single model
fusion-mlx serve qwen3.5-9b-4bit --port 11434

# Multi-model server (auto-discovers all models in directory)
fusion-mlx serve --model-dir ~/.cache/huggingface

# macOS app style
fusion-mlx serve --base-path ~/.fusion-mlx

# With speculative decoding
fusion-mlx serve qwen3.5-9b-4bit --enable-dspark

# With KV cache quantization (4-bit, 4× less memory traffic)
fusion-mlx serve qwen3.5-9b-4bit --kv-cache-turboquant
```

`start.sh` also accepts a model and spec-decode flags (passed through to
`fusion-mlx serve`), so you don't need to invoke the CLI directly:

```bash
# Single model with DFlash2 speculative decoding
./start.sh start qwen3.8-27b-4bit --enable-dflash2 --dflash2-drafter-path z-lab/Qwen3.8-27B-DFlash2

# Single model with DSpark
./start.sh start qwen3.5-9b-4bit --enable-dspark --dspark-drafter-path dspark_qwen3_8b_block7-mlx

# Discovery mode (no model = auto-discovers all models in model-dir)
./start.sh start

# Watchdog + model + MTP
./start.sh start --watchdog qwen3-8b-4bit --enable-mtp
```

`start.sh start` picks the chunked-prefill size automatically: 512 tokens
on display-attached Macs (32k-context prefills at larger chunks trip the
macOS interactivity watchdog, #1801), 4096 on headless hosts. Override it
by appending `--chunked-prefill-tokens N` (extra args pass through and win).

The server logs one `Effective config:` line at startup (chunk size, cache
modes, spec mode, memory tier); `./start.sh status` shows it so you can
confirm what actually ran.

Benchmarking note: identical non-streaming `temperature=0` requests hit the
response cache and return instantly (wall time ~0) — add a per-request
nonce system message or use streaming when timing repeated prompts.

### Bench

```bash
# Freeform benchmark
fusion-mlx bench qwen3.5-9b-4bit --num-prompts 10 --max-tokens 100

# Standardized community benchmark (submit to bench.dpdns.org)
fusion-mlx bench qwen3.5-9b-4bit --submit

# Validation tiers: smoke / speed / harness / all
# NOTE: --tier is not yet implemented in this build; use --num-prompts / --submit.
# fusion-mlx bench qwen3.5-9b-4bit --tier smoke
# fusion-mlx bench qwen3.5-9b-4bit --tier speed
# fusion-mlx bench qwen3.5-9b-4bit --tier all
```

| Flag | Description |
|------|-------------|
| `--submit` | Run standardized B=1 benchmark and submit to community leaderboard |
| `--tier <tier>` | Validation tier: smoke / speed / harness / all (not yet implemented — exits with a clear message) |
| `--base-url <URL>` | Attach to already-running server (for --tier) |
| `--num-prompts <N>` | Number of prompts (default: 10) |
| `--max-tokens <N>` | Max tokens per prompt (default: 100) |
| `--paged-cache-block-size <N>` | Tokens per paged cache block (default: 64) |
| `--max-cache-blocks <N>` | Maximum number of cache blocks (default: 1000) |
| `--enable-prefix-cache` | Enable prefix caching (default: on) |
| `--disable-prefix-cache` | Disable prefix caching |

### Convert

```bash
# Convert with 4-bit quantization
fusion-mlx convert qwen3.5-9b --quant-bits 4 -o ./qwen3.5-9b-4bit

# Convert and upload to HuggingFace
fusion-mlx convert mlx-community/Qwen3.5-9B --quant-bits 8 --upload-repo me/my-repo
```

This is **weight** quantization saved to disk, distinct from TurboQuant KV-cache compression (`--kv-cache-turboquant`), which is a runtime knob.

### Upgrade

Auto-detects your install method (brew / pip / install.sh) and runs the correct upgrade command:

```bash
fusion-mlx upgrade          # interactive confirmation
fusion-mlx upgrade -y       # skip confirmation
fusion-mlx upgrade --dry-run  # show what would run, then exit
```

### Agent Integrations

```bash
# List all available agent integrations
fusion-mlx agents

# Auto-configure an agent to use fusion-mlx
fusion-mlx agents hermes --setup
fusion-mlx agents codex --setup --model Qwen3-4B

# Test an agent integration
fusion-mlx agents hermes --test
```

### Share (SSH Tunnel)

Expose your local server behind a public URL:

```bash
fusion-mlx share
```

Creates an SSH tunnel to `fusionmlx.com`, giving you a shareable public URL for your local server. Useful for testing webhooks, sharing demos, or remote access.

### Telemetry

Anonymous usage telemetry is **opt-in** — nothing is sent unless you explicitly enable it.

```bash
fusion-mlx telemetry status    # check current state
fusion-mlx telemetry enable    # opt in
fusion-mlx telemetry disable   # opt out
fusion-mlx telemetry preview   # see exactly what would be sent
fusion-mlx telemetry reset     # delete consent + client-id (re-prompts next run)
```

Per-run override: `fusion-mlx --no-telemetry serve ...` disables telemetry for that invocation.

### Tab Completion

Shell tab completion is powered by [argcomplete](https://github.com/kislyuk/argcomplete). After installing fusion-mlx:

```bash
# Bash
eval "$(register-python-argcomplete fusion-mlx)"

# Zsh
autoload -U bashcompinit && bashcompinit
eval "$(register-python-argcomplete fusion-mlx)"

# Fish
register-python-argcomplete fusion-mlx > ~/.config/fish/completions/fusion-mlx.fish
```

Then `fusion-mlx chat gemma-4-<TAB>` completes model aliases instantly.

## Mirror Configuration

For users in regions where HuggingFace is slow or blocked (e.g. mainland China), fusion-mlx supports configuring a mirror source for model downloads. No manual environment variable export needed.

### Via config file (recommended)

Edit `~/.fusion-mlx/settings.json` and set the `huggingface.endpoint` field:

```json
{
  "huggingface": {
    "endpoint": "https://hf-mirror.com"
  }
}
```

`start.sh` automatically reads this config and sets `HF_ENDPOINT` for model downloads. Run `start.sh tune` to generate the config with the default mirror pre-filled.

### Via environment variable

```bash
# One-time override
HF_MIRROR=https://hf-mirror.com fusion-mlx pull Qwen3-4B

# Persistent (add to ~/.zshrc or ~/.bashrc)
export HF_MIRROR=https://hf-mirror.com
```

### Priority order

1. `HF_MIRROR` environment variable (highest)
2. `huggingface.endpoint` in `~/.fusion-mlx/settings.json`
3. Built-in default: `https://hf-mirror.com`

## Supported Models

| Type | Engine | Example Models |
|------|--------|----------------|
| LLM | `BatchedEngine` | Qwen, Llama, Mistral, Gemma, DeepSeek, Kimi |
| VLM | `VLMBatchedEngine` | Qwen2-VL, LLaVA, InternVL |
| Embedding | `EmbeddingEngine` | BGE, E5, GTE |
| Reranker | `RerankerEngine` | Cohere, Jina rerankers |
| STT | `STTEngine` | Whisper, VibeVoice-ASR |
| TTS | `TTSEngine` | Kokoro, VibeVoice |
| Music | `MusicGenEngine` | ACE-Step1.5 turbo (text-to-music DiT) |
| ImageGen | `ImageGenEngine` | Flux 2, SD3-Medium, SDXL, Stable Cascade, Qwen-Image-2512, Qwen-Image-2.1 (RGBA transparent PNG) |
| VideoGen | `VideoGenEngine` | LTX-2, Wan2, SkyReels-V3 (pure-MLX ports) |

> **Rerank note:** the `max_chunks_per_doc` field is accepted in the request schema for forward compatibility but is not yet honored at runtime — passing it returns HTTP 400 with a clear message. Chunking is fixed by the model's tokenizer window today.

## Quantization Formats

| Category | Formats |
|----------|---------|
| GGUF/GGML | Q2_K, Q3_K_S/M/L, Q4_0, Q4_1, Q4_K_S/M, Q5_0, Q5_1, Q5_K_S/M, Q6_K, Q8_0, Q8_K |
| Imatrix | IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_M, IQ3_S, IQ4_NL, IQ4_XS |
| TurboQuant | TQ1_0, TQ2_0 |
| MLX-native | mxfp4, mxfp8, 6bit (ParoQuant), 4bit, 8bit, F16, BF16, F32 |
| MLX Recipes | mixed_3_4, mixed_2_6, mixed_2_4, mixed_3_6, mixed_4_6, quant2_all, quant2, quant2_128, quant2_flat (see below) |
| NVFP4 (read-only) | NVFP4 (E2M1 + E4M3 block scale) - NVIDIA 4-bit checkpoints dequantized to bf16 at load (#179) |

> **NVFP4** is a format-compatibility bridge, not a speed path: NVIDIA NVFP4 weights (4-bit E2M1, 2 per byte, with E4M3 block scales) are detected and dequantized to bf16 during `safetensors` load, so externally-quantized NVFP4 DiT checkpoints run without a separate conversion step. The 4-bit storage win is not retained at inference. Detection is conservative (uint8 weight + sibling block-scale with 1-scale-per-16-elements) and is a silent no-op on non-NVFP4 checkpoints.

### Quantization Recipes

MLX recipe quantization provides pre-tuned mixed-bit plans that maximize decode speed for Apple Silicon. Both modes produce standard mlx-lm safetensors compatible with any MLX runtime.

The macOS app offers a mode toggle between:

- **oQ Online** - sensitivity-based per-layer quantization (original mode)
- **MLX Recipe** - pre-tuned quantization plans via `mlx_lm.convert --quant-recipe <name>`

| Recipe | Label | BPW | Speed vs mxfp8 | Category |
|--------|-------|-----|-----------------|----------|
| mixed_3_4 | Mixed 3/4-bit | 3.68 | +96% | recommended |
| mixed_2_6 | Mixed 2/6-bit | 3.25 | +112% | recommended |
| mixed_2_4 | Mixed 2/4-bit | 2.95 | +131% | aggressive |
| mixed_3_6 | Mixed 3/6-bit | 4.0 | +75% | balanced |
| mixed_4_6 | Mixed 4/6-bit | 4.85 | +57% | conservative |
| quant2_all | quant2-all | 2.37 | +162% | recommended |
| quant2 | quant2 | 2.72 | +144% | aggressive |
| quant2_128 | quant2-g128 | 2.46 | +161% | aggressive |
| quant2_flat | quant2-flat | 2.25 | +167% | experimental |
| mxfp4 | MLX FP4 | 4.0 | +75% | conservative |
| mxfp8 | MLX FP8 | 8.0 | baseline | conservative |

**Recommended**: `mixed_3_4` or `quant2_all` for best quality/speed tradeoff. **Conservative**: `mixed_4_6` or `mxfp4` when quality is priority. **Aggressive**: `mixed_2_4` or `quant2` when maximizing speed on constrained memory.

## Latent Sparse Attention (LSA) Serving

Long-context sparse decoding for `qwen3_5` full-attention layers (P2/P3, validated on
Qwen3.8-27B). At serve time the adapter wraps every full-attention layer named in a
distilled projection map: single-stream decode scores bucket centroids over an
incremental index, expands the top-p buckets to top-k keys, and runs SDPA over the
selected keys plus the sink and the sliding window — the full KV cache is still
maintained, so the scheduler surface is unchanged. Prefill and batched decode stay on
the dense path; the selection index is rebuilt from the cache at the first decode step
of each request, which also covers radix cache hits.

```bash
fusion-mlx serve models/qwen38-27b \
    --enable-lsa --lsa-map models/maps/qwen38_27b__long-16k-1M-heavy-key-and-query-d2048.safetensors \
    --kv-cache-turboquant k8v4 --text-only
```

TurboQuant k8v4 coexistence (#1513): with `--kv-cache-turboquant k8v4` the KV cache is
quantized to 8-bit keys / 4-bit values after the first prefill chunk — every later
chunk quantizes on append and prefill attention runs the quantized fast path, so the
cache grows at the packed rate (~24.8 kB/token on this model) instead of fp16's
64 kB/token. The LSA selection index is rebuilt from dequantized rows (8-bit keys keep
top-64 agreement at 0.99; 4-bit keys measured 0.83-0.91 and are refused for LSA).
SSD prefix-cache blocks store the packed states and restore across requests (16k
repeat requests hit `cached_tokens` with full accuracy). A memory-budget gate arms the
prefill guard with the TQ-accurate bytes/token and a unified-memory x 0.85 ceiling, and
the API context preflight uses the budget-derived context instead of the tokenizer
cap. fp16 LSA (no TurboQuant) remains supported with `--kv-cache-dtype bf16`.

Constraints: `--enable-lsa` + `--kv-cache-turboquant` requires k8v4 mode (4-bit keys
are refused for LSA serving); `--enable-lsa` without `--lsa-map` fails at boot.
RULER single-needle accuracy (needle at end of context) on Qwen3.8-27B: 4k and 32k
2/2 HIT with cross-request prefix reuse (32k wall 132 s fresh vs 56 s restored);
128k HIT on a fresh request. Same-session A/B at 32k (Qwen3.8-27B, needle at
end of context, 3/3 HIT both arms): LSA+k8v4 decodes at ~1.5 tok/s vs ~6.8
tok/s full-attention fp16 KV — the sparse decode path trades ~4.6x decode
throughput for the packed KV footprint; prefill-side memory is the payoff at
128k+. Diagnostics: set `LSA_SELECT_LOG=1` (optionally
`LSA_PROBE_LO`/`LSA_PROBE_HI`) to log per-step selection state.

## API Compatibility

| API | Endpoints | Status |
|-----|-----------|--------|
| OpenAI Chat | `/v1/chat/completions`, `/v1/models` | ✅ Fully compatible |
| OpenAI Legacy | `/v1/completions` | ✅ Supported |
| OpenAI Responses | `/v1/responses`, `/v1/responses/{id}`, `/v1/responses/compact`, `WS /v1/responses/ws` | ✅ Stateful chains (`previous_response_id`), base64 compaction blobs, WebSocket transport |
| Anthropic Messages | `/v1/messages`, `/v1/count_tokens` | ✅ Fully compatible |
| Audio | `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/audio/music`, `/v1/audio/voices` | ✅ Supported; preset voices, trained packs (`voice_ref`), server-side reference bundles (#1383) |
| Images | `/v1/images/generate`, `/v1/images/generations`, `/v1/images/edits`, `/v1/images/super-resolution` | ✅ Generate (Flux 2, SD3-Medium, SDXL, Stable Cascade, Qwen-Image-2512, Qwen-Image-2.1 RGBA); edits (OpenAI SDK multipart, Fill/Kontext); Super-resolution (RealESRGAN x4plus, pure MLX, #752) |
| Videos | `/v1/videos/generate` | ✅ Supported (LTX-2, Wan2, SkyReels-V3; pure-MLX ports) |
| 3D | `/v1/3d/generate` | ✅ Hunyuan3D-2.1 image→textured GLB (shape MoE DiT + ShapeVAE + marching cubes + paint multiview diffusion + xatlas UV bake) |
| Embeddings | `/v1/embeddings` | ✅ Supported |
| Reasoning | `/v1/reasoning` | ✅ Explicit thinking step API (DeepSeek-R1, QwQ, etc.) |
| OCR | `/v1/ocr` | ✅ 4 dedicated OCR engines (DeepSeek-OCR, DOTS-OCR, GLM-OCR) |
| Sessions | `/v1/sessions/{id}/stats`, `/v1/sessions/{id}/context` | ✅ Per-session token usage + context cap (#226) |
| MCP | `/v1/mcp/tools`, `/v1/mcp/servers`, `/v1/mcp/execute` | ✅ Supported |
| Model Manager | `/admin/api/model-manager/models`, `.../load`, `.../unload`, `.../status` | ✅ Scoped-key model lifecycle (#302) |
| Embedding Mgr | `/admin/api/model-manager/embedding/*` | ✅ Pin/unpin/status for embedding models (#302) |
| OpenClaw Agent | `/v1/openclaw/agent/*` | ✅ Sessions, turns, tool calling, SSE streaming |
| Agent Graph | `/v1/agents/graphs`, `/v1/agents/run` | ✅ CRUD + export + run (in-memory) |
| Base Info | `/v1/base` | ✅ MLX runtime capability detection |
| Convert / Quantize | `/v1/convert`, `/v1/quantize`, `/v1/quantize/layered` (+ `.../jobs/{id}` GET/DELETE) | ✅ Async HF→MLX conversion + weight quantization, TTL+cap job cleanup (#1010) |
| Watermark | `/v1/watermark/embed`, `/v1/watermark/verify` | ✅ Weight-tensor LSB watermark (#656) |
| Server Utils | `/props`, `/tokenize`, `/detokenize`, `/v1/models/rescan`, `/metrics`, `/metrics.json`, `/v1/load-model`, `/v1/unload-model` | ✅ mlx-serve parity: server props, tokenizer round-trip, model rescan, Prometheus + JSON metrics, body-shape model load/unload |

## Weight-Tensor Watermark (#656)

Secret-seeded LSB spread-spectrum watermark embedded into model weight tensors.
Tamper-resistant: a redistributor who ships only the weights still carries the
watermark. Hub-aligned signature `sha256(f"{secret}:{model}::{json.dumps(payload, sort_keys=True)}")[:32]`
is shared with Fusion-Model-Hub, which validates provenance without importing MLX.

**Prerequisite:** set a non-default secret env var. The route returns `503`
on a default/empty secret:

```bash
export FMH_WATERMARK_SECRET=CHANGE_ME
```

**Embed** — writes a watermarked copy to `output_path` (must be under
`~/.fusion-mlx/models/`). Admin + hub-source gated. Synchronous (returns
`output_path`, `signature`, `carrier_count` in the body):

```bash
curl http://localhost:8897/v1/watermark/embed \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <admin-key>" \
  -d '{
    "model": "org/model",
    "payload": {"owner": "dahai80", "purpose": "provenance"},
    "secret": "<FMH_WATERMARK_SECRET or omit to use env>",
    "output_path": "~/.fusion-mlx/models/wm-out"
  }'
```

**Verify** — extracts and verifies the embedded payload. Returns `200` with
`verified: false` (not an error) when the payload is absent/corrupted:

```bash
curl http://localhost:8897/v1/watermark/verify \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <admin-key>" \
  -d '{
    "model": "~/.fusion-mlx/models/wm-out",
    "secret": "<FMH_WATERMARK_SECRET or omit to use env>"
  }'
```

Quantized (int4/int8) weight tensors are config-driven skipped during
embed/verify — only floating-point tensors carry the watermark.

## OCR — Dedicated Document Recognition

fusion-mlx provides 4 purpose-built OCR engines via the `/v1/ocr` endpoint:

| Engine | model_type | Best For | Default Prompt |
|--------|-----------|----------|---------------|
| DeepSeek-OCR | `deepseekocr` | General documents, tables | "Convert the document to markdown." |
| DeepSeek-OCR v2 | `deepseekocr_2` | Improved accuracy, CJK | "Convert the document to markdown." |
| DOTS-OCR | `dots_ocr` | Clean markdown output | "Convert this page to clean Markdown while preserving reading order." |
| GLM-OCR | `glm_ocr` | Chinese text recognition | "Text Recognition:" |

```bash
# OCR via API
curl http://localhost:8897/v1/ocr \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseekocr",
    "image": "data:image/png;base64,<BASE64>",
    "output_format": "markdown"
  }'

# OCR with local file path
curl http://localhost:8897/v1/ocr \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dots_ocr",
    "image": "/path/to/document.png",
    "output_format": "text"
  }'

# OCR via Python
import requests
resp = requests.post("http://localhost:8897/v1/ocr", json={
    "model": "glm_ocr",
    "image": "https://example.com/invoice.jpg",
    "output_format": "json"
})
print(resp.json()["results"][0]["text"])
```

Output formats: `text` (plain), `markdown` (default), `json` (`{"text": "..."}`).

Each engine uses temperature=0 and optimized generation defaults (max_tokens, repetition_penalty) for deterministic OCR output.

## Tool Calling & Structured Output

### 21 Tool Parsers — Full Coverage for Every Major Model

fusion-mlx ships 21 tool-call parsers, matching or exceeding every other MLX runtime:

| Parser | Models | Streaming |
|--------|--------|-----------|
| hermes | Hermes-series | ✅ |
| llama | Llama 3.x | ✅ |
| qwen | Qwen 2.x/3.x | ✅ |
| deepseek | DeepSeek-V2/V3 | ✅ |
| deepseek_v3 | DeepSeek-V3 native | ✅ |
| deepseekv31 | DeepSeek-V3.1 | ✅ |
| harmony | OpenAI harmony | ✅ |
| gemma4 | Gemma 4 | ✅ |
| mistral | Mistral/Mixtral | ✅ |
| granite | IBM Granite | ✅ |
| minimax | MiniMax | ✅ |
| kimi | Moonshot Kimi | ✅ |
| glm47 | GLM-4.7 | ✅ |
| nemotron | NVIDIA Nemotron | ✅ |
| functionary | Functionary | ✅ |
| seed_oss | Seed-OSS | ✅ |
| ui_tars | UI-TARS | ✅ |
| xlam | xLAM | ✅ |
| qwen3coder | Qwen3-Coder | ✅ |
| auto | Auto-detect from model config | ✅ |
| 3gap_stream | 3-gap streaming | ✅ |

### Grammar-Constrained Decoding — Dual Backend

| Backend | Install | Priority |
|---------|---------|----------|
| **llguidance** | `pip install fusion-mlx[llguidance]` | Default (AUTO) |
| **xgrammar** | `pip install fusion-mlx[grammar]` | Fallback |

### Usage

```bash
# JSON schema enforcement (OpenAI-compatible)
curl -X POST /v1/chat/completions -d '{
  "model": "my-model",
  "messages": [...],
  "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {"name": {"type": "string"}}}}},
  "grammar_backend": "auto"
}'

# vLLM-compatible structured_outputs
curl -X POST /v1/chat/completions -d '{
  "model": "my-model",
  "messages": [...],
  "structured_outputs": {"json_schema": "{\"type\":\"object\",\"properties\":{\"answer\":{\"type\":\"string\"}}}"},
  "grammar_backend": "llguidance"
}'

# Regex, choice, grammar
"structured_outputs": {"regex": "[A-Z][a-z]+"}
"structured_outputs": {"choice": ["yes", "no", "maybe"]}
"structured_outputs": {"grammar": "root ::= [a-z]+", "format": "lark"}
```

### Backend Selection

- `"auto"` (default): prefers llguidance → xgrammar → no constraint
- `"llguidance"`: uses llguidance exclusively
- `"xgrammar"`: uses xgrammar exclusively

## Model Aliases

```bash
fusion-mlx serve --model claude-4.6-sonnet   # -> Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit
fusion-mlx serve --model gpt-4o               # -> Qwen3-32B-A3B-Think-2512-MLX
```

## Low-Resource Mac (8–24 GB)

fusion-mlx is the only MLX runtime that **runs 27B models on 8 GB Macs**:

| RAM | Recommended Model | Quant | Resident Memory | Speed |
|-----|-------------------|-------|-----------------|-------|
| 8 GB | Qwen3-4B | 4-bit | ~3.5 GB | Full speed |
| 16 GB | Qwen3.5-9B | 6-bit | ~8 GB | Full speed |
| 16 GB | Qwen3.6-27B | **quant2-flat** | **~7.1 GB** | **1.67× faster** than mxfp8 |
| 24 GB | Qwen3.6-27B | mxfp8 | ~18 GB | Full speed |
| 32 GB | Qwen3.6-27B | 6-bit | ~22 GB | Full speed |
| 64 GB+ | Qwen3-72B | 4-bit | ~42 GB | Full speed |

`install.sh` auto-detects your RAM via `sysctl hw.memsize` and recommends the best model. The macOS app Welcome Wizard does the same with a 6-step guided setup.

**quant2-flat** is unique to fusion-mlx — 2-bit weight quantization that keeps a 27B model under 8 GB while being **faster** than higher-precision formats.

## Drop-in Ollama Replacement

fusion-mlx exposes **both** OpenAI and Anthropic APIs — something Ollama cannot do:

| Feature | Ollama | fusion-mlx |
|---------|--------|------------|
| OpenAI Chat API | ❌ (custom only) | ✅ `/v1/chat/completions` |
| Anthropic Messages API | ❌ | ✅ `/v1/messages` |
| Streaming (SSE) | ✅ | ✅ |
| SSE keepalive | ❌ | ✅ (anti-timeout ping) |
| Context scaling | ❌ | ✅ (auto-cap max_tokens) |
| Tool calling | ✅ | ✅ (21 parsers) |
| Structured output | ❌ | ✅ (llguidance + xgrammar) |
| Embeddings | ✅ | ✅ |
| Image generation | ❌ | ✅ (Flux 2) |
| Video generation | ❌ | ✅ (LTX-2, Wan2, SkyReels-V3) |
| STT / TTS | ❌ | ✅ |
| OCR (dedicated engines) | ✅ | ✅ (4 OCR engines + `/v1/ocr` API) |
| Model aliases | ✅ | ✅ (`serve --model gpt-4o`) |
| Profile syntax | ✅ (`modelfile`) | ✅ (`model:profile` zero-mem) |
| Continuous batching | ❌ | ✅ (vLLM-style scheduler) |
| Prefix KV cache | ❌ | ✅ (block-aware + COW + SSD) |
| Homebrew install | ✅ | ✅ (`brew install dahai80/fusion-mlx/fusion-mlx`) |

```bash
# Point any OpenAI-compatible tool at fusion-mlx
export OPENAI_API_BASE=http://localhost:8897/v1

# Or use Anthropic SDK directly
export ANTHROPIC_BASE_URL=http://localhost:8897/v1

# Or use Ollama SDK / Open WebUI directly
export OLLAMA_HOST=http://localhost:8897
```

### Ollama-Compatible API

fusion-mlx now exposes Ollama-compatible endpoints so tools like **Open WebUI**, **LibreChat**, and the `ollama` CLI work out of the box:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/generate` | POST | Text generation (prompt-based) |
| `/api/chat` | POST | Chat with message array |
| `/api/tags` | GET | List local models |
| `/api/version` | GET | Server version |

```bash
# Chat via Ollama API
curl http://localhost:8897/api/chat \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "Hello!"}]}'

# Generate text
curl http://localhost:8897/api/generate \
  -d '{"model": "qwen3", "prompt": "Write a haiku about code"}'

# List models
curl http://localhost:8897/api/tags
```

### Model Profiles (`model:profile` syntax)

Switch sampling presets without loading a separate model — zero extra memory:

```bash
# Use the "creative" profile for qwen3 — high temperature, more tokens
curl http://localhost:8897/v1/chat/completions \
  -d '{"model": "qwen3:creative", "messages": [...]}'

# Same for Anthropic API
curl http://localhost:8897/v1/messages \
  -d '{"model": "qwen3:creative", "messages": [...]}'
```

Profiles are configured in the admin panel (**Model Settings → Profiles → Expose as model**).
Request-level parameters always take precedence over profile defaults.

## Integrations

```bash
# Claude Code - use fusion-mlx as your local Anthropic API
# Includes SSE keepalive (anti-timeout), context scaling (auto-cap max_tokens),
# and auto-compact window (CLAUDE_CODE_AUTO_COMPACT_WINDOW)
fusion-mlx launch claude

# Codex CLI (OpenAI) - configures ~/.codex/config.toml
fusion-mlx launch codex --model Qwen3-4B

# Hermes Agent - configures ~/.hermes/config.yaml
fusion-mlx launch hermes --model Qwen3-4B

# OpenCode - configures ~/.config/opencode/opencode.json
fusion-mlx launch opencode --model Qwen3-4B

# OpenClaw - batch agent processing
fusion-mlx launch openclaw --model Qwen3-4B

# ComfyUI - image generation with Flux 2
fusion-mlx launch comfyui

# GitHub Copilot
fusion-mlx launch copilot

# Qwen Code - env-var based
fusion-mlx launch qwen-code --model Qwen3-4B

# OpenHands - env-var based
fusion-mlx launch openhands --model Qwen3-4B

# Kilo Code - env-var based
fusion-mlx launch kilo-code --model Qwen3-4B

# Factory Droid - env-var based
fusion-mlx launch factory-droid --model Qwen3-4B

# Kimi Code (Moonshot) - env-var based
fusion-mlx launch kimi-code --model Qwen3-4B

# PydanticAI - configures ~/.pydantic-ai/config.json
fusion-mlx launch pydantic-ai --model Qwen3-4B

# smolagents (HuggingFace) - configures ~/.smolagents/config.json
fusion-mlx launch smolagents --model Qwen3-4B
```

## Pipeline Stage API & Step Callbacks (Fusion-ComfyUI)

For ComfyUI-style integrations that need per-stage control of the generation
pipeline (rather than a single `generate()` call), the image and video engines
expose a streaming stage API plus a per-step progress callback.

### Stage API (#170)

`ImageGenEngine` and `VideoGenEngine` expose paired load / run / unload methods
so a host can hold the text encoder, DiT, and VAE independently and free memory
between stages (`gc.collect()` + `mx.metal.clear_cache()` + active-memory log):

| Stage | Load | Run | Unload |
|---|---|---|---|
| Text encoder | `load_text_encoder()` | `encode_text(prompt) -> {"embed","text_ids"}` | `unload_text_encoder()` |
| DiT | `load_dit()` | `denoise(latent, pos_embed, neg_embed, steps, cfg, seed[, num_frames][, control][, inpaint_mask=, init_latent=])` | `unload_dit()` |
| VAE | `load_vae()` | `decode(latent)` / `decode_tiled(latent, tile_size=256)` | `unload_vae()` |
| VAE encoder (#652/#653) | `load_vae_encoder()` | `encode(pixels) -> latent` (Surface A, #653) / `encode_control(image=, width=, height=, num_frames=, control_video=, control_mask=, reference_images=, camera_conditions=, controlnet_image=, control_type=, controlnet_strength=) -> ControlState \| None` (Surface B, #653) | `unload_vae_encoder()` |

> **Wan2 conditioning (#652):** `encode_control()` encodes I2V / VACE / camera
> conditioning up front into a `ControlState` that the staged `denoise(control=...)`
> threads into `run_denoise` bit-exactly mirroring the monolith `generate_video`.
> Dispatches on `model_type`: VACE → `control_hidden_states`; I2V-14B → channel-concat
> `y_i2v`; TI2V-5B → `z_img` + `i2v_mask` (mask-blend); Fun-Camera → `y_camera`.
> Pure T2V (`image=None`, no camera) returns `None` — the pure-noise path is untouched.
> VACE / i2v paths require `load_vae_encoder()` first (raise otherwise); camera skips
> the gate. The `vae_encoder` flag is inject-on-load / pop-on-unload, not pre-declared.

> **#653 surfaces (Wan2 + SkyReels):**
> - **Surface A (VAE encode):** `encode(pixels) -> 5D latent` is now wired on 9 backends
>   (Wan2, SkyReels, ltx_video_legacy, svd, cosmos, hunyuanvideo, cogvideox, minimax_h3,
>   ltx2_5). `ltx2` / `opensora` / `uniworld` defer to follow-up issues. Numpy-bridges on
>   the caller thread, rebuilds `mx.array` + `mx.eval` on the worker thread (#630 stream
>   invariant).
> - **Surface B (ControlNet):** `encode_control(controlnet_image=<path>, control_type="canny",
>   controlnet_strength=1.0)` builds a `ControlNet` adapter + preprocessed control latent,
>   returned on `ControlState.controlnet_adapter`/`.controlnet_latent`. `denoise(control=...)`
>   injects per-step residuals into the DiT block loop (Wan2 `wan_2.py`; SkyReels
>   `pipelines/__init__.py`).
> - **Surface C (inpaint mask):** `denoise(..., inpaint_mask=<5D mask>, init_latent=<5D latent>)`
>   re-composites `mask*latents + (1-mask)*init` after each denoise step — `mask=1` reactive,
>   `mask=0` frozen (restored to `init_latent` bit-exactly). Orthogonal to the TI2V mask blend.

Latents flow as unpacked `(batch, c, h, w)` `mx.array` across all stages
(matches mflux `prepare_latents` output and `decode_packed_latents` input;
`h`/`w` derive from the array shape, no extra size params).

> **MLX stream constraint:** latents/embeds must be engine-native - created by
> `encode_text` or another stage running in the single image-executor thread
> (`max_workers=1`, `_init_mlx_thread`). Arrays created in a caller thread hit
> `RuntimeError: There is no Stream(gpu, 0) in current thread` on the per-step
> `mx.eval`. Stage-to-stage flow stays native because the executor is
> single-threaded.

`unload_*` drops the submodule reference to `None`; mflux loads all stages in
`__init__`, so reloading a single unloaded stage requires re-instantiating the
engine (the load methods raise `RuntimeError` with that guidance).

Video backends inherit `NotImplementedError` defaults for the stage API (issue
#170 phase 2); Surface A (`encode`) is now wired on 9 backends (#653), Surface B
(ControlNet) + Surface C (inpaint) on Wan2 + SkyReels (#653). The 10 other
denoise-less backends defer Surface B+C to per-family follow-up issues (#653
follow-ups) — their generate paths are monolithic (no separable `run_denoise`).
`Wan2Backend` additionally implements the full I2V / VACE / camera conditioning
stage surface (#652).

### Step callback (#171)

`generate()` (image) and `VideoGenEngine.generate()` accept
`on_step: Callable[[int, int], Awaitable[None]] | None`, fired as
`on_step(step, total_steps)` after each denoise step. The async callback is
bridged onto the synchronous mflux denoise loop via
`asyncio.run_coroutine_threadsafe` (fire-and-forget; errors logged, never
block generation). Image uses a real per-step subscriber on `flux.callbacks`;
video wires it through `VideoGenParams.on_step`.

### Model registry listing (#172)

`list_available_models()` in `fusion_mlx/model_registry.py` now returns the
full set of discoverable models additively (registered + discovered), so hosts
can enumerate models without a separate discovery call.

## Admin Panel

Access at `http://localhost:11434/admin`:

- **Models** - load / unload / pin models dynamically, ParoQuant compat detection
- **Chat** - live chat interface for testing any model
- **Downloads** - HuggingFace / ModelScope model downloads with progress tracking
- **Quantization** - online quantization (oQ) pipeline
- **Benchmarks** - throughput and accuracy benchmarking
- **Fine-Tune** - LoRA / DORA adapter training with live progress, job queue, adapter management
- **Monitoring** - real-time memory, performance, and request metrics
- **Settings** - global / per-model configuration, sub-API key management

## macOS App

Native SwiftUI app with menu bar integration:

- One-click model launch and server control
- Quantization mode toggle: **oQ Online** (sensitivity-based) / **MLX Recipe** (pre-tuned plans)
- **Fine-Tune screen** - LoRA / DORA training with advanced config, live progress, adapter management, read-only lease snapshots
- **Real-weight evaluation** - durable PPL jobs with quant-variant picker, lease display and sanitized result history
- **Agent Canvas** - native host for the web graph editor; save/load through the real canvas bridge with the shared authenticated session
- Throughput & accuracy benchmarking
- Auto-update from GitHub Releases
- Model management and downloads
- Live server status in menu bar

Download from [GitHub Releases](https://github.com/dahai80/fusion-mlx/releases).

## Fine-Tuning (LoRA / DORA)

Train LoRA or DORA adapters on any loaded model using `mlx_lm.tuner` under the hood.

### In-place adapter serving (#389)

By default each served adapter reloads the full base model. Set
`FUSION_LORA_INPLACE_SWAP=1` (plus `FUSION_LORA_ALLOWED_DIRS`) to keep one base
engine resident and swap adapters in place in milliseconds — no second base
copy, correct for quantized bases. See
[docs/lora-inplace-swap.md](docs/lora-inplace-swap.md).

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/admin/api/fine-tune/jobs` | Create a training job |
| GET | `/admin/api/fine-tune/jobs` | List all jobs |
| GET | `/admin/api/fine-tune/jobs/{id}` | Get job details |
| GET | `/admin/api/fine-tune/jobs/{id}/stream` | SSE progress stream |
| POST | `/admin/api/fine-tune/jobs/{id}/cancel` | Cancel a running job |
| DELETE | `/admin/api/fine-tune/jobs/{id}` | Delete a job record |
| GET | `/admin/api/fine-tune/adapters` | List saved adapters |
| POST | `/admin/api/adapters/load` | Verified adapter load with pinned SHA-256 (#2018) |
| DELETE | `/admin/api/fine-tune/adapters` | Delete an adapter |
| POST | `/admin/api/fine-tune/adapters/{model_id}/{adapter_name}/serve` | Serve adapter via EnginePool |
| POST | `/admin/api/fine-tune/adapters/{model_id}/{adapter_name}/unload` | Unload adapter engine |
| GET | `/admin/api/fine-tune/models` | List fine-tunable models |
| POST | `/admin/api/fine-tune/logprob` | Score prompt+completion logprob (#363) |
| POST | `/admin/api/fine-tune/grpo/jobs` | Create a GRPO RL training job (#363) |
| GET | `/admin/api/fine-tune/grpo/jobs` | List GRPO jobs |
| GET | `/admin/api/fine-tune/grpo/jobs/{id}` | Get GRPO job details |
| GET | `/admin/api/fine-tune/grpo/jobs/{id}/stream` | SSE GRPO progress stream |
| POST | `/admin/api/fine-tune/grpo/jobs/{id}/cancel` | Cancel a GRPO job |
| DELETE | `/admin/api/fine-tune/grpo/jobs/{id}` | Delete a GRPO job record |
| POST | `/admin/api/fine-tune/rft/jobs` | Create an RFT rejection-sampling training job (#9) |
| GET | `/admin/api/fine-tune/rft/jobs` | List RFT jobs |
| GET | `/admin/api/fine-tune/rft/jobs/{id}` | Get RFT job details |
| GET | `/admin/api/fine-tune/rft/jobs/{id}/stream` | SSE RFT progress stream |
| POST | `/admin/api/fine-tune/rft/jobs/{id}/cancel` | Cancel an RFT job |
| DELETE | `/admin/api/fine-tune/rft/jobs/{id}` | Delete an RFT job record |
| POST | `/admin/api/fine-tune/vlm/jobs` | Create a vision-language LoRA/SFT fine-tune job (#797) |
| GET | `/admin/api/fine-tune/vlm/jobs` | List VL fine-tune jobs |
| GET | `/admin/api/fine-tune/vlm/jobs/{id}` | Get VL fine-tune job details |
| GET | `/admin/api/fine-tune/vlm/jobs/{id}/stream` | SSE VL fine-tune progress stream |
| POST | `/admin/api/fine-tune/vlm/jobs/{id}/cancel` | Cancel a VL fine-tune job |
| DELETE | `/admin/api/fine-tune/vlm/jobs/{id}` | Delete a VL fine-tune job record |
| POST | `/admin/api/fine-tune/dpo/jobs` | Create a DPO preference training job (#399) |
| POST | `/admin/api/fine-tune/orpo/jobs` | Create an ORPO preference training job (#399) |
| GET | `/admin/api/fine-tune/dpo/jobs` | List DPO/ORPO jobs |
| GET | `/admin/api/fine-tune/dpo/jobs/{id}` | Get DPO/ORPO job details |
| GET | `/admin/api/fine-tune/dpo/jobs/{id}/stream` | SSE DPO/ORPO progress stream |
| POST | `/admin/api/fine-tune/dpo/jobs/{id}/cancel` | Cancel a DPO/ORPO job |
| DELETE | `/admin/api/fine-tune/dpo/jobs/{id}` | Delete a DPO/ORPO job record |
| GET | `/admin/api/telemetry/status` | Telemetry enabled/consent/queue/activation overview (#5) |
| GET | `/admin/api/telemetry/queue` | Telemetry queue counters (pending/enqueued/dropped/flushes) |
| GET | `/admin/api/telemetry/activations` | Activation milestone markers fired |
| GET | `/admin/api/telemetry/alerts` | Derived alert signals (flush failures, drops, backlog) |

### Quick Example

```bash
# Create a LoRA training job
curl -X POST http://localhost:11434/admin/api/fine-tune/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "qwen3.5-9b",
    "dataset": " ~/data/my-dataset.jsonl",
    "adapter_name": "my-lora",
    "config": {
      "fine_tune_type": "lora",
      "lora_rank": 8,
      "lora_alpha": 16.0,
      "lora_layers": 16,
      "learning_rate": 1e-5,
      "batch_size": 4,
      "iters": 100,
      "max_seq_length": 2048
    }
  }'

# Stream progress (SSE)
curl -N http://localhost:11434/admin/api/fine-tune/jobs/{job_id}/stream

# List saved adapters
curl http://localhost:11434/admin/api/fine-tune/adapters

# Serve a trained adapter for inference
curl -X POST http://localhost:11434/admin/api/fine-tune/adapters/qwen3.5-9b/my-lora/serve

# Unload adapter when done
curl -X POST http://localhost:11434/admin/api/fine-tune/adapters/qwen3.5-9b/my-lora/unload
```

### MXFP8 Training (#425)

Mixed-precision training via the `mxfp8` config flag. MLX 0.32.0 has no
native fp8 dtype (`float8_e4m3fn` / `float8_e5m2` are absent), so real fp8
GEMM compute is impossible on this stack. Rather than fail visibly,
`mxfp8: true` self-implements by routing to the existing **QLoRA 8-bit
path**: the frozen base model is quantized to 8-bit (group_size=64) and a
LoRA adapter is trained on top. Honest semantics = **8-bit-base LoRA**
(memory saving), not fp8 compute.

When `mxfp8: true` is set, `validate()` forces `quantize_base=true`,
`quant_bits=8`, and `fine_tune_type="qlora"`. This honors the downstream
`fusion-trainer` `use_mxfp8=True` switch with a working training path
today; when a future MLX release adds real fp8, a native fp8 compute path
can activate behind the same flag.

**Constraint:** `mxfp8` is incompatible with `fine_tune_type="full"`
(full fine-tuning unfreezes the base, so there is no frozen base to
quantize) — the request fails visibly with a `ValueError`. Use
`lora` / `dora` / `qlora` with `mxfp8`.

```bash
# Train with mxfp8 (routes to QLoRA 8-bit: 8-bit frozen base + LoRA)
curl -X POST http://localhost:11434/admin/api/fine-tune/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "qwen3.5-9b",
    "dataset": " ~/data/my-dataset.jsonl",
    "adapter_name": "mxfp8-lora",
    "config": {
      "mxfp8": true,
      "lora_rank": 8,
      "lora_alpha": 16.0,
      "lora_layers": 16,
      "learning_rate": 1e-5,
      "batch_size": 4,
      "iters": 100,
      "max_seq_length": 2048
    }
  }'
# validate() forces: quantize_base=true, quant_bits=8, fine_tune_type="qlora"
# logs: "mxfp8=True: routing to QLoRA 8-bit path (8-bit frozen base + LoRA)"
```

### Sequence Packing (#1400)

`pack_sequences: true` packs short training samples into rows of up to
`max_seq_length` tokens instead of padding each sample to its own length.
This is the standard throughput lever for short-sample SFT corpora (chat
turns, K-12 math problems): batch assembly stops wasting compute on padding.

mlx-lm 0.31.3 has no packing, so `fusion_mlx/training/packing.py` supplies
the batch iterator and the loss, and patches the transformer blocks so the
packed mask reaches attention:

- **Block-diagonal attention mask** — a packed sample never attends to its
  neighbour. Verified on a real model: segment logits are byte-identical to
  a standalone forward pass, and changing a neighbour's content to the same
  length leaves them unchanged.
- **Per-token loss mask** — `mask_prompt` offsets are preserved per packed
  segment, so prompt tokens stay untrained.
- **No position-id reset** — MLX 0.32 rejects array RoPE offsets, and RoPE
  attention is relative, so intra-segment scores match unpacked training as
  long as the block mask holds. Absolute positions grow across a packed row,
  which only matters near `max_position_embeddings`.

```bash
curl -X POST http://localhost:11434/admin/api/fine-tune/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "qwen3.5-9b",
    "dataset": "~/data/short-samples-dir",
    "adapter_name": "packed-lora",
    "config": {
      "pack_sequences": true,
      "lora_rank": 8,
      "learning_rate": 3e-4,
      "batch_size": 2,
      "iters": 100,
      "max_seq_length": 2048,
      "mask_prompt": true
    }
  }'
```

Packing changes batch composition, so losses are not comparable with
unpacked runs. It is rejected in distributed training (world size > 1) and
fails visibly if a model's transformer blocks do not accept
`(x, mask, cache)`.

### Logprob Scoring (#363 Phase 1)

Score a completion under a prompt (teacher-forcing single forward pass).
Optionally score under a LoRA adapter via `adapter_path`.

```bash
curl -X POST http://localhost:11434/admin/api/fine-tune/logprob \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "qwen3.5-9b",
    "prompt": "The capital of France is",
    "completion": " Paris",
    "adapter_name": "my-lora"
  }'
# -> { "logprob": -1.28, "token_count": 1, "per_token": [-1.28] }
```

### GRPO Reinforcement Learning (#363 Phase 2)

Group Relative Policy Optimization: trains a LoRA policy with PPO-clipped
loss and group-normalized advantages. The reference (base) model is loaded
on demand and evicted after each step to bound memory.

```bash
curl -X POST http://localhost:11434/admin/api/fine-tune/grpo/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "qwen3.5-9b",
    "prompts": ["Solve: 2+2=", "Translate to French: hello"],
    "adapter_name": "grpo-math",
    "config": {
      "group_size": 4,
      "iters": 50,
      "batch_size": 2,
      "learning_rate": 1e-5,
      "lora_layers": 16,
      "lora_rank": 8,
      "lora_alpha": 16.0,
      "max_completion_len": 64,
      "clip_ratio": 0.2,
      "reward_endpoint": "http://localhost:8000/reward",
      "temperature": 1.0
    }
  }'

# Stream GRPO progress (SSE)
curl -N http://localhost:11434/admin/api/fine-tune/grpo/jobs/{job_id}/stream
```

#### GRPO Config

| Field | Default | Description |
|-------|---------|-------------|
| `group_size` | 4 | Completions sampled per prompt for advantage normalization |
| `iters` | 50 | Training iterations |
| `batch_size` | 2 | Prompts per iteration |
| `learning_rate` | 1e-5 | AdamW learning rate (LoRA params only) |
| `lora_layers` | 16 | Number of layers to convert to LoRA |
| `lora_rank` | 8 | LoRA rank |
| `lora_alpha` | 16.0 | LoRA alpha (HF convention; effective scale = alpha / lora_rank) |
| `lora_dropout` | 0.0 | LoRA dropout |
| `max_completion_len` | 64 | Max tokens sampled per completion |
| `clip_ratio` | 0.2 | PPO ratio clip |
| `reward_endpoint` | "" | HTTP reward server (`POST {prompt, completions} -> {rewards}`); length-based fallback if empty |
| `temperature` | 1.0 | Sampling temperature (0 = greedy) |
| `seed` | 0 | MLX RNG seed |
| `reward_timeout` | 30.0 | Reward endpoint timeout (seconds) |

### DPO / ORPO Preference Alignment (#399)

Direct Preference Optimization (DPO) and Odds Ratio Preference Optimization
(ORPO) align a LoRA policy to human preference pairs `{prompt, chosen, rejected}`.

- **DPO** trains against a frozen reference model (base, no adapter) loaded
  on demand and evicted after each step — same memory-bounded pattern as
  GRPO. Loss: `-log σ(β·((π_θ(w)−π_ref(w)) − (π_θ(l)−π_ref(l))))`.
- **ORPO** folds the reference into an odds-ratio penalty (SFT NLL on chosen
  + `λ·log σ(log p_w − log p_l)`) — **no reference model**, lower memory.

```bash
# DPO
curl -X POST http://localhost:11434/admin/api/fine-tune/dpo/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "qwen3.5-9b",
    "preference_pairs": [
      {"prompt": "What is MLX?", "chosen": "MLX is Apple's array framework.", "rejected": "idk"},
      {"prompt": "What is LoRA?", "chosen": "Low-rank adaptation.", "rejected": "a fruit"}
    ],
    "adapter_name": "dpo-pref",
    "config": {"iters": 50, "batch_size": 2, "beta": 0.1, "lora_layers": 16}
  }'

# ORPO (same shape, different endpoint)
curl -X POST http://localhost:11434/admin/api/fine-tune/orpo/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "qwen3.5-9b",
    "preference_pairs": [
      {"prompt": "What is MLX?", "chosen": "MLX is Apple's array framework.", "rejected": "idk"}
    ],
    "config": {"iters": 50, "lambda_odds": 1.0, "lora_layers": 16}
  }'

# Stream progress (SSE): dpo_step / orpo_step {iter, total_iters, loss, reward_margin, acc_chosen}
curl -N http://localhost:11434/admin/api/fine-tune/dpo/jobs/{job_id}/stream
```

#### DPO / ORPO Config

| Field | Default | Description |
|-------|---------|-------------|
| `method` | `dpo` | `dpo` (uses ref model) or `orpo` (odds-ratio, no ref); forced by endpoint |
| `iters` | 50 | Training iterations |
| `batch_size` | 2 | Preference pairs per iteration |
| `learning_rate` | 1e-5 | AdamW learning rate (LoRA params only) |
| `lora_layers` | 16 | Number of layers to convert to LoRA |
| `lora_rank` | 8 | LoRA rank |
| `lora_alpha` | 16.0 | LoRA alpha (HF convention; effective scale = alpha / lora_rank) |
| `lora_dropout` | 0.0 | LoRA dropout |
| `beta` | 0.1 | DPO temperature (ignored by ORPO) |
| `lambda_odds` | 1.0 | ORPO odds-ratio penalty weight (ignored by DPO) |
| `max_seq_length` | 1024 | Max prompt + completion tokens (truncated) |
| `seed` | 0 | MLX RNG seed |

### Key Behaviors

- **1 concurrent job** — Apple Silicon memory constraints; additional jobs queue automatically
- **Model eviction** — training evicts the target model from the inference pool; it reloads after completion
- **Adapter storage** — `~/.fusion-mlx/adapters/{model_id}/{adapter_name}/` with `adapters.safetensors` + `adapter_config.json`
- **Adapter serving** — hot-swap trained adapters into the EnginePool for inference without restart; `serve` loads, `unload` frees
- **SSE progress** — real-time metrics: train/val loss, learning rate, tok/s, peak memory, ETA
- **Job persistence** — jobs survive server restarts (stored in `~/.fusion-mlx/fine_tune_jobs.json`); stale RUNNING/QUEUED jobs auto-cancelled on reload
- **macOS App** — dedicated Fine-Tune screen with configuration form, dataset file picker, SSE live progress bar, job list, and adapter management

## Model Manager API (#302)

Non-admin API for model lifecycle management. Authenticated via scoped API keys (`model_mgr_*` prefix).

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/admin/api/model-manager/models` | List all models with load status, size, pinned flag, type |
| POST | `/admin/api/model-manager/models/{model_id}/load` | Load a model into the EnginePool |
| POST | `/admin/api/model-manager/models/{model_id}/unload` | Unload a model (fails if not loaded) |
| GET | `/admin/api/model-manager/models/{model_id}/status` | Single model status |
| GET | `/admin/api/model-manager/embedding/status` | List all embedding models with status |
| POST | `/admin/api/model-manager/embedding/{model_id}/pin` | Pin embedding model (prevent eviction) |
| POST | `/admin/api/model-manager/embedding/{model_id}/unpin` | Unpin embedding model |

### Scoped API Key

```bash
# Generate a model-manager key
curl -X POST http://localhost:11434/admin/api/keys \
  -H "Authorization: Bearer <admin-key>" \
  -d '{"role": "model_manager"}'
# Returns: {"key": "model_mgr_...", "role": "model_manager"}

# Use it to list models
curl http://localhost:11434/admin/api/model-manager/models \
  -H "Authorization: Bearer model_mgr_..."
```

### Capabilities Field

The `/v1/models` endpoint now includes a `capabilities` array derived from each model's alias profile:

```json
{
  "id": "qwen3-72b",
  "capabilities": ["dflash", "dflash2", "dspark", "spec_decode", "moe"]
}
```

Derived from: `supports_dflash` (→`dflash`), `supports_dflash2` (→`dflash2`), `supports_dspark`, `supports_spec_decode`, `tool_call_parser`, `reasoning_parser`, `supports_mllm` (→`vision`), `is_audio` (→`audio`), `is_moe` (→`moe`), `is_hybrid` (→`hybrid`).

The CLI `models` command also displays a unified `Capabilities` column instead of the previous 4 separate columns.

## Security

fusion-mlx is the link endpoint in a 3-tier chain: App -> Gateway -> MLX. By default it binds to `127.0.0.1` (loopback only), so it is not exposed on the LAN. The controls below harden access when it must listen on a wider interface or sit behind a gateway (#342-#346).

### Environment variables

| Variable | Default | Effect |
|----------|---------|--------|
| `server.host` (config) / `--host` | `127.0.0.1` | Bind address. `0.0.0.0` exposes the server on all interfaces - only do this behind a gateway. |
| `FUSION_ROUTE_ENFORCE` | `false` (standalone) | When `true`, requests missing the `X-Fusion-Route` header are rejected with `403`. Explicit opt-in to force enforce on a standalone deploy (e.g. testing the reject path). Gateway deployments (where `FUSION_ROUTE_TOKEN` or `FUSION_TENANT_ISOLATION` is set) enforce automatically — this flag is redundant there. |
| `FUSION_ROUTE_WARN_ONLY` | `true` (standalone) | #1000. When `true`, a missing `X-Fusion-Route` is logged at WARN and allowed (warn-only). Standalone deployments (no gateway contract configured) default to warn-only so direct OpenAI-compatible clients work out of the box; set `false` only behind a gateway that injects the header. Explicit `true` always wins (opt-out) even when gateway signals are configured. |
| `FUSION_ALLOW_ANONYMOUS` | `false` | Dev override. When `true`, requests without an API key are allowed. Does **not** bypass a configured `api_key` - a matching key is still required when one is set. |
| `FUSION_TRUSTED_PROXIES` | _(unset)_ | #801. Comma-separated CIDR list (e.g. `10.0.0.0/8,172.16.0.0/12`) identifying trusted reverse-proxy hops. When set, the rate limiter walks `X-Forwarded-For` right-to-left and takes the first hop **not** in a trusted CIDR as the real client IP for its bucket, so co-located clients behind a proxy are not collapsed into one `/24` bucket (one abuser no longer starves them all). When unset, `X-Forwarded-For` is ignored — do not trust client-supplied headers by default. |
| `FUSION_REVEAL_MODEL_LIST` | `false` | #801. When `true`, `ModelNotFoundError` responses echo the full exception (which may list available models) to the caller. Default `false` returns a generic `Model '<id>' not found` to unauthenticated callers so the model inventory is not leaked; the full exception is always logged server-side. Set `true` for local dev/debug only. |
| `FUSION_ROUTE_TOKEN` | _(unset)_ | #352. Optional shared secret for cross-host gateway→MLX auth. When set, `X-Fusion-Route`'s value must equal this token (constant-time compare); missing/mismatched → `403 invalid_route_token`. When unset, `X-Fusion-Route` keeps its provenance-only presence check (#343). The token is enforced even under `FUSION_ROUTE_WARN_ONLY=true` (stricter wins). |
| `FUSION_TENANT_ISOLATION` | `false` | #756. Multi-tenant mode for deployments behind fusion-gateway. When `true`, `FUSION_ROUTE_TOKEN` is **mandatory** — the server refuses to boot without it (#1354 audit H7: the `gateway-decision` constant is public, so a token-less deployment has a client-forgeable tenant header). With the token set, `X-Fusion-Route` must equal the shared secret (`403 invalid_route_token`) and `X-Fusion-Tenant` must be present and non-empty (`403 missing_tenant`). Per-tenant state (sessions, stats, context caps) is scoped by composing the tenant into the per-caller principal. Default OFF: single-tenant dev is unaffected. |
| `FUSION_MLX_ALLOWED_READ_DIRS` | _(unset)_ | #633. Colon-separated list of extra directories appended to the path-traversal read allow-list (`~/.fusion-mlx/models`, `~/.fusion-mlx/cache`, `/tmp`, `/var/tmp`). Lets scene-continuity condition images (i2va first-frame, l2va last-frame) from custom output dirs (e.g. fusion-comfyui) pass `is_safe_local_path` without writing to `/tmp`. |
| `FUSION_INSTANCE_ID` | _(unset → `<hostname>:<pid>`)_ | #754. Stable instance identity so a gateway/CLI doing health-driven failover can distinguish replicas. Operator-set (e.g. `mlx-node-1`); when unset a stable `<hostname>:<pid>` fallback is derived once per process. Surfaced on `/health`, `/healthz`, and the `/v1/drain` responses. |
| `FUSION_SESSION_STATE_DIR` | _(unset → in-memory only)_ | #754. Directory for `SessionTracker` JSON snapshot persistence. When set, per-session token-usage stats are periodically snapshotted to `<dir>/sessions.json` (atomic tmp-write + `os.replace`) and rehydrated on startup so a failover/restart does not lose cumulative context. Off by default: single-process dev keeps the original in-memory-only behavior. |
| `FUSION_CODE_SANDBOX` | `false` | #743. Opt-in gate for the code-sandbox reward endpoint (`POST /admin/api/fine-tune/reward/code`). When `on`/`1`/`true`, model-generated code + dataset tests are executed under a macOS `sandbox-exec` deny-by-default profile to score GRPO completions by unittest pass rate. When unset (default), untrusted code execution is OFF and the endpoint returns `503` fail-visible. Mirrors the trainer-side `FUSION_CODE_SANDBOX_TRUSTED` posture — never on by default. |
| `FUSION_CLOUD_MODEL` | _(unset)_ | #811. Cloud-fallback model id passed to `CloudRouter` when `--cloud-router` is enabled but `--cloud-model` is not supplied on the CLI. Required at construction; if neither the CLI flag nor this env var is set, the server fails visibly with guidance instead of crashing on a `TypeError`. |
| `FUSION_VIDEO_GEN_TIMEOUT` | `7200` (2h) | #811. Per-request deadline (seconds) for a single video generation. A generation that exceeds it is treated as a hung pipeline: the worker thread cannot be cancelled from Python, so the video executor is **poisoned** — later video requests fast-fail with a "restart required" error and a fresh worker is spawned (it reloads model weights on its own thread-local stream). Raise it for very long jobs (SkyReels-V3 R2V 14B 720p 30-step ≈ 1h); lower it to catch hangs sooner at the cost of killing legitimately long jobs. |
| `FUSION_FORCE_INLINE_PREFILL` | `false` | #811. Escape hatch that forces the scheduler to run prefill inline (single forward) instead of chunked prefill. Chunked prefill normally auto-falls back to inline on failure (#811 R-21); set this to `1`/`true` to skip chunked prefill entirely — useful for a model/shape whose chunked path is known-broken or for isolating a prefill OOM to the chunking logic. Off by default; chunked prefill is the production path. |

### Server-side HA — drain, instance identity, health richness (#754)

For deployments running multiple fusion-mlx replicas behind a gateway (or a CLI doing health-driven failover), four bounded primitives let the server participate in graceful failover without a shared coordination store — each instance runs independently.

- **Drain for graceful failover.** `POST /v1/drain` (admin-gated, `verify_api_key_or_x_api_key`) flips a runtime `draining` flag. While draining, `/healthz` and `/health/ready` return `503` so a gateway routes new requests away, but in-flight work is **not** aborted — models stay loaded so queued requests finish. `DELETE /v1/drain` clears the flag and restores serving. Both are idempotent. The routes do not unload models; use them to take an instance out of rotation cleanly before maintenance, then bring it back.
- **Unified readiness.** `/healthz`, `/health`, `/health/ready`, and `/readyz` use the same pool-backed health snapshot. Missing pools, preloading, draining, dead engines, and failed pool discovery make readiness fail closed; degraded engines remain visible in `/health`. `/livez` reports process liveness only and never implies model readiness.
- **Instance identity.** Every `/health`, `/healthz`, and drain response carries `instance_id` (and `version`) so a gateway can tell replicas apart and route around a draining one. Set `FUSION_INSTANCE_ID` to an operator-chosen name; unset it for the auto-derived `<hostname>:<pid>` fallback.
- **Rich `/health`.** `/health` now returns `version`, `instance_id`, `draining` (bool), and a single `status` field that is `"healthy"`, `"preloading"`, or `"draining"` — one field for a gateway's routing rules to branch on, with `ready` false during preload or drain.
- **Persistent session state.** Set `FUSION_SESSION_STATE_DIR` to a directory and the in-memory per-session token tracker snapshots to `sessions.json` (debounced ~5 s, atomic replace) and rehydrates on restart, so a failover does not lose cumulative per-session usage context. Off by default.

**Run mode:** multi-instance coordination is *each instance independent* — there is no leader election or shared request queue. The real HA primitive here is the drain flag (graceful failover) + persistent session state (context survival) + health richness (gateway routing). Client-side failover (retry the next replica on a 503/connection error) is handled by fusion-cli (#48); gateway routing rules live in fusion-gateway.

### Multi-instance load balancing — single host, N ports (#811)

For the case of **N fusion-mlx instances on one host, different ports** (the topology fusion-autotest and local dev need) — where spinning up a separate fusion-gateway is overkill — an OPT-IN config-driven load balancer activates the in-process cluster self-heal layer. It is **off by default**; a single instance behaves exactly as before.

- **Enable.** In `~/.fusion-mlx/settings.json` (or the config you pass `serve`):

  ```json
  {
    "cluster_lb_enabled": true,
    "cluster_peers": ["127.0.0.1:11435", "http://127.0.0.1:11436"],
    "cluster_lb_health_interval": 5.0,
    "cluster_lb_health_max_missed": 3
  }
  ```

  `cluster_peers` accepts bare `host:port` strings or full URLs; path/query components are stripped (peers are base endpoints). On startup the server parses each into a `ClusterNode`, registers it in the process-local `NodeRegistry`, and starts an HTTP `/health` heartbeat monitor.
- **Health.** Every `cluster_lb_health_interval` seconds the monitor GETs `{peer}/health`. A peer that misses `cluster_lb_health_max_missed` consecutive beats is marked DEAD and evicted from the routing set; a later successful beat revives it. This fixes the audit finding that the cluster monitor existed but was never wired, so peers stayed "ALIVE forever."
- **Routing.** The least-loaded balancer picks the alive peer with the lowest `load_score` (`active_requests * 1000 + (100 - available_percent)`); ties break round-robin. The `FailoverRouter` drives an httpx relay to the chosen peer: **non-streaming** requests retry on the next healthy peer on a `NodeUnavailableError`; **streaming** requests do **not** retry (a partial stream already left the server — retrying would duplicate output; the break surfaces as `PartialStreamError`).
- **Scope.** This layer serves the single-host multi-port case only. For multi-host / cross-cluster topologies the gateway (fusion-gateway) remains the authoritative router — see the `cluster/registry.py` module docstring. Node-to-node prompt traffic is plaintext HTTP; deploy behind a TLS-terminating gateway (or set `FUSION_CLUSTER_TLS_ACK=1` to acknowledge the risk) if the subnet is shared.

### Code-sandbox reward endpoint (#743)

For GRPO fine-tuning on coding tasks, the reward signal must come from **running** the model's generated code against a dataset test suite — but executing untrusted model output on the operator's machine is unsafe. This endpoint centralizes the isolation in fusion-mlx so the trainer stays a pure HTTP delegation layer.

`POST /admin/api/fine-tune/reward/code` (admin-gated, `require_admin`) accepts:

```json
{
  "code": "def add(a, b):\n    return a + b\n",
  "tests": "import unittest\n\nclass TestSolution(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(1, 2), 3)\n",
  "timeout": 30
}
```

and returns the pass-rate reward plus diagnostic capture:

```json
{
  "reward": 1.0,
  "passed": 1,
  "total": 1,
  "timed_out": false,
  "stdout": "...",
  "stderr": "...",
  "error": ""
}
```

- **Isolation.** The combined `{code}\n{tests}` module is run under `python -m unittest -v solution` inside a macOS `sandbox-exec` deny-by-default profile: network denied (no exfil/C2), home tree read-only (no `~/.ssh`, no dotfile tampering), only the per-run work dir writable, and **process-fork denied** so a poisoned completion (`import os; os.system(...)`, `subprocess.run`, `os.fork`) cannot spawn a sibling process. The interpreter itself runs; further forks are refused.
- **Reward.** `reward = passed / total` parsed from the unittest verbose output. `Ran N tests` gives the total; `... ok` markers give the passed count (not confused by the word "FAIL" in an assertion body). A collection error (no summary line) yields `total=0` → `reward=0.0`.
- **Timeout.** `timeout` (seconds, default `30`, must be positive) is the only wall-clock backstop against infinite loops — `unittest` itself has no time cap. A timeout returns `timed_out: true`, `reward: 0.0`, `error: "timed out after Ns"`.
- **Fail-visible gate.** The endpoint is OFF by default. Set `FUSION_CODE_SANDBOX=on` to enable; unset it returns `503` (not a silent `200 reward 0.0`, which would read as "code ran, scored 0"). On a non-macOS host or a macOS host without `sandbox-exec`, the runner refuses to execute unsandboxed and returns a `503` with a `sandbox-exec not found` message. Missing/invalid body → `400`; runner exception → `500`.
- **Why here, not the trainer.** Keeping the isolation primitive in fusion-mlx means one hardened surface for all training clients (the trainer, the CLI, future tooling) instead of N per-trainer sandboxes drifting apart. The trainer sends `{code, tests}` over HTTP and gets a reward number back — it never touches untrusted code directly.

**Run mode:** single-process, one sandboxed python child per request (process-fork is denied, so the child cannot fan out). No persistent sandbox pool; each request gets a fresh temp work dir that is removed after the run. macOS-only — the deny-by-default profile is `sandbox-exec` (no Linux/containerd equivalent is shipped).

### CORS (#641 / #675)

CORS is opt-in via environment variables. With no `FUSION_MLX_CORS_*` env set, the server mounts a wildcard `*` origin policy (friendly single-machine default: a local browser frontend can call the API with no extra config) with credentials disabled and `POST,GET,OPTIONS` methods. Lock down for multi-tenant / browser-facing deployments with the variables below.

| Variable | Default | Effect |
|----------|---------|--------|
| `FUSION_MLX_CORS_ALLOW_ORIGINS` | _(unset → `*`)_ | CSV origin allowlist, e.g. `https://chat.openai.com,https://claude.ai`. A whitespace-only value (e.g. `" , ,, "`) is treated as an operator templating bug and **fails closed**: no CORS middleware is mounted and preflight returns `405` (with a WARNING log). Explicit `*` is a valid single-machine choice. |
| `FUSION_MLX_CORS_ALLOW_METHODS` | `POST,GET,OPTIONS` | CSV method allowlist for preflight. `*` expands to all methods. A whitespace-only value warns and falls back to the default (rather than silently broadening). |
| `FUSION_MLX_CORS_ALLOW_HEADERS` | env-path: `content-type,authorization,x-rapid-mlx-internal`; CLI-path: `*` | CSV request-header allowlist. On the **env-driven** origins path the default is narrowed (F-091); on the legacy `--cors-origins` CLI path the default stays wide-open `*` for back-compat. A whitespace-only value warns and falls back to the path-appropriate default. Allowlist custom headers (`OpenAI-Organization`, `X-Requested-With`, …) here. |
| `FUSION_MLX_CORS_MAX_AGE` | `3600` | Preflight result cache lifetime in seconds. A non-integer or negative value warns and falls back to `3600`. Replaces Starlette's silent 600 s default. |
| `FUSION_MLX_CORS_ALLOW_CREDENTIALS` | `false` | Opt-in credentials. `true`/`1`/`yes`/`on` enables `Access-Control-Allow-Credentials: true` so cookie / `Authorization`-bearing fetches succeed. Wildcard `*` origins force `false` per the fetch spec. |

**#675 migration notes (reverses #641 behavior):**

- **Credentials are now opt-in (default `false`).** `#641` auto-enabled credentials on any explicit origin (`allow_credentials=bool(origins)`). If you relied on cookies with an explicit origin allowlist, set `FUSION_MLX_CORS_ALLOW_CREDENTIALS=true`.
- **Env-path headers are narrowed.** If you serve origins via `FUSION_MLX_CORS_ALLOW_ORIGINS` and your browser client sends custom headers, allowlist them with `FUSION_MLX_CORS_ALLOW_HEADERS`. The `--cors-origins` CLI flag path is unchanged (still `*`).

### Loopback-only iron law (#1492)

fusion-mlx binds loopback **forever**. The engine has no standalone auth boundary by design — it listens on `127.0.0.1` only, and all external / LAN access must go through [fusion-gateway](docs/gateway-sole-entry.md) (`:11432`), which owns authentication, metering, and routing. A non-loopback `--host` (e.g. `0.0.0.0`) is refused at startup with an error pointing at the gateway path; the admin settings API rejects it too.

### API key precedence (#632 / #636)

The effective API key is resolved once at startup with a fixed priority, and synced to every read path (the `verify_api_key` middleware, the admin auth, and the config singleton) so they agree:

**CLI `--api-key`  >  `settings.json` `auth.api_key`**

- `--api-key <X>` on the command line wins.
- `settings.json` `auth.api_key` is the fallback for bare `serve` launches.
- If none are set, anonymous access is governed by `FUSION_ALLOW_ANONYMOUS` (rejected by default).

This applies to **every serve path**: single-model (`serve <model>`), audio (`serve kokoro`), and `serve --model-dir <dir>` / `serve --base-path <dir>`. #636 fixed the `--model-dir` / `--base-path` path, which previously dropped `--api-key` and fell back to `settings.json`, so `/v1/*` rejected the CLI key with `401 Invalid API key` while enforcing the `settings.json` key.

`start.sh` resolves the key from `settings.json` and passes it as `--api-key`.

### Strict auth mode (#1381)

`--strict-auth` (or `FUSION_MLX_STRICT_AUTH=1`, or `settings.json` `auth.strict`) refuses to start unless an API key is configured, and rejects `FUSION_ALLOW_ANONYMOUS`. Use it when `:11434` is a gateway-internal backend and must never serve anonymous requests. Every route's key coverage is audited at startup and pinned by `tests/unit/test_auth_strict_1381.py`; see [docs/gateway-sole-entry.md](docs/gateway-sole-entry.md).

### Keychain API-key storage (#770)

By default the API key is stored in `~/.fusion-mlx/settings.json` (mode `0o600`). For macOS deployments that prefer the Keychain over plaintext on disk, set `FUSION_KEYCHAIN=on`:

- The key is read from / written to the macOS Keychain (service `fusion-mlx.api-key`, account `fusion-mlx`) via the shipped `security` CLI — no extra dependency.
- Read priority becomes **CLI `--api-key` > Keychain > `settings.json` `auth.api_key`**.
- On startup, if a plaintext `api_key` exists in `settings.json` but the Keychain is empty, it is migrated into the Keychain and the plaintext field is cleared from disk.
- Admin settings writes route to the Keychain and leave the on-disk `api_key` field empty.
- On non-macOS, or if the `security` CLI is absent, every call fails visibly (logged) and the plaintext `settings.json` path is used unchanged. Default off.

### Rate limiting (#635)

`--rate-limit N` caps requests per minute per client (default `0` = disabled). `--rate-limit 0` explicitly disables the limiter; a positive value enables it. #635 fixed `--rate-limit 0` leaving the limiter active at its 60 rpm default on the `serve <model>` and `serve --model-dir` paths.

### Metrics

The `/metrics` endpoint exposes Prometheus-format series (requires `verify_management_access` — see Access policy below). Rendering runs off the event loop with a timeout and one active renderer; concurrent or timed-out scrapes return 503 rather than stacking workers or stalling unrelated requests. Observability readers prefer maintained pool/cache snapshots, while administrative statistics retain full maintenance and coherent locking. Request counters:

- **`fusion_mlx_requests_total`** — total processed requests.
- **`fusion_mlx_requests_cancelled_total`** — client-disconnected requests, ticked from the live streaming `CancelledError` handler and the `/v1/responses` non-stream disconnect-wait (#645).
- **`fusion_mlx_prompt_tokens_total`** / **`fusion_mlx_completion_tokens_total`** — token throughput.

### Access policy

- **Route guard (#343/#1000):** routed requests should carry `X-Fusion-Route: gateway` so the server knows they came through the gateway. Exempt paths: `/`, `/health`, `/healthz`, `/readyz`, `/livez`, `/openapi.json`, `/docs`, `/redoc`, `/favicon.ico`, and `OPTIONS` preflight. **Standalone deployments (no gateway contract) default to warn-only** (#1000): a missing `X-Fusion-Route` is logged at WARN and allowed, so direct OpenAI-compatible clients work out of the box. Enforce (403 on missing header) activates automatically when a gateway contract is configured (`FUSION_ROUTE_TOKEN` / `FUSION_TENANT_ISOLATION`), or via explicit `FUSION_ROUTE_ENFORCE=true`. The header is routing provenance only - it does **not** authenticate a caller (any client can set it). For cross-host deployments where the gateway is on a different machine, set `FUSION_ROUTE_TOKEN` (#352) to upgrade `X-Fusion-Route` from spoofable provenance to a shared-secret credential: its value must equal the token, else `403 invalid_route_token`.
- **Management endpoints (#344):** `/metrics` and `/v1/status` require `verify_management_access` - a valid API key or `FUSION_ALLOW_ANONYMOUS=true`. Since v0.7.0 (#350) loopback no longer exempts management endpoints: a same-host client (including a co-located gateway) must forward a valid API key, or set the dev override. `X-Fusion-Route` is not accepted as authentication.
- **Model lifecycle (#345):** `/v1/models/load` and `/v1/models/unload` require `X-Fusion-Source: model-hub` (or a loopback client); otherwise `403`. **#631:** the gui_compat router registers these paths first and shadows the engine-pool handler; its `unload` falls back to the engine pool (`_unload_pool_model`) when the model is loaded in the pool but not tracked in the gui database, so a loaded model is actually unloaded (no memory leak). **#1351:** an unload reports the pool's actual verdict — `200 {"status":"unloaded"}` only when the engine was detached (plus `freed_bytes` when measurable), `409` when the engine is still leased and the unload was deferred, and `404` when the model is not loaded. Bare repo names (`Qwen3.5-9B-4bit`), slash ids (`org/repo`) and flattened cache keys (`org--repo`) all resolve through the same registry lookup as load, so aliases can no longer unload a different (or empty) entry.
- **Anonymous access (#346):** rejected by default. Allow only for local dev via `FUSION_ALLOW_ANONYMOUS=true`. Since v0.7.0 (#350) loopback clients are no longer exempt - a same-host client (including a co-located gateway) must present a valid API key. A gateway must forward a valid API key; `X-Fusion-Route` alone does not authenticate.
- **Multi-tenant isolation (#756):** opt in with `FUSION_TENANT_ISOLATION=true` for deployments where fusion-gateway serves multiple tenants off one MLX backend. The gateway derives an authoritative tenant from the `api_key` → team binding and stamps it on every upstream request. The backend enforces the matching half:
    - **Shared secret required.** Isolation refuses to boot unless `FUSION_ROUTE_TOKEN` is set (#1354 audit H7). Without it the only origin marker is the public `gateway-decision` constant, which any direct-port caller can send — that authenticates nothing, so the tenant boundary would be client-forgeable.
    - **Origin gate.** `X-Fusion-Route`'s **value** must equal `FUSION_ROUTE_TOKEN` (constant-time compare). Any other value → `403 invalid_route_token`. This blocks a direct-port caller from injecting an arbitrary route header to bypass the gateway's tenant binding.
    - **Tenant stamp.** `X-Fusion-Tenant` must be present and non-empty, else `403 missing_tenant`. A valid route without a tenant means a bypassed/misconfigured gateway and must not reach handlers (no tenant = unscoped state access).
    - **Per-tenant state.** Session stats and context caps (`/v1/sessions/*`, `/v1/context/budget`) are scoped by composing the tenant into the per-caller principal (`t:<tenant>:<bucket>`), so two tenants that share a bearer-key shape cannot read or mutate each other's sessions — a foreign-tenant lookup returns `404`, preserving the existing IDOR non-disclosure guarantee cross-tenant.
    - **`X-Space-Id` is non-authoritative.** It is a client-supplied passthrough the gateway may forward, but it is deliberately ignored for tenant derivation. A spoofed `X-Space-Id` must not cross tenant boundaries.
    - Default OFF: single-tenant and standalone dev deployments keep the legacy behavior. Tenant→model ACL (restricting which models a tenant may load) is out of scope here and tracked as a follow-up; the current isolation covers per-tenant **state** + origin/tenant stamping only.

```bash
# Multi-tenant deployment behind fusion-gateway
FUSION_TENANT_ISOLATION=true FUSION_ROUTE_TOKEN=<shared-secret> \
    fusion-mlx serve --model-dir ~/.fusion-mlx/models
# Gateway stamps on every upstream request:
#   X-Fusion-Route: <shared-secret>
#   X-Fusion-Tenant: <team-from-api-key-binding>
```

```bash
# Bind loopback only (default)
fusion-mlx serve --model qwen3.5-4b-4bit --host 127.0.0.1 --port 11434

# Standalone local server (no gateway): warn-only is the default (#1000)
# — direct OpenAI clients work without any extra config.
fusion-mlx serve --model qwen3.5-4b-4bit

# Behind a gateway (#352): set a shared-secret token (or FUSION_TENANT_
# #ISOLATION=true) to activate enforce — the gateway must then send
# X-Fusion-Route: <same-token> on every upstream request.
FUSION_ROUTE_TOKEN=$(cat /etc/fusion/gateway.token) fusion-mlx serve --model qwen3.5-4b-4bit
```

### Unix Domain Socket (UDS) listen mode (#351)

For gateway deployments, UDS provides **transport-layer physical isolation** on top of the auth chain (#349/#350): MLX listens on a Unix socket instead of a TCP port, so only a process with filesystem access to the socket file can connect. A same-host process without access to the socket path cannot reach MLX at all.

- Trigger: `--host unix:/path/to.sock` (the `unix:` prefix selects UDS mode).
- The socket is created with owner-only `0600` permissions *before* it accepts connections (no race window where it is world-connectable).
- No TCP port is opened in UDS mode; `--port` is ignored.
- Backward compatible: `--host 127.0.0.1` (the default) keeps TCP loopback behavior unchanged.
- The gateway connects over the socket, e.g. `curl --unix-socket /path/to.sock http://localhost/health`.
- `fusion-mlx ps` shows the socket path in the `ADDR` column so UDS servers are discoverable for stop/status.

```bash
# UDS listen mode - only filesystem access to the socket can reach MLX
fusion-mlx serve --model qwen3.5-4b-4bit --host unix:/run/fusion-mlx.sock

# Gateway-side health check over the socket
curl --unix-socket /run/fusion-mlx.sock http://localhost/health

# Via start.sh (sets --host, drops --port, health-checks over the socket)
FUSION_HOST=unix:/run/fusion-mlx.sock ./start.sh start
```

> UDS is orthogonal to the #349/#350 auth chain: even over the socket, a valid API key is still required when one is configured. UDS removes the *transport* reachability; auth removes *request* authorization. Use both for defense in depth.

### Web module bridge (:11471, #1432)

The web module bridge serves the union-web shell module (search/notifications endpoints plus the gateway registration/heartbeat loop) on `127.0.0.1:11471`. `start.sh start` only launches the inference engine — with the bridge down, the Fusion Shell sidebar shows the module as *offline* even though the engine is healthy.

```bash
./start.sh web start     # manual bring-up (requires web/dist built: cd web && bun install && bun run build)
./start.sh web status
./start.sh web stop
FUSION_MLX_WEB_AUTOSTART=1 ./start.sh start   # opt-in: bring the bridge up with the engine
```

`FUSION_MLX_WEB_AUTOSTART=1` is gated on `web/dist/index.html` existing; a failed bridge bring-up never fails the engine start. `./start.sh status` reports the bridge state either way.

### Supply-chain verification (#804)

Published wheels carry **PEP 740 build provenance attestations** signed with keyless Sigstore (OIDC-backed, no long-lived signing key). The `publish` GitHub Actions workflow (`attest: true` on `pypa/gh-action-pypi-publish`) signs every distribution at publish time and attaches the attestation to the PyPI release. A downstream user can verify a wheel was built from a specific commit on this repo, not tampered in transit.

```bash
# 1. Verify the PEP 740 attestation against the repo's identity
pip install pip-audit
pip-audit --require-hashes -r <(pip index versions fusion-mlx)

# 2. Verify a downloaded wheel's Sigstore attestation directly
pip install sigstore
sigstore verify python fusion_mlx-<version>-py3-none-any.whl \
  --certificate-identity https://github.com/dahai80/fusion-mlx/.github/workflows/publish.yml@refs/tags/v* \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

- **What is signed.** Each `.whl` and `.tar.gz` uploaded to PyPI gets a PEP 740 attestation (in-toto statement) binding the artifact's SHA256 to the workflow run (repo, ref, commit) that built it.
- **What is NOT signed.** The Homebrew tap distributes a formula referencing a PyPI wheel URL + SHA256 — it inherits PyPI's provenance rather than carrying its own signature. The `update-homebrew` job stamps the SHA256 into the formula; `brew install` verifies that SHA on fetch.
- **Verification status.** The `attest: true` flag is wired into `publish.yml`. Full end-to-end verification requires a real tagged release run through CI (which mints the keyless signature); until the next release ships, the attestation path is staged but not yet exercised on a published artifact. The homebrew tap path remains SHA256-only.

## Performance

Benchmarks on Apple M5 Max (128 GB RAM, 40 GPU cores), MLX 0.32.0.dev - 2026-07-04.
Single-stream decode, Qwen3.6-27B-mxfp8 (100 tokens, 5 warmup steps):

| Engine | TG mean (tok/s) | median | std | CV | step (ms) |
|---|---|---|---|---|---|
| fusion-mlx | 18.46 | 18.52 | 0.18 | 1.0% | 54.17 |
| fusion-mlx | 18.49 | 18.53 | 0.18 | 1.0% | 54.09 |

Ratio 0.998 - full parity. Speculative decoding is auto-gated off for GatedDeltaNet hybrid models to preserve coherence.

Prefill throughput (tok/s):

| Prompt tokens | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| tok/s | 421 | 657 | 733 | 669 | 692 | 722 |

Batched decode, fusion-mlx (aggregate / per-request tok/s):

| Batch size | 1 | 2 | 4 |
|---|---|---|---|
| Aggregate TG | 18.09 | 17.75 | 16.61 |
| Per-request TG | 18.09 | 8.87 | 4.15 |

> Earlier README figures (TG 29.8 tok/s, concurrent 36.0 tok/s) were measured with speculative decoding enabled, which corrupted output on this hybrid recurrent model. The numbers above are coherent (spec decode auto-gated off) and reflect real usable throughput. M5 Max coherent ceiling for 27B mxfp8 is ~18.5 tok/s.

Submit your own benchmarks at [bench.dpdns.org](https://bench.dpdns.org/).

### Paged KV Cache

A paged KV cache backend (`fusion_mlx/custom_kernels/`) that stores KV blocks
in a flat physical pool and addresses them through a per-request `block_table`,
eliminating the per-step `mx.concatenate` of the default `KVCache`. Three
independent opt-in phases, all default **OFF**:

- **Phase 1 — `FUSION_PAGED_KV=on`**: paged KV cache backend. Decode reads K/V
  from the flat pool via `block_table` indirection. Bit-exact vs upstream
  `KVCache` for greedy decode (fp16 tol).
- **Phase 2 — `FUSION_PAGED_FUSED_KERNEL=on`**: fused decode-attention Metal
  kernel (llama-family: llama / qwen2 / qwen3). Reads K/V directly from the
  physical block pool through `block_table` indirection inside the kernel, so
  the per-step concat is eliminated entirely on the decode path. Prefill keeps
  the concat path. Default off until the tiled kernel lands (see Limitations).
  Perf report: `~/fusion/audit/paged-kv-phase2-perf-report.md`.
- **Phase 3 — `FUSION_PAGED_POOL=on` + `FUSION_PAGED_POOL_NUM_BLOCKS=<cap>`**:
  shared `FusionPagedKVPool` for continuous batching. One physical pool, shared
  free-list, per-request `block_table`. Bounds memory by the cap; when the pool
  is exhausted a new request is rejected with `503` (no head-of-line blocking).
  Sequential-per-request submission through the shared pool is validated
  bit-exact with no cross-contamination. Perf report:
  `~/fusion/audit/paged-kv-phase3-concurrency-perf-report.md`.

| Variable | Default | Effect |
|----------|---------|--------|
| `FUSION_PAGED_KV` | `off` | Phase 1 paged KV cache backend. |
| `FUSION_PAGED_FUSED_KERNEL` | `off` | Phase 2 fused decode-attention Metal kernel (llama-family). |
| `FUSION_PAGED_POOL` | `off` | Phase 3 shared `FusionPagedKVPool` for continuous batching. |
| `FUSION_PAGED_POOL_NUM_BLOCKS` | `256` | Pool cap (block count) for `FUSION_PAGED_POOL`. |

Limitations:

- The Phase 2 fused kernel allowlist covers llama-family attention (llama /
  qwen2 / qwen3). Gemma / Mistral sliding-window attention is not yet supported
  — non-llama-family follow-up issue tracked.
- The Phase 2 naive scalar kernel is slower than the concat path; a
  Steel-style tiled/threadgroup-optimized kernel is required before the fused
  path can be enabled by default. Follow-up issue tracked.
- The Phase 3 shared pool rejects with `503` when the cap is exhausted; LRU
  eviction (freeing the least-recently-used request's blocks) is deferred.
  Follow-up issue tracked.
- True simultaneous batched decode (B>1) through `BatchedEngine` is not yet
  wired end-to-end: `FusionPagedRequestCache.merge` (B=N stack) is unit-tested
  but the `model_settings` -> `FusionConfig.from_model_settings` plumbing for
  `fusion_paged_pool="on"` is not hooked into the engine. Sequential-per-request
  submission is the validated path. Follow-up issue tracked.

### Video Generation (SkyReels-V3)

Pure-MLX port of SkyReels-V3 (R2V / V2V / A2V), running end-to-end on real weights
(full 40-layer DiT forward, no stubs). Benchmarks on Apple M5 Max (128 GB, 40 GPU
cores), MLX 0.32.0, 2026-07-18, bfloat16, 5 frames 256P latent:

| Branch | Model | Weight size | Load (s) | DiT fwd (s/step) | Metal peak (GB) | FPS/step | Status |
|---|---|---|---|---|---|---|---|
| R2V | Reference-to-Video 14B | 28.6 GB (`transformer/`) | 6.84 | **0.092** | 75.3 | **54.3** | ✅ runs |
| V2V | Video Extension 14B | 75 GB (14+6+1 shards) | 3.11 | **0.329** | 82.7 | **15.2** | ✅ runs (mx.compile fusion 3.3×) |
| A2V | Talking Avatar 19B | 123 GB (18+6+1+1+1 shards) | 3.16 | **0.328** | 24.8 | **3.0** | ✅ runs (audio_cross_attn+norm_x rebuild + kv_linear transpose + mx.compile, 18× speedup) |

The PyTorch -> MLX conversion products (`convert_skyreels_v3.py`) total 24 GB
(R2V-14B), 75 GB (V2V-14B), 123 GB (A2V-19B) across sharded DiT/T5/VAE/CLIP/audio
safetensors.

**Performance knobs:**

```bash
# Reduce sampling steps (default 30; 720p 30->20 ≈ -33% wall-clock, UniPC order-2 stays stable)
FUSION_SKYREELS_STEPS=20 fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX
# DiT weight quantization at load: w8a16 / w4 / nf4 (default off = full bf16)
FUSION_SKYREELS_QUANT=w8a16 fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX
# Dynamic CFG: early steps run cond+uncond (b=2), late steps cond-only (b=1, ~half compute)
FUSION_SKYREELS_DYNAMIC_CFG=1 FUSION_SKYREELS_CFG_KEEP_RATIO=0.6 fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX
# Toggle warmup precompile (default on)
FUSION_SKYREELS_WARMUP=0 fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX
```

> **xfuser + mx.compile are fundamentally incompatible** (T1-3): `mx.compile` bakes
> the pre-attach `_fast_attn=None` into the trace, so xfuser is a runtime no-op
> (`fa_calls=0`); attaching after compile forces per-step recompile that cancels
> the compile win. Do not attempt to make xfuser effective under `mx.compile`. Use
> `FUSION_SKYREELS_STEPS` to cut wall-clock instead.

> Full bug-fix history (#139 weight loading, #144 R2V reshape, #148 video timeout,
> #149 progress logs, #154 Tier-1 tuning) and the T5/VAE end-to-end fix details
> are documented in [README_CN.md](README_CN.md).

### Video Backend Registry

The video generation API auto-detects the backend from the model name and routes
to the correct pure-MLX implementation. Supported backends:

| Backend | Key | Models | I2V | Status |
|---|---|---|---|---|
| LTX-2 | `ltx2` | LTX-2, LTX-2.3 | ✅ | ✅ shipped |
| Wan2 | `wan2` | Wan2.1, Wan2.2 (TI2V), VACE-14B | ✅ | ✅ shipped |
| SkyReels-V3 | `skyreels` | R2V/V2V/A2V 14B-19B | ✅ (R2V) | ✅ shipped |
| Legacy LTX-Video | `ltx_video_legacy` | LTX-Video 0.9.x | ✅ | ✅ shipped |
| SVD | `svd` | Stable Video Diffusion XT | ✅ | ✅ #212 |
| Cosmos | `cosmos` | 7B T2V + Predict2 2B I2V | ✅ (Predict2) | ✅ #213 |
| HunyuanVideo | `hunyuanvideo` | HunyuanVideo | ✅ | ✅ #214 |
| MiniMax-H3 | `minimax_h3` | H3 33B (FL2VA/Ref2VA) | — | ✅ #588 native audio |
| CogVideo | `cogvideo` | CogVideoX | ✅ | ✅ pure-MLX port |

Aliases: `svd-xt`, `stable-video-diffusion`, `cosmos-1.0`, `predict2`,
`video2world`, `hunyuan-video`, `hunyuan_video`, `cogvideox`, `ltx-video`, `wan`.

> **Fail-visible weight loading (#1219):** svd / hunyuanvideo / opensora
> pipelines raise `FileNotFoundError` instead of silently running with
> random-init weights when converted weights are missing. The opensora
> backend additionally requires `weights.npz` + `t5_encoder/` + `vae/` in
> the model directory at `start()` and loads a real UMT5 text encoder +
> HunyuanVideo VAE for generation — stub/zero-embedding and
> latent-as-video paths were removed. The hunyuanvideo VAE loads official
> diffusers `AutoencoderKLCausal3D` weights directly (248/248 tensors,
> verified key+shape remap) and raises on any unmatched tensor — a
> partially-random VAE is refused, not silently produced.

> **Video DiT throughput (#367):** HunyuanVideo and Cosmos fuse the
> uncond+cond CFG pair into a single batched B=2 DiT forward (~2x
> throughput, no quality change). `cfg_scale <= 1.0` skips the uncond
> branch (single-forward shortcut). Step-level it/s INFO logging
> reports progress for ComfyUI and makes hangs vs. slow steps
> diagnosable. Wan2/VACE already used batched CFG.

> **Wan2 self-attn overflow (#500):** Wan2.2-TI2V-5B at large
> resolutions (e.g. 1280×704×121f → seq=27280) overflows Metal on a
> single `(B,H,seq,seq)` attention matrix, yielding all-NaN latents
> and a static video. When the transformer seq exceeds the safe
> threshold (16384), `generate_video` auto-enables Q-chunking
> (`FUSION_WAN2_ATTN_CHUNK=8192`) so users never hit the NaN by hand.
> A user-set `FUSION_WAN2_ATTN_CHUNK` is honored as-is (set `0` to
> force-off). If NaN latents still reach the VAE, decode now fails
> visibly (raises) instead of silently zeroing pixels into a static
> clip.

> **Wan2 compile default-ON (#1216):** the Wan2.2 DiT denoise now runs
> under `mx.compile` by default (the chunked-SDPA `mx.eval` blocker is
> removed). Measured on Wan2.2-TI2V-5B q8 at 1280x704x81f (seq=18480):
> 24.0 s/step compiled vs 48.2 s/step eager in the same session (2.0x),
> identical output signalstats, peak RSS 18.8 → 20.4 GiB. Opt out per
> request with `"no_compile": true` on `/v1/videos/generate`.

> **Wan2 turbo few-step LoRA (#1217):** `/v1/videos/generate` accepts
> `"turbo": true` (or `"lora": "<path>"`) on Wan2.2-TI2V-5B. It attaches
> the community turbo delta LoRA (Wan2.2-TI2V-5B-Turbo, Self-Forcing
> 4-step distillation, CFG baked in — ComfyUI extraction format fully
> consumed: lora pairs + `diff_b` bias deltas + norm weight deltas) and
> applies the preset steps=4, cfg=1.0 when unset (useful range 4-8,
> clamped above 8). The merge runs in weight space and re-quantizes, so
> the q8 memory/speed profile is kept. Measured at 1280x704x81f seed 42:
> 164.4s wall (39.6s denoise, 9.9 s/step) vs the 40-step default baseline
> 1416.6s wall (1254.1s denoise, 31.4 s/step) — 8.6x wall-clock, 31.7x
> denoise. Clean signalstats, no NaN, no black frames on either output.
> Preset details in `docs/api-reference.md`.

### VACE: Video-Conditioned Auxiliary Control (Wan2.1-VACE-14B)

VACE enables **Video-to-Video (V2V)** and **Audio-to-Video (A2V)** control on
Wan2.1-VACE-14B via `control_video`, `control_mask`, and `reference_images`.

| Parameter | Type | Description |
|---|---|---|
| `control_video` | `string` | Input video path/URL/data-URI to be controlled. Required for V2V. |
| `control_mask` | `string` | Mask video path/URL/data-URI. Black=conditioning region, white=generation region. Optional — defaults to all-white (full generation). |
| `reference_images` | `string[]` | Reference image paths/URLs/data-URIs for subject-driven conditioning. Optional. |

```bash
# V2V: control video + mask (partial edit)
curl -X POST /v1/videos/generate \
  -H "Authorization: Bearer $KEY" \
  -d '{"model":"Wan2.1-VACE-14B","prompt":"A cat walking",
       "control_video":"/path/to/input.mp4",
       "control_mask":"/path/to/mask.mp4"}'

# V2V: control video only (auto-generates all-white mask)
curl -X POST /v1/videos/generate \
  -d '{"model":"Wan2.1-VACE-14B","prompt":"A dog running",
       "control_video":"/path/to/input.mp4"}'

# V2V with reference images
curl -X POST /v1/videos/generate \
  -d '{"model":"Wan2.1-VACE-14B","prompt":"A landscape",
       "control_video":"https://example.com/vid.mp4",
       "control_mask":"data:video/mp4;base64,...",
       "reference_images":["/path/to/ref.png"]}'
```

All media params accept **local paths**, **http(s) URLs**, and **data: URIs**.
URLs and data-URIs are downloaded/decoded to temp files automatically.

#### Duration & resolution params (#1003)

`POST /v1/videos/generate` accepts two high-level sizing params in addition to
the raw `num_frames`/`width`/`height`/`fps`:

| Parameter | Type | Description |
|---|---|---|
| `duration` | float (s) | Requested video duration in seconds. When set, `num_frames` is derived as `round(duration*fps/8)*8+1` (honoring the LTX `1+8k` constraint). Overrides the default `num_frames=97`. |
| `resolution` | string | Preset: `480p`/`540p`/`720p`/`1080p`/`1440p`. When set, `width`/`height` are derived and rounded to the backend's `dim_divisibility` (e.g. `1080p` → `1920×1088` on LTX-2.5). Unknown values return `422`. |

The **actual** output duration is probed from the generated mp4 container
(`moov`/`mvhd` box, no ffmpeg) and echoed in the response so callers can detect
silent truncation — a backend may clamp frames via memory/tiling below the
requested duration:

```json
{
  "data": [{
    "url": "data:video/mp4;base64,...",
    "num_frames": 121,
    "fps": 24,
    "width": 1920,
    "height": 1088,
    "duration_seconds": 5.04
  }],
  "created": 1717500000
}
```

If the actual duration differs from the requested `duration` by more than 15%,
a `WARNING` is logged (`output was truncated`). Previously `duration` and
`resolution` were silently dropped (undeclared fields) and the response carried
no output metadata, so a 15 s storyboard could return a 2.33 s clip with no
signal (#1003).


### Radix Text-Encoding Cache (#178)

In multi-shot pipelines the same prompt is re-encoded across shots (UMT5-XXL:
24 layers, 4096-dim, hundreds of ms to seconds per encode). `UMT5Encoder.encode_text`
is wired to `DiffusionRadixCache` (radix tree + LRU byte budget + pin/unpin); a
repeat hit on the same `prompt+max_length` returns the cached `mx.array` by
zero-copy reference, dropping text-encoding latency to ~0 ms.

- Cache key: `f"umt5:{max_length}:{sha256(prompt)[:16]}"`, per-encoder instance
  (auto-invalidated on model reload, no stale embeddings).
- Zero-copy: `mx.array` is immutable; a hit returns the cached reference directly.
- Stub mode is not cached (avoids zero-tensor pollution).
- Default LRU byte budget 512 MB (~128 entries for UMT5-XXL `[1,512,4096]` bf16).
- Env `FUSION_DIFFUSION_TEXT_CACHE` (default `"1"` on, `"0"` off).

```bash
fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX                          # default on
FUSION_DIFFUSION_TEXT_CACHE=0 fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX  # off (debug)
```

**Phase-2 additions:**

- **CLIP encoder wiring**: `CLIPTextEncoder.encode_text` (Flux/SD path) is now
  cached the same way — key `f"clip:{max_length}:{sha256(text)[:16]}"` (list
  inputs joined by `NUL`). A cache hit returns before `_ensure_loaded()`, so the
  CLIP model never loads on repeat prompts — real value beyond skipping the
  forward. Stub mode is not cached.
- **Admin stats endpoint**: `GET /v1/cache/stats` (admin-guarded) aggregates
  every live cache via a module-level `weakref` registry. Response:
  `{"cache_type": "diffusion_text_encoding", "caches": [{name, hits, misses,
  evictions, insertions, leaf_count, total_bytes, max_bytes, hit_rate}, ...],
  "totals": {cache_count, hits, misses, evictions, insertions, total_bytes,
  hit_rate}}`. Caches belonging to unloaded encoders are auto-dropped (weakref).
  This reports the diffusion text-encoding cache, not the LLM KV/prefix cache.

> **Scope**: phase-1 = full-key UMT5 cache (same prompt -> 0 ms). Phase-2 = CLIP
> wiring + admin stats endpoint. Phase-3 = session tail cache (multi-shot latent
> reuse via `session_id` on `/v1/videos/generate`, env
> `FUSION_SESSION_TAIL_CACHE=1` default OFF until E2E validated). Token-level
> prefix KV sharing for T5/UMT5 is **semantically invalid** — T5 is a
> bidirectional encoder (hidden state at position `i` depends on the full
> sequence), so prefix-hidden-state reuse corrupts output, unlike causal decoder
> LLMs; full-key caching is the correct approach.

### Cross-Restart Prefix Cache Persistence (#257)

The paged SSD cache (`BoundarySnapshotSSDStore`) is extended to persist LLM
prefix KV across server restarts, so a prompt prefix encoded in a previous
process can be reused without re-prefill. This is the LLM KV/prefix-cache
counterpart to the diffusion text-encoding cache above (which is full-key only;
token-level prefix reuse is valid for causal decoder LLMs, unlike bidirectional
T5/UMT5).

- **Write-hook**: on prefill completion, a prefix-keyed snapshot is captured
  (chain hash `hash_k = sha256(hash_{k-1} || block_k_tokens || model_name)` over
  `paged_cache_block_size`-token blocks of `prompt_token_ids`) and persisted to
  `_prefix_snapshots/` - a sibling of the ephemeral `_boundary_snapshots/` dir
  that survives restart. Writes run off the inference thread, LRU-bounded by
  byte budget.
- **Read-hook**: on a paged-cache miss, the prompt prefix is looked up; on a hit
  the cached blocks are materialized via `store_cache` + `reconstruct_cache` so
  prefill skips the cached prefix and resumes from `remaining_tokens`.
- **Safety**: only sliceable KV caches fully materialize (middle blocks sliced
  per-block, last block via snapshot); non-sliceable or hybrid caches fail fast
  and fall back to a clean full prefill - a partial block table is never
  promoted. VLM image requests are skipped (vision tokens live outside
  `prompt_token_ids`).
- Opt-in, default **off** - does not affect the existing paged-cache path when
  disabled.

#### Session-agnostic prefix cache & fork reuse (#386)

The prefix cache is keyed purely by **token-prefix chain hash**
(`hash_k = sha256(hash_{k-1} || block_k_tokens || model_name)`) — it has **no
session-id dimension**. Block hashes
(`fusion_mlx/cache/paged_cache.py` `compute_block_hash`) and lookups
(`BlockAwarePrefixCache.fetch_cache`, `PagedCacheManager.find_shared_prefix`)
consider only the token stream and model name, never `session_id` or
`request_id`. The `session_id` request field (`openai_models.py`) is confined
to per-session usage stats (#226).

By design this means **forked sessions share prefix KV automatically**: two
requests with identical `messages[:N]` (and identical tools / system /
chat-template-kwargs) produce identical `prompt_token_ids[:K]`, both hit the
same chain-hash blocks, and the second request reuses the cached prefix up to
the divergence point with no re-prefill — regardless of whether they share a
`session_id`. Adding `session_id` to the cache key would *defeat* this
cross-session reuse and lower hit rates, so it is intentionally excluded.

A copy-on-write `fork_cache(source_request_id, new_request_id)` helper exists
in `BlockAwarePrefixCache` for an explicit fork API if one is needed in the
future, but the automatic token-prefix path already covers the fork case.

```bash
# Enable cross-restart prefix persistence (default off)
FUSION_MLX_BOUNDARY_PREFIX_PERSIST=1 fusion-mlx serve --model <model>
# Cap the on-disk prefix snapshot budget (default 20 GiB)
FUSION_MLX_BOUNDARY_PREFIX_MAX_BYTES=53687091200 fusion-mlx serve --model <model>
```

> On restart, persisted prefix snapshots are scanned from `_prefix_snapshots/`
> and warm-start eligible requests log `Prefix snapshot warm-start for <id>:
> recovered N tokens in M blocks`. Config fields `boundary_prefix_persist` /
> `boundary_prefix_max_bytes` live on `SchedulerConfig`.

#### Short-lived branch retention for batched text chat

When the caller expects to resume a branch after a tool call, include
`"kv_branch": {"id": "review-42", "version": 1}` in the JSON body of
`POST /v1/chat/completions`. Use a fresh opaque ID per branch and increasing
nonnegative integer versions. Rebind after compaction or include `"end": true`
with a higher version on the final turn to drop the preference. Release is not
cache deletion. A hint is neither an authorization token nor a cache lookup key.
Only use in a trusted cache domain; it does not enable tenant isolation.

This affects **eviction order only** for full KVCache blocks in an unshared,
memory-only hot cache. No SSD tier or shared budget is reserved. Up to 64
records including release markers expire after 120 seconds. The newest records
share a soft budget of half the hot cache and at most 256 leading blocks per
branch. There is no durability or late-event guarantee after record expiry or
displacement. Retaining one prefix can displace others. Compare the returning
request's `usage.prompt_tokens_details.cached_tokens` and first visible content
latency against an identical unhinted sequence, including unrelated callers.

Hinted non-streaming requests bypass the response cache; `only-if-cached`
returns 504. Stop sending hints for ordinary response caching. For server-side
rollback set `FUSION_MLX_BRANCH_RETENTION=0` on the replacement instance to
restore LRU eviction; hinted requests still bypass the response cache. No
change to prefill scheduling is required.

For latency-sensitive Qwen3-8B-4bit branch replay, the tested **isolated**
profile sets `FUSION_MLX_KV_TQ_DISABLE=1` in the engine environment and adds
`--continuous-batching --prefix-cache --prefill-step-size 512 --chunked-prefill-tokens 512 --stream-interval 1 --spec-decode none --kv-cache-turboquant none`
to the existing authenticated launch. The CLI `none` setting alone did not
prevent post-load conversion checks on the tested revision. Verify full KVCache
and the actual chunk sizes in engine logs. This profile is not a global default:
full KV may need more memory, and shorter chunks can slow long prompts.
Revert these launch settings separately from the retention switch. Compare
against the same profile with retention disabled before enabling for callers.

An isolated staggered replay also tested `FUSION_MLX_MIXED_PREFILL_DECODE=0`.
This reduced visible stalls in that workload, but the combined profile failed
ordinary TTFT gates. Do not deploy it as a default. Unset this variable on
restart to restore normal mixed-forward eligibility.

`FUSION_MLX_BATCH_BF16_STORE=1` is an independent experimental switch for
memory-only hot stores. For blocks of plain `KVCache` BF16 pairs it evaluates
all uint16 storage views together before copying bytes. Other formats and SSD
stores keep their existing path. Check for `Batched BF16 hot storage views` in
the engine log. Unset the switch and restart to roll back. No format migration
is required. On the previous baseline, combining this switch with branch
retention and serial prefill passed one isolated release window but failed
its reverse-order repeat. Identical-build controls also exceeded 5% TTFT
variation. Do not enable this profile fleet-wide on that evidence.

#### Named cross-role prefix pins (#1983)

Pass `prefix_id` and `prefix_tokens` together on `/v1/chat/completions` to
retain that request's shared prompt blocks under a caller-defined tag and reuse
them in later requests with the same tag. `prefix_tokens` must be positive, no
greater than the tokenized prompt, and aligned to the model's cache block size;
a non-aligned request completes normally but its named pin is rejected rather
than rounded across a role boundary. The ID must contain a non-whitespace
character and at most 256 characters. Tagged reuse requires identical token
content (and VLM cache keys where applicable); changing content under an
existing ID does not replace its pin. Tagged reuse is reported separately from
automatic cache hits as `usage.prefix_cache_hit`, `usage.cached_prefix_tokens`,
and `usage.prefix_id`; it does not change `usage.total_tokens`. Release a pin
with the admin-guarded `DELETE /admin/api/prefix-cache/pins` request body
`{"prefix_id": "..."}`. Clearing the model cache also discards its named pins.

| Variable | Default | Effect |
|----------|---------|--------|
| `FUSION_MLX_NAMED_PREFIX_MAX_PINS` | `128` | Maximum distinct retained prefix IDs per cache. `0` disables new named pins. |
| `FUSION_MLX_NAMED_PREFIX_MAX_BLOCKS` | `4096` | Maximum paged blocks retained by all named pins. `0` disables new named pins. |
| `FUSION_MLX_NAMED_PREFIX_MAX_TOKENS` | `1048576` | Maximum token count retained by all named pins. `0` disables new named pins. |

Pin requests exceeding any budget fail without acquiring block references;
repeating an existing ID is idempotent. Invalid or negative environment values
warn and use the default. These budgets bound pinned references, not the
ordinary automatic prefix cache.

### Model-load admission & KV headroom (#355)

Before admitting a model, fusion-mlx projects memory as
`projected = current_footprint + model_size + kv_headroom`:

- **`model_size`** uses the **last observed** post-load footprint when available
  (persisted across unload), falling back to the static weight estimate. Re-loading
  a previously-seen model is admitted against its real cost, not an underestimate.
- **`kv_headroom`** reserves space for the live KV cache + activations, so an
  admitted model does not immediately OOM under concurrent requests. This closes
  the #355 admission under-projection (the weights-only estimate ignored runtime KV
  growth).

| Variable | Default | Effect |
|----------|---------|--------|
| `FUSION_MLX_ADMISSION_KV_HEADROOM_GB` | `min(max_kv_cache_memory, 2 GiB)` (≈ 2 GiB) | KV bytes reserved in the admission projection. Float in GiB. `0` disables the headroom (admit on weights alone, pre-#355 behavior). Invalid values warn and fall back to the default. Tracks `SchedulerConfig.max_kv_cache_memory` (default 4 GiB), capped at 2 GiB. |

```bash
# Reserve 1.5 GiB for KV cache in the load-admission projection
FUSION_MLX_ADMISSION_KV_HEADROOM_GB=1.5 fusion-mlx serve --model qwen3.5-27b-mxfp8
# Disable the headroom (admit on model weights alone)
FUSION_MLX_ADMISSION_KV_HEADROOM_GB=0 fusion-mlx serve --model qwen3.5-4b-4bit
```

> When a model alone exceeds the ceiling (`model_size + kv_headroom > ceiling`),
> the server raises `ModelTooLargeError`. When the model fits alone but no LRU
> victim can be evicted to free `model_size + kv_headroom`, it raises
> `InsufficientMemoryError`. Both log the projected footprint breakdown
> (`current / effective / kv_headroom`) at WARN for diagnosis.

### Metal wired memory limit (`iogpu.wired_limit_mb`, #356)

Metal's wired-memory allocator is capped by macOS at roughly 75% of unified
memory (`max_recommended_working_set_size`). fusion-mlx's ceiling model is
`Ceiling = min(static_ceiling, dynamic_ceiling, metal_cap)`, so when `metal_cap`
is the Apple default, the configured `memory_guard_tier` ceiling cannot be
reached above that ~75% line even if `static_ceiling` allows it.

To let fusion-mlx use more of unified memory for model weights + KV cache, raise
the kernel wired limit with:

```bash
# N = desired wired-memory ceiling in MB. Example: 96 GiB on a 128 GB Mac.
sudo sysctl iogpu.wired_limit_mb=98304
```

Persist it across reboots by appending to `/etc/sysctl.conf`:

```bash
echo 'iogpu.wired_limit_mb=98304' | sudo tee -a /etc/sysctl.conf
```

How to choose `N`:
- Leave ~10% RAM for the OS and other apps: `N_mb ≈ (total_ram_gb * 0.9) * 1024`.
- fusion-mlx reads the live value via `sysctl -n iogpu.wired_limit_mb` on
  startup; no restart of the daemon is needed if you set it before `serve`.
- `0` (unset) is the safe default - Metal keeps the Apple cap and fusion-mlx
  still clamps against it; no crash, just a lower effective ceiling.

At startup, if `iogpu.wired_limit_mb` is unset, fusion-mlx logs an `INFO` line
naming the current Apple cap and the `sudo sysctl` command to raise it, so the
hint is visible at the default log level (previously `DEBUG`).

<!-- Video Adapters section: documents IP-Adapter, ControlNet, AnimateDiff adapters.
  Importers: fusion_mlx.video.adapters.{ip_adapter,controlnet,animatediff}
  Callers: SkyReelsPipelineConfig, VideoGenParams, VideoGenerateRequest
  API: POST /v1/videos/generate {ip_adapter_image, ip_adapter_scale, controlnet_image,
       controlnet_strength, control_type, animatediff_scale}
  User instruction: "Continue the conversation from where it left off" (README update was pending task) -->

### Short-Drama MLX Submodules (PuLID / LatentSync / MuseTalk)

Three zero-PyTorch model ports for short-drama generation pipelines. All pure
MLX + numpy/cv2/insightface(CPU ONNX). Fusion-mlx provides the model inference
layer; [fusion-comfyui](https://github.com/dahai80/fusion-comfyui) handles
full pipeline orchestration (PuLID→Flux→LatentSync/MuseTalk).

| Submodule | Purpose | Key Models | Input → Output |
|---|---|---|---|
| **pulid_mlx** | Identity-preserving image generation | IDFormer + EVA02-CLIP-L-14-336 (24-layer ViT) + PerceiverAttentionCA | face image → 2048-d ID embedding → Flux DiT injection |
| **latentsync_mlx** | Audio-driven lip sync | UNet3D (13-ch) + DDIM + SD1.5 VAE + Whisper | video + audio → lip-synced video |
| **musetalk_mlx** | Realtime talking head | UNet2D (8-ch) + SD-VAE + WhisperEncoder | face + audio → animated face frames |

**Import:**

```python
from fusion_mlx.video import PuLIDPipeline, LipsyncPipelineMLX, MuseTalkPipeline
```

**Architecture highlights:**

- **PuLID-MLX**: IDFormer (Perceiver-resampler, dim=1024, depth=10) fuses ArcFace (1280-d) +
  EVA-CLIP (5 × 1024-d hidden states) into 2048-d ID embedding. PerceiverAttentionCA
  injects into Flux DiT via cross-attention hooks. IDAttnProcessor supports ORTHO/ORTHO_v2
  regularization. EVA-CLIP uses VisionRotaryEmbeddingFast (2D RoPE), SwiGLU + subln.
- **LatentSync-MLX**: UNet3DConditionModel (InflatedConv2d/GroupNorm for 5D video tensors)
  with temporal motion modules. 13-channel input (noise4+mask1+masked4+ref4). Reuses
  MuseTalk's Whisper subpackage for audio encoding — no duplicate Whisper code.
- **MuseTalk-MLX**: Single-step inpainting at t=0 with 8-channel UNet2D. WhisperEncoder
  (4-layer) produces per-frame audio features (B, seq, 5, 384) → chunked windows.

**Weight conversion:** `latentsync_mlx/convert_weights.py` converts PyTorch checkpoints
to MLX safetensors. EVA-CLIP/PuLID weights can be loaded via `from_pretrained()` with
automatic `visual.` prefix stripping.

### Video Adapters (IP-Adapter / ControlNet / AnimateDiff)

Three pluggable video adapters modify the denoising process for conditioned generation:

| Adapter | Mechanism | API parameter | Default |
|---|---|---|---|
| **IP-Adapter** | CLIP-Vision image encoder + projection MLP → prepend image tokens to text context | `ip_adapter_image`, `ip_adapter_scale` | off |
| **ControlNet** | Parallel smaller DiT → per-block residuals injected into main DiT | `controlnet_image`, `controlnet_strength`, `control_type` | off |
| **AnimateDiff** | Temporal motion modules injected into DiT blocks (after self-attention) | `animatediff_scale` | 0 (off) |

**Usage (API):**

```bash
# IP-Adapter: subject-driven image-to-video
curl -X POST /v1/videos/generate -d '{
  "prompt": "a cat walking", "ip_adapter_image": "/path/to/cat.jpg", "ip_adapter_scale": 1.0
}'

# ControlNet: structural guidance (Canny/depth/pose)
curl -X POST /v1/videos/generate -d '{
  "prompt": "a person dancing", "controlnet_image": "/path/to/pose.png",
  "control_type": "pose", "controlnet_strength": 1.0
}'

# AnimateDiff: enhanced temporal coherence
curl -X POST /v1/videos/generate -d '{
  "prompt": "ocean waves", "animatediff_scale": 1.0
}'
```

All adapters use zero-initialized output projections (identity at start), are backward-compatible
(adapter not present = no behavior change), and can be combined simultaneously.

### Speculative Denoise (#177) — FALSIFIED

> ⚠️ **This approach does not work on real 14B DiT.** The hypothesis is falsified.
> The machinery stays landed (env-gated, default off) for future research only.

A diffusion analog of LLM speculative decoding: a layer-pruned draft DiT (first M
of N transformer blocks + shared head, same weights) predicts K=3-5 future velocity
steps; the full DiT verifies all K in a single batched forward (per-element
timesteps, native `t.ndim==1` support); the longest consistent prefix is accepted
and a bonus full step at divergence always advances ≥1 step. Target was 2-3× on 14B.

- Draft co-loading: `LayerPrunedDraft(dit, n_blocks=M)` reuses the same weights,
  no separate draft checkpoint (MLX quantization is not a speed path, see #166).
- Env: `FUSION_SPECULATIVE_DENOISE` (default `"0"` off), `FUSION_SPEC_K` (4),
  `FUSION_SPEC_EPSILON` (0.1), `FUSION_SPEC_DRAFT_BLOCKS` (default `num_layers//4`).

```bash
# env-gated, default off - does not affect the existing SkyReels-V3 generation path
fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX
```

> **Phase-2 result (falsified)**: at safe epsilon (0.1) the acceptance rate is 0%
> for 25%-75% blocks kept; acceptance appears only at 95% blocks where draft cost
> ≈ full (0.42× slower) and quality breaks (maxdiff 0.097 vs 0.00073). The #177
> hypothesis is falsified on MLX SkyReels-V3 14B: DiT velocity fields need full
> depth and are not sub-network predictable (unlike LLM tokens). The machinery is
> correct (all-rejected spec == baseline Euler to 7e-4) and stays landed (env-gated,
> default off, zero prod risk) as infrastructure for a future distilled small draft.
> See `fusion_mlx/video/skyreels_v3/SPECULATIVE_DENOISE.md`.

- **Phase-3 stats surface (landed)**: `VideoBackend.last_denoise_stats()` +
  `GET /v1/videos/denoise-stats?model=<name>` expose the last spec run's
  acceptance stats (`macro_steps`, `accepted`, `avg_accept`, `full_forwards`,
  `draft_forwards`, `baseline_steps`, `speedup`, `available`, `enabled`,
  `config`). Additive and default-off: returns `available=false` with zeroed
  counters when spec is off or no run happened - honest feature surface for when
  a real distilled draft arrives (no per-step callback change, no break to the
  released Stage API / `on_step` contract).

### Metal Async Dispatch (#180)

Attempt to recover GPU idle during the serial denoise loop: each step's `mx.eval`
blocks the CPU until the GPU finishes, leaving the GPU idle while Python builds the
next step's graph. MLX 0.32 has no CommandBuffer API, so the path uses `mx.async_eval`
per step (non-blocking, still materializes and frees like `eval`) with a final
`mx.synchronize` before VAE decode.

- Env: `FUSION_ASYNC_DENOISE` (default `"0"` off) - the prod sync path is
  byte-identical when off, zero risk.
- Memory-safe per #146: `async_eval` materializes each step's latents and frees the
  forward graph (just non-blocking), so peak ≈ single-step working set, not 2×/30×.

```bash
# env-gated, default off - does not affect the existing SkyReels-V3 generation path
FUSION_ASYNC_DENOISE=1 fusion-mlx serve --model SkyReels-V3-R2V-14B-MLX
```

> **Result (no speedup)**: numerically bit-identical to the sync path and memory-safe
> (peak unchanged), but `mx.async_eval` adds overhead that exceeds the GPU-idle
> (CPU graph-build) it recovers. A tiny DiT is flat (0.994×); a medium DiT
> (12L/dim256) is 16.8% **slower** (0.832×) and degrades across runs (60->72 ms while
> sync stays 57-58 ms). The #180 hypothesis is falsified at small/medium scale; the
> real 14B E2E was skipped per this negative signal (#177 precedent). The machinery
> stays landed (env-gated, default off, zero prod risk) as infrastructure. See
> `scripts/bench_async_denoise.py`.

## Project Structure

To reproduce a [CI test shard](docs/ci-shards.md), run `python -m pytest -p scripts.pytest_shard --ci-shard core tests/unit` from the repository root.

```
fusion-mlx/
├── fusion_mlx/
│    ├── api/             # OpenAI, Anthropic, Audio, Images, Videos, MCP, OpenClaw routes
│    ├── cache/           # PagedCache, PagedSSDCache, PrefixCache
│    ├── custom_kernels/  # MFA, TurboQuant, KV cache, xfuser attention, FlashKDA
│    ├── engines/         # 9 engine types (LLM, VLM, Embedding, Reranker, STT, TTS, STS, ImageGen, VideoGen)
│    ├── integrations/    # 15 integrations: Claude Code, Codex, Hermes, OpenCode, OpenClaw, OpenHands, Kilo Code, Factory Droid, Kimi Code, PydanticAI, smolagents, Copilot, ComfyUI, Pi, Qwen Code
│    ├── parsers/         # Tool call parsers (Gemma, Harmony, Hermes, etc.)
│    ├── pool/            # EnginePool, MemoryEnforcer, ModelDiscovery, PriorityScheduler
│    ├── router/          # RequestRouter, CloudRouter, SmartRouter
│    ├── scheduler/       # 25-module scheduler (admission, batching, cache, step, etc.)
│    ├── speculative/     # SuffixDecoding, DFlash, DSpark, MTP, VLM MTP
│    ├── telemetry/       # Opt-in anonymous usage telemetry (consent, emit, queue, redact, transport)
│    ├── video/           # Pure-MLX video generation ports (LTX-2, Wan2, SkyReels-V3, PuLID, LatentSync, MuseTalk)
│    ├── threed/          # Hunyuan3D-2.1 MLX-native 3D generation port (in progress, #989)
│    ├── share/           # SSH tunnel public sharing (fusionmlx.com)
│    ├── launch/          # One-shot IDE/agent config bootstrapper (15 adapters)
│    └── admin/           # Web panel routes, benchmarking, downloads, settings
├── apps/fusion-mac/      # SwiftUI macOS app (~80 Swift files)
├── docs/                 # API reference, architecture, CLI guide, configuration
├── examples/             # 12 working code examples
├── scripts/              # install.sh, benchmarks, weight conversion
├── tests/                # 1200+ tests (unit, GUI, integration, performance)
└── downstream/           # Sync scripts for fusion-mlx and Rapid-MLX forks
```

## Inkling-2 loop architecture serving

Inkling-2 models (looped depth-attention architecture with a block-level
markov-chain drafter) are served through an oMLX-layout backend:

- **Raw oQ checkpoints** (`*-oQ4e-mtp` style) load natively — no
  conversion pass, no layout narrowing.
- **Per-depth compiled chains**: the drafter's markov chain is compiled
  once per depth at load time; each cycle executes exactly the depth it
  consumes, so shallow cycles do not pay for unused draft steps.
- **Bit-exact verification**: speculative proposals are validated
  against plain greedy decode (token-for-token agreement) as a standing
  quality gate; verify kernels are row-exact.
- **Adaptive depth policy**: depth escalates on hot accept streaks and
  drops to depth 1 immediately on rejects; a time-aware breaker falls
  back to plain decode in place (no regeneration, KV cache continues)
  when spec economics turn negative.
- **Per-request isolation**: drafter accept/depth history and breaker
  counters reset at every stream start; session telemetry (cycles,
  accepted, proposed) is harvested into the scheduler summary.
- **Serve hardening**:
  - `FUSION_MLX_WIRED_LIMIT_MB=<mb>` — wire model weights so the macOS
    compressor cannot reclaim them during idle windows.
  - `FUSION_MLX_GPU_HEARTBEAT_S=<sec>` — a tiny periodic GPU submit
    that keeps Metal resources resident when another GPU process runs
    between requests.

## DSpark Speculative Decoding (vendored from dspark-metal, 2026-07-22)

DSpark = DeepSeek DeepSpec block-level speculative decoding for text-only Qwen3
models. Unlike token-level spec decode, DSpark trains a lightweight draft (block7)
on the target model's 7th-layer hidden state, with online rejection sampling for
losslessness. fusion-mlx vendors upstream `stefanopineda/dspark-metal` (MIT) into
`fusion_mlx/speculative/dspark/engine/` with no pip dependency - the upstream repo
has been dormant 20+ days, so fusion-mlx evolves it independently.

- Engine: `fusion_mlx/speculative/dspark/engine/` (13 modules + LICENSE + NOTICE).
- Boundary: `runtime.py` loads the vendored engine via `from .engine import DSparkGenerator`;
  `eligibility.have_runtime()` probes the vendored path and is always available (no
  `pip install dspark-metal` needed).
- VLM extension (PR#2): `Qwen3VLTargetAdapter` extends DSpark to mlx-vlm targets;
  ctx_taps act on text positions only; mlx_vlm is lazy-loaded. 22 weight-free tests
  in `tests/unit/test_dspark_vlm_adapter.py`.
- Size binding: draft = target block 7, so `dspark_qwen3_{4b,8b,14b}_block7` must
  pair with the same-size Qwen3-{4B,8B,14B} (bf16/8bit+; 4-bit rejected by the gate).
- Convert: `python -m fusion_mlx.speculative.dspark.engine.convert <source> --target <target> -o <outdir>`
  (do not pass `--reuse-target-embeddings`).

> **E2E status**: vendoring (phase 1+2) landed, 40 dspark tests pass (1 skipped),
> arch-handler statically de-risked. Real-model E2E (convert + load_runtime +
> generate) is deferred pending download of matching Qwen3-4B/8B/14B targets via
> hf-mirror.

## DFlash2 Speculative Decoding (z-lab `dflash` pkg, 2026-08-21)

DFlash2 is z-lab's second-generation block-diffusion speculative decoder
(PyPI `dflash==0.1.0`). A single draft forward predicts a whole **block** of
candidate tokens; a `CandidateSelector` traces one coherent path, and
two-tap grouped-dynamic convolutions keep the draft from decaying across the
block. The draft reads the target's hidden states at fixed `target_layer_ids`,
so it is quality-matched to the target (not a separate small model).

Unlike DFlash v1 and DSpark, DFlash2 does **not** fork a dedicated server — it
loads in-place via `BatchedEngine` and participates in normal continuous
batching as a self-contained generator.

- Bridge: `fusion_mlx/speculative/dflash2/` (`runtime.py`, `eligibility.py`,
  `engine/generator.py`). The generator delegates the whole propose→verify→
  rollback loop to `dflash.model_mlx.stream_generate` (handles hidden-state
  capture/trim/verify/rollback internally) — lossless by construction.
- Target family: `qwen3_8` **dense** (non-MoE). The auto-router routes
  `qwen3_8` to `dflash2` first, with a `suffix` (n-gram) fallback.
- **MoE excluded by design, not by limit.** Block-diffusion drafts a whole
  block from one fixed routing path, but MoE routing is token-determined and
  non-deterministic across the block — the draft path and verify path diverge,
  collapsing acceptance to ~0. This is a mathematical property of MoE
  routing churn, not an engineering limitation, so MoE targets use MTP or
  n-gram speculation instead (`dflash2/eligibility.py` rejects MoE;
  `presets.py` routes MoE to `mtp`/`ngram`).
- **block_size ≤ 5** for MLX quantized targets (official draft ships 8; larger
  verify widths are matmul-inefficient on quantized weights). `load_runtime`
  rejects `block_size > 5`.
- Install: `pip install 'fusion-mlx[dflash2]'` (pulls `dflash==0.1.0` on
  `darwin/arm64`; dflash pins `mlx-lm==0.31.3` while fusion-mlx pins the
  git main line — the `[tool.uv]` override in `pyproject.toml` forces the
  fusion-mlx pin in uv installs, plain pip treats the drift as a warning).
- Draft path: local dir (e.g. `~/.fusion-mlx/models/Qwen3.8-27B-DFlash2`) or
  HF id. The bridge short-circuits `snapshot_download` for local dirs (no
  re-download, honors the hf-mirror workflow).

```bash
fusion-mlx serve --model qwen3.8-27b-4bit \
  --enable-dflash2 \
  --dflash2-drafter-path ~/.fusion-mlx/models/Qwen3.8-27B-DFlash2 \
  --dflash2-block-size 5
```

> **E2E status (2026-09-10)**: real `Qwen3.8-27B-4bit` + `Qwen3.8-27B-DFlash2`,
> `block_size=5`, `draft_bits=4`, greedy. **48 tok/s sustained (peak 84 tok/s
> cold-GPU burst) vs 21.2 tok/s baseline = 2.27× speedup**; accept avg 3.56
> (range 1–5), 100% acceptance; **lossless PASS**. 8bit: **37.5 tok/s**.
> The z-lab "78 tok/s" industry benchmark is CUDA (SGLang/vLLM), not MLX —
> MLX sustained decode ceiling on M5 Max is ~48 tok/s; cold-GPU peak burst
> (84) exceeds the CUDA number. 40 dflash2 tests green.
> See [docs/speculative-decoding.md](docs/speculative-decoding.md#dflash2-block-diffusion-z-lab-dflash-pkg).

## Eagle3 Speculative Decoding (draft-model, 2026-08-23)

Eagle3 is a draft-model speculative decoder: a small one-layer drafter reads
the target's multi-layer hidden states (captured at `capture_layers=[8,16,31]`,
projected through `Eagle3Model.fc`) and proposes K draft tokens the target
verifies in one forward pass. fusion-mlx ships a custom MLX-native Eagle3
model (`fusion_mlx/speculative/eagle3/`) instead of `mlx_lm.load()`, which
fails on Eagle3's non-standard weight keys.

```bash
FUSION_SPEC_METHOD=eagle3 fusion-mlx serve --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
```

Phase-2 hardening (PR #609), all real-model verified on Eagle3 + Llama-3.1-8B:

- **Family compatibility guard** — `is_compatible()` does case-insensitive
  substring matching (llama3/qwen3) incl. local-path basename, and
  **disables spec decode** if the target family doesn't match the draft's
  (prevents silent garbage: EAGLE3-LLaMA3 vs a Qwen target).
- **Adaptive pause/resume** — fixes a dead-code resume path: once paused,
  `should_speculate()` now lets a re-probe step through every
  `SPEC_RESUME_CHECK_INTERVAL` (default 10) so acceptance can recover and
  un-pause. Tunable via `FUSION_SPEC_MIN_ACCEPT_RATE` / `FUSION_SPEC_ADAPTIVE_WINDOW`
  / `FUSION_SPEC_RESUME_CHECK_INTERVAL`.
- **Draft temperature** — default `0.0`→`0.1` (`FUSION_EAGLE3_DRAFT_TEMP`);
  small temp helps the draft distribution match the target's.
- **Multi-layer hidden capture** — `HiddenStateCapture` at `[8,16,31]`.

> **E2E status (2026-08-23)**: real Eagle3 + Llama-3.1-8B-Instruct-4bit,
> `FUSION_SPEC_METHOD=eagle3`. Compat guard `family=llama3 match`, hidden
> capture `layers=[8,16,31]`, draft `temp=0.1`, and the full pause→re-probe
> →stay-paused adaptive cycle all verified in the real-model log. 14
> Phase-2 unit tests green.
> See [docs/speculative-decoding.md](docs/speculative-decoding.md#eagle3-eagle3).

## Examples

| # | Example | Description |
|---|---------|-------------|
| 01 | `basic-chat.py` | Simple non-streaming chat |
| 02 | `streaming-chat.py` | SSE streaming responses |
| 03 | `anthropic-api.py` | Anthropic Messages API |
| 04 | `tool-calling.py` | Function calling with JSON schema |
| 05 | `multi-model.py` | Concurrent multi-model requests |
| 06 | `image-generation.py` | Flux 2 image generation |
| 07 | `speech-to-text.py` | Whisper STT via API |
| 08 | `text-to-speech.py` | Kokoro TTS with WAV output |
| 09 | `mcp-tools.py` | MCP tool discovery and execution |
| 10 | `python-sdk.py` | OpenAI Python client integration |
| 11 | `comfyui-workflow.py` | ComfyUI workflow execution |
| 12 | `openclaw-agent.py` | OpenClaw agent protocol |

## Documentation

- [API Reference](docs/api-reference.md) - All endpoints with request/response examples
- [Architecture](docs/architecture.md) - EnginePool, Scheduler (25 modules), Cache layers, SmartRouter
- [CLI Reference](docs/cli-reference.md) - All commands and flags
- [Configuration](docs/config-reference.md) - Memory tiers, scheduler settings, TurboQuant, aliases, executor pools
- [Speculative Decoding](docs/speculative-decoding.md) - Suffix/DFlash/DSpark/MTP/VLM-MTP methods, selection guide, auto-router
- [Video Input](docs/video-input.md) - VLM video support: `video_url` API, frame extraction, Qwen native path, limits
- [FR Differentiation](#whichllm-integration) - Verified analysis of fusion-mlx's spec-decode/TurboQuant/scheduling differentiation

## whichllm Integration

The macOS app's **Welcome wizard** uses [whichllm](https://github.com/Andyyyy64/whichllm) for hardware-aware model recommendations. whichllm auto-detects your Mac's GPU, CPU, RAM and disk, then ranks the best local LLMs from HuggingFace that fit your system.

**Integrated features:**
- **Hardware detection** - Apple Silicon chip type, unified memory, GPU bandwidth, CPU cores, free disk (via `system_profiler`/`sysctl`)
- **Model recommendations** - Top-ranked models by quality score, speed (tok/s), VRAM fit, and benchmark evidence
- **Use-case optimization** - Different recommendations for Agent / Coding / Chat workloads
- **Mirror selection** - HuggingFace, HF Mirror, or ModelScope for Chinese users without VPN
- **Graceful fallback** - when whichllm is not installed, detection falls back to `ProcessInfo` + `sysctl` (built-in, no Python dependency)

**Bridge architecture:**
```
Swift App -> WhichLLMService -> PythonRuntime -> whichllm_bridge.py -> whichllm
            ↓ (fallback)
       ProcessInfo + sysctl (zero Python deps)
```

## Flux 2 Klein Switch (mx.compile denoise speedup, 2026-07-20)

`ImageGenEngine` switched from Flux1 to `Flux2Klein` (mflux 0.18.0). Flux2Klein
wraps denoise with `mx.compile(predict)` (`flux2_klein.py:281`); Flux1 has no such
compile. After warmup the first step drops 2.98 s -> a steady 1.56 s/step (1.9×).

**Performance** (M5 Max / FLUX.2-klein-base-4B bf16 / 1024×1024):

| Steps | Total | s/step |
|---|---|---|
| 4 | 6.8s | 1.59 |
| 8 | 13.6s | 1.70 |

First call includes 8.5s model load (9.6 G lazy load).

**Serving:** mflux Flux2 repos are diffusers format (`model_index.json`) with no
mflux `configuration.json` task manifest, so discovery misclassifies them as LLMs
and `BatchedEngine` fails to load. Add the manifest manually:

```bash
HF_ENDPOINT=https://hf-mirror.com hf download black-forest-labs/FLUX.2-klein-base-4B \
  --local-dir ~/.fusion-mlx/models/FLUX.2-klein-base-4B
echo '{"task":"text-to-image"}' > ~/.fusion-mlx/models/FLUX.2-klein-base-4B/configuration.json
fusion-mlx serve --model-dir ~/.fusion-mlx/models --port 11434
curl -s http://127.0.0.1:11434/v1/images/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"FLUX.2-klein-base-4B","prompt":"a cat","width":1024,"height":1024,"steps":4,"n":1}'
```

`_infer_flux2_config` parses the variant from the path name (`base+4b` ->
`flux2_klein_base_4b`, `base+9b` -> `flux2_klein_base_9b`, `4b` -> `flux2_klein_4b`,
`kv+9b` -> `flux2_klein_9b_kv`, default `flux2_klein_9b`). `negative_prompt` degrades
to a warning (Flux2Klein.generate_image has no such param).

### Flux2Klein Weight Quantization (FUSION_FLUX_QUANT, memory not speed)

`ImageGenEngine.__init__` reads `FUSION_FLUX_QUANT` -> `mflux.Flux2Klein(quantize=...)`.
Values: `w8a16`/`w8`/`int8`/`8` -> 8-bit, `w4`/`nf4`/`int4`/`4` -> 4-bit,
`off`/`0`/`none`/`bf16`/empty -> bf16 (default). Case-insensitive.

> **Measured result (M5 Max / FLUX.2-klein-base-4B / 1024×1024 / 4 steps)**:
> bf16 6.81 s (1.70 s/step) vs w8a16 8.20 s (2.05 s/step) - w8a16 is **20% slower**.
> The 4B model already fits unified memory at bf16, so int8 dequant overhead exceeds
> the bandwidth win and `mx.compile` already optimizes the bf16 path. **Quantization
> is not a speed optimization for Flux2Klein** - use it only for memory (9B ~18 G ->
> ~9 G, to fit 16 G Macs).

## FLUX.2-dev All-MLX Variant (self-implemented, #759, 2026-09-03)

Upstream `mflux` ships only FLUX.2-klein (distilled, Qwen3 text encoder,
`guidance_embeds=False`). The full teacher **FLUX.2-dev** (Mistral3 Small
text encoder, `guidance_embeds=True`, 56-block DiT, inner_dim 6144) had no
upstream path. Rather than wait on mflux#707, fusion-mlx self-implements it.

**What is new** (in `fusion_mlx/engines/flux2_dev/`, fusion-mlx-native code):

- `text_encoder.py` — `Mistral3TextEncoder`: a pure-MLX hand-ported Mistral3
  decoder (RMSNorm + GQA + RoPE theta 1e9 + SiLU MLP). Extracts hidden states
  at layers 9/18/27 (3 x 5120 = 15360 = `joint_attention_dim`). Attention
  uses `mx.fast.scaled_dot_product_attention` in float32 (matches the mflux
  `Qwen3VLAttention` pattern).
- `tokenizer.py` — Mistral tokenizer (from `diffusers/FLUX.2-dev-bnb-4bit`),
  wrapped in the mflux `LanguageTokenizer` `.tokenize(prompt, max_length)`
  interface. Downloads via `HF_ENDPOINT=https://hf-mirror.com`. **Critical**:
  forces `padding_side=right` (see NaN fix below).
- `weights.py` — loads the AITRADER 8-bit MLX DiT/VAE (sharded via
  `model.safetensors.index.json`, `nn.quantize` group_size=64 bits=8) and the
  Comfy-Org bf16 text-encoder single-file (sanitize strips `vision_tower`,
  `multi_modal_projector`, `tekken_model`; strips `model.` prefix).
- `variant.py` — `Flux2Dev(nn.Module)` wires mflux `Flux2Transformer`
  (dev overrides: 8 double + 48 single blocks, 48 heads, head_dim 128,
  `guidance_embeds=True`) + `Flux2VAE` + the new text encoder + tokenizer.
  `generate_image` mirrors `Flux2Klein` but passes a real `guidance` value
  (not `None`) to the transformer, because dev is non-distilled and uses
  guidance embedding. CFG blend runs when `guidance > 1.0`. A local
  `_DevModelConfig` dataclass supplies the attrs mflux `Config` reads
  (`num_train_steps`, `requires_sigma_shift`, `supports_guidance`).

**Reused unchanged** from mflux: `Flux2Transformer`, `Flux2VAE`,
`Flux2LatentCreator`, `Flux2PromptEncoder.encode_prompt` (duck-typed — accepts
any tokenizer/text_encoder with the right methods), `Config` + scheduler.

**NaN root cause + fix (#759 key bug):** the Mistral chat template defaults to
**left-padding** (pad token id=11 fills positions 0..314, real text at
315..511). Under causal attention, fully-masked pad query rows -> MLX
`scaled_dot_product_attention` returns NaN (even in float32) -> NaN leaks into
real positions via residual + next-layer causal key projection. mflux Qwen3
works because the Qwen tokenizer **right-pads** by default. Fix: force
`hf_tokenizer.padding_side = "right"` in `load_mistral_tokenizer` so real tokens
occupy positions 0..N. Verified end-to-end: prompt_embeds nan=0, all step noise
nan=0, decoded finite (min=-2.49 max=2.44). A regression test
(`test_mistral_tokenizer_forced_right_padding`) guards the static source.

**Variant routing:** `_infer_variant` detects `FLUX2-dev` / `flux2-dev` /
`AITRADER/FLUX2-dev-mlx-8bit` (dot-strip GOTCHA preserved) -> `flux2_dev` ->
`VARIANT_MAP["flux2_dev"]` = `("fusion_mlx.engines.flux2_dev.variant",
"Flux2Dev", "flux2_dev", 3.5)`. The native `_load()` branch (module_path
starts with `fusion_mlx.`) constructs `Flux2Dev(model_config=None,
model_path=..., quantize=...)`. The old fail-visible RuntimeError sentinel is
removed.

**Weight sources** (all via hf-mirror.com):

| Component | Repo | Format |
|---|---|---|
| DiT 8-bit + VAE | `AITRADER/FLUX2-dev-mlx-8bit` | mflux 8-bit MLX (32 B params) |
| Text encoder bf16 | `Comfy-Org/flux2-dev` | single safetensors (35.6 GB) |
| Tokenizer | `diffusers/FLUX.2-dev-bnb-4bit` | HF tokenizer files |

BFL `black-forest-labs/FLUX.2-dev` itself is gated; the re-hosted repos above
are open. The text encoder (30 pruned layers, 0-29) is loaded with
`num_hidden_layers=30`; extraction layers 9/18/27 are all present.

**Load verified:** DiT 737 keys (missing=0, unexpected=0), VAE 266 keys
(missing=0, unexpected=0), text encoder kept=272 dropped=223 (missing=0,
unexpected=0).

```bash
HF_ENDPOINT=https://hf-mirror.com hf download AITRADER/FLUX2-dev-mlx-8bit \
  --local-dir ~/.fusion-mlx/models/AITRADER-FLUX2-dev-mlx-8bit
echo '{"task":"text-to-image"}' > ~/.fusion-mlx/models/AITRADER-FLUX2-dev-mlx-8bit/configuration.json
fusion-mlx serve --model-dir ~/.fusion-mlx/models --port 11434
curl -s http://127.0.0.1:11434/v1/images/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"AITRADER-FLUX2-dev-mlx-8bit","prompt":"a photo of a cat","width":1024,"height":1024,"steps":20,"guidance":3.5}'
```

dev is a base (non-distilled) model: use `steps>=20` and `guidance=3.5`
(default). Fewer steps underconverge. Model load is heavy (~66 G unified
memory at 8-bit DiT + bf16 text encoder).

## Qwen-Image-2.1 Transparent RGBA PNG (self-implemented, 2026-09-26)

Upstream `mflux` PR#736 merged base Qwen-Image-2.1 (7.1B DiT + Qwen3-VL-8B
text encoder + 4-channel VAE) but **drops the alpha channel** in
`Qwen21VAE.decode` (`decoded[:, :3, :, :]` — the 4th channel carries edit-mask
signal, not image content). The RGBA transparent-output path (PR#741) is
**open/unmerged**. Rather than wait on mflux#741, fusion-mlx self-implements
transparent PNG output with mlx-serve `transparent:true` parity.

**What is new:**

- `fusion_mlx/engines/qwen_image_21/` — vendored mflux 0.20.0 PR#736 qwen21
  package (38 files, MIT). Self-imports rewritten to relative form; common
  deps (weight loading, config, tokenizer, qwen3_vl) resolve against the
  installed mflux-fusion 0.18.0, whose shared modules are byte-identical to
  0.20.0. Lint-excluded (upstream-derived, merge-churn avoidance, same as
  `patches/` and `engines/laya/`).
- `__init__.py` bootstrap patches `ModelConfig.qwen_image_21` +
  `AVAILABLE_MODELS["qwen-image-2.1"]` (priority 29, supports_guidance=True,
  requires_sigma_shift=True) at import, then re-exports `QwenImage21`.
- `Qwen21VAE.transparent_output` flag (default False). When true, `decode`
  keeps all 4 VAE output channels → `ImageUtil._numpy_to_pil` yields an RGBA
  PIL image → PNG save preserves alpha. Default false preserves upstream
  PR#736 behavior (alpha dropped, RGB output).
- `QwenImage21.generate_image(transparent=False)` sets the flag before
  `VAEUtil.decode`. `ImageGenEngine.generate` forces `output_format="PNG"`
  when `transparent=True` (JPEG/WebP have no alpha).
- `ImageGenerateRequest.transparent: bool` field. `transparent=True` on a
  non-Qwen-Image-2.1 backend returns HTTP 400 (no alpha channel).
- `_infer_variant` routes `qwen-image-2.1` / `qwen-2.1` / `qwen-image-21` →
  `qwen_image_21` BEFORE the generic `qwen-image` match. `QwenImage21Pipeline`
  added to `DIFFUSERS_PIPELINE_TASKS` so discovery classifies the HF repo as
  `image_gen` (ships `model_index.json`, no `configuration.json` task manifest).

**RGBA mechanism:** the VAE decoder `conv_out` has `out_channels=4`
(checkpoint key `decoder.conv_out.weight [4,144,3,3]`). The 4th channel is
the alpha mask. `Image.fromarray` on a 4-channel uint8 array creates an RGBA
PIL image; PNG format preserves it. This does NOT remove a background — use
the Qwen-Image-2.1 RGBA prompt convention (see
<https://github.com/QwenLM/Qwen-Image-2.1#transparent-image-generation-rgba>).

**Verified end-to-end** (M5 Max 128GB, Qwen/Qwen-Image-2.1 fp16 32GB,
512×512, 8 steps, subprocess mode): `transparent=True` → PNG color_type=6
(RGBA), alpha min=0 max=255 mean=153.7, 39.7% transparent pixels;
`transparent=False` (default) → PNG color_type=2 (RGB), no regression;
`transparent=True` on a non-qwen21 backend → HTTP 400.

```bash
HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen-Image-2.1 \
  --local-dir ~/.fusion-mlx/models/Qwen-Image-2.1
fusion-mlx serve --model-dir ~/.fusion-mlx/models --port 11434
curl -s http://127.0.0.1:11434/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image-2.1","prompt":"This is an RGBA image with transparency. A red apple. The image has alpha channel and the background is transparent.","width":1024,"height":1024,"steps":20,"guidance":4.0,"transparent":true}'
```

Qwen-Image-2.1 is a base (non-distilled) DiT: use `steps>=20` and
`guidance=4.0`. The full fp16 model is ~33 GB; set `FUSION_FLUX_QUANT=4` for
a 4-bit load (~9 GB) on constrained Macs (memory, not speed).

## Qwen-Image-2512 (native mflux, 2026-09)

`Qwen/Qwen-Image-2512` and `mlx-community/Qwen-Image-2512-4bit` are served
natively via the vendored mflux `QwenImage` pipeline (MMDiT architecture).
The `_infer_variant` function routes any model id containing `qwen-image`
(not `qwen-image-2.1` or `qwen-image-edit`) to the `qwen_image` variant.
Default 30 diffusion steps (the `#823` report — 4 steps was too few for
full-diffusion DiTs). Supports `negative_prompt` and img2img.

```bash
HF_ENDPOINT=https://hf-mirror.com hf download mlx-community/Qwen-Image-2512-4bit \
  --local-dir ~/.fusion-mlx/models/Qwen-Image-2512-4bit
fusion-mlx serve --model-dir ~/.fusion-mlx/models --port 11434
curl -s http://127.0.0.1:11434/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/Qwen-Image-2512-4bit","prompt":"a cute orange cat, watercolor style","width":512,"height":512,"steps":30,"guidance":4.0}'
```

## Flux-1.lite-8B-MLX Deep Optimization (2026-07-19)

**Performance** (M5 Max 128 GB / MLX 0.32 / Q4):

| Metric | Baseline | block compile fusion | mlx-mfa Metal attn | real ceiling |
|---|---|---|---|---|
| step/s (512×512×4 steps) | 1.83 | 1.96 | **1.88** | 1.88-2.03 |
| Metal peak | 10.8 GB | 10.6 GB | 10.5 GB | 10.5 GB |
| 256×256 real ceiling | - | - | - | 4.62 step/s |

bench.dpdns.org uploads: id 27 (1.97), id 30 (1.96), id 31 (1.88), id 32 (1.88 mlx-mfa).

**Landed optimizations:**

1. **Block compile fusion** (`joint_transformer_block.py` + `single_transformer_block.py`)
   - `_compiled_call = mx.compile(self._call_raw)` compiles the whole block, fusing
     AdaLN+attn+FFN submodules into one compiled unit, eliminating cross-`nn.Module`
     call breaks.
   - `to_out` list -> `to_out_0` named attribute (MLX nn.Module does not capture list
     attrs) + `flux_weight_mapping.py` maps `to_out.0` -> `to_out_0`.

2. **mlx-mfa Metal Flash Attention** (`attention_utils.py::compute_attention`)
   - `mlx_mfa.flash_attention` replaces `mx.fast.scaled_dot_product_attention`,
     targeting the M5 Neural Engine tile.
   - `has_nax: True` confirms the Metal kernel fires; landed but flat (1.88 vs 1.88
     step/s) since swapping only SDPA does not cover the RoPE + QKV projection bottleneck.

3. **Fused QKV+RoPE+attn single-op fusion** - shelved: Q4 weights use a packed
   `(out, in/8)` layout, and manual `mx.matmul`/`mx.addmm` breaks `quantized_matmul`
   encapsulation (ValueError). Kept `nn.Linear.__call__` on `quantized_matmul`; the
   whole-block `mx.compile` already fuses it.

**Bottleneck diagnosis:**

- 256 vs 512 ratio 2.48× (theoretical 4×) -> mixed bandwidth+compute bound.
- transformer 80% main bottleneck / encode_prompt 10% / VAE 10%.
- schnell has no CFG support (`supports_guidance=False`); `guidance=4.0` is inert,
  single-branch is already optimal.
- Shape jitter costs 21.4%: steady 512×512 = 1.90 step/s, mixed sizes drop to 1.56.
- **Real ceiling clarified**: 512×512 at 1.88 step/s (M5 Max Q4 + mlx-mfa Metal attn +
  dual-layer compile fusion) is the reasonable ceiling under the hardware+Q4+op-stack
  triple constraint.

**Key lessons:**

1. MLX Q4 quantized weights cannot be manually matmul'd (packed `(out, in/8)` layout,
   must go through `nn.Linear.__call__`'s `quantized_matmul`). All hand-written
   single-kernel fusion is infeasible on Q4 models.
2. Compiling 60+ blocks whole degrades generally (op-graph accumulation triggers Metal
   Command Buffer spray); dual-layer compile (per-block + transformer loop) is optimal.
3. mlx-mfa prebuilt path: local source + scikit-build-core + nanobind +
   `pip install -e --no-build-isolation` triggers the CMake build producing `_ext.so`,
   avoiding uncontrollable PyPI wheel build times.

## Kimi Delta Attention (KDA)

KDA-architecture models (Kimi Linear) run through mlx-lm's
`gated_delta_update` Metal kernel (`mlx_lm.models.kimi_linear`). The
in-repo FlashKDA port was removed: its Metal source was placeholder-only
(never compiled in this repo) and mlx-lm's kernel is the proven path.

## Docker

Multi-stage Dockerfile for deployment on Linux (CPU) or as a base image:

```bash
docker compose up
# or
docker build -t fusion-mlx .
docker run -p 11434:11434 -v ~/.fusion-mlx/models:/home/fusion/.fusion-mlx/models:ro fusion-mlx
```

## License

Apache-2.0

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0
- [fusion-mlx](https://github.com/dahai80/fusion-mlx) - Continuous batching and tiered KV caching
- [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX) - Speculative decoding, multi-modal, cloud routing
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding
- [DeepSpec (DSpark)](https://github.com/deepseek-ai/DeepSpec) - Lossless block speculative decoding
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app
