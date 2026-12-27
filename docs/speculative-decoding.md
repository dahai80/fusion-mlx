---
doc_id: fusion-mlx/guide/speculative-decoding
product: fusion-mlx
class: core
entry: service
doc_type: guide
title: { zh: "Speculative Decoding", en: "Speculative Decoding" }
audience: engineer
status: draft
version: 0.10.52
updated: 2026-11-07
owner: "@dahai"
source_of_truth:
  - docs/speculative-decoding.md
---

# Speculative Decoding

fusion-mlx ships **five speculative-decoding algorithms** — SuffixDecoding,
DFlash, DSpark, MTP, and VLM MTP — selectable per serve. This is the single
largest differentiator vs. Ollama / vLLM-mac, none of which ship a
spec-decode path. This document is the authoritative reference: which method to
pick, how to activate it, the architectural constraint that governs selection,
and the auto-router that automates the choice.

> **Status legend** — ✅ shipping and verified · 🧪 shipped but PoC / workload-gated · 🗺️ per-request routing is Phase B (boot-time `--spec-decode auto` landed; see [Auto-router](#auto-router-specroute)).

---

## Why speculative decoding

Speculative decoding trades a small amount of extra compute for a large
reduction in decode latency. A cheap **drafter** proposes K candidate tokens;
the target model verifies all K in a single forward pass. If the verifier
accepts `a` of them, you pay one forward pass but emit `a+1` tokens — a
speedup whenever `a` is high and the drafter is cheap.

The speedup is **workload-dependent**, not free:

| Workload | Typical speedup | Why |
|---|---|---|
| Tool calls / JSON / code edit | 3–5× | Highly repetitive token sequences — the drafter guesses whole spans |
| Long-document / RAG | 1.5–3× | Block drafters exploit repetition in the source text |
| Free-form chat / reasoning | ~1× | Low repetition; draft acceptance collapses, overhead dominates |
| Hostile (random / multilingual switches) | <1× possible | A naive drafter *regresses* — fusion-mlx gates these off (see [Pitfalls](#pitfalls)) |

**Pick a method only when the workload rewards it.** The auto-router below
encodes this judgment; manual selection should follow the same logic.

---

## Methods at a glance

| Method | Mechanism | Draft cost | Best workload | Status |
|---|---|---|---|---|
| **SuffixDecoding** (`suffix`) | Drafter-free suffix tree over already-generated tokens | None — no draft model | Tool calls, JSON, code edit | ✅ |
| **DFlash** (`ddtree`) | Block-diffusion drafter (arXiv 2410.04097), bound to a Qwen3.5/3.6 target | One drafter load at boot | Long-document / RAG | 🧪 |
| **DFlash2** (`dflash2`) | Block-diffusion drafter (z-lab `dflash` pkg, GDN conv + CandidateSelector), bound to a Qwen3.8 dense target; reads target hidden states at `target_layer_ids` | One drafter load at boot | Qwen3.8-27B dense, greedy + sampling | ✅ |
| **MTP** (`mtp`) | Model-native multi-token-prediction heads (Qwen3.5/3.6, DeepSeek-V4) via mlx-lm PR #990 | None — uses target's own heads | Any eligible model | ✅ |
| **DSpark** (`dspark`) | DeepSeek DeepSpec lossless block speculative decode, distribution-preserving rejection sampling | One converted draft load at boot | Qwen3 4B/8B/14B bf16 targets | 🧪 |
| **Inkling-2 DSpark** (`dspark`, `inkling2_loop` targets) | DSpark block drafter bound to Inkling-2 looped-architecture targets; greedy single-stream verify with MoE per-row batching for bit-greedy equality | Bundled `mtp.safetensors` auto-attaches; otherwise `model_settings.inkling2_dspark_path` | `inkling2_loop` checkpoints (Mini-4bit target / oQ4e-mtp drafter) | 🧪 |
| **VLM MTP** (`vlm-mtp`) | MTP drafter for vision-language models (`gemma4_assistant` drafter) | Drafter load | VLM generation | ✅ |

Canonical method names (the `method=` field in `speculative/registry.py`) are
shown in parentheses. CLI aliases are documented under [Activation](#activation).

### Inkling-2 targets (`inkling2_loop`)

Serving an Inkling-2 checkpoint routes to the DSpark method automatically
(`spec-route: family=inkling2_loop -> dspark`). Model-specific behavior:

- **Request scheduling**: DSpark owns prefill and decode for a request
  admitted alone, including long prompts. Requests queued together use the
  normal batch path and stay on it as the batch shrinks. Requests arriving
  after a DSpark session starts wait for that session to finish.
- **Drafter attach**: `*-oQ4e-mtp` checkpoints bundle `mtp.safetensors` — the
  drafter loads from it with no configuration. Checkpoints without a bundled
  drafter (e.g. Mini-4bit) cross-attach one via
  `model_settings.inkling2_dspark_path` (exact path, trailing slash matters).
- **oQ layout conversion**: oQ4e checkpoints store the oQ runtime layout; the
  engine converts once to the vendored layout on first load and caches the
  result under `~/.fusion-mlx/converted-inkling2/<hash>` (version-keyed —
  delete the directory after a fusion-mlx upgrade if the converter version
  changed).
- **Bit-greedy scope**: spec == plain greedy equality is verified on the
  Mini-4bit target (64/64 tokens). On oQ4e-mtp targets a ~0.04-logit
  Metal GEMM M-sensitivity perturbation can flip one near-tie (measured
  worst gap 0.038) — outputs may diverge by a token from the plain path.
- **Stand-downs**: TurboQuant KV is disabled for `inkling2_loop` (the
  CacheList KV layout is unsupported); KV dtype is pinned bf16; the model
  serves as a text LLM (the oQ vision tower is dropped, text-only).

---

## Activation

Speculative decoding is a **serve-time** setting. There are three activation
surfaces; the primary selector and the individual toggles are mutually aware.

### Primary selector

```bash
fusion-mlx serve --model <model> --spec-decode {none,mtp,dflash,dflash2,dspark}
```

`--spec-decode` picks **one** model-side method. `none` (default) disables all
model-side spec decode. The flag fails loud at boot if the model is ineligible
(e.g. `mtp` against a checkpoint without `mtp_num_hidden_layers >= 1`) so
misuse never silently falls back.

### Individual toggles

```bash
--suffix-decoding          # SuffixDecoding (drafter-free)
--enable-mtp               # native MTP (Qwen3.5/3.6 runtime)
--enable-dflash            # DFlash block-diffusion drafter
--enable-dflash2           # DFlash2 block-diffusion drafter (z-lab dflash pkg, Qwen3.8)
--enable-dspark            # DSpark lossless block spec-decode (serial mode)
```

#### MTP chain-of-K (`--mtp-chain-k`)

The native MTP path (`--spec-decode mtp`) defaults to K=1 (one draft token
verified alongside the bonus token — the +86% winner from PR #965). Opt-in
to an autoregressive draft chain with `--mtp-chain-k 2`:

```bash
fusion-mlx serve mlx-community/Qwen3.8-27B-4bit \
  --spec-decode mtp --mtp-sidecar mlx-community/Qwen3.8-27B-MTP-4bit \
  --mtp-chain-k 2 --port 11434 --text-only
```

K=2 drafts 2 tokens serially off the head's hidden state and verifies 3
positions in one backbone forward, amortizing one weight read over ~3
tokens instead of ~1.8. On the hybrid GDN architecture (Qwen3.8-27B: 48
GatedDeltaNet + 16 full-attention layers), correct partial-accept rollback
requires per-position SSM snapshots: the patched `GatedDeltaNet.__call__`
processes the draft chunk position-by-position when D>1 and stores
`(conv, ssm)` after each draft position on `cache.rollback_state_list`; on
a partial accept r, `rollback_state_list[r-1]` restores the recurrent state
(exact, not approximate). K=1 is unchanged (single snapshot, no list).

Measured on Qwen3.8-27B-4bit (text-only, greedy temp=0, median of 5 ×
200-token continuations):

| config | tok/s | vs stock | vs K=1 |
|---|---|---|---|
| stock (no spec) | 30.2 | — | — |
| MTP K=1 | 37.5 | +24% | — |
| MTP K=2 | 49.6 | +64% | +32% |

K=2 accept rate is 33-68% per request (lower than K=1's ~90% — two drafts
must both be right for full accept), but a partial accept (r=1) still
yields 2 tokens/forward, so the net speedup is positive. K=2 output is
token-for-token identical to K=1 (lossless vs the shipped path) on all
tested prompts; the known hybrid-model temp=0 numerical divergence vs the
plain greedy path (documented above for DFlash2, same argmax-flip
mechanism) is inherited unchanged from K=1. K>2 is deferred to Phase B.

Text-only serve path only — the VLM serve path blocks MTP
(`VLMModelAdapter` has no `mtp_forward` surface).

### Method-specific knobs

| Flag | Default | Purpose |
|---|---|---|
| `--suffix-max-draft` | 8 | Max draft tokens per verify step (SuffixDecoding). Verify cost grows linearly. |
| `--dflash-drafter-path` | empty | Override the per-alias DFlash drafter HF path; empty = use the registry binding. |
| `--dflash2-drafter-path` | empty | Path/HF-id to the DFlash2 draft model (e.g. `z-lab/Qwen3.8-27B-DFlash2` or a local dir). Required with `--enable-dflash2` / `--spec-decode dflash2`. |
| `--dflash2-block-size` | 5 | Block size (draft tokens per verify step). **Must be ≤ 5** for MLX quantized targets — larger verify widths are matmul-inefficient on quantized weights. The official draft config uses 8; we cap at 5. |
| `--dflash2-draft-bits` | 4 | Draft quantization (4 or 8; `none` via model_settings = bf16 draft). The draft is bandwidth-bound in propose — 4-bit halves its weight traffic with no measurable acceptance loss (official z-lab MLX quickstart default). Measured on M5 Max / Qwen3.8-27B-4bit: draft step 18.4ms → 7.7ms, acceptance 2.58 → 2.63. |
| `--dspark-drafter-path` | — | Path to a converted MLX DSpark draft (from `dspark-metal-convert`). Required with `--enable-dspark`. |
| `--dspark-draft-quant-bits` | 8 | Draft quantization bits; lower = faster drafter, lower acceptance. |
| `--vlm-dev` | off | [.dev/experimental] Enable multimodal (image) input on the DSpark server's `/v1/chat/completions`. Only takes effect under `--enable-dspark` with a `qwen3_vl` target; images are dropped (with a warning) otherwise. Also set via `DSPARK_VLM_DEV=1`. |
| `--force-spec-decode` | off | Override the eligibility/auto-disable gates. Mutually exclusive with `--no-spec-decode`. |
| `--no-spec-decode` | off | Hard-disable all spec decode for this serve. Mutually exclusive with `--force-spec-decode`. |

### Per-model config

In per-model settings (`docs/config-reference.md` → Per-Model Settings):

```python
{
    "specprefill_enabled": false,   # speculative prefill
    "dflash_enabled": false,        # DFlash speculative decoding
    "mtp_enabled": false,           # native MTP (Qwen3.5/3.6, DeepSeek-V4)
    "vlm_mtp_enabled": false,       # VLM MTP with gemma4_assistant drafter
    "dflash2_draft_bits": 4         # 4/8 quantized draft; null = bf16 draft
}
```

These mirror the CLI toggles and let you enable a method for one model without
passing the flag every serve.

---

## Method selection guide

Use this when picking manually. The [auto-router](#auto-router-specroute)
automates the same logic.

```
Is the model a VLM with a gemma4_assistant drafter available?
  → VLM MTP (vlm-mtp)

Does the model expose native MTP heads (mtp_num_hidden_layers >= 1)?
  → MTP (mtp)            # no draft-model load, good quality

Is the workload long-document / RAG (≥ ~4k prompt tokens)?
  → DFlash (ddtree)      # block drafter exploits source-text repetition

Is the workload tool-call / JSON / code-edit (high token repetition)?
  → SuffixDecoding (suffix)  # drafter-free, ~zero overhead when it misses

Is the target Qwen3 4B/8B/14B bf16 with a converted DSpark draft?
  → DSpark (dspark)      # lossless; serial single-user mode

Is the target an inkling2_loop checkpoint (Inkling-2)?
  → DSpark (dspark)      # drafter auto-attaches from bundled mtp.safetensors
                         #   (or model_settings.inkling2_dspark_path); oQ4e-mtp
                         #   checkpoints are layout-converted once on first load

Is the target Qwen3.8 dense (e.g. Qwen3.8-27B-4bit) with a DFlash2 draft?
  → DFlash2 (dflash2)    # block-diffusion, reads target hidden states;
                         #   2.47× speedup, accept avg 3.56 (real 27B-4bit)

Otherwise / free-form chat
  → none                 # spec decode overhead not worth it
```

The single most important question is **workload, not capability**. Enabling
SuffixDecoding on free-form chat costs ~1× (no regression — its D1-match gate
self-disables), but enabling DFlash/DSpark on free-form chat pays a draft-model
load and a verify overhead for ~no gain. Match the method to the traffic.

### Workload performance baselines (2026-09-17 flag audit)

Measured on Apple Silicon (M5 Max), median of 6, `max_tokens=256`,
`temperature=0`, free-generation short-context prompts (no reusable
prefix). Raw JSON: `benchmarks/reports/spec_decode_flags_20260917.json`.

| Flag | Model | OFF tok/s | ON tok/s | Δ | Acceptance | Free-gen verdict |
|---|---|---|---|---|---|---|
| N-gram | Qwen3.5-4B-4bit | 28.06 | 27.11 | -3.4% | n/a | neutral; default ON retained |
| DFlash2 | Qwen3.8-27B-4bit | 30.73 | 29.62 | -3.6% | draft accepts → ct>256 | neutral (short ctx); gains on long/repeated |
| **Eagle3** | Llama-3.1-8B-4bit | 104.84 | 46.05 | **-56%** | **0–6.7%** | **severe regression** |
| DSpark | Qwen3-8B-bf16 | 31.48 | 53.30 | **+69% (1.69×)** | 2.4–5.2 (mean 3.65) | **only positive gain** |
| MTP | — | — | — | BLOCKED | — | no compatible safetensors sidecar checkpoint |

> ⚠️ **Eagle3 free-generation warning**: Eagle3 shows a **-56% tok/s
> regression** on free-form / open-ended generation (draft acceptance
> 0–6.7%, every draft forward is pure overhead). **Do not enable Eagle3
> for free generation, creative writing, or open-ended chat.** Eagle3 is
> only appropriate for **high-acceptance distributions** — dialogue with
> strong prefix reuse, code completion, templated fill-in — where the
> one-layer drafter can exploit the target's hidden-state continuity.
> For free generation use DSpark (the only positive-gain flag) or leave
> spec decode off.

**Scenario recommendations**:

| Workload | Recommended flag | Reason |
|---|---|---|
| Free generation / creative / open-ended | none, or DSpark | Eagle3/DFlash2/N-gram all neutral-to-negative; DSpark is the only positive |
| Multi-turn dialogue / repeated prefix | N-gram (default ON) | low overhead, prefix reuse pays off |
| Long-document / RAG (≥4k prompt) | DFlash2 | block drafter exploits source-text repetition |
| Code completion / tool-call / JSON | SuffixDecoding | drafter-free, self-disables on miss |
| Qwen3 bf16 high-throughput serve | DSpark | +69%, lossless, stable acceptance |
| Eagle3-compatible high-acceptance chat | Eagle3 | only when acceptance is demonstrably high; benchmark OFF-vs-ON first |

---

## The boot-time loading constraint

> This is the architectural fact that governs all spec-decode selection.

**Speculative-decoding methods load their state at boot time.** DFlash and
DSpark load a draft model; MTP requires a checkpoint converted through the PR
#990 `sanitize()` path that preserves `mtp.*` weights; SuffixDecoding builds
its suffix tree as tokens stream. Once a serve is up, the active method's
state is fixed for that serve's lifetime.

Consequences:

- **Selection happens at serve start, not per request.** You cannot, today,
  route request A to DFlash and request B to MTP within one running serve —
  that would require loading (or hot-swapping) draft state mid-flight.
- **Per-request cross-method routing is engine work, not a flag.**
  Boot-time `--spec-decode auto` *is* shipping — it picks `mtp` vs `suffix`
  from the model's shape at startup (see [Auto-router](#auto-router-specroute)).
  What is Phase B is *per-request* routing: switching method per request
  without a draft reload, which needs the engine refactor above.
- **Runtime tuning is already per-request.** Within the *active* method, the
  scheduler's adaptive gating (below) pauses/resumes spec decode per request
  based on observed acceptance. That is gating, not cross-method routing.

If your workload spans categories (e.g. a mix of free-form chat and tool
calls), run the method that matches the *dominant* traffic and let the
adaptive gate disable it on the hostile minority.

---

## Adaptive gating (runtime)

Within the active method, `scheduler/spec_decode.py` does per-request
**hysteresis** so a method that starts failing doesn't drag throughput down:

- Each spec step records its acceptance (`record_accepted(n_accepted, K)`).
- A sliding window (`SPEC_ADAPTIVE_WINDOW`, default 20, env
  `FUSION_SPEC_ADAPTIVE_WINDOW`) tracks the recent acceptance rate.
- If the windowed rate drops below `SPEC_MIN_ACCEPT_RATE` (default 0.05, env
  `FUSION_SPEC_MIN_ACCEPT_RATE`), the method is **paused** (`_spec_paused`)
  — subsequent steps decode without spec.
- **Phase-2 fix: the resume path.** Previously pause was a dead end — once
  paused, `should_speculate()` always returned False, so no drafts ran and
  `record_accepted()` never fired again, so the method could never
  un-pause. The fix adds a periodic **re-probe**: while paused,
  `should_speculate()` lets one spec step through every
  `SPEC_RESUME_CHECK_INTERVAL` steps (default 10, env
  `FUSION_SPEC_RESUME_CHECK_INTERVAL`). The re-probe step produces a fresh
  acceptance sample; after ≥3 probe samples, if the probe rate has recovered
  to ≥ `SPEC_MIN_ACCEPT_RATE` the method **resumes**, otherwise it stays
  paused and clears the probe set to re-sample.
- This is automatic and free; no flag required.

This gating is what makes SuffixDecoding safe to leave on by default for
agent workloads: on hostile inputs its D1-match gate and the scheduler's
pause/re-probe hysteresis combine to fall back to plain decode, so it never
regresses below baseline.

### Real-model verification (2026-08-23)

Verified on Eagle3 + Llama-3.1-8B-Instruct-4bit with forced-pause params
(`FUSION_SPEC_MIN_ACCEPT_RATE=0.5 FUSION_SPEC_ADAPTIVE_WINDOW=10
FUSION_SPEC_RESUME_CHECK_INTERVAL=3`): `PAUSING` fires at ~step 10 when the
windowed rate crosses the threshold; `paused re-probe` fires every 3 paused
steps (the dead-code fix is live); `STAYING PAUSED` repeats correctly while
the probe rate stays below threshold. At the natural 0.05 threshold with
~20% acceptance, `paused` never flips — correct, the threshold is never
crossed.

---

## Auto-router (`--spec-route`)

`fusion_mlx/speculative/auto_router.py` provides `SpecAutoRouter` — a
**deterministic, pure-Python** decision function that picks a spec-decode
method from cheap signals at request-setup time:

- `prompt_token_count` — long prompts route to DFlash.
- `has_mtp` — model-native MTP wins when available (no draft load).
- `recent_accept_rate` — hysteresis against the previous request's acceptance.
- `current_method` / `available` — the registry's config-enabled methods.

The router never invokes a model forward pass; same inputs always yield the
same method, so the whole decision table is unit-tested
(`tests/unit/test_spec_auto_router.py`).

### Decision order (`SpecAutoRouter.decide`)

1. **Abandon** a clearly-failing current method (`acceptance < abandon_accept`,
   default 0.20) — drop it and exclude it from immediate re-selection.
2. **Hysteresis** — keep the current method if it's working
   (`acceptance >= keep_accept`, default 0.40) to avoid thrashing.
3. **Long-context** — prompts ≥ `long_doc_threshold` (default 4096 tokens)
   route to DFlash.
4. **Model-native MTP** when the model exposes MTP heads.
5. **SuffixDecoding** as the cheapest default (its D1-match gate self-disables
   on hostile input, so it never regresses below baseline).
6. Degenerate fallback — anything still available, else the n-gram sentinel.

Thresholds are public dataclass fields, tunable without touching decision
code.

### API

```python
from fusion_mlx.speculative.auto_router import (
    SpecAutoRouter,
    RouteSignals,
    auto_route,
    available_methods,
)

router = SpecAutoRouter(long_doc_threshold=4096, abandon_accept=0.20, keep_accept=0.40)
method = router.decide(RouteSignals(
    prompt_token_count=8192,
    has_mtp=False,
    recent_accept_rate=0.55,
    current_method="suffix",
    available=available_methods(),   # registry methods that are config-enabled
))
# → "ddtree"  (long doc, current method working but long-doc rule overrides)
```

`available_methods()` reads the spec-decode registry and returns only methods
that are both registered and config-enabled, so the router never recommends a
method the serve can't actually provide.

### Status: ✅ boot-time auto landed · 🗺️ per-request routing is Phase B

The router is a **ready-to-call library** with full unit coverage, and
**boot-time CLI wiring has landed** via `--spec-decode auto`: at startup
`resolve_spec_auto()` inspects the model's config and picks a zero-config
method — `mtp` for MTP-eligible Qwen3.5/3.6 checkpoints (`model_type` ∈
{`qwen3_5`, `qwen3_5_moe`, `gemma4_unified`} with `mtp_num_hidden_layers ≥ 1`),
`suffix` (n-gram) otherwise. Drafter-backed methods (dflash/dspark) stay
operator-selected; auto does not duplicate their drafter-binding and
eligibility checks.

```bash
fusion-mlx serve --spec-decode auto --model mlx-community/Qwen3.5-9B-4bit
# → Spec-decode: auto → suffix (n-gram suffix decoding (safe default, ...))
```

What remains Phase B is **per-request routing** — selecting the method per
request based on prompt length and observed acceptance rate, *without* a
draft-model reload. The [boot-time loading constraint](#the-boot-time-loading-constraint)
means a running serve cannot today hot-swap draft state per request; that
engine refactor (lazy draft load where methods don't overlap, or multi-method
resident state) is Phase B. `available_methods()` and `SpecAutoRouter.decide`
remain usable from the admin panel, tests, and per-model settings.

---

## Pitfalls

- **Hybrid recurrent models auto-disable spec decode.** Qwen3.5/3.6
  (GatedDeltaNet), Granite4, Mamba/Jamba/RWKV ship with spec decode
  auto-gated off because verifying speculative tokens against a recurrent
  state corrupts output. `--force-spec-decode` overrides this — only do so if
  you have verified coherence on your specific model.
- **Earlier benchmark figures were spec-corrupted.** README figures showing
  ~29.8 tok/s (single) and ~36 tok/s (concurrent) on Qwen3.6-27B were
  measured with spec decode enabled against a hybrid model — the output was
  incoherent and the speed was not real. Coherent ceiling for that model is
  ~18.5 tok/s. See `docs/config-reference.md` and the README Performance note.
- **`mtp` requires a converted checkpoint.** Passing `--spec-decode mtp`
  against an unconverted checkpoint fails at boot (loud, not silent). Convert
  via the PR #990 `sanitize()` path that preserves `mtp.*` weights.
- **DSpark is serial single-user mode.** `--enable-dspark` early-forks the
  serve path into a dedicated single-user-serial server (like audio mode) —
  it does not participate in continuous batching.
- **DFlash/DSpark draft loads cost memory.** Budget for the draft model in
  addition to the target; on memory-constrained machines prefer
  SuffixDecoding (drafter-free) or MTP (uses the target's own heads).
- **DFlash2 temp=0 output can diverge from non-spec greedy (one flip, not
  token loss).** A/B (2026-09-13, Qwen3.8-27B-4bit, temp=0): outputs match
  byte-for-byte up to the first divergence, then split into two internally
  fluent greedy chains. Root cause is numerical, not accounting: verify
  feeds the draft block `[D1..DK]` as one batched forward while the regular
  path steps one token at a time — chunked linear-attention recurrence and
  different GEMM shapes round differently, so argmax can flip at near-ties.
  Verified NOT emission loss: `StreamingDetokenizer.last_segment` is
  documented as "text since the last access" (cumulative, offset-tracked),
  so `_emit_spec_tokens`'s add-K-then-read-once pattern does not drop
  segments; verify bonus indexing (`resample_idx = n_accepted - 1`) and the
  hybrid snapshot/trim rollback were re-audited and are consistent. There is
  no code fix that removes this divergence without sequential per-token
  verify (which would eliminate the speedup). Practical guidance: at
  temp=0 treat spec output as a different-but-valid greedy chain; do not
  use spec decode when bit-exact reproducibility vs the plain path is
  required.

---

## Eagle3 (`eagle3`)

Eagle3 is a draft-model speculative decoder: a small one-layer drafter
reads the target model's multi-layer hidden states (captured at fixed
`capture_layers=[8,16,31]`) projected through `Eagle3Model.fc` (a
`Linear(3 * target_hidden_size, hidden_size)`), and proposes K draft tokens
the target verifies in one forward pass. fusion-mlx ships a custom
MLX-native Eagle3 model (`fusion_mlx/speculative/eagle3/`) instead of
`mlx_lm.load()`, which fails on Eagle3's non-standard weight keys.

### Activation

```bash
FUSION_SPEC_METHOD=eagle3 fusion-mlx serve --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
```

Optional env knobs:

| Env | Default | Purpose |
|---|---|---|
| `FUSION_SPEC_METHOD` | `draft_model` | Selects `eagle3` vs the legacy draft-model path. |
| `FUSION_EAGLE3_DRAFT_MODEL` | `llama3.1-8b` | Draft registry key (`llama3.1-8b`, `qwen3-8b`). |
| `FUSION_EAGLE3_DRAFT_TOKENS` | `5` | K — draft tokens per verify step. |
| `FUSION_EAGLE3_DRAFT_TEMP` | `0.1` | Draft sampler temperature. A small temp (Phase-2 item 4) helps the draft distribution match the target's, improving acceptance vs greedy argmax (`0.0`). |

### Phase-2 hardening (PR #609)

Four items, all real-model verified on Eagle3 + Llama-3.1-8B-Instruct-4bit:

1. **Multi-layer hidden capture** — `HiddenStateCapture` grabs target
   hidden states at layers `[8,16,31]`, concatenated and projected via
   `fc`. Already implemented; verified `hidden_capture installed
   layers=[8, 16, 31]` in the real-model log.
2. **Family compatibility guard** — `Eagle3Speculator.is_compatible()` does
   case-insensitive substring matching on `_FAMILY_MATCHERS` (llama3/qwen3),
   including the local-path basename, and **disables spec decode** if the
   loaded target's family doesn't match the draft's (e.g. EAGLE3-LLaMA3
   against a Qwen target would produce silent garbage drafts). Verified
   `family=llama3 incompatible_block=False` for the matched Llama3 target.
3. **Adaptive pause/resume** — see [Adaptive gating](#adaptive-gating-runtime).
   The resume-path dead-code fix is the core change.
4. **Draft temperature** — default `0.0`→`0.1` (`FUSION_EAGLE3_DRAFT_TEMP`);
   surfaced in the "draft model enabled" log line.

### Code map

- `fusion_mlx/speculative/eagle3/speculator.py` — `Eagle3Speculator`,
  `is_compatible`, `Eagle3DraftConfig`
- `fusion_mlx/speculative/eagle3/model.py` — `Eagle3Model`, weight loading
  (`safe_open` keys iteration)
- `fusion_mlx/speculative/hidden_capture.py` — `HiddenStateCapture`
- `fusion_mlx/engine_core.py` — spec-init block (`_init_draft`), compat guard
- `fusion_mlx/scheduler/spec_decode.py` — `SpecDecodeState`, pause/re-probe
- `tests/unit/test_eagle3_compatibility.py` — 7 family-match tests
- `tests/unit/test_spec_decode_adaptive.py` — 7 pause/resume tests

---

## DFlash2 (block-diffusion, z-lab `dflash` pkg)

DFlash2 is the second-generation block-diffusion speculative decoder from
z-lab (PyPI `dflash==0.1.0`). A single draft forward predicts a whole
**block** of candidate tokens; a lightweight `CandidateSelector` traces one
coherent path through them, and two-tap grouped-dynamic convolutions
(`GroupedDynamicCausalConv` / GDN) keep the draft from decaying across the
block. The draft reads the target model's hidden states at fixed
`target_layer_ids` (e.g. `[5, 19, 33, 47, 61]` for the 27B draft), so it is
quality-matched to the target — not a separate small model.

Unlike DFlash v1 and DSpark, DFlash2 does **not** fork a dedicated server. It
loads in-place via `BatchedEngine`'s load branch and participates in normal
continuous batching as a self-contained generator.

### Activation

```bash
fusion-mlx serve --model qwen3.8-27b-4bit \
  --enable-dflash2 \
  --dflash2-drafter-path /path/to/Qwen3.8-27B-DFlash2 \
  --dflash2-block-size 5
# or
fusion-mlx serve --model qwen3.8-27b-4bit --spec-decode dflash2 \
  --dflash2-drafter-path z-lab/Qwen3.8-27B-DFlash2
```

### Constraints

- **Target family**: `qwen3_8` dense (non-MoE). The auto-router routes the
  `qwen3_8` family to `dflash2` first, with a `suffix` (n-gram) fallback.
- **block_size ≤ 5** for MLX quantized targets. The official draft config
  ships `block_size=8`; larger verify widths are matmul-inefficient on
  quantized weights, so fusion-mlx caps at 5. `load_runtime` rejects
  `block_size > 5`.
- **Drafter path**: a local directory (e.g. `~/.fusion-mlx/models/Qwen3.8-27B-DFlash2`)
  or an HF repo id. The bridge short-circuits `huggingface_hub.snapshot_download`
  for local dirs so drafts load from disk (no re-download, honors the
  hf-mirror workflow). Requires `dflash` extra: `pip install 'fusion-mlx[dflash2]'`.

### Real-model validation (2026-08-21)

Target `Qwen3.8-27B-4bit` + draft `Qwen3.8-27B-DFlash2`, `block_size=5`,
greedy (`temperature=0`), prompt "The capital of France is", 64 tokens:

| Metric | Value |
|---|---|
| Throughput | **52.3 tok/s** (18 verify steps, 1.22s) |
| Baseline (target greedy, no spec) | 21.2 tok/s (3.02s) |
| Speedup | **2.47×** |
| Accept length (avg per verify step) | **3.556** (range 1–5) |
| Lossless | **PASS** — tail tokens identical to baseline from index 1; decoded content matches (only first-token leading-space differs, a dflash detokenizer join-space artifact) |

Memory: target + draft in-place load (~15 GB target + ~3.7 GB draft); M5 Max
64 GB OK. No forked server.

### Code map

- `fusion_mlx/speculative/dflash2/` — bridge package (`runtime.py`, `eligibility.py`, `engine/generator.py`)
- `fusion_mlx/scheduler/spec_decode.py` — `dflash2_spec_step`, `DFlash2SpecState`
- `fusion_mlx/speculative/auto_router.py` — `METHOD_DFLASH2`, `qwen3_8` routing
- `fusion_mlx/engines/batched.py` — in-place DFlash2 load branch
- `tests/unit/test_dflash2_{eligibility,runtime,integration}.py` — 27 tests

---

## Multi-candidate quota acceptance (#2105, MTP chain root)

Opt-in extension of the sampled MTP chain verify cycle: at chain position 0 the
verify step checks `b` candidates instead of one — the chain root `d0` plus
`b-1` sibling candidates drawn i.i.d. from the same draft law — under a
shared-quota acceptance rule that is distribution-exact (emitted token law is
exactly the target law, not approximately).

- Rule (from the QuotaAccept algorithm sketch, arXiv 2612.31275; implemented
  from the sketch, no reference code consulted): thresholds `D_1 > ... > D_b`
  solve `phi(D_j) = x + D_{j+1}` with `phi(D) = sum_y (D q(y) - p(y))_+`,
  `D_{b+1} = 0`, `D_1 - D_2 = 1`; check `j` accepts candidate `y` with
  probability `min{1, (r(y) - D_{j+1})_+ / (D_j - D_{j+1})}` (`r = p/q`); on
  all-reject the emitted token is drawn from `(p - D_1 q)_+` (total mass equals
  the all-reject probability `x`). `b=1` degenerates to standard rejection.
- Chain semantics: positions `1..K-1` keep the standard sequential rule. A
  sibling/fallback win at position 0 ends the cycle there (the drafted chain
  below `d0` is stale; rollback trims the whole chain block). Only a `d0` win
  continues the chain.
- Greedy paths never touch the rule (the `draft=1, T=0` bit-parity guarantee
  is structurally preserved). `b=1` off-gate behavior is byte-identical to the
  pre-existing cycle.
- Knobs: `FUSION_MLX_QUOTA_ACCEPT=1` (off by default), `FUSION_MLX_QUOTA_BRANCHES`
  (2..8, default 3).
- Module: `fusion_mlx/speculative/quota_accept.py` (host-side float64 decision
  math); exactness pinned by `tests/unit/test_quota_accept_2105.py` (TVD vs
  the target law on uniform and peaked random laws); integration tests in
  `tests/unit/test_mtp_greedy_verify_path.py`.

---

## Reference

- `fusion_mlx/speculative/registry.py` — method registry, canonical names and aliases
- `fusion_mlx/speculative/auto_router.py` — `SpecAutoRouter`, `RouteSignals`, `available_methods`
- `fusion_mlx/scheduler/spec_decode.py` — adaptive pause/resume hysteresis, `SPEC_MIN_ACCEPT_RATE`, `DraftStats`
- `tests/unit/test_spec_auto_router.py` — full decision-table coverage
- `tests/unit/test_dflash2_*.py` — DFlash2 bridge + integration tests
- `docs/cli-reference.md` — `serve` flags, including all spec-decode toggles
- `docs/config-reference.md` — per-model spec settings
