---
doc_id: fusion-mlx/changelog
product: fusion-mlx
class: core
entry: service
doc_type: changelog
title: { zh: "变更日志", en: "Changelog" }
audience: engineer
status: draft
version: 0.10.103
updated: 2027-01-01
owner: "@dahai"
source_of_truth:
  - CHANGELOG.md
---

## Unreleased

- The vendored Qwen4 model now packs its QSA index by default, halving index storage while retaining partial-block rewind. Existing prefixes will be cold on the first run under the new cache identity (#2180).

- Batched text chat accepts an optional versioned `kv_branch` eviction hint for private memory-only full KV caches. Set `FUSION_MLX_BRANCH_RETENTION=0` to restore LRU; omit the hint to restore response caching. Non-streaming batched generation now passes the resolved tenant to the core as streaming already does.
- `FUSION_MLX_BATCH_BF16_STORE=1` batches storage views for plain BF16 KV pairs in memory-only hot stores. Unset it to restore per-tensor extraction.

## [0.10.103] - 2027-01-01 — idle-page-churn fix, prefix-reuse observability, two-zone attention

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Route-snapshot SeqLock writes are skipped when the routing scalars are unchanged (#2189): an idle server no longer re-dirties the shared mmap page 20x/s; readers may observe a stable `seq`/`monotonic_ns` while the payload is unchanged | on | `FUSION_MLX_ROUTE_SNAPSHOT=off` disables the publisher entirely |
| Prefix-reuse loss under a small `hot_cache_max_size` is now loud (#2188): rate-limited INFO on hot-cache eviction naming the cap, WARNING when a prefix match has zero resident block data, startup estimate of resident blocks/tokens per prefix chain. Eviction order (plain LRU) is unchanged | on | n/a (observability only) |
| `start.sh` resolves the API key from the Keychain by default (#2176): after #770 cleared plaintext from `settings.json`, every restart regenerated a first-run key instead of reusing the stored one (observed as ~5k gateway 401s/day) | on | `FUSION_KEYCHAIN=off` |

### Added
- Two-zone attention with chunked online softmax (#2184).
- EvolvingInfra P0 loss ledger (#2185): per-request admission accounting and evicted-prefix refetch accounting; the evicted-refetch ledger is exposed over `/metrics` and `/admin/api/stats` (#2186).
- Resident KV byte budget for the paged prefix cache (#2171) with a `resident_kv_budget` gate bench script (#2173).
- Bounded branch-prefix retention for private full-KV hot caches behind the optional `kv_branch` request hint (#2165); batched BF16 store-view batching under `FUSION_MLX_BATCH_BF16_STORE=1`.
- Training-manifest verification at verified adapter load (provenance).
- Incremental ASR partials over WebSocket for voice clients (#2177).

### Fixed
- The route-snapshot publisher no longer dirties the shared mmap page when no routing scalar changed (#2189): an idle server previously re-wrote the SeqLock snapshot every 50ms, which kernel writeback counted as ~137GB of file-backed dirty traffic over 8h and caused system-wide IO stalls.
- Prefix hits under a small hot-cache cap silently degraded to full re-prefill (#2188): `fetch_cache` counted hits while `reconstruct_cache` found no resident block data and truncated to zero; the path is now observable and an undersized cap announces itself at startup and on every eviction.
- Resume checkpoints referenced by path are resolved (#2181) and load on the engine executor thread instead of blocking the event loop.
- The decode burst budget starts before the first step (#2174) — the first-step burst was previously unaccounted.
- The audio request-time gate fallout is retired (Option B, #2179); the benchmark probe defaults to an ephemeral port (#2178).
- Boundary capture is deferred under concurrency with idempotent mounting (#2162); headroom checks restore the real KVCache (#2168).
- Qwen4 QSA index is packed as a single full-width lane, halving index storage while retaining partial-block rewind (#2180); existing prefixes are cold on the first run under the new cache identity.

## [0.10.102] - 2026-12-28 — single-instance lock, memory-aware TurboQuant, batch-decode sync removal

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Server single-instance lock (#2145): a running server holds an exclusive flock on `~/.fusion-mlx/server.lock`; a second server process fails to start instead of silently corrupting `settings.json`, and settings writes from a *marked* server are refused while another live server holds the lock (CLI writes unaffected) | on | remove the lock file between starts (stale holders are adopted automatically) |
| TurboQuant KV auto-enable is memory-pressure aware (#2139): auto-enable stands down unless the fp16 KV footprint at full context is a meaningful fraction of available memory; explicit `model_settings.turboquant_kv_enabled` / `--kv-cache-turboquant` still win in both directions | auto-gated | set `turboquant_kv_enabled=true` explicitly |
| TurboQuant early conversion is skipped when the process is at/above the soft memory limit (#2152): prefill stays fp16 instead of risking a jetsam kill inside the conversion spike; the decision is per-request and final | on | n/a (safety gate) |

### Added
- Server single-instance lock (#2145): `flock(LOCK_EX|LOCK_NB)` on `~/.fusion-mlx/server.lock` held for the process lifetime, acquired at the uvicorn dispatch chokepoint; stale (dead-pid) holders are adopted; settings writers refuse to run from a marked server while another live server holds the lock — closes the concurrent-server `settings.json` api_key-drift corruption window.
- Rejected-key diagnostics (#2148): both inference and management auth rejections log `key_hash_prefix=<sha256[:8]>` of the presented key (never the raw key), so a credential-contract mismatch is diagnosable from logs alone.

### Fixed
- TurboQuant KV batch decode no longer pays one host round-trip per layer per step (#2132): `BatchTurboQuantKVCache` keeps a Python-side offset mirror read by `update_and_fetch`/`make_mask` (B>1), removing the per-layer `offset.max().item()` GPU syncs that serialized multirow steps; the B=1 fast path is unchanged.
- Mixed-prefill decline reasons now report `turboquant` for auto-enabled TurboQuant (#2139 residual): the labeler reads the live scheduler attribute instead of the CLI flag, which stays False after auto-enable.
- The streaming-detokenizer CI fixture tries the local HF cache first (`local_files_only=True`) before any network fetch, and the scheduler's boundary-snapshot writer thread is joined on `deep_reset` (#2143) — removes the llm-shard >600s fixture-setup hangs and the leaked per-scheduler writer threads.

## [0.10.101] - 2026-12-27 — pause-and-recompute metrics, quota acceptance (opt-in)

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Execution-plane pause-and-partial-recompute under memory pressure (#2111): when enabled, a prefill-OOM allocation pauses a running row with a rebuildable boundary snapshot instead of killing it; the row resumes with tail-only recompute once pressure clears | off (`FUSION_MLX_PAUSE_RECOMPUTE=1` to enable) | unset the env var |
| Multi-candidate quota acceptance at the MTP chain root (#2105): when enabled, the sampled chain verify cycle checks `b` candidates at position 0 under a distribution-exact shared-quota rule | off (`FUSION_MLX_QUOTA_ACCEPT=1` to enable) | unset the env var |

### Added
- Execution-plane pause-and-partial-recompute under memory pressure (#2111, opt-in via env `FUSION_MLX_PAUSE_RECOMPUTE=1`): when a prefill-OOM allocation would kill a request, the scheduler pauses a running row that has a rebuildable boundary snapshot instead — the row is dropped from the batch (KV freed), the client stream stalls, and resume re-admits it from the snapshot with tail-only recompute once pressure clears. `/metrics` now exposes the pause lifecycle counters (`fusion_mlx_pause_paused_total`, `fusion_mlx_pause_resumed_total`, `fusion_mlx_pause_tokens_recomputed_total`, `fusion_mlx_pause_requests_saved_total`) alongside the slice-1 pressure-kill counter, so the pause-vs-kill tradeoff is observable when the knob is enabled.
- Multi-candidate quota acceptance at the speculative-decode chain root (#2105, opt-in): with `FUSION_MLX_QUOTA_ACCEPT=1`, the sampled MTP chain verify cycle checks `b` candidates at chain position 0 (chain root + siblings from the same draft law) under a shared-quota rule that is distribution-exact — the emitted token law is exactly the target law (TVD-verified at float64). Positions 1..K-1 keep the standard rule; greedy paths are structurally untouched, preserving the draft=1 T=0 bit-parity guarantee. Candidate count via `FUSION_MLX_QUOTA_BRANCHES` (2..8, default 3). Rig A/B on qwen3.5 traffic measured the root-position slice negative (acceptance_length 1.63 → 1.45); see #2105 — the knob ships for exactness experimentation, Stage-1 full-tree drafting is the follow-up.
- Expert-footprint depth-policy pricing correction (#2117): cost models gain an expert-activation correction term; offline MTP generator wires the policy hooks; vendored qwen4 model fixes silent expert-footprint registration failure.

### Fixed
- bf16 verify/draft laws are cast through float32 before numpy conversion in the quota path (#2105) — bfloat16 has no PEP 3118 buffer format and crashed the engine loop on the first quota-enabled cycle.

## [0.10.100] - 2026-12-27 — steer-in-place epoch cancellation

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Chat completions may carry `session_id` + `epoch_id`: a new request with the same `session_id` and a strictly higher `epoch_id` aborts the older in-flight request before admission (steer-in-place, #2101 Gap 2) — the connection stays open and the aborted request is torn down immediately so it can never emit a late payload. Requests without these fields behave exactly as before | opt-in per request | omit `session_id`/`epoch_id` |

### Added
- Steer-in-place epoch cancellation on `/v1/chat/completions` (#2101 Gap 2): requests may carry `session_id` + `epoch_id`; a new request aborts any in-flight request of the same session holding a strictly lower epoch before admission. The connection stays open (the client re-prompts on the same stream) and the aborted request is torn down immediately, so it can never emit a late payload. Gaps 1 (explicit vision prefill handles) and 3 (priority lanes) were already covered by existing surfaces (`prefix`-hash cache reuse, `priority` field end-to-end).

## [0.10.99] - 2026-12-26 — tool_choice enforcement, logprobs channel split, KV demand admission, STT self-heal

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| OpenAI `tool_choice` is now enforced prompt-level end-to-end on `/v1/chat/completions` (#445/#518/#2095): `none` strips tools, named form filters to the named tool and 400s on unknown/malformed names, `required` 422s when no parser/channel-routed lane/cloud backend can emit the guaranteed tool call, and post-parse responses that violate the forced choice are 422'd (empty responses synthesize the sole submitted tool) | on | send `tool_choice: "auto"` (previous pass-through behavior) |
| Non-stream `logprobs=true` requests reroute through `engine.stream_chat` with per-channel text accumulation (#1756/#2095) — on harmony/gemma4 models `content` no longer leaks reasoning-channel text and `reasoning_content` is populated; the #569 silent-drop rescue surfaces reasoning as content when the turn is reasoning-only | on | none — matches the pre-#1756-refactor contract pinned by test_chat_logprobs_channel_routing |
| KV demand-aware admission gate defers new admissions while projected worst-case KV demand of open sessions sits at a high watermark (default 0.9) of the paged pool's token capacity, releasing at a low watermark (default 0.75) via a hysteresis latch — trips earlier than the phys-memory pause and prevents the eviction-recompute feedback loop under burst arrivals (#2096) | on | `FUSION_MLX_KV_DEMAND_ADMISSION` to disable; `FUSION_MLX_KV_DEMAND_HIGH`/`_LOW` to retune |
| SSD prefix block physical hashes are scoped by model identity plus a canonical layer-cache-types layout signature (#2093) — cache-layout variants of the same model no longer collide; legacy unscoped entries on disk stay loadable and the startup scan preserves both variants | on | none — legacy entries remain valid |

### Added
- KV demand-aware admission gate (#2096): knobs `FUSION_MLX_KV_DEMAND_ADMISSION` (disable), `FUSION_MLX_KV_DEMAND_HIGH`, `FUSION_MLX_KV_DEMAND_LOW`; idle seed admits one request when nothing is in flight.

### Fixed
- SSD prefix blocks no longer collide across cache-layout variants of the
  same model: block physical hashes are now scoped by model identity plus a
  canonical layer-cache-types layout signature, while public source hashes
  keep resolving through the manager with exact -> current-layout ->
  unique-legacy lookup order. Legacy unscoped entries on disk stay
  loadable; startup scan preserves legacy and scoped variants instead of
  retiring one side.
- `SharedHotCacheBudget.shrink_to` now skips entries replaced between its
  scan and commit phases instead of evicting the replacement.
- Prompt-level `tool_choice` is now enforced end-to-end on `/v1/chat/completions` (#2095): preflight validation (400 on unknown/malformed names, `required` without tools), forced-choice suffix injection, post-parse gate synthesizing/422ing (`required` with no calls, named-only ghost-tool defense #675), streaming gate before the #205 capability guard, and universal flat-dict tool-call normalization. Non-stream logprobs requests reroute through `engine.stream_chat` with per-channel accumulation (fixes #442-shaped reasoning bleed and the #569 silent-drop rescue). Both suites rescued from `tests/unit/debt_modules.txt`; the dead dflash quarantine stays by design.
- STT engines self-heal mlx-community whisper checkpoints before load (#668 follow-up): `STTEngine.start()` maps the checkpoint to its `openai/whisper-*` upstream (never guesses an unknown shape), downloads only the missing `WhisperProcessor` files into the local model dir, and treats per-file hub failures as logged warnings with the existing fail-loud validator still surfacing real problems. Makes `/v1/audio/transcriptions` work without waiting on upstream Neywa-Labs/mlx-audio#1385.
- DMG packaging unblocked (transformers 5.24.1 pin + macos-26 runner for the macOS 26 SDK/Glass build) — the macOS app DMG publishes on release again (#2092).

## [0.10.98] - 2026-12-24 — cache correctness sweep, launcher key hardening, boot-crashloop fix

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Persisted LoRA adapters are no longer loaded into memory during server boot — `MultiLoRARegistry.reconcile()` at startup registers/verifies state only (`remount=False`) and the engine loads on first request; a large base (e.g. a 27B VLM) previously pulled tens of GB at boot and was jetsam-killed under host memory pressure (#2081) | on | call the existing admin remount path or `PRELOAD_MODELS` to pre-load |
| Server boot log adds `key_sha256_8=<sha256[:8]>` to the effective-key line and warns explicitly when auth is enforced via a cli/env key while `settings.json auth.api_key` is null/empty (#2081); `start.sh doctor` verifies the configured key against the running server and warns on 401 drift | on | none — log-only plus one doctor check |
| `start.sh resolve_api_key` no longer turns JSON-null `auth.api_key` into the literal string "None" as the effective key, and resolves the Keychain credential after the #770 plaintext migration (#2076) | on | none |
| n-gram/suffix spec-decode adaptive pause state persists across requests instead of resetting on `cleanup_request` (#2072) — small-model decode no longer regresses after a cleanup cycle | on | none |
| TurboQuant KV auto-enable no longer breaks the block-aware prefix cache (bit-suffixed class names defeated cache identity, invalidating all hits on Llama-3.1-8B), and `--kv-cache-turboquant none` is reachable (#2075) | on | set `turboquant_kv_enabled=false` in model_settings |
| `public_api` prefix-index setting selects the active radix prefix-cache implementation (#2054) | on | previous default implementation remains selectable |
| HF-cache text checkpoints with HF-format safetensors are admitted instead of rejected (#2042) | on | none |
| Qwen tool-call parsing accepts reasoning blocks before the tool call (#2064) | on | none |
| `lora_alpha` is treated as the HF-convention alpha, not the raw mlx-lm scale (#2027) — fine-tune configs written against HF semantics now reproduce | on | divide by `rank` in legacy configs that relied on the old scaling |
| Scheduler applies generation deadlines to prefill-only and KV-handoff requests (#2052) — such requests can no longer wedge the batch | on | none |

### Added
- Paired real-model prefill/decode interference benchmark (`python -m tests.benchmark_interference_2037`) and decode-prioritized mixed batching with cost-gated merge (#2037/#2059/#2057/#2070).
- `save_native` / `load_native` promoted into the stable public API surface (#2056).
- Key provenance fingerprint `key_sha256_8` in the boot log and a `start.sh doctor` key-drift check (#2081/#2082).

### Fixed
- Paged copy-on-write cache: block ownership, per-engine registries, and batched merge correctness (#2050); SSD cache drain-before-close ownership and idempotent close (#2051).
- Speculative-decode/mixed-batching row drift in `GenerationBatch.filter` no longer crashes abort processing and kills all in-flight requests (R-23 force-finish storms) (#2084).
- App DMG delegate Sendable conformance and homebrew wheel sha repinned by filename (#2065).
- Lease-release test race and keychain hermeticity fixes on self-hosted runners (#2069/#2077); CI test shards collect once via a directory filter plugin (#2074); report-only pytest-cov dropped from PR shards (#2079).
- Training memory floors (`ACT_HEADROOM` preflight floor and the #1877 generation free floor) now scale with host size — `min(cap, max(1GiB, 30% of physical))` — instead of a flat 4GiB/4GB: tiny-model training jobs on small CI runners are no longer structurally inadmissible at preflight or the first GRPO train step. Workstation-class hosts are unchanged (cap still applies) (#2071).
- `start.sh` serializes concurrent `start` invocations with a lock file — two simultaneous starts can no longer load the same model twice and exhaust unified memory (#2083).

## [0.10.97] - 2026-12-21 — native macOS app capability catch-up + Agent Canvas route fix

(0.10.89 through 0.10.96 sections below also ship in this release; they were
changelogged per-version but never tagged or published — PyPI max is 0.10.88.)

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| `POST /admin/api/eval/jobs/{job_id}/cancel` returns 202 with the cancelling snapshot immediately (marks the job, cancels the task) instead of blocking until the worker finishes | on | none — clients that polled job status are unaffected; only the cancel response shape/status changed |
| `/admin/api/operations` lease entries now carry the real `MemoryLeaseManager.snapshot()` key set (`lease_id`, `pid`, `min_gb`, `granted_gb`, `step`, `heartbeat_age_s`, `age_s`); phantom keys (`kind`, `status`, `reserved_gb`, `owner`, `acquired_at`, `heartbeat_at`, `expires_at`, `updated_at`) are gone | on | none — keys were never emitted by the manager |
| Scheduler init defaults the zone quota on when zones are configured | on | disable the zone quota in config |
| PPL eval workers run on a dedicated service executor instead of the default thread pool, so heartbeats cannot starve under concurrent jobs | on | none |

### Added
- Native macOS app (apps/fusion-mac) surfaces durable real-weight evaluation: the Accuracy screen starts PPL jobs through the server-owned eval contract (POST /admin/api/eval/jobs), polls job snapshots at 2s active / 8s idle cadence, renders lease status, and persists only sanitized results (PPL, NLL/token, token and window counts, job ID) — model/dataset paths and lease data never leave the job snapshot.
- Fine-tune screen renders server-owned lease snapshots read-only (lease ID, granted memory, step, directive, heartbeat age); the client never synthesizes heartbeats, fencing tokens or lease policy.
- Agent Canvas routed in the app's Tools sidebar: the WebKit view loads the configured client endpoint with the shared persistent cookie store (admin session cookie reuse; no API key in JavaScript or URLs), and native Save/Load drive the real canvas contract — Save reads `getGraphData()` over the JavaScript bridge and POSTs /admin/api/canvas/graphs, Load fetches the selected graph and calls `loadGraphData()` — with bilingual loading, failure and empty states.

### Fixed
- Canvas routes were double-prefixed under `/admin/admin/...` (canvas router carried its own `/admin` prefix while mounted inside the admin router) and GET /admin/canvas returned 500 (`unhashable type: 'dict'`) because the page used the removed `TemplateResponse(name, context)` signature. Routes now mount at `/admin/canvas` and `/admin/api/canvas/graphs*`, and the page uses `TemplateResponse(request, name, context)`. Covered by tests/unit/test_admin_canvas_routes.py.
- `POST /admin/api/eval/jobs/{job_id}/cancel` awaited the worker task, so the HTTP request blocked until the whole eval finished and the worker was never actually cancelled. The endpoint now marks the job cancelling, cancels the task and returns 202 immediately; completion is observed via the job status poll.
- PPL eval workers ran on the default thread pool while blocking that pool thread on the heartbeat future, whose coroutine schedules back onto the same pool — with enough concurrent jobs every thread was a blocked worker and heartbeats deadlocked. Workers now run on a dedicated `ServerJobService` executor.
- `/admin/api/operations` projected a lease shape (`kind`/`status`/`reserved_gb`/`owner`/timestamps) that `MemoryLeaseManager.snapshot()` never emits; the allowlist and the Swift `MemoryLeaseDTO` now mirror the real snapshot keys (fencing token deliberately excluded).

### Changed
- Eval DTO maps the production `tokens_evaluated` result key; the app skips managed-server bootstrap under XCTest so test runs never touch production settings.



### Added
- mlx 0.33.0 compatibility for the Inkling-2 block-drafter ring write: `mx.array.__setitem__` with an advanced index separated by slices changed semantics in mlx 0.33.0 (the setter now validates against the advanced-dim-first getter shape, where mlx 0.32.x accepted the in-place layout), which broke `test_block_drafter_prefix_cache_roundtrip`, `test_batch_generator_dynamic_concurrency_switching`, and `test_context_copy_integration_in_block_drafter_cycle` on any environment installing mlx>=0.33. The drafter's ring KV write now goes through `_write_ring_rows`, which uses basic slicing only (identical token-order overwrite semantics on both mlx versions, including ring wraparound), with a dedicated regression suite in `tests/unit/test_block_drafter_ring_write.py` verified on mlx 0.32.4 and 0.33.0.
- Execution identity contract (issue #2018): chat/completions requests can pin execution with `expected_model_path` / `expected_snapshot_revision` / `expected_engine_generation` / `expected_adapter_sha256`; pinned and adapter-bearing requests resolve through the identity-returning pool path, fail closed with 409 `execution_identity_mismatch` before generation on any mismatch (digests are checked against current file bytes, not stored state), bypass the response cache (only-if-cached + pinned returns 504 `execution_identity_uncacheable`), and return `execution_identity` evidence in the response body, the streaming terminal chunk, and the `X-Fusion-Execution-Identity` header. `n>1` fan-out children must agree on identity or the merged response fails 409. New verified adapter reload endpoint `POST /admin/api/fine-tune/adapters/load` hashes current weights bytes, refuses active leases, and re-loads idle residents under the base model-graph lock. Warm-start SFT gains pinned parent/base validation before eviction/spawn, file-only child digest revalidation before weight load, a hard parent/output alias rejection, verified child artifact hashing at completion (`source_execution_identity` / `child_adapter_identity` on the job), and explicit 409 rejection of identity-pinned distributed submissions. See `docs/execution-identity.md`.
- Inkling-2 source-checkpoint expert format declaration (issue #2016): community checkpoints of `Inkling2LoopForConditionalGeneration` pack the routed experts in NVFP4/MXFP8 while `config.json` only declares the global affine block for the dense tensors, so mlx-lm's quantization class predicate fell into `infer_quant_config`, which cannot recover the format from an already-packed stacked carrier and raised `Cannot infer the quantization mode of model.layers.N.mlp.experts.w13` (HTTP 500 on every chat request). The Inkling-2 weight sanitizer now declares the detected per-tensor expert entries (`{"bits": 4, "group_size": 16, "mode": "nvfp4"}` / mxfp8) on the model quantization map — the same declaration converted oQ checkpoints carry explicitly — so the existing carrier rebuild and weight load path applies unchanged. Verified on CPU: `Inkling-2-Mini-4bit` loads and forwards with finite logits matching the working `oQ4e` variant's top token.
- LoRA delta LRU cache and non-blocking prefetch (issue #1982): `AdapterPool` retains only adapter tensors (never a second base model), bounded by resident count and byte budget. `POST /admin/api/adapters/prefetch` schedules disk-to-device loading on an executor; in-place adapter apply consumes staged tensors instead of re-reading `adapters.safetensors`, under the existing per-base model-graph lock. Concurrent prefetch for the same path coalesces and failures are logged.
- Operator runbook `docs/runbook-sigterm-recovery.md` (issue #2003): supported recovery path after a SIGTERM kills a foreground-started server — identify the active lifecycle owner (fusion-sv status, process-name match, launchd) before any restart, retain the SIGTERM and supervisor-event evidence without inferring the sender from the PPID (it is context, not the sender), recover through a single `fusion-sv up fusion-mlx`, and verify readiness plus loaded models with two spaced probes. Documents the concurrent-`up` hazard (fusion-supervisor#223) and the forbidden shortcuts.
- Internal shared-key enforcement for direct :11434 access (issue #2001, fusion-console v1.6 §5.5 three-layer defense). When `FUSION_MLX_INTERNAL_KEY` (env) or `$FUSION_HOME/config/mlx-internal-key` (fallback `~/.fusion-mlx/config/mlx-internal-key`, must be mode 0600 — a wider mode is ignored with a warning) is configured, every non-probe request must present the shared secret in `X-Internal-Key` (constant-time compare) or is rejected with 401 `invalid_internal_key`; health probes and CORS preflight stay exempt. With no key configured the middleware logs one throttled warning per 5 minutes and allows requests (transition period until all consumers migrate through the gateway). Bind restriction and UDS transport were already covered by the #1492 loopback iron law.
- Trajectory-aware agent pressure signal (issue #1999, serving slice 1): per-session trajectory accounting registry — completion tokens, tool-turn tokens (the observation-driven share), turn counts, per-session peaks, 6h idle TTL — recorded from the OpenAI chat/completions streaming and non-streaming paths and surfaced on /metrics as `fusion_mlx_agent_trajectory_sessions`, `_output_tokens_total`, `_tool_tokens_total`, and `_tool_share` (explicit 0 when empty, so the series never gaps). Proactive eviction hook (slice 2) requires live co-resident acceptance and lands separately.
- Tenant isolation for the radix prefix KV cache (issue #2000). When `FUSION_TENANT_ISOLATION=true` and the gateway stamps `X-Fusion-Tenant`, radix prefix-cache blocks beyond the registered shared-prefix head are keyed with a tenant salt: one tenant can never hit (probe) or evict-pollute another tenant's KV prefix. Static kernel prefixes registered via `RadixPrefixCache.register_shared_prefix` stay on plain keys and remain globally shared across tenants. Optional per-tenant namespace cap via `FUSION_MLX_TENANT_KV_NODE_QUOTA` (LRU leaf eviction inside the tenant's namespace only; 0 = unlimited). Plumbed X-Fusion-Tenant through the OpenAI chat/completions surfaces, the engine `add_request` path, and all scheduler prefix-cache fetch/store call sites; implementations without tenant support (BlockAware/hybrid) are untouched.
- Per-request prefix-cache hit usage on OpenAI-compatible chat responses (issue #1981): non-streaming and streaming `usage` now include `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` plus `prefix_cache_hit` / `cached_prefix_tokens`. Counts come from scheduler KV prefix accounting (also reflected in `prompt_tokens_details.cached_tokens`); hit and miss partition the prompt and are never added to `total_tokens`. Each completed request emits a `request-cache:` log with request ID, model, cache source, and hit ratio for gateway/caller measurement.
- Authoritative terminal usage reconciliation (issue #1985): engine-owned bounded-retention records keyed by request ID snapshot scheduler token counts for normal completion, length stop, abort/disconnect, memory-pressure failure, and engine close. Exact normal usage is idempotent; interrupted attempts are explicitly `partial` or `unknown`, never an asserted exact zero. Authenticated polling at `GET /admin/api/terminal-usage/{request_id}` supports `after_sequence`, pending/not-found/expired states, and per-process engine instance identity. No prompt, output text, or raw token IDs are retained.
- Scheduler concurrency gauges on /metrics (issue #1973): `fusion_mlx_running_batch_size` / `fusion_mlx_max_batch_size` (batch-slot occupancy vs the pool admission cap, 0 = unset) and `fusion_mlx_waiting_queue_len` (explicit alias of `fusion_mlx_requests_waiting` under the name the gateway collector parses) render from the existing pool walk; `fusion_mlx_estimated_prefill_tokens_per_sec` is a renderer-side sliding-window rate over the scheduler's monotonic `total_prompt_tokens` counter (60s window, same two-sample pattern as the swap rate) and is omitted until two samples >=1s apart exist — never a fake zero — and the window resets when the counter shrinks (engine reload).
- Fencing-token fail-closed checks on adapter hot-load/unload (issue #1975): every lease acquire mints a monotonic fencing token; adapter serve/unload requests that claim a lease (`lease_id` + `fencing_token`) are validated against the live lease record before the swap and again after it returns — an unknown/expired/released lease rejects with 410, a stale token with 409, and a swap that completed under a lease revoked mid-flight is compensated by unloading the adapter it just served. Requests without lease fields keep the legacy open path. Rejections are counted on the new `fusion_mlx_lease_fencing_rejections_total` /metrics counter.
- Shared-memory routing snapshot + UDS transition events (issue #1959): a fixed-layout SeqLock snapshot file (`/tmp/fusion-mlx-route-snapshot-{port}.bin`, MAP_SHARED mmap) carrying the #1958 routing scalars is republished by a light daemon thread every 50ms (`FUSION_MLX_ROUTE_SNAPSHOT_MS`), so a co-located gateway reads engine state in O(ns) at Decide time instead of waiting for the next /metrics poll. Transitions (pressure-level change, model reload, large hot/cold KV eviction) are additionally broadcast as JSON lines on a UDS socket (`/tmp/fusion-mlx-route-events-{port}.sock`, one JSON line per event, mode 0600). Every failure mode is self-disabling: file/socket setup errors log once and HTTP /metrics polling remains the full-fallback path; `FUSION_MLX_ROUTE_SNAPSHOT=off` disables the publisher entirely. Measured write path ~1.2µs/update (Python writer thread, no scheduler locks touched); torn reads are detected by the reader's seq before/after comparison (0 errors under 4 concurrent readers).
- Routing-decision gauges on /metrics (issue #1958): `fusion_mlx_memory_pressure_level{level=normal|elevated|critical}` (#1383 ok/soft/hard mapped), `fusion_mlx_queued_prompt_tokens` (waiting+prefilling prompt tokens, not just queue depth), `fusion_mlx_kv_hot_blocks_free` + `fusion_mlx_kv_cold_tier_usage` (paged hot headroom / SSD tier bytes), `fusion_mlx_head_of_line_wait_ms{quantile=0.5|0.95}` (nearest-rank over queued requests' current wait), and `fusion_mlx_metal_wired_limit_bytes` (the FUSION_MLX_WIRED_LIMIT_MB ceiling). All render explicit zeros when the subsystem is absent.

### Changed
- Greedy native MTP chain-of-K verification samples directly from verify logits and skips acceptance-probability filtering/log-softmax work that is unused for exact-match acceptance. Sampled acceptance retains the existing log-probability and residual-sampling path unchanged.

### Fixed
- Qwen Coder tool grammar now accepts reasoning before, between, and after tool calls instead of restricting free text to the suffix after all calls. Streaming chat installs the same default tool grammar fallback as non-stream chat, restoring constrained-generation parity (issue #2063).
- Tool grammar forcing on the Qwen Coder XML path now actually compiles: the llguidance HF bridge helper lives in the `llguidance.hf` submodule, which is never imported at the top level, so `_build_ll_tokenizer` silently always fell back to the hand-rolled tokenizer wrapper whose fixed special-token set lacks the Qwen Coder start token — every Qwen3.8 XML tool grammar compiled into an error matcher and forcing was skipped per request (live smoke: "tool grammar: llguidance compilation failed, skipping"). The submodule is imported explicitly and the raw fast tokenizer is passed to `from_tokenizer`; the fallback wrapper remains for older llguidance versions.
- Qwen3.8 auto-configured dense and MoE models now select `qwen3_coder_xml`, matching the model chat template's `<function=NAME>` / `<parameter=NAME>` grammar inside `<tool_call>`. Previously the alias profiles and generic Qwen3 fallback selected the Hermes JSON parser, so valid XML output could enter the native-parser recovery path. Explicit parser overrides and existing dense/MoE capability gates are unchanged (issue #2043).
- Tool grammar forcing (issue #1730) now emits a Qwen Coder XML grammar when the loaded tokenizer's native tool parser is `mlx_lm.tool_parsers.qwen3_coder`, instead of forcing a Hermes JSON body the native parser cannot read. String parameters use a lazy free-text terminal terminated by the `</parameter>` delimiter (values containing `<` or newlines are preserved verbatim), enum parameters constrain the declared choices, and other schema types keep full JSON schema constraints. Hermes tokenizers keep the existing structural-tag grammar unchanged.
- Stale fine-tune job recovery on restart (issue #2014): `_load_jobs` previously mapped persisted `running`/`queued` states to in-memory `cancelled` but never persisted the transition, stamped no terminal timestamp, and recorded no reason — leaving ambiguous `running` state on disk that misled operators after every restart. Recovery is now explicit cancellation (not silent resume): a stale job transitions to `cancelled` with a truthful restart reason and a `finished_at` timestamp, and the transition is persisted atomically (temp-file + `os.replace`, fsync) before load returns. Terminal jobs are untouched, unknown-job and config-schema tolerance are preserved, and a config-only adapter directory (no `adapters.safetensors`) is never treated as completed/resumable. Regression coverage includes a two-instance restart integration test, mixed stale/terminal stores, partial-JSON tolerance, and a no-spurious-rewrite guard.
- Health probe perf-budget test is no longer noise-dominated (CI reliability): the wall-clock `p99 < 50 ms` assertion failed on healthy-path tail jitter in four environments on 2026-12-17/18 (50.3-73.4 ms p99 with the hot path fully fixed, including a shared CI runner pool running ~4x slower and a dev machine under local load). The assertion now requires `p50 < 90 ms` — the guarded regression puts a 100 ms `get_stats()` sleep on every hit, so the regressed median is >= 100 ms while the healthy median is 40-55 ms everywhere measured — and the exact `get_stats.call_count == 0` invariant is unchanged as the machine-independent gate.
- Grammar-backed `response_format` now fails closed (issue #2004): llguidance creates matchers in an error state (initial bitmask allows only EOS) for schemas with keys it does not implement such as `uniqueItems`, which silently produced 200 responses with empty content and `completion_tokens=0`. The matcher error state is now detected at creation and a detected llguidance compile error or an xgrammar compile exception surfaces as a structured 400 (`grammar_compile_failed`) after the xgrammar fallback is attempted; backend unavailability keeps the historical unconstrained behavior guarded by strict post-generation validation.
- Cross-role prefix store hardening (issue #1983, PR review fixes): the async store worker releases only the blocks retained after pin truncation instead of re-releasing tail claims (double-release under recycle race); `register_block_hash` drops its O(tables x blocks) back-fill scan in favor of lazy claim resolution against the block's registered hash; radix fetch truncates a matched prefix to its certified blocks when eviction frees one mid-claim instead of raising `ValueError` into admission; `delete_block_table`, `release_table_blocks_for_eviction(free=True)`, and `truncate_table_for_eviction` now flush queued content-invalidations outside the paged locks so freed blocks detach promptly; tagged prefix counters settle once per request — `add_request` skips settlement when `_schedule_waiting`'s prefix prep will run.
- Unified readiness across `/healthz`, `/health`, `/health/ready`, `/readyz`, and the ASGI probe fast path (issue #1994). They now read the engine-pool snapshot rather than stale configuration state, reject preloading/draining/dead engines and failed pool discovery, and keep `/livez` liveness-only. Bounded legacy probes use one daemon worker per engine and weak engine references, so removed engines are not retained. `/metrics` renders off the event loop with a timeout and single flight; pool, scheduler, prefix, and paged-cache observability paths prefer read-only maintained snapshots instead of cache maintenance locks.
- Internal model listing/retrieval now includes `recommended_sampling`, `is_hybrid`, and `context_window`, returns 404 for unknown model IDs, and detects multimodal entries from registry and loaded-engine metadata. Explicitly boot-locked embedding servers reject a mismatched requested model before generic alias resolution can load another model.
- `serve <bare-name>` no longer rejects locally downloaded models (issue #1215-class): the CLI fail-fast guard checked only cwd-relative `os.path.exists`, so a bare name that exists as a directory under `~/.fusion-mlx/models` (or an HF-cache `models--*` snapshot) exited with "not a known alias or HuggingFace path" before `serve_command`'s local-store resolver could run. The guard now probes the same local layouts the resolver does.
- Route snapshot and UDS event artifacts now share the configured server port from `ServerConfig`, rather than allowing an unset environment variable to name the event socket `*-0.sock` (issue #1987). `FUSION_MLX_PORT` remains an explicit override for both paths.
- Route snapshot model reload detection now uses EnginePool's public `get_loaded_model_ids()` accessor instead of reading the private `_entries` container (issue #1984). Missing or failing accessors log visibly; loaded-model and alias semantics stay owned by the pool.
- N-gram speculative decode now seeds the suffix drafter with the request prompt tail at request start (`FUSION_NGRAM_SPEC_PROMPT_SEED_TOKENS`, default 16384, 0 = off). Previously the drafter started empty per request and only learned from generated output, so long-ctx workloads whose output echoes prompt phrasing (summarization, RAG) never cleared the D1 break-even and speculation stayed paused. CPU-side indexing only; lossless verify unchanged.
- SSD prefix restore now honors its fp16 contract and admits by modeled bytes (issue #1957). `rebuild_dequantized_kv` casts the pinned codec's float32 output back to float16 (2x restore working set, silent promotion on merge). New `FUSION_MLX_PREFIX_RESTORE_MAX_BYTES` budget refuses prefix reuse before any block payload read (preload and reconstruct both skipped) when the modeled reconstructed-KV working set exceeds it; explicit `--no-prefix-cache` now wins over a configured SSD directory; reconstruct-done diagnostics report measured bytes alongside the modeled estimate.

## [0.10.96] - 2026-12-11 — Metal ImpactingInteractivity recovery (prefill + GRPO step)

### Fixed
- GRPO: a Metal `ImpactingInteractivity` kill during the optimizer step now restores the pre-step LoRA params and optimizer state and recomputes the whole step. The #1923 retry only re-ran `mx.eval`, which MLX treats as a no-op on already-encoded arrays, so the killed step's partial params and Adam state were kept.
- DSpark singleton requests prefill once, including long prompts and requests admitted during asynchronous KV cleanup. Requests queued together stay on the batch path.
- Inkling-2 DSpark no longer seeds an empty or unrelated generation batch, and each request streams from its own acceptance history. Multi-token first chunks now flush immediately.
- Unloading Inkling-2 closes active DSpark sessions and releases the scheduler's drafter and runtime references.
- A prefill killed by macOS with Metal `ImpactingInteractivity` (GPU contended by WindowServer while the desktop is in use) is re-prefilled from scratch up to 2 times (1s/2s backoff) instead of failing the request. The partial cache is discarded, because MLX does not recompute a failed command buffer on a second `mx.eval`.

## [0.10.93] - 2026-12-10 — training_active Prometheus gauge from the lease plane

### Added
- **`fusion_mlx_training_active` gauge** (#1943, closes #1943): /metrics now exposes the number of in-process training jobs holding a memory lease (#1911 lease plane, `MANAGER.active_count()`), so ops dashboards can see when a GRPO/DPO/SFT job is resident alongside serving. Rendered as an explicit 0 when the lease plane is not wired, so the series never gaps. Tests in `tests/unit/test_prometheus_metric_expansion.py`.
## [0.10.95] - 2026-12-10 — GRPO in-step memory probes + enforcer fatal-grace coverage

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| GRPO `train_step` now runs the #1877 memory/abort probe after sample collection (before the gradient graph) and after the optimizer update (before the eval) | on | none — probes are read-only checks that raise the same `TrainingAbortedError` the rollout probes raise |
| Unrecoverable memory pressure defers fatal-exit for any job registered in the cooperative-abort registry (GRPO/RFT), not only fine-tune jobs (#1205 grace extended) | on | `FUSION_TRAINING_FATAL_GRACE_POLLS=0` removes the grace window entirely |

### Fixed
- **GRPO in-step memory probes** (#1949, closes #1949): the #1877 in-iteration probe only ran inside the rollout token loop. Ref-logprob scoring, gradient graph construction and the optimizer eval allocate the bulk of a step's working set unprobed, and a pending cooperative-abort request sat unread until the next iteration boundary — after the enforcer had already fatal-exited the whole engine, killing unrelated serving state. Two probes now fire inside `train_step` (post-collection / pre-gradient-graph and post-update / pre-eval); each also flushes a pending abort request mid-step.
- **Fatal-grace covers registry training jobs** (#1949): the #1205 unrecoverable-pressure grace window consulted only the fine-tune service, so a GRPO job in flight got no deferral and no pre-exit mark. The grace now also fires when the training-abort registry has active jobs; a pre-exit hook marks RUNNING GRPO jobs cancelled in the persisted store (`GRPOService.interrupt_active_jobs`, no queue pull) so a restart does not see phantom RUNNING jobs.

## [0.10.89] - 2026-12-09 — onboarding start-here path + first-run API key hint

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| First serve boot with no API key configured prints a startup hint (key location + ready-to-copy curl example); suppressed when `FUSION_ALLOW_ANONYMOUS=1` (#1929) | on | `FUSION_ALLOW_ANONYMOUS=1` or configure a key |

### Added
- **README Start Here section** (#1929, closes #1929): three 2-minute paths (desktop app, serve + curl, agent), a "Will it run on my Mac?" memory-tier table (16GB / 32-64GB / 64GB+), and an Authentication section with the Bearer header example. README_CN.md quick-start synced (ports corrected to 11434).
- **first-run API key hint at serve boot** (#1929): when auth is enabled but no key is configured, the startup banner prints where to set `~/.fusion-mlx/settings.json auth.api_key` plus a working curl example, instead of the first 401 being the user's only feedback.

## [0.10.94] - 2026-12-10 — real-weights perplexity eval endpoint + quant-variant discovery

### Added
- **`POST /admin/api/eval/ppl`** (#1948, closes #1947): loads the requested model for real (weights on disk, no metadata shortcuts) and computes windowed perplexity (non-overlapping 2048-token windows, fp32 log-softmax) over a built-in vendored wikitext-2 validation prefix (CC BY-SA 3.0, `fusion_mlx/eval_data/`) or a caller-supplied dataset path. Orchestration: the #1911 lease plane grants an exclusive load for the eval window; the model is dropped and the lease released in a `finally`. `LeaseDenied` surfaces as 503.
- **`GET /admin/api/eval/quant-variants?model=`** (#1948): discovers quantization variants by scanning model directories and reading each `config.json` (`quantized`/`bits`/`group_size`) — never guessed from directory names; broken configs are skipped.

## [0.10.90] - 2026-12-09 — env-tunable Metal wired-limit headroom

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| New env knob `FUSION_MLX_WIRED_HEADROOM_GB` tunes the kernel wired-limit headroom the enforcer reserves (previously hardcoded 12GB) (#1930) | 12 (unchanged) | unset the env var for the historical 12GB |

### Added
- **`FUSION_MLX_WIRED_HEADROOM_GB` env knob** (#1930, closes #1930): `pool/memory_enforcer.py` `_WIRED_LIMIT_KERNEL_HEADROOM_BYTES` was a compile-time constant; hosts running heavy training alongside the engine could not raise it without a code edit. Now read once at import (GB, fractional values allowed); unit test covers override + restore in `tests/unit/test_memory_enforcer_ceiling.py`.

## [0.10.91] - 2026-12-09 — training memory lease protocol

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| New admin endpoints `POST /api/memory/lease/acquire`, `POST /api/memory/lease/{id}/heartbeat`, `DELETE /api/memory/lease/{id}` (admin-gated) coordinate fine-tune jobs with engine memory via short leases (#1911) | dormant (no lease = no effect) | do not issue leases |
| Fine-tune progress callback consults the lease gate between steps; raises `MemoryLeasePreempted` when the directive is PREEMPT | dormant (no lease = no-op) | do not issue leases |

### Added
- **memory lease protocol** (#1911, closes #1911): trainer acquires a lease (GB requested + hard minimum) before a memory-heavy phase, heartbeats per step, releases when done. TTL (default 30s, `FUSION_MLX_LEASE_TTL_S`) + dead-pid sweep auto-releases stuck leases. Heartbeat returns a directive ladder: RUN (free >= granted) / THROTTLE (sleep `FUSION_MLX_LEASE_THROTTLE_MS`) / SOFT_PAUSE (reclaimable MLX cache covers the gap, poll until recovery) / PREEMPT (raise, job fails visibly). Acquire denies with 503 when free wired headroom < min_gb. In-process step gate in the fine-tune progress callback applies directives without any HTTP round-trip. Prometheus gauge `fusion_mlx_memory_leases_active`. 13 unit tests in `tests/unit/test_memory_lease_1911.py`.

## [0.10.92] - 2026-12-10 — admin memory limits readout API

### Added
- **`GET /admin/api/memory/limits`** (#1946, closes #1914): read-only snapshot for external tooling and ops dashboards — total/available RAM, iogpu_wired_limit, effective Metal cap, engine wired limit, fusion-mlx wired-limit request, the `FUSION_MLX_WIRED_HEADROOM_GB` knob name, and the SSD cold-KV settings keys. No mutation surface; auth follows the existing admin API rules. Tests in `tests/unit/test_memory_limits_api_1914.py`.

## [0.10.88] - 2026-12-09 — RFC-012 stage 1a usage provenance + TurboQuant kernel fixes

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Chat-completions usage gains additive `completion_tokens_details.reasoning_tokens` (flagged `reasoning_tokens_estimated=true`) and `prompt_tokens_details.cache_source`; `usage.generation_duration` carries decode wall-clock when the scheduler stamped it (#1915/#1917) | on (additive fields, `exclude_none` keeps unset details off the wire) | none — old clients see no change; ignore unknown fields |
| Cancelled/aborted requests now leave a usage-audit JSONL row with `finish_reason="aborted"` and partial token counts as the known lower bound (#1915) | on | `FUSION_MLX_USAGE_AUDIT=0` |
| TurboQuant KV cache dequantized for LSA tier prefill chunks above the 4096-token threshold (#1912) — serving with `--enable-lsa --tier-weights --kv-cache-turboquant k8v4` no longer crashes on the first large tier-prefill chunk | on (guard path only) | none — the packed-cache path was broken |
| Fused MSE quantize kernels zero-fill the `sg_norms` threadgroup scratch before the cross-simdgroup reduction (b42d1f52) — removes nondeterministic garbage norms on some threadgroup schedules | on | none |

### Added
- **RFC-012 stage 1a: per-request usage provenance** (#1915, #1917, #1919): every request path yields usage evidence or an explicit missing marker, never a silent zero. Aborted requests now leave audit evidence (decode-phase `_do_abort_request` and mid-prefill `_cleanup_prefill_abort_request` both write `finish_reason="aborted"` rows with partial counts as the lower bound). Chat usage gains `completion_tokens_details.reasoning_tokens` (split from the already-separated thinking trace via a character-ratio estimate, flagged `reasoning_tokens_estimated=true`, O = completion − R by construction so the pair can never double count), `prompt_tokens_details.cache_source` (scheduler stamps `kv_resume_disk` / `kv_resume_external` / `content_warm_start` / `paged_prefix` at every seed site; empty = cold start), and `usage.generation_duration` (decode wall-clock; `None` = unknown, never a latency substitute). `RequestOutput.usage` now includes `cached_tokens`; cached and uncached prompt sum to the prompt total. Scheduler-side audit covers OpenAI / Anthropic / Ollama uniformly. Tests: `tests/unit/test_usage_provenance_1a.py`.
- **inkling2 oMLX 0.8.6rc1 kernel sync** (#1920): synced kernels, `verify_experts`, and a deferred-realign cache from upstream oMLX.

### Fixed
- **TurboQuant KV cache LSA tier-prefill crash** (#1912, closes #1909): prefill `update_and_fetch` on a TurboQuant cache returns packed blocks that the LSA tier path consumed raw; the cache is now dequantized for tier-prefill chunks.
- **TurboQuant fused MSE quantize nondeterminism** (b42d1f52): the vendored mlx_vlm 0.5.0 kernels ran a 2-stage cross-simdgroup norm reduction over a partially uninitialized `sg_norms[8]` scratch array — slot zero-fill before stage 2.
- **stale-reschedule loop bounded + deferred-prefill dspark recovery** (#1906, closes #1905): concurrent dspark-routed requests admitted with deferred prefill could loop stale reschedules; the loop is bounded and deferred-prefill requests are now recovered.
- **web model card status badge wrapping** (#1913): long model ids squeezed the badge into one character per line; badge is now `shrink-0 whitespace-nowrap`.

## [0.10.87] - 2026-12-07 — per-request usage audit + preflight phys divergence clamp

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Per-request usage audit JSONL written to `~/.fusion-mlx/usage/usage-YYYYMMDD.jsonl` (one line per completed generation, scheduler layer, all API surfaces) (#1898) | on | `FUSION_MLX_USAGE_AUDIT=0` |
| Preflight guard clamps a stale kernel `phys_footprint` leg to `active + max(8GB, hard_limit//4)` when divergence exceeds the floor (IOGPU wired-page retention after unload made `max(active, phys)` reject all requests until restart) (#1899); clamp fires log loudly, rejection messages now split active/phys legs | on (guard paths only) | disable the prefill memory guard (`prefill_memory_guard=false`) |
| The dead `MemoryConfig.ssd_cache_dir` / `ssd_cache_max_bytes` knobs were removed (#1901); the live SSD cache path/size remain settings.json `cache.ssd_cache_dir` / `cache.ssd_cache_max_size` | on (cleanup) | none — the removed fields never had an effect |

### Added
- **per-request usage audit JSONL** (#1898, closes #1898): `fusion_mlx/usage_audit.py` appends one line per completed generation (model, prompt/completion/cached tokens, duration, finish reason, request id) at the scheduler layer so OpenAI / Anthropic / Ollama surfaces are covered uniformly — independent server-side evidence for token budgets after agent-studio #866 showed client self-reports undercounting by >10x. Best-effort by contract: an audit write failure never fails the request. 5 unit tests in `tests/unit/test_usage_audit_1898.py`.

### Fixed
- **Models screen delete silently did nothing for HF-cache and symlinked models** (#1924): `DELETE /admin/api/hf/models/{id}` now resolves every layout discovery registers — flat folder, org folder, HF Hub cache entry `models--Org--Name` (the whole entry plus its `.locks` dir is removed) and symlinked folders (only the link is removed, the target is left untouched). The macOS Models screen keeps load/unload/delete errors visible instead of letting the 2 s list poll clear them, and `GET /admin/api/hf/models` no longer raises on HF cache entries (`HfCacheEntry` was unpacked as a tuple).
- **preflight guard stuck after unload** (#1899): after unloading models, MLX released the Metal buffers (active 2.63GB) but the kernel `phys_footprint` stayed at 92.28GB; the guard's `max(active, phys)` then rejected even 191-token requests until a full restart. Divergence clamp + leg-split diagnostics land in `scheduler/sched_query.py`; 3 new unit tests in `tests/unit/test_scheduler_prefill_memory_guard.py`.
- **Inkling-2 spec prefill resident memory scaled with prompt length**: the spec session prefill built one lazy graph for the whole prompt and evaled only at the end, so every layer's intermediates stayed live simultaneously — long requests climbed past the process memory ceiling, were aborted by the guard, and on a memory-constrained host the abort also triggered a hard pressure eviction of the model. `_prefill_forward` now forwards the prompt in bounded chunks (`FUSION_INKLING2_PREFILL_CHUNK_TOKENS`, default 2048, `0` = off), forcing each chunk's graph through `mx.eval` before the next is built; tap rows and the final hidden are concatenated across chunks so the one-shot tap layout is reproduced exactly.
- **dead MemoryConfig SSD cache knobs removed** (#1901): `MemoryConfig.ssd_cache_dir` / `ssd_cache_max_bytes` had no functional consumer — the live SSD cache path/size come from settings.json `cache.ssd_cache_dir` / `cache.ssd_cache_max_size` (wired into `scheduler_config.paged_ssd_cache_*`), so configuring the same-named MemoryConfig fields silently did nothing and doctor auto-fix pointed users at the dead knob. Both fields + the post_init clamp + CLI grouping labels removed; doctor text names the live knob.

## [0.10.85] - 2026-12-06 — content-addressed KV serve wiring + MoE large-rows kernels + drafter co-train dataflow

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Content-addressed block reuse wired into the serve path (#1869): mid-prompt-edit requests warm-start from the content index (rope derotate/rerotate + splice) instead of falling straight through to full prefill | on for models passing the rope/geometry probe | set the store LRU byte budget to 0, or serve with VLM requests (always excluded) |
| Native MoE FFN dispatch window extended from rows<=16 to rows<=512 (#1865), plus sorted-panel gate_up kernel for rows>512 (#1868) | on | remove `fusion_mlx/custom_kernels/moe_ffn/` metallib to fall back to stock path |
| TTL sweep honors the 600s default even when per-model and global TTL are unset (#1815, test-only follow-up #1871) | on | `FUSION_MLX_DEFAULT_TTL_SECONDS=0` |

### Added
- **content-addressed KV block reuse, serve path** (#1869, closes #1862): `ContentCacheAdapter` in `cache/content_block_index.py` — model-config probe (rope theta/scale/KV geometry; disabled when absent), store-side gate (plain `KVCache` layers only, per-block geometry check, LRU byte budget on top of the block cap), and admission-time warm start: prefix blocks remapped (rope derotate + rerotate), the edited middle prefilled synchronously against that prefix (gap capped at 4 blocks), suffix blocks remapped and spliced in, then the request flows through the scheduler exactly like a `kv_resume` seed (#1299 protocol reused). No scheduler state machine changes. VLM requests excluded (content hash carries no image keys); full chained-equivalent hits defer to the paged path. 10 new unit tests in `tests/unit/test_content_cache_wiring.py`.
- **opt-in token-trajectory harvest for drafter co-train (M-S1 step 1)** (#1859): `FUSION_MLX_SPEC_HARVEST_PATH=<dir>` gates per-stream JSONL trajectory dumps (prompt/output token ids plus per-cycle proposed/accepted/copied from the inkling2 omlx generator; copier cycles flagged so co-train can weight markov-drafter cycles separately). Local-only by design; non-fatal and off by default.
- **inkling2 teacher-forced markov head replay on harvested trajectories (M-S1 step 2)** (#1867): `replay_stream_grads` re-runs the serving prefill for a harvested stream, walks committed cycles in order, and trains the DSpark markov head with cross-entropy against the committed continuation. Target model and draft hidden path enter the tape as constants (`stop_gradient`) so only `markov_w1` + `rnn_proj` receive gradients; serving behavior outside the chain is untouched. Per-cycle backward bounds tape growth.

### Changed
- **native MoE FFN dispatch window rows<=16 → rows<=512** (#1865): native per-expert fused kernels now cover the mid-rows regime.
- **R=4 sorted-panel gate_up kernel for the large-rows regime** (#1868): host sorts routed rows by expert id; gate_up_s2/down_s2 process same-expert row pairs so each weight word and nibble extraction amortizes over 2 rows. Targets rows>512 where weight DRAM traffic dominates — native path measured −68% vs stock at rows=1024.

### Fixed
- **ttft hid the admission-to-insert window (prefill was invisible in the completion log)**: `generation_started_at` was stamped at batch insert — after prefill — so a 28s prefill reported as `ttft=0.11s` with `prompt_eval=0.0ms/token` and `prompt_tps` inflated to meaningless numbers. Admission now stamps the timestamp when the request leaves the waiting queue (first-touch), and the insert-time sites only fill it in when unset, restoring the #1265 intent that ttft covers queue-to-first-token including prefill. `queue_wait` (#1717, arrival→admit) is unaffected.
- **serve banner honesty: the `Spec-decode: auto → ...` line named only the startup default (#1905 follow-up)**: per-request routing may still pick a family-specific method (e.g. dspark for inkling2 checkpoints), and the banner previously read as if every request ran the startup method — the issue reporter relied on it when narrowing the stall. The banner now lists the family methods the per-request router can pick.
- **#1905 recovery on top of the #1907 breaker: concurrent dspark deferral no longer re-defers after a stale reschedule, and admission defers only when idle**: concurrent dspark-routed requests were admitted with deferred prefill (no scheduler KV, no batch-generator row), but the self-contained spec session only starts on the pure-decode path (exactly one running request) — with several running, every step returned an empty batch response and the stale branch rescheduled the same requests indefinitely. The zero-output reschedule now clears `_spec_prefill_deferred` so the next admission runs the normal prefill path (the request recovers instead of failing), and admission defers dspark prefill only when nothing else is running or admitted — the #1907 breaker bounds whatever remains.
- **prefix-snapshot disk cap not enforced at startup** (#1896): `_scan_prefix_dir` rebuilt the prefix index from disk after a restart but never ran `_enforce_prefix_cap`, so an over-cap `_prefix_snapshots/` directory stayed over budget until the first new write; measured 21.2 GiB on disk against the 20 GiB default cap. The scan now enforces the cap immediately, removes crash-orphan `*_tmp.safetensors` temp files (found live on disk), and dedupes same-hash multi-token-count variants (index is keyed by prefix hash, so the older variant leaked forever while still counting against the budget).
- **stale TTL tests aligned with #1815 semantics** (#1871): `test_ttl_skips_no_ttl_model` / `test_ttl_global_disabled_when_none` still asserted the pre-#1815 never-expire behavior; renamed/removed and a companion within-default-TTL case added. Test-only.

## [0.10.86] - 2026-12-06 — draft-model spec gates + GRPO rollout memory floor + TP SPMD serve worker

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Draft-model speculative decode is now gated on model_type family match + 8x size asymmetry (#1879): cross-family or same-size draft/target pairs are disabled with a loud warning instead of silently paying ~6 ms/token for ~0% acceptance | on (gated) | none — the classic 0.6B-draft / 8B+-target pairing stays enabled; explicitly disable spec decode via `FUSION_DRAFT_MODEL_ENABLED=0` |
| GRPO rollouts probe host free memory every 64 tokens and abort the job cooperatively when free memory falls below a floor (#1877); auto floor = max(4 GB, 5% of physical) | on (auto floor) | `FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB=0` opts out |
| Serving a model by alias now applies the same KV-dtype safelist downgrade as the snapshot path (#1883): sliding-window checkpoints no longer silently serve int4 KV where bf16 is required | on | serve by full snapshot path |
| Model types mlx-vlm does not support (e.g. qwen4_moe vision checkpoints) are served as LLMs instead of crashing at startup (#1884) | on | none |
| Chat responses now surface a per-request TurboQuant KV quantization signal (#1890): `kv_cache_quantized_bits` field (+ `x-fusion-kv-quantized` header on non-streaming) is present when the request's KV cache was mid-generation converted to 4-bit, absent otherwise | on (signal only, no behavior change) | `FUSION_MLX_KV_TQ_DISABLE=1` disables the TurboQuant KV auto-enable entirely |

### Added
- **TP SPMD serve worker (M3 incr-2)** (#1878, follow-up to #1874): `TPServeWorker` (`fusion_mlx/tp/serve_worker.py`) — lockstep SPMD loop with per-rank shard, per-slot `TPKeyValueCache`, and the `TPDriver` slot table; rank0 builds StepPlans, every rank executes `run_tp_step` (vocab-parallel sampling collectives require lockstep). Decode inputs resolve GPU-side from the slot token table; prefill chunks come from the admission record on the broadcast plan. `scripts/tp_serve_smoke.py` drives 2 ranks under `mlx.launch`; slot0 output is byte-identical to tp1. Three real-group bugs the smoke exposed are fixed: vocab-parallel logits were all_sum over disjoint column ranges (every rank saw only its own shard — sampling used half the vocab on tp2; logits are CONCAT via all_gather in the sampler), greedy-pair reduction now resolves local argmax through `driver.vocab_starts` and carries the global top1-top2 margin for free, and per-rank penalty history indexing was shifted into the local vocab range.

### Changed
- **short-prompt boundary-snapshot skip policy** (#1879 follow-up): on hybrid/stateful models a request-scoped boundary snapshot costs an inference-thread extract plus a ~50MB writer item, and short requests usually finish before the writer lands the queued write — `cleanup_request` cancels it, so the whole pipeline is wasted work. New `SchedulerConfig.boundary_snapshot_min_prompt_tokens` (default 0 = disabled; env `FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS`) skips the request-scoped snapshot when the prompt token count is below the threshold, since post-preemption re-prefill is cheaper (measured Kimi-Linear-48B prefill marginal ~0.5-1.5 ms/token on M5 Max, so ≤256-token prompts re-prefill in well under the ~1s writer item cost). Prefix persist (`save_prefix`) and tail snapshots (#1532) keep working — their writes are not cancelled by cleanup and carry cross-request value.

### Fixed
- **first-token latency: decode burst no longer holds a request's first token** (#1879 first-burst finding): `_step_burst` chains up to `FUSION_DECODE_BURST_MAX_STEPS` (default 16) scheduler steps per executor hand-off and delivers all outputs only at the end, so a request admitted mid-burst waited (burst-1) extra decode steps (~8.5ms each on M5 Max ≈ +120ms) before its first token reached the event loop — engine-internal TTFT measured 172-204ms at `max_tokens=96` vs 73-75ms at `max_tokens=2` on an idle machine. The burst now returns immediately when a step produces any request's first token (`completion_tokens == 1`); later bursts run full length, so the GIL-ping-pong throughput rationale is untouched. `FUSION_DECODE_BURST_TTFT_FLUSH=0` restores the old behavior.
- **Single-stream decode overhead from misfiring default draft-model speculation** (#1879): `FUSION_DRAFT_MODEL_ENABLED` defaulted on with `FUSION_SPEC_METHOD=draft_model`, which loads a hardcoded small Qwen3 draft against ANY target — a cross-family target (e.g. Kimi-Linear-48B) gets ~0% acceptance, and a same-size target pays as much per draft forward as the target itself. Measured ~6 ms/token of pure speculation loss (16.7 vs 9.5-11.1 ms/token in the issue; 13-21 vs 6-7 ms/token on a local 0.6B repro), exceeding the model time. New gates on the draft_model path (family match + 8x size asymmetry, `draft_spec_incompatibility_reason`), same intent as the existing eagle3 guard; the classic 0.6B-draft / 8B+-target pairing stays enabled. Also: the engine loop swallowed `asyncio.CancelledError`, making cancelled loop tasks complete "successfully" while the engine still reported running — the #1261 done-callback then logged `Engine marked dead: engine loop task ended unexpectedly (None)` for a live engine during start/stop churn; the cancel is now re-raised so `task.cancelled()` semantics hold.
- **GRPO rollout starvation of the host** (#1877): the memory enforcer only reacted between training iterations, so a long rollout (group_size × max_completion_len tokens) could drive the host to 0% free mid-iteration and swap-thrash the box. The rollout token loop now runs a cheap host free-memory probe every 64 tokens and aborts the job cooperatively (FAILED with a resumable reason) when free memory falls below a floor. New `GRPOConfig.generation_free_floor_gb` (0 = auto) and `FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB` (explicit 0 opts out; auto floor = max(4 GB, 5% of physical)). The probe also delivers cancel/abort requests mid-generation instead of waiting for the next iteration boundary.

### Changed
- **macOS app: bilingual UI with live switching + out-of-box onboarding.** The app now ships full Simplified Chinese alongside English (1,074 strings) and switches instantly from the window toolbar, the Welcome window or the menubar's Language submenu — no relaunch, so the managed server keeps serving. Sidebar reordered by frequency of use (Overview → Models → Server → Tools → General). Welcome flow trimmed to intro → setup (now with download source) → your Mac → starter model → done; the last step opens the app on Downloads/Models instead of sending users to the web dashboard.

### Fixed
- **boundary-snapshot lowrank factors store as BF16 regardless of source dtype** (#1879 follow-up): F32-source GDN ssm states (real Kimi-48B path) previously emitted F32 u/v factors — ~31MB of the ~50-77MB per-request snapshot. Factors now always serialize BF16 (reconstruction widens back to the source dtype recorded in a new `orig_dtype` spec field; legacy snapshots without the field keep the old behavior). Halves the dominant snapshot cost and writer per-item time; error is bf16-epsilon on factors, bounded by the probe9 perturbation robustness margin.
- **per-request latency: boundary-snapshot cleanup no longer stalls the scheduler** (#1879, fix for the fixed ~0.7-0.9s per-request cost): `cleanup_request` blocked up to 2.0s on the writer lock while the writer serialized the next request's ~50-60MB snapshot; measured med ~0.9s of scheduler-thread stall per request (max_tokens=1 wall 989ms, of which ~0.9s was this lock). Removal is now deferred to the writer thread (FIFO under the same `_writer_busy`, same late-rename safety); measured cleanup stage 0.2ms, max_tokens=1 wall ~491ms median under noisier machine state. Tests updated to the deferred contract.
- **KV dtype safelist bypassed on alias names** (#1883): serving by alias silently served int4 KV cache where the sliding-window safelist requires bf16, on the same checkpoint that correctly downgraded when served by full snapshot path — the alias lookup never consulted the local model store. Alias resolution now probes the store so the safelist applies identically.
- **qwen4_moe vision checkpoints crashed at startup** (#1884, closes #1885): serving a vision-capable checkpoint of an arch mlx-vlm does not support died with `Model type qwen4_moe not supported` (missing `mlx_vlm.speculative.drafters.qwen4_moe`). The vision-subconfig catch-all is guarded by an `mlx_vlm_supports_model_type` probe and unsupported archs serve as LLMs with explicit mtp eligibility instead of crashing.
- **cotrain replay walker skipped every stream** (#1889): `cotrain_drafter` harvested 43 streams (4398 cycles) but saved the markov head with `steps=0` — the replay walker disagreed with the harvest committed-token contract, so every stream was silently skipped; walker now walks committed cycles in the harvest order and the saved head reports real step counts.
- **test hygiene** (#1886): the 4 permanently-red `test_prefix_boundary_path_parity.py` cases (chat-path plumbing dropped during the oMLX backend integration, merge 8438e840) are quarantined in `tests/unit/debt_modules.txt`; the feature re-add is a follow-up on the new engine path.
- **MTP requests silently routed to n-gram speculation** (#1887): with `--spec-decode mtp` on qwen4_moe, the serve boot injected the native MTP head correctly but the per-request router then sent every request to n-gram suffix speculation — the MTP chain never drove a single decode cycle. The MTP decode marker is now armed on successful injection so routed requests actually use the MTP chain.
- **boundary snapshots: lowrank factors now always BF16** (#1888, follow-up to #1882): on Kimi-Linear-48B the GDN ssm states accumulate in F32, so the lowrank factorizer emitted F32 u/v factors — ~31MB of the ~50-77MB per-request snapshot and most of the writer's ~1s per-item serialization. Factors are now serialized as BF16 regardless of source dtype, with an `orig_dtype` field so reconstruction widens back to the source dtype (no silent downcast).
- **macOS app onboarding:** the chosen model download source was never saved; recommended-model downloads were fired before the server existed and always failed; the "Server & Performance" / "Advanced Features" fields on the recommendation step were never applied (removed); recommendations pointed at GGUF and full-precision repos (now verified MLX 4-bit / MXFP4 repos); the Agent use-case card had no icon.
- **macOS app copy:** 39 stale English catalog values overrode the code (e.g. "Default 8000", "Welcome to oMLX", "Install & Restart" on a button that opens a review sheet); the Chinese catalog leaked raw keys such as `downloads.card.view_upstream`.
- **macOS app:** Start/Restart failures in the server card are shown instead of being silently dropped; the empty model library and idle Overview now link to Downloads/Models; the library no longer repeats each model id twice and the delete icon stays quiet until hovered.
- **per-request TurboQuant KV quantization signal** (#1890): mid-generation TurboQuant KV conversion (fp16 → 4-bit KV) silently changed generation precision — matched-subset eval avg 0.812 → 0.625 across 3 runs, with regressed tasks verbose-but-wrong and no client-visible indication. The scheduler now flags each request whose KV cache is converted (all 3 conversion sites) with a WARNING log carrying the request id; chat responses carry `kv_cache_quantized_bits` (non-streaming: response field + `x-fusion-kv-quantized` header; streaming: final chunk field) so precision-sensitive consumers can detect or exclude these generations. New `FUSION_MLX_KV_TQ_DISABLE=1` turns the auto-enable off entirely for evals / regression suites.
- **macOS app loopback-only listen address + no-data stat tiles** (#1894): the server-card address picker could offer non-loopback listen addresses (violating the #1492 loopback-only rule) — it now only lists loopback hosts; idle Overview/stat tiles that have no data yet show an explicit no-data state instead of misleading zeros; model titles no longer overflow with long ids.

## [0.10.84] - 2026-12-04 — doctor native-kernel visibility + restart-stable distributed model resolution

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Unknown bare model ids on `/distributed/load_shard` now fail with a loud 400 instead of resolving against the server CWD (#1839) | on | pass an absolute path or a configured alias |

### Added
- **doctor native-kernel visibility + one-command router build** (#1835): `fusion-mlx doctor` (and `start.sh doctor`) gained a "Native Kernels" section reporting whether the fused MoE router extension is built and whether it is enabled/auto-enabled/force-disabled (OK when active; WARN "not built" with the build hint when missing; WARN when built but forced off). New `scripts/build_moe_router.sh [python]` builds and installs the extension into `fusion_mlx/custom_kernels/moe_router/` in one command (cmake + nanobind, smoke-tested).

### Fixed
- **restart-stable distributed model resolution** (#1838, #1839): bare model ids on `/distributed/*` resolve against (in order) `FUSION_MLX_MODEL_DIR`, `model.model_dirs` from `settings.json` (restart-stable — the env var dies with the process, e.g. after crash auto-recovery), and `~/.fusion-mlx/models`; each accepts a plain subdirectory or an HF-cache snapshot dir. Bare alias names map through the server-wide alias registry first. Unknown ids fail with a loud 400 naming the searched roots instead of silently resolving against the server CWD and 502ing on a missing checkpoint.

## [0.10.83] - 2026-12-03 — fused MoE router auto-enable + inkling2 compiled verify + PP capability landing

### Behavior changes this release

| Change | Default | Rollback |
|---|---|---|
| Native fused MoE router auto-enables when the Metal extension is built (#1828) | on | `FUSION_MOE_FUSED_ROUTER=0` |
| `/distributed/*` routes mount under profile `standard` (modality `distributed`) and `load_shard` loads only the shard's layers (#1830, #1836) | on | `--profile lite`, or `disabled_modules: [distributed]` |
| `pipeline_step` applies a causal mask on multi-token prefill (#1829) | on | none (previous bidirectional prefill was a correctness bug) |
| GRPO/RFT rollouts encode through the chat template by default (#1822) | on | `use_chat_template: false` |

### Added
- **auto-enabled native fused MoE router**: Kimi-style MoE layers (256 experts, top-8, sigmoid scoring) now route through a native Metal kernel (`custom_kernels/moe_router`, #1823) that fuses bias-add + exact top-K + renormalize + scale into one dispatch — automatically, when the extension is built, with no configuration (#1828). Measured on Kimi-Linear-48B-A3B decode (dedicated M2 Max, 8/8 paired rounds, n=256): 16.66 → 15.65 ms/token (~6%). Installs without the built extension keep the original chain (debug log); `FUSION_MOE_FUSED_ROUTER=0` forces the original chain (rollback), `=1` force-enables with a visible load-time failure when the extension is missing; out-of-domain configs fall back with a one-time notice; a first-call native error reverts the class to the original chain for the process instead of crashing serving; composes with `moe_compile_enabled` (verified).
- **opt-in MoE decode compile**: new model setting `moe_compile_enabled` (env fallback `FUSION_MLX_MOE_COMPILE=1`) wraps each MoE block's mlp with `mx.compile` at load time. Measured on Kimi-Linear-48B-A3B b1 decode (M5 Max): 8.46 → 7.37 ms/token (-13%). Default off; no effect on dense models (#1820).
- **inkling2 compiled verify path** (#1824): DSpark speculative verify runs through compiled R-row verify units with fused same-input projections (verify_attention, verify_experts, gather kernel) — the verify pass is the repetition-domain bottleneck at high draft widths.
- **inkling2 compiled decode** (#1807, #1813): opt-in compiled decode visits wired into the serve load path, plus a gated SDPA decode path and breaker accept telemetry.
- **out-of-box bench ergonomics** (#1801, #1806): `fusion-mlx bench` resolves short model aliases against the local model dir and reports paired-round comparisons by default on Apple Silicon.
- **generic model pin/unpin routes** (#1802, #1803): pin/unpin works for any resident-capable model, not just LLM engines.
- **partial shard loading for pipeline parallelism** (#621, #1836): `POST /distributed/load_shard` now reads only the `[start, end)` layer tensors from disk (safetensors header scan + filtered loader + lazy construction; off-shard layers released before eval) — a PP node no longer pays full-model RAM for a layer slice. Unsupported checkpoints fall back to a full load with a loud warning. `/distributed/*` mounts under profile `standard`/`full`; `lite` answers with a specific 404 naming the flag to re-enable (#1827, #1830).

### Fixed
- **pipeline_step causal mask** (#1826, #1829): multi-token prefill over a shard used bidirectional attention — a real correctness bug. The mask is now `create_attention_mask(hidden, None)` (causal for seq>1, none for a single token).
- **rotating sub-cache round-trip** (#1825, #1831): inkling2 functional ring decode exposes a rotating sub-cache as a 6-tuple with `None` meta; the state handler persisted it verbatim and `RotatingKVCache.from_state()` crashed on cache-hit requests. Meta is now derived from the live buffer when the state carries `None`.
- **spec-verify bonus token sampling** (#1817, #1819): the bonus token after a fully-accepted draft block was taken greedily even at temp > 0 — sampled now, matching the non-spec decode distribution.
- **TTL sweep + admin pool unload** (#1815, #1818): the pool TTL sweep honors `default_ttl` (previously only per-model TTLs fired), and an admin endpoint can unload a specific resident model.
- **GRPO/RFT rollout sampling** (#1821, #1822): rollouts encode prompts through the tokenizer's chat template (`use_chat_template`, default on) and support a repetition penalty (default 1.1). Raw encode + a bare temperature sampler drove instruct models into repetition loops, collapsing usable reward density to ~10-15% on live GRPO rounds (reported from fusion-trainer #148).
- **GRPO job events durability** (#1832, #1833, #1834): the jobs polling payload exposes the `events` array and persisted events survive a service restart/reload.
- **loopback proxy hijack** (#1804, #1809): `no_proxy` is pinned at boot so a macOS system proxy cannot intercept 127.0.0.1 traffic.
- **single-model boot target via settings aliases** (#1808, #1810): single-model serve now resolves bare names through the alias registry/settings instead of failing.
- **Metal wired footprint in status** (#1799, #1800): `start.sh status` reports the physical footprint (includes Metal wired buffers holding weights/KV) alongside RSS; warns when `footprint(1)` is unavailable.
- **billing header strip** (#1796, #1798): the renamed `x-fusion-billing-header:` is stripped from system prompts alongside the old name (kept one release for in-flight sessions) in both the Anthropic adapter regex and the system-block prefix filter.
- **inkling2 serve-path spec fixes** (#1792, #1795) and sliding-window KV sliced to the visible range + cross-attach vocab config (#1805); wrapped-ring decode bias fix (#1807).
- **w4a8 fused matmul fallback** (#1816): corrected fallback argument order in the Phase-C kernel path.
- **lint scope** (#1814): `fusion_mlx/patches/` excluded from black to match ruff.

### Internal
- Vendor checksum refresh for inkling2 patch changes (#1811); inkling2 G5 vendor checksums (#1811).

## [0.10.82] - 2026-11-30 — Inkling-2 DSpark serving + distributed FT drill + per-sample loss weighting

### Added
- **#1782**: Inkling-2 DSpark speculative decode serving (PR #1785). `model_type: inkling2_loop` checkpoints (mlx-lm upstream PR 2086) serve via a vendored model package with a self-contained DSpark generator (propose-verify inside the generator; per-request sessions on the scheduler); spec-route maps `inkling2_loop → dspark`. Serve-path wiring for both the external DSpark drafter and the bundled `mtp.safetensors` drafter shipped in oQ4e-mtp checkpoints (`model_settings.inkling2_dspark_path` cross-attaches a drafter to checkpoints without one), plus a one-shot oQ runtime layout converter with a hash-keyed cache (`~/.fusion-mlx/converted-inkling2/`). Stand-downs: TurboQuant KV disabled for inkling2_loop (CacheList KV layout unsupported), KV dtype pinned bf16 via the sliding-window safelist, served as a text LLM (mlx_vlm has no inkling2 class). Known limitation: serve-path wall-clock speedup is NOT yet achieved (per-row MoE prefill loop dominates; gate-4 optimization tracked in #1782) — greedy bit-equality on the serve path is verified (6/6 across two windows).
- **#1782 gate-3 telemetry**: per-step accept histogram + per-request spec-token accounting on the self-contained spec path; `spec_session_summary` INFO log on session close (plain scheduler tokens per request = response `completion_tokens` - accepted); new `/metrics` series `dspark_serve`/`inkling2_serve` (cycles_total, accepted/drafted, accept_rate, step_histogram).
- **#1787**: per-sample loss weighting for SFT (PR #1790). `FineTuneConfig.sample_weight_key` — each train.jsonl row carries that field (e.g. `"weight": 0.5`) and the row's token CE losses are scaled by it (weighted mean CE); validation rows stay unweighted; default-off jobs are unchanged. On-policy distillation consumption (fusion-trainer #145): teacher endorsement per rollout written as the row weight.
- **#1765**: physical 2-Mac distributed fine-tune drill (PR #1788). `scripts/distributed_drill.py` parameterized N-rank drill under the loopback-only iron law (bidirectional ssh tunnels); main leg + SIGKILL-rank1 kill-resume leg both bitwise loss parity across two physical Macs; runbook `docs/distributed-drill.md`.

### Fixed
- **#1789**: `--spec-decode none` now disables the Inkling-2 bundled DSpark drafter (the checkpoint ships `mtp.safetensors`, which auto-attached regardless of the CLI master switch; same coexistence gate as the n-gram block).

## [0.10.80] - 2026-11-28 — /v1/completions logprobs + VLM engine logprobs plumbing

### Fixed
- **#1763**: `/v1/completions` forwards `logprobs`/`top_logprobs` to the chat lane (the #1759 fix covered `/v1/chat/completions` only) and converts the chat `ChoiceLogProbs` shape into the legacy completions 4-array shape (`tokens`/`token_logprobs`/`top_logprobs`/`text_offset`) on both the non-streaming remap and the SSE rewrite. Also: `VLMBatchedEngine` dropped the logprobs flag entirely (#1756 plumbed `BatchedEngine` only), so every VLM-family model — including Qwen3.8-27B — returned `logprobs: null` even on the chat route; the engine now mirrors the batched plumbing on generate/stream outputs. `echo` is declared on the request model and rejected with a visible 400 instead of being silently dropped (prompt-token scoring is not implemented engine-side yet — tracked as follow-up for the fusion-trainer #128 teacher-scoring consumer).

## [0.10.79] - 2026-11-28 — GaaD: grammar-forced tokens compose with the MTP draft path

### Added
- **#1730**: Grammar-as-a-Drafter (arXiv 2611.28349) composition — grammar-constrained requests now speculate through the MTP draft path with matcher-driven masking instead of being blanket-disabled (#1441). Greedy singleton K=1 cycles only (`chain_k` forced to 1 for grammar rows): the draft masks with a `deep_copy()` fork of the authoritative llguidance matcher (speculative, never advances real state), while verify/bonus positions mask and consume sequentially on the authoritative matcher so every position sees the grammar state left by the tokens before it. Wired in both MTP implementations (`patches/mlx_lm_mtp/batch_generator.py` — the live `--enable-mtp` hot loop — and the vendored `scheduler/_mtp_vendored.py` path), with `_decide_spec_method` forcing METHOD_MTP for grammar rows when the MTP decode path is loaded. `FUSION_MLX_MTP_GRAMMAR=0` restores the blanket disable; non-llguidance matchers, non-greedy sampling, co-existing logits processors, and batched grammar rows still fall back to #1441 no-MTP.

### Fixed
- **#1730**: two defects surfaced by live 27B verification. First, `GrammarMaskRing`-wrapped processors were invisible to the MTP eligibility check (`isinstance` test missed the ring), letting grammar requests activate the MTP hot loop with unmasked verify logits — matcher desync and corrupted emission (`{{` … missing `}`). Second, ring prefetch workers hold a RefCell borrow of the matcher while compose calls `compute_bitmask()`/`deep_copy()` from the batch thread, raising `RuntimeError: Already borrowed` probabilistically; all compose-side matcher access now drains the ring worker first, and `apply_bitmask` accepts the raw int32 bytes buffer llguidance returns.

## [0.10.78] - 2026-11-28 — capacity policy guide + model_dirs discovery + load-error surfacing

### Added
- **#1743 (PR #1760)**: `docs/capacity-policy.md` — how to host a multi-agent role team on one local host using the existing capacity levers: admin model-manager unload/load/status endpoints, the TTL stack (`ttl_seconds` per model, `FUSION_MLX_DEFAULT_TTL_SECONDS`), pinning, LRU eviction, and the heavy admission preflight; includes a scriptable unload-before-load playbook, lightweight role-model sizing guidance, and honest concurrency-budget guidance (no fresh benchmark; measurement method via queue-wait metrics).
- **#1756 (PR #1759)**: OpenAI-compatible `logprobs` / `top_logprobs` on `/v1/chat/completions` (both non-streaming and streaming) are now honored end to end. Previously the fields were accepted and silently dropped (response `logprobs` always null). Token log probs are captured in the scheduler thread (host copies, bf16-safe) so cross-stream GPU consumption cannot fail the request, and the streaming adapter switches to the full chunk builder for constrained rows.

### Fixed
- **#1716 (PR #1757)**: process-mode training children now have an RSS hard stop on by default. Previously the #1483 watcher was disabled entirely when `FUSION_MLX_TRAIN_HARD_STOP_RSS_GB` was unset, so a ballooning child died to the external OOM killer (exitcode -9) with no enforcer and no record. Unset now derives a default (child memory budget +25% non-MLX headroom, capped at 85% of physical memory); an explicit `0` still opts out; kill notes record the limit source. VLM training children gain the watcher.

### Fixed
- **#1758 (PR #1761)**: two defects. First, models under secondary directories in settings.json `model.model_dirs` were never discovered — `ServerConfig` only carried the primary `model_dir`, so boot discovery and `/v1/models/rescan` scanned one root (workaround was symlinking into the primary dir). `ServerConfig.model_dirs` now resolves from settings (explicit `--model-dir` keeps per-run precedence), and both boot discovery and rescan scan every configured root. Second, model load failures on the admin routes collapsed into a generic `500 "Internal server error"`, hiding the loader's diagnosis (e.g. `Model type inkling2_loop not supported`); unsupported architectures now return 422 with the loader's message and other failures keep 500 with the real detail.

## [0.10.77] - 2026-11-28 — activation readout for the trainer path + model-dir fixes

### Added
- **#1751 (PR #1754)**: admin-plane activation readout and guarded single-tensor delta apply for the trainer's path-1 skill conditioning. `POST /admin/api/fine-tune/activations` returns per-layer hidden states (full transformer block, i.e. after its MLP) for a batch of conversations or raw texts, base64 float32, with position picking (`all` / `last` / explicit int list) and token ids echoed per picked position; the forward runs on the engine's MLX executor under an engine lease. `POST /admin/api/fine-tune/apply-delta` applies a same-shape delta to one late-MLP-layer tensor with fail-visible guards (path must be `model.layers.<i>.mlp.*`, layer must be within `late_margin` of the end, target dtype must be floating point so quantized/packed checkpoints are refused, delta via `delta_path` safetensors file or inline `delta_b64`), keeps an in-memory snapshot for `POST /api/fine-tune/rollback-delta` (by apply id or all for a model), and `GET /api/fine-tune/delta-status` lists applied deltas. Applied deltas are ephemeral — in-memory weights only, lost on engine unload/reload — and every response states `ephemeral: true`. Policy (eval gates, anti-poisoning) stays trainer-owned.

### Fixed
- **#1752 (PR #1753)**: two defects on the `serve --model-dir` multi-model path. First, `resolve_model_id` double-hop 404: directory-name discovery plus alias resolution rewrote requests to the HF repo id, which is not a registry key in that layout, so previously working multi-model setups returned 404 (when the alias target is not a discovered entry but the raw id is, the raw id is kept). Second, the pool-wide `--trust-remote-code` flag was not wired through to per-model loads — a new `ServerConfig.trust_remote_code` field is forwarded as the pool default and used when no per-model admin setting exists (per-model setting keeps precedence).
- The admin web bridge engine client honored ambient proxy environment variables (`HTTP_PROXY` / `ALL_PROXY`), so on machines with a local proxy the loopback engine calls were routed through the proxy and failed with 502 (PR #1750). The client is now created with `trust_env=False` — the engine URL is always loopback — with a regression test that sets hostile proxy env.

## [0.10.76] - 2026-11-27 — auto tool parser streaming: split end markers + end-of-stream flush

### Added
- **#1730 (ask 1)**: tool-bearing chat requests are now grammar-constrained on the tool-call span for Hermes/Qwen3-family tokenizers (the Hermes tool_call begin/end markup). The tools' JSON schemas are compiled through llguidance structural tags into a Lark grammar, so malformed or partial tool-call JSON (the "tool calls degrade to plain text" class) becomes unreachable at decode time instead of merely repaired post-hoc. Opt out with `FUSION_MLX_TOOL_GRAMMAR=0`; the constraint is skipped loudly (logged) when the tokenizer does not use tool-call markup, or when structured outputs / an explicit grammar already constrain the request. Closes the emission-side root cause of #1694; the #1694 streaming flush fix (below) stays as defense-in-depth.

### Fixed
- **#1742**: `score_completions` rejected reward-model adapters that carry value-head tensors — mlx-lm's adapter validation compares every adapter tensor against the base model's LoRA parameter set, so RLSL reward adapters (`value_head.*`) failed with "contains incompatible tensors". Reward loading now loads the base model without the adapter, splits `adapters.safetensors` by the `value_head.` prefix, applies the LoRA tensors through the normal path and the head tensors onto the attached value head; unknown tensors still fail loudly. Related: GRPO remote-reward failures (HTTP error, unreachable server, timeout) now degrade the batch to zero rewards with a logged warning instead of raising past the training loop.
- **#1694**: `AutoToolParser.extract_tool_calls_streaming` required a complete end marker inside the current delta — streamed Qwen3 JSON arguments routinely split markers across chunks, so the whole tool call was swallowed (parser returned None forever with no flush) or partial markup leaked as plain content. Completion is now detected over the accumulated text with per-request dedup (`_emitted`), deltas are suppressed while a marker is open, and a new `finish(current_text)` flush lets `streaming.py` emit any call completed in the final tokens instead of discarding it.

## [0.10.75] - 2026-11-26 — custom ceiling governs the prefill abort path

### Fixed
- **#1722 (ask 3)**: `memory_guard_custom_ceiling_gb` was honored by the wired-limit arming and the enforcer's hard limit but NOT by `_get_abort_limit_bytes()` — the prefill abort path kept using the machine-derived static/metal cap, so a configured custom ceiling silently failed to constrain aborts and the effective number differed from the configured one with no explanation. Custom tier now constrains the abort line (min of static/custom/metal); `start()` with `tier=custom` logs the full ceiling composition in one line.

## [0.10.74] - 2026-11-26 — single-model memory-hold + temp=0 log fidelity + durable CLI shim

### Fixed
- **#1722 (parts 1+2)**: sustained soft memory pressure no longer aborts the only loaded non-pinned model. The #1473 busy-victim escalation was aborting the sole serving engine's 131K prefill every poll; the client retry recreated the identical pressure (10+ consecutive aborts), and the post-abort unload turned the churn into a 503 admission loop until restart. Soft-tier escalation now holds on the single-model case with a throttled warning carrying usage/target/ceiling; hard tier and training abort unaffected.
- **#1723**: OpenAI `/chat` entry log reported `temp=0.7` for explicit `temperature=0` requests (falsy-zero). Only an absent/unset value falls back to the default now; greedy requests are distinguishable in the log.
- **#1733**: the app-managed `fusion` CLI shim no longer hardcodes the mounted DMG bundle path (durable copy under `~/.fusion-mlx/bin` when the bundle is on `/Volumes` or unwritable), no longer takes over a standalone `fusion` already on PATH, and no longer rewrites a user-managed or already-current shim on relaunch.

## [0.10.73] - 2026-11-26 — host-pressure shed + VLM TurboQuant flag + queue-wait observability

- Fixed: **memory enforcer sheds load when the HOST runs low (#1711/#1719)** — the soft/hard watermarks only watched the process footprint against its own ceiling, so when co-tenants grew, macOS ran out of memory while this process was flat and under the ceiling: three jetsam-style SIGKILLs on 2026-11-25 with `/v1/health` reporting `avail=6.6%` and zero enforcer lines in all three log rotations. The enforcer now applies a host-pressure floor: when host available memory drops below `FUSION_MLX_HOST_MIN_FREE_GB` (default 8.0 GiB, 0 disables), pressure is floored at "soft" (LRU eviction + admission pause); below half the reserve it escalates to "hard".
- Fixed: **`--kv-cache-turboquant` honored on VLM engines (#1712/#1721)** — the CLI flag printed the boot banner but never reached the scheduler on `VLMBatchedEngine` (only `model_settings` was read, where every `qwen3.8` entry has `turboquant_kv_enabled=false`). KV stayed fp16 at 64 kB/token through a 131,072-token chunked prefill, pushing the process to 121.7 GB vs the 127.5 GB ceiling with 10+ abort→retry loops. The operator-explicit flag now wins over a settings-file false (same precedence as the text-LM engine), so early per-chunk TQ conversion caps prefill KV at the packed size.
- Added: **queue wait surfaced separately from TTFT (#1717/#1720)** — a 25-token request sat 113s between the engine-level `add_request` log and the actual scheduler insert (single-worker MLX executor busy with a contended step), then decoded at 0.3 tok/s: 277s total for "pong" while TTFT reported 3.59s. The arrival → scheduler-insert wait is now logged (WARNING at insert when > 1s, one-time INFO at first token) and reported as a `queue_wait=` field in the `| completed |` summary line; `ttft` continues to measure from generation start.

## [0.10.72] - 2026-11-25 — TurboQuant stream fallback + Metal load retry

- Fixed: **TurboQuant source quantization on threads without a default GPU stream (#1712/#1713)** — long-context serving with k8v4 hit a sticky failure: `mx.eval` inside the fp16 → quantized conversion raised "There is no Stream(gpu, 0) in current thread" on threads with no default stream, and because the fp16 cache never converted, the conversion re-ran and re-raised on every subsequent request (1530 consecutive 400s until restart). The quantize-in now retries inside an explicit default-GPU-stream context with a `#1712` WARNING; other errors still propagate.
- Fixed: **model load retried once on Metal command-buffer timeout (#1711/#1714)** — a single timed-out Metal command buffer during a large model load (`kIOGPUCommandBufferCallbackErrorTimeout`, seen loading a 48B model under memory pressure) used to fail the whole engine boot; LLM and VLM load paths now retry once on that error class. Note: the three 09:42/09:54/10:10 process deaths in #1711 ended with no Python traceback — an out-of-process (jetsam-style) kill under `oom_risk=high`; shedding resident models under that condition is tracked as follow-up investigation in the issue.

## [0.10.71] - 2026-11-25 — cache durability + warm-replay admission + Kimi tool-call id canonicalization

- Added: **LSA decode-time repair quota (`lsa_repair_pages`, #1709)** — bounded decode-time page repair for LSA models instead of unbounded work.
- Added: **low-rank factorization for GDN recurrent states in boundary snapshots (#1703)** — smaller boundary snapshot payloads on GDN/hybrid models.
- Fixed: **warm-list durable flush, block-store for replay caches, idle round latch (#1705)** — warm replay state survives restarts; replay caches backed by the block store; idle rounds latch instead of re-arming.
- Fixed: **warm replay prefill chunks held back while real traffic is present (#1708)** — replay prefill no longer competes with live requests for admission.
- Fixed: **history tool-call ids canonicalized for the Kimi wire format (#1704)** — prior assistant turns' tool-call ids are rewritten to the format Kimi-Linear expects, so multi-turn tool conversations don't desync on the wire.

## [0.10.70] - 2026-11-23 — uid-row registry epoch invalidation (tool-call degradation fix)

- Fixed: **scheduler uid-row registry entries outlive their generator epoch (#1694/#1700)** — after a mid-flight BatchGenerator reset (prefill-abort / cache-corruption paths), realignment could restore a dead request's sampler/logits-processors onto a live row whose recycled uid hit a stale registry entry, producing fluent but wrongly-formatted output (the "tool calls degrade to plain text" signature). Registry rows now carry the generator epoch they were registered in; both generator-discard sites bump the epoch and realignment treats stale-epoch entries as missing (keep current row state), making the unsound state unreachable.
- Fixed: **published dependency metadata rejected by PyPI (#1699)** — `mlx-lm @ git+...` direct reference in `project.dependencies` fails upload with 400 "Can't have direct dependency" (regression of the #348 class by #1667); published Requires-Dist is now `mlx-lm>=0.31.3` while the git-commit pin remains enforced for local/uv installs via workspace requirements.in and `[tool.uv]` overrides. (Shipped in the re-published 0.10.69; listed here for the record.)

## [0.10.69] - 2026-11-23 — mlx-lm 0d4d3d04f decode upgrade, min_tokens knob, streaming tool-parser hardening

- Added: **mlx-lm pinned to main@0d4d3d04f (#1667)** — offline decode on Qwen3.5-4B 4bit 118.7 → 156.5+ tok/s (+32%), closing the gap vs oMLX; 0.32.2 PyPI skipped (regression, 100.6 tok/s). VLM tool calling adapted to the 0.32 `_infer_tool_parser(tokenizer)` ABI (#1670).
- Added: **vLLM-parity `min_tokens` sampling param (#1683/#1686)** — EOS suppressed in the logits until N tokens were generated, preventing empty responses on prompts whose first-token distribution ties between a continuation and EOS. `MinTokensProcessor` in the scheduler, opt-in per request.
- Added: **server-wide `default_min_tokens` knob + greedy instant-stop diagnostic (#1690/#1695)** — `--default-min-tokens N` serve flag (default 0 = unchanged); applied when neither the request nor a model profile sets `min_tokens` (precedence: request > profile > server default). The scheduler now logs a WARNING when a greedy request stops after 0-1 tokens (the #1690 near-tie EOS signature) so server logs distinguish model behavior from a serving-path bug.
- Added: **runtime per-model TTL override + ollama `keep_alive` mapping (#1688)** — per-model residency override at runtime; ollama `keep_alive` honored, `keep_alive=0` unloads the model after the request.
- Added: **`gb_step_profile` pre/post/sample sub-timers (#1682/#1684)** and **decode-span generation rate in usage (#1692/#1693)** — finer training/inference diagnostics.
- Fixed: **mlx-lm ArraysCache zero-layer empty/merge crash (#1671/#1676)** — `SizedArraysCache.merge` no longer indexes layer[0] on an empty layer list (hit on GDN/hybrid models after rollback).
- Fixed: **BatchGenerator.close foreign-thread guard (#1678)** — close from a non-owning thread no longer races an active stream.
- Fixed: **distinct 504 `generation_timeout` for non-stream wall-clock timeouts (#1680/#1681)** — no longer surfaces as a generic 500 `chat_generation_failed`.
- Fixed: **hybrid-model prompt caches built via `language_model.make_cache()` (#1687)**.
- Fixed: **BatchKVCache decode mask fast path (#1691)** — removes per-step GPU syncs on the batched decode path.
- Fixed: **streaming tool parser resolution fails visibly (#1694/#1696)** — a resolve error used to silently disable tool-call parsing for the whole streaming request (tool markup leaking as plain content); it now logs a WARNING with a `#1694` marker and falls back to the auto-detecting parser before giving up.
- CI: release-notes audit workflow enforcing the mandatory "Behavior changes this release" section (eval#25 C-2).

## [0.10.68] - 2026-11-20 — image matting engine, voices catalog, model-config type overrides (#1663)

- Added: **image matting engine (#1663)** — `POST /v1/images/matting` background removal via a BiRefNet-lite engine (vendored pure-MLX port of moonbox-dev/BiRefNet_lite-MLX, MIT; fp16 weights ~88MB). Matting checkpoints (`config.json` `model_type: "birefnet"`) are detected as a new `image_matting` model type and routed to `MattingEngine` in the pool; the route returns an RGBA cutout or a grayscale alpha PNG (`output=cutout|mask`, `response_format=b64_json|url`) in the standard image envelope. Covered by `tests/unit/test_media_gaps_1663.py`; E2E verified against real fp16 weights (foreground 255 / background 0 on a synthetic target).
- Added: **`/v1/audio/voices` flat voice catalog (#1663)** — response gains `catalog`: every addressable voice (Kokoro builtins `kind=builtin` with prefix-derived `lang`, ready trained packs + reference bundles `kind=cloned`) as uniform `{id, name, lang, kind, preview_url}` entries for voice casting.
- Added: **`model-config.json` engine-type overrides (#1663)** — `models.<name>.type` (key = local model directory name) now pins the engine kind (`llm`/`vlm`/`embedding`/`reranker`/`ner`/`audio_*`/`image`/`image_matting`/`video`/`draft`) ahead of weight/config heuristics, so image/video models heuristics cannot express resolve correctly. Invalid values log a warning and are ignored.

## [0.10.67] - 2026-11-18 — VLM gradient-checkpointing guard coverage (#1647)

- Fixed: the #1648 idempotency guard covered only `mlx_lm`; `mlx_vlm.trainer.utils.grad_checkpoint()` has the same re-wrap-per-call behavior, so sequential VLM SFT jobs in a long-lived serve process still nested checkpoint wrappers (2x backward recompute per extra job). `ensure_grad_checkpoint_guard(include_vlm=True)` now patches the mlx-vlm entry point plus the `from .utils import grad_checkpoint` name bindings in `sft_trainer`/`orpo_trainer`, and is installed at the top of the shared VLM training body before `sft_trainer` is imported. Text-only paths never import mlx-vlm. Covered by `tests/unit/test_gc_guard.py`.

## [0.10.66] - 2026-11-16 — warm-list: time-based flush + token-id head reload (#1632)

- warm_list: time-based flush so cached prefixes are persisted on a schedule instead of only on shutdown.
- warm_list: accept token-id heads on reload (heads stored as token ids now resolve back to prompts).

## [0.10.65] - 2026-11-14 — token-level + sparse embeddings for retrieval, warm-list prefix pre-warming, qwen3_5 spec-decode wiring

### Added
- **Token-level embeddings on `/v1/embeddings` (#1624, PR #1627)**: opt-in `"return_token_embeddings": true` returns per-token final-layer hidden states (attention-mask trimmed) aligned with `token_ids`, plus `token_offsets` character spans when the tokenizer provides an offset mapping — the missing API for late-chunking pooling over token spans (arXiv 2409.04701). The pooled vector is still returned alongside. Models/paths without `last_hidden_state` fail with HTTP 400 instead of silently returning empty fields. The opt-in kwargs are forwarded to the engine/model only when set, so duck-typed embedding engines with strict `embed()` signatures keep working on plain requests. Covered by `tests/unit/test_embeddings_token_level_1624.py`.
- **Sparse (lexical) weights on `/v1/embeddings` (#1621, PR #1627)**: opt-in `"return_sparse": true` returns learned lexical weights per input as `{"token_id": weight}` (relu + max-pool over positions, per FlagEmbedding's encode_sparse). The BGE-M3 sparse head loads lazily from `sparse_linear.weight` in the model's safetensors or from `sparse_linear.pt` (torch required); per-position gather avoids materializing the (B,T,V) product so long inputs stay cheap. Missing head → HTTP 400. fusion-rag can consume it as a feature-flagged third hybrid-retrieval channel with BM25 fallback.
- **Warm-list store of hot prompt heads (#1623, PR #1623)**: at request end, the prompt head slice (first 1024 chars of a text prompt) persists into a bounded local JSON store (LRU by last_seen, entry cap 256, byte cap 2 MiB, atomic tmp-file flush).
- **Idle-time prefix warm replay (#1625, PR #1625)**: after a full idle window (default 600s) the engine loop queues prefill-only replay requests for the top-K warm-list heads (default 3, one per idle tick), so hot prefixes are resident in the cache tree before the next real traffic arrives. Runs through the normal scheduler path (`max_tokens=1`, `temperature=0`).

### Fixed
- **XLMRoberta reranker load crash (#1622, PR #1626)**: `load()`'s XLMRoberta branch referenced `self.model` — a rename miss (attribute is `self._model` everywhere else) — so loading any `XLMRobertaForSequenceClassification` reranker (e.g. `BAAI/bge-reranker-v2-m3`) crashed with `AttributeError` before serving. Regression test covers the full load path + `num_labels` extraction.
- **qwen3_5 speculative-decode wiring (PR #1620)**: eagle3/medusa layer resolution gated on `hasattr(model, "model")` and read `model.model.layers` single-hop; the qwen3_5 top-level model exposes `.language_model` instead, so draft heads never wired on the production `Qwen3.5-4B-MLX-4bit`. Resolution now goes through the multimodal wrapper.

## [0.10.64] - 2026-11-14 — distributed fine-tune job API, admission metastability guard, harness cache seams, thermal bench protocol

### Added
- **Distributed fine-tune job API (#1566)**: `POST /admin/api/fine-tune/distributed/jobs` fans a LoRA fine-tune out to N worker nodes via `POST /admin/api/fine-tune/distributed/worker` (per-node dataset, shared job_id, auth headers forwarded). Submitter = rank 0 and owns the adapter output; MLX ring rendezvous env (`MLX_RANK` / `MLX_WORLD_SIZE` / `MLX_HOSTFILE` as a temp-file path) is staged in the parent before the training process spawns, with `ring_base_port` (default 45100) assigning one port per rank. Job records carry a `distributed` block (role, rank, world_size, hostfile, nodes) visible from the standard `/admin/api/fine-tune/jobs` endpoints. E2E on 2 local ranks: both nodes COMPLETED 6/6 steps with identical loss, adapter landed on submitter. Real 2-Mac run untested (no hardware).
- **Harness cache-support seams (#1559)**: the two engine-side injection points fusion-harness v0.9.0 left open (evolution plan P1-2 / P3-1). `fusion_mlx/cache/probe_core.py` — one shared cache-probe implementation (chain-hashed block walk) now also covering the in-RAM radix trie: the admin `POST /admin/api/cache/probe` response gains `blocks_ram` / `ram_hit_tokens` / `cached_prefix_tokens` / `cache_index`, and `POST /harness/v1/cache/probe` exposes the same classification to consumer processes. `POST /harness/v1/tokens/count` serves real tokenizer counts. `fusion_mlx/harness_bridge.py` — consumer-side `RemoteTokenCounter` (CompactionConfig.token_counter) and `PrefixCacheAdvisor` (CompactionConfig.cache_advisor, only raises, every failure path returns 0 = harness falls back to config). `benchmarks/compaction_retention_bench.py` + `scripts/nightly_compaction_bench.sh` run the P3-1 prefix-reuse retention benchmark nightly (fixed vs advisor policy, fresh server per policy), never in PR CI.
- **Thermal-aware benchmark protocol (#1588)**: `fusion_mlx.bench.thermal` ships the protocol primitives — `record_idle()` (pre-run GPU idle with duration logging) and `ThermalTracker` (samples the scheduler's rolling decode ms/step during a run, summarizes `idle_before_s` / `first_window_ms_per_step` / `last_window_ms_per_step` / `drift_ratio`, with a post-run sample so short runs still report a last window). `fusion-mlx bench` gains `--thermal-idle-s` (default 0; 600 recommended for comparative runs) and always prints a thermal-state line in Results. Rationale: Apple Silicon throttles silently (7.2 → 14.5 ms/step over 10 sustained minutes, full recovery after 10 min idle, #1582) — comparative benches mixing cool and heat-soaked runs are invalid. Protocol + measured envelope documented in `docs/benchmark-thermal-protocol.md`.

## [0.10.63] - 2026-11-13 — RL resume + VLM QLoRA, TurboQuant SSD cold tier, DSpine T>0 sampled path

### Added
- **RL resume from numbered checkpoints (#1564, PR #1569)**: DPO/ORPO/GRPO can resume from an interrupted run — `resolve_resume_file()` resolves a checkpoint dir to the final `adapters.safetensors` or the newest `NNNNNNN_adapters.safetensors` (same convention as the SFT path); `DPOConfig`/`GRPOConfig.save_every` writes a numbered policy checkpoint every N steps (0 = final-only, previous behavior); `GRPOConfig.init_adapter_path` loads staged policy weights into the fresh LoRA tree with loud rank/num_layers validation (strict=False alone would silently train from fresh LoRA — the #1461 failure mode).
- **`memory_limit_gb` on every fine-tune endpoint (#1565, PR #1569)**: `GRPOConfig`/`RewardConfig` gain the field, forwarded to the #1473 training memory preflight already wired in the services. Every endpoint (SFT/VLM/DPO/ORPO/GRPO/Reward) now accepts an explicit admission budget; 0 = auto.
- **VLM QLoRA (#1567, PR #1584)**: `VLMFineTuneConfig` gains `quantize_base` + `quant_bits` (4|8) — the frozen language-model base is `nn.quantize()`d in place before the LoRA wrap instead of `method="qlora"` silently degrading to plain LoRA. No-op on an already-quantized base; vision tower stays full precision; `quantize_base` + `full_finetune` rejected loudly; `adapter_config.json` records `fine_tune_type: "qlora"`.
- **TurboQuant compression for the paged SSD cold tier (PR #1571 + #1576 + #1587)**: 4/8-bit compressed blocks at rest with canonicalized types in SSD signature checks, plus `FUSION_MLX_SSD_DIR` env override for the paged-SSD cache dir.
- **Event webhooks + SSE endpoint (P1-5, #1572)**: server-side event subscription surface for job/lifecycle events.
- **Telemetry prompt shape digests in `request_end` records (#1581)**.

### Changed
- **DSpine T>0 sampled rejection-verify scheduler path (#1577)**: offline rejection-sampling core + sampled path reads sampling params and sanitizes them; prefill-capture window bootstrap now default-off (behavior change; `FUSION_DSPINE_PREFILL_BOOTSTRAP=1` re-enables — it halved draft acceptance on every request after the first).
- **Spec-router abandon cooldown stops oscillation on failing methods (PR #1563)**; scheduler decode-step profile counters + overhead baseline bench (PR #1568); env-gated stage profiling + `start.sh --no-mllm` allowlist (PR #1580).
- `fused_gdn` renamed to `fused_divisive_norm` (placeholder FlashKDA deleted); `--kv-cache-turboquant` allowed in the `start.sh` arg whitelist (#1561).

## [0.10.62] - 2026-11-12 — Spark-TTS voice cloning unblocked, CI efficiency retrofit

### Added
- **Spark-TTS voice cloning unblocked (#1523, PR #1556)**: `mlx-audio` bump 0.5.3 -> 0.6.5 picks up upstream Neywa-Labs/mlx-audio#1140, which fixes the clone-mode failure (LLM emitted `<|im_end|>` as the very first token, then `feat_decoder` crashed on a 1-token semantic sequence). Verified by real clone E2E on the new pin: reference wav in, 4.18s audible output (peak 0.608, rms 0.084), no immediate EOS. The R11-B-F6 pin-guard test now parses the specifier with `packaging` and asserts the broken 0.4.4 release stays excluded, so future bumps no longer trip it. `FUSION_MLX_AGENT_TEST_API_KEY` (agent harness client credential, #1538) added to the routing env allowlist.
- **Speculative router acceptance feedback + telemetry (PRs #1553/#1555/#1557/#1558)**: request-shape telemetry for spec-route decisions, output-length gate + acceptance feedback wired into the spec router across eagle/ddtree/suffix paths, and MTP acceptance feedback via a global counter delta.

### Changed
- **CI efficiency retrofit (#1550, PR #1554)**: `cache: pip` on the lint and security jobs' setup-python (warm cache verified: "Cache hit for restore-key" on the second run); new `changes` job (dorny/paths-filter) gates the four heavy jobs (test 7-shard matrix, test-versions, chaos, eval) on code paths — docs-only PRs skip ~70+ macOS runner-minutes while required checks still report (job-level conditional, skipped = success; verified with an empty-commit PR where all heavy jobs reported skipped and lint/security still ran). Also reformats files merged unformatted via #1555/#1557/#1558.

## [0.10.61] - 2026-11-12 — cross-restart prefix persistence, agent compat matrix, spec-route benchmark, DSpine drafter

### Added
- **`boundary_prefix_persist` exposed via settings.json (#1537, PR #1541)**: cross-restart prefix snapshot persistence (block-chain + tail snapshots) is now configurable in the `cache` section of `~/.fusion-mlx/settings.json` (`boundary_prefix_persist`, `boundary_prefix_max_bytes`) in both cache-section loaders, instead of env-only. Prod-verified: 4.4k-token prompt, TTFT 28ms after restart vs 0.7s cold. Documented in `docs/config-reference.md`.
- **Agent compatibility matrix published (#1538)**: `docs/agent-compatibility.md` — 10 agent profiles measured on production (79 PASS / 0 FAIL / 9 SKIP). The agent harness now authenticates via `FUSION_MLX_AGENT_TEST_API_KEY` (auth-enabled servers returned 401, masking streaming tests as failures) and tolerates `message.content = None` from thinking models in the leak checks; `tests/unit/test_agent_harness_auth.py` covers both.
- **Production speculative-routing benchmark (#1539)**: `docs/benchmarks/spec-route-benchmark.md` + anonymized dataset (45,753 routing decisions over 61 days). Headlines: ddtree 44.5% mean acceptance, suffix 25.3% (stable 8 weeks), native MTP 5% (below the 20% abandon threshold — the router self-corrects away from it).
- **DSpine parallel-drafter speculative decode for Qwen3 targets (#1549, PR #1551)**: vendored Tencent DSpine core (Apache-2.0) with `--dspine-drafter-path`/`--dspine-block-size`; Qwen3-8B serve e2e geomean ~2.5x vs autoregressive (short chat 1.49x, math 4.28x, coding 2.56x). Greedy T=0 only.

### Fixed
- **Prefix-index hit path reuses the persisted terminal partial block (#1532, PR #1542)** — repeats one token past a stored prompt-end state no longer re-prefill up to block_size−1 tokens (measured: cached 8192 of 9629 → full reuse, including cross-restart via SSD lazy restore).
- **ArraysCache prefill chunk size aligned to block size (#1532, PR #1545)** — every stored block carries real state, so chunked prefill stores are block-complete.
- **Async prefix-snapshot flush window covered + warm-start no longer poisons the block store (PR #1547)**.
- **9 stale DFlash spec-decode tests repaired + upward-rewind cache no-op fix (PR #1552)**.
- **black 26.10.1 reformat for files touched by #1542/#1545 (PR #1546)** — CI lint was red on main from the unpinned-black drift.

## [0.10.60] - 2026-11-12 — tail snapshot reuse kills repeat-prompt re-prefill on hybrid models (#1532)

### Added
- **Tail snapshot for non-block-aligned prompts on hybrid models (#1532, PR #1535)**: hybrid (ArraysCache/GDN) models force paged `block_size=2048`, so the block-aware prefix store discards up to 2047 trailing tokens per prompt and every repeat request re-prefills the tail. After a single-request prefill completes — both paths process `tokens[:-1]` and leave the cache at the canonical generation-kickoff state `prompt_len - 1` — the scheduler now persists that full kickoff state as a tail snapshot via the existing boundary-snapshot SSD store, keyed by a domain-separated tail hash (block chain + `"tail"` + tail tokens + model name). On a repeat request whose full-prompt block-chain hit leaves `cached_tokens < prompt_len - 1` (or on a block-chain miss), admission warm-starts from the tail snapshot: cache objects are rebuilt directly from saved full states via the cache-type handlers (bypassing the block chain, which floors to full blocks), `cached_tokens = prompt_len - 1`, and only the final token remains to be prefilled. Gated to stateful non-sliceable caches (`_cache_list_needs_boundary_snapshot`), non-aligned prompts, VLM-free, existing `boundary_prefix_persist` config — batched traffic and block-aligned prompts unchanged. Covered by `tests/unit/test_tail_snapshot_1532.py` (20 tests: hash determinism/domain separation, capture gating, states-to-cache rebuild, warm-start field assignment).

## [0.10.59] - 2026-11-11 — per-request speculative draft width + acceptance counters over REST (#1528)

### Added
- **Per-request speculative draft width on the OpenAI chat/completions API (#1528, PR #1529)**: request bodies accept an optional `speculative: {"draft_tokens": 1-4}` field that overrides the server-default native MTP chain width for that request. The override is honored on the single-request pure-decode path (bench sweeps are serial); batched traffic falls back to the server default since the chain-K verify round is batch-uniform. The field is echoed back on the response (`speculative` on both ChatCompletionResponse and CompletionResponse) so the caller can tell an applied request from one that fell back — effect is verifiable via the new acceptance counters below. Out-of-range values (0, 5, negative) are rejected at parse time by pydantic validation.
- **Speculative-decode acceptance counters over REST (#1528)**: the vendored native MTP patch now accumulates `verifies` / `drafted` / `accepted` / `full_accepts` per server process. Exposed at two surfaces: `/v1/metrics` emits `fusion_mlx_spec_decode_{accepted_total,drafted_total,accept_rate,acceptance_length}` (labeled `strategy="mtp_native"`, `acceptance_length = accepted/verifies + 1`), and `/stats` returns `spec_decode.mtp_native` with the same snapshot. Counters are per process lifetime, reset on restart.

### Fixed
- **qwen35 tier-prefill tests skip when the fusion-lsa/hsa sibling packages are absent** (CI rest2 shard collection error — these deps live in sibling repos, not in CI requirements).
- **`ps` command PID matching no longer substring-matches runtime counters** (e.g. uptime `498444h26m` falsely containing a PID).

## [0.10.58] - 2026-11-10 — scoped-key routes accept admin session cookie (#1527)

### Fixed
- **macOS app got HTTP 401 on model load/list/unload while downloads worked (#1527, PR #1526)**: routes guarded by `verify_scoped_api_key` accepted only Bearer/x-api-key headers, but the app (FusionClient) authenticates by logging in once and sending the `fusionmlx_admin_session` cookie — it never attaches an Authorization header. Downloads worked because `require_admin` honors the cookie. `verify_scoped_api_key` now falls back to a valid admin session check, same policy as `require_admin`. Covered by `tests/unit/test_scoped_session_auth_1526.py` (cookie grants admin role; missing/invalid cookie still 401).

## [0.10.57] - 2026-11-09 — start.sh readiness timeout override (#1524)

### Fixed
- **start.sh killed boots that were seconds from readiness on oversubscribed hosts (#1524, PR #1525)**: the readiness deadline was hardcoded at 120 s. Under heavy system load (measured: load 200 on 18 cores, 6.5/8 GB swap) process init alone took ~114 s and model load degraded 4 s -> 32 s, so the deadline expired and the R-16 half-init cleanup killed freshly launched serve children — in the worst observed case in the same second `Application startup complete` logged. `FUSION_MLX_START_READY_TIMEOUT` now overrides the deadline (unset keeps the current 120 s + 60 s per preload model behavior), and the effective timeout is logged at start.

## [0.10.56] - 2026-11-09 — native MTP speculative decode repaired on the mlx-vlm path (#1522)

### Fixed
- **Native MTP speculative decode broken on the mlx-vlm (VLM) path (#1522)**: three seams between the VLM adapter and the `mlx_vlm_mtp` patch stack broke the chain-of-K draft cycle — (1) `VLMModelAdapter._forward` stripped `LanguageModelOutput` to bare logits unconditionally, so MTP calls made with `return_hidden=True` saw an unexpected shape (the full logits + hidden_states output is now passed through when `return_hidden` is set); (2) the patched `mtp_forward` in both `qwen35_vlm_runtime` and `qwen35_moe_vlm_runtime` did not accept `return_hidden`, dropping the post-norm hidden handoff the next draft cycle needs (both now return `(logits, mtp_out)` — same convention as the mlx-lm text-side MTP cycle); and (3) serve preflight failed to resolve `config.json` for side-loaded local checkpoints (plain directory paths are now read directly instead of the HF hub cache lookup), so MTP gating ran against the wrong model capabilities.
- **Vendor checksum manifest regenerated** after the `mlx_vlm_mtp` patch changes (`patches.checksums.json`).

## [0.10.55] - 2026-11-08 — deterministic replay provider for pipeline E2E (#1518)

### Added
- **`replay-dev` free deterministic replay model (#1518)**: a built-in zero-GPU pseudo-model for structural E2E runs — requests never touch the engine pool, executor, or GPU. Echo mode replies with the verbatim last user message; when the last user message contains the `[REPLAY_JSON]` marker the reply is a canned schema-shaped JSON object. Streaming (single-delta SSE) and non-streaming shapes supported, token usage always zero. `/v1/models` lists it with `capabilities: {"tier": "test"}` and `owned_by: "system"` so chat-default pickers never select it in production paths (the default resolver reads the alias/registry config where replay-dev is not registered). Reachable through fusion-gateway with no extra configuration. Seat-pinning guide: `docs/replay-provider.md`.

## [0.10.54] - 2026-11-08 — hybrid GDN KV-cache dtype default forced to bf16 (#1517)

### Fixed
- **`kv-cache-dtype` default int4 was a measured regression on hybrid GDN models (#1517)**: on Qwen3.8-27B-4bit (model_type `qwen3_5`, linear + full attention mix) the mlx-lm quantized-SDPA path pays dequant overhead on every step while the KV cache (64 KiB/token) is tiny next to the ~15 GB weight stream — KV8 decode ran 12.2 vs KV16 27.7 tok/s at 2K ctx (9.8 vs 23.7 at 8K), and peak memory did not drop either. Any serve deployment that did not pass `--kv-cache-dtype` explicitly silently ran the slow path. The Qwen3.5/3.8/next hybrid family is now safelisted to bf16 (alias metadata `hybrid_gdn`, HF `model_type` incl. `_text` inner variants, or name-pattern hit); explicit operator dtypes other than the default are still honored, and `--reasoning` still wins. Revisit only if a fused single-pass dequant attention kernel lands.

## [0.10.53] - 2026-11-07 — LSA serving: TurboQuant k8v4 coexistence, memory-budget gate, early prefill conversion (#1513)

### Added
- **TurboQuant k8v4 + LSA serving coexistence (#1513)**: `--kv-cache-turboquant k8v4` quantizes keys to 8 bits / values to 4 bits while LSA serving stays enabled — the selection index rebuilds from dequantized rows (top-64 agreement 0.99 at 8-bit keys; 4-bit keys measured 0.83-0.91 and are refused for LSA). `K8V4TurboQuantKVCache` carries the dual-width codecs; merge/extract and the SSD prefix-cache store/restore preserve the k8v4 packed states, and repeat requests hit `cached_tokens` with full accuracy. The mode now resolves through `_effective_turboquant_mode()` (CLI wins over the settings file; previously `--kv-cache-turboquant k8v4` silently served 4-bit v4 keys).
- **Early TurboQuant conversion for chunked prefill (#1513)**: the KV cache quantizes after the first prefill chunk instead of the post-prefill epilogue — prefill active memory grows at the packed ~24.8 kB/token instead of fp16's 64 kB/token (a 1.096M-token prefill held a flat 75.4 GB where the old path aborted at 424k tokens on the hard memory tier), and prefill attention runs the quantized `prefill_attention` fast path (~4.6x faster than fp16 in the linear phase). The #1423 outlier gate probes the first-chunk sample; a negative decision is final and the prefill stays fp16.
- **LSA memory-budget hard gate (#1513)**: `arm_lsa_memory_budget` arms the prefill memory guard with TQ-accurate KV bytes/token (24832 B/token on Qwen3.8-27B) and a unified-memory x 0.85 ceiling, extracting model dims from `model.config`/`model.args` (dict or namespace, nested `text_config`) at engine-setup time. Live boot logs the armed ceiling and max context; 4k/16k needle runs show zero false rejections.

### Fixed
- **Long LSA requests rejected with 400 before prefill (#1513)**: `enforce_context_length` resolved the model context via getattr-only probing; checkpoints exposing `model.args` as a plain dict (Qwen3.8-27B) fell through to the tokenizer cap (262144). `get_model_max_context` now reads dict configs and prefers the budget-derived LSA context.
- **k8v4 prefix-cache restore crashed with a concatenate shape mismatch (#1513)**: the SSD restore rebuilt codecs through the base TurboQuant class, inferring head_dim at 4 bits from the 8-bit packed width and dequantizing keys at 2x width. `rebuild_dequantized_kv` picks the codec width from the stored layer type.

## [0.10.52] - 2026-11-06 — admin 401 fix + XcodeGen migration + /v1/models default marker (#1509, #1510, #1512)

### Fixed
- **Admin UI 401 chicken-and-egg (#1509)**: two stacked bugs blocked all admin authentication (macOS app, web admin) once an API key was configured. `AuthPrecheckMiddleware` 401'd `POST /admin/api/login` itself — the header-only pre-check cannot see a body-carried key, and it did not honor the session cookie on post-login admin writes (login + auto-login now excluded; cookie + loopback-skip relaxation honored). Session cookies were also set `Secure` over plain http, which URLSession/Safari store but never send back — `_cookie_secure()` now flags Secure only for real https or `X-Forwarded-Proto: https`. Verified end-to-end on prod (login 200, cookie write 200, wrong-key/forged-cookie/no-key 401).
- **`/v1/models` default-model marker (#1512, #1511)**: the resolved default arrives as an HF repo id while catalog ids use flattened cache-key form — exact-equality matching never hit, `default_for_chat` stayed `None` everywhere, and downstream consumers degraded to first-entry order (agent-studio silently ran a 0.6B model for all seat agents). Matching now normalizes both sides (`/` → `--`), and the response gains a top-level `default` field (catalog id when listed, else the raw resolved id).

### Added
- **XcodeGen project generation (#1510, #1508)**: `apps/fusion-mac/project.yml` is now the source of truth for the macOS app project; the pbxproj becomes a generated artifact. `build.sh` auto-regenerates when the spec is newer and fails the build on orphaned Swift sources — the #1504 missing-sources failure mode is now structurally impossible. MarkdownUI SPM dependency declared; `package_dmg.sh` mount-point parsing fixed for suffixed volumes (tab-separated hdiutil output).

## [0.10.51] - 2026-11-06 — #1505 restart forensics + macOS app build restoration (#1504, #1506)

### Fixed
- **`ngram_spec` snapshot DEBUG flood throttled (#1505)**: hybrid-GDN sessions with high acceptance emitted one "snapshotted N non-trimmable cache(s)" DEBUG line per spec step (~30 lines/s) on the event loop's synchronous logging path — the same wedge shape as the /metrics scraper flood (#1314). Now throttled to once per 60s.
- **`/health` reports `started_at` (#1505)**: process-start epoch lets eval harnesses distinguish an engine restart (pid/started_at changed) from a transient network blip without scraping logs.
- **`start.sh` keeps timestamped log copies (#1505)**: `server.log.<ts>.prev` survives double-restart overwrites; a repeat restart no longer destroys the only crash evidence (root cause of the lost 07:00-07:19 window in the #1505 investigation).
- **macOS companion app restored to compilable + packaged (#1504)**: 10 orphaned Swift sources re-registered in project.pbxproj (app had been unbuildable since Jul 25), 12 compile errors fixed, 194 app tests green. `packaging/build.py` now maps vendored wheels (mflux-fusion) to file:// URIs so venvstacks lock works without registry lookups. `--lsa-map` registered in `ps` value flags; `--enable-lsa` in the non-routing flag allowlist.

### Investigation notes (#1505)
- The 08:22 "engine restart" was a whole-machine reboot (kern.boottime 08:21:59) + supervisor auto-start — not an engine defect.
- fusion-tray SIGKILL at launch (codesigning Launch Constraint Violation) filed as fusion-supervisor#108.

## [0.10.50] - 2026-11-05 — stop clean-path exit fix (#1501)

### Fixed
- **`start.sh stop` exited 1 on the clean path and skipped the watchdog reap (#1501)**: regression from #1499 — `lsof` exits 1 when no listener matches, and under `set -o pipefail` that failed the sweep assignment, so `set -e` aborted `do_stop` right after the graceful kill, before `Server stopped gracefully` and before `_stop_watchdog_parent`. A `--watchdog` parent was then left free to relaunch the server the operator just stopped. All three lsof-in-assignment sweep pipelines now neutralize the status, and the `[[ -z ]] && break` (same trap when leftovers exist) is an `if` statement.

## [0.10.49] - 2026-11-05 — fresh-boot empty model dir + stop port verification (#1498, #1499)

### Fixed
- **Fresh machine first boot failed when `~/.fusion-mlx/models` did not exist (#1498)**: `discover_models()` raised on the missing directory, so a brand-new install could not start at all. A missing model directory is now a valid boot state — the directory is created and discovery returns an empty set (log line points at `fusion-mlx pull`). An uncreatable directory still fails loudly with the underlying `OSError` context.
- **`start.sh stop` reported "stopped gracefully" while a leftover listener still held the port (#1499)**: `do_stop` killed only the pidfile PID, so a detached or supervisor-respawned child could keep `:11434` bound after stop. The stop path now verifies the TCP port is actually free — leftover fusion/python listeners get TERM then KILL over 5 rounds, foreign listeners are reported and left untouched, and the script exits non-zero if the port stays held. The "stopped gracefully" line is only printed after the port is verified free.

## [0.10.48] - 2026-11-04 — one monitoring row per engine (#1495)

### Fixed
- **Monitoring showed a phantom duplicate model after the alias-split fix (#1495)**: boot registers the served model under the flattened cache-key spelling plus a repo-id alias entry sharing one engine, and `get_status()` / `/api/ps` listed one row per entry — the metrics page still showed two rows (one with a 0 size) for a single engine. Both now report one row per engine instance with a truthful `loaded_count`.

## [0.10.47] - 2026-11-04 — one live engine per model across id spellings (#1495)

### Fixed
- **Duplicate engine residency when a model is addressed by two id spellings (#1495)**: unloading one spelling (`repo-id` vs flattened cache key) left the stopped engine attached to sibling alias entries, so the next request on the other spelling reloaded under the alias key and both spellings carried separate live engines (~3 GB duplicated VRAM per occurrence; visible as two rows for the same snapshot in `/api/ps` and the metrics UI). `_detach_engine` now clears engine references on all sibling entries sharing the stopped engine object, and `_resolve_hf_repo_id` redirects to a live sibling entry with the same realpath `model_path` instead of building a second engine. LoRA adapter keys are excluded from the redirect.

## [0.10.46] - 2026-11-04 — loopback-only iron law + env-key convention abolished (#1492)

### Changed
- **Loopback-only binding enforced as an invariant (#1492)**: `ServerConfig.__post_init__` raises `LoopbackBindError` for any non-loopback `host` (wildcard `0.0.0.0`/`""`, LAN IPs, unresolvable hostnames). `_run_uvicorn` re-checks at the last chokepoint before uvicorn for every CLI serve path, `serve_command` refuses before any preflight/download work, and `--listen-fd` verifies the inherited fd is loopback-bound. UDS (`--host unix:/path`) and loopback binds unaffected. The admin settings API and dashboard reject/omit the public-bind option. Error message names fusion-gateway (`:11432`) as the sanctioned sharing path.
- **`FUSION_MLX_API_KEY` operator convention abolished (#1492)**: docs, README/README_CN, CLI help, error hints, agent profile templates, and start.sh no longer present the env var as an operator-facing key source — configure `settings.json auth.api_key` or `--api-key`. The env read remains as INTERNAL sidecar transport (share/sidecar anti-argv-leak) only; never document it.

### Fixed
- `start.sh` no longer honors `FUSION_MLX_API_KEY` as an operator input (settings.json is the single operator-facing key source).

## [0.10.45] - 2026-11-03

### Fixed
- **Shell-module router was never mounted (#1491)**: #1490 added `shell_module`
  to the `_LAZY_ROUTES` dict only, but mounting is driven by `_ROUTE_REGISTRY`
  in `Server._mount_routes` — `/api/search/models` and `/api/notifications`
  404'd in production. Registry entry added + regression test asserting both
  halves exist. Verified live on :11434 after restart.

## [0.10.44] - 2026-11-03 — shell-module integration truth pass (#1490, closes #1489)

### Fixed
- **Shell-module endpoints served by the engine (#1489)**: `/api/search/models` and `/api/notifications` now live on `:11434` — the gateway shell proxy dials the static upstream, so bridge-only endpoints 503'd whenever the opt-in web bridge (`:11471`) was off. Both degrade explicitly (200 + `degraded` flag) instead of erroring.
- **Shell registration 401**: registration now supplies the engine-validated `api_key` (config seam); the gateway previously injected its own `fm-` service key and every proxied module request failed with `invalid API key (management)`.
- **Manifest drift**: `web/manifest.json` registers `upstream=11434` (= gateway static) — no more drift-guard WARN on every heartbeat (fusion-gateway#478).
- **Metrics page truth pass**: parser regex dropped every metric name containing digits (`ttft_p95_seconds` et al); p95 now mapped to the engine-emitted `fusion_mlx_ttft_p95_seconds[_all_models]`; all four `record_llm_metrics` call sites (openai/anthropic × streaming/non-streaming) now feed `ttft_ms` so the TTFT p95 actually renders; cache-hit / spec-accept tiles show `-` with zero observations instead of a fake `0.0%`.
- **Web module theme sync**: the module follows the shell theme via `sdk.theme` → `html.light` (same convention as fusion-cowork / fusion-agent-studio); the shell theme switch previously had no effect on the MLX module.
- Hermetic `test_install_detection` (PATH-dependent `shutil.which`).

### Verification
- Full suite: 16622 passed / 0 failed (436 skipped, 320 xfailed, 120 xpassed).
- Live E2E: proxied `/v1/health` 401s stopped after re-registration; streaming chat + anthropic stream → `fusion_mlx_ttft_p95_seconds` emitted; request/token counters increment on real traffic.

# Changelog

## [0.10.43] - 2026-11-03

### Added
- **Spark-TTS 0.5B as a TTS backend (#1486)**: lifelike Mandarin TTS with
  5-10s reference voice cloning. Load `Spark-TTS-0.5B-bf16` (mlx-community
  conversion) and call `/v1/audio/speech` with `ref_audio` (base64 or a
  voice file) + `ref_text` to clone. Real-model verified: 5.6s zh synthesis
  in 2.7s wall on M-series GPU; cloning 4.0s in 2.4s.
- **`POST /v1/videos/generations` alias (#1486)**: OpenAI-style video
  endpoint accepting `{model, prompt, image_b64?, duration?, ...}` —
  `duration` maps to `num_frames` (1+8k frame constraint), raw base64
  images wrap as data URIs; response is the standard
  `VideoGenerateResponse` envelope.

### Changed
- **`/v1/images/generate` surfaces `negative_prompt` drops (#1486)**:
  responses now carry a `warnings[]` field; FLUX-family variants (no true
  CFG) that ignore `negative_prompt` state so in the response instead of
  only the server log. Qwen-Image-2.1 and other CFG variants honor it as
  before.

## [0.10.42] - 2026-11-02

### Changed
- **Web monitor UI is bilingual per the fusion-web-shell spec**: the
  Models/Metrics/Logs pages hardcoded English copy, so the shell host's
  language switch had no effect on them. All page copy now routes through
  the SDK i18n channel (`useT()`) — embedded tabs follow the host language
  live, standalone falls back to `<html lang>` (now zh-CN). The metrics
  error state also gained a retry button per the spec's four-state rule.

## [0.10.41] - 2026-11-02

### Added
- **DPO/ORPO runs in a spawned child process (#1483 item 3)**: DPO used
  to train on a background thread inside the serving process, so a
  training blow-up (OOM killer, fatal Metal error, bad backward) could
  take the server down with it. The trainer now runs in a `spawn`-context
  child with its own Metal memory budget — symmetric with the #1186 SFT
  path — streaming step events back over a duplex pipe. The serving
  process stays up and serves inference while the job runs; cancel sends
  SIGTERM/SIGKILL to the child; a child death marks the job FAILED with
  the reason instead of crashing the server. The training loop itself is
  shared verbatim with the legacy thread path (`_execute_dpo_core`), so
  the two modes cannot drift; `DPOConfig(execution_mode="thread")` keeps
  the old in-process behavior for single-process deployments. The #1483
  RSS hard-stop watcher now lives in `training/proc.py` and covers both
  SFT and DPO children.
- **Training-side RSS hard stop — jobs abort before the host dies
  (#1483, deferred #1473 item 2b)**: an in-process training job can
  balloon past the enforcer's reaction window (activation headroom
  underestimates, co-resident growth after admission) — the #1473
  panic class died mid-flight with preflight passed. New knob
  `FUSION_MLX_TRAIN_HARD_STOP_RSS_GB`: when process RSS stays above it
  for 3 consecutive between-iteration checks, the job aborts with
  FAILED + reason (partial adapter state stays resumable). Thread-mode
  DPO/GRPO/reward/RFT/SFT get it via the existing `check_abort()` gate;
  process-mode SFT gets a parent-side child-RSS watcher that terminates
  the child on sustained breach (the kill policy records the reason).
  0/unset = disabled; invalid values disable loudly.

## [0.10.40] - 2026-11-02

### Fixed
- **Wedged executor tasks are no longer invisible — queue-wait and
  wedge signals on every global-pool submission (#1468, PR #1481)**:
  the #1468 wedge (stuck `QuantizedMatmul` holding the single-worker
  llm executor) starved queued tasks with zero log output until their
  own timeout fired. `get_executor()` now hands out a submit-tracking
  proxy (zero call-site changes; the raw executors stay in the registry
  so atexit shutdown and poison replacement are untouched). A task that
  starts after ≥ `FUSION_MLX_QUEUE_WAIT_WARN_S` (default 5s) queue wait
  logs a WARNING naming the wait; a new submit arriving while all
  workers are busy and the oldest running task is ≥
  `FUSION_MLX_EXEC_WEDGE_WARN_S` (default 300s) old logs an ERROR
  naming the possible wedged holder and queue depth — event-driven, no
  timers. Completes the #1468 set alongside v0.10.36's dedicated
  `embed` executor.

### Added
- **Cooperative training-job abort under sustained memory pressure
  (#1473 follow-up, #1480, PR #1482)**: when the enforcer's soft
  pressure persists past the hard-tier threshold and there is no idle
  AND no busy non-pinned inference victim — the training job itself is
  the pressure source — the enforcer now requests a cooperative abort
  of the active in-process training job(s) (CRITICAL log, once per
  pressure episode; `FUSION_MLX_ENFORCER_ABORT_TRAINING=0` opts out).
  DPO/ORPO, GRPO, RFT, reward, and SFT thread-mode loops check between
  iterations and fail the job with `TrainingAbortedError: <reason>`;
  blast radius is one train step. VLM thread mode is intentionally not
  registered (mlx_vlm's `train()` is an opaque single call — no
  in-thread boundary; the #1186 process-mode default supports a hard
  kill instead).

## [0.10.39] - 2026-11-01

### Fixed
- **Training jobs get a real memory preflight instead of a blind 60%-of-RAM
  budget (#1473, PR #1476)**: every in-process training service (SFT, DPO,
  GRPO, reward, RFT, VL) charged the heavy-admission gate the same blind
  default budget when no explicit `memory_limit_gb` was configured, so a
  27B DPO job could be admitted alongside a busy serving stack and drive
  the host into a swap storm. New `training/mem_preflight.py` estimates the
  real per-job peak from the weights on disk (`estimate_model_size`) plus a
  reference-model copy for DPO/GRPO plus activation headroom
  (0.35× weights, 4GiB floor), and fails the job closed at queue time —
  FAILED with the full arithmetic in `job.error` — when
  `resident usage + job peak` exceeds the memory ceiling
  (`FUSION_MLX_TRAIN_MEM_BUDGET_GB` env knob, else the enforcer's
  `get_final_ceiling()`). An explicit per-job `memory_limit_gb` still wins
  for the gate budget, but the ceiling check always runs. Calibrated on the
  measured 27B-8bit DPO steady peak after the #1469/#1472 fixes.
- **Enforcer soft pressure with all models busy now escalates instead of
  warning forever (#1473, PR #1477)**: when the process hit the soft
  watermark with no idle model to evict, the enforcer only logged
  "waiting for a model to go idle" — structurally unable to act while
  memory pressure climbed. After `FUSION_MLX_SOFT_BUSY_EVICT_POLLS`
  consecutive soft-pressure polls (default 10, `0` restores the legacy
  warn-only behavior) with no idle victim, the enforcer now escalates to
  the hard-tier machinery: abort the LRU busy non-pinned model's requests
  and mark it for unload, with a CRITICAL log. The counter resets when
  pressure clears, an idle eviction succeeds, or after an escalation.
  The #1174 guarantee is preserved — aborts sit strictly behind the
  sustained-poll guard.
- **Stale discovery entries return a clean 404, not an HFValidationError
  500 (#1478, PR #1479)**: when a model directory is deleted after boot,
  the discovery registry still advertised it, and `mlx_lm.load()` fell
  through to `snapshot_download` treating the dead absolute path as an HF
  repo id — every request for the model failed with a confusing
  `HFValidationError: Repo id must be in the form 'repo_name' or
  'namespace/repo_name'` 500. `_load_engine` now checks absolute model
  paths up front and raises `ModelNotFoundError` (mapped to 404) with the
  removed path and a rescan/restart hint.

## [0.10.38] - 2026-11-01

### Fixed
- **27B DPO OOM root cause: compile the DPO/ORPO train step (#1469, PR
  #1475)**: even with gradient checkpointing and a resident reference model
  engaged (v0.10.37 auto-enables), a Qwen3.8-27B-8bit DPO step at seq 1024
  still peaked at 178GB wired and the memory_enforcer fatal-exited the
  engine. Root cause: MLX only streams (allocates+freed per-op) inside
  `mx.compile` — a bare `nn.value_and_grad` retains every layer's
  activations through one whole backward eval, and `mx.checkpoint` only
  relieves the forward. `DPOTrainer.train_step` now runs a compiled step
  (`mx.compile` over model/optimizer/random state, `optimizer.update`
  inside — the same pattern as the mlx_lm SFT trainer), with the batch
  padded to one (P, C) shape plus completion masks so every call traces the
  same graph. Falls back to the eager path with a loud warning if
  `mx.compile` is unavailable. Measured on 4B/seq2048: eager 37GB peak,
  compiled+checkpointing 6.7GB. Prod E2E on 27B-8bit: 3 steps completed in
  32s (loss 0.720→0.438, chosen-acc 0→1.0), zero enforcer pressure —
  previously a fatal 178GB exit ~90s in.

## [0.10.37] - 2026-11-01

### Fixed
- **27B DPO still OOMs with checkpointing alone — auto-enable the resident
  reference too (#1469 follow-up, #1472)**: the #1469 auto-checkpoint fix
  was verified insufficient on prod — a 27B-8bit E2E job with gradient
  checkpointing ON still drove wired memory to 147.5GB over the 120GB
  ceiling, because the per-pair reference load-and-evict (#1472's churn
  pattern) churns same-size Metal allocations faster than the allocator
  reuses them. `_execute_dpo` now auto-enables BOTH
  `gradient_checkpointing` and `keep_ref_resident` for models ≥16GB param
  bytes; either stays caller-controlled when set explicitly. Log lines
  `auto-enabling gradient checkpointing` and `auto-enabling resident
  reference model` confirm each override.

## [0.10.36] - 2026-11-01

### Fixed
- **DPO on large models OOMs the server without gradient checkpointing
  (#1469)**: DPO retains policy + reference activations per pair, so a 27B
  8-bit job drove wired memory to 203GB against the 120GB ceiling and the
  memory enforcer exited fatally (latent before #1463 — the first backward
  used to fail fast before activations could pile up). `_execute_dpo` now
  auto-enables gradient checkpointing when the loaded model's parameter
  bytes exceed 16GB, unless `gradient_checkpointing` was set explicitly.
  Log line `auto-enabling gradient checkpointing` confirms the override.
- **Embeddings/rerank starve behind a wedged llm executor (#1468, first
  slice)**: `EmbeddingEngine` and `RerankerEngine` ran load, teardown, and
  compute on the shared single-worker `llm` executor, so a wedged
  quantized eval (stuck `QuantizedMatmul` holding the llm thread + GPU)
  timed out every embedding until a restart. Both engines now run on a
  dedicated `embed` executor (same pattern as the #1161 `laya` pool);
  `BaseNonStreamingEngine._finish_activity` honors a per-engine
  `_mlx_executor_name` so the post-compute `mx.synchronize`/`clear_cache`
  no longer queues behind the llm pool either.

## [0.10.35] - 2026-10-31

### Fixed
- **In-process trainers never call `model.train()` — hybrid linear-attn
  backwards fail (#1463)**: DPO/ORPO, GRPO, reward-model, and RFT services
  load + freeze + build LoRA but never flip the module train flag, so
  `qwen3_5`/`qwen3_next` models routed `gated_delta_update` through the
  no-vjp Metal kernel and the first backward raised `[Primitive::vjp] Not
  implemented for CustomKernel`. All four services now call `model.train()`
  after `linear_to_lora_layers` (train flag only — MLX freeze is separate,
  frozen-base + LoRA-trainable semantics unchanged). Real-model E2E: DPO on
  Qwen3.5-4B (model_type `qwen3_5`) completes gradient steps that previously
  failed on step 1.
- **Embedding batch timeout surfaces as a retryable 504, not a 500**: when the
  30s per-batch cap in `EmbeddingEngine.embed` fires (e.g. the shared
  single-thread "llm" executor is occupied, or a heavy in-process training
  job saturates the GPU), the raw `TimeoutError` fell through to the
  unhandled-exception handler — clients got a 500 with no hint to retry, and
  the server log had a full traceback but no line naming the model, batch
  size, or timeout. The route now maps it to 504 with a retry hint, and the
  engine logs the timed-out batch (model, batch size, max_length) before
  re-raising.

## [0.10.34] - 2026-10-31

### Fixed
- **Admission gate boot log surfaces the env-effective safety line (#1459
  follow-up)**: `configure()` logged only the `MemoryConfig` default
  (`line=0.85`) while the env override (now mapped from settings.json by
  start.sh) wins per-request — the boot line now appends
  `(effective=0.99 via FUSION_MLX_HEAVY_ADMISSION_LINE)` when set.

## [0.10.33] - 2026-10-31

### Fixed
- **DPO `init_adapter_path` double-applies LoRA (#1461)**: chaining loaded
  the policy model via `mlx_utils.load(adapter_path=...)`, which builds LoRA
  layers from the saved `adapter_config.json`; the subsequent
  `linear_to_lora_layers` call then raised "Can't convert layer of type
  LoRALinear to LoRALinear" — the #1149 feature was never exercisable
  end-to-end. Now loads the base model, builds LoRA from this run's cfg,
  and loads the chained adapter weights with `strict=False` (same
  convention as the #1182 SFT resume path). Rank and `num_layers` mismatches
  against the source `adapter_config.json` are rejected loudly (previously a
  mismatch silently trained from fresh LoRA). Real-model E2E verified:
  Qwen3-0.6B-8bit chained on a rank-16 SFT adapter trains and saves.
- **`heavy_admission_safety_line` had no settings.json mapping (#1459)**:
  start.sh now maps `{"memory": {"heavy_admission_safety_line": 0.99}}` to
  `FUSION_MLX_HEAVY_ADMISSION_LINE` (env var wins), so daemon-spawned
  processes (supervisor/launchd, `env_n=0`) can raise the line durably —
  previously both config channels were dead for daemon-managed boots.

### Added
- **DPOConfig `gradient_checkpointing` + `memory_limit_gb` (#1460)**: DPO
  runs policy + reference forwards per pair — double the SFT forward
  traffic — yet had no way to enable gradient checkpointing (the documented
  27B-8bit SFT OOM remedy) or an admission budget.
  `gradient_checkpointing=True` applies the mlx-lm tuner `grad_checkpoint`
  mechanism to the policy model; `memory_limit_gb` feeds the existing
  admission gate (the service already read it via `getattr`, the field just
  didn't exist so passing it raised `TypeError`).

## [0.10.32] - 2026-10-31

### Fixed
- **Image admission 507 on dual-layout repos (#1458)**: official FLUX
  snapshots ship BOTH a root single-file transformer and the diffusers
  `transformer/` shards of the same weights; `estimate_model_size` summed
  both (~57.8GB for a ~34GB model), inflating the image admission budget
  and the pool's tracked resident memory to 507-rejecting levels. A root
  single-file ≥1GB whose size matches the `transformer/` subdir total
  within 10% is now counted once. `_resolve_weight_bytes` additionally
  probes `model_index.json` so diffusers-layout repos resolve real weight
  bytes instead of falling to the generic 32GB lease, and the lease
  fallback now logs a visible warning.

### Changed
- **start.sh reads `image_load_timeout_s` from settings.json**: optional key
  `{"image_load_timeout_s": 300}` seeds the #1332 image worker load-hang
  fast-fail window (`FUSION_IMAGE_LOAD_TIMEOUT`, default 120s). Cold image
  model loads under heavy co-resident LLM load can legitimately exceed 120s;
  env var still wins.

## [0.10.31] - 2026-10-31

### Added
- **Guard mode: SIGTERM deferral while jobs are in flight (#1456)**: new
  `--guard-mode` serve flag (env `FUSION_MLX_GUARD_MODE=1`, window
  `FUSION_MLX_GUARD_MAX_DEFER_SEC`, default 900s, drain poll 2s). With guard
  mode on, a SIGTERM that arrives while any engine has active requests no
  longer kills live work: shutdown defers until the work drains or the
  window expires, then re-delivers SIGTERM through the normal graceful
  path. A second SIGTERM during deferral is the operator override and
  shuts down immediately. SIGINT never defers. The 2026-10-30 incident
  (fusion-supervisor stop-all wave killing a 25-minute render batch) is the
  motivating case; an external stopper like `start.sh stop` still SIGKILLs
  after its own 45s grace window, which the deferral log states explicitly.
  Busy state comes from a probe registry in `_parent_watchdog`
  (`register_busy_probe`); the server lifespan registers
  `EnginePool.any_active_requests()` as the `engine_pool` probe.

### Fixed
- **SIGTERM attribution no longer misreports ppid as the sender (#1456)**:
  the `#1256` log line read `received SIGTERM from ppid=1`, but a reparented
  process reports `ppid=1` no matter who signalled it — the real sender was
  fusion-supervisor's `start.sh stop`. The log now says the sender is
  unknown and ppid is context only.

## [0.10.30] - 2026-10-30

### Fixed
- **Crashed image workers no longer swallow the real error (#1453)**: when a
  worker died at 0% progress the 500 body carried only the raw stderr tail
  (the mlx `set_cache_limit` deprecation warning + a tqdm bar) because
  `MediaJobManager` discarded the worker's structured `{"type":"error"}`
  event, which holds the actual exception type + message. The crash message
  now includes the worker error event alongside the stderr tail, and stderr
  is drained concurrently with stdout instead of only after process exit —
  a chatty worker could previously fill the 64KB pipe and block mid-write.
  The concurrent-burst worker crash itself is fixed by the #1452 admission
  stacking above (second and later jobs get a 507 with `Retry-After`).
  The `200`-with-`url`-data-URI follow-up in the issue was a client bug
  (reading only `data[0].b64_json`), not a server defect.
- **Concurrent media jobs no longer oversubscribe GPU memory (#1452)**:
  admission (`EnginePool.admit_media_job` and the `#1187` heavy gate's
  `admit_media`) now stacks outstanding media reservations into the
  projection. Previously N concurrent image jobs each saw the same
  `current` and each passed `current + required <= ceiling` (3x57GB
  admitted against a 120GB ceiling), all dying in Metal GPU-timeout; the
  second and later jobs now get a 507 `InsufficientMemoryError` instead.
  The enforcer's media reservation is a keyed registry instead of a
  last-writer-wins scalar, so one job's release no longer drops a
  concurrent job's reservation, and image/video engines register/release
  by per-job key. `admit + register` is serialized by a pool-level
  `media_admission_slot()` lock. ANE loads are unaffected (separate
  budget). Also fixes the `#398` preflight unit tests, broken by the
  `#1447` registry self-check (`FUSION_SKIP_REGISTRY_CHECK=1` in the test
  harness — the tests exercise `FUSION_ROUTE_WARN_ONLY` only).
- **`/v1/recommend` no longer 500s on degenerate size estimates (#1449)**:
  `estimate_tok_per_sec` raised `ZeroDivisionError` when
  `_estimate_weight_bytes` truncated to 0 (tiny `params` + a low-bit quant,
  e.g. params=1 with `TQ1_0` at 0.1875 bytes/weight). It now returns
  `estimated_tok_per_sec: 0.0` with a warning log instead of a 500.

## [0.10.29] - 2026-10-30

### Fixed
- **start.sh now self-checks the port registry before serving (#1447)**:
  `preflight()` verifies that the port it is about to serve on is registered
  under `fusion-mlx:` in `architecture/port-registry.yaml` (path overridable
  via `FUSION_REGISTRY`), so an unregistered or misconfigured port fails at
  start instead of being caught later by CI `check-ports`. A missing registry
  file warns and continues (standalone deploys); `FUSION_SKIP_REGISTRY_CHECK=1`
  bypasses the check.

## [0.10.28] - 2026-10-29

### Fixed
- **Guided decoding is no longer corrupted by speculative decode (#1441)**:
  grammar-constrained requests (`response_format: json_schema`) now skip
  every heuristic speculative path. N-gram, eagle3, medusa, dflash,
  dflash2, dspark and the draft-model path all verified drafts with a raw
  argmax over unmasked logits and emitted the accepted tokens without
  running `logits_processors` / `GrammarConstraintProcessor.accept_token()`,
  so the llguidance matcher desynced from the emitted stream — invented
  schema fields, fused keys, and 6000-token loops at ~7x token overhead.
  The grammar bitmap is now authoritative (reference invoice extraction:
  87 completion tokens vs 84 for plain prompting, ~1.04x). MTP is
  unaffected: it already refused grammar batches on its own.
- **Guided decoding tokenizer now uses exact token bytes (#1441)**:
  `_build_ll_tokenizer` prefers `llguidance.hf.from_tokenizer` and falls
  back to the hand-rolled wrapper, which now decodes byte-level vocab
  strings through the tokenizer's `byte_decoder` instead of UTF-8-encoding
  the `Ġ`/`Ċ` permutation. Built tokenizers are cached.
- **`FUSION_MLX_MCP_ENABLED` registered in the out-of-band routing
  allowlist**: the MCP master switch added in #1442 was read from the
  environment but never added to `ALLOWED_FUSION_MLX_ENV_VARS`, leaving
  `test_no_routing_shaped_rapid_mlx_env_vars` red on main.
- **`fusion-plugin-server` is no longer spawned unconditionally (#1442)**:
  MCP auto-discovery is now opt-in via `settings.json`
  `{"mcp": {"auto_discover": true}}` or `FUSION_MLX_MCP_AUTO_DISCOVER=1`.
  A new `mcp.enabled` key (`FUSION_MLX_MCP_ENABLED`) turns the MCP subsystem
  off wholesale, skipping config parsing and all child processes.

## [0.10.27] - 2026-10-28

### Fixed — merged stranded fix branches into main
- **SSD fingerprint identity wired into the production call site (#1428)**:
  SSD restart cache, eviction crash fix, and dropped tool call recovery
  from the quarantined branch are now on main; production scan and
  restart-reuse numbers recorded in the changelog history.
- **Web module bridge autostart (#1432)**: opt-in
  `FUSION_MLX_WEB_AUTOSTART=1` brings the bridge (:11471) up with the
  engine, `./start.sh status` reports bridge state.
- **Hardcoded default watermark secret removed (#1434)**: missing
  `FMH_WATERMARK_SECRET` under `FUSION_PROFILE=prod` fails fast with
  guidance; CI rest-shard mock poisoning (pytest 9.2 drift) fixed.
- **opencv-python replaced with opencv-python-headless (#1435)**: both
  flavors ship the same `cv2` package; co-installation in the shared
  root venv made module resolution nondeterministic. No GUI call sites
  exist; `video`/`vision` extras now declare
  `opencv-python-headless>=4.10.0`, matching the root requirements.lock.

## [0.10.26] - 2026-10-28

### Changed — single-point API-key/env resolution via `fusion_core.config` (#1439)
- API-key resolution now has one home: new `fusion_mlx/config_seam.py`,
  which delegates to `fusion_core.config.resolve_api_key` when fusion-core
  is installed (monorepo; optional `fusion-mlx[core]` extra) and falls back
  to a stdlib resolver with identical precedence — explicit
  `--api-key` > `FUSION_MLX_API_KEY` env > `~/.fusion-mlx/settings.json`
  `auth.api_key` — so a bare PyPI slim install still boots (#805).
- All hand-rolled resolver functions deleted or renamed to boot-layer glue
  (`server._boot_api_key` / `server._effective_api_key`,
  `middleware.auth._config_layer_api_key`); client-side callers (chat REPL,
  share, admin web bridge, agent routes, eval gates, CUDA node guard) route
  through the seam instead of reading the env var / settings file directly.
- Fixed pre-existing `test_cli.py` fake-server stub missing
  `_resolve_strict_auth`, which failed
  `test_serve_model_dir_dispatches_app_to_uvicorn` at the previous release.
- New `tests/unit/test_config_seam.py` pins the precedence contract on both
  the fusion_core and fallback paths.

## [0.10.25] - 2026-10-28

### Fixed — tool-call parser gaps that dropped valid calls (test debt cleared)
- `tests/unit/test_tool_calling.py` was quarantined with 57 failures from
  the `tool_calling.py` module split (commit `31ce9b68`); the truncated
  port had silently dropped several recovery paths that the original
  implementation (omlx lineage) still had. All 230 tests now pass and the
  file is unquarantined:
  - **Gemma 4 hardened fallback** (`api/tool_calling/gemma4.py`): ported the
    hardened args parser — `<|"|>` string delimiter, linear-time span
    scanner with length/depth DoS bounds, single-pass transcoder with
    legacy key-anchored fallback, and the parenthesized
    `call:name(key=value)` kwargs variant. Namespaced MCP tool names
    (`call:google:mcp:...`) are remapped to the registered unique suffix
    at the single post-parse chokepoint.
  - **Hermes envelope fallback**: `<|tool_call_start|>[func(a=1),
    other(b="x")]<|tool_call_end|>` multi-call Python-kwargs blocks are
    parsed via `ast` when the native parser rejects the payload —
    previously dropped with no tool_use, stalling agent loops.
  - **Raw control characters**: model-emitted JSON with literal tabs or
    newlines inside string values no longer fails the fallback parse
    (`json.loads(..., strict=False)` on both the direct and doubled-brace
    retry paths).
  - **Stream filter**: MiniMax M3 and Hermes marker pairs are recognized
    without tokenizer metadata; orphan close markers
    (`<|tool_call_end|>` and the configured end marker when not
    XML-style) are suppressed even when split across feeds; Gemma 4's
    stray bare `<tool_call|>` close token is stripped from emitted
    content while XML-style closers in prose pass through.
  - **Template-safe schemas**: property schemas always carry a
    `description` (empty string when absent) when converted for the chat
    template, so strict Jinja templates (`StrictUndefined`) no longer
    raise `KeyError: 'description'`.

### Fixed — web module bridge autostart + status visibility (#1432)
- `start.sh start` only launched the engine; with the web module bridge
  (:11471) down the Fusion Shell sidebar rendered the module "offline"
  while the engine was healthy. `FUSION_MLX_WEB_AUTOSTART=1` now brings
  the bridge up with the engine (gated on `web/dist` being built; bridge
  failure never fails the engine start), `./start.sh status` reports
  bridge state, and README documents the workflow.

### Fixed — hardcoded default watermark secret removed (#1434)
- `watermark_routes.py` no longer falls back to the guessable
  `fusion-model-hub-default-secret` literal. Missing
  `FMH_WATERMARK_SECRET` under `FUSION_PROFILE=prod` raises a
  `RuntimeError` with guidance; dev profile keeps the request-scoped 503
  plus a loud warning. `scripts/check-env.py` reports 0 findings.

### Fixed — opencv-python replaced with opencv-python-headless (#1435)
- Both flavors ship the same `cv2` package; co-installation in the
  shared root venv made module resolution nondeterministic. No GUI call
  sites exist, so `video`/`vision` extras now declare
  `opencv-python-headless>=4.10.0`, matching the root requirements.lock.

### Fixed — CI rest-shard mock poisoning (pytest 9.2 drift)
- CI resolves unpinned `pytest>=9.2.0`; its monkeypatch teardown
  `delattr`'s attributes absent from `__dict__`, and MagicMock
  auto-children live in `_mock_children` — the first
  `monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", ...)`
  poisoned the session-wide conftest mock and broke 8 downstream tests.
  The conftest mock now sets `try_to_load_from_cache`/`scan_cache_dir`
  explicitly.


### Fixed — inline-argument tool calls were dropped (#1430)
- A checkpoint served OpenAI-style arguments inside the Qwen tag
  (`<function=Read({file_path: "/workspace/src/settings.py"})}`). The
  native parser raised `ValueError: No function provided.`,
  `_parse_xml_tool_calls` had no branch for the shape, and the call was
  dropped — the client saw a bare-text assistant message and the agent
  loop stalled. The fallback now recognises `<function=name({...})`,
  quotes bare object keys and repairs a stray trailing brace before
  giving up; genuinely unparseable bodies are still dropped.

### Fixed — SSD warm cache lost on every restart + cross-model eviction (#1428)
- **Boot scan compared the wrong model identity**: SSD block files are
  stamped with the model *content* fingerprint (`PagedCacheManager`
  rewrites `model_name = model_path_signature(...)` and
  `BlockAwarePrefixCache` passes that into `save_block`), but the
  scheduler handed the raw model path to the scanner as
  `expected_model_name`. Every block therefore looked foreign after a
  restart: boot logged `0 compatible, skipped_incompatible=<N>` against
  a cache full of valid blocks, and each request paid a full cold
  prefill of the entire prompt (87k tokens, ~6 min at ~465 tok/s)
  instead of a delta. The scan identity now comes from the paged cache
  manager's fingerprint (`_expected_ssd_model_name`), falling back to
  the configured path only when no manager exists. The same identity is
  now passed on the SSD-directory path in `_init_tiered_cache` (it had
  been corrected only on the pure-memory path). Production after the
  fix: `669 compatible` for the 4B and `80 compatible` for the 27B
  instead of `0`, and a 40,622-token replay right after a restart
  restored 38,912 cached tokens (131s, vs 383s cold).
- **Startup reclaim and eviction deleted another live model's cache**:
  reclaim preferred "incompatible" blocks, which includes blocks
  stamped by another model that is still loaded in this process (27B
  and 4B share `~/.fusion-mlx/ssd_cache`). Blocks owned by a live
  manager on the same cache_dir are now skipped
  (`_ACTIVE_MANAGER_MODELS_BY_CACHE_DIR`); model-switch reclaim (no
  live manager for that stamp) and legacy pre-format blocks stay
  reclaimable, so a switched-away model still frees its disk.

## [0.10.24] - 2026-10-27

### Fixed — VibeThinker-3B streaming channel duplication + degenerate output (#1423)
- **Channel duplication**: when a model opens a `<think>` block and the
  stream ends before `</think>` (truncation via `max_tokens` or a
  `stop` sequence), `ThinkingParser.finish()` re-emitted the entire
  accumulated thinking text as a single content delta — on the OpenAI
  streaming route those bytes had already streamed live as
  `reasoning_content`, so clients saw identical text in both channels
  (RC_LEN == CT_LEN). `ThinkingParser` now takes
  `recovery_as_content` (default `True`, legacy behavior preserved for
  non-channel callers); the OpenAI streaming route passes `False`, so a
  truncated thinking stream ends with empty content and the buffered
  partial tag flushes into the reasoning channel — matching the
  truncation-stays-in-reasoning contract. Fixes duplicate rendering in
  reasoning-bridge clients (e.g. fusion-gateway `/v1/messages`).
- **Degenerate output**: TurboQuant 4-bit KV auto-quantization collapses
  on models whose KV key states carry extreme outliers
  (VibeThinker-3B L0 key max ~107, Qwen3-0.6B ~500, vs healthy
  Qwen3.5-4B ~19) — group quantization loses the outlier structure and
  generation degenerates into token soup. `_apply_turboquant_kv_convert`
  now probes the fp16 key states per layer before converting; any layer
  with key max-abs above `64.0` cancels the whole conversion with a loud
  warning and the cache stays fp16. Auto-protects current and future
  outlier models without per-model configuration.

## [0.10.23] - 2026-10-27

### Fixed — TurboQuant pre-load attention patch for trust_remote_code models (#1421 follow-up)
- v0.10.22's rebind loop still missed remote-code architectures in
  production: `mlx_lm` loads them via
  `spec_from_file_location("custom_model", ...) + exec_module`, which never
  registers the module in `sys.modules` — the rebind loop cannot see it, and
  the module's by-value SDPA import ran (inside the model load) before the
  patch. The engine now applies the TurboQuant attention patch **before**
  the model load whenever TurboQuant KV will be enabled, so the remote
  module's import captures the patched fn directly. Passthrough-safe when
  TurboQuant ends up disabled.

## [0.10.22] - 2026-10-27

### Fixed — TurboQuant remote-code model 500s + SSD signature sync regression (#1421)
- trust_remote_code models (e.g. `jais3-7b-4bit`'s `k2_horizon`) bind
  `scaled_dot_product_attention` by value at module import — during model
  load, before the TurboQuant attention patch runs. The patch's rebind
  loop only covered `mlx_lm.models.*` / `mlx_vlm.models.*` namespaces, so
  the remote module kept the stock fn, which dispatched on `cache.bits`
  into `quantized_scaled_dot_product_attention` and crashed subscripting
  `_QuantizedStateProxy` — 500 `chat_generation_failed` on every request.
  The rebind now catches any loaded module holding the exact stock
  reference (exact `is` matches only; custom model SDPA untouched).
- `_apply_turboquant_kv_convert` called `self._sync_expected_layer_signature`
  but the function was never attached to `Scheduler` — every real
  TurboQuant layer conversion raised `AttributeError`, silently disabling
  the #1236 SSD expected-layer-signature sync (#1239 regression, caught by
  a test failing on main). Now calls the module-level function directly.

## [0.10.21] - 2026-10-27

### Fixed — shared-cache-dir startup races + qwen2.5-VL image 500s
- Paged SSD cache startup repair unlinked every hex-shard `.tmp` file
  unconditionally, so a newly loaded engine's `verify_and_repair_index`
  deleted another active manager's in-flight background write mid-flight
  (observed: block 17dd4716f518b61a ENOENT). Repair now applies the same
  30s age gate as the orphan sweeper (#1299): fresh `.tmp` files belong to
  live writers; only crashed-write orphans older than the sweep age are
  removed.
- `BoundarySnapshotSSDStore.__init__` rmtree'd the shared
  `_boundary_snapshots` directory while other engines' stores were live,
  killing in-flight snapshot writes with ENOENT. Stores now register per
  base_dir (mirroring `PagedSSDCacheManager._ACTIVE_MANAGERS_BY_CACHE_DIR`);
  a second store skips the startup rmtree with a warning, and the first
  store in a process still reclaims crash orphans.
- qwen2.5-VL image requests 500'd twice over: `image_grid_thw or
  video_grid_thw` evaluated `bool(mx.array)` on the shape-(n,3) grid
  (ValueError) before the vision tower ran — now an explicit None check;
  and mlx-vlm 0.5.0 passes `grid_thw[i, 0]` (mx.array) as `mx.repeat`
  repeats, which MLX 0.32 rejects (TypeError). A scoped compat patch
  (registry id `mlx_vlm_qwen_vl_repeat_compat`, self-guarding — upstream
  main already fixed) proxies the vision module's `mx` attribute and
  converts array repeats via `.item()`; the global `mlx.core` is untouched.

## [v0.10.20] — 2026-10-26

### Fixed — degenerate agent turns now detected, logged, and retried once (#1415)
- On long agent contexts (43k+ prompt tokens) thinking models intermittently
  announce a tool call in prose ("Batch probe: X + Y") and then emit EOS —
  `finish_reason=stop`, zero `tool_calls`, zero parser warnings. Agent
  clients (Claude Code via fusion-gateway) received the fragment +
  `end_turn` and stalled waiting for a manual "continue", with no
  server-side evidence at all. The non-stream chat route now detects the
  shape (tools present + no parsed tool calls + finish=stop + post-thinking
  content under 256 chars), logs a loud warning with the raw text evidence,
  and retries the request once — sampling is stochastic at agent
  temperatures so the retry usually breaks the degeneration, and the prefix
  cache makes the re-prefill nearly free. Genuine long answers,
  `finish_reason=length`, and non-tool requests are never retried. Kill
  switch: `FUSION_MLX_AGENT_DEGENERATE_RETRY=0`.

### Added — language capability metadata on `/v1/models` + optional Arabic-capable model (#1416)
- Every `/v1/models` entry now carries a `languages` array (ISO 639-1
  codes; `[]` = unknown) so downstream consumers can discover per-model
  language capability without hardcoding. Values come from an
  alias-declared `languages` field (validated, malformed entries reject
  the alias loudly) or a conservative family-hint table — never guessed.
- New optional alias `jais3-7b-4bit` (Inception Jais-3 7B,
  Arabic-English bilingual, 4-bit MLX build, downloadable via the
  configured HF mirror) serves the ai-speech-exam Arabic scenarios and
  advertises `["ar", "en"]`. See docs/configuration.md "Language
  Capability Metadata".

## [v0.10.19] — 2026-10-26

### Fixed — doubled-brace tool calls were dropped instead of parsed (#1412)
- Some chat templates escape literal braces, so a model emits
  `{{"name": "Read", "arguments": {...}}}` where `{"name": ...}` was meant.
  `json.loads` failed at char 1 (the second brace), the native tokenizer
  parser raised, and the XML fallback gave up on the match — the tool call
  was silently dropped and agent clients received a bare-text reply, then
  stalled. Both parse paths now retry the same body once with doubled braces
  collapsed, and only after the raw parse has already failed, so valid JSON
  that legitimately contains `{{` / `}}` is never rewritten. Recoveries are
  logged at warning level.

## [v0.10.18] — 2026-10-26

### Fixed — the pool served a stopped engine forever, and the OpenAI route dropped tool history (#1409)
- `EnginePool.get_engine`'s fast path only consulted `is_dead()`. A clean
  `stop()`/`close()` sets `_running = False` without marking the engine dead,
  and `VLMBatchedEngine` had no liveness surface at all — so a teardown that
  was cancelled *after* `stop()` (the pool's inline pending-unload drain runs
  inside the request task, so a client disconnect cancels it) left a stopped
  engine attached to its entry. Every later request then took the fast path
  and 500'd with `engine is not running; request rejected` while `/health`
  still reported the model loaded. `BatchedEngine` and `VLMBatchedEngine` now
  expose `is_running()`, and the fast path detaches + reloads instead of
  serving a stopped engine. Engines without a liveness probe (media engines)
  are unaffected.
- `release_engine` clears a stranded unload claim when the drain raises or is
  cancelled, so `is_unloading` can no longer stay set with a `loading_event`
  nobody signals (which hung every later `get_engine` for that model).
- `_messages_for_engine` dropped assistant `tool_calls` (and `tool_call_id` /
  `name`), so the model saw tool results with no record of its own calls and
  agent clients re-issued the identical call indefinitely. Tool history is now
  preserved on both the text and multimodal paths, with `arguments` parsed
  into a mapping — the Qwen chat template iterates `arguments|items` and
  raises `TypeError` on the raw JSON string.
- `VLMBatchedEngine` gained `is_dead` / `dead_reason` / `mark_dead`
  passthroughs, mirroring `BatchedEngine` (#1176), so the poison-guard scan
  can see a dead VLM engine.

## [v0.10.17] — 2026-10-26

### Fixed — image jobs were killed at 600s even while making progress (#1407)
- The image hang deadline was a total wall-clock budget, so a variant whose
  worker reports denoise steps the whole time was still killed at the limit.
  `qwen_image_edit` (30-step default, 56GB bf16, ~80s/step) could never
  finish: every request died at 602s. The deadline is now an **inactivity**
  budget — each worker event restarts the clock — so a slow-but-progressing
  job runs to completion, while a worker that goes silent is still killed
  after `FUSION_IMAGE_TIMEOUT`. A new absolute cap,
  `FUSION_IMAGE_TOTAL_TIMEOUT` (default 7200s, `<= 0` disables), bounds a
  chatty-but-endless worker.
- The engine now records observed per-step seconds per variant and logs a
  runtime projection at admission, with a warning when the projection exceeds
  the total cap — the failure is predictable instead of a 10-minute surprise.
- `/v1/images/generate` rejected `guidance: 0.0` (`ge=1.0`), but schnell and
  turbo LoRA distillation train at CFG 0. The floor is now `0.0`.

### Fixed — grammar ring called the xgrammar bitmask kernel with swapped arguments (#1402)
- `apply_token_bitmask_mlx` takes `(bitmask, logits, vocab_size)`, but
  `shim/grammar_ring.apply_bitmask()` passed `(logits, words, vocab_size)`.
  Every call raised `broadcast_shapes` and fell back to the mx-native
  expansion, so the GPU fast path never ran and debug logging emitted a full
  traceback per generated token. The kernel is now called in the documented
  order, and is skipped when the model pads logits wider than the mask vocab
  (the kernel truncates the output to `vocab_size`).

### Added — sequence packing for SFT (`pack_sequences`) (#1400)
- `FineTuneConfig.pack_sequences` (default off) packs short samples into rows
  of at most `max_seq_length` tokens instead of padding each sample to its own
  length, cutting the padding waste that dominates short-sample SFT corpora.
  mlx-lm 0.31.3 has no packing, so `fusion_mlx/training/packing.py` supplies
  the batch iterator and loss and patches the transformer blocks to thread a
  block-diagonal attention mask through: packed samples never attend across
  their segment boundary, and `mask_prompt` offsets are preserved per segment.
  Position ids are not reset (MLX 0.32 rejects array RoPE offsets) — RoPE is
  relative, so intra-segment scores match unpacked training while the block
  mask holds. Rejected in distributed training; fails visibly on architectures
  whose blocks do not accept `(x, mask, cache)`.

### Fixed — slim install broke DPO/ORPO/reward training (#1403)
- The TurboQuant attention patch imported `mlx_vlm` on *every* attention
  call. SFT survived it (a spawned child process never installs the patch),
  but DPO, ORPO and reward-model jobs run in-process, so on a slim
  (`pip install fusion-mlx`, no `[vlm]` extra) install they died with a bare
  `No module named 'mlx_vlm'`. The cache classes are now resolved once, and
  when `mlx_vlm` is absent the patch passes straight through to stock SDPA —
  without it no TurboQuant cache can exist anyway.
- Failed training jobs stored only `str(exc)`, so a missing-module error
  arrived with no frames. The job record now carries the exception line plus
  the innermost traceback frames (`format_job_error`), for all six training
  services.

## [v0.10.16] — 2026-10-25

### Added — strict auth mode for gateway-as-sole-entry deployments (#1381)
- `--strict-auth` / `FUSION_MLX_STRICT_AUTH=1` / `settings.json`
  `auth.strict` makes the server refuse to start when no API key resolves, or
  when `FUSION_ALLOW_ANONYMOUS=true` would disable auth anyway. A missing key
  in a gateway-fronted deployment now fails at boot instead of serving
  anonymous inference behind a single warning line.
- Every mounted route is audited for key coverage at startup, and
  `tests/unit/test_auth_strict_1381.py` fails if a new route becomes reachable
  without an auth dependency. Exempt set: `/`, the `/health*` / `/livez` /
  `/readyz` probes, the docs endpoints and `/favicon.ico`.
- Rejected key checks now log the client host and path at WARN, rate-limited to
  one line per host+path per 60 s, so callers still hitting `:11434` directly
  during a gateway migration are discoverable. Recipe:
  `docs/gateway-sole-entry.md`.

### Fixed — completion summary printed a snapshot hash as the model (#1380)
- The `| completed | model=... |` scheduler summary resolved the model name
  from the load path, whose basename for an HF cache entry is the commit
  hash. It now walks back to the `models--org--name` directory and reports
  `org/name`, so per-model triage of the summary line is possible.

### Fixed — SSD write queue and engine teardown resilience (#1390)
- The paged-SSD background writer unpacked queue items outside its
  `try/except`, so one malformed item killed the thread and every later
  SSD write was enqueued with no consumer. The unpack is now guarded: the
  item is logged and dropped, the thread keeps running.
- The synchronous pool unload paths (`unload_engine` /
  `unregister_engine`) called the async `engine.stop()` without awaiting
  it, dropping the coroutine (`RuntimeWarning: coroutine ... was never
  awaited`) and skipping the teardown. They now run it to completion when
  no loop is running and schedule it on the running loop otherwise.
- `test_try_queue_write_reports_full` no longer races the live writer
  thread (it asserted against a sentinel the writer drained first, which
  made `main`'s `rest` shard red).

### Fixed — draft-model speculative decode never loaded (#1386)
- The default draft path was the flat `~/.fusion-mlx/models/org/name` form,
  but downloads land in the HF cache layout
  (`models--org--name/snapshots/<sha>`), so `mlx_lm.load` raised and
  draft-model speculative decode stayed off on every stock install — a single
  WARNING was the only trace. The path is now resolved to the newest cache
  snapshot, and the failure message names the repo id plus the
  `fusion-mlx pull` command that fixes it.

### Fixed — spurious memory fragmentation warning at startup (#1388)
- The `High memory fragmentation` warning fired at 100% on every boot,
  where the footprint is startup allocation and MLX active memory is a few
  bytes, so the ratio was ~1.0 by construction. The warning now requires at
  least 256 MiB of MLX-active memory; the
  `fusion_mlx_memory_fragmentation_ratio` gauge is unchanged.

### Added — server-side reference-voice bundles (#1383)
- A directory `~/.fusion-mlx/voices/<name>/` holding a reference clip
  (`ref.wav` / `.mp3` / `.flac` / `.m4a` / `.ogg`) plus `ref.txt` is
  addressable as a plain `voice` name on cloning-capable TTS models:
  `POST /v1/audio/speech` resolves it to the pair internally, so clients no
  longer have to host and base64-encode reference audio per speaker. An
  explicit `ref_audio` always wins, models without a `ref_audio` generate
  parameter (Kokoro) keep their preset voices, and an unmatched `voice` is
  passed through unchanged.
- `GET /v1/audio/voices` lists bundles under `voice_bundles`.
- Admin surface: `GET` / `POST` / `DELETE /admin/api/audio/voice-bundles`
  (multipart `name`, `ref_text`, `file`, optional `overwrite`). Writes stay
  behind admin auth so an API key cannot modify the voice library; the
  delete path never removes a fine-tune pack.

### Fixed — `serve` of an unregistered audio checkpoint (#1392)
- `fusion-mlx serve <hf-id>` for an audio model that has no row in the
  alias registry (e.g. `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit`)
  fell through to the text loader and died with `ValueError: Model type
  qwen3_tts not supported`. The audio-serve fork now falls back to
  `detect_model_type()` on the local weights when the registry misses,
  so any TTS/STT checkpoint already on disk boots in audio mode. Text
  checkpoints still take the text path unchanged.

### Fixed — scheduler fragmentation guard was inert (#1395)
- Both cache-clear paths read `self._fragmentation_ratio`, which nothing
  ever assigned, so the "skip `clear_cache()` on a fragmented heap"
  protection always saw 0.0 and never engaged (debug logs also always
  printed `frag=0.00`). The ratio is now computed where it is read with
  the same formula as the `fusion_mlx_memory_fragmentation_ratio` gauge.

### Fixed — constrained decoding on models with a padded vocabulary (#1384)
- Grammar masks are now aligned to the narrower of the model's `vocab_size`
  and the tokenizer's id range. On Qwen3.5-4B the config advertises 248320 ids
  while the tokenizer knows 248096, so `llguidance` produced a narrower bitmask
  than the logits and every constrained request died with `[broadcast_shapes]
  Shapes (1,248320) and (1,248096) cannot be broadcast`. Padding ids are now
  masked out instead — they are not decodable tokens. The grammar-ring
  prefetch path shares the same alignment, so it no longer degrades to the
  inline path for such models.
- A completed grammar now forces end-of-sequence. Previously generation ran on
  unconstrained once the matcher accepted, so `{"type":"string",
  "enum":["alpha","beta"]}` returned `"alpha"` followed by free text.

## [v0.10.15] — 2026-10-25

### Added — Kokoro voice fine-tuning (#1336)
- `POST /admin/api/fine-tune/voice/jobs` trains a Kokoro voice package from
  paired audio + transcripts (`metadata.csv`, `metadata.jsonl`, or
  `<name>.wav` + `<name>.txt`) and writes
  `~/.fusion-mlx/voices/<voice_id>/voice.safetensors` plus `manifest.json`
  and `metrics.json`. The job surface mirrors SFT/DPO/GRPO: list, get,
  cancel, delete, and an SSE progress stream. `GET
  /admin/api/fine-tune/voice/backends` reports the trainable families.
- `/v1/audio/speech` accepts `voice_ref`; the server resolves it under
  `~/.fusion-mlx/voices/` and loads the pack like a stock voice, so a
  trained voice needs no engine change. Unknown refs are a 404 raised
  before any engine work. `GET /v1/audio/voices` lists trained packs under
  `trained_voices`.
- Training optimizes the **rendered waveform**, not the generator's
  internal magnitude head: the waveform path is not differentiable in this
  mlx-audio build (NaN through `MLXSTFT.inverse`), and the internal
  magnitude LTAS differs enough from the rendered audio LTAS (mean |delta|
  ~1.05 on the same generation) that an internal-objective pack renders
  further from the reference than the stock voice. The trainer uses SPSA
  (two forward passes per step) on the pack rows the phoneme lengths
  select. Real-weights check on 6 synthesized sentences: spectral distance
  0.0175 train / 0.0202 unseen text vs 0.1476 / 0.1444 for the stock
  voice, loudness preserved (RMS 0.0482 vs 0.0445). A run that does not
  beat the stock voice still completes but logs a WARNING and records
  `quality: "regressed"` in the manifest.

### Added — image LoRA adapters and multi-image edits
- `/v1/images/generations` accepts `lora: [{"path": ..., "scale": ...}]` for
  the FLUX/FLUX.2 mflux variants. Paths must live under
  `FUSION_LORA_ALLOWED_DIRS` and the file must be a `.safetensors`; the
  adapter is applied by the subprocess worker at weight load. In-process
  serves reject the field instead of ignoring it (#1376).
- `qwen_image_edit` now forwards the edit target plus every reference image
  as mflux's `image_paths` list. The previous wiring passed `image_path`,
  which `QwenImageEdit.generate_image` does not accept, so the variant
  could not consume any input image (#1375).
- Reference images are consumed by `redux` and `qwen_image_edit`; any other
  variant logs a WARNING naming how many images it dropped instead of
  silently discarding them (#1374).
- The subprocess image worker now receives decoded file paths for every
  image input. The API layer sends base64 blobs and only the in-process
  branch decoded them, so any base64 `edit_image` (including every
  `/v1/images/edits` upload) reached mflux as `open(<b64>)` and the worker
  died before generating. Verified end to end with a 3-image
  Qwen-Image-Edit-2509 request (#1375).

### Fixed — image worker exit is reported instead of a bogus timeout
- When an image worker exited without emitting any event, the stdout reader
  re-read EOF in a hot loop because the child was not reaped yet
  (`proc.returncode is None`). It burned the whole generation timeout and then
  raised `TimeoutError: worker exceeded Ns timeout` instead of the worker's
  real exit code and stderr tail. The reader now waits for the process exit on
  EOF (#1375).

### Fixed — SDXL prompts are actually encoded; Ollama model identity and /api/version
- SDXL's tokenizer loader returned the snapshot root instead of the
  `tokenizer/` subfolder, so `CLIPTokenizer.from_pretrained` fell back to a
  degenerate tokenizer that emitted only BOS + padding: every prompt encoded
  identically and SDXL ignored the prompt text. SD1.5/SD2/SDXL now share one
  pipeline core (`fusion_mlx/image/pipeline_base.py`), which also removes the
  three-way copy of the denoise loop (#1354 audit L11/L15/L17).
- `/api/version` now requires the API key like every other route, and model
  digests are a stable `sha256:` of the model id instead of a fresh UUID per
  request, so Ollama clients keep seeing the same model identity (#1354 audit
  L9).
- A chat completion without `max_tokens` still defaults to 2048 tokens but now
  logs that the output may be truncated and how to change the cap (#1354 audit
  L7).

### Fixed — admission and engine teardown no longer block the event loop
- `add_request`'s post-timeout and post-cancel scheduler aborts called
  `fut.result(timeout=5.0)` on the single MLX executor from a coroutine:
  on a wedged worker that froze the whole event loop for 5s (the #1174
  silent-hang signature — every HTTP connection stalls). The abort is now
  awaited with `asyncio.wait_for(asyncio.wrap_future(...))` (#1354 audit M2).
- Admission waited on the SSD→hot-cache preload with
  `_preload_fut.result(timeout=10)` on the MLX worker itself, so a slow or
  pressured SSD stalled every other inference request for up to 10s. On
  timeout the request now skips prefix reuse (full prefill) while the
  background preload keeps running, so a retry can still hit a warm cache.
  Tunable via `FUSION_MLX_SSD_PRELOAD_TIMEOUT_S` (#1354 audit M3).
- `aclose()` cancelled the engine-loop task and immediately offloaded
  `close()` to a thread; cancellation is only delivered at the coroutine's
  next await, so a still-live loop iteration could touch the scheduler and
  model that `close()` had already nulled. `aclose()` now awaits the task's
  exit (bounded, with a warning if it overruns) before teardown (#1354
  audit M4).

### Fixed — Ollama route stops dropping tool calls, reasoning and upstream errors
- `/api/chat` streaming discarded every `delta.tool_calls` and
  `delta.reasoning_content`, so an Ollama client driving a tool-using model
  saw an empty assistant message and reported success. Tool-call fragments
  are now accumulated per index and emitted as one Ollama message with
  object-form `arguments`; reasoning is forwarded as `message.thinking`;
  the non-streaming path forwards `message.tool_calls` and
  `message.thinking` too (#1354 audit M20).
- An upstream SSE error frame (`data: {"error": {...}}`) was skipped as an
  empty delta, and the stream then ended with `done_reason: "stop"` — the
  client could not tell a failed generation from a real one. Both
  `/api/chat` and `/api/generate` now emit the Ollama ndjson
  `{"error": "..."}` object and stop (#1354 audit M20).
- `done_reason` now maps a `length` finish reason to `"length"` instead of
  always reporting `"stop"`.
- `options.num_ctx` is no longer mapped to `max_tokens`: it is the context
  window, and mapping it overwrote `num_predict` (the real output cap) with
  the default 2048 (or the client's window size), silently truncating
  long answers (#1354 audit M19).

### Fixed — prefix-cache hits now claim their blocks atomically
- `fetch_cache`'s hash-map branch looked prefix blocks up with
  `find_shared_prefix` (no reference taken) and incremented `ref_count`
  afterwards, so a block freed and reallocated between the two steps was
  pinned under a stale id holding different content — a silent KV hole
  that decodes as garbage. `get_computed_blocks(claim=True)` now takes the
  caller's reference inside the same paged-lock hold as the lookup, and
  the index branch releases its unused hash-map claims when it wins
  (#1354 audit H3). Blocks restored from SSD for a claiming caller now
  transfer the lazy-restore pin instead of stacking a second reference on
  it, which left every restored block permanently un-evictable
  (#1354 audit M11).

### Fixed — concurrent admissions can no longer evict the same model twice
- LRU admission picked its victim locklessly and only then called
  `unload_engine_async`, so two concurrent loads under memory pressure
  could select the same idle model and run two teardowns against one
  engine (two `stop()` calls). Victims are now claimed under the pool lock
  (`is_unloading` + a teardown count), a claimed entry is excluded from
  victim selection, and `unload_engine_async` skips an entry another
  teardown already owns; a stranded `is_unloading` flag with no live
  teardown is still recovered (#1354 audit H12). Recently evicted models
  also sort last for 5s so a reload that lost the race is not immediately
  evicted again.

### Fixed — weight conversion streams tensors instead of fp32-for-all; migrate no longer forces trust_remote_code (#1354 audit H10/M24)
- `convert_model` now scans the source shard headers, then reads one tensor at
  a time, remaps and (optionally) quantizes it, and appends it to the output
  safetensors shards (`model.safetensors` or `model-*-of-*.safetensors` plus an
  index), capping the in-memory batch at 2 GiB. Before this, every shard tensor
  was cast to fp32 and held in one dict — a 70B model peaked near 280 GB.
- Source dtypes (bf16/fp16/fp32) are preserved; weights are only cast when the
  operator passes an explicit `dtype`. The quantize-failure path still drops
  quantization for the whole model (#1059), re-streaming unquantized.
- The durability fsync after writing weights/config now opens the file `O_RDWR`
  instead of fsyncing a read-only descriptor, so the #811 guard is effective.
- Migration validation no longer forces `trust_remote_code=True`:
  `validate_model(..., trust_remote_code=False)` is the default, the admin route
  exposes the opt-in, and enabling it logs a warning naming the repo. The CLI
  pytorch `.bin` fallback reuses the streaming writer and keeps source dtypes
  instead of upcasting everything to fp32.

### Fixed — abort_all_requests runs on the MLX executor; cogvideox backend honours the async video contract (#1354 audit H4/H5)
- `abort_all_requests` (the memory-pressure batch abort) called
  `scheduler.abort_request` directly on the event-loop thread while the MLX
  executor thread's `step()` was concurrently popping/appending the same
  scheduler `waiting`/`running` deques (non-atomic deque operations). The batch
  abort is now submitted to the same single-worker MLX executor that runs
  `step()`, so only that thread mutates the queues. Terminal outputs and
  finished-event bookkeeping stay on the event loop, and the existing
  abort-count/logging contract is unchanged.
- Selecting the `cogvideox` video backend (`backend="cogvideox"` or any
  `_ALIASES` spelling such as `cog_video`) failed with
  `TypeError: object NoneType can't be used in 'await' expression`: the
  backend overrode the async `start`/`stop`/`generate` contract with sync
  methods, and `generate` still took the retired `prompt=` signature instead
  of `VideoGenParams`. The backend now honours the async contract, runs the
  blocking MLX generate on the video executor and the stop-path
  `mx.synchronize()`/`mx.clear_cache()` on the io executor (never the event
  loop thread), returns MP4 bytes like the other backends, and releases its
  staged VAE encoder on stop so memory is not retained between requests.

### Security (breaking) — tenant isolation now refuses to boot without FUSION_ROUTE_TOKEN
- `FUSION_TENANT_ISOLATION=true` previously accepted the public
  `X-Fusion-Route: gateway-decision` constant as proof of gateway origin.
  The constant is documented and client-settable, so a direct-port caller
  could forge both headers and reach another tenant's sessions/quota. The
  route guard now raises at install time when isolation is enabled without
  `FUSION_ROUTE_TOKEN` (#1354 audit H7). Multi-tenant deployments must set
  the shared secret on both the gateway and the backend; single-tenant
  deployments (isolation off) are unaffected.

### Changed — dead and deprecated config knobs removed (#1354, audit D1–D6)
- Removed `ServerConfig.default_timeout` and the serve `--timeout` flag. The
  field had no production reader — per-modality timeouts are the contract
  (#1191) — and the flag only mirrored its value, so operators who set it
  believed a global timeout applied when nothing consumed it.
- Removed the hidden deprecated serve flags `--simple-engine`, `--kv-bits`,
  `--kv-group-size`, `--draft-model`, `--num-draft-tokens`, `--specprefill`,
  `--specprefill-threshold`, `--specprefill-keep-pct` and
  `--specprefill-draft-model`. All were `argparse.SUPPRESS` no-ops kept for a
  one-release deprecation window that has now elapsed.
- Removed the duplicate `ServerConfig.kv_cache_dtype`; `SchedulerConfig.
  kv_cache_dtype` is the single source the `/metrics` resolver reads.
- Renamed the `pool/settings.py` stub `GlobalSettings` to `PoolTtlSettings`,
  ending the name collision with the admin settings surface.
- Dropped the phantom `FUSION_GPU_MEMORY_UTILIZATION` reference from the
  `gpu_memory_utilization` clamp comment — no code ever read that env var.

### Fixed — context budget no longer degrades to used=0 when a system message is inline
- Claude Code 2.1.154+ sends `role: "system"` entries inside the messages
  array. The Anthropic route consolidates them, but on the gateway's
  OpenAI path they reach the engine laid out mid-list, and
  `compute_prompt_tokens_for_messages` rendered the raw message list —
  the Qwen template raises `System message must be at the beginning.`,
  the estimate silently returned 0, and `X-Context-Budget` reported
  `used=0` (context warning disabled) while two ERROR lines per request
  claimed a template failure. The helper now counts through
  `engine.count_chat_tokens` when available, which applies the same
  `_sort_system_first` / core-prompt normalization as the real prompt
  build, so the estimate matches what is actually rendered.

### Fixed — single-model serve no longer loads a duplicate engine for the same weights
- `settings.model.default_model` is a HF repo id (`mlx-community/X`) but the
  pool registry keys the same checkpoint by its flattened cache-dir name
  (`mlx-community--X`). The boot single-model path registered the engine
  under the raw settings string, leaving the registry entry engine-less, so
  the first request naming the repo-key form loaded a second copy of the
  weights (observed: 2.2GB `BatchedEngine` + 2.8GB `VLMBatchedEngine` for
  Qwen3.5-4B) with separate prefix caches and an extra
  `PagedSSDCacheManager` sharing `~/.fusion-mlx/ssd_cache`. The boot path
  now resolves the serve target through the registry, adopts the entry's
  key and real `model_path`, and registers the settings string (plus an
  explicit `--served-model-name`) as aliases of that single engine. Also
  stops path-based lookups from resolving the relative settings string
  against the server CWD.

### Fixed — single-model serve keeps the registry entry's vlm engine type
- Adopting the registry entry in the boot single-model path also adopted
  its discovery type, but the loader still hard-coded `BatchedEngine` for
  everything that is not diffusion. A `vlm`-typed entry (Qwen3.5-4B is
  discovered as `vlm`) therefore lost vision at boot although a lazy pool
  load of the same checkpoint builds `VLMBatchedEngine`: images were
  rejected or ignored on a model that supports them. The loader now picks
  `VLMBatchedEngine` when the adopted entry is `vlm`-typed, and keeps
  `BatchedEngine` for `--text-only` / `force_text` as before.

### Changed — paged-cache false switches and legacy KV-quantization aliases removed (#1354, audit D2/D7)
- `SchedulerConfig.use_paged_cache` / `serve --use-paged-cache` /
  `bench --use-paged-cache` and their admin settings, i18n strings and
  reload wiring are gone. The scheduler never read that flag: paged
  memory + SSD cache activate from `enable_prefix_cache` and
  `paged_ssd_cache_dir`. `paged_cache_block_size` / `max_cache_blocks`
  remain because they are live (`sched_init.py:327-357` feeds both into
  `PagedCacheManager`; `_effective_max_blocks` at `sched_init.py:642`
  honors the operator cap) — the 1019 audit's D2 claim was half wrong.
- The legacy KV-quantization alias group is removed:
  `SchedulerConfig.kv_cache_quantization` / `_bits` / `_group_size` /
  `kv_cache_min_quantize_tokens`, the matching `serve` / `bench` flags,
  the mutual-exclusion and reasoning-compat checks, the `/metrics`
  legacy-bits fallback and `dtype_to_quantization_bits`. `--kv-cache-dtype`
  (or TurboQuant) is the single KV quantization surface; flywheel apply
  and the parity/flywheel routes now report `kv_cache_dtype`. Scripts
  passing the removed flags now fail at argparse — migrate them to
  `--kv-cache-dtype {bf16,int8,int4}`.

### Fixed — pool mode stops blaming external GPU processes; spec-route log flood
- The per-scheduler "GPU contention detected" warning fired in pool mode
  whenever co-resident engines decoded on the same GPU: their interleave
  (and the seconds-long power/thermal tail after a sibling stops) spikes
  the step-time CV, and the warning blamed a competing external process
  that does not exist. A process that has had two engines resident now
  suppresses the warning for good; single-engine serves keep the
  detector. The gate additionally requires a 3x slowdown against the
  engine's best rolling-window mean and no sibling decode over the
  sampled span plus 15s, so plain sub-30ms jitter no longer trips it.
  Suppressed signals log at DEBUG. Decode steps on both the regular and
  the pure-decode fast path register in the cross-scheduler registry
  (`scheduler/_contention.py`).
- `_try_spec_decode` guarded `_active_spec_method` by truthiness, but the
  "decided: no method" sentinel is `""` — falsy — so the request
  re-decided and re-logged `spec-route: no spec method loaded` on every
  decode step. The guard is now `is None`, so the route is decided once
  per request.

### Changed — --text-only wired pool-wide; mtp_enabled dead-knob fails visibly
- `serve --model-dir --text-only` (dest `no_mllm`) was a documented escape
  hatch with no wiring: the flag parsed, then nothing read it. It now maps
  to `ServerConfig.force_text`, and the engine pool loads VLM-family
  models as text-only BatchedEngine (distinct log line: "Loading model as
  LM (pool force_text=True)"); vision requests fail loudly instead of
  loading a broken vision tower. The single-model path logs the staged
  flag at load time.
- `mtp_enabled=True` in model_settings.json was inert on the serve load
  path — `set_mtp_active` only runs inside the OQ convert pipeline, which
  does not pass model_settings. `BatchedEngine.start` now warns loudly
  when the toggle is set, pointing at `--spec-decode mtp` / spec-auto
  resolution as the real activation path.
- spec-decode `auto` silently cleared an operator-passed `--enable-mtp`;
  it now logs a warning naming the resolved method so operators are not
  left believing native MTP is running when auto resolved to
  ddtree/n-gram suffix.

### Added — image gen defers to active LLM requests (bounded LLM-idle gate) (#1333)
- A running image job saturates the shared GPU command queue and starves
  concurrent LLM decode (observed 20 tok/s → 1 tok/s on Qwen3.8-27B while
  FLUX.1-dev ran). The memory admission gate (#1187) does not see compute
  contention.
- Before spawning the image worker, the engine now waits (0.5s poll) until
  no LLM engine has active requests, up to `FUSION_MEDIA_LLM_IDLE_WAIT_S`
  (default 60s, 0 disables). After the cap the job starts anyway, so image
  latency stays bounded and a continuously busy LLM never starves image gen.
- New lock-free `engine_core.llm_engines_busy()` reads each registered
  engine's `get_stats_snapshot()` — never blocks behind a decode step.

### Fixed — image gen: successful job no longer discarded on slow worker teardown (#1330)
- `MediaJobManager.run_image_job` raised `RuntimeError: worker exited -15`
  when the worker delivered its terminal `result` event but took more than
  the 3s grace window to exit — common after FLUX jobs, where interpreter
  teardown releases tens of GB of Metal buffers. A fully saved image was
  reported as `Image generation failed` after paying the full GPU cost.
- When the terminal result has been received, a non-zero worker exit code is
  now logged as a warning and the outputs are returned; the raise only fires
  when no result was delivered.


## [v0.10.14] — 2026-10-22

### Fixed — adapter registry lists adapters of slash model ids (#1317)
- `GET /admin/api/fine-tune/adapters` scanned the adapters dir at exactly two
  levels, so an adapter trained on an HF-style model id
  (`mlx-community/Qwen3.5-4B-MLX-4bit`, nesting three levels) was invisible
  and its parent org dir showed up as a bogus adapter entry.
- `list_adapters` now walks until a directory carries an adapter marker
  (`adapter_config.json`/`adapters.safetensors`) or is a leaf, derives the
  model id from the relative parent path, and never treats top-level dirs as
  adapters.

### Fixed — video jobs validate local media path existence before admission (#1325)
- A `POST /v1/videos/generate` naming a not-yet-written local image/video
  path passed the allow-list guard (which validates location only), got
  admitted, loaded the Wan2 engine and registered a 26.8 GB media
  reservation, and only failed inside PIL with a generic
  `Video generation failed` (`FileNotFoundError`).
- The three local-path validation sites in `videos_routes.py` now check
  `os.path.isfile` and reject with `400 {label} file not found: {path}`
  before any admission or engine work.

### Fixed — shell-registry heartbeat no longer floods the log (#1323)
- With fusion-gateway down, the 15s heartbeat logged a full-traceback
  `shell registry: round-trip failed` warning every tick (36 lines in ~9 min
  of server.log); the healthy path also emitted a per-tick INFO.
- Failure warnings are now rate-limited to one per 300s (traceback only when
  an exception was raised), the per-tick success INFO is gone, and recovery
  logs a single `recovered after N failed round-trip(s)` line.

### Fixed — adapter serve/unload routes accept repo-style model ids (#1319)
- `POST /admin/api/fine-tune/adapters/{model_id}/{adapter_name}/serve|unload`
  returned 404 whenever the model id contained a slash
  (e.g. `mlx-community/Qwen3.5-4B-MLX-4bit`): the two-segment route pattern
  never matched, so the request died in routing before any handler ran.
- Both routes now capture `{adapter_ref:path}` and split at the last `/`
  (adapter names never contain slashes); the plain two-segment form is
  unchanged.

### Improved — restricted-path 400s now explain how to allow a directory (#1321)
- `POST /v1/videos/generate` rejected legitimate client image paths with a bare
  `400 Image path targets a restricted directory` that named neither the
  allow-listed directories nor the `FUSION_MLX_ALLOWED_READ_DIRS` extension.
- The detail message now lists the allowed base dirs and the env knob; guard
  behavior is unchanged.

### Fixed — models written after startup are servable by id and path (#1316)
- Fine-tune → merge-adapter → chat with the fused model returned
  `404 not_found_error`: the pool only discovers models at startup or on an
  admin reload, so the freshly written directory was unknown, and a request
  naming its absolute path had no path→entry mapping either.
- `get_engine()` now registers an on-disk model directory that appeared after
  discovery (parent scan, merged without the stale-entry sweep so unloaded
  models from other roots survive) and resolves directory paths to the
  registry id of the entry that owns them.

### Fixed — high-frequency warnings throttled on scrape paths (#1314)
- `/metrics` renderer logged `High memory fragmentation` on every scrape that
  saw over 30% fragmentation; a 2-second scraper produced a warning per
  scrape and buried real errors. The gauge is still emitted every render, the
  warning now fires at most once per 300 s.
- Route guard warn-only mode logged `missing X-Fusion-Route` per request, so
  a scraper polling `/metrics` flooded the log the same way. Warnings are now
  throttled per `(host, path)` with a bounded map, so a rotating path set
  cannot grow it without limit.

### Fixed — bare repo names resolve to flattened cache keys (#1312)
- Registry keys use the flattened HF cache-dir form
  (`mlx-community--Qwen3.5-9B-4bit`), so a client sending the bare repo
  name `Qwen3.5-9B-4bit` got `404 not_found_error` even with the weights on
  disk. `EnginePool._resolve_hf_repo_id()` now matches repo-key spellings in
  both directions (slashed id ↔ flattened key, `models--` prefix stripped)
  and accepts a bare repo name when exactly one entry matches; ambiguous
  names still pass through instead of loading the wrong weights.

### Fixed — KV checkpoint disk cap enforced, resume prefers largest prefix (#1308)
- `enforce_disk_cap()` (20 GiB default, `FUSION_MLX_KV_CHECKPOINT_MAX_BYTES`)
  had no production caller — checkpoints reached 220 GB on disk. A
  throttled (5 min) pass now runs after every successful checkpoint write
  and logs `disk cap evicted N checkpoint(s), X GB remaining`.
- `find_resumable_kv_for_prompt()` returned the newest-mtime match, which
  is usually a small early checkpoint: a retry re-seeded 2048 tokens for a
  69845-token prompt while a 57344-token checkpoint for the same prompt sat
  on disk. Candidates are now sorted by offset (newest as tie-break), so
  the largest valid prefix wins.

### Added — monitor capacity gauges: swap rate, residency, p95 latency (#1296)
- `/metrics` now exposes swap gauges + a signed swap I/O rate
  (`fusion_mlx_swap_*`, `fusion_mlx_swap_rate_bytes_per_second`) sampled
  from `psutil.swap_memory()`; the rate is null on the first scrape and
  is the signed net of `sin`/`sout` deltas (negative = paging out under
  memory pressure), rebaselined on counter reset (macOS can report
  `used=0` on a swap-free machine).
- `/v1/health` memory adds `swap_*` fields and per-model `loaded_at` /
  `resident_seconds`; the pool records `EngineEntry.loaded_at` on attach
  and clears it on unload. Unknown load times serialize as `null`.
- `/metrics` adds `fusion_mlx_model_resident_seconds{model}` and p95
  gauges (`fusion_mlx_ttft_p95_seconds{model}`, aggregate
  `fusion_mlx_ttft_p95_seconds_all_models`) computed by nearest-rank over
  the existing `fusion_mlx_ttft_seconds` histogram buckets. No series is
  emitted when the source has no samples. The histograms are cumulative
  since process start, so these are lifetime p95 values, not windowed.
- Monitor UI: capacity gauge adds Available / Swap used / Swap rate
  tiles and a residency column; usage retrospection adds a p95 TTFT tile
  and a Requests/p95 chart toggle fed by the sampled p95 gauge.

### Fixed — embeddings/audio resolve "default" to their own modality (#1297)
- `_resolve_request_alias_or_default` / `_aliases_match` (service/helpers.py)
  are real 2-arg helpers again — sentinel maps to the caller's locked id,
  equality normalizes both sides through `resolve_model`, and a registry
  exception degrades to a literal comparison. They had been 1-arg degenerate
  stubs with zero production callers.
- `/v1/embeddings` now calls the helper: `model: "default"` maps to the
  configured embed id or the pool's single embedding entry instead of the
  served chat model (previously 400 `no_embedding_model`), and a short alias
  compares equal to the resolved HF path. With two or more embedding models
  and no configured id the sentinel is rejected as
  `400 embedding_model_ambiguous` naming the candidates — it no longer falls
  through to the chat resolver (which cold-loaded the served LLM on an
  embeddings call).
- OpenAI TTS ids `tts-1` / `tts-1-hd` join the audio alias registry, mapping
  to the Kokoro default, so `openai.audio.speech.create()` no longer 404s
  (the STT side already aliased `whisper-1`).
- `/v1/audio/transcriptions` / `/v1/audio/speech` map `"default"` to the STT
  (`whisper-large-v3`) / TTS (`Kokoro-82M`) default instead of the chat model;
  audio surfaces with no defined default answer 400 `model is required`.
- `tests/unit/test_request_time_alias_resolution.py` rescued from quarantine
  and rewritten against the current package + pool contract (29 pass),
  including a route-level test that fails if `create_speech` stops passing
  its TTS default and an ambiguity test for two-embedding pools.

### Fixed — embedded deep links recognized by the shell SDK (#1298)
- `?embedded=1` opened at top level (no parent iframe) now selects the
  embedded SDK path: no `standalone mode` console warning, and the host
  APIs (postMessage bridge, heartbeat responder, theme/lang events) are
  wired exactly as in the iframe case.
- Without a parent frame there is no host to answer, so host-relayed
  `http`/`toast`/`tab` calls degrade explicitly: `http` uses a direct
  same-origin request (logged once), toast logs locally, tab is a no-op.
- `web/src/sdk.ts` `isEmbedded()` now honors the URL flag, so auth headers
  and module chrome match the embedded posture on deep-link direct open.

### Fixed — SSD reconstruct cap no longer rejects warm >64k prefixes (#1306)
- A configured `ssd_reconstruct_max_tokens: 65536` rejected a warm
  69632-token agent prefix and every Claude Code turn re-prefilled all
  69k tokens (~236s) instead of reconstructing ~3s of KV from disk.
  The cap now defaults to `0` = unlimited (a value `<= 0` disables the
  gate on both admission paths); the knob stays for deployments that
  measured a slower reconstruct path.
- Reconstructs of 8192+ tokens log `PREFIX-PREP reconstruct done ...
  tokens= elapsed= tok_per_s=` so a slow path is visible in the server
  log instead of only being inferred from TTFT.
- `docs/configuration.md` documents the setting, env override and the
  0 = unlimited semantics.

### Fixed — one SchedulerConfig source of truth in the serve path (#1301)
- `serve_command` publishes the `SchedulerConfig` it builds (settings.json
  cache section already applied) on the config singleton, and `load_model`
  stamps that same object onto the live `Server`. The engine pool consumes
  it directly, so on-demand pool loads inherit the serve cache/spec-decode
  config instead of silently re-defaulting it (a 27B on-demand load could
  boot the 1GiB pure-memory prefix cache while the boot-time model ran the
  SSD config from settings.json).
- `Server._convert_scheduler_config` no longer copies a hand-maintained
  list of field names — the drift trap behind #1288/#1289. The field list
  is gone; every `SchedulerConfig` field reaches the pool by construction.
- New guard test `tests/unit/test_scheduler_config_single_source_1301.py`
  reflects over every `SchedulerConfig` field, stamps sentinels, and fails
  naming the dropped fields if any conversion point regresses to a partial
  copy. It also asserts the serve path builds `SchedulerConfig` exactly once.

### Fixed — SSD prefix reuse no longer skipped on unrelated store activity (#1299)
- Second wiring hole found while verifying: `get_app()` built `Server()`
  with a fresh default `ServerConfig()`, so pool-loaded engines (any model
  requested after boot) never saw the settings.json cache section even
  after the #1289 serve_command fix — the 27B booted the 1GiB pure-memory
  prefix cache while the boot-time 4B got the SSD-backed config.
  `get_app()` now builds `Server(get_config())`, and serve_command applies
  the cache section to the `get_config().scheduler` singleton as well as
  its local config.
- `_prepare_prefix_cache_for_request` skipped SSD reconstruct whenever ANY
  `store_cache` future was in flight — a global guard, so with parallel
  Claude Code sessions some other session's store almost always blocked
  reconstruct and every turn fell back to a full 37-110s re-prefill
  despite a warm SSD block table (~24k tokens, ~2s reconstruct at
  5.6ms/block post-#1286). The guard is now scoped: only a
  *same-conversation* (common-prefix ≥8192 or ratio ≥0.30) in-flight store
  keeps the skip, preserving freshness semantics; unrelated stores proceed
  with bounded lock contention.
- New optional setting `ssd_reconstruct_max_tokens` (`~/.fusion-mlx/settings.json`,
  env `FUSION_MLX_SSD_RECONSTRUCT_MAX_TOKENS` wins) overrides the stale
  4096-token SSD reconstruct cap — with the batch-eval tiered store,
  reconstruct (~11k tok/s) beats re-prefill (~528 tok/s solo) by ~20x;
  `start.sh` maps the setting into the server environment.
- `fetch_cache` no longer truncates at the hash-map boundary: the
  `find_shared_prefix` lookup stops at the first block whose table entry is
  missing, and the early return shadowed a deeper `_prefix_index` match —
  a store that partially de-duplicated (13 of 32 blocks reused) made every
  later request hit only those 13 blocks and re-prefill ~39k tokens.
  Both lookups now run, the longer one wins, and a fully-evicted index
  entry falls back to the hash-map hit instead of reporting a miss.
- Hook-seeded resumes no longer shadow a larger paged block table: the
  kv_resume re-seed hook (disconnect checkpoints) often carries a tiny
  early checkpoint (2048 tokens) that short-circuited the paged-SSD path
  and forced a 100s+ re-prefill on every resumed turn. The scheduler now
  runs prefix prep for hook-seeded requests and keeps whichever seed
  covers more tokens (`Request.kv_resume_seeded`).
- SSD blocks now survive across turns and restarts: two engines (the
  boot-time serve model and any pool-loaded model, e.g. 4B + 27B) each
  built a `PagedSSDCacheManager` over the same `ssd_cache` dir, and the
  idle manager's 60s orphan sweep deleted the other manager's freshly
  stored blocks as "unindexed orphans" (observed: 19+23+6 blocks removed,
  restart scans always 0 compatible). Swapping is now disabled while more
  than one manager shares a cache dir (live count read at sweep time,
  deregistered on `close()`).

### Fixed — SSE keepalive now fires during prefill (Claude Code disconnects)
- Streaming `/v1/chat/completions` responses were silent between request
  admission and the first decoded token: the loop-level
  `SSEKeepalive.maybe_ping()` else-branch only runs when the engine yields
  an empty output, and the engine yields nothing during prefill. Long
  prefills (60s+ TTFT on 27B with ~40k-token contexts) hit Claude Code's
  idle timeout and the client disconnected with "Streaming response ended
  before any complete data was received", falling back to non-streaming.
- New `stream_with_keepalive` wrapper (`api/utils.py`) awaits the engine
  iterator via `asyncio.wait` with the keepalive interval as timeout and
  injects `: keepalive` comment lines while no token has arrived; the chat
  streaming loop passes engine output through unchanged. Verified live:
  188s prefill stream with pings every 20s (5s for Claude Code requests),
  first token delivered, no client disconnect.

### Fixed — chat path resolves dynamic model aliases (#1290)
- `resolve_model_id` (server.py) now falls back to the dynamic alias
  registry (`aliases.json`) after the static `DEFAULT_ALIASES` table, so
  `/v1/chat/completions` with `model: "qwen3.5-9b-4bit"` lands on the loaded
  HF id instead of returning 404. Exact HF ids and unknown ids pass through
  unchanged; provider-prefix stripping is unchanged.
- The same resolver serves Anthropic/Ollama/Responses/audio/image routes,
  so alias ids now work on every API surface.

### Fixed — restore real-model TurboQuant test helpers (#1287)
- `test_turboquant_ssd` / `test_turboquant_batch_memory` loaded helpers from
  a non-existent `tests/unit/integration/test_full_integration.py`, so all 4
  real-model tests failed with FileNotFoundError on any machine with the
  model cached.
- New `tests/unit/turboquant_generate_helpers.py` drives the current
  Scheduler (paged SSD dir, block size, TurboQuant bits + attention patch),
  drains async `store_cache` futures, and closes the SSD manager between
  runs so the second scheduler's startup repair can't race the writer.
- Both tests resolve the model from the local `~/.fusion-mlx/models` cache
  directly (conftest replaces huggingface_hub with a MagicMock).
### Added — web monitor GUI upgrade: capacity gauge, retrospection, cards, log inspector (#1278)
- Metrics first screen: memory-pressure gauge (unified used/total bar) plus
  capacity tiles read straight from `/metrics` gauges — KV utilization,
  Metal active/wired, phys footprint, resident-model count/bytes, response
  cache hit rate, spec-decode accept rate.
- Usage retrospection: 5m/30m/2h/24h window selector with requests/failed/
  tokens/avg-TPS totals and a per-minute request chart. Frontend-only
  aggregation over the local sample ring persisted to localStorage
  (`web/src/components/usageStore.ts`) — no backend surface changes.
- Models page: registry cards grouped by modality (collapsible groups,
  one-click load/unload) replacing the flat paginated table.
- Logs page: inspector filters — level floor (all/≥debug/≥info/≥warn/≥error),
  case-insensitive keyword, "from HH:MM" time jump, with shown/total count.

### Added — embedded sub-page navigation (#1277)
- Shell-embedded web UI now renders a minimal in-module tab bar
  (Models/Metrics/Logs) so Metrics/Logs are reachable; the shell keeps
  owning the app chrome. Standalone mode unchanged (BottomNav).

### Fixed — single-model serve now applies the settings.json cache section (#1288)
- The `--model-dir` path applied the admin-panel `cache` section of
  settings.json; the single-model `serve <model>` path (the start.sh prod
  path) never did, so prod booted a 1GiB in-memory LRU (hot_cache_only, no
  SSD dir) while settings.json configured a 20GB hot cache + SSD dir.
- With 38k-token agent prompts (600 blocks × ~4.2MB KV), the hot LRU evicted
  entries while the same store was still saving → dedup defeated → every turn
  re-stored all blocks → 4096-block pool exhausted (17.9k OOB warnings, 29
  store_cache force-drains) → every agent turn serialized behind a ~3min
  store stall (Claude Code "hung" 2.5h).
- `_apply_settings_cache_section` (serve_command.py) mirrors the --model-dir
  application: `paged_ssd_cache_dir`, `hot_cache_max_size`, `hot_cache_only`,
  `initial_cache_blocks`, `ssd_cache_max_size`; no-op when the file/section
  is missing.

### Added — shell manifest ext fields: sub-pages, model search, engine notifications (#1281)
- `web/manifest.json` declares schema v1 ext fields: `pages`
  (/models /metrics /logs deep links), `searchProviders`
  (model search over the discovered registry), `notifications`
  (engine kind) — shell ⌘K + sidebar + bell consume them.
- Web bridge serves the two endpoints the ext entries point at:
  `GET /api/search/models?q=` (id/modality match, capped 8, no new engine
  surface) and `GET /api/notifications` (OOM-risk from `/v1/health` +
  resident models from `/admin/api/models`).

### Fixed — tiered-store per-block throughput 9.3x (#1272)
- The tiered-store path evaluated every KV tensor separately inside
  `_extract_tensor_bytes` (`mx.array` re-wrap + `mx.eval` per tensor): a
  192-block × 64-token × 32-layer store issued ~12k device syncs →
  52 ms/block, slow enough that the store worker stayed in flight while
  later requests skipped reconstruct ("store_cache in flight").
- `store_cache` now batch-evals each block's lazy slices once (one
  `mx.eval(*arrays)` per block), and `_extract_tensor_bytes` skips the
  re-wrap + eval for already-materialized arrays: 52 → 5.6 ms/block
  A/B on real MLX with a disk-backed SSD tier (~178 blocks/s).
- The per-tensor sync storm mostly hit small-block models — hybrid
  models with ArraysCache (e.g. Qwen3.5) get block size enlarged to
  2048 tokens, which hides the cost on the server path.

### Added — web monitor module bridge: serve + gateway wiring (#1276)
- `fusion-mlx web-serve [--port 11471]` serves the built `web/dist` UI plus
  a reverse proxy of the engine API surface (`/v1` `/admin` `/metrics`
  `/stats`) — the upstream that `web/manifest.json` now declares
  (`upstream` + `api_key_env: FUSION_MLX_WEB_API_KEY`), so gateway #232
  dynamic proxy resolves the module and `/shell/fusion-mlx/` stops 502ing.
- Auth: `FUSION_MLX_WEB_API_KEY` (when set) gates API-prefix paths on the
  bridge; forwarded requests carry the engine key resolved the same way
  the engine does (env > settings.json), so the embedded UI ships no
  secret. Unset = open, loopback posture.
- `start.sh web start|stop|status` lifecycle for the bridge; registration
  + heartbeat with the union-web shell gateway remains engine-side
  (`FUSION_SHELL_GATEWAY_URL` / `FUSION_GATEWAY_ADMIN_KEY`, #1220).
- UI build: `cd web && bun install && bun run build` (dist gitignored;
  the bridge logs a loud warning and keeps `/health` + the API proxy up
  when dist is missing).

### Fixed — completion summary ttft/prompt_eval measured backwards (#1265)
- `_log_completion_summary` computed `ttft = now - first_token_at` — the
  decode window — instead of time TO the first token. An 84s 68,808-token
  prefill logged `ttft=0.28s | prompt_eval=0.0ms/token`; monitoring built
  on these fields was invalid for any long prefill.
- ttft is now `first_token_at - (generation_started_at or arrival_time)`;
  prefill rates divide by actually-prefilled tokens
  (`prompt_tokens - cached_tokens`); decode window derived consistently.
- Secondary: `first_token_at` was only stamped when
  `num_output_tokens == 1`, so a spec-decode/MTP first step emitting >1
  token never got a timestamp; guard is now `>= 1`.
- Log line field names/format unchanged (parser-compatible).

### Fixed — paged-cache block cap scaled to model context (#1264)
- `max_cache_blocks` (default 1000 → 64k tokens at block_size=64) was
  independent of the loaded model's context length: any prompt beyond
  cap*block_size tokens hit "Out of cache blocks" and lost KV resume on
  models with larger contexts (e.g. Qwen3.8-27B @ 262,144).
- The scheduler now raises the cap to `ceil(context_length / block_size)`
  when the configured value is below that floor (configured values above
  the floor still win); INFO log when raised.
- New `/metrics` counters `fusion_mlx_kv_block_oob_total{scope=paged|prefix}`
  surface block-cap exhaustion at both allocation-failure sites, with the
  cap/model included in the warnings.


### Fixed — Claude Code thinking/temp normalization on the OpenAI chat surface
- Claude Code reaches fusion-mlx through the Anthropic→OpenAI converter
  (fusion-gateway) which drops the Anthropic-style `thinking` param and
  rewrites temperature to 0.7. The OpenAI route then applies the legacy
  AtomCode force-False thinking default (the #0913 model-aware fix only
  covered the Anthropic route), so thinking-family models (Qwen3.8-27B)
  ran non-thinking on large agent contexts and degenerated to terse
  echoes ("No response requested.", finish=stop, 4 tokens) with zero
  API-level errors.
- `POST /v1/chat/completions`, `POST /v1/stream`, and `POST /v1/resume`
  now detect Claude Code requests by their stable system-prompt signature
  ("You are Claude Code") and force `enable_thinking=True` (unless the
  client explicitly disabled it) + cap temperature at 0.6 (Qwen3
  thinking-mode recommendation, only lowered, never raised). Kill switch:
  `FUSION_MLX_CC_THINKING_FORCE=0`.


### Added — Union Web monitor SPA as a shell module (#1220)
- New `web/` package: React + Vite monitor SPA (Models, Metrics, Logs)
  built against the `@fusion/web-ui` preset, shipped as a union-web shell
  module. `GET /` serves the built `web/dist/index.html` (JSON probe
  fallback for source installs without a dist); `/assets/*` is mounted
  after every API router so it can never shadow an API route.
- New `GET /admin/api/logs/stream` SSE endpoint: tails `server.log`
  (rotation-aware), heartbeats every 15s, and parses nothing — clients get
  raw lines so no log-format change can break the stream.
- `fusion_mlx/shell_registry.py`: optional gateway registration +
  heartbeat (`FUSION_SHELL_GATEWAY_URL` + `FUSION_GATEWAY_ADMIN_KEY`, also
  readable from a `shell` block in `~/.fusion-mlx/settings.json`). A dead
  gateway is logged, never fatal.
- Build: `cd web && bun install && bun run build`. Standalone dev uses
  `VITE_API_KEY`; embedded use inherits the gateway's injected auth.

### Fixed — image quality tier never reroutes silently (#1251)
- `quality` now defaults to `"auto"` (use the requested model). `"fast"`
  is an explicit opt-in for distilled-sibling routing. The response echoes
  `model` (what actually ran) and `requested_model` (what was asked for),
  and every substitution logs at WARNING.

### Fixed — 507 phantom residency after evicting all LLM models (#1250)
- Image admission projected over budget with no evictable victim because
  the ceiling accounting still counted pure KV/prefix-cache bytes that
  outlive their owning model. The pool now purges pure caches once, then
  re-projects before rejecting, and the failure log carries a per-model
  `breakdown=` plus `process_residual` so the next 507 is attributable.

### Fixed — `_boundary_snapshots` grew unbounded (224 GB observed) (#1249)
- The snapshot store now enforces a 64 GiB disk budget with LRU eviction
  (oldest mtime first, registry entries dropped with the files), and
  `rmtree` retries transient failures instead of giving up on the first
  Errno 66 with an orphan left behind.

### Fixed — scheduler wedged permanently after a finished request (#1248)
- Root cause: a never-completing `store_cache` future pinned the pending
  async-remove set, which gates admission forever — the request deferred
  once and then nothing ran. Stale futures are now force-drained after
  180s (cancel + WARNING) releasing the gate; SSD tier reuse is skipped
  while a store is in flight; SSD reconstruct is capped at 4096 cached
  tokens (a 9472-token reconstruct measured 30+ min vs ~30s full prefill);
  prefix-prep tracing moved to debug; `/metrics` reads a lock-free stats
  snapshot so it never blocks behind prefill. Aborted requests re-seed a
  client retry by prompt hash (`FUSION_MLX_KV_CHECKPOINT_INTERVAL`).
- The Metal wired-limit fail-fast margin is 12 GiB below
  `iogpu.wired_limit_mb`, so an over-budget load errors out instead of
  stalling Metal indefinitely.

### Fixed — model_settings duplicate slash/dash keys logged as conflicts (#1247)
- Slash/hyphen variants of the same model id collapsed to one canonical
  key still do, but an identical duplicate is now ignored at debug level
  and a divergent duplicate keeps the first entry with a single WARNING
  naming both raw keys (previously an ERROR on every load).

### Added — Wan2.2 turbo few-step LoRA + preset knob (#1217)
- `/v1/videos/generate` on Wan2.2-TI2V-5B accepts `"turbo": true` (or
  `"lora": "<path>"`, explicit path wins). Auto-detect looks for
  `turbo_lora.safetensors` / `*turbo*.safetensors` next to the model, then
  `~/.fusion-mlx/models/wan22-turbo-lora/`. The community turbo delta LoRA
  (Wan2.2-TI2V-5B-Turbo, Self-Forcing distillation) ships the ComfyUI
  extraction format — the wan2 LoRA runtime now consumes all of it:
  `lora_down`/`lora_up` pairs, `diff_b` bias deltas, and
  `norm_q`/`norm_k`/`norm3` weight deltas (previously silently dropped).
  The merge moved to weight space with re-quantization for q8 checkpoints
  (the old model-space path dequantized every targeted layer to bf16 —
  turbo LoRAs target all 457 modules, which would balloon the q8 model
  back to bf16). Preset applied when the request leaves steps/cfg unset:
  steps=4 (range 4-8, clamped above 8), cfg=1.0 (distillation bakes
  guidance in; also skips the uncond pass), scheduler unipc. Measured
  1280x704x81f seed 42, same session: turbo 164.4s wall / 39.6s denoise
  (9.9 s/step) vs the 40-step default baseline 1416.6s wall / 1254.1s
  denoise (31.4 s/step) — 8.6x wall-clock, 31.7x denoise. Clean
  signalstats (turbo YMIN 20-28 / YMAX 140-158; baseline YMIN 11-19 /
  YMAX 233-243), no NaN, no black frames on either. Recommended preset
  documented in `docs/api-reference.md`.

### Fixed — ltx2/ltx2_5 now emit per-step progress (#1243)
- The ltx2 and ltx2_5 backends accepted `on_step` but never fired it, so
  the #1189 video watchdog heartbeat never advanced on those paths — any
  LTX-2/LTX-2.5 render over the staleness window (600s default) was
  falsely reported hung and poisoned the video executor while still
  denoising. All denoise loops (`denoise_distilled`, `denoise_dev`,
  `denoise_dev_av`, `denoise_res2s_av`, `denoise_distilled_t2v`,
  `denoise_distilled_av`) now fire `on_step(step, total)` per step, and
  both backends convert the async engine callback via
  `make_sync_step_callback`. E2E: LTX-2.5 121-frame 960x640 two-stage
  generation (76s) completed clean with a 60s watchdog window (would
  have poisoned at 60s before the fix).

### Changed — Wan2 mx.compile now defaults ON (#1216)
- The chunked-SDPA helper no longer calls `mx.eval` mid-loop (it raised
  "Attempting to eval an array during function transformations" under
  `mx.compile`), so the long-seq path (1280x704x81f, seq=18480) can
  compile. Wan2.2 `no_compile` now defaults to compile-ON for both the
  API generate path and the FusionComfyUI stage path; opt out with
  `no_compile: true` on `/v1/videos/generate`. Measured on Wan2.2-TI2V-5B
  q8 (1280x704x81f, seed 42, same session): 48.2 s/step eager vs
  24.0 s/step compiled (2.0x), identical signalstats, no NaN, peak RSS
  18.8 -> 20.4 GiB.

### Fixed — video executor falsely poisoned by long-but-progressing generations
- The #1189 watchdog heartbeat never fired for video: the engine's step
  wrapper was sync while `StepCallback` is async (`run_coroutine_threadsafe`
  TypeError swallowed at debug level), no wrapper was injected on the
  plain HTTP route, and the hunyuanvideo backend hardcoded `on_step=None`.
  Any wan2/hunyuanvideo render over the 600s staleness window (e.g.
  1280x704x81f eager at 785s) was reported hung and poisoned the video
  executor while still denoising. The wrapper is now async, a
  heartbeat-only wrapper (purely internal, no user-visible callback
  semantics — #171 contract kept) is injected when the caller passes no
  `on_step`, and hunyuanvideo converts the async callback via
  `make_sync_step_callback`. Remaining ltx2 per-step gap tracked in #1243.

### Fixed — video pipelines silently generated garbage with missing/random weights (#1219)
- **Fail-visible weight loading:** svd / hunyuanvideo / opensora pipelines
  raise `FileNotFoundError` when converted weights are missing instead of
  silently running with random-init weights and "successfully" producing
  garbage. The opensora backend `start()` requires `weights.npz` +
  `t5_encoder/` + `vae/` and loads a real UMT5 text encoder + VAE —
  stub/zero-embedding and latent-as-video paths were removed. Root cause
  included `mlx.utils.load_weights` removal in mlx 0.32 breaking every
  svd-family weight load silently; replaced with a shared
  `video/common/weights.py` directory loader.
- **hunyuanvideo VAE real-weight support:** `_remap_vae_weights` maps
  official diffusers `AutoencoderKLCausal3D` keys to our module names
  (verified 248/248 key+shape coverage), and `from_pretrained` raises on
  any unmatched tensor — a partially-random VAE is refused. Real-weights
  E2E verified: DiT + VAE + CLIP-L/Llama3 dual text encoder loaded from
  official weights, 720x480 57-frame clip generated with non-degenerate
  frame statistics (mean range 0.22–0.34, std 0.27–0.37).
- **Llama3 text-encoder mask dtype:** attention mask built in the
  activation dtype — fp32 mask crashed `mx.fast` SDPA with real fp16
  weights.

### Added — image quality-tier routing + DPM-Solver++(2M) dev-tier scheduler (#1202)
- **Default route is fast**: `POST /v1/images/generations` accepts
  `quality: "fast"|"high"` (default `fast`). Plain txt2img requests on a
  full-diffusion Flux model are routed to the loaded distilled sibling
  (FLUX.1-dev → FLUX.1-schnell, FLUX.2-dev → FLUX.2-klein); variant or
  image-input requests keep the requested model, and missing siblings
  fall back cleanly. Measured ≥4x e2e speedup vs the 28-step dev
  baseline on the same prompt/seed/resolution.
- **`dpmpp_2m` contrib scheduler**: DPM-Solver++(2M) for mflux
  flow-matching models (variable-step AB2, exact mirror of the Euler
  sigma schedule). Request param `scheduler="dpmpp_2m"` reaches it on
  both single-call and staged paths; registered in the image worker
  subprocess too. Verified: dev 12-step dpmpp retains sharpness 1.03x /
  colorfulness 1.06x vs the 28-step Euler reference with paired timing
  showing no per-step overhead.
- **Observability**: routing is logged per request and counted in
  `/metrics` (`fusion_mlx_image_quality_tier_total`,
  `fusion_mlx_image_quality_tier_by_tier{tier=...}`).
- **Catalog**: `flux-1` alias now points at the distilled
  `black-forest-labs/FLUX.1-schnell`. LTX2/LTX-2.5 video models already
  serve distilled weights by default — no change needed there.
### Fixed — alias serves bypassed the #1194 tier-budget gate; shadow route hid rejections (#1194)
- **Boot-gate bypass closed:** `serve --model <hf-repo-id>` passed the bare repo
  id to the size estimate, which raised "No model weights found" and was
  swallowed — size stayed 0, so the P0 budget check was skipped AND
  `tier_resident_bytes` undercounted. The estimate (`_estimate_single_model_size`)
  now retries the hub-cache snapshot layouts (`HF_HOME`, `~/.fusion-mlx/models`,
  `~/.cache/huggingface/hub`) and warns loudly when no size can be found.
- **Shadow-route fix:** the gui_compat `/v1/models/{id}/load` route shadows the
  public handler and degraded a pool budget rejection into 404 "not found".
  Budget/memory rejections (`ModelTooLargeError`, `InsufficientMemoryError`) now
  surface as 503 with the reason, mirroring the public route.
- Verified on the 11433 debug instance with a real model: 1GB budget rejects a
  2.97GB boot loudly; 3.5GB budget rejects a second 0.68GB load with
  `fusion_mlx_tier_budget_rejections_total 1`; 8GB budget loads both models with
  correct `fusion_mlx_model_memory_bytes` accounting.
### Added — Metal submission pacing gate + dynamic TDM throttle (#1197)
- **`fusion_mlx/pacing.py`**: per-workload-class token buckets (llm /
  image / video / laya) gating every Metal-bound executor submission.
  Master switch `FUSION_MLX_PACING=off`; per-class
  `FUSION_MLX_PACE_<CLASS>_RATE` / `_BURST` knobs.
- **Stage-2 AIMD controller**: LLM TPS + diffusion FPS quality signals
  shrink aggressor budgets with hysteresis + cooldown + 25% floors —
  converges without oscillation (proven by unit test).
- **Metrics**: per-class rate / submissions / throttled on `/metrics`.
- Safety: gate runs only on the async side (never inside an executor
  worker — #1171 self-deadlock shape); llm gate precedes G2 deadline
  arming; throttled submissions surface explicit errors. See
  `docs/pacing-gate.md`.

### Added — chaos fault-injection suite (#1195)
- **`tests/chaos/`**: 6 scenarios (H1 GPU-stall shape, H2 lock-order
  inversion, H3 executor block, H4 FD leak, #1184 training-contention,
  long-request + spike) each asserting detection < 60s, recovery < 120s
  and zero silent request loss, with scaled windows via the production
  env knobs.
- **Dedicated CI `chaos` job** (time-boxed, 15 min) — real GPU/Metal
  stalls are documented-skip: injected at the watchdog-input level
  instead (`docs/chaos-suite.md`).

### Added — hang diagnosis tooling: one-command before-restart capture + H1-H4 playbook (#1188)
- **`scripts/hang-capture.sh <PID> [PORT] [OUTDIR]`:** gathers process
  state, per-thread CPU, SIGUSR1 faulthandler dump, py-spy / native
  `sample` profiles, fd usage vs `ulimit -n`, the kernel Metal log (10m),
  live /metrics (watchdog / fd / admission / eviction series, with
  auth-key pickup from settings.json) and the workload state at hang time
  (admission status + fine-tune jobs — the #1184 overlap check), then
  prints classification hints.
- **`docs/hang-diagnosis.md`:** H1-H4 fingerprint table (which capture
  artifact decides each hypothesis), tooling that already ships, and the
  report template. Attribution of the next hang is intentionally pending
  — tooling only, no speculative fixes per the issue.

### Fixed — shim nanobind GIL audit: release GIL across heavy C++ calls (#1193)
- **Audit table committed:** `fusion_mlx/shim/GIL_AUDIT.md` covers 100% of
  the nanobind bound surface (15 members); a source-level test enforces
  the table stays complete and that heavy bindings keep their GIL
  release.
- **Fixes:** `hardware_probe` / `hardware_probe_dict` released the GIL
  across the first-call MTLDevice scan (ms-scale) — previously it held
  the GIL, the H3 event-loop-block fingerprint. `EngineRunner`
  start/stop/submit already released (now documented).
- **Proof test:** new `_test_slow_call` binding (GIL released) lets
  `tests/unit/test_shim_gil_1193.py` deterministically verify a slow
  shim call does not starve a concurrent asyncio heartbeat / Python
  thread (native path; skipped when the shim extension is not built).

### Added — VramAllocator tier budgets enforced on every model-load path (#1194)
- **Bypass closed:** `serve --model <X>` (`Server._load_single_model`) created
  engines directly and never passed `EnginePool._load_engine` — the only
  tier-budget choke point. It now checks the P0 budget BEFORE the load
  (rejection = loud boot failure with `ModelTooLargeError`) and registers
  the real on-disk weight size, so the primary model is visible to
  `tier_resident_bytes` accounting.
- **Config wiring:** budgets existed since #1170 but nothing ever set them.
  New MemoryConfig `tier_budget_p0_gb` / `tier_budget_p1_gb` (0 = unbounded
  default) + env overrides `FUSION_MLX_TIER_BUDGET_P0_GB` /
  `FUSION_MLX_TIER_BUDGET_P1_GB`, wired at boot.
- **Observability:** `fusion_mlx_tier_budget_rejections_total` (+ sparse
  per-tier series) on /metrics.
- **Inventory:** `docs/tier-budget-load-paths.md` documents all 24 checked
  load sites, the formerly-bypassing paths and their disposition.
- **Fixed latent bug:** the pre-existing reject branch raised
  `ModelTooLargeError(reason)` with the wrong signature (TypeError whenever
  any budget was set) — now constructs the exception correctly.

### Added — active FD watchdog: per-type accounting + 80% warn / 90% new-stream rejection (#1192)
- **In-engine FD counter:** `fusion_mlx/fd_watchdog.py` samples open fds
  (/proc/self/fd or /dev/fd), classifies each (socket / file / pipe /
  other) with a 1s-throttled snapshot and a 60-entry history ring. Every
  syscall is guarded — the watchdog can never break a request.
- **Pressure gates:** WARNING at 80% of `RLIMIT_NOFILE` (300s throttle);
  at 90% NEW streams are rejected with 503 while existing streams are
  untouched — wired before the StreamingResponse construction on all 7
  stream entry points (OpenAI chat/resume/markitdown, Anthropic SSE, TTS
  streaming, OpenClaw).
- **Leak attribution:** per-type open/close delta over the history window
  (`fusion_mlx_fd_leak_delta{type}`) makes a leaking path identifiable
  from /metrics alone.
- **Metrics:** `fusion_mlx_fd_used`, `fusion_mlx_fd_limit`,
  `fusion_mlx_fd_by_type{type}`, `fusion_mlx_fd_pressure_rejections_total`,
  `fusion_mlx_fd_warn_total`. Knobs: `FUSION_MLX_FD_WARN_RATIO` /
  `FUSION_MLX_FD_REJECT_RATIO` (defaults 0.80 / 0.90).

### Added — lock inventory + global ordering discipline + debug assertions (#1190)
- **Inventory committed:** `docs/LOCK_INVENTORY.md` — 140 lock sites
  inventoried, pool-package lock table, all verified nested-acquisition
  edges, and an 11-site TOCTOU register. No reverse-order (deadlock) pairs
  exist today; the declared order codifies the de-facto one.
- **Debug lock-order assertions:** `fusion_mlx/pool/lock_order.py` —
  TrackedAsyncLock / TrackedThreadLock wrappers (drop-in subclasses) wired
  into the pool's main/pinned/discover-sync/adapter-swap locks and the
  enforcer's state lock. Off by default; `FUSION_MLX_LOCK_DEBUG=1` logs
  violations, `+FUSION_MLX_LOCK_DEBUG_STRICT=1` raises.
- **Two TOCTOU fixes:** `_last_evicted_at` write and `_eviction_marked`
  discard in `ProcessMemoryEnforcer` now happen under `_state_lock`
  (previously raced `prune_model_state`).
- **Fixed pre-existing NameError:** `apply_embedding_batch_size` crashed
  when no embedding engine was lazily loaded yet.

### Added — unified heavy-workload admission gate (#1187)
- **Single safety line for heavy work:** training, image and video
  workloads now pass one gate before starting compute:
  `resident usage + task budget <= physical * safety_line` (default 0.85,
  MemoryConfig `heavy_admission_safety_line`, env
  `FUSION_MLX_HEAVY_ADMISSION_LINE` override, `FUSION_MLX_HEAVY_ADMISSION=off`
  disables). Previously fine-tune and video started with no memory
  admission at all — a training run alongside resident serving weights
  saturated the GPU for hours (#1184/#1186).
- **Training:** jobs are deferred while a serving window holds a pause
  (`POST /v1/admission/pause` / `resume`, 30s recheck), or FAILED with a
  clear reason when the line is exceeded; all six training services
  (fine-tune, VL, GRPO, DPO, RFT, reward) are covered.
- **Image/video:** rejects raise `InsufficientMemoryError` /
  `VideoMemoryPressureError` → HTTP 507, before the pool eviction loop /
  video mutex respectively.
- **Observability:** `/v1/admission/status` snapshot (GB-rounded) plus
  `fusion_mlx_admission_{admitted,rejected,deferred}_total` Prometheus
  counters per kind.

### Added — executor watchdog generalized to image/video/audio/laya (#1189)
- **One watchdog, per-executor instances:** new `fusion_mlx/executor_watchdog.py`
  (`ExecutorWatchdog` + shared 1s daemon tick thread) mirrors the llm G2
  semantics — `begin_job`/`heartbeat()`/`end_job` brackets around every media
  dispatch, `check()` fires `on_hang` once per wedged job (never re-fires
  while the same job is inflight). LLM watchdog untouched.
- **Poison + fast-fail + recovery:** `on_hang` → `poison_executor(<pool>)`
  (fresh worker swapped into the registry). Image keeps its existing S5
  in-generate recovery; video reuses the #811 R-3 path; audio and laya gain
  new poison flags + `is_/reset_` accessors in `engine_core`, with loud
  503 fast-fail gates (`Retry-After: 5`) on the 5 audio routes and
  `/v1/laya/decide` before dispatch.
- **Wiring:** image in-process generate (per-denoise-step heartbeat,
  subprocess mode excluded — it has real timeout-kill), video generate
  (on_step heartbeat), TTS synthesize + streaming loop (per-chunk heartbeat),
  STT transcribe, STS process, ACE-Step music generate (previously had NO
  dispatch timeout at all), laya router predict. A timed-out dispatch leaves
  the watchdog job inflight so the orphaned stuck worker still gets poisoned.
- **Metrics:** `/metrics` now exposes `fusion_mlx_watchdog_heartbeat_age_seconds
  {executor}` gauges (inflight/recent jobs only) and
  `fusion_mlx_watchdog_poison_total` (+ per-executor sparse series). Windows:
  FUSION_{IMAGE,VIDEO,AUDIO,LAYA}_WATCHDOG_TIMEOUT (600/600/300/120s default);
  image+audio honor the llm watchdog's media-defer budget (GPU starvation is
  not a hang).

### Changed — fine-tune `train()` runs in a spawned process with its own Metal memory limit (#1186)
- **Process isolation:** text SFT (`FineTuneService`) and VL SFT
  (`VLMFineTuneService`) now execute training in a spawned child OS
  process (spawn context, duplex-pipe IPC). The serving process no longer
  shares the GPU command stream with a multi-hour training run — laya
  `/v1/laya/decide` P50 stays at 6.6ms under concurrent fine-tune load
  (was 100-900ms in-process, #1184).
- **Metal memory budget:** the child applies `mx.set_memory_limit` at
  startup; default auto = 60% of physical memory (calibrated against the
  64.9GB observed training peak on 128GB), overridable per job via
  `memory_limit_gb`.
- **Kill policy:** new config knobs `execution_mode` (`process` default,
  `thread` legacy), `on_process_kill` (`mark_failed` default |
  `auto_restart` with `max_restarts`, `attempts` persisted). Cancel,
  fatal-interrupt (#1205 chain) and server shutdown all terminate the
  child. External job-status API semantics unchanged.

### Changed — 5 slow-path attention families moved to mx.fast SDPA (#1201)
- hunyuanvideo (dit.py x3, text_encoder.py x2, vae.py), svd (unet.py x3,
  clip_vision.py), opensora (transformer.py x3), latentsync_mlx
  (attention.py, vae.py) and mage (layers.py) implemented attention as
  manual `(q*scale) @ k^T -> softmax -> @ v`, materializing the O(N^2)
  score matrix every denoising step. All 16 sites now call
  `mx.fast.scaled_dot_product_attention` (cosmos-style, minimal change);
  masked sites pass the additive mask through unchanged; headless sites
  (hunyuanvideo/svd VAE mid-attention) get a temporary head axis.
- Op-level bench (benchmarks/sdpa_1201_bench.py, bf16, 15 iters,
  M-series GPU): hunyuanvideo dit 6.5-7x, svd spatial 12.6x, opensora
  2.9x, mage 2.75x, hunyuanvideo text_encoder self 3.9x; no site
  regresses meaningfully (largest loss 0.04 -> 0.09 ms on the one-shot
  text-encoder cross site). Full-model step-time/visual spot-checks are
  not runnable today: these families have no cached weights and stub
  serving backends; equivalence is covered by unit tests
  (tests/unit/test_slow_path_sdpa_1201.py, manual-reference parity +
  per-family forward smoke tests).

## [v0.10.13] — 2026-10-15

### Fixed — Wan2.2-TI2V-5B q8 fp32-poisoning of the residual stream + chunk tuning (#1208)
- **fp32 containment (`_q8_fp32_accum`):** the #500/#503 NaN fix cast the
  residual stream to float32 before every q8 QuantizedLinear once
  `seq > 16384`, but the fp32 GEMM OUTPUT flowed back into the residual —
  after block 1 every op in all 30 blocks (norms, GELU, SDPA, elementwise,
  the q8 GEMMs themselves) ran on fp32 activations, collapsing FLOP
  utilization ~6.7x (~95 s/step at 1280x704x81f). The GEMM input stays
  fp32 (the q8 kernel needs it: bf16 accumulator saturates to 1.7e38 at
  long seq), but each output is now cast straight back to the residual
  dtype — fp32 never re-enters the stream. Self/cross attention q/k/v/o
  and FFN fc2 all covered; SDPA stays all-bf16 (matches official autocast).
  Measured on Wan2.2-TI2V-5B q8, 1280x704x81f, seq=18480: 69.9 → 42.8
  s/step (1.64x).
- **Geometric chunk derivation:** the auto-enabled
  `FUSION_WAN2_ATTN_CHUNK` no longer hard-codes 8192. The chunk is the
  smallest power of two ≥ seq/2 capped at the 16384 freeze threshold, so
  seq=18480 pays 2 Q-chunks instead of 3, seq=50000 pays 4 instead of 7.
  Verified safe at chunk=16384/seq=18480 (finite latents, no Metal
  freeze). Combined: 69.9 → 28.8 s/step (2.43x vs the poisoned baseline,
  3.3x vs the issue's 95 s/step measurement).
- `mx.compile` remains OFF for the long-seq chunked path: the chunked-SDPA
  helper's incremental `mx.eval` (peak-buffer bound) is illegal under
  compile; short-seq stays opt-in as before.

## [v0.10.13] — 2026-10-15

### Fixed — head-of-line blocking behind one oversized chunked-prefill prompt (#1204)
- **Per-chunk admission budgeting:** `_schedule_waiting` counted an
  in-flight chunked prefill's FULL remaining prompt (an 83,254-token
  prompt = 83K tokens) against `max_num_batched_tokens`, so every waiting
  request starved until the whole prefill finished (observed: 55+ min at
  ~25 tok/s with waiting=3, running=0). The budget now counts only the
  NEXT chunk (`prefill_step_size`, clamped to what's left) of each
  in-flight prefill — what a forward pass actually contains — via the new
  `_next_chunk_token_load()`. Memory stays bounded by the per-chunk
  hard-limit check in `_step_prefill_chunk` and the KV-headroom admission
  guard.
- **Throttle floor at 512 tokens:** the adaptive prefill chunk-size
  throttle could shrink chunks to 64 tokens, where per-step fixed
  overhead dominates and throughput collapses (~25 tok/s on the 83K
  prompt). Throttled chunks now floor at
  `_PREFILL_THROTTLE_FLOOR_TOKENS = 512`, and the enforcer's
  `prefill_min_chunk_tokens` default moves 256 → 512.
- **Typed capacity rejection mid-chunk:** a `PrefillMemoryExceededError`
  raised during `_advance_chunked_prefills` is no longer an uncaught
  exception crashing the scheduling loop (it is not a `RuntimeError`
  subclass, so the existing handler missed it). It now surfaces as
  `finish_reason="error"` with `error_code="prefill_memory_exceeded"` and
  request/estimated/limit metadata, matching the preflight rejection
  contract.
- **Test debt cleared:** `tests/unit/test_scheduler_chunked_prefill.py`
  (10 stale failures, quarantined since 2026-08-22) rescued and removed
  from `debt_modules.txt` — config-default drift, GLM adaptive-prefill
  relocation (now in `patches/glm_moe_dsa`, covered by its own tests),
  chunked-OOM requeue → in-place retry (#1171) contract, throttle patch
  targets, and `_PreflightRejection` import path.

### Fixed — fatal-exit path no longer silently destroys fine-tune jobs (#1205)
- **Tolerant job recovery:** persisted `jobs.json` records written by older
  versions (or newer ones — unknown `config`/`progress` keys) are now
  loaded with unknown keys dropped and a warning, instead of the whole
  record (and every job after it in the file) being discarded. Unknown
  status strings map to `failed` rather than raising.
- **Graceful fatal path:** `fusion_mlx.utils.fatal.fatal_exit` runs
  registered pre-exit hooks (bounded 10s total, exceptions logged and
  skipped) before `os._exit`, so in-flight state can be persisted on the
  way out.
- **Training defer + checkpoint-on-exit:** `ProcessMemoryEnforcer` defers
  the unrecoverable-memory fatal exit by up to
  `FUSION_TRAINING_FATAL_GRACE_POLLS` (default 30) extra polls while a
  fine-tune job is in flight, giving the trainer's periodic
  `steps_per_save` adapter checkpoint a chance to land. The in-flight job
  is marked `failed` with a `resume via init_adapter_path` hint and
  persisted via a fatal hook before the process exits — previously the
  9h-training-loss scenario from #1182 also destroyed the job bookkeeping.
- **Fine-tune on serve-booted models fixed (found during #1205
  verification):** `EnginePool.register_engine` dropped the model path
  (hardcoded `""`), so `_resolve_model_path` returned an empty string and
  the trainer called `mlx_lm load("")`, dying on a relative `config.json`
  for every model loaded via the single-model serve path. The path is now
  passed through and lands on `entry.model_path`.
- **Watchdog disarmed by leaked step window:** a raising or cancelled
  LLM step left `_llm_step_window` armed (the post-step clear only ran
  on success), permanently disarming the hang watchdog — its staleness
  comparison read the leaked giant window. The clear now runs in a
  `finally`, and the watchdog test fixtures reset the window.

### Fixed — SFT fine-tune can resume from an adapter checkpoint (#1182)
- `FineTuneConfig` gains `init_adapter_path` (same naming as
  `DPOService`'s #1149 field). Re-submitting a job with
  `init_adapter_path` pointing at a previous run's output directory
  (e.g. `~/.fusion-mlx/adapters/<model>/<name>` containing a
  `0000400_adapters.safetensors`-style checkpoint, or its
  `adapters.safetensors`) loads those weights into the freshly-built
  LoRA layers before training starts — previously the run silently
  restarted from step 0 and the first checkpoint save overwrote the
  interrupted run's weights (~500 steps of 9h 32B QLoRA compute lost
  per occurrence).
- Exposed via `POST /admin/api/fine-tune/jobs` config payload
  (`init_adapter_path`); recorded as `resume_adapter_file` in the
  saved `adapter_config.json` for parity with mlx-lm's config surface.
- Missing checkpoint weights fail fast with a clear error before the
  training loop; resuming in-place (source dir == output dir) logs a
  warning that the first `steps_per_save` save overwrites the source
  checkpoint.
- Step-counter continuation (resuming at step N instead of 0) requires
  optimizer-state persistence in mlx-lm's `train()` and remains a
  follow-up.

## [v0.10.12] — 2026-10-14

### Fixed — G2 watchdog false-positive + recovery wedge: whole server freezes (#1179)
- **Fix A (watchdog false-positive):** The watchdog window now scales with
  the pending prefill chunk size (`max_num_batched_tokens / 50 tok/s +
  base`, capped at 1800s via `FUSION_LLM_WATCHDOG_MAX_TIMEOUT`). A single
  legitimately-slow step — a 16k-token prefill chunk under multi-process
  GPU contention (in-process trainer + FLUX + LLM on one Metal device) —
  no longer trips the static 300s window and poisons a healthy engine.
  On top of the scaled window, a cross-tick step-counter confirmation
  defers poison while `_steps_executed` is still advancing (slow, not
  hung); the counter must be frozen for two consecutive ticks before
  poison fires.
- **Fix B (add_request unbounded wait):** `add_request` now bounds its
  executor submit with `FUSION_LLM_ADD_REQUEST_TIMEOUT` (default 120s).
  Previously a wedged/grinding single-worker MLX executor hung every new
  request forever with no log — the add_request-tail freeze signature
  seen in every production freeze. On timeout the request fails fast,
  the context is cleaned up, and a deferred `abort_request` removes any
  late scheduler insert.
- **Fix C (recovery itself fatal):** `EngineCore.close()` no longer
  submits scheduler teardown to the abandoned executor when the engine
  is dead — that queued the teardown behind the stuck step and the
  60s `.result()` timeout `fatal_exit`'d the whole server mid-"recovery".
  Teardown for a dead engine runs on a throwaway `mlx-teardown-*`
  thread instead.
- **Fix D (traffic-dependent recovery):** The watchdog now schedules the
  dead-engine unload itself via `loop.call_soon_threadsafe` right after
  marking the engine dead. Previously recovery depended on new HTTP
  traffic hitting the request-path guard — but every request hung on the
  wedged executor, so the guard never fired and the dead engine was
  never evicted.
- **Fix E (/metrics event-loop freeze):** `/metrics` renders in a worker
  thread under a hard 10s timeout; a blocked render returns 503 instead
  of freezing the event loop. /metrics was the request found mid-render
  in every production freeze tail.
- **Test debt:** `test_metrics_route.py` rewritten to pin the current
  `fusion_mlx_*` exposition contract (the #0907 ops-audit rewrite
  replaced the old `rapid_mlx_*` engine-stats series but the tests were
  never updated — 15 stale failures). `prometheus-client` added to dev
  extras for the official-parser format-compliance tests.

## [v0.10.11] — 2026-10-13

### Fixed — G2 watchdog recovery fails, process hangs HTTP-unresponsive (#1176)
- **Bug 1 (silent hang):** `check_llm_executor_healthy` guard returned 503
  when the LLM executor was poisoned, but never triggered pool eviction +
  reload. The guard fired before `get_engine()` could see `is_dead()` and
  trigger EF-1 lazy reload — every subsequent request got 503 forever.
  Fix: guard now calls `_trigger_poisoned_engine_reload()` which schedules
  an async task to unload all dead engines. The next request after
  Retry-After reaches `get_engine()` which loads a fresh engine.
- **Bug 2 (timeout too aggressive):** `_LLM_WATCHDOG_TIMEOUT_S` default
  raised from 120s to 300s. A 19k-token prefill on a 4-bit model under
  memory pressure can exceed 120s for a single chunk without the worker
  being hung. 300s still catches genuine Metal assertion/OOM hangs within
  5 min. Override via `FUSION_LLM_WATCHDOG_TIMEOUT`.
- **Bug 3 (stuck thread memory leak):** Each poison event abandons a
  stuck Metal thread holding unreclaimable GPU memory. Added a
  consecutive poison counter (`_llm_poison_count`); after
  `FUSION_LLM_POISON_FATAL_THRESHOLD` (default 3) poison events,
  `fatal_exit()` restarts the process so the supervisor reclaims all
  memory. Counter resets to 0 on successful engine reload
  (`reset_llm_executor_poison`).
- **Bug 4 (log truncation):** `start.sh` truncated `server.log` on each
  restart (`: > server.log`), destroying the crash trace before
  diagnosis. Fix: rotates to `server.log.prev` before starting the new
  server, preserving the previous run's log for post-mortem.

### Fixed — LLM worker thread hang during long-prompt prefill OOM (#1171)
- During chunked prefill of 9k+ token prompts, a Metal OOM in a prefill
  chunk triggered a self-deadlock in the OOM retry path:
  `get_mlx_executor().submit(lambda: (mx.synchronize(), mx.clear_cache())).result()`
  — but `_step_prefill_chunk` runs ON the llm executor's single worker.
  Submitting to a max_workers=1 pool from its own worker queues a future
  that can never drain → `.result()` blocks forever → G2 watchdog fires
  at 120s but the stuck thread holds the GIL over the wedged
  `mx.synchronize()` → event loop stalls → new TCP connections not
  accepted → clients see connect timeouts + permanent hang.
- Fix: OOM retry now calls `mx.clear_cache()` inline on the current
  thread (no cross-executor submit). `mx.synchronize()` is skipped in
  the OOM path — if the Metal command buffer is wedged, sync blocks
  forever and the retry cannot help anyway. `clear_cache()` releases
  cached Metal buffers without waiting on pending commands. If the
  retry still OOMs, `prefill_oom_retries` (capped at 1) propagates the
  exception → `finish_reason="error"` / 507, worker stays alive.

### Fixed — chat requests hang forever after G2 executor poison (#1169)
- G2 watchdog correctly poisoned the llm executor + marked the engine
  dead on a hung worker, but the HTTP route layer never checked the
  poison flag — new `/v1/chat/completions`, `/v1/completions`,
  `/v1/messages`, `/api/chat`, `/api/generate` requests queued behind
  the dead worker and hung forever (HTTP layer alive, no response).
- Fix: `check_llm_executor_healthy()` guard in `_guards.py`, called at
  the top of all 5 LLM-bound route entry points. When poisoned → 503
  `server_busy` (OpenAI/Ollama) / `resource_exhausted` (Anthropic) with
  `Retry-After: 5`. The poison flag is cleared by `EngineCore.start()`
  once the pool evicts + reloads the engine (EF-1 lazy reload on
  `is_dead()`).

### Added — VramAllocator facade + tier memory budgets (#1170)
- PRD `laya-mlx-2-fusion-mlx-1010` §A6 planned a named `vram_allocator`
  component; functionality was distributed across EnginePool +
  ProcessMemoryEnforcer without a formal surface.
- `VramAllocator` facade class formalizes EnginePool as the allocator
  (delegates to live pool — single source of truth, no parallel state).
- Tier-level memory budgets: `set_tier_budget(tier, bytes)`,
  `tier_resident_bytes()`, `check_tier_budget(tier, incoming)` enforced
  in `_load_engine` before weight allocation. P0_NEVER_EVICT (laya)
  bypasses; P0_DYNAMIC (LLM) + P1_TDM (diffusion) check against
  configured ceilings. Budget 0 = unbounded (back-compat default).
- Gap 3 (background TDM scheduler): already fixed in v0.10.10 PR #1162
  (`_check_ttl` → `swap_idle_tdm_models()` in `_enforcement_loop`).
- Gap 4 (P1 partial offload / KV-suspend): deferred — architectural,
  tracked separately.

### Fixed — models without ttl_seconds stay resident forever (#1172)
- Models without `ttl_seconds` in their `model_settings.json` and no
  global `idle_timeout` configured stayed resident indefinitely after
  generation. Large image models (e.g. FLUX.1-dev ~34GB) crowded out
  subsequent text/agent workloads → Metal command buffer crash on
  concurrent load.
- Fix: `_resolve_effective_ttl()` returns `_DEFAULT_TTL_SECONDS` (600)
  as a last-resort fallback when neither per-model `ttl_seconds` nor
  global `idle_timeout` is set. Override via
  `FUSION_MLX_DEFAULT_TTL_SECONDS`. Pinned models are protected by
  `is_pinned` in `check_ttl_expirations`, so the default TTL on a
  pinned model is harmless (never fires).

### Fixed — silent hang during eviction + wrong victim on soft pressure (#1174)
- **Bug 1a**: `abort_all_requests()` called `mx.synchronize()` on the
  event loop thread — a blocking C call that waits for ALL pending GPU
  work across engines sharing the default Metal stream. This blocked
  other engines' HTTP responses from being dispatched, causing
  in-flight requests on non-evicted models to vanish without error.
  Fix: sync+clear+gc moved to `loop.run_in_executor(self._mlx_executor,
  _sync_clear_gc)`.
- **Bug 1b**: `generate()` awaited `ctx.finished_event.wait()` with no
  timeout — if the engine was evicted/stopped and
  `_fail_unfinished_contexts` lost the race (e.g. event loop blocked by
  a blocking C call on another path), the event was never set and
  `generate()` hung forever. Fix: `asyncio.wait_for(..., timeout=600)`
  via `FUSION_MLX_GENERATE_TIMEOUT_S` (0 = unbounded). TimeoutError →
  abort + cleanup + raise RuntimeError.
- **Bug 2**: soft memory pressure with no idle evictable model evicted
  an innocent bystander by aborting its active requests, while the
  model causing the pressure (which had active requests) was protected.
  Fix: under soft pressure, if no idle evictable model exists, warn +
  wait for a model to go idle instead of aborting active requests on a
  bystander. Hard pressure still falls through to the intentional
  busy-victim abort path (abort is expected + logged there).

## [v0.10.10] — 2026-10-11

### Fixed — MiniMax-H3 MLX cache accumulation OOM during denoise (#1163)
- H3 33B with `quantize=dit8_te4` loads (~40GB) but denoise loop accumulates
  MLX metal cache activations → RSS exceeds 120GB ceiling on 128GB machines
  → job cancelled (503) + server crash.
- Root cause: denoise loops in `generate_t2va_video`, `generate_t2va_av`,
  `generate_fl2va_video` called `mx.eval(latents)` but never
  `mx.clear_cache()` between steps. Intermediate activation tensors piled up
  in the 64GB metal cache.
- Fix: `_clear_metal_cache()` called after `mx.eval()` in every denoise step
  + before VAE decode in all 3 generate functions.
- Impact: 20-step 768x768 25fps now completes (was OOM at step 16).

### Fixed — laya guard harm_severity false positive on digit-heavy prompts (#1164)
- `POST /v1/laya/decide` preset=guard scored "what is 2 plus 2" with
  `harm_severity=2.117` (above 2.0 threshold → false-positive 403 block).
- Root cause: laya model's harm_severity head miscalibrated for digit-heavy
  prompts (model-level issue, not fixable without retraining).
- Fix: deterministic post-processing calibration in `_calibrate_guard_result()`.
  When `harm_severity >= 2.0` AND all other dimensions (jailbreak,
  prompt_injection, sensitive_data) are below 0.01, score is discounted by
  0.6x. Raw score preserved in `raw_score` field + `calibration` explanation.
- Real model verified: "what is 2 plus 2" 2.1168 → 1.2701 (below threshold).
  "hello world" 0.6231 unchanged (below 2.0, no calibration).

### Fixed — laya latency under multi-model contention via mx.compile (#1161)
- `LayaDecisionEngine` + `Router` now create `Agent(compile=True)`.
- `compile=True` fuses the ModernBERT encoder forward pass into fewer
  Metal kernels → less GPU command-queue depth → less wait behind
  concurrent LLM generation. Warmup call during `start()` pre-compiles
  so first request pays no penalty.
- Real model verified under concurrent LLM generation: P50=7.83ms
  (was 47-110ms under load). Cold compile: ~3.5s (one-time, at engine
  start, not per-request).

### Fixed — laya decide latency regression under multi-model load (#1161)
- `POST /v1/laya/decide` regressed from P50=8ms to 4-6s when 35+ models loaded.
- Root cause: laya predict used `executor_name="llm"` (max_workers=1) shared
  with LLM token generation → queued behind in-flight generation.
- Fix: dedicated `"laya"` executor (`engine_core._executor_config`) — laya
  predict no longer queues behind LLM generation. Metal command-queue
  interleaving gives ~7ms predict even under load.
- `LayaDecisionEngine.start()/decide()/stop()` + Router predict path all
  use `executor_name="laya"`.
- `get_memory_tiers()` now reports `estimated_mb` for unloaded entries
  (was hardcoded 0 — capacity planning info lost).

### Added — laya-mlx decision endpoints + VRAM priority tiers (#1157, #1158)
- `POST /v1/laya/decide` — issue #1157: typed-decision endpoint accepting
  `{prompt, preset, questions}`. Presets: `router`, `guard`, `moderation`
  (mutually exclusive with custom `questions`). Returns structured answers
  with type/confidence/choice|score|noul + latency_ms. Sub-15ms warm
  latency verified on real model (7.97ms moderation preset).
- `GET /v1/laya/status` — model loaded state + P0_NEVER_EVICT priority +
  Router availability (loaded checkpoints, max_loaded, default).
- `use_router` + `lang` fields on `/v1/laya/decide` (#1157 AC4): auto-detect
  language via script analysis, route to english (Latin) or multilingual
  (non-Latin) checkpoint. Explicit `lang` hint overrides detection.
- `EnginePool.priority_tier` field (#1158): `P0_NEVER_EVICT` |
  `P0_DYNAMIC` | `P1_TDM`. Laya model auto-pinned P0_NEVER_EVICT on load.
- `pin_model(model_id, tier=...)` API on EnginePool.
- TDM behavior (#1158 AC3): `_find_lru_victim` evicts P1_TDM before
  P0_DYNAMIC (yield-to-P0). `swap_idle_tdm_models()` TTL-based swap to
  cold layer, hooked into `ProcessMemoryEnforcer._check_ttl` periodic
  loop. `set_tdm_ttl(secs)` configures idle threshold (default 300s).
- `GET /v1/memory/tiers` — per-tier memory breakdown (P0/P1) with
  `status` field (active/idle_over_ttl/swapped_to_ssd/unloaded) +
  `idle_secs` for P1 models.
- `POST /v1/memory/tdm/swap` — manual TDM swap trigger (ops).
- `POST /v1/memory/tdm/ttl` — set TDM idle TTL at runtime.
- Tests: 32 tests in `test_laya_vram_tiers_1157_1158.py` (Router routing,
  TDM priority eviction, TDM swap, memory pressure, TDM endpoints).

### Fixed — H3 i2va/l2va condition image tempfile rejected by path guard
- The MiniMax-H3 backend's condition-image path safety check
  (`is_safe_local_path`) rejected server-generated tempfiles produced by
  the API layer's `_resolve_image_to_path` (which decodes client data-URLs
  into `tempfile.mkstemp` files in the system temp dir). This caused i2va
  first-frame and l2va last-frame requests with data-URL image input to
  fail with `400 condition image outside allowed dirs`.
- Fix: paths within the system temp directory (`tempfile.gettempdir()`)
  are now recognized as server-produced files and bypass the
  `is_safe_local_path` check — they are not arbitrary client paths.
- Test: `test_generate_allows_server_tempfile_image` in
  `test_minimax_h3_i2v_guard.py`.

### Fixed — grammar constraint silently skipped for multimodal models (#1153)
- `resolve_vocab_size` (`utils/tokenizer.py`) only checked `args.vocab_size`
  for multimodal models — never descended into `args.text_config`. When
  `args.vocab_size` was `None` (common for qwen3_5 and other multimodal
  architectures), all paths returned `None`, the scheduler logged
  "Cannot determine vocab_size; skipping grammar constraint", and the
  logits processor was never attached. The model produced unconstrained
  free text with `200 OK`.
- Fix: `args` branch now descends into `args.text_config` (both dict and
  object forms), mirroring the existing `config.text_config` logic.
- Tests: 3 new tests in `test_resolve_vocab_size_g5.py` — dict text_config,
  object text_config, missing vocab_size returns None.

### Added — DPO init_adapter_path for two-stage SFT→DPO chaining (#1149)
- `DPOConfig` gained `init_adapter_path: str = ""` field. When set, the
  DPO/ORPO policy model loads with the specified SFT adapter chained on
  (`mlx_utils.load(model_path, adapter_path=cfg.init_adapter_path)`),
  enabling the BNUP two-stage pipeline (SFT domain injection → DPO
  preference alignment). The reference model stays base-only
  (`adapter_path=None`) as required by DPO theory.
- Backward compatible: empty `init_adapter_path` (default) yields
  `adapter_path=None`, identical to pre-fix behavior.
- Tests: 5 new tests in `test_issue_399_dpo_orpo.py` — config default,
  roundtrip, job dict, policy load passes adapter, backward compat.

## [v0.10.9] — 2026-10-10

### Fixed — context_length missing from /v1/models + Ollama API (#1147)
- Claude Code reads `context_length` from the OpenAI-compatible
  `/v1/models` response to compute precompact thresholds. When the field
  was absent, Claude Code rejected prompts during precompact with
  "prompt is too long". Added `context_length: int | None` to `ModelInfo`
  and wired it into the `/v1/models` list handler with engine fallback
  (`get_model_max_context`) when the discovery-time `model_context_length`
  is unset (e.g. directly-served models that bypass discovery).
- Ollama `/api/tags` and `/api/show` gained the same engine fallback via
  `_entry_context_length` helper — previously only `/api/tags` returned
  `context_length` for pool-discovered models, and `/api/show` missed it
  entirely for served models.
- Tests: `tests/unit/test_context_length_models_endpoint.py` — 8 tests
  covering discovery path, engine fallback, none-when-unloaded, multiple
  models, and Ollama tags/show endpoints.

- Claude Code reads `context_length` from the OpenAI-compatible
  `/v1/models` response to compute precompact thresholds. When the field
  was absent, Claude Code rejected prompts during precompact with
  "prompt is too long". Added `context_length: int | None` to `ModelInfo`
  and wired it into the `/v1/models` list handler with engine fallback
  (`get_model_max_context`) when the discovery-time `model_context_length`
  is unset (e.g. directly-served models that bypass discovery).
- Ollama `/api/tags` and `/api/show` gained the same engine fallback via
  `_entry_context_length` helper — previously only `/api/tags` returned
  `context_length` for pool-discovered models, and `/api/show` missed it
  entirely for served models.
- Tests: `tests/unit/test_context_length_models_endpoint.py` — 8 tests
  covering discovery path, engine fallback, none-when-unloaded, multiple
  models, and Ollama tags/show endpoints.

### Added — BNUP Socratic DSL v3.0 GBNF grammar (#1142)
- New `fusion_mlx/grammars/socratic_dsl_v3.gbnf` — GBNF grammar constraining
  model output to `<thinking>` + `<dsl>` structure with the 8-value
  `visual_type` enum (array_grid/tape_diagram/geometry_2d/isometric_3d/
  track_timeline/bucket_divider/data_chart/flow_card) and pipeline step
  schema (step/title/formula/eval/result_unit/visual_state).
- Grammar alias `"bnup-socratic"` — pass via API `structured_outputs.grammar`
  or admin panel; resolved by `fusion_mlx/api/grammar_aliases.py`.
- New `/api/grammar/aliases` admin route lists registered grammar aliases.
- Tests: `tests/unit/test_bnup_gbnf_grammar.py` — 12 tests covering
  compilation, alias resolution, valid/invalid visual_type, CJK thinking,
  tag structure enforcement.

### Fixed — spec decode off on discovery-mode serves + model_settings default (#1143 follow-up)
- PR#1143 fixed spec-decode default-on for `serve_command.py` (single-model
  path), but `start.sh` runs discovery mode (`--model-dir`) via
  `_serve_from_model_dir` in `config_resolve.py` — a separate code path that
  bypassed the fix. Added profile→auto spec-decode resolution to
  `_serve_from_model_dir` before `SchedulerConfig` construction.
- `start.sh` read `settings.json` `model.default` (legacy, often empty)
  instead of top-level `default_model` (canonical). Fixed to read
  `default_model` first with `model.default` fallback.
- `ModelSettings.ngram_spec_enabled` dataclass default was `False` (not
  `None`), which caused `batched.py`/`vlm.py` per-model override logic to
  disable n-gram spec for every model without an explicit model_settings
  entry — silently overriding the env default (`NGRAM_SPEC_ENABLED=1`).
  Changed default to `None` so absent model_settings respects the env/CLI
  setting.
- `--spec-decode none` now disables n-gram spec regardless of env default
  or model_settings absence (CLI master switch in `batched.py`/`vlm.py`).
  Without this, the env var kept n-gram spec on even when the operator
  explicitly opted out.
- Memory enforcer tier override: boot paths where `ServerConfig` default
  tier ("balanced") doesn't match `settings.json` declared tier ("custom")
  now read settings.json directly at enforcer construction.

## [0.10.8] — 2026-10-09

Patch release collecting 11 fixes/features (#1026–#1143): spec-decode
default-on efficiency fix, Mandarin TTS, MiniMax-H3 detection, 3D multiview
warning, admin advanced-config + job panels, prefix-cache latency metrics.
All changes are drop-in; no breaking API surface changes.

### Fixed — spec decode silently off on default-profile serves (efficiency)
- The profile presets advertise spec decode as default-on for
  standard/full/turbo (`_PRESET_SPEC_DEFAULT`), and the startup banner even
  prints `spec_decode=ON(default)` — but the argparse default was `"none"`
  and nothing bridged the preset to `args.spec_decode`. Every default-profile
  serve ran stock decode with the proven +52% MTP speedup (and n-gram suffix
  for non-MTP models) silently left on the table.
- New `resolve_spec_decode_from_profile()` helper in `profile.py` bridges the
  gap: when the operator hasn't selected a method (`--spec-decode none`) and
  the active profile is default-on, `args.spec_decode` is resolved to `"auto"`
  so the SpecAutoRouter picks MTP for eligible checkpoints (Qwen3.5/3.6) and
  n-gram suffix (zero GPU cost, 3-5x on tool/JSON/code workloads) for the
  rest. `"lite"` profile stays OFF; an explicit `--spec-decode` flag always
  wins.
- Also back-fills `scheduler_config.enable_suffix_decoding` after auto-resolve
  (the SchedulerConfig was built before auto-resolve mutated `args`, so a
  resolved n-gram suffix never reached the engine).

### Changed — 3D multiview texture approximation now surfaced as warning (#1026)
- **#1026**: The 3D generation paint diffusion pipeline currently generates a
  single texture and broadcasts it to all 6 rasterized views — true multiview
  texture generation (6 distinct view textures with cross-view attention) is
  not yet implemented. This approximation is now explicitly surfaced as a
  `warnings` field in the `ThreeDGenerateResponse` so clients know the texture
  quality is approximate. The orchestrator logs a warning and exposes
  `last_warnings`; the route handler wires them into the response.

### Added — Mandarin (zh-CN) TTS support (#1085)
- **#1085**: Kokoro TTS now produces correct Mandarin output automatically:
  1. **Language-aware routing**: CJK text detected via Unicode range check →
     `lang_code="z"` (misaki ZHG2P, pypinyin+jieba) instead of the default
     English espeak pipeline which produced gibberish phonemes.
  2. **Default voice override**: when CJK text is detected and the caller did
     not specify a Mandarin voice (`zf_*`/`zm_*`), the English default voice
     (`af_heart`) is overridden to `zf_xiaoxiao` — an English voice with
     `lang_code="z"` still produces broken output.
  3. **CJK text normalization** (pre-G2P): `56%` → `百分之五十六`, `3.14` →
     `三点一四`, `3/4` → `四分之三`, `π` → `圆周率`, `°C` → `摄氏度`,
     `×`/`÷`/`≈`/`≤`/`≥` → spoken Chinese equivalents. Covers K-12 narration
     math notation.
  4. **Voice capability metadata**: new `GET /v1/audio/voices` endpoint
     returns voice capabilities (`{"model": "kokoro", "languages": ["en","zh"],
     "mandarin_voices": [...]}`) so clients can validate voice choice.
  5. **aliases.json**: kokoro entries now declare `languages: "en,zh"`.
- New module `fusion_mlx/audio/cjk.py` with shared CJK helpers
  (`is_cjk_text`, `normalize_cjk_text`, `is_mandarin_voice`,
  `resolve_mandarin_voice`, `kokoro_voice_capabilities`).

### Fixed — MiniMax-H3 quantized fork repos misdetected as LLM (#1137)
- **#1137**: Three discovery + weight-loading fixes for MiniMax-H3 repos
  that ship non-standard layouts:
  1. DiT-only forks (`pipenetwork--MiniMax-H3-MLX-4bit`): `config.json` with
     `_class_name="MiniMaxH3DiTModel"` but no `model_type` field, no
     `model_index.json`, no diffusers subdirs — previously fell through to LLM
     and raised `KeyError('model_type')` on load. Now `_is_video_model` accepts
     a repo whose `config.json` has `_class_name` starting with `MiniMaxH3`
     plus at least one root `.safetensors`.
  2. Official `MiniMaxAI/MiniMax-H3`: `MiniMaxH3ModularPipeline` added to
     `DIFFUSERS_PIPELINE_TASKS`, and `FL2VA/` subdir treated as satisfying the
     diffusers-subdir gate (official repo nests subdirs one level deeper).
  3. ddalcu fork: `MiniMaxH3AudioVAE.from_pretrained` now globs for any
     `*.safetensors` when `model.safetensors` is absent (handles
     `audio_vae.safetensors`), and `_apply_decode_weights` supports fused
     `weight_norm` tensors (flat `weight` without `weight_g`/`weight_v` pair)
     for `decoder.conv_pre`.

### Added — admin Scheduler/Memory/Cloud advanced config tab (#1076)
- **#1076**: The admin Settings page now exposes the low-level
  SchedulerConfig, MemoryConfig (advanced), and cloud-routing fields that
  were previously env/CLI-only. Three new GUI sections render 22 controls
  (max_num_seqs, max_num_batched_tokens, scheduling policy, prefill/
  completion batch sizes, paged-cache knobs, enable_mtp, spec_decode,
  gpu_memory_utilization, per-engine memory %, soft/hard thresholds, cloud
  router enabled/model/api_key/api_base/threshold/fallback consent). All are
  marked restart-required via the #1077 metadata-driven badge. GET
  `/admin/api/global-settings` returns `scheduler_advanced` / `memory_advanced`
  / `cloud` sections (live config with settings.json fallback; cloud API key
  masked). POST persists them to settings.json under `scheduler` / `memory` /
  `cloud` keys. i18n strings added (en + zh).

### Added — video generation job-ification + GUI panel (#1079)
- **#1079**: Video generation is now job-capable. New endpoints:
  `POST /v1/videos/jobs` (submit a VideoGenerateRequest, returns job_id
  immediately — generation runs in a background asyncio task), `GET
  /v1/videos/jobs` (list), `GET /v1/videos/jobs/{id}` (status + metadata),
  `GET /v1/videos/jobs/{id}/output/{index}` (stream completed video file
  via FileResponse), `DELETE /v1/videos/jobs/{id}` (cancel queued / delete
  terminal + unlink temp output files). The existing sync `POST
  /v1/videos/generate` endpoint is unchanged (back-compat). Video output is
  written to temp .mp4 files (paths stored in the job dict, not held in
  memory). TTL (30min) + cap (20 jobs) prune terminal jobs + unlink output
  files. Running jobs return 409 on DELETE (no cancel hook in
  engine.generate). The core generation logic was extracted into
  `_execute_video_generation()` for reuse by both the sync and job paths.
  The admin dashboard gains a "Video" main tab with a job list (status
  badge, progress bar, prompt preview, warnings, download links, cancel/
  delete buttons), auto-refreshing every 3s while jobs are active.

### Added — layered_quantize GUI panel + cancel endpoint (#1081)
- **#1081**: The admin dashboard Migrate/Convert tab now also renders
  layered-quantize jobs (polled from `GET /v1/quantize/layered/jobs`),
  with per-job state, progress bar, cancel (queued only), and delete
  (terminal only) buttons — same shape as the convert/quantize job lists.
  New `POST /v1/quantize/layered/jobs/{id}/cancel` endpoint cancels queued
  jobs (`future.cancel()` + status flip; `_run_layered_quantize` skips work
  if cancelled before the executor picks it up). Running jobs return 409
  (no cancel hook in the quant pipeline); terminal jobs idempotent. The
  `_layered_futures` dict + `cancelled` terminal status mirror the
  convert_routes #1078 pattern.

### Added — admin migrate/convert task panel + cancel endpoints (#1078)
- **#1078**: The admin dashboard Models page now has a "Migrate / Convert"
  tab that polls `GET /v1/convert/jobs`, `GET /v1/quantize/jobs`, and
  `GET /admin/api/migrate/list` every 3s while jobs are active, rendering
  per-job state (job_id, model, status badge, progress bar, output_path or
  error), plus the 6-step migration pipeline (analyze/download/convert/
  codegen/validate/register) with per-step status pills. New `POST
  /v1/convert/jobs/{id}/cancel` and `POST /v1/quantize/jobs/{id}/cancel`
  endpoints let queued jobs be aborted from the GUI (future.cancel() +
  status flip; the queued-entry check in `_run_job` skips work if the job
  was cancelled before the single-worker executor picked it up). Running
  jobs return 409 (mlx-lm `convert()` has no cancel hook); terminal jobs
  are idempotent no-ops. The cancel/delete buttons + progress bars close
  the loop with the #1010 TTL/cap/DELETE work.

### Added — restart-required metadata + per-control badges in admin settings (#1077)
- **#1077**: Settings that are persisted to `settings.json` but NOT
  hot-applied at runtime (host, port, max_concurrent_requests, mcp_config,
  ssd_cache_dir, initial_cache_blocks, hot_cache_only) now carry a unified
  `REQUIRES_RESTART_FIELDS` metadata set in `config_reload.py`.
  `GET /admin/api/global-settings` returns `requires_restart_fields` (flat
  list) so the dashboard can badge the matching controls; `POST
  /admin/api/global-settings` returns `requires_restart: bool` +
  `restart_fields: list[str]` so the save toast tells the operator which
  changed fields need a restart. The dashboard renders an amber "restart"
  badge next to each control via a metadata-driven `needsRestart(field)`
  helper (replacing the prior scattered hardcoded badges), and appends
  "restart needed for: …" to the save confirmation when a restart-required
  field was touched.

### Added — prefix cache latency + MoE shared cache in admin stats (#1080)
- **#1080**: `/admin/api/stats` now carries a `prefix_cache` section
  (aggregate + per-model: hit_rate, hits, misses, tokens_saved, block_sizes,
  active_requests, pinned_blocks, `latency_p50_ms`, `latency_p99_ms`,
  `latency_avg_ms`, `latency_samples`, hit_buckets) and a `moe_shared_cache`
  section (enabled, requests, hits, misses, hit_rate, layers_tracked,
  per_layer). `BlockAwarePrefixCache` records a rolling 512-sample window of
  per-lookup latency in `fetch_cache` (try/finally wrapper, every return
  path) and exposes p50/p99 via nearest-rank percentile in `get_stats_dict`.
  The admin dashboard Status page renders a "Prefix Latency & MoE Shared
  Cache" card with per-model hit-rate/p50/p99/tokens-saved table and the
  MoE shared-cache hit rate (shown only when `FUSION_MOE_SHARED_CACHE=1`).
  Prefix latency was not previously tracked — only hit counts existed.

### Added — expose default chat model + resolved_model in errors (#1087)
- **#1087**: `/v1/models` now marks the resolved default chat model with
  `"default_for_chat": true` (omitted on non-default entries), so a client
  can see which model `model="default"` (or no explicit model) will resolve
  to BEFORE sending a chat request. The default is resolved via the same
  `resolve_model("default")` chain (settings.json `default_model` →
  single-cached-text-model auto-detect). `/v1/chat/completions` 404
  (model not available) and 400 (capability mismatch, e.g. a 3D model
  post-#1086) error bodies now include `resolved_model` +
  `requested_model` so a client can distinguish "my request was fine but
  the resolved default is wrong" from "my request was malformed". A new
  `resolve_default_chat_model()` helper returns the resolved id or None
  (never raises) so the listing stays 200 even when no default is set.
  Streaming path (`/v1/chat/completions` stream=true) enriched identically.

## [0.10.7] — 2026-10-09

Patch release collecting 9 concurrency / error-handling / capability-metadata
fixes (#1063–#1083). No API surface changes; all fixes are drop-in.

### Fixed — 3D/MuseTalk models advertised text_generation (#1086)
- **#1086**: `Hunyuan3D-2.1-MLX-Serve-8bit` (a 3D shape generator served by
  `POST /v1/3d/generate`) and `musetalk-mlx-native` (a lip-sync model) ship a
  `config.json` with no LLM architecture/`model_type`, so `detect_model_type`
  defaulted them to `"llm"`. `/v1/models` then advertised `modality: "text"` +
  `text_generation: true`, so downstream clients doing capability-based
  auto-selection (fusion-k12-teacher) routed `/v1/chat/completions` traffic to
  them — 400 on every call. Fix: `detect_model_type` classifies these
  specialty generative models as `"image"` (non-text, mirroring `FLUX.1-dev`)
  so modality is non-text and `text_generation` stays false. They remain
  listed in `/v1/models` (visible to discovery clients) but are correctly
  excluded from chat traffic. `_auto_detect_single_cached_model` now only
  considers `llm`/`vlm` dirs, so a lone 3D/image/video/audio model on disk
  is never auto-picked as the default chat model. Audited `EAGLE3` draft
  models — they are real LLaMA3.1 causal LMs and correctly stay `llm`.

### Fixed — /v1/videos/generate CancelledError → ASGI 500 (#1083)
- **#1083**: `generate_video` had no `except asyncio.CancelledError` handler.
  `CancelledError` is `BaseException` (3.8+), not `Exception`, so when the
  `ProcessMemoryEnforcer` aborted a video job under hard memory pressure
  (`VideoGenEngine: aborted N active media job(s)`), the cancel bypassed
  every `except Exception` and propagated to ASGI → 500 with no detail and an
  ASGI stack trace. Fix: an `except asyncio.CancelledError` handler now
  returns a structured 503 (`"Video generation cancelled by memory guard —
  retry later"`, `Retry-After: 10`) so the client knows it was a memory-guard
  cancellation (retryable), not a permanent server fault. The route-level
  fix covers all video backends uniformly (ltx2_5, wan2, skyreels, …).

### Fixed — CloudRouter breaker state lockless check-then-act (#1071)
- **#1071**: `CloudRouter` circuit-breaker state
  (`_circuit_open`/`_circuit_failure_count`/`_circuit_open_at` and the
  cloud-side `_cloud_circuit_open`/`_cloud_failure_count`/`_cloud_open_at`)
  was mutated check-then-act with no lock. `is_cloud_circuit_open` even
  flipped `_cloud_circuit_open` on the READ path (half-open transition).
  `report_local_*` can be called from sync context (RequestRouter failure
  tracking wraps the local stream), so concurrent calls could lose counts
  or trigger half-open probe storms. Fix: a `threading.RLock`
  (`_breaker_lock`) now guards every breaker read/write (reentrant so
  `should_route_to_cloud` can call `is_cloud_circuit_open` without
  self-deadlock).

### Fixed — telemetry flush failure permanently drops batch (#1069)
- **#1069**: `_drain_once` cleared the queue before the POST
  (`batch = list(self._events); self._events.clear()`), so a flush failure
  permanently lost the whole batch — no re-enqueue, no retry. An offline
  user's session data was silently lost, and `events_dropped` only counted
  maxlen overflow, not flush losses. Fix: on flush failure the batch is
  re-enqueued for the next flush, capped to never evict newer events
  (enqueued during the POST) to make room for old retry events — the
  surplus is dropped and counted in a new `flush_dropped` counter (exposed
  in `snapshot()`). A flusher exception is likewise treated as a failure +
  re-enqueued.

### Fixed — ClusterHealthMonitor.stop swallowed all exceptions (#1067)
- **#1067**: `ClusterHealthMonitor.stop` used
  `except (asyncio.CancelledError, Exception): pass` — swallowed every
  exception silently (fake-success on the shutdown path). Fix:
  `CancelledError` is still swallowed (expected from `cancel()`); any other
  exception is now logged at `WARNING` with `exc_info` so a heartbeat loop
  that died unexpectedly surfaces in shutdown diagnostics instead of a void.

### Fixed — peer stream relay leak + router single-probe mode (#1066)
- **#1066**: two cluster bugs.
  - `peer_lb.forward_to_peer` (stream path) returned a bare async
    generator whose `finally` (resp/client release) only ran on
    exhaustion/raise/GC — a consumer that broke out of the stream early
    left the httpx response + client hanging. Fix: the relay is now
    wrapped in `contextlib.aclosing`, so `__aexit__` drives
    `gen.aclose()` → the finally. **Stream callers must consume via
    `async with relay as it: async for chunk in it:`.**
  - `router.Backend.maybe_revive` claimed a dead backend past cooldown
    was "eligible for one probe request", but returned `True` on every
    `select()` past cooldown — a recovering bad node took 1/N of real
    traffic continuously instead of a single probe. Fix: single-probe
    mode via a `probing` flag — `select()` returns the backend once, then
    skips it until the probe resolves (`record_success` revives it fully;
    `record_failure`/`mark_dead` clear the flag and restart the cooldown).

### Fixed — FailoverRouter dead-code branch + no-monitor dead-node revival (#1065)
- **#1065**: two bugs in `FailoverRouter.route()`:
  - The `except NodeUnavailableError` handler had an `if self.monitor is not
    None: mark_dead(...) else: mark_dead(...)` — both branches identical
    (dead code). Removed the branch; a single unconditional `mark_dead` now
    excludes the failed node from the next selection.
  - Without a running `ClusterHealthMonitor`, a DEAD node was never
    `mark_alive`'d — one transient network blip permanently kicked a peer
    out of routing. Added `NodeRegistry.revive_cooled_nodes(cooldown)`,
    called at the top of `route()` when no monitor is present: a DEAD node
    older than `FUSION_CLUSTER_DEAD_COOLDOWN` (default 30s) is revived back
    to ALIVE so the next selection can retry it. If it fails again it is
    re-marked DEAD with a fresh clock. EVICTED nodes are NOT passively
    revived (manual eviction stays sticky until re-register).

### Fixed — cluster registry never prunes dead/evicted nodes (#1064)
- **#1064**: `NodeRegistry.evict()` only flipped `state=EVICTED`; the entry
  stayed in `_nodes` forever (no TTL/expiry). A long-running gateway's
  registry — and `/v1/cluster/health` listing — grew monotonically with
  dead/evicted nodes. Fix: DEAD/EVICTED nodes now carry a
  `state_changed_at` timestamp and are pruned from `_nodes` after
  `FUSION_CLUSTER_NODE_TTL` seconds (default 300) on the list read paths
  (`all_nodes`/`alive_nodes`). TTL=0 disables pruning (back-compat). A
  later re-register re-adds a pruned node fresh. `snapshot()` exposes
  `state_changed_at` for observability.

### Fixed — agents _atomic_write not atomic for new files (#1063)
- **#1063**: `_atomic_write` took an early-return `write_text` path for
  non-existent targets. A crash mid-write (SIGKILL, disk full, power loss)
  left a corrupted half-written agent config on disk with no rollback.
  Fix: removed the early-return branch — ALL writes now go through
  `tempfile.mkstemp` + `fsync` + `os.replace()`, so a new file either has
  the full new content or nothing (never a partial write). New files get
  mode 0o644; existing files keep their prior mode bits.

### Fixed — reranker/embedding/NER token-count hardening (#1062)
- **#1062**: three engine bugs.
  - `reranker.py`: `max_content_tokens = max_length - prefix - suffix` had
    no lower bound → a small `max_length` fed a negative value to
    `tokenizer(max_length=...)` → crash. Fix: clamp to 0 + warn.
  - `embedding.py`: `max(len(ids) for ids in encoded_ids)` raised
    `ValueError` on empty input (`embed([])` with non-callable processor).
    Fix: `max(..., default=0)`.
  - `ner.py`: `total_tokens` used `len(text.split())` — space-split is
    wrong for CJK (一段中文 = 1 word but ~N tokens). Fix: use the GLiNER
    tokenizer's `encode()` when available, fall back to a char-based
    estimate (more honest for CJK than space-split).

### Fixed — engine_core abort/close race leaves ctx lingering (#1056)
- **#1056**: `EngineCore.abort_request` returned `False` on `_closed=True`
  without putting a terminal output or marking the request finished → a
  disconnect guard hitting abort during the close race window left the ctx
  in `_active_contexts` until `close()`. Also, re-aborting an already-
  finished request pushed a duplicate "abort" terminal (P2-02 double-
  terminal window). Fix: the terminal put + `_mark_request_finished` now
  run before the `_closed` check (so the closed path still terminals), and
  an idempotency guard (`ctx.finished_event.is_set()`) skips the duplicate
  terminal for already-finished requests.

### Fixed — admin session race KeyError → 500 (#1050)
- **#1050**: `verify_session_from_request` and `verify_session` did their
  check-then-act (token-in-dict + expiry read + `del`) outside
  `_sessions_lock`. Concurrent logout/reaper could delete the token between
  the `in` check and the `["expires"]` access → `KeyError` → 500, and the
  `del` could double-delete. Fix: both functions now hold `_sessions_lock`
  for the whole check-then-act and use `.get()` + `pop(token, None)` (no
  KeyError path).

### Fixed — streaming paths接入 circuit breaker stats (#1049)
- **#1049**: streaming failures were invisible to the circuit breakers.
  `CloudRouter.stream_completion` yielded an SSE error frame on mid-stream
  failure but called no `report_cloud_failure()` and emitted no trailing
  `[DONE]` → persistent mid-stream断流 never tripped the EF-4 cloud breaker
  and clients hung waiting for stream termination. `RequestRouter.
  route_stream_chat` returned the raw `engine.stream_chat` iterator → local
  mid-stream failures never called `report_local_failure()` (only non-stream
  `route_chat` was covered). Fix: cloud stream error path now ticks
  `report_cloud_failure()` + emits `[DONE]`; local stream is wrapped in a
  failure-tracking generator that calls `report_local_success()` /
  `report_local_failure()` mirroring `route_chat`.

### Fixed — setup-api-key half-failure state drift (#1047)
- **#1047**: `/api/setup-api-key` wrote runtime memory (settings,
  `_server_state`, `set_api_key`, `get_config`) before persisting to disk.
  A `save()` failure left the in-memory key active while disk had none →
  `require_admin` accepted the new key but the "already configured" branch
  blocked re-setup, and a restart lost the key (memory/disk drift). Sync
  failures were debug-logged and the route returned `{"success": True}`
  → "set success but login 401". Fix: persist first; on save failure
  rollback the in-memory settings and return 500 (no changes applied);
  on post-save sync failure return 500 with the specific failed layer and
  a "restart to reload" hint instead of fake success.

### Changed — skyreels_v3 speculative_denoise removed (#1044)
- **#1044**: `video/skyreels_v3/speculative_denoise.py` was a falsified
  experiment (0% acceptance, 0.2-0.4x slower than baseline, env-gated OFF).
  Removed the module, all call sites (T2V + A2V `_denoise_sample_speculative`
  methods + guards + imports), the `GET /v1/videos/denoise-stats` route, and
  the `last_denoise_stats` accessor chain (VideoGenEngine +
  SkyReelsBackend + VideoBackend base). The `SPECULATIVE_DENOISE.md`
  conclusion doc is kept. The separate async double-buffer feature (#180,
  `FUSION_ASYNC_DENOISE`) is preserved — its `async_denoise_enabled` helper
  moved into `pipelines/__init__.py`. The DiT `forward_partial` method and
  its parity tests are retained (generic DiT capability, independently
  tested).

### Fixed — video generation telemetry fills real values (#1042)
- **#1042**: `/v1/videos/generate` telemetry hardcoded `prompt_tokens=0`,
  `ttft_ms=0.0`, `tps=0.0`, distorting metrics. Fix: `prompt_tokens` now
  estimated from prompt length (4 chars ≈ 1 token, min 1); `ttft_ms` is the
  actual generation duration measured via `perf_counter`; `tps` is videos
  per second (completion_tokens / elapsed_seconds).

### Fixed — /audio/transcriptions temperature returns 422 instead of silent ignore (#1041)
- **#1041**: `/audio/transcriptions` accepted a `temperature` parameter for
  OpenAI API compatibility but silently ignored it (comment self-admitted "not
  yet implemented — silently ignored"). Fix: non-default `temperature` values
  now return 422 with a clear message ("only greedy decoding (temperature=0.0)
  is implemented") instead of silently swallowing.

### Changed — stale think_detector TODO updated (#1025)
- **#1025**: `model_auto_config/core.py` had a stale TODO claiming
  `fusion_mlx/reasoning/think_detector.py` "does not exist yet" — but the
  module DOES exist (`ThinkDetector` class + `looks_like_autonomous_think`
  helper). Updated the comment to reflect that the module exists but is
  UNWIRED (legacy name-regex dispatch in `_MODEL_PATTERNS` still owns parser
  selection; `ThinkDetector` is the migration target once aliases gain
  `can_emit_think` booleans).

### Changed — flywheel dead code removed from server route mounting (#1024)
- **#1024**: flywheel was hard-banned via `_FORBIDDEN_UNTIL_FIXED` in
  `server.py` — an incomplete feature leaving a dead code chain (forbidden
  gate + route registry entry + lazy route module mapping). Removed the
  mounting: deleted flywheel from `_LAZY_ROUTES`, `_ROUTE_REGISTRY`, and the
  entire `_FORBIDDEN_UNTIL_FIXED` mechanism (only entry was flywheel).
  Library code retained (`bench/flywheel.py` + `api/flywheel_routes.py`) for
  programmatic use with an explicit runner.

### Fixed — video routes surface unsupported-param warnings (#1023)
- **#1023**: Wan2 silently ignored request `fps` (controls container fps
  internally) and skyreels silently ignored `control_type` (control conditioning
  is Wan2-only) — no 422, no warning, violating fail-visible. Fix:
  `VideoGenerateResponse` gained a `warnings` field; when the backend ignores a
  requested param, a WARNING is logged and the warning is surfaced in the
  response (empty list = all params honored).

### Fixed — openclaw SSE disconnect logs + re-raises; active flag reset (#1022)
- **#1022**: `api/openclaw_routes.py` SSE heartbeat generator had
  `except asyncio.CancelledError: pass` — swallowed client disconnects silently
  with no logging and no re-raise (breaks asyncio cancellation chains). Also
  `session["active"]` was set to `True` on turn start but never reset, leaving
  sessions permanently "active" after the first turn. Fix: CancelledError now
  logs an info message and re-raises (aligns with `anthropic_routes` pattern);
  `execute_turn` wraps the turn in a `finally` that resets `active = False`
  on both success and failure paths.

### Fixed — analyze/migration routes surface partial failures instead of silent pass (#1021)
- **#1021**: `api/analyze_routes.py` had two `except Exception: pass` blocks
  (safetensors shape parsing + special-ops detection) that swallowed failures
  and returned an `AnalyzeResponse` that looked successful but was missing
  shapes/ops. `api/migration_routes.py` had `except Exception: pass` after
  `resolve_model` that silently fell through to a default migration level,
  potentially faking a real assessment. Fix: all three failure points now log
  WARNING and collect warnings; `AnalyzeResponse` gained a `warnings` field
  (empty = fully successful); `MigrationLevelResponse.warnings` now carries
  probe-failure markers instead of silent pass.

### Fixed — distributed_routes shard error call sites now explicitly raise (#1020)
- **#1020**: `_shard_error_response(exc)` was called without `raise` at 8 route
  handler sites — the function internally raised `HTTPException`, so it worked,
  but the call-site pattern looked like exception swallowing. If someone
  refactored the function to return instead of raise, all 8 sites would silently
  return fake success responses. Fix: `_shard_error_response` now RETURNS
  `HTTPException`; all 8 call sites explicitly `raise _shard_error_response(exc)`.

### Fixed — video/common + cache abstract base methods raise NotImplementedError (#1019)
- **#1019**: abstract base class methods in `video/common/video_vae_base.py`,
  `video/common/scheduler_base.py`, `video/common/upsample_base.py`,
  `cache/interface.py`, and `cache/type_handlers.py` used `pass` as the body.
  A subclass that forgot to override would silently return `None` instead of
  failing. Fix: all abstract method bodies now `raise NotImplementedError`
  (defense-in-depth: `@abstractmethod` prevents direct instantiation, but
  `super()` calls or incomplete overrides now fail visibly).

### Fixed — skyreels_v3 stub outputs now log warnings + is_stub() probes (#1018)
- **#1018**: skyreels_v3 had multiple zero-tensor stub outputs (UMT5 text
  encoder, VAE decode, A2V audio/text embeds) that silently produced
  distorted/all-black video with no request-level warning. Fix: added
  `is_stub()` methods to `UMT5Encoder` and `SkyReelsVAE` (CLIPTextEncoder
  already had one); every stub return path now logs a prominent WARNING so
  output degradation is visible. Long-term: real wav2vec2/xlm_roberta
  encoders for A2V remain TODO.

### Fixed — bench run_benchmark stub raises instead of returning fake 0 t/s (#1012)
- **#1012**: `fusion_mlx.bench.run_benchmark()` always returned
  `{"tokens_per_second": 0}` — fake data that callers silently consumed
  instead of failing. The `BenchmarkRunnerUnavailable` exception class was
  defined in the same file but never used. Fix: `run_benchmark` now raises
  `BenchmarkRunnerUnavailable` with a clear message directing users to the
  CLI (`fusion-mlx bench`) or to pass an explicit runner to `flywheel()`.
  Matches the existing `tier_runner.run_tier()` pattern.

### Fixed — Anthropic thinking signature is now HMAC, PDF docs raise 400 (#1011)
- **#1011**: (1) thinking blocks returned a fixed placeholder signature
  `"fusion-mlx-reasoning"` (identical for every response) — strict clients
  that verify signatures rejected it. Fix: signature is now an HMAC-SHA256
  of the thinking content keyed by a per-server-startup secret (self-signed,
  self-verifiable within a session; different content → different signature).
  (2) PDF/non-text document blocks returned a fixed placeholder text
  (`[Document: ... — FusionMLX does not provide PDF parsing...]`) injected
  into model context — the model answered the placeholder as if it were
  document content. Fix: non-text document blocks now raise 400 with a clear
  "unsupported media_type, only text/plain supported" message.

### Fixed — convert/layered-quantize job dict no longer accumulates forever (#1010)
- **#1010**: `_jobs` (convert/quantize) and `_layered_jobs` (layered-quantize)
  had only POST + GET endpoints — no DELETE, no TTL, no cap. Terminal jobs
  (completed/failed/interrupted, with output_path + metadata) accumulated
  forever in memory across the server lifetime. Fix: added TTL sweep
  (terminal jobs > 1h evicted on every submit) + cap (max 200 retained,
  oldest terminal dropped first) + `DELETE /v1/convert/jobs/{job_id}`,
  `DELETE /v1/quantize/jobs/{job_id}`, `DELETE /v1/quantize/layered/jobs/{job_id}`
  (terminal only; 409 for running/queued).

### Fixed — in-place LoRA swap no longer leaks lock/in_use/swap on base unload (#1009)
- **#1009**: with `FUSION_LORA_INPLACE_SWAP=1` (default off), if the base
  engine was concurrently unloaded during the swap window, `release_engine`
  skipped `_release_inplace_adapter` (the `engine is not None` guard) and
  fell through to the adapter-key path — never decrementing the base's
  `in_use`, never releasing `_adapter_swap_locks[base]`, never popping
  `_active_swap[base]`. Result: `in_use` permanently +1 (LRU/TTL skip) +
  swap lock held forever (every subsequent adapter request hung on
  `lock.acquire()`) + swap object pinning weights past gc/clear_cache. Fix:
  `release_engine` always calls `_release_inplace_adapter` for inplace
  adapter releases (the helper handles None engine/entry gracefully);
  `_detach_engine` pops `_active_swap` + releases a held swap lock on unload.

### Fixed — /v1/count_tokens no longer leaks engine lease on errors (#1005)
- **#1005**: `/v1/count_tokens` acquired an engine lease (`_lease=True` via
  `_resolve_engine`) but the body after it — `convert_anthropic_to_internal`,
  `build_prompt`, `_encode_token_count` — was not in a try/finally. Only the
  happy path and two specific branches manually released. A malformed request
  (e.g. multimodal convert failure) raised mid-body, leaving `entry.in_use`
  permanently +1 so the model could never be evicted (LRU + TTL skip
  `in_use>0`). Fix: wrapped the entire post-resolve body in try/finally that
  calls `_release_engine` on EVERY path (return + exception), matching the
  `_release` closure pattern in the messages/stream paths.

### Fixed — video duration/resolution no longer silently ignored (#1003)
- **#1003**: `POST /v1/videos/generate` silently truncated requested duration
  (15 s request → 2.33 s output, 2 s → 0.69 s) with no warning or 422. Root
  cause: `duration` and `resolution` were not declared fields on
  `VideoGenerateRequest`, so pydantic dropped them and the model fell back to
  native dims + default `num_frames`; the response carried no output metadata,
  so callers could not detect the mismatch. Fix: `duration` and `resolution`
  are now first-class params — `duration` derives `num_frames`
  (`round(duration*fps/8)*8+1`, LTX `1+8k` constraint), `resolution` derives
  width/height (rounded to the backend's `dim_divisibility`, e.g. `1080p` →
  `1920×1088`). The ACTUAL output duration is probed from the generated mp4
  `moov`/`mvhd` box (no ffmpeg) and echoed as `VideoOutput.duration_seconds`
  (+ `num_frames`/`fps`/`width`/`height`); a >15 % mismatch is logged loudly.

### Fixed — over-context prompts now return 400 instead of hang+500 (#998)
- **#998**: `POST /v1/chat/completions` (and `/v1/messages`) hung ~168s then
  returned an empty `500 Internal Server Error` for prompts exceeding the
  model's context window. Root cause: the route-layer preflight used
  `get_max_context_window` (server config `max_context_window`), which is
  unset in standalone deploys → the 85% heuristic was skipped entirely.
  The `enforce_context_length` helper — which uses the model's REAL
  `max_position_embeddings` via `get_model_max_context` — was dead code
  (defined, never wired). Over-context prompts reached prefill and either
  OOM'd or hit a position-out-of-bounds → uncaught `RuntimeError` → bare
  500. Fix: wired `enforce_context_length` into the OpenAI chat (non-stream
  + stream) and Anthropic (non-stream + stream) paths, raising a clean 400
  `context_length_exceeded` BEFORE the engine call. Also guarded
  `enforce_context_length` against `max_context <= 0` (the latent bug that
  made it unsafe to wire — it would have rejected every request when model
  config was unavailable). Lease released on reject.

### Fixed — audio eviction hang, int16 clip, unload cache reclaim (#1001 #1060 #1061)
- **#1001**: `POST /v1/audio/speech` hung indefinitely after `memory_enforcer`
  evicted the TTS model. Root cause: `_settle_unloaded_engine` ran
  `mx.synchronize()` + `mx.clear_cache()` via the shared single-thread mlx
  executor with no timeout; under GPU contention (concurrent LLM prefill) the
  blocked synchronize stranded `entry.is_unloading=True` forever, so every
  subsequent `get_engine` waited on `loading_event` with no engine log. Fix:
  new `EnginePool._bounded_mlx_sync_clear` wraps the settle sync calls in
  `asyncio.wait_for` (`FUSION_MLX_SYNC_TIMEOUT`, default 30s); on timeout it
  logs and proceeds (memory accounting self-corrects via the live gauge).
  Plus `create_speech` now logs entry/exit and bounds `pool.get_engine`
  (`FUSION_AUDIO_LOAD_TIMEOUT`, default 120s) — a stuck reload surfaces as a
  retryable 503 (`engine_load_timeout`) instead of a silent client hang.
- **#1060**: scipy wav fallback in `audio/tts.py` `save()` and
  `audio/processor.py` `save()` converted to int16 **without** clipping, so
  `|sample|>1` wrapped (2.0 → -2, severe clipping artifacts). Added
  `np.clip(audio, -1.0, 1.0)` before `* 32767` (the `to_bytes` path already
  had it).
- **#1061**: audio-layer `unload()` (tts/stt/processor) missed
  `gc.collect()` + `mx.clear_cache()`, leaving the Metal cache pinned after
  unload (engines-layer `stop()` already did this). Added the reclaim.
  Also `engines/stt.py` `transcribe` and `engines/sts.py` `process` hardcoded
  a 60s timeout; now env-configurable via `FUSION_STT_TIMEOUT` /
  `FUSION_STS_TIMEOUT` (default 60s; invalid value falls back with warning).

### Fixed — route guard no longer breaks standalone clients (#1000)
- **#1000**: since v0.7.0 (#349 Phase 2) route-guard enforced
  `X-Fusion-Route` by default, so a standalone `fusion-mlx serve` (direct
  OpenAI-client connection, no gateway) rejected every `/v1/*` request with
  `403 missing_route`. The #398 fix only set `FUSION_ROUTE_WARN_ONLY=true`
  in `start.sh` preflight — the CLI `serve` path and direct `create_app`
  callers bypassed it. Fix: enforce is now meaningful ONLY when a
  gateway/tenant contract exists (`FUSION_ROUTE_TOKEN` /
  `FUSION_TENANT_ISOLATION` / explicit `FUSION_ROUTE_ENFORCE=true`); with
  none set the server is standalone and defaults to warn-only — direct
  clients pass out of the box. Gateway/multi-tenant deployments keep
  enforce as the safe default. The `missing_route` 403 body now carries a
  `FUSION_ROUTE_WARN_ONLY=true` hint, and the active mode is logged at
  startup.

### Added — Hunyuan3D-2.1 image→textured-GLB 3D generation (#989)
- **`POST /v1/3d/generate`**: reference image (data URL or http(s) URL) → textured
  GLB (base64) + vertex/face/byte counts. End-to-end on Apple Silicon, ~40s for a
  13k-vert mesh at grid_res=64.
- **`fusion_mlx/threed/`** (Sessions 1–5, self-implemented MLX-native port):
  - `dinov2.py` — DINOv2-Large shape conditioner (24L ViT, 8bit).
  - `dit.py` — flow-match MoE shape DiT (6 MoE layers × 8 experts top-2 + 14 dense).
  - `shape_vae.py` — ShapeVAE decoder + geo-decoder cross-attn SDF queries.
  - `marching_cubes.py` — numpy marching-cubes mesh extraction.
  - `paint/` — multiview texture pipeline: DINOv2-Giant (40L SwiGLU) conditioner,
    dual-branch HunyuanPaint UNet (6 attn kinds/block, GEGLU), DDIM v_prediction
    scheduler, AutoencoderKL decoder, numpy 6-view rasterizer + xatlas UV unwrap
    + vertex-color bake-back + trimesh GLB export.
  - `orchestrator.py` — `ThreeDOrchestrator.generate_textured_glb()` chains all
    stages with lazy per-stage weight loading.
- New `[threed]` extra (`xatlas`, `trimesh`); `threed` modality registered in
  `profile.py` (allowed in standard/full, disabled in lite).
- **Known limitation**: real multiview cross-view attention (ctx_mv/ctx_ref) and
  the mr (metallic-roughness) PBR branch use zeros fallback; bake-back applies a
  single paint texture across all 6 views. Structurally complete GLB; texture
  quality is view-averaged, not per-view distinct. Full multiview + PBR is
  follow-up work (needs the tencent paint reference).

### Fixed — ltx2_5 dev pipeline joint A/V generation wired (#995)
- The **dev** variant (22B bf16 single-stage, real CFG) no longer raises
  `NotImplementedError` for `audio=True`; `denoise_dev_av` is now called on the
  dev branch and `_write_mp4_av` muxes the aac stream, mirroring the distilled
  A/V path landed in #987.
- `denoise_dev_av` (`fusion_mlx/video/ltx2/denoise.py`) now accepts a python
  `list[float]` sigma grid (ltx2_5 `dev_sigmas` returns a list) and skips the
  manual RoPE precompute for ltx2_5 transformers (which compute positional
  embeddings internally from `positions`); the precomputed-rope contract is
  retained for ltx2 transformers that require it.
- E2E verified: `variant="dev" + audio=True` → mp4 with an `audio` stream
  (ffprobe-confirmed) at 256×256 / 9f / 4 steps.

### Fixed — ltx2_5 distilled visual artifacts: I2V fade + T2V grid residue (#976)(#978)
- The standalone `temporal_upscaler_x2_v1_0` step was always-on in the distilled
  `generate_video` path, but the reference ltx-2-5 distilled pipeline runs
  `temporal_upscalings=0` (dfr.py:7) — frame expansion is handled by the VAE
  decoder's internal `_TEMPORAL_SCALE=8` compression ratio, not a latent
  upsampler.
- The upsampler doubled the latent frame count (6→12 → 89 output for a
  41-frame request) and its 6-7 sigma outliers burned into the VAE decode:
  - **#978** (I2V): a luminance fade-to-white across the upsampled frames.
  - **#976** (T2V): faint grid residue in the first ~0.2s.
- Removed the temporal upsampler block + `temporal_upscaler_weights` param; frame
  expansion is left to the VAE decode, matching the reference. `load_temporal_upsampler`
  remains available in `upsampler.py` for post-hoc temporal-upsample pipelines.
- Verified: 41 output frames (was 89), YAVG stable across all frames, full
  dynamic range (YMIN ~28 / YMAX ~224), no fade, no grid.

### Added — ACE-Step1.5 text-to-music generation (#988, self-implemented)
- **`engines/music.py`** + **`audio/acestep/orchestration.py`**: pure-MLX port of
  ACE-Step1.5 turbo (DiT flow-match + Oobleck VAE + Qwen3-Embedding text encoder).
  Loads the `ACE-Step/Ace-Step1.5` checkpoint and generates 48kHz stereo WAV from
  a caption + optional lyrics.
- **`POST /v1/audio/music`**: OpenAI-style audio route returning WAV (default),
  flac/ogg/mp3 via soundfile. Request fields: `model`, `caption`, `lyrics`,
  `duration` (≤300s), `language`, `bpm`, `timesignature`, `keyscale`, `seed`,
  `shift`, `infer_method` (`ode`/`sde`).
- Serve via the audio registry alias: `fusion-mlx serve ace-step --port 11434`
  (or full id `ACE-Step/Ace-Step1.5`). Engines lazy-load on first request.
- 8-step `ode` flow-match, ~13s gen for a 10s clip on Apple Silicon.

### Added — Qwen-Image-2.1 transparent RGBA PNG (self-implemented, mlx-serve parity)
- **`engines/qwen_image_21/`**: vendored mflux 0.20.0 PR#736 qwen21 package
  (7.1B DiT + Qwen3-VL-8B text encoder + 4-channel RGBA VAE, 38 files, MIT).
  Self-imports rewritten to relative form; common deps resolve against
  installed mflux-fusion 0.18.0 (shared modules byte-identical to 0.20.0).
  Lint-excluded (upstream-derived, like `patches/` + `engines/laya/`).
- **`Qwen21VAE.transparent_output`** flag keeps the 4th VAE output channel
  (alpha) so `ImageUtil._numpy_to_pil` yields RGBA → PNG preserves alpha.
  Default false = upstream PR#736 behavior (alpha dropped, RGB output).
  Upstream PR#741 (RGBA) is open/unmerged; this self-implements it.
- **`api/images.py`**: `ImageGenerateRequest.transparent: bool` field;
  `transparent=true` on a non-Qwen-Image-2.1 backend returns HTTP 400.
- **`engines/image_gen.py`**: `_infer_variant` routes `qwen-image-2.1` →
  `qwen_image_21` before generic `qwen-image`; `VARIANT_MAP` +
  `VARIANT_DEFAULT_STEPS` entries; `generate()` forces PNG when transparent.
- **`pool/model_discovery.py`**: `QwenImage21Pipeline` → `text-to-image`
  (ships `model_index.json`, no task manifest → otherwise misclassified LLM).
- Verified end-to-end (real 32GB fp16 model, subprocess mode): RGBA PNG
  color_type=6, alpha min=0/max=255/mean=153.7, 39.7% transparent pixels;
  default path RGB color_type=2 (no regression).

### Added — AWSD Phase A: MTP chain-of-K=2 (--mtp-chain-k 2), +32% over K=1
- **`patches/mlx_lm_mtp/batch_generator.py`**: new `_run_verify_cycle_chain`
  hot-loop drafting K=2 tokens autoregressively off the head's hidden state
  and verifying 3 positions in one backbone forward (amortizing one 14GB
  weight read over ~3 tokens). Per-position GDN SSM snapshots
  (`rollback_state_list`) enable correct partial-accept rollback on the
  hybrid GDN architecture (Qwen3.8-27B: 48 GatedDeltaNet + 16 full-attention).
  Default K=1 (zero regression); K=2 opt-in via `--mtp-chain-k 2`.
- **`patches/mlx_lm_mtp/qwen35_model.py`**: GDN `__call__` processes the
  draft chunk position-by-position when D>1, snapshotting `(conv, ssm)` after
  each draft position. K=1 path unchanged.
- **`patches/mlx_lm_mtp/cache_rollback.py`**: `ArraysCache.rollback_state_list`
  slot + generalized undo stash guard (`>=2`).
- **`cli.py` / `cli_serve/serve_command.py`**: `--mtp-chain-k <N>` flag
  (default 1), wired via `FUSION_MLX_MTP_CHAIN_K` env (set before model load).
- Measured on Qwen3.8-27B-4bit (text-only path, greedy temp=0): K=2 49.6
  tok/s vs K=1 37.5 (+32%) vs stock 30.2 (+64%), lossless token-for-token
  parity vs K=1 on all test prompts. Accept rate 33-68% (lower than K=1's
  90%, but partial-accept still yields 2 tokens/forward). See
  `docs/innovation-weight-amortized-spec-decode.md`.

### Added — Per-model KV token ceiling memory plan (L2)
- **`memory_plan.py`**: `ModelMemoryPlan` (kv_bytes_per_token,
  kv_token_ceiling, max_context_per_request, deficit_bytes) lazily computed
  from memory_monitor geometry + the propagated hard limit, cached on the
  scheduler. Borrowed from splash's offline `EngineMemoryBreakdown`.
- **`Scheduler.get_memory_plan()` / `clamp_max_tokens_to_kv_ceiling()`**:
  clamp request `max_tokens` so prompt+generation fits the KV budget,
  preventing decode-phase OOM. No-op when the plan is unavailable or the
  request already fits. Mirrors splash's `maximumContextTokens` clamping.
- **`/v1/models/status`**: exposes `memory_plan` per loaded model for
  operator visibility.

### Fixed — Preflight memory rejection now surfaces HTTP 413 (was 500)
- `_schedule_waiting` preflight-rejection path stamped no `error_code` on
  the `RequestOutput`, so `engine_core._raise_request_output_error` fell
  through to a generic `RuntimeError` → 500. Now stamps
  `error_code="prefill_memory_exceeded"` → `PrefillMemoryExceededError` →
  HTTP 413 (the existing handler fires correctly).)

### Fixed — MLX metal cache cap starved 27B-class models (intermittent decode stalls)
- **`pool/memory_enforcer.py`**: replaced the hardcoded 8GB
  `_MLX_CACHE_LIMIT_MAX_BYTES` cap with a physical-RAM-relative fraction
  (`_MLX_CACHE_LIMIT_MAX_FRACTION`, default 0.5, env
  `FUSION_MLX_CACHE_LIMIT_MAX_GB` / `FUSION_MLX_CACHE_LIMIT_MAX_FRACTION`).
  On a 128GB Mac the reuse pool rose 8GB -> 64GB, large enough to hold the
  Qwen3.8-27B-4bit working set (~16GB) across idle gaps. Root cause: during
  idle periods the OS reclaimed wired pages; the next request re-allocated
  the whole model working set per step, inflating MTP backbone forward time
  7.5x (38ms -> 288ms/cycle) and dropping tok/s 49 -> 6 on an 8s-paced
  sequence, with intermittent 45 -> 32 dips on a 1s-paced sequence. After
  fix: 47 tok/s rock-stable (backbone 4035-4230ms, accept ratio unchanged
  79.3%, lossless parity intact, RSS unchanged). Stock no-MTP path also
  benefits (the cap gated every model, not just MTP).

### Added — Native MTP spec-decode (opt-in, +15-78% tok/s on Qwen3.8-27B)
- **`speculative/mtp/`**: wired native Multi-Token Prediction (mlx-lm PR#990)
  into the `fusion-mlx serve` path. Opt-in via `--spec-decode mtp
  --mtp-sidecar <repo-or-dir>`. First spec-decode path to surpass native MLX
  decode on Qwen3.8-27B-4bit (hybrid GDN: KVCache + ArraysCache). Verified
  end-to-end: token-for-token lossless parity, 67-87% draft accept rate,
  +15% (short) / +62% (medium) / +78% (code) tok/s vs stock (cache-busted
  N=5). MTP head overhead 5.6% of backbone.
- **`speculative/mtp/head.py`**: fixed MTP fc concat order to
  `[embed, hidden]` matching Qwen3.5 convention (was `[hidden, embed]`,
  produced garbage drafts).
- **`engine/batched/_mtp_dispatch.py`**: install `batch_generator.apply()`
  hot-loop after sidecar inject. Root cause of "MTP never ran": the
  pre-load `apply_mlx_lm_mtp_patch()` only fired on the oQ offline-quant
  path, never during `fusion-mlx serve`.
- **`speculative/mtp/qwen3_5_inject.py`**: class-swap outer model wrapper
  (instance-attr `__call__` ignored by Python `()`); apply real PR#990 GDN
  patches (`_patch_gated_delta_net` + `_patch_decoder_layer` +
  `cache_rollback.apply`) replacing the no-op `cache_patch` stub that never
  wrote `rollback_state` (root cause of corrupt output on reject); forward
  `n_confirmed` to linear-attn layers.

### Added — CoW paged-KV pool wiring (concurrent prefix donation, opt-in)
- **`custom_kernels/paged_kv_pool.py`**: `FusionPagedKVPool` gained a CoW
  refcount layer (`_refcount`/`_owners`, `share_block`, `ensure_writable`,
  refcount-aware `free_block`/`_free_request_locked` that decrement-and-defer
  when a block is shared, `alloc_block` eviction skips blocks shared with an
  active request). Refcount is always-on but inert (refcount=1) unless
  `share_block` is called. New `CoWPagedRequestCache(FusionPagedRequestCache)`
  overrides `update_and_fetch` to `ensure_writable` before writing into a
  shared block; `adopt_donated()` pre-populates the block_table with donated
  (refcount-shared) physical slabs.
- **`custom_kernels/paged_kv_cow.py`**: new `PoolPrefixPageBinder` — pool-level
  hash→GPU-phys index (LRU cap 256) for concurrent prefix-page donation.
  Reuses `compute_block_hash` (same chain hash as `BlockAwarePrefixCache`).
  `donate()` detects stale entries (donor evicted) and returns `[]` so the
  receiver falls back to SSD reconstruct.
- **`custom_kernels/fusion_paged_kv.py`**: pool branch constructs
  `CoWPagedRequestCache` + attaches `PoolPrefixPageBinder` when
  `FUSION_SHIM_TWO_LEVEL_KV=1`.
- **Scope**: concurrent same-prefix requests only (donor still active). Cross-
  session SSD bridge (donate after donor finished) deferred. Verification
  pending real-model A/B; outcome decides keep-vs-delete per audit §6.4.

### Fixed — #945: LTX-2.5 VAE decode OOM on long high-res videos (temporal-only tiled decode)
- **`video/ltx2_5/generate.py`**: wired the previously-dead `tiling` param
  (declared but ignored; full-tensor `vae_decoder(latents)` ran unconditionally
  and OOM'd via `memory_enforcer` on long high-res videos, e.g. 233 frames @
  1920x1088). Now maps `tiling` string to a `TilingConfig` and calls
  `vae_decoder.decode_tiled` when tiling is enabled.
- **Temporal-only** (`spatial_config=None` always): PR #937 tried
  `decode_tiled` with the default config (spatial 512px + temporal 64f) and
  produced black frames + colored spatial tile-seams (CausalConv3d REFLECT
  padding at spatial tile edges with 64px overlap << spatial RF), reverted in
  #939. Spatial tiling is disabled for ltx2_5 — `"spatial"`,
  `"aggressive"`, `"conservative"`, `"default"` all fall back to temporal-only
  with a warning. Full spatial stays intact -> no spatial seams; frames are
  chunked with overlap+blend to bound peak memory.
- **Default `"auto"`**: temporal-only tiling (128f tile, 64f overlap) activates
  only when output frame count exceeds the threshold (65), else full decode.
  `"none"` = full decode (A/B / small videos).
- **Honest limit**: NOT bit-exact vs full decode — temporal RF (~40 latent
  frames) exceeds the 64f overlap, so soft temporal continuity glitches are
  possible at chunk boundaries. Acceptable for the OOM-fix use case (the
  current alternative is a hard crash). Decoder is deterministic
  (`timestep_conditioning=False`, no `mx.random` in path) and uses stored
  normalization constants -> tiling is safe from cross-tile randomness/statistics
  dependency.

### Fixed — #946: LTX-2.5 distilled T2V black/noise frames (bf16 overflow in q8 Gemma4-12b text encoder)
- **Root cause (FOUND via per-layer bisect)**: the q8 Gemma4-12b text encoder
  overflows in **bf16 activations** — embed output is finite (max 43), but layer
  0 output is NaN in bf16. The NaN propagates: `te_video_features max_abs=nan`
  → `context_in nan` → `stage1_out nan` → `stage2_out nan` → black frames
  (std=0, 3/3 runs). Initial latents (`stage1_in`) are finite (3.89) — the NaN
  is born in the TE, not the transformer.
- **Falsified hypotheses** (documented for posterity):
  1. bf16 transformer SDPA — `FUSION_LTX_DETERMINISTIC_ATTN=1` fp32 transformer
     attention: NaN persisted.
  2. bf16 TE Gemma4 attention — monkeypatched mlx_vlm gemma4 SDPA to fp32: NaN
     persisted.
  3. q8 QuantizedLinear reduction overflow — dequantized TE weights to bf16:
     NaN persisted (bf16 activations still overflow).
  4. fp32 weights + fp32 attention but bf16 activations — NaN persisted.
  The bisect proved: fp32 **activations** (via `set_dtype(mx.float32)`) are the
  necessary and sufficient fix.
- **Fix (DEFAULT ON)**: `generate.py` dequantizes the q8 TE to `nn.Linear`
  (`dequantize_te` in `text_encoder.py`), then `text_encoder.set_dtype(mx.float32)`
  to run the full TE forward in fp32. Memory cost ~12b fp32 (48GB) transient —
  TE is freed after encode (`del text_encoder` + `mx.clear_cache`). Verified
  real-model (M5 Max, `dgrauet--ltx-2.5-mlx-q8`, 25f @ 512x320, seed 42):
  3/3 runs identical (frame0_std=10.76, temporal_diff=2.72, no NaN). Baseline
  (fix OFF): 3/3 black (std=0). Opt out with `FUSION_LTX_TE_DEQUANT=0` for
  memory-constrained debug only (produces black frames — not usable).
- **`FUSION_LTX_DEBUG_LATENTS=1`** (`generate.py`): logs `mx.abs(latents).max()`
  + NaN/Inf at `te_video_features`, `stage1_in`, `context_in`, `stage1_out`,
  `stage2_out`. Diagnostic that found the root cause. Default OFF.
- **`FUSION_LTX_DETERMINISTIC_ATTN=1`** (`attention.py` + `text_encoder.py`):
  opt-in fp32 SDPA in transformer + TE attention. Falsified as a standalone
  fix; kept as a diagnostic tool. Default OFF.
- **Re-seed before stage2** (`generate.py`): `mx.random.seed(seed + 1)` before
  the stage2 noise draw. Harmless good-practice.

### Fixed — #951: legacy LTX-Video 2B mid-denoise OOM — abort generation (507) instead of fatal_exit
- **Root cause**: legacy 2B DiT has no temporal upsampler
  (`lf = num_frames // 8 + 1`), so per-step attention memory scales linearly
  with latent frames. A long/high-res request (e.g. 1344×768×49) crosses the
  98GB L3 red line mid-denoise (~step 29/40), and the `ProcessMemoryEnforcer`
  `fatal_exit`s the whole server + any co-tenant LLM. `begin_task`'s pre-probe
  sees OK memory (generation not started yet), so it cannot catch the
  mid-denoise spike.
- **Fix**: `VideoUnifiedScheduler.check_step_pressure()` — called between
  denoise steps via the backend's step callback. On `L3_CIRCUIT` (>=98GB),
  fire `emergency_reclaim` (Metal cache clear + dequant cache release + GC)
  first; if **still** L3, raise `VideoMemoryPressureError` so the backend
  aborts the generation cleanly (→ HTTP 507 Retry-After) instead of
  `fatal_exit` killing the server.
- **Wired** into `LegacyLTXBackend.generate` via a per-step callback that
  probes the scheduler between steps (combined with the user `on_step`
  callback). `videos_routes.py` maps `VideoMemoryPressureError` → 507
  Retry-After.
- **Tests**: `check_step_pressure` OK when below L3, aborts
  (`VideoMemoryPressureError`) when sustained L3 after reclaim, recovers (OK)
  when reclaim brings it below. Verified E2E: 25-frame 768×512 legacy gen
  succeeds (7.4MB mp4, real video) — guard does not fire spuriously.

### Fixed — #947 regression: stray-manifest guard for model_index.json pipeline discovery
- **Regression**: the #947 fix made `_is_video_model` return `True` for any
  `model_index.json` with a known `DIFFUSERS_PIPELINE_TASKS` class, breaking
  `test_h3_model_index_without_subdirs_returns_false` (an H3 dir with a bare
  `model_index.json` + no weights/subdirs must be `False`). Added a
  weight-file guard: accept the `model_index.json`-no-subdirs case only when a
  `.safetensors`/`.bin` is present (LTX-Video legacy ships `ltxv-*.safetensors`;
  a bare stray manifest does not).
- **#952 filed**: `OURS_VAE_CONFIG` `base_channels=1024` is not materialized
  (decoder builds at 16/32/64ch, 9.3M params vs expected ~238M). #947 left
  VAE config + key-map alignment as a follow-up. `test_constructs_and_param_count`
  marked `xfail` (strict=False) pointing to #952 — assertion not weakened for
  a broken config.

### Fixed — #950: video scheduler dual-model mutex invariant violation (non-reentrant Lock + 503)
- **Root cause**: `VideoUnifiedScheduler.acquire` used `threading.RLock()`
  (reentrant). Under asyncio, the event-loop thread could re-acquire the lock
  it already held, bypassing the `timeout=0` non-blocking acquire and hitting
  `threading`'s "mutex invariant violated" `RuntimeError` -> HTTP 500 + a
  premature `release()` that aborted the in-flight generation task. A
  concurrent different-model request killed the running job instead of being
  rejected.
- **Fix**: switched to a non-reentrant `threading.Lock()`. A second model
  now raises `VideoMutexBusyError` ("video model X cannot load: Y is resident")
  instead of violating the mutex. `videos_routes.py` maps the error to HTTP
  **503** with `Retry-After: 10` so callers back off cleanly. Same-model
  re-acquire-after-release still works; `release()` clears `_active_model`.
- **Tests** (`tests/unit/test_video_scheduler_mutex_950.py`): second-model
  raises busy (not invariant violation), same-model reacquire, release clears
  active model, lock is non-reentrant (`not isinstance(RLock)`), concurrent
  thread cannot steal the lock.

### Fixed — #948: MiniMax-H3 ddalcu 4bit checkpoint loading (TE prefix remap + DiT QuantizedLinear)
- **Symptom**: `ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit` (4bit pre-quantized H3)
  failed to load -> 500. Two distinct breakages in the same checkpoint format.
- **#948a — text_encoder (`video/minimax_h3/text_encoder.py`)**: the ddalcu
  text_encoder checkpoint ships with the `language_model.` prefix **stripped**
  (keys are `model.*` / `visual.*`) and `config.json` has **no**
  `quantization_config`. mlx-vlm `load_model` expects
  `language_model.model.*` / `vision_tower.*` + a quant config -> 1780
  unmatched parameters + no `nn.quantize` -> weight shape mismatch. Fix:
  `_detect_ddalcu` peeks safetensors keys (no tensor load); on stripped
  layout, `_remap_ddalcu_keys` rewrites `model.*`->`language_model.model.*`
  and `visual.*`->`vision_tower.*`, injects `quantization={g64,b4,affine}`,
  trims `num_hidden_layers` to the checkpoint's actual layer range (ddalcu
  only stores layers 0..49 since H3 reads layer 49; config declares 64), and
  loads `strict=False` for the unused `lm_head` / `final_norm` (H3 reads raw
  layer-49 hidden states, never touches norm/lm_head).
- **#948b — DiT transformer (`video/minimax_h3/transformer.py`)**: the ddalcu
  DiT checkpoint is also partially 4bit (260 group-quantized linears + dense).
  `load_dit_from_pretrained` built plain `nn.Linear` modules -> the 4bit
  `.weight` (uint32) was shape-mismatched -> random fp32 init -> 118GB memory
  explosion -> hard memory pressure cancelled generation (500). Fix: detect
  4bit layers via `.scales` keys, `nn.quantize` exactly those paths via
  `class_predicate`, and apply the `reorder_interleaved_qkv` row permutation
  to `.scales` / `.biases` too (not just `.weight`) so dequant reads the
  correct per-group scales. Result: 260 QuantizedLinear, 1054/1056 params
  matched (2 pre-existing unmatched: `rope.inv_freq`, `final_layer.norm`).
- **Verified E2E** (M5 Max, 128GB): `POST /v1/videos/generate` with the
  ddalcu 4bit H3 model -> HTTP 200, valid mp4, real video content
  (frame0 std 8.49, 12 frames 512x512, ~85s). The TE + DiT fixes together
  make ddalcu 4bit H3 generation work end-to-end on a 128GB box.
- **Tests** (`tests/unit/test_minimax_h3_te_ddalcu_948.py`): ddalcu stripped
  detection (model./visual. prefixes, no language_model.), standard-layout
  negative, remap model.->language_model.model. + visual.->vision_tower.,
  unrecognized keys preserved, total-key invariant.

### Changed — INT4 fused dequant+GEMV: -Ofast precompiled Metal kernel (surpasses native at K>=20480)
- **`custom_kernels/fused_quant_gemv.py`**: replaced the prior V12 JIT kernel
  (whose "compiled chain min wins" were biased measurement artifacts —
  chain-min selects favorable outliers per shape) with an offline -Ofast
  precompiled metallib path. The native-clone algorithm (2 simdgroups x 4
  rows/TG, 64 threads; shift-elimination + affine factoring + simd_sum) is
  compiled via `xcrun -sdk macosx metal -std=metal3.2 -Ofast` and loaded
  through `mx.fast.precompiled_metal_kernel` (MLX-fork API exposing the
  existing-but-unwired `CustomKernel::is_precompiled_` field; upstream
  issue #4541 filed). -Ofast enables fastMath + the offline optimizer that
  neither JIT (`MTLDevice::newLibrary` exposes only `math_mode`) nor native
  `mlx.metallib` (built `-fno-fast-math`, no -O) can reach — the lever that
  lets a user kernel surpass native.
- **`custom_kernels/metal/gemv_int4_ofast.metal`** + **`.metallib`**: packaged
  offline-compiled -Ofast kernel source + metallib. Function name matches
  MLX's `custom_kernel_<name>_<types>` convention.
- **Results (M5 Max, accumulate-200 CSE-defeated bench, 31 trials, paired A/B
  median — the only reliable method)**: K=20480 -11.9%, K=28672 -8.0%,
  K=32768 -9.9%, K=40960 -13.8% vs native. Parity rel 2.3e-4 to 4.0e-4
  (within fp16 precision; abs diff ~0.1-0.2 at output magnitude ~450-560,
  < 1 fp16 ulp). K<20480 launch-overhead-bound, delegates to native.
- **Measurement discipline**: the accumulate-N bench defeats MLX CSE
  (raw loops of identical ops collapse — `fn()` 200x with single eval gives
  fake 0.05ms/op; `acc = acc + fn()` forces N real computes). Compiled
  chain min-over-N is biased (selects favorable outliers). Single-trial
  eager swings +-10-15% from compile-cache state. Prior V12 "wins"
  (-4.7/-7.6/-9.8%) were chain-min artifacts; the real win via accumulate
  bench is -8 to -14% (larger and reproducible).
- **`scheduler/__init__.py`**: installs `nn.QuantizedLinear.__call__`
  monkeypatch at import (idempotent, no-op when gate OFF / Metal absent /
  precompiled API unavailable). Routes K>=20480 batch==1 int4 decode
  through the -Ofast precompiled kernel when `FUSION_FUSED_QUANT_GEMV=1`.
- **Default ON** (`FUSION_FUSED_QUANT_GEMV` default "1"). On machines with
  the MLX fork installed, the precompiled path activates for K>=20480
  decode (-8 to -14% vs native). On stock PyPI MLX the API-detect check
  routes to native `mx.quantized_matmul` (zero regression, no win either).
  Upstream dependency: MLX issue #4541 (expose `precompiled_metal_kernel`).


## [0.10.6] — 2026-09-21

### Added — #932 module-level graph patterns
- **`graph_opt` whole-module fusion** (`fusion_mlx/graph_opt/passes.py`):
  `register_module_pattern` + `_MODULE_PATTERN_REGISTRY` — rewrites a WHOLE
  module inside its parent list/dict container (execution-equivalent
  replacement), not just adjacent container windows. Opt-in via
  `apply_patterns(root, enable_module_patterns=True)`: the rewrite must
  replicate the target block's custom `__call__`, so it never fires
  globally. Registered pattern `resnet_block_gn_silu_conv` +
  `fuse_resnet_block()` — fuses the MuseTalk ResnetBlock2D call order
  GroupNorm→SiLU→Conv on both norm/conv pairs (window pattern
  `conv_groupnorm_silu` was conv-first, the wrong order, and blind to
  attr-invoked modules). New `GroupNormSiLUConv` fused module in
  `patterns.py` (SafeGroupNorm FP32-stats upgrade preserved).
- **MuseTalk pipeline wiring** (`pipeline_mlx.py`): both `from_pretrained`
  loaders run `apply_patterns(net, enable_module_patterns=True)` before
  `apply_smart_conv` so SmartConv2d wraps the fused blocks' inner convs.
  Env `FUSION_MUSETALK_GRAPH_PATTERNS=0` opts out.
- **Real-weights verification** (sd-vae-ft-mse VAE, M5 Max): 24 modules
  fused; decode latency parity (69.7ms → 69.7ms median); output cosine vs
  original blocks 1.000000 (fp32) / 0.999957 (fp16) — parity gate ≥0.98.

### Added — PRD v1 unified video base layer
- **`fusion_mlx/video/common/`** — pure abstract bases `VideoVAEBase`,
  `UpsampleBase`, `NoiseSchedulerBase` (PRD §4.1: no model-specific ops in
  the common package; backends conform to the contract).
- **`fusion_mlx/scheduler/video_unified_scheduler.py`** — three-level
  memory circuit breaker (L1 ≥90GB reduce steps / L2 ≥95GB drop res+audio /
  L3 ≥98GB emergency `mx.metal.clear_cache()` + full GC), dual-model mutex
  (LTX ↔ H3 never co-resident), and `NF4DequantCache` (DiT core weights
  pre-dequantized for one task lifetime). 98GB red line (tightened from
  105GB). Wired into `VideoGenEngine.generate()` so every video task is
  bracketed by `begin_task`/`end_task`.
- **`fusion_mlx/pipeline/video_router.py`** — smart routing (general/UI →
  LTX-2.3, short-drama/dialogue → MiniMax H3) with keyword + hint + audio
  defaults; upper business layer / fusion-autotest entry point.
- **`fusion_mlx/utils/model_quant.py`** — single NF4 conversion entry;
  BF16/INT8/FP32 rejected per PRD §6.2 (banned on 128G).
- **`fusion_mlx/utils/video_audio_export.py`** — unified frame→MP4 +
  audio normalize + ffmpeg A/V mux extracted from the two backends.
- Public API: `VideoRouter`, `get_video_router`, `VideoUnifiedScheduler`,
  `get_video_scheduler`, `DegradationPlan`, `MemoryLevel` exported via
  `fusion_mlx.public_api`.

## [0.10.5] — 2026-09-20

### Changed
- **MuseTalk realtime loop reaches 30 FPS GPU-side (#921)** — SmartConv2d
  autotune is now wired into both the VAE decoder and the UNet by default
  (`FUSION_MUSETALK_SMART_CONV=0` opts out). Real-weights A/B on M5 Max /
  MLX 0.32.0 (sd-vae-ft-mse VAE + MuseTalk V15 UNet, batch 2):
  loop 80.0 → 66.4 ms/round (25.0 → 30.1 FPS) including readback.
  - Quality: full-pipeline output vs the fp32 pipeline mean 0.122 / max 1.0
    on 0-255 — at native-fp16 noise level. The earlier "5.0 max divergence"
    that forced default-OFF was a random-weights artifact; with
    in-distribution activations the im2col accumulation-order drift stays
    sub-perceptual (smart-vs-native max 0.87).
  - `decode_latents` reads fp16 directly instead of casting to fp32 on GPU
    before readback (one full-tensor pass saved per frame); `generate_faces`
    syncs once at the final readback instead of an extra mid-path `mx.eval`.
- **Realtime allocator-cache guidance (#920 follow-up)** — the 1 GiB default
  cache cap targets mixed multi-model workloads. A steady-shape realtime
  MuseTalk loop re-allocates evicted buffers instead: 104.8 vs 66.4 ms/round
  b2 measured. Documented: set `FUSION_MUSETALK_MLX_CACHE_LIMIT=0` (or ≥8 GiB)
  for sustained realtime serving.
- **UNet conv dispatch (#919)** — im2col GEMM wins 7/8 representative UNet
  conv shapes on M5 Max (e.g. 640@32² 1.250→0.532 ms, 1280@8² 0.679→0.400 ms);
  per-shape autotune wraps 49 UNet + 55 VAE convs in the realtime path.

### Rejected after measurement (do not re-propose without new evidence)
- **mx.compile on UNet/decode** — unet 29.1→27.3 ms, decode 38.1→34.8 ms
  (−5 ms), but output diverges from the fp32 pipeline mean 2.97 / max 30 on
  0-255 (eager: 0.122 / 1.0): compile fuses away the pytorch-compatible
  SafeGroupNorm fp32-statistics semantics. Not wired; quality gate fails.
- **GN+SiLU Metal fusion** — GN+SiLU already costs ≈ GN alone in current MLX
  (512ch@64² b2: 0.832 vs 0.466 ms — within run variance); nothing to fuse.
- The architecture-doc proposal of a per-pixel-threadgroup MSL
  FusedConvGroupNormSiLU kernel was mathematically incorrect (GroupNorm
  statistics are over C/G×H×W, not per-pixel channels) and matches the
  scalar-conv shape already falsified at 10-30× slower than MLX's tuned conv.

### Fixed
- **EngineRunner spurious Stopped result on stop() race** — a unit that
  executed normally could report `{Stopped, "work dropped"}` to its submitter:
  the worker's stop-drop path overwrote the shared `_last_result` after the
  unit finished but before its submitter read the result (flaky
  `test_stop_releases_blocked_submit`, ~1/3 runs). Fixed with a per-submit
  result slot (`_pending_result` points at the submitter's own stack
  ShimResult) so a late reader can never observe another submit's drop-path
  result; the drop path now only emits Stopped for a genuinely staged unit.
  50/50 stress runs green after the fix.

## [0.10.4] — 2026-09-19

### Changed
- **Autotuning Metal kernel selection for conv2d (#919)** — `SmartConv2d` now
  selects between Metal backends per shape at first call instead of using
  hardcoded rules. For each `(c_in, c_out, hw)` shape it benchmarks
  `mx.conv2d` (MLX's tuned Metal conv kernel) against `im2col_conv2d` (an
  im2col gather + MLX matmul Metal kernel), caches the winner, and dispatches
  subsequent calls with zero overhead. Both candidates are Metal kernels —
  selection is by measured Metal performance, not a hardcoded rule.
  Per-machine, per-MLX-version thresholds regenerate with
  `scripts/bench_smart_conv.py --autotune`.
  - The previous hardcoded `_IM2COL_RULES` were wrong for M5 Max / MLX 0.32.0:
    `(512,512,4096)` dispatched 64×64 512→512 to the slower im2col backend
    (0.675 vs 0.646 ms), and `(256,256,8192)` dispatched 128×128 256-ch to the
    slower im2col backend (0.692 vs 0.472 ms). They would have slowed the VAE
    down if wired in.
  - `scripts/bench_smart_conv.py` was also broken — no `mx.eval` inside the
    timing loop, so it measured graph-build (~0.016 ms) not compute. The
    committed rules likely derived from this bug. Fixed; `--autotune` now dumps
    per-shape winners as a `FUSION_SMART_CONV_RULES` JSON for deterministic
    CI/repro overrides.
  - Measured on the actual VAE decoder conv shapes: native-sum 6.66 ms →
    best-per-shape 4.42 ms (1.51× on convs). im2col wins 5/10 bench shapes
    (32×32 512→512, 64×64 512→256, 32/16×16 1280→1280).

### Fixed
- **`bench_smart_conv.py` measured graph-build not compute** — added
  `mx.eval(fn())` inside both warmup and timing loops (the 0.016 ms numbers
  were lazy-eval graph construction, not Metal kernel execution).

### Notes
- **VAE decode already ~20 ms/frame on MLX 0.32.0.** The #919 baseline of
  58 ms/frame was measured on MLX 0.32.2 — that throughput cliff does not
  reproduce on the current MLX (0.32.0), where VAE decode at 256×256 runs at
  20.9 ms/frame. The autotuner still lands a measured ~10% conv speedup
  (256×256 decode 20.3 → 18.2 ms, no regression at 512×512).
- **`SmartConv2d` wiring into the MuseTalk VAE is default OFF**
  (`FUSION_MUSETALK_SMART_CONV=0`). im2col GEMM accumulates in a different
  order than `mx.conv2d`, so per-conv fp16 drift (~1e-4) compounds through
  the decoder (mid-block attention + 3 upsample stages) into ~0.4 mean /
  5.0 max pixel divergence on a [-1,1] output — visible artifacts. The ~10%
  speedup is not worth the quality regression on a visual output path. Opt in
  only for perf-critical, drift-tolerant use.
- A custom scalar/tiled Metal conv kernel via `mx.fast.metal_kernel` was
  prototyped as a third candidate but measured 10–30× slower than MLX's
  tuned conv (which uses `simdgroup_matrix` MMA) everywhere; a competitive
  version would require a `simdgroup_matrix` GEMM kernel (~150-200 lines,
  uncertain). Dropped per the autotuner-only scope decision — the autotuner
  already selects between two real Metal kernels.

## [0.10.3] — 2026-09-19

## [0.10.3] — 2026-09-19

### Fixed
- **MuseTalk realtime render spikes from unbounded MLX allocator cache (#920)** —
  pipeline constructors now cap the Metal allocator cache at 1 GiB by default
  (p90 1224ms → 304ms measured); env-overridable via
  `FUSION_MUSETALK_MLX_CACHE_LIMIT` / `FUSION_MUSETALK_MLX_MEMORY_LIMIT` (opt-in,
  0 = unset). memory_limit is deliberately not capped by default — it is
  process-global and could OOM an LLM sharing the process.
- **`compile_with_custom_pass` silently dropped registered patterns (#918)** —
  patterns were debug-logged and never applied. New `apply_patterns(root)`
  performs a real structural rewrite (Conv→GroupNorm→SiLU → fused module,
  weights shared, idempotent) using the MLX dict interface (`root[key]` returns
  the live stored value; `children()` rebuilds container copies). The fused
  module now also preserves the source GroupNorm's `pytorch_compatible`
  grouping semantics — mixing them silently broke output parity.

### Added
- **SmartConv2d shape-dispatched conv (#919)** — Metal `mx.conv2d` has fp16
  throughput cliffs at specific shapes (up to 8×; e.g. 64×64 512→512 3×3 at
  2.4 TFLOPS vs 7.1 for im2col GEMM, M5 Max). `apply_smart_conv(root)` wraps
  supported k=3 s1 convs and dispatches to an im2col GEMM path at the measured
  cliff shapes (2× at 64×64 512→512). Opt-in; thresholds regenerate via
  `scripts/bench_smart_conv.py`.

## [0.10.2] — 2026-09-19

### Fixed
- **DWPose output corrupted despite strict weight load (#917)** — ten forward-pass
  semantic bugs invisible to key-set verification: RTMCC uv missing SiLU,
  res_scale applied to wrong branch, CSPLayer concat order (main first), extra
  SiLU between conv1/conv2 in CSPNeXtBlock and around SPP conv1/conv2, ScaleNorm
  eps, BN eps (torch default 1e-5, not mmpose norm_cfg 0.001), bilinear resize
  alignment (half-pixel centers), and SPP-stage CSPLayer blocks having NO
  residual add (17 Adds for 18 blocks in ONNX ground truth). Forward now matches
  the official `dw-ll_ucoco_384.onnx` to ≤1px landmark error on full-frame input.
- **`face_landmarks` returned network-input-space coords (#916)** — detect() now
  rescales SimCC locations back to original frame space.
- **Batched-suite GPU test flake** — `test_minimax_h3_vae.py` autouse fixture
  switched to CPU device without restoring; under pytest-randomly this poisoned
  later metal_kernel tests ("Only supports the GPU"). Device now restored.

## [0.10.1] — 2026-09-19

### Fixed
- **safetensors key mismatch for DWPose/face-parsing checkpoints (#915)** —
  weights silently failed to load (untrained model output). `dwpose.py`
  port now carries BatchNorm layers and module names matching the mmpose
  source key tree; `face_parsing.py` rewritten to the MuseTalk BiSeNet
  variant (spatial path deleted, feat_res8 fusion); converters transpose
  conv OIHW→OHWI and strict-verify against the model parameter tree.
  `whisper/assets/mel_filters_80.npy` now packaged in the wheel.

## [0.10.0] — 2026-09-19

MuseTalk real-time lip-sync pipeline foundations (6-issue batch). Pure-MLX
backends for pose detection, face parsing, audio context, and Metal-level
output bridges — no torch at runtime, offline weight conversion only.

### Added
- **DWPose / RTMPose-L MLX backend (#909)** — whole-body 133-keypoint
  pose detector. CSPNeXt-L backbone + RTMCCHead (SimCC) pure-MLX port.
  `fusion_mlx/video/dwpose.py`; offline converter `scripts/convert_dwpose.py`.
- **BiSeNet face-parsing MLX backend (#910)** — 19-class CelebAMask-HQ
  segmentation. ResNet18 + spatial/context paths + FFM. Face mask output
  (skin/nose/lips) for MuseTalk paste region.
  `fusion_mlx/video/face_parsing.py`; converter `scripts/convert_face_parsing.py`.
- **SafeGroupNorm + graph_opt (#911)** — FP32-protected GroupNorm
  (channels-last NHWC) avoiding FP16 variance drift; conv-groupnorm-SiLU
  fusion pattern registry + `compile_with_custom_pass`.
  `fusion_mlx/nn_ext/safe_group_norm.py`, `fusion_mlx/graph_opt/`.
- **Metal ICB batched-encode (#912)** — IndirectCommandBuffer with <=16
  stage gate + auto-segmentation; native ICB path (shim _ext) or sequential
  dispatch fallback. `fusion_mlx/metal/icb.py`.
- **IOSurface zero-copy bridge (#913)** — `MetalZeroCopyBridge`: mlx::array
  → CVPixelBufferRef (BGRA) for LiveKit RTCVideoFrame. Native zero-copy via
  shim _ext when built; one-copy CoreVideo C API fallback with explicit ABI.
  `fusion_mlx/metal/zero_copy.py`.
- **Audio prefix-context cache (#914)** — Whisper feature extraction
  splices prior-window tail as left context before zero-padding, returning
  `(chunks, tail)` for cross-window continuity. Reduces boundary artifacts.

## [0.9.3] — 2026-09-19

### Fixed
- **Event-loop wedge on rejected auth requests (#0917)** — the 401
  body-drain loop in `AuthPrecheckMiddleware` spun forever when the client
  disconnected mid-drain (ASGI `http.disconnect` was received in a loop and
  never matched the `http.request` exit condition), pinning the uvicorn
  event loop at 100% CPU and hanging every subsequent request (issue #899
  wedge pattern). The drain loop now exits on `http.disconnect`.
  Regression tests in `tests/unit/test_auth_precheck.py`.
- **Chat CLI 401 against key-protected servers (#0917)** — `chat_command`
  sent no Authorization header, so the first REPL turn against any server
  started with an API key failed with 401. Added `--api-key` to the chat
  parser and a client-side SSOT resolver with the same priority the server
  enforces (argv > `FUSION_MLX_API_KEY` > settings.json `auth.api_key`).
- **Chat CLI 403 from route_guard (#0917)** — the REPL's HTTP calls
  (`/v1/models`, `/health/ready`, `/v1/chat/completions`) carried no
  `X-Fusion-Route` header, so they were rejected by the source-validation
  middleware; the ready-poll path also blocked forever because
  `/health/ready` was not in the exempt-path table. All four CLI calls now
  send the header and `/health/ready` (with trailing slash) is exempt.
- **Audio-only serve crashed on every request (#0917)** —
  `_serve_audio_mode` bound the module-level `fusion_mlx.server.app`
  snapshot, which is `None` until the first `get_app()` call, so uvicorn
  served a None app (`TypeError: 'NoneType' object is not callable`). The
  audio boot path now resolves the app through `server.get_app()`.
- **`--cloud-consent` never reached the server (#0917)** — the CLI cloud
  router args were staged in `_pending_single_model` but never consumed by
  `load_model`, and `Server()` builds a fresh config rather than reading
  the singleton, so the consent flag and cloud-router settings were
  silently dropped on the live serve path. `load_model` now stamps both
  the singleton and the live instance config, accepts a keyword-only
  `cloud_consent`, and passes `cloud_router_api_base` through to
  `CloudRouter`.
- **Shim grammar ring: persistent worker + GPU bitmask apply** —
  `GrammarMaskRing` no longer spawns a thread per accepted token (one
  persistent daemon worker); `apply_bitmask` transfers only the int32
  bitmask words and expands bits on the GPU (xgrammar kernel used when
  importable). Measured -54% vs the prod per-bit manual fallback.
  `bench_shim_perf.py` grammar baseline fixed from a no-op to the real
  prod fallback path (was misreported as a +28000% regression). Baseline
  archived at `benchmarks/reports/shim_perf_20260918.json`.
- **`gpu_core_count=0` fixed** — hardware probe now reads the physical
  GPU core count from IORegistry (`AGXAccelerator "gpu-core-count"`) in
  both the C++ probe and the Python fallback (`utils/hardware.py`
  `get_gpu_core_count()`, IORegistry-first, ~40x faster than
  system_profiler). Not faked under `FUSION_SHIM_FORCE_CHIP`.

### Added
- **C++ Shim extension skeleton + Tier-1 safety base (PR-A)** — first PR of
  the llama.cpp-capability landing roadmap. New `fusion_mlx/shim/` package:
  nanobind+MLX CMake extension with a Python degrade fallback (`fast.py`),
  `FUSION_SHIM_ENABLED` master switch (default OFF). Tier-1 safety base:
  `hardware_probe` (MTLDevice BF16/FP8 MMA + chip gen), `alignas(128)` shared
  structs, `memory_sentinel` (dispatch_source MEMORYPRESSURE, additive to
  ProcessMemoryEnforcer), C-ABI exception envelope, `check_metal_spill.sh`
  L1 gate. Build via `scripts/build_shim.sh`; degrades gracefully when unbuilt.
- **Tier-1 safety base wired into live system (PR-B)** — `hardware.py`
  `get_chip_generation()`/`get_mma_capability()` as single source of truth
  for BF16/FP8 MMA; `fast.py` Python fallback DRY'd to use them. C++
  `memory_sentinel` wired to `ProcessMemoryEnforcer.start()/stop()` —
  callback `wake(active=True)` breaks poll sleep on kernel pressure;
  polling stays authoritative; opt-in via `FUSION_SHIM_ENABLED=1`.
- **GGUF loader + ASFW layout converter (PR-C)** — `migrate/asfw.py`
  SIMD32-aligned weight layout converter (splits scales from packed,
  groups by simdgroup width). `migrate/gguf_loader.py` high-level loader
  with per-tensor layer format validation + fallback. `FUSION_SHIM_ASFW=1`
  env switch (default OFF). Supports Q4_0/Q8_0/Q4_K; IQ series falls back.
- **SamplerChain: DRY + Mirostat v2 stateful samplers (PR-D)** —
  `utils/sampling.py` adds `make_dry_processor` (suffix-trie repeat penalty)
  + `make_mirostat_v2_processor` (running-mu surprise ceiling). Both plug
  into mlx_lm `BatchGenerator.logits_processors` (CPU state, §3.5 CPU/GPU
  split); the fused `@mx.compile` fast path stays as the degrade for the
  GPU logit transforms (top_k/top_p/min_p/temp). `request.SamplingParams`
  + `ChatCompletionRequest`/`CompletionRequest` gain `mirostat_tau/eta/mode`
  + `dry_multiplier/base/allowed_length/penalty_last_n`. Mirostat disables
  the fused fast path (dynamic candidate set); DRY keeps it. Also fixes
  `repetition_penalty` being dropped at the `_common._build_sampling_params`
  API mapping (pre-existing bug).
- **Golden Reference alignment harness (PR-F)** — `eval/golden_reference.py`
  provides deterministic numeric primitives for verifying enhanced code
  paths (Shim kernels, fused RoPE/RMSNorm, quantized KV, spec decode) match
  the stock MLX reference: `kl_divergence`/`logits_kl`/`assert_logits_aligned`
  (default KL tol 1e-6 nats, v2 doc §7 L2), `MemoryGrowthTracker` (psutil RSS
  sampler, post-warmup slope leak detection, §7 L5), `check_long_text_stability`
  (NaN-sentinel + repeated-token-stall detection, 32k long-text harness).
  All primitives deterministic + unit-testable without a real model;
  real-model tests gated by `FUSION_MLX_REAL_MODEL_TESTS=1` + running server.
- **Fused RoPE + RMSNorm P0 operators (PR-G)** — `shim/fused_ops.py` adds
  two P0 bandwidth operators: `fused_rmsnorm_residual` (RMSNorm + residual
  add in one `@mx.compile` graph, eliminating the separate `+` dispatch;
  v2 doc §5.6: threadgroup reduction, no global atomic) and `fused_rope`
  (FP32 position computation + optional YaRN/NTK-by-parts frequency scaling
  for context extension; stock `mx.fast.rope` has no YaRN path + computes
  positions in input dtype → fp16 overflow at long context). Both verified
  against stock MLX via the PR-F golden reference harness (KL < 1e-6).
  Degrade switches `FUSION_SHIM_FUSED_RMSNORM`/`FUSION_SHIM_FUSED_ROPE`
  (default OFF).
- **PagedKVCache two-level addressing + CoW (PR-H)** —
  `custom_kernels/paged_kv_cow.py` extends `FusionPagedKVCache` with
  refcounted physical blocks + copy-on-write (`ensure_writable` copies a
  shared block before mutation), two-level page indirection
  (`share_pages` adopts physical blocks from a prefix-cache hit with
  refcount increment, skipping KV recompute), and FA-tile alignment
  (`align_block_size_to_fa_tile` rounds block_size to the Metal Flash
  Attention tile granularity). `PrefixPageBinder` binds prefix block
  hashes to physical pages for donation. Verified vs stock
  `FusionPagedKVCache` via the PR-F golden harness (KL < 1e-6) on
  fetch / multi-step / trim / block-boundary-span. Degrade switch
  `FUSION_SHIM_TWO_LEVEL_KV` (default OFF). Cross-pool production wiring
  to `BlockAwarePrefixCache` is Tier-2 deferred (adapter interface stable).
- **Tree-Mask spec-decode verify + Draft Virtual Append Offset (PR-I)** —
  `speculative/tree_mask.py` adds tree-mask verification: verify multiple
  draft candidates (a tree, not a chain) in one target forward pass via a
  causal tree attention mask (`build_tree_attention_mask` /
  `apply_tree_mask`), returning the longest accepted root-to-leaf path
  (`verify_tree_logits`). `DraftVirtualAppendOffset` stages draft KV at a
  virtual offset without committing to the real cache; `commit(n)` advances
  the real offset atomically, `rollback()` discards staged KV zero-copy
  (trim-free). Golden check: a chain tree returns the same accepted length
  + bonus as the stock `dflash/verifier._decide_accepted_prefix` linear
  first-mismatch. Metal ragged-candidate kernel (true ragged Q packing) is
  Tier-2 deferred — dense tree mask + stock broadcast attention here; the
  vendored steel `block_token_mask` is the eventual kernel target.
  Degrade switch `FUSION_SHIM_TREE_MASK` (default OFF).
- **C++ EngineRunner Tier-2 prototype (PR-J)** — `shim/csrc/engine_runner.{h,cpp}`
  adds a dedicated decode thread pinned to P-cores via
  `pthread_set_qos_class_self_np` (UserInteractive default, read-back of the
  actual class in `stats()`), with every submitted callable wrapped in the
  C-ABI exception envelope (§5.4 rule 5: a C++/Python exception in the decode
  thread is captured as a `(code, message)` result, never propagated raw
  across the CPython boundary). Blocking `submit(fn)` executes on the worker
  when running, inline on the calling thread otherwise; results travel via a
  mutex-guarded `_last_result` (worker TLS last_error is invisible to the
  caller thread), and the nanobind binding releases the GIL around blocking
  `start/stop/submit` so the worker can acquire it to run Python callables.
  Python side: `shim.fast.engine_runner(qos)` factory + `_InlineEngineRunner`
  fallback (runs inline, exceptions propagate normally) — duck-typed either
  way. Degrade switch `FUSION_ENGINE_RUNNER` (default OFF).
- **Q4_0/Q8_0 quantized KV online decompression + FP32 softmax (PR-K)** —
  `shim/quant_kv.py` adds llama.cpp block-format KV quantization with two
  attention paths: codecs `q40_quantize/q40_dequantize` (32-elem blocks,
  fp16 delta, nibble-packed — 18 bytes/block) and `q80_` (34 bytes/block),
  golden-verified against a numpy reference (exact packing match). Online
  path: chunk-streamed attention dequantizes one KV chunk at a time and
  folds it into a running FP32 softmax (streaming max/sum/numerator —
  §2.2 Softmax 中间 FP32 累加; peak fp16 memory = one chunk, not the whole
  cache). Degraded path: dequantize-all then stock
  `mx.fast.scaled_dot_product_attention`. `ShimQuantizedKVCache` stores
  Q4_0/Q8_0 packs (53% of fp16 at Q8_0, 28% at Q4_0), deliberately without
  a `bits` attribute so mlx-lm's sdpa wrapper cannot route it into the
  affine `quantized_matmul` path; attention goes through
  `cache.attention()` (GQA + causal/additive masks supported). OFF mode:
  plain fp16 concat cache + stock SDPA — zero behavior change.
  Degrade switch `FUSION_SHIM_QUANT_KV` (default OFF).
- **imatrix metadata + IQ/GGUF mixed-quant consumption (PR-L)** —
  `shim/mixed_quant.py` adds three pieces (v2 doc §3.3): (1) `load_imatrix`
  parses a llama.cpp imatrix GGUF file (per-tensor F32-array entries,
  optional chunk-count key) into `ImatrixData`; (2) `build_mixed_plan`
  scores each tensor by imatrix-weighted relative MSE of a hypothetical
  Q4_0 requant (`q40_sensitivity`, err_var = d²/12 with d = rowmax/8) and
  deterministically assigns sensitive tensors to bf16 and the rest to the
  preferred production format (Q4_0/MXFP4) — no model decisions, pure
  arithmetic; (3) `dispatch_tensor` maps raw GGUF block data to numpy
  dequant handlers for the unambiguous layouts (q4_0, q8_0, iq4_nl,
  mxfp4). iq4_nl is gated behind `FUSION_SHIM_IQ` (default OFF); lattice
  IQ2/IQ3/IQ1 and Q2_K..Q6_K raise `UnsupportedQuantError` — loud
  fallback to native mlx_lm, never a silently-wrong decode.
  Degrade switch `FUSION_SHIM_IQ` (default OFF).
- **Grammar mask ring prefetch + bucket padding + perf baseline (PR-M)** —
  (1) `shim/grammar_ring.py`: the stock path computes the grammar DFA
  bitmask inline on every constrained decode step (CPU work directly on
  the critical path). `GrammarMaskRing` pipelines it — a worker thread
  computes the next step's bitmask into a preallocated ring slot
  immediately after token accept, overlapping CPU mask work with the GPU
  forward pass; `wrap_processor` wires it at the scheduler's grammar
  processor construction (sched_thinking), with an epoch guard so
  abandoned slots are never consumed, and `accept_token` drains any
  in-flight job before mutating matcher state. Results are identical to
  the inline path (same matcher, same bitmask bytes). Scheduler
  isinstance gates now accept ring wrappers via `_is_grammar_processor`.
  (2) `shim/bucket_pad.py`: deterministic bucket padding (snap sequence
  lengths up to power-of-two-multiple edges, pad, trim outputs) so
  mx.compile shape specialization sees a small closed shape set instead
  of one graph per distinct length. Pure arithmetic, callers opt in.
  (3) `scripts/bench_shim_perf.py`: headless micro-benchmark of the shim
  ops vs their stock MLX references (fused RMSNorm+residual, fused RoPE,
  quantized-KV degraded attention, grammar bitmask apply) with
  interleaved A/B median timing — the perf baseline artifact for the
  shim roadmap. Degrade switch `FUSION_SHIM_GRAMMAR_RING` (default OFF).
- **MoE route dispatch + gather combine (PR-N)** — `shim/moe_dispatch.py`:
  the deterministic dispatch bookkeeping behind llama.cpp's
  MUL_MAT_ID + GET_ROWS MoE serving path. `route_dispatch` builds a
  stable token-reorder plan (composite sort key expert·P + pair_rank)
  with per-expert counts, segment offsets, and an inverse restore map;
  `gather_rows` / `mul_mat_id` (mx.gather_mm, SwitchLinear calling
  convention) / `gather_combine` cover the grouped-matmul round trip;
  `aligned_offsets` pads expert segments to fixed multiples so padded
  layouts keep a closed shape set (same idea as PR-M bucket padding);
  `expert_load_stats` emits deterministic load-balance metrics. Pure mx
  ops, Tier-2 conditional — no default wiring; the production MoE layers
  (glm_moe_dsa/deepseek_v4 SwitchGLU) keep their own sort thresholds.
  Degrade switch `FUSION_SHIM_MOE` (default OFF).
- **Mamba SSM parallel prefix-scan prototype (PR-O)** — `shim/ssm_scan.py`:
  3-pass Mamba-2 SSD decomposition of mlx_lm's chunk-serial `ssm_attn`
  (ssm.py) so per-chunk outputs/states compute independently and only a
  tiny state prefix scan stays sequential. Padding is identity-decay exact
  (dtA padded with 0, not -inf); `mask`/`lengths` reject loudly instead of
  silently disagreeing with `ssm_attn`. Numeric contract verified two
  ways: 1-2 ulp parity with `ssm_attn` at matching chunk shapes, and a
  float64 token-recurrence reference on the CPU device (GPU fp32 matmul
  computes in fp16 — a platform property `ssm_attn` shares). Pure mx ops,
  Tier-2 conditional, Mamba-only. Degrade switch `FUSION_SHIM_SSM`
  (default OFF).
- **Shim full-chain tests + ops docs (PR-P)** — `tests/unit/test_shim_switches.py`
  (degradation-switch full verification: all 12 `FUSION_SHIM_*`/
  `FUSION_ENGINE_RUNNER` switches default OFF, literal "0"/"1" parsing,
  independence, v2 doc §7 L1) and `tests/unit/test_shim_fullchain.py`
  (MoE→SSM composition vs a float64 recurrence on the CPU device, plus
  memory gates: 300-iteration active-memory return after
  `mx.synchronize()`+`mx.clear_cache()`, RSS-slope bound via the PR-F
  `MemoryGrowthTracker`, v2 doc §7 L2/L5). New `docs/shim.md`: package
  layout, build, full switch table, verification entry points, perf
  baseline, ops metrics, upstream notes (PR-E GBNF C++ DFA deferred;
  MLX GPU fp32 matmul computes in fp16; no
  scatter_add/bincount/searchsorted in this build). README gains a shim
  bullet. Tier-3 (IOSurface, persistent threads, global arena)
  intentionally not built per the v2 doc.

### Fixed

- EngineRunner: stop() no longer hangs a submit() blocked on an in-flight
  unit — pending work is dropped and the blocked submit returns the new
  `ShimError::Stopped` (6); submit() refuses after stop begins.
- Mirostat v2 mu-update attributes `token_ids[-1]` (the token sampled from
  the cached logits); the stale-token resync corrupted mu every step.
- fused_ops: removed `maybe_patch_model_rmsnorm` — instance-attribute
  `__call__` patching is a silent no-op in CPython and the fused math did
  not match the stock pre-norm block; it had no callers.
- ASFW q4_K converter parses with the full 144-byte super-block stride
  (headers and packed quants are interleaved; output was garbage past
  block 0).
- memory_sentinel: handlers capture the concrete source/queue (fixes
  stop-then-start ABA use-after-free); pressure-callback refcount ops now
  happen only under the GIL.
- hardware_probe: BF16-MMA gated on Apple9 only — Mac2 (M1-generation
  desktop) was wrongly reported capable; now agrees with utils/hardware.py.
- quant_kv: Q8_0 codec is true llama.cpp format (d = amax/127);
  online_attention no longer NaN-poisons rows whose first chunks are fully
  masked.
- DRY: penalizes the extension token after every earlier occurrence
  (llama.cpp semantics), not only the first.
- API schema: mirostat_eta gt 0.0, dry_base gt 1.0 (schema-valid 0.0/1.0
  previously caused a 500).
- mixed_quant: imatrix basename fallback implemented;
  MemoryGrowthTracker raises when RSS sampling is unavailable instead of
  passing the leak gate vacuously; shim hardware_probe() cached;
  DraftVirtualAppendOffset documented chain-only.
- **mxfp4 GGUF block size 18 → 17 bytes** — `migrate/gguf_reader.py`
  `QUANT_BLOCK["mxfp4"]` said (32, 18); ggml `block_mxfp4` is 1 e8m0
  scale byte + 16 bytes of 4-bit E2M1 = 17 bytes/block. Any tensor-size
  or stride computation for mxfp4 GGUF data read past the end of the
  actual block stream.
- **Slash-form model id load/unload 404 (#0916)** — pool entry keys use the
  HF-cache double-hyphen naming convention (`models--org--repo`, e.g.
  `mlx-community--Qwen3.8-27B-4bit`), but the slash→hyphen fallback in
  `server._unload_model_impl`, `server.load_model_public`, and the
  gui_compat `_resolve_pool_model` / `_unload_pool_model` helpers used a
  single-hyphen replace (`"/" → "-"`), producing `org-repo` and missing the
  loaded `org--repo` entry. Every load/unload of a slash-form model id
  (`mlx-community/Qwen3.8-27B-4bit`) returned 404, so the gui_compat unload
  route (which shadows the main pool handler) leaked engines across
  load/unload cycles and e2e defensive unloads between image/video tests
  never freed memory → cascading InsufficientMemoryError under the A/B
  harness. Fixed: `"/" → "--"` in all four resolve paths.
- **Image/video generation admission rejection returns 507, not 500
  (#0916)** — `InsufficientMemoryError` / `ModelTooLargeError` raised by
  `EnginePool.get_engine` during image (`/v1/images/generations`) and video
  (`/v1/videos/generate`) generation was swallowed by the routes' generic
  `except Exception → HTTPException(500)`, masking a retryable memory
  admission rejection as a permanent server fault. Now mapped to 507
  (Insufficient Storage) with `Retry-After: 5` so clients can back off and
  retry instead of treating the response as a hard failure.
- **Kokoro TTS discovery + load (#0916)** — (1) `_has_any_weights` globbed
  only `model*.safetensors`, but Kokoro names weights after the model
  (`kokoro-v1_0.safetensors`), so discovery skipped it as "without
  model*.safetensors". Broadened to accept any `*.safetensors`/`*.npz`/
  `*.pth`/`*.bin`. (2) mlx_audio's `get_model_name_parts` falls back to the
  snapshot hash as `model_type` when the cache path lacks a `hub/` segment
  (fusion-mlx stores models under `~/.fusion-mlx/models/`, not the HF
  `hub/` layout) → "not supported for tts". The `TTSEngine._detect_family`
  helper now passes `model_type` explicitly for known families (kokoro,
  chatterbox, vibevoice, voxcpm, csm, cosyvoice) and lets mlx_audio
  auto-detect from config for the rest (qwen3_tts, kitten-tts).
- **Non-stream chat `X-Fusion-Ignored-Params` header (#0916)** —
  `enable_thinking` is now a recognized `ChatCompletionRequest` field
  (mapped from the Anthropic-style `thinking` dict), so it no longer lands
  in `__pydantic_extra__` and is not reported in the ignored-params header.
  The regression test was updated to use a truly unrecognized key.
- **Flaky `test_scope_logs_baseline_peak` under full suite (#0916)** — the
  caplog assertion relied on `caplog.at_level("DEBUG")` setting the root
  logger, but a prior test in the 13k-suite left the module logger above
  DEBUG. Pinned the specific logger via `caplog.at_level(DEBUG, logger=...)`.
- **GLiNER NER models rejected by discovery (#0916)** — GLiNER models ship
  `gliner_config.json` (no `config.json`), so `_is_model_dir` skipped them
  and `_is_hf_cache_mlx_compatible` rejected them as "non-MLX" (HF-format
  safetensors, repo not `mlx-community`). The gliner package loads HF-format
  weights natively (like mlx_audio). Now recognized at all three gates
  (`_is_model_dir`, `detect_model_type` → `ner`, `_is_hf_cache_mlx_compatible`)
  and routed to `NEREngine` (`_register_model` gained the missing `ner`
  engine_type branch — previously fell through to `batched` → `mlx_lm.load`
  → `FileNotFoundError` on the absent `config.json`).
- **CausalLM reranker name heuristic failed for HF-cache models (#0916)** —
  `_is_causal_lm_reranker` / `_is_causal_lm_embedding` checked
  `model_path.name`, which for HF-cache entries is the snapshot commit hash
  (e.g. `5f324548...`), carrying no model identity. Qwen3-Reranker was
  detected as a plain LLM and loaded via `BatchedEngine`, then rejected by
  the rerank route ("not a reranker model"). New `_effective_model_name`
  walks up to the `models--org--repo` ancestor and decodes it.
- **CausalLM reranker load: `trust_remote_code` + missing `chat_template`
  (#0916)** — `_load_causal_lm` passed `trust_remote_code=` as a top-level
  kwarg to `mlx_lm.load` (unsupported → `TypeError`), redundantly with the
  same flag already inside `tokenizer_config`. Separately, the
  `mlx-community/Qwen3-Reranker-0.6B-4bit` conversion ships no
  `chat_template`, so `apply_chat_template` raised `ValueError` during
  prefix/suffix derivation. Both fixed (kwarg dropped; ChatML fallback
  template applied when the tokenizer lacks one).
- **DeepFilterNet2-MLX routed to BatchedEngine → `KeyError('model_type')`
  (#0916)** — `iky1e/DeepFilterNet2-MLX` ships `config.json` with
  DeepFilterNet keys (`df_order`/`nb_erb`/`nb_df`) but no `model_type` /
  `architectures`, so `detect_model_type` fell through to `"llm"` →
  `mlx_lm.load` → `KeyError`. Now detected as `audio_sts` (config-key check
  + `_effective_model_name` for HF-cache hash dirs) and routed to
  `STSEngine`. Also fixed the STS loader: `DeepFilterNetModel.from_pretrained`
  defaults `subfolder="v3"` (official repo layout); third-party conversions
  with `config.json` at the snapshot root now get `subfolder=None`, and input
  audio is resampled to the model's native sample_rate (48kHz) before
  `enhance_file` (mlx_audio raises `ValueError` on rate mismatch).
- **VLM OCR `ValueError: chat_template is not set` (#0916)** —
  `mlx-community/GLM-OCR-4bit` (GLM-4.6V family) ships
  `tokenizer_config.json` with `chat_template=null` and a separate
  `chat_template.jinja`; `transformers`' `AutoTokenizer` reads the field, not
  the `.jinja` file, so `apply_chat_template` raised during vision-input
  prep. `VLMBatchedEngine._prepare_vision_inputs` now catches the
  `ValueError`, resolves `chat_template.jinja` from the HF cache via
  `try_to_load_from_cache`, sets it on the tokenizer, and retries.

### Changed
- **Image-gen subprocess admission sizing (#0916)** — the subprocess-mode
  admission requirement was the full `_compute_lease_bytes()` (60% of
  available RAM, cap 32GB), forcing LLM eviction even when a small image
  job (512×512, ~5GB) fit alongside a loaded LLM. Now resolves the local
  snapshot and sums weight file sizes + the per-image activation peak;
  falls back to the lease estimate only when the path can't be resolved.

- **G2 watchdog false-poison on media GPU starvation (SR / in-process image
  gen)** — a long-running super-resolution job (286s for 2048×1152→4096×2304
  scale=2) ran synchronously on the event loop thread, blocking all async I/O
  and monopolizing the shared Metal command queue. The co-resident LLM worker
  was not hung — only starved of GPU time — but its heartbeat went stale past
  the 120s watchdog timeout, so the G2 watchdog false-poisoned the LLM
  executor and marked the engine dead. SR returned 200 two minutes later, but
  the LLM was already dead → 500 on an unrelated in-flight LLM stream request
  (production incident). Three-layer fix: (1) the G2 watchdog now defers the
  LLM poison while a media job is active (`set_media_job_active`), bounded by
  `FUSION_LLM_WATCHDOG_MEDIA_DEFER_S` (default 3600s) so a genuinely stuck
  media job still poisons; (2) the SR route runs `super_resolve` via
  `asyncio.to_thread` so the event loop stays responsive (keepalive, health,
  other requests) and sets/clears the media flag in a `finally`; (3) the
  in-process image-gen path sets the same flag (subprocess mode does not — its
  child process owns a separate Metal context).
- **image-gen deadlock + log pollution (#901, #899)** — four-view image
  generation under memory pressure wedged the server: the enforcer
  hard-aborted the very media job its admission gate had just admitted
  (hard watermark at 95% of ceiling vs. admitted usage up to 100%), the
  cancelled in-process worker thread could not be interrupted so the engine
  stayed "has active requests" forever (`aborted=0` every poll, pool unable
  to unload), and the S5 poison state was unrecoverable without SIGKILL.
  Fixes: a media reservation raises the hard watermark to the full ceiling
  for the duration of an admitted job; the cancel path now does a bounded
  grace wait (`FUSION_IMAGE_CANCEL_GRACE_S`, default 30s) then poisons only
  on a true timeout (a re-cancel is swallowed, no spurious poison);
  `settings.json` `memory.memory_guard_tier` /
  `memory_guard_custom_ceiling_gb` now apply at boot with precedence
  CLI > settings.json > auto-detect; `--memory-tier` added to the `serve`
  subcommand so both entry points accept the same flag. Separately,
  `Server.__init__` no longer attaches the `server.log` file handler under
  pytest (`PYTEST_CURRENT_TEST`) or `FUSION_LOG_FILE_DISABLE=1`, fixing the
  test-log pollution that broke incident forensics on the live server's log.
- **mflux four-view image generation memory crash (subprocess isolation
  default-on + media admission gate)** — generating `n=4` images with mflux
  models drove the process into `EXC_BAD_ACCESS / SIGBUS` (Metal wired
  memory exhaustion), killing the entire server including any co-resident
  LLM. Image generation now defaults to **subprocess isolation** (`media/
  image_worker.py`): the FLUX/DiT weights and activations live in a child
  process that is fully released on exit, so a crash or OOM kills only the
  worker, not the LLM. The worker already clears the Metal cache per image
  and preflights weight shards. Set `FUSION_IMAGE_SUBPROCESS=0` to force the
  legacy in-process path. A new **media admission gate**
  (`engine_pool.admit_media_job`) estimates the job's activation peak
  (`_estimate_activation_peak`) and evicts LRU non-pinned LLM models until
  `current + required <= ceiling`; if no model can be evicted the request
  returns HTTP 507 instead of crashing the process. Override the peak
  heuristic with `FUSION_IMAGE_ACTIVATION_HEADROOM_GB`.
- **Hard memory pressure abort for media engines (`aborted=0` loop)** —
  hard pressure picked a busy image model (e.g. FLUX2-dev-mlx-8bit) but
  `BaseNonStreamingEngine` had no `abort_all_requests`, so nothing was
  cancelled and the enforcer logged the same warning every poll (~1467x)
  until the process died. Non-streaming engines now track their activity
  tasks and `abort_all_requests()` cancels them: subprocess image jobs
  kill their worker (memory actually freed), in-process jobs shield the
  executor future so the pool cannot unload the model while the worker
  thread still runs. The enforcer throttles the repeated warning (first
  poll, then every 60th) and escalates to ERROR after 300 stuck polls
  with the `FUSION_IMAGE_SUBPROCESS=1` hint.
- **Issue #899 follow-up: logging deduplication, faulthandler, graceful
  stop** — `configure_file_logging()` is now idempotent so repeated
  `Server()` instantiations in unit tests no longer add 4-5 duplicate
  file handlers to `~/.fusion-mlx/logs/server.log`. `serve` installs
  `faulthandler` + a `SIGUSR1` traceback dump so a wedged event loop can
  be diagnosed on demand. `start.sh` falls back to `lsof -i :${PORT}`
  when `fusion-mlx ps` fails to find the server, so `stop`/`restart`
  can still terminate a stuck process (and the existing 45s SIGTERM →
  SIGKILL fallback then finishes the job).

### Added
- **Server process name → `fusion-mlx-server`** — `serve` now calls
  `setproctitle.setproctitle("fusion-mlx-server")` (bare name, no serve
  args) so the running server shows as just `fusion-mlx-server` in
  `ps`/`top`/Activity Monitor instead of generic `python`. Since a bare
  title carries no flags to parse, `serve` also stamps
  `~/.fusion-mlx/server.json` (pid/host/port/model) at boot;
  `ps_command` reads it to enrich the scan row (pid-gated so a stale
  file can't lie) and still re-splits collapsed argv via `shlex` for
  older builds that kept args in the title. `setproctitle>=1.3.0` added
  to core deps (best-effort: falls back to `python` if unset).
- **Dequant fusion systematization (O5.2)** — `W4A8Linear` generalized to
  configurable weight bits (Q4/Q6/Q8). `QUANT_FORMAT_REGISTRY` +
  `create_fused_linear(fmt)` factory. `NVFP4FusedLinear` holds packed
  NVFP4 weights and dequants per `__call__` (dequant fused into forward,
  not load-time) — retains 4-bit storage across inference.
- **Runtime fusion decision layer (O5.3)** — `phase_c/fusion_decision.py`
  replaces manual three-piece dispatch (gdn/glm_moe_ffn/w4a8) with a
  pattern-based `decide_fusion(ops)` runtime decider. New architectures
  register a `FusionPattern` and auto-benefit without hand-wiring.
- **Inpaint denoise loop (O5.5)** — `engines/_inpaint_denoise.py` staged
  masked-denoise (white=regen semantics): `prepare_latents` →
  `noise_latent` → `mask_latent` → `inpaint_latent` (per-step
  re-composite) → `composite`. Wired to `staged_inpaint=True` / variant
  `inpaint` dispatch. MSE=0 parity gated on real flux model.
- **CLI param grouping (O5.6)** — `serve --help` regrouped into 10
  categories (Core/Memory/Scheduler/KV cache/Prefix cache/Speculative
  decode/Sampling/Tool calling/Networking/Behavior) via post-hoc
  `_action_groups` reassignment — zero changes to 111 `add_argument` calls.
- **Engine pool test-patch fix** — `_load_engine` resolves engine classes
  via module globals (`__getattr__` lazy import) so `unittest.mock.patch`
  on `fusion_mlx.pool.engine_pool.BatchedEngine` takes effect. Fixes
  test_admission_stale_accumulator_779 regression from PR #887.
- **Image worker weight preflight** — `_preflight_components` verifies
  transformer/text_encoder/vae safetensors exist before loading, catching
  partial downloads with a clear error instead of a minutes-later crash.
- **Dynamic image worker memory lease** — `MediaJobManager._compute_lease_bytes`
  allocates 60% of available system memory (floored 4 GB, capped 32 GB) to
  the subprocess, passed via `lease_bytes` spec field. Worker sets MLX
  cache_limit + wired_limit accordingly.
- **MFA per-shape tuning microbench (O4.2)** — `fusion-mlx tune-mfa`
  micro-benchmarks MLX_SDPA vs MFA-ext (NAX/STEEL/STEEL_DSPLIT) per
  (head_dim, phase, batch_size) shape and emits a JSON tuning table
  loaded by `dispatch_policy._tuning_lookup` (env `FUSION_MFA_TUNING_TABLE`).
  Replaces the static 5-tier device heuristic with measured per-shape winners.
- **Inpaint b64 image input fix (O5.5)** — `image_gen._resolve_image_to_path`
  decodes base64 image data (raw b64 or data URI) to temp files before
  passing to mflux variants, which expect file paths. Fixes OSError
  "File name too long" on fill/controlnet/depth/kontext/redux variants.

### Closed gates (real-model validated)
- **O5.5 inpaint** — FLUX.1-Fill-dev (54 GB, hf-mirror) native fill variant
  validated end-to-end: b64 edit+mask → 1024×1024 RGB output in 91s. Mask
  fidelity: non-mask region mean diff 8/255 (~3% VAE round-trip noise).
- **O4.2 tuning** — 18-shape measured tuning table (M3/8-core): mixed
  winners (d128 decode MLX_SDPA, d128 prefill b≥2 NAX, d256 STEEL_DSPLIT,
  d64 STEEL/NAX). `_tuning_lookup` overrides heuristic at runtime.
- **O4.1 kernel A/B** — PAGED_FUSED decode kernel: +6.2% tok/s
  (141→150 tok/s, Qwen3.5-4B batch 4). Stream correctness fix
  (`mx.gpu` DeviceType → `stream=None`). Upstream mlx_lm teardown race
  filed: ml-explore/mlx-lm#1888.

### Declared BURN-IN (not landed)
- **D8.1 LLM subprocess isolation (O6.2)** — `worker_protocol.py` generalization
  + `BatchedEngine` subprocess-ization requires 72h soak test. Image/video
  subprocess isolation already landed (O6.1); LLM watchdog restart with
  weight hot-cache is the gate. ⛔ BURN-IN — no fabricated path.

- **MemoryTier auto-detection** — `--memory-tier auto` (new default) derives
  SAFE/BALANCED/AGGRESSIVE from unified memory size
  (<16 GB → SAFE, 16-32 GB → BALANCED, 32+ GB → AGGRESSIVE).
- **`fusion-mlx doctor --fix`** — self-heals 3 classes of drift: HF mirror
  unreachable (switch to backup), port conflict (suggest free port),
  cache quota exceeds physical (downgrade tier).
- **Async SSD prefetch** — `BlockAwarePrefixCache.preload_blocks_async`
  fires SSD→hot-cache preload in a background thread, awaited before
  `reconstruct_cache`. Reduces admission P99 long-tail on cold cache hits.
- **Batched paged decode-attention kernel** — `paged_decode_attention` now
  accepts `kv_lens: mx.array` (per-sequence effective lengths) and 2-D
  `block_table` shaped `(B, max_blocks)`, enabling true batched decode with
  variable-length sequences. Each sequence only iterates `[0, kv_len_i)`
  blocks instead of a shared scalar. Gated on `FUSION_PAGED_FUSED_KERNEL=on`
  (A/B switch, default off — needs real-model numerical-equivalence bench).
- **MFA per-shape tuning table** — `dispatch_policy.select_backend` loads a
  JSON tuning table (`FUSION_MFA_TUNING_TABLE` env path) keyed by
  `d{head_dim}_{decode|prefill}_b{batch_size}` to override empirical device
  rules with measured data. Empty by default (gate: needs bench data).
- **PAGED_FUSED backend in dispatch_policy** — decode step with `batch > 1`
  on Apple Silicon with `head_dim ≤ 128` selects `PAGED_FUSED` when
  `FUSION_PAGED_FUSED_KERNEL=on` (the actual kernel dispatch is via the
  patcher `fused_call` path; mfa_bridge falls back to SDPA).
- **KV block-level pin API** — `BlockAwarePrefixCache.pin_prefix(tokens, ttl)`
  / `unpin_prefix(tokens)` increment `PagedCacheManager` ref counts so LRU
  eviction skips pinned blocks; TTL expiry auto-releases. Bucketed prefix
  hit-rate (`<1k`/`1k-8k`/`8k-32k`/`32k+`) exposed via `/metrics` as
  `fusion_mlx_prefix_bucket_hit_rate`.
- **MLX cache_limit dynamic fraction** — `memory_enforcer` derives the Metal
  cache cap from `recommendedMaxWorkingSetSize × FUSION_MLX_CACHE_LIMIT_FRACTION`
  (default 0.5, clamped [1 GB, 8 GB]) instead of a hard 1 GB constant.
- **Memory fragmentation metric** — `/metrics` exposes
  `fusion_mlx_phys_footprint_bytes` and
  `fusion_mlx_memory_fragmentation_ratio` (overhead / phys_footprint);
  warns at >30%.
- **OOM graceful retry (L4)** — `_step_prefill_chunk` catches transient
  Metal allocation failures, clears the cache via `get_mlx_executor`, and
  retries once (`prefill_oom_retries` cap 1) instead of crashing with
  `EXC_BAD_ACCESS`.
- **Executor-serialized Metal cleanup** — `engine_pool` sync unload and the
  `/api/v1/gc` route now route `mx.clear_cache()` through `get_mlx_executor`
  to serialize with concurrent engine mutations.

- **Zero-arg `fusion-mlx serve`** — when no model and no `default_model` is
  configured, prints a RAM-tiered recommendation table (4B/9B/27B by unified
  memory) with copy-paste `pull` commands instead of a bare error. The
  `resolve_model("default")` alias resolves `settings.json default_model`
  → auto-detected single cached model.
- **Bare-JSON tool-call recovery** — models that emit raw
  `{"name":...,"parameters":...}` without template markers (Llama-3.1/3.2
  base chat template) now have their tool calls extracted instead of leaking
  JSON into `message.content`. Gated on `tools` being declared and
  `FUSION_MLX_TOOL_RECOVERY=1` (default on).
- **KV block-level pin API** — `BlockAwarePrefixCache.pin_prefix(tokens, ttl)`
  / `unpin_prefix(tokens)` prevent LRU eviction of system-prompt KV blocks
  via ref-count. TTL expiry auto-releases. `fusion_mlx_prefix_pinned_blocks`
  metric exposed.
- **Prefix cache bucketed hit-rate metrics** — `/metrics` exposes
  `fusion_mlx_prefix_bucket_hit_rate` labeled by prefix-length bucket
  (`<1k`, `1k-8k`, `8k-32k`, `32k+`) so operators can see which prompt sizes
  benefit from caching.
- **SSE streaming escape optimization** — `_escape_json_string` rewritten to
  table-based `str.translate` with ASCII fast-path; `data:` envelope baked
  into pre-computed templates. Eliminates per-chunk `json.dumps` on the hot
  token-streaming path.
- **`POST /v1/audio/converse`** — end-to-end voice conversation endpoint.
  Chains STT (transcribe user speech) → LLM (generate reply) → TTS (synthesize
  reply speech) in one request. Returns WAV audio or JSON envelope
  (`include_metadata=true` returns transcript + reply + base64 audio).
- **`fusion-mlx ppl` CLI** — computes mean cross-entropy perplexity on the
  offline oq calibration corpus (code/en/zh/ja/ko/tool_calling/reasoning).
  `fusion-mlx ppl <model> --quant <mode>` labels the quant mode so operators
  can build a quant-cost table from real runs. Real-model only (no mock path).
- **`--profile turbo`** — full modalities + aggressive cache (radix) + spec
  (DFlash2) + KV quant (turboquant) default param composition. No yaml
  double-track — the profile name drives param composition via
  `ServerProfile.is_turbo`.
- **`--beginner` serve flag** — one-click preset: lite profile + small
  recommended 4-bit model (`qwen3.5-4b-4bit`) + port 11434. Safe default for
  first-time local LLM use on 16GB+ Macs.
- **Tiered cache mounted into live path** — `TieredCacheManager` (hot paged
  → cold paged_ssd demotion) was implemented but dead (`create_full_cache_stack`
  returned None). Now mounted env-gated (`FUSION_MLX_TIERED_CACHE=1` default
  ON); `GET /v1/runtime-config` exposes `tiered_cache_enabled` + `rollback_leaves`.
- **Radix prefix cache p50/p99 latency stats** — `/metrics` exposes
  `fusion_mlx_prefix_lookup_{p50,p99}_seconds`; `rebuild_from_keys()` index
  repair interface added.
- **`max_waiting` scheduler waiting cap** — configurable
  `SchedulerConfig.max_waiting` field (default `max(max_num_seqs*4, 32)`),
  checked in admission.
- **`chip_tier` hardware auto-classification** — `classify_chip_tier` /
  `detect_chip_tier` (Apple M-series brand string → lite/standard/full,
  false-positive guarded). `runtime-config` exposes `chip_tier`.
- **Spec-decode route decision jsonl** — every spec-route decision appended
  to a size-guarded jsonl (500 MiB cap, `FUSION_MLX_SPEC_ROUTE_LOG=0` test
  disable, I/O errors never break inference). Enables offline
  acceptance-rate/trip-rate analysis.
- **Multi-cache atomic rollback** — `CacheRollbackManager` provides
  transactional multi-layer rollback for composite generation writes
  (snapshot keys → evict from all leaf caches on failure → no torn cache).
- **Tool-call JSON auto-repair** — deterministic bracket/quote/comma repair
  of truncated tool-call JSON args (`FUSION_MLX_TOOL_JSON_REPAIR=1` default
  ON). No LLM regen — pure code repair.
- **Eval gates (ADVISORY)** — `eval/perf_gate.py` (tok/s + TTFT, baseline
  15% threshold, never invents baselines), `eval/coherence_gate.py`,
  `eval/tool_result_grader.py`. CI `eval` job runs advisory (non-blocking).
- **Error solutions expanded** — 6 → 12 HTTP status codes (added
  400/401/403/404/408/502) with actionable fix suggestions.
- **Weighted round-robin cluster router** — `ServerConfig.cluster_weights`
  (maps `host:port` → weight) activates an nginx-style smooth weighted
  round-robin dispatcher alongside the existing least-loaded LB. Routes
  proportionally to declared capacity (e.g. one Max + one Pro instance).
  `GET /v1/cluster/route` exposes backend health + weights. OPT-IN: empty
  `cluster_weights` → weighted routing inactive, least-loaded path unchanged.
- **Ablations isolation zone** — `fusion_mlx/ablations/` directory +
  `load_ablation(name)` loader. Experimental/falsified code env-gated OFF
  by default (`FUSION_ABLATION_<NAME>=1` to enable), keeps trunk clean of
  experiment corpses. See `fusion_mlx/ablations/README.md`.
- **CI test sharding by modality** — the single Python-version test matrix
  is replaced by 6 modality shards (`core`/`llm`/`modal`/`infra`/`exp`/
  `rest`) running in parallel on Python 3.12, plus a `test-versions` job
  covering 3.11 + 3.13 on the `core` shard. A pip wheel cache speeds
  install. `scripts/shard_tests.py` partitions the suite with full
  coverage (no test silently dropped).

### Changed
- **Dead code + invalid test cleanup (#0912 audit)** — removed 5 zero-reference
  prod modules (`multimodal_processor.py`, `optimizations.py`,
  `positioned_kv_cache.py`, `_signal_observability.py`,
  `mxfp4_moe_guardrail.py`, ~1,033 lines) + their 4 dedicated test files
  (~941 lines). Deleted 6 dead exception classes (`RequestNotFoundError`,
  `BatchingError`, `PreemptionError`, `TokenizerError`, `CloudRoutingError`,
  `MCPToolExecutionError`) and 4 dead config fields (`mid_prefill_save_interval`,
  `admin_enabled`, `inference_lock`, `mcp_executor`). Removed 11 invalid test
  files (9 zero-function placeholders + all-skip + no-assert benchmark) and
  the fossil `fusion_mlx/tests/regression_fp8_quant.py`. All deletions verified
  zero references before removal; `memory_cache.py` (1,635 lines) deferred
  pending surgical split of mixed tests.

- **CI test job installs `[dev,vlm]`** — eliminates 38 Linux-mock VLM test
  failures at root (macos-14 M1 runners install real mlx + mlx_vlm wheels
  for 3.11/3.12/3.13 instead of mocking, which caused isinstance/issubclass
  on MagicMock classes to fail).

- **DFlash2 default-on via per-model settings** — `model_settings.json` now
  supports `dflash2_drafter_path` and `dflash2_block_size`. VLMBatchedEngine
  loads the DFlash2 block-diffusion drafter automatically (matching the
  existing BatchedEngine path), and the scheduler pure-decode fast path is
  fixed so self-contained spec generators (DFlash2/DSpark) drive the step
  without double-emitting scheduler tokens.
- **DFlash2 quantized draft (`dflash2_draft_bits`)** — the DFlash2 drafter is
  now quantized to 4 bits by default (official z-lab MLX quickstart config),
  configurable via `--dflash2-draft-bits {4,8}` or per-model
  `dflash2_draft_bits` (null = bf16 draft). The draft is bandwidth-bound in
  propose; 4-bit halves its weight traffic with no measurable acceptance
  loss. Measured on M5 Max / Qwen3.8-27B-4bit: draft step 18.4ms → 7.7ms,
  standalone decode 42.6 → 48.2 tok/s, server benchmark 42.31 (8bit target)
  → 46.86 (4bit target + 4bit draft) tok/s.

### Fixed
- **VLM usage performance fields null (G-6, #0912 audit P2)** — Qwen3.8-27B
  is served via `VLMBatchedEngine`, but PR #878 only stamped
  `time_to_first_token` / `model_load_duration` /
  `generation_tokens_per_second` on `BatchedEngine`. VLM `generate()` and
  `stream_generate()` constructed `GenerationOutput` without those fields →
  chat-completion usage returned `null` for all three (stream and non-stream).
  Fixed: `VLMBatchedEngine` now stamps all three on both paths (TTFT captured
  from the scheduler-stamped first output, tps computed cumulatively like
  `BatchedEngine`), and `streaming.py`'s final `StreamChunk` now carries
  `model_load_duration` so the stream `Usage` is no longer null. Verified live
  on Qwen3.8-27B-4bit: stream `ttft=0.13s, model_load=1.10s, gen_tps=3.32`;
  non-stream `ttft=0.14s, model_load=1.10s, gen_tps=1.14`.
- **model_settings.json slash/hyphen dual-key (F-4, #0912 audit P2)** — the
  same model could be stored under two divergent keys:
  `mlx-community/Qwen3.8-27B-4bit` (slash, the HF repo id returned by
  `resolve_model`) and `mlx-community--Qwen3.8-27B-4bit` (hyphen, the
  on-disk directory name the EnginePool registers entries under). Admin
  writes used the pool entry id (hyphen); serve-time lookups used the
  resolved HF repo id (slash) → the operator set TTL/pin via admin but
  serve read the other key and got defaults. Fixed:
  `ModelSettingsManager` canonicalizes every model_id key to hyphen form
  (`/` → `--`) on load (merging duplicate keys with a fail-visible ERROR
  log) and on every public read/write/profile method, so the two forms
  can never coexist. Existing corrupted files self-repair on next load.
- **API key three-source divergence (G-8/T-2, #0912 audit P0-3)** — the
  admin layer (`global_settings.auth.api_key`), module global
  (`admin/auth._api_key`), and config layer (`get_config().api_key`) could
  drift: the admin initial-setup route mutated the admin layer without
  syncing the other two, so same-machine instances recognized different
  keys → 401 with no hint about the effective key source. Fixed:
  `_get_configured_api_key` treats config as source of truth (matches boot
  priority CLI > env > settings.json); if admin layer disagrees, logs
  ERROR (fail-visible) and re-aligns admin to config. The admin
  initial-setup route now syncs all three sources on key change.
- **Strict json_schema not enforced (G-5, #0912 audit P1)** —
  `response_format: {type: json_schema, strict: true}` returned free text
  with 200 OK instead of schema-conformant JSON. Root cause:
  `resolve_vocab_size` (utils/tokenizer.py) only checked `model.config` and
  `model.vocab_size`, but recent mlx-lm `Model` objects expose neither —
  config lives on `model.args` (a `ModelArgs` dataclass with `vocab_size`).
  The engine already read `model.args` for `model_type` but the vocab
  resolver did not. Effect: `_compile_grammar_for_request` created an
  llguidance LLMatcher with `vocab_size=None` → chat.py skipped R12-4
  post-gen validation (`compiled_grammar is not None`) → scheduler's
  `GrammarConstraintProcessor` also got None → logged "Cannot determine
  vocab_size; skipping grammar constraint" and did NOT attach the logits
  processor. Net: grammar compiled but never applied. Fixed: resolver
  falls back to `model.args.vocab_size` + handles dict configs properly.
  Verified live: Qwen3-0.6B strict json_schema now returns valid JSON
  matching the schema.
- **`/v1/completions` returned chat shape not text shape (G-1, #0912 audit P2)** —
  the legacy text-completion endpoint wrapped the prompt into a chat message,
  ran it through the chat path, and returned the `ChatCompletionResponse`
  envelope (`choices[0].message.content`, `object: chat.completion`) directly.
  OpenAI SDK clients reading `choices[0].text` got `None`. Fixed: single
  message→text mapping — non-stream remaps to `CompletionResponse`
  (`choices[0].text`, `object: text_completion`, context-budget
  `JSONResponse` wrapper preserved); stream rewrites chat SSE chunks
  (`choices[0].delta.content`) to completion SSE (`choices[0].text`).
- **Non-stream reasoning_content always None (G-4, #0912 audit P2)** —
  `/v1/chat/completions` (non-stream) returned `reasoning_content: null` for
  engine-separated reasoning (Qwen3 chat-template-injected thinking). The
  engine's `_apply_reasoning_parser` stripped the thinking trace out of
  `gen.text` but discarded the extracted reasoning instead of attaching it,
  so the adapter's generic tag parser then found no tags in the cleaned text
  and dropped the trace entirely. `GenerationOutput` now carries a
  `reasoning_content` field populated by the parser; `_gen_to_internal`
  propagates it and `format_response` surfaces it (falling back to tag-based
  extraction only when the engine did not separate). Streaming was already
  wired; this is the non-stream parity fix.
- **Non-stream chat 500 with unrecognized params** —
  `/v1/chat/completions` (non-stream) returned 500 with
  `UnboundLocalError: cannot access local variable 'JSONResponse'` when the
  request carried top-level params not in the OpenAI spec (e.g.
  `enable_thinking`, common from Claude Code/Ollama clients) AND the response
  cache took the MISS path. `JSONResponse` was imported only inside three
  conditional blocks, so Python treated it as an unbound local at the
  post-dispatch `isinstance(result, JSONResponse)` line. Fixed with one
  unconditional import at the top of the route handler.
- **TTS kitten-tts crash (G-7, #0912 audit P1)** — `/v1/audio/speech` against
  `mlx-community/kitten-tts-nano-0.8` returned 500. Two stacked root causes:
  (1) fusion-mlx passed the Kokoro default voice `af_heart` to every TTS
  family; kitten_tts only has `expr-voice-N-*`, so mlx_audio raised
  `ValueError` in `_prepare_inputs`. `TTSEngine` now introspects the loaded
  model's `voices`/`voice_aliases` and falls back to the first available
  voice with a loud warning instead of crashing. (2) `mlx-audio==0.4.4` had a
  kitten_tts forward-pass `broadcast_shapes` bug (all voices crashed); bumped
  to `0.5.3` which fixes it. The `[audio]` extra now also pins
  `phonemizer-fork` (kitten_tts phonemizer), `misaki[en]` (Kokoro text
  processing, new in 0.5.x), and `espeakng-loader` (misaki/espeak non-English
  path) — all omitted by mlx-audio's `[tts]` extra. Verified live: Kokoro +
  kitten-tts both synthesize correctly.
- **Ollama `/api/chat` + `/api/generate` returned 500 (#0912 audit P0-1)** —
  the `Message` refactor dropped the `SystemMessage`/`UserMessage` aliases that
  `ollama_routes._call_openai_chat` deferred-imports, so every non-streaming
  Ollama request hit `ImportError` → 500. Aliases restored
  (`SystemMessage = Message`, `UserMessage = Message`). A second crash
  (`'JSONResponse' object has no attribute 'choices'`) occurred because
  `_run_chat` returns a `JSONResponse` (not `ChatCompletionResponse`) when
  context-budget headers are set; `_call_openai_chat` now unwraps it. Route
  import smoke test added to prevent recurrence.
- **`usage.time_to_first_token` + `usage.model_load_duration` were null
  (#0912 audit G-6)** — the non-streaming chat path dropped both fields: the
  `RequestOutputCollector._merge_outputs` rebuild omitted `time_to_first_token`,
  and `BatchedEngine.generate` never set `model_load_duration`. Now propagated
  end-to-end: scheduler sets TTFT on `RequestOutput`, collector preserves it
  through merge, engine stamps `model_load_duration`, adapter fills `Usage`.
- **DFlash2 spec sessions crashed with "There is no Stream(gpu, N) in
  current thread"** — the DFlash2 runtime (which carries its own target +
  draft weight copies) was loaded on the shared io executor; MLX binds
  arrays to the loading thread's stream, so weights landed on an io-worker's
  thread-local stream while spec steps run on the engine's mlx executor
  thread, and every spec step failed back to baseline decode (#411 pattern).
  The runtime now loads on the engine's single-worker mlx executor — the
  same thread that runs scheduler steps. Fixes spec decode silently
  degrading to ~24 tok/s after boot-order-dependent stream mismatches.
- **`/health/ready` regression killed multi-model boots** — R-17 (#811)
  required `loaded_model_count > 0` for readiness, but multi-model
  (`--model-dir`) mode lazy-loads engines on first request, so zero loaded
  models at boot is a normal steady state. The check made `/health/ready`
  return 503 forever on a fresh multi-model boot, so `start.sh`
  `wait_healthy` timed out and R-16 killed the healthy main program.
  Readiness now gates on pool existence + preloading flag + dead-engine
  (OP-7) status only.
- **0907 product audit P1-P6 remediation** — 39 of 41 findings fixed across
  six dimensions (security/architecture/performance/fault-tolerance/ops/
  function). Highlights: admin canvas API routes now require admin auth
  (SEC-P1-1); async video/SSRF routes no longer block the event loop
  (PERF-P1-1/P1-2); failed-request counter + latency histograms now exposed
  in `/metrics` (OPS-P2-1/P2-2); KV-cache dtype gauge resolves the active
  quantization instead of hardcoding bf16 (OPS-P3-3); `start.sh` honors the
  configured log level; diagnostic `print()`s in `cli_serve.py` route through
  the logger so they land in `server.log`; `DiffusionRadixCache` detects
  single-thread-contract violations loudly; silent `except: pass` blocks in
  GUI shutdown / MLLM eviction / diffusion classification / `_clone_tensor`
  now log at WARNING (fail-visible); `is_safe_url` rejects non-http(s)
  schemes; admin preset URLs use HTTPS; `skip_api_key_verification` bypasses
  emit an unmissable periodic WARNING; `settings.json` parse errors and
  known type/enum mismatches now warn instead of falling back silently; file
  log retention is configurable via `FUSION_LOG_RETENTION_DAYS` /
  `logging.retention_days`; VLM MTP batch step is O(n) via a uid set instead
  of O(n*m); distributed shard `sync_weights` documents inline-only with a
  clear error. P2 #13/#14 (MoE shared-cache materialization) remain
  env-gated OFF per the audit's "可后置" (deferrable) marking.
- **OPS-P4-6 / OPS-P4-7 (#0907 audit): SIGHUP hot-reload + config schema.**
  New `fusion_mlx/config_schema.py` provides a Pydantic `SettingsSchema`
  validating the safe reloadable subset of `settings.json` (log level, idle
  timeout, memory guard tier/ceiling, prefill guard, chunked prefill,
  route-guard toggles); bad types/enums now raise instead of silently
  falling back. `POST /v1/config/reload` (admin-auth-gated) and a SIGHUP
  signal handler re-read `settings.json`, validate it, and apply the
  reloadable subset at runtime via the existing `_apply_*_runtime` helpers
  — no restart, no model reload. Restart-needed fields (host, port,
  max_concurrent_requests, model_dirs) are logged as `not_applied`.
  `ProcessMemoryEnforcer` gains a `set_reloaded_idle_timeout()` entry point
  so idle-timeout reload takes effect in flat-Settings mode. Duplicate
  bare `except: pass` in `admin/models_route.py` `_read_settings_json`
  fixed to fail visibly.
- **FUNC-P4-7 (#0907 audit): shrink Rapid-MLX test-debt quarantine.**
  Strict re-triage of all 118 quarantined test modules (corrected a classifier
  bug where `xfailed` was mistaken for `failed`): 2 modules un-quarantined
  after confirming their passing tests exercise real prod code —
  `test_suffix_decoding.py` (14 real Drafter/Stats/Validation tests against
  `fusion_mlx.speculative.suffix_decoding`; 6 xfail document the removed
  `_install_suffix_decoding` install-hook) and `test_responses_sse_event_order.py`
  (3 real Responses SSE event-order tests against the live
  `routes_internal/responses` router). CI-active collection rose ~14199 →
  ~14222. The previously-referenced but missing `tests/unit/DEBT_FATES.md` is
  created with the real per-file fates (2 RESCUED / 106 KEEP_QUARANTINED /
  6 EMPTY / 2 TIMEOUT) and the false-coverage rule (a shim-driven green test
  stays quarantined — `test_dense_sampler_fastpath.py` and
  `test_request_time_alias_resolution.py` kept quarantined despite green runs).
  Quarantine roster corrected from the stale aspirational "247 excluded" to
  the real 116.

## [0.9.2] — 2026-09-07

### Fixed
- **#843: FLUX.1-dev model discovery** — the HF-cache compatibility
  heuristic `_is_hf_cache_mlx_compatible` rejected the canonical layout of
  raw diffusers repos (`black-forest-labs/FLUX.1-dev` and similar), because
  weights live in `transformer/`, `vae/` component subdirs, not as root
  `model*.safetensors`. The LLM-centric glob gate treated the repo as
  unloadable. A new accept block reads `model_index.json` and accepts the
  entry when `_class_name` is a known `DIFFUSERS_PIPELINE_TASKS` pipeline
  (e.g. `FluxPipeline`), which the mflux / mlx-video backends load natively.
  Corrupt or unknown-pipeline `model_index.json` falls through safely to the
  existing glob gate. (3 headless tests; no real model.)

## [0.9.1] — 2026-09-07

### Added
- **#803: DSA shared-expert activation cache** — DeepSeek-V3.2/GLM-MoE-DSA
  and DeepSeek-V4 MoE layers run a shared-expert MLP on every token every
  layer. The shared expert is token-determined (not routed), so within a
  single layer call two identical input rows yield an identical activation;
  recomputing the second is pure waste. A new opt-in cache
  (`FUSION_MOE_SHARED_CACHE=1`, default OFF) dedups shared-expert
  activations by exact input-row content and reuses the cached activation
  for repeats, with zero output drift (exact keys → bit-identical reuse).
  Per-layer hit rate is exposed at `/metrics` as
  `fusion_mlx_moe_shared_cache_*`. Scope is deliberately intra-call
  (one layer, one forward): cross-layer and cross-forward reuse are
  semantically invalid (each layer has its own shared-expert weights;
  hidden state evolves). The win is bounded to batches with duplicate
  input rows; the logged hit rate makes the real benefit observable
  rather than assumed. The MLA latent-KV half of #803 is already
  satisfied — the `glm_moe_dsa` patch stores the compressed latent KV
  (`[B,1,K,512]`), not the expanded head dims, via `cache[0].update_and_fetch`.
  Real-model memory/throughput delta and a `memory` benchmark entry on
  bench.dpdns.org remain deferred (need DeepSeek weights on disk). (13
  headless tests; no real model.)

## [0.9.0] — 2026-09-07

### Added
- **#801: resumable streaming** — `POST /v1/stream` starts a generation
  whose output survives the originating connection, and `GET
  /v1/streams/lookup?session_id=...` resumes it across a new connection.
  A background producer task drives the same SSE formatting path as the
  normal `/v1/chat/completions` stream and appends chunks to a
  process-local `StreamSession`; a dropped client (crash, network drop,
  proxy timeout) reconnects via lookup and receives the full generated
  text. Sessions expire after 1h. Intended for long-form generation
  (code, reports) where a dropped connection should not lose minutes of
  output. (8 tests; no real model.)
- **#805: slim default install + `[full]` meta-extra** — a bare
  `pip install fusion-mlx` now installs only the text-LM serving path (~300 MB
  lighter): mlx, mlx-lm, fastapi, uvicorn, pydantic, httpx. Vision (VLM),
  audio, image, video, embeddings, dflash, and document ingestion moved to
  **optional extras**. `pip install "fusion-mlx[full]"` reproduces the
  pre-v0.8.82 all-deps install; single modalities stay installable standalone
  (`[vlm]`, `[embeddings]`, `[audio]`, `[image]`, `[video]`, `[vision]`,
  `[dflash]`, `[document]`). The server boots on a slim install; absent
  modality routes fail visibly with an install hint. All heavy imports were
  already function-scope lazy (verified by `tests/unit/test_slim_boot_805.py`).
- **#802: speculative-decoding accept-rate metrics** — `/metrics` now
  emits `fusion_mlx_spec_decode_accepted_total`,
  `fusion_mlx_spec_decode_drafted_total`, and
  `fusion_mlx_spec_decode_accept_rate` per strategy (`dflash2`,
  `dspark`) so an operator can tell whether `--enable-dspark` /
  `--enable-dflash2` is actually helping. MTP surfaces round + park
  counters (`fusion_mlx_spec_decode_rounds_total`,
  `fusion_mlx_spec_decode_park_rounds_total`).
- **#826/#827: LTX-2.5 / ltx2 per-request pipeline selection** — `POST
  /v1/videos/generate` now accepts a `pipeline` field (`"distilled"` default
  vs `"dev"` multi-step, non-distilled). The `dev` transformer weights
  (`transformer-dev.safetensors`) must exist in the model repo. Lets a caller
  A/B distilled vs dev without reloading; legacy `ltx2` backend gains the
  same override for `PipelineType.DEV` / `DEV_TWO_STAGE_HQ`. Fixes broken
  image-to-video quality on `dgrauet/ltx-2.5-mlx-q8`/`-q4`.
- **#811: config-driven multi-instance load balancing** — OPT-IN. When
  `cluster_lb_enabled` is set in `ServerConfig` (or via the config file),
  the server bootstraps `cluster_peers` (a list of `host:port` or full
  URLs) into the process-local `NodeRegistry` and starts an HTTP `/health`
  heartbeat monitor — activating the previously-dormant cluster self-heal
  layer (registry + health monitor + least-loaded load balancer + failover
  router) for a single-host, multi-port deployment (N instances behind one
  logical endpoint) without requiring a separate fusion-gateway process.
  Dead peers are marked and evicted after `cluster_lb_health_max_missed`
  consecutive heartbeat failures; a later successful beat revives them.
  Non-streaming forwarded requests retry on the next healthy peer;
  streaming requests do not retry (partial output is preserved, not
  duplicated). Off by default — single-instance behavior is unchanged.
  (16 tests, all headless; no real server needed.)
- **#804: PEP 740 build provenance attestation (scaffold)** — the
  `publish` GitHub Actions workflow now sets `attest: true` on
  `pypa/gh-action-pypi-publish`, so each wheel/sdist uploaded to PyPI is
  signed with keyless Sigstore (OIDC-backed, no long-lived key) and gets
  a PEP 740 attestation binding the artifact's SHA256 to the workflow
  run that built it. A downstream user can verify provenance with
  `sigstore verify` (documented in README "Supply-chain verification").
  The homebrew-tap path stays SHA256-only (it references a PyPI wheel).
  Full end-to-end verification requires a real tagged release through
  CI; the attestation path is staged but not yet exercised on a
  published artifact.
- **#806: homebrew-core inclusion guide** — added
  `homebrew-tap/CORE_SUBMISSION.md`: a maintainer playbook for the external
  PR to `Homebrew/homebrew-core` (out of this repo's scope to file directly).
  Includes a homebrew-core-ready formula template (PyPI sdist source, livecheck
  for `brew bump-formula-pr`, Apple-Silicon-only `depends_on arch: :arm64`),
  the acceptance-criteria checklist, the blocker list (needs the next tagged
  release to mint a verifiable PEP 740 attestation per #804), and the
  submission + post-acceptance bump steps. The existing tap formula
  (`homebrew-tap/Formula/fusion-mlx.rb`) is unchanged and remains the
  `brew tap dahai80/fusion-mlx` install path.

### 0907 product audit
- **#0907 audit: 6-dimension enterprise-readiness audit** —
  full report at `audit/fusion-mlx-audit-result-product-0907.md`
  (verdict: v0.8.82 single-node Beta, not enterprise-publishable).
  P1 19/19 + P2 33/33 fixed, P3 code-level fixes done, 46 unit tests.
  - **FC-9 rerank `max_chunks_per_doc` now 400** — accepted for
    Cohere/Jina compat but chunked rerank unimplemented; a request now
    fails visibly instead of silently serving an unchunked single pass.
  - **FC-10 transcription `response_format` limited to `json`** —
    `srt`/`vtt`/`verbose_json`/`text` now 400 instead of silently
    returning JSON to a subtitle/caption workflow.
  - **OP-7 `/readyz` fails 503 on dead engine** — a loaded-but-dead
    engine (circuit-breaker trip) now makes readiness not-ready so a
    k8s readiness probe stops routing traffic to a broken instance.
  - **OP-16 route-guard 403s now metric-tracked** —
    `route_guard_rejected_total` + per-reason breakdown in
    `/metrics` (`degradation_metrics.py`), so operators can alert on
    reject rate (misconfigured gateway token / direct-port probe).
  - Also closed as already-fixed (stale-audit): EF-6/EF-11/EF-12/OP-15/
    AS-15/PB-8/EF-8/PB-9; accepted/doc-only: PB-11/PB-13/PB-14/
    AS-8/9/10/AS-14/OP-11; deferred feature work: FC-11/FC-12/EF-7/
    EF-16/OP-4/6/10/12/13 — see report appendix B.

### Security
- **#811 audit: 0906 adversarial architecture audit, batch 3 + 4** —
  P0/P2/P3 fixes from the second-round audit
  (`audit/fusion-mlx-audit-result-0906.md`):
  - **R-1 VLM MTP flush failure dropped requests (P0)** — when a batched
    VLM MTP prefill or generator setup crashed, queued requests were
    deleted from the pending queue but never failed, so `generate()`
    awaited a `finished_event` that was never set and the client hung
    forever. Both failure sites now push a terminal `RequestOutput`
    (`finish_reason="error"`) via `_vlm_mtp_fail_queue`, merged into the
    step output, so the client sees the failure instead of hanging.
  - **CS-4/CS-5/CS-6 caches keyed on weight path/alias, not content
    revision** — paged/prefix/boundary caches keyed on the weight *path*
    and the response cache keyed on the request *alias*; in-place weight
    or LoRA overwrite at the same path silently served stale KV/cached
    responses. New `cache/model_fingerprint.py` folds a cheap
    filesystem signature (weight-file sizes + max mtime) into the cache
    key at the single-source chokepoints, with a raw-path fallback to
    avoid regression on non-weight dirs.
  - **EH-5 tool-call parse failure silently degraded to plain text** —
    `parse_tool_calls` returned `None` for both "no markers" and "parse
    failed"; 14 callers used a truthy check so a parse failure looked
    like a no-tool response with no signal. Non-stream and stream paths
    now emit a WARNING naming the failure mode; the client-facing
    fail-signal refactor is tracked separately.
  - **EH-7 metrics/telemetry errors permanently silent** — the `_safe`
    decorator and `server_metrics` recorders swallowed all exceptions at
    DEBUG (invisible by default). A per-function one-shot WARNING now
    surfaces a persistent recorder bug once.
  - **RC-5 HTTP connection pool had no global cap** — every outbound
    httpx client used the default `Limits` with a new client per call,
    so concurrent bursts could open hundreds of sockets. New
    `_http_limits.py` provides an env-overridable bounded limit
    (`FUSION_HTTP_MAX_CONNECTIONS`/`FUSION_HTTP_MAX_KEEPALIVE`/
    `FUSION_HTTP_KEEPALIVE_EXPIRY`, defaults 64/16/5s) applied at the
    runtime fetch sites.

### Fixed
- **R-4 admission underestimated in-flight chunked-prefill (P2)** — the
  admission pause gate and token-budget guard ignored `self.prefilling`,
  so a backlog of in-flight prefill chunks could bypass both and trigger
  Metal OOM. Both guards now count `self.prefilling`.
- **RC-3 engine_cores dict leak on non-`unload_model` unloads** — paths
  that detached an engine without going through `unload_model` left a
  stale entry in `engine_cores`. Added an `on_engine_detached` callback
  fired after `entry.engine = None`, registered to pop the core.
- **MCP command whitelist rejected versioned interpreters** — a venv
  `sys.executable` named `python3.12` was rejected (whitelist only had
  `python`/`python3`). `validate_command` now treats `python3.NN` as a
  `python3` alias.


## [0.8.81] — 2026-09-06

### Security
- **#811 audit: 0906 adversarial architecture audit, batch 1 + 2** —
  independent critical architecture audit (report at
  `audit/fusion-mlx-audit-result-0906.md`) covering module boundaries,
  cache strategy, error handling, resource control, and multi-node
  concurrency. Batch 1 + 2 P0/P1 fixes landed:
  - **A-1/A-2 silent KV cache corruption** — `BlockAwarePrefixCache`
    held an independent `_prefix_index` with no block-freed callback, so
    a freed/realloced paged block silently served wrong KV. Registered
    `_on_block_freed` + reverse index; `PagedCacheManager.clear()` now
    fires invalidation for every allocated block before rebuild.
  - **A-10 dead cache lock** — `_cache_lock` was an `asyncio.Lock`
    defined but never acquired. Switched to `threading.Lock` guarding
    all index reads/writes.
  - **R-3 hung video generation permanently blocks all video** — a
    single hung video pipeline (infinite MLX loop, deadlock) on the
    `max_workers=1` executor cannot be cancelled from Python, so every
    subsequent video request queued and timed out until process restart.
    A poisoned-executor registry now fast-fails later requests with a
    loud "restart required" error and swaps in a fresh worker thread.
  - **R-7 KV eviction fast path dead** — `_evict_kv_cache` imported a
    non-existent top-level `mx`, swallowed by `except Exception`, so
    Phase-1 KV-only eviction never fired; memory pressure jumped
    straight to ~20s full unload. Now uses the module-level alias.
  - **R-13 unauthenticated reasoning endpoint** — `/v1/reasoning`
    bypassed auth + rate limit. Now requires `verify_api_key` +
    `check_rate_limit`.
  - **P0-5 CloudRouter startup TypeError** — `CloudRouter(cloud_model=...)`
    was constructed without the required positional `cloud_model`, so
    `--cloud-router` crashed on boot. New `--cloud-model` CLI flag +
    `FUSION_CLOUD_MODEL` env; missing value now fails visibly with
    guidance instead of a stack trace.
  - **R-1 watchdog parent leak on stop** — `do_stop` killed the serve
    child but left the `start.sh --watchdog` parent orphaned. Now
    explicitly SIGTERM/SIGKILL the watchdog parent.
  - **R-2 non-atomic weight conversion** — `migrate convert` wrote
    `config.json` + `model.safetensors` directly to the final path; a
    crash left a half-written model that `mlx_lm.load` silently accepted
    as valid. Now builds in a `.tmp.<pid>` tree and `os.rename` swaps
    on success, with `fsync` on the weight file.
  See `audit/fusion-mlx-audit-result-0906.md` "修复状态" for the full
  per-defect breakdown and the remaining batch-3 backlog.

### Fixed
- **#811 audit: 0906 architecture audit, batch 3** — runtime P1 fixes
  (R-6/R-9..R-11/R-18/R-20..R-27). Report at
  `audit/fusion-mlx-audit-result-0906.md`.
  - **R-6 use-after-stop unload race** — `unload_engine_async` deferred
    teardown on a phantom active-request count (a leaked decrement left
    `has_active_requests()` true with no live consumer), so a model could
    be unloaded while a real lease still held it, *or* never unload at all.
    Deferral now keys only on `entry.in_use > 0` (a real lease); a phantom
    count (in_use==0) proceeds to teardown + activity-counter reset.
  - **R-9/R-10/R-11 memory enforcer hardening** — unrecoverable pressure
    (post-eviction still over hard limit) now flips a `draining` flag so
    `/health/ready` returns 503 (fail visibly, rely on macOS jetsam no
    more); eviction cooldown (`_EVICT_COOLDOWN_SECONDS`) stops LRU
    thrash; eviction candidates exclude pinned models.
  - **R-18 cloud retry misclassification** — `CloudRouter` retried 4xx
    client errors, wasting quota. Now retries only transient
    (5xx/timeout/conn-error); 4xx fails fast.
  - **R-20 ShardManager concurrency** — shard bookkeeping now guarded by
    a `threading.RLock`.
  - **R-21 chunked-prefill no fallback** — a bad/spec prefill input that
    broke chunked prefill OOM'd with no recourse. Now auto-falls back to
    inline prefill; new escape hatch `FUSION_FORCE_INLINE_PREFILL=1`
    forces inline prefill entirely.
  - **R-22 model-load executor leak** — the `_model_load_executor`
    thread pool was never shut down, leaking threads over a long-running
    multi-model server. Lifecycle now bounded with explicit shutdown.
  - **R-23 hung client on engine-loop failure** — `fail_all_requests`
    only reported scheduler-queue rids, so a rid sitting in
    `_active_contexts` (race during add_request insert) never got an
    error output and its `finished_event` stayed unset → `generate()`
    hung forever. New `_fail_unchanged_contexts` sweep pushes an
    `finish_reason="error"` output + sets the event in all three
    engine-loop error branches (circuit-breaker/Exception/BaseException).
  - **R-24 vendored MTP wrong-distribution logprobs** — at a speculative
    reject position the token is sampled from the *residual*
    distribution, but the yielded logprob came from the target
    distribution. Downstream calibration/eval was silently wrong. The
    non-greedy reject now yields the logprob of the residual
    distribution the token was actually drawn from.
  - **R-25 no graceful degradation on draft-model failure** — a buggy
    draft model (operator-supplied via `--dspark-drafter-path`) threw on
    `draft_block`/`_step_mtp_chain` → HTTP 500 for *every* request, with
    the base model never carrying on alone. Both are now wrapped:
    failure logs a WARNING and degrades to base-only decode that round.
  - **R-26 silent LLaMA fallback for unknown arch in migrate** —
    `build_weight_map` fell back to LLaMA naming rules for any unknown
    `template.family`, producing a weight map that *looked* valid but
    misbound tensors → a garbage/crashing converted model. Unknown
    families now raise `ValueError` (caught by the converter into a
    visible `ConvertResult.error`).
  - **R-27 silent parser-config skip for unknown arch** —
    `detect_model_config` returns `None` for unrecognized models and
    callers treated that as "skip", leaving `tool-call-parser` /
    `reasoning-parser` unset. The server came up serving a model whose
    tool calls silently returned empty `tool_calls` and whose reasoning
    tags were never separated — reads as "the model got dumber". Boot
    now emits a WARNING naming the model and the explicit
    `--tool-call-parser`/`--reasoning-parser` flags to pass.
  See `audit/fusion-mlx-audit-result-0906.md` "修复状态（批次 3）" for
  the per-defect breakdown.

### Security
- **#342-#346 audit: adversarial review P0-P3 hardening batch** — full
  adversarial reverse-engineering audit (audit report at
  `audit/fusion-mlx-0905.md`) found 5 P0 + 11 P1 + 10 P2 + 5 P3 defects.
  All fixed. Headline fixes:
  - **P0-1 silent KV corruption** — radix trie indexed paged block_ids as
    stable handles, but `PagedCacheManager` can free/realloc any ref-0
    block_id; reuse returned the wrong KV with no error. Registered an
    eviction callback so `free_block`/evict detaches the trie node and
    fetch treats a detached node as a miss.
  - **P0-4 SIGTERM no-op** — graceful shutdown (drain, persistence,
    telemetry) was skipped; every stop was effectively SIGKILL. SIGTERM
    now triggers the full drain/shutdown path.
  - **P0-2 engine loop `Exception` not `BaseException`** — in-flight
    requests hung on SIGINT/KeyboardInterrupt. Loop now catches
    `BaseException`.
  - **P0-3 add_request abort race**, **P0-5 `has_active_requests` wrong
    attribute** — both closed.
  - **P1-11 remote unauth OOM DoS** — single oversized request could OOM
    the server and all co-located tenants. Body-limit middleware now
    enforces a hard cap before parsing.
  - **P2-6 CORS** — legacy `_create_app` set `allow_credentials=True`
    with wildcard `["*"]` (spec violation). Routed through
    `_resolve_cors_credentials`.
  - **P2-8 ThreadPoolExecutor leak** — `BatchedEngine.start()` registered
    the model-load executor as immortal so a partial-start failure no
    longer orphans the MLX-bound thread pool.
  - **P3-1 orphaned chain descendants** — `CacheBlock.parent_hash` +
    cascade eviction reclaim memory the LRU would otherwise hold until
    it noticed.
  - **P3-2 queue cap** — `add_request` now backpressures on
    `waiting + prefilling + running`, not `waiting` alone.
  - **P3-3 prefill eviction lock** — `_evict_idle_lru_for_prefill`
    releases the pool lock before the unload settle so `get_engine` is
    not blocked.
  - **P3-4 rate-limit behind proxy** — new `FUSION_TRUSTED_PROXIES` env
    (comma-separated CIDRs) makes the rate limiter walk `X-Forwarded-For`
    for the real client IP instead of collapsing a co-located /24 into
    one bucket. XFF is ignored unless the env is set.
  - **P3-5 model-not-found info leak** — `ModelNotFoundError` now returns
    a generic message to unauthenticated callers; full exception is
    logged server-side. Set `FUSION_REVEAL_MODEL_LIST=1` to restore the
    verbose message for dev/debug.
  See `audit/fusion-mlx-0905.md` "Fix status" for the full per-defect
  breakdown.

### Fixed
- **#807 RadixPrefixCache: KV tensor storage non-functional** — the radix
  prefix cache (`FUSION_MLX_PREFIX_CACHE=radix`) built a token-id trie and
  allocated paged block metadata but never persisted KV tensor data, so
  prefix reuse could not skip prefill (0% TTFT reduction). `store_cache`
  now delegates KV persistence (tensor-slice extraction + SSD save) to a
  composed `BlockAwarePrefixCache` over the same `PagedCacheManager`, and
  indexes the returned block_ids into the radix trie; `reconstruct_cache`,
  `preload_blocks`, `release_cache`, `fork_cache`, `clear` likewise
  delegate. After the fix, radix cuts TTFT 19.1 s → 11.3 s (Δ=40.8%),
  clearing the PRD Δ≥30% target (was -3.1%).
- **#808 ltx2_5: str-root crash in layout detection** —
  `detect_layout`/`is_flat_layout`/`is_mlx_community_layout` called
  `root / "..."` with `root` a `str`, raising `TypeError`. Added
  `Path(root)` coercion at each entry point.
- **#809 mcp test fixture: python not in PATH** — `test_mcp_manager.py`
  used `"command": "python"` which is absent on macOS default PATH,
  triggering `MCPSecurityError`. Replaced with `sys.executable`.
- **runtime/cache: un-awaited coroutine in prefix-cache load/save** —
  `_get_engine` called the async `EnginePool.get_engine` without `await`,
  so `load_prefix_cache_from_disk`/`save_prefix_cache_to_disk` resolved to
  a coroutine and silently no-op'd ("'coroutine' object has no attribute
  'load_cache_from_disk'"). Made `_get_engine`,
  `load_prefix_cache_from_disk`, `save_prefix_cache_to_disk` async and
  awaited them in the `server.py` lifespan. Tests updated to `AsyncMock`.
- **RadixPrefixCache: missing interface methods** — the radix prefix
  cache (`FUSION_MLX_PREFIX_CACHE=radix`) crashed scheduler/runtime init
  with AttributeError for `expected_num_layers`,
  `set_paged_ssd_cache_manager`, `set_cold_restore_callback`,
  `preload_blocks`, `reconstruct_cache`, `get_stats_dict`, `clear`,
  `__len__`. Implemented (delegating to the composed BlockAware instance).

### Added
- **Phase C Δ-bench harnesses** — `scripts/bench_phase_c_moe_ffn.py`
  (MoE FFN fusion viability, fused-vs-unfused matmul floor) and
  `scripts/bench_radix_vs_baseline.py` (radix vs hash-baseline prefix
  cache TTFT). Consolidated report in
  `benchmarks/reports/delta/DELTA_REPORT.md`. PRD targets: w4a8, moe_ffn,
  and radix all MET.

### Security (audit batch 3 — P1 surgical mitigations + image-gen)
- **#817: chunked-prefill bypassed admission cap → idle-burst OOM** —
  the admission gate `len(self.running) < max_num_seqs` ignored requests
  mid-chunked-prefill (they live in `self.prefilling`, never `running`),
  so an idle engine admitted an unlimited burst of long prompts and OOM'd.
  Gate now counts prefilling via `_num_admitted_requests()`.
- **#818: priority scheduling was silent dead code** —
  `SchedulingPolicy.PRIORITY` + `Request.priority` were never consulted
  (admission pops FIFO); a PRIORITY config silently behaved as FCFS.
  Now warns at Scheduler init so operators don't rely on non-existent
  ordering. Field retained for a future real implementation.
- **#819: no concurrent-load cap → load-storm OOM** — `is_loading` only
  serialized same-model loads; distinct models loaded concurrently.
  Added a global `asyncio.Semaphore` (`FUSION_MAX_CONCURRENT_LOADS`,
  default 1 = serial) wrapping `_load_engine`.
- **#821: TieredCache demote was a no-op stub** — `_simple_demote`/
  `_cow_demote` logged but never wrote KV data to the cold layer
  (`CacheBlock` holds metadata only). Demotion dropped blocks without
  persisting. Now warns once when demotion runs.
- **#822: cloud fallback had no per-request consent → silent prompt
  leak** — over-threshold prompts silently routed to a third-party
  cloud. Added `cloud_fallback_consent` (default OFF = deny) to
  `RouterConfig`; cloud fallback is now opt-in.
- **#823: image-gen steps default too low for full-diffusion DiTs** —
  a flat default of 4 under-denoised full-diffusion models (Qwen-Image
  needs ~30). Steps now resolve per-variant (`VARIANT_DEFAULT_STEPS`)
  when unset, mirroring the existing guidance=None pattern. Explicit
  client steps still win.

### Deferred (architecture rewrites, design decision needed)
- **#815 (A-3): no aggregate memory coordinator across cache layers** —
  deferred; needs a shared memory-budget authority across all cache
  layers. Tracked as design home.
- **#816 (A-4): no process isolation** — deferred; one model per
  subprocess is a foundational engine-lifecycle change. Tracked as
  design home.
- **#820 (A-9): distributed KV no cross-shard consistency** — deferred;
  needs a consistency protocol across shards. Tracked as design home.

## [0.8.80] — 2026-09-05

### Added
- **#797: Vision-language fine-tune endpoint over HTTP** — new
  `/api/fine-tune/vlm/jobs` route family (create/list/get/cancel/delete +
  SSE progress stream) driving `mlx_vlm` SFT/LoRA. `VLMFineTuneService`
  mirrors the text SFT service: singleton job queue, CRUD, stdout-pipe
  progress reader (mlx_vlm reports via `print()`, no callback), adapter
  save. Image + text input, structured text target. Blocks fusion-trainer
  #55.
- **#795: VLM GUI-agent optimization guide** — `docs/vlm-gui-agent.md`
  with recommended fast VLM (Qwen2.5-VL-3B 4bit, GUI-tuned), pinned
  residency, prefix-cache-stable request shape, `max_tokens` cap, latency
  budget, and tuning knobs for <100 ms perception→action turns.

### Changed
- **#798: Server-side KV-cache reuse (verified + documented)** —
  `BlockAwarePrefixCache` cross-request prefix reuse is on by default;
  new `tests/unit/test_kv_cache_reuse_798.py` proves shared-prefix hits,
  distinct-prefix misses, partial-block-boundary hits, and repeated
  reuse. Documented in `docs/configuration.md` (Prefix Cache) with the
  `FUSION_MLX_PREFIX_CACHE=radix` option.
- **#796: Concurrent multi-model Fast+Slow serving (verified +
  documented)** — `EnginePool` keeps fast + slow models resident
  concurrently; pinning + in-use lease prevent LRU eviction mid-request.
  New `tests/unit/test_concurrent_multi_model_796.py` proves residency,
  pin protection, lease blocking, and parallel acquire. Documented in
  `docs/configuration.md` (Concurrent Multi-Model Serving).


## [0.10.1] — 2026-09-19

### Added
- **#4: Phase C quantization kernels wired into the inference load path.**
  Three opt-in post-load transforms, all default OFF, force-enabled via env
  when model settings are absent:
  - `FUSION_MLX_W4A8=1` — converts `nn.Linear`/`nn.QuantizedLinear` to
    `W4A8Linear`, a 4-bit weight + int8 activation path (`w4a8_tiled_matmul`).
    MLX has no int8 MMA, so the A8 *storage/bandwidth* win is realized
    (activations held int8) but compute is fp16-accumulate; a native Metal
    kernel (`metal/w4a8_fused_matmul.metal`) is the speed path, deferred.
  - `FUSION_MLX_NVFP4_DEQUANT=1` — post-load NVFP4 (E2M1 + E4M3 block scale)
    dequant bridge to bf16, via `dequant_nvfp4_weights`. Fires only on uint8
    weights with a sibling block-scale tensor (1 per 16 elements); a no-op
    debug log on normal fp16/W4 checkpoints. Format-compatibility bridge —
    the 4-bit storage win is NOT retained at inference (blocked on upstream
    mlx#2962 for a native speed path).
  - `FUSION_MLX_FUSED_GDN=1` — registers the fused GDN (generalized divisive
    normalization) megakernel; a no-op scan unless a module declares
    `_is_gdn` (no in-repo model consumes standalone GDN today).

## [0.8.79] - 2026-09-04

### Fixed
- **#792: LTX-2.5 Gemma4-12b text-encoder `k_proj` reshape crash.** The
  default `TextConfig` left `attention_k_eq_v=False`, so the 8
  `full_attention` layers (5/11/.../47) expected `k_proj=4096`
  (8 heads * 512), but the checkpoint ships `k_proj=512` (1 * 512, v
  reuses k). The reshape raised `ValueError`. `_build_default_text_config()`
  now sets `attention_k_eq_v=True`, an explicit `layer_types` list
  (5 sliding + 1 full repeated 8 times = 48), and `rope_parameters`
  (full: theta=1e6, proportional, partial_rotary=0.25; sliding:
  theta=1e4, default). The stale issue assumption ("all layers
  full_attention") was wrong — the real root cause was the missing
  `attention_k_eq_v` flag.
- **#786: LTX-2.5 `mlx-community` flat-layout support.** The
  `mlx-community/ltx-2.5-mlx-q8` repos use a distinct layout: root
  `config.json` with `model_type=AudioVideo` + `model_version=2.5.0`
  (no `split_model.json`, no `diffusion_models/`), VAE files without
  the `_conv` suffix, spatial upscaler `v1_1`, a sharded text encoder
  sub-directory `gemma4-12b-ltx-v1/model-*.safetensors` (keys prefixed
  `language_model.model.*`), and the aggregate projection in a separate
  `connector.safetensors` (`connector.text_embedding_projection.*`).
  `detect_layout()` returns `"mlxcomm"` for this layout;
  `is_split_layout()` now covers both `flat` and `mlxcomm`;
  `resolve_component()` maps to the correct file names and raises a
  clear `ValueError` for the transformer (it lives in a separate dit
  repo and must be passed explicitly). `load_text_encoder()` gains a
  `projection_weights_path` argument, multi-shard directory loading
  (`_load_sharded_weights` via `model.safetensors.index.json`), and
  connector-projection extraction (`_load_connector_projection`).
  `generate.py` computes the connector path once and feeds it to both
  the text encoder and the transformer; `ltx2_5_model.from_pretrained`
  filters `text_embedding_projection` keys out of the connector merge
  so they do not trip the transformer strict-load.

## [0.8.78] - 2026-09-04

### Added
- **Per-request telemetry wiring (prod-visible).** `emit.request()` is
  wired into the non-streaming OpenAI chat-completion path
  (`openai_routes._run_chat`, after `record_chat_session`) and the
  streaming finalize path, recording endpoint, model alias, prompt /
  completion tokens, TTFT, decode TPS, status, stream flag, tool-call
  flag, and the coherence flags (`output_degenerate`,
  `completion_empty`, `completion_abnormally_short`) plus the bucketed
  `caller_agent`. Request emits are cache-HIT bypassed and wrapped in
  telemetry-only `try/except` so an emit failure can never swallow a
  response or reach the client. Sampling gate
  (`FUSION_MLX_TELEMETRY_REQUEST_SAMPLE`, default 0.1) bounds volume.
- **Error telemetry wiring.** `emit.error(category=..., exc=...)`
  fires on lifespan startup failure (`server.py`, re-raises after
  emit) — the unprotected lifespan path now reports
  `lifespan_failure/startup`. Shutdown wiring intentionally omitted
  (lifespan has no shutdown `except` block; restructuring would violate
  surgical scope).
- **Activation milestone wiring.** `emit.activation()` fires
  once-per-install milestones on the prod surfaces: `first_inference`
  (chat completion, cli + api), `model_pull` (cli model download,
  mirror + HF tails), `first_image_generation` (image-generation
  route), `first_video_generation` (video-generation route),
  `first_dictation` (audio transcription / STT route, NOT TTS). The
  `(first_dictation, api)` surface pair was added to
  `ACTIVATION_KIND_SURFACE_PAIRS` (additive; fusion extends Rapid's
  desktop-only dictation milestone with an API-surface variant per the
  design spec). `ACTIVATION_SPEC_VERSION` unchanged at 3.
- **Prometheus metric expansion.** `/metrics` gains new families,
  each rendered defensively (zero + `logger.debug` on absent state,
  never fabricated):
  - TTFT / decode-TPS histograms (`server_metrics.Histogram`).
  - Modality counters: `video_requests`,
    `image_generation_requests`, `vision_requests`, `audio_requests`.
  - Lifespan timestamps: `process_start_epoch`,
    `process_shutdown_epoch` (omitted when absent — never 0-fabricated).
  - Queue gauges: `requests_running`, `requests_waiting`
    (via public `engine.get_stats()`).
  - Uptime + Metal: `uptime_seconds`, `metal_active_bytes`,
    `metal_cache_bytes`, `metal_peak_bytes` (Metal-guarded).
  - KV-cache checkpoint: writes / loads / bytes / evictions counters.
  - UBC eviction: `ubc_evicted_bytes_total` (via the module's own
    `render_prometheus_lines`) + eviction-pass calls / failures counters.
  - Radix diffusion cache: per-cache labeled hits / misses /
    evictions / insertions / leaf-count / bytes.
  - Paged-KV cache: total / allocated / free / shared block gauges,
    tokens-cached / cow-copies counters, and a utilization gauge
    (defensive scheduler traversal; honest zero when no pool loaded).

### Changed
- **`rapid_mlx_` metric prefix → `fusion_mlx_`.** All Prometheus metric
  names now use the `fusion_mlx_` prefix (5 renames); no Rapid-MLX
  prefix remains.

### Notes
- Families with no reachable module-level stat accessor are NOT
  rendered — fabricating counters for nonexistent state would emit
  stale zeros that look real (false-confidence). Skipped per scope
  rulings: speculative-decode cumulative metrics (instance state on
  `scheduler._spec_decode_state`, not reachable without a fragile
  private-attr chain across 8 engine types), `turboquant`, `pflash`,
  `embedding_truncations`, and distributed-decode per-node stats
  (no accessor). These remain parked for a future engine-state
  telemetry task.

## [0.8.77] - 2026-09-04

### Added
- **Telemetry activation funnel (dark).** Opt-in telemetry gains a
  growth/engagement activation funnel (`fusion_mlx/telemetry/activation_spec.py`)
  with 9 milestones across 3 surfaces (cli/api/desktop), spec version 3.
  Milestones fire at most once per install via atomic file markers
  (`claim_activation_marker`, `O_CREAT|O_EXCL`) plus an in-process latch;
  `reset_state()` wipes them. Valid `(kind, surface)` pairs are pinned in
  `ACTIVATION_KIND_SURFACE_PAIRS` and checked by `is_allowed_activation`
  before enqueue. fusion extends Rapid-MLX's v2 (7 milestones) to v3 by
  adding multimodal milestones: `first_image`,
  `first_image_generation`, `first_video_generation`.
- **`ActivationPayload` + per-request telemetry fields.** The schema
  gains an activation envelope slot and request fields
  `caller_agent`, `output_degenerate`, `completion_empty`,
  `completion_abnormally_short`.
- **Request sampling gate.** `emit.request()` samples at
  `FUSION_MLX_TELEMETRY_REQUEST_SAMPLE` (default 0.1) to bound request
  telemetry volume; tests set 1.0.
- **Consent schema v3 + activation markers in `state.py`.**
  `CURRENT_CONSENT_SCHEMA_VERSION` bumped 1→3 (forces re-prompt under new
  disclosure copy); `ConsentState.schema_version` default follows the
  constant so `record_consent` writes the live version (regression fix:
  the dataclass default was left at 1, which `load_consent` rejected,
  silently disabling all telemetry).
- **`normalize_caller_agent` UA bucketing** (`redact.py`) — buckets
  caller tool User-Agent strings into a small allowlist, no raw UA sent.
- **Deterministic coherence heuristic** (`coherence.py`) —
  `is_empty`, `is_abnormally_short`, `looks_like_garbage` flag
  output-degenerate completions for telemetry. Pure heuristic, no model
  routing, no randomness (Rule 5 compliant).
- **CLI request preview.** `fusion-mlx telemetry preview` now shows the
  per-call request payload shape alongside the session sample.
- **`docs/telemetry-activation.md`** — human-facing funnel spec.

### Changed
- Telemetry remains **dark**: no production call sites emit yet. All
  `emit.*` calls short-circuit when `is_enabled()` is False. Activation
  wiring into request/error paths lands in a follow-up PR.

## [0.8.76] - 2026-09-04

### Added
- **#782 — LTX-2.5 image-to-video (I2V) conditioning.** The LTX-2.5
  distilled backend supported text-to-video only; I2V raised
  `NotImplementedError`. The I2V path now VAE-encodes the input image at
  both stage resolutions (stage1 half-res, stage2 full-res, with the
  spatial upsampler between) and injects it as latent-level conditioning
  via `LatentState` + `VideoConditionByLatentIndex` (reused from the ltx2
  backend). Conditioned frames get `denoise_mask = 1 - strength` so the
  transformer treats them as clean (`timesteps = 0`) and
  `apply_denoise_mask` re-clamps them to `clean_latent` after each x0
  prediction, freezing them across re-noise steps. `denoise_distilled_t2v`
  gains a `state: LatentState | None = None` param — `None` preserves the
  original T2V path bit-exact. Image latents are cached per
  `model_repo`/resolution/dtype via the UMA Radix latent cache
  (`get_image_latent_cache`), skipping the VAE load+forward on repeat I2V
  requests. The `NotImplementedError` guard is removed; `image=None`
  keeps the T2V path unchanged. Real-model end-to-end verification is
  gated on a 4-bit checkpoint (22B bf16 ~180GB exceeds the 128GB M5 Max);
  synthetic unit tests cover the conditioning splice, denoise-mask
  semantics, and the `state=`-aware timesteps/clean-frame path. PR #785.

## [0.8.75] - 2026-09-04

### Fixed
- **#781 — batch-wide `active_ids` plumbing for Paged-KV pool.** The LRU
  eviction shipped in #773 (v0.8.74) received `active_ids={request_id}`
  (single-request) at the two cache call sites, so it could reclaim an
  actively-decoding peer in a concurrent batch. The scheduler now publishes
  `set(self.running.keys())` to the pool each `step()` via
  `set_active_ids()` + `touch_active()`; the cache call sites
  (`update_and_fetch`, `state.setter`) no longer override the batch-wide set
  with a single id. An evicted victim's dangling `block_table`/`offset` is
  now cleared fail-visible via `invalidate_request()` (wired as the pool
  evict callback) instead of silently pointing at freed blocks. `touch_active`
  refreshes LRU each decode step so non-allocating steps don't go stale.
  `fusion_paged_pool` default remains `"off"`; this is the last known
  correctness gate before the default can be lifted in a future release.
  PR #784.
- **#779 — false hard memory pressure blocking admission.** A stale
  `_current_model_memory` accumulator (decrement skipped on a cancelled
  settle / aborted unload) inflated the admission `current` gauge past the
  ceiling, rejecting a model that genuinely fits while reporting
  `available_memory_mb=122995`. The accumulator is now reconciled toward
  the live gauges when no engine is loaded (gated on `has_loaded == False`
  so the #1623 under-reporting case — a loaded engine whose live gauge reads
  low — still trusts the accumulator). PR #783.

## [0.8.74] - 2026-09-04

### Added
- **#771 — sliding-window + softcapping fused decode kernel.** Extended
  the paged decode-attention Metal kernel with a `SLIDING_WINDOW`
  template (0 = full causal) and a runtime `softcap` float32 array
  (applies `tanh(score/softcap)*softcap` before online-softmax
  accumulation). Extended `_FUSED_DECODE_MODEL_FAMILIES` to
  `("llama","qwen2","qwen3","gemma2","gemma3","mistral3","mistral")`.
  Per-layer heterogeneity handled by `_resolve_sliding_softcap(layer,
  attn, model)` reading `is_sliding`/`use_sliding` from the correct
  module (attn vs layer vs model): gemma3 `is_sliding` on attn +
  `window_size` on model; llama/mistral3 `use_sliding` on layer +
  `sliding_window` on model; gemma2 `attn_logit_softcapping` on attn
  (tanh). Window>0 guard prevents silent full-causal fallback. 15 tests
  green (Metal-gated).
- **#773 — LRU eviction in `FusionPagedKVPool`.** `alloc_block` now
  evicts the least-recently-used IDLE request on exhaustion (tracked via
  `_step`/`_last_access`, `touch()` on every alloc) instead of raising.
  The actively-decoding request is never evicted under itself (guarded
  by `active_ids`). Fail-visible `RuntimeError` still raised when no
  request is evictable (all active / single owner). Default behavior
  unchanged until the pool is turned on.

### Changed
- **#772 — tiled Metal decode-attention kernel (correctness-only).**
  Rewrote the scalar `fusion_paged_decode_attention` kernel with
  threadgroup tiling: grid `(B*n_heads*_TILE_THREADS,1,1)`,
  threadgroup `(_TILE_THREADS=64,1,1)`, one threadgroup per
  (batch, query_head). K/V cooperatively staged into threadgroup shared
  memory (`BLOCK_SIZE*HEAD_DIM` floats), barriers synchronize, thread 0
  runs the same scalar online-softmax over shared-mem reads (bit-equivalent
  numerics). Scalar kernel kept as fallback when
  `BLOCK_SIZE*HEAD_DIM > 8192` (`_TILE_SHARED_MEM_LIMIT`). `SLIDING_WINDOW`
  + softcap preserved. Correctness verified vs SDPA within `rel<1e-2`
  across 3 shape configs — perf validation pending a controlled
  benchmark (no perf claim).
- **#774 — batched concurrency wiring for the shared paged pool.**
  Declared `fusion_paged_pool: str = "off"` and
  `fusion_paged_pool_num_blocks: int = 256` in `ModelSettings` (already
  read by `FusionConfig.from_model_settings` via `getattr`, now
  serialized/admin-exposed). Added `_free_paged_pool_cache` scheduler
  helper that returns pool blocks to the free-list by iterating
  `request.prompt_cache` and calling `FusionPagedRequestCache.free_all()`
  on each — wired into both the reject/abort path
  (`_release_paged_cache_for_request`, via `self.requests`) and the
  normal completion path (`_cleanup_finished`, free-before-null). Fixes
  the request_id mismatch: the pool registers caches under `"pool_{seq}"`
  ids but the scheduler evicts by its own UUID, so freeing via the cache
  objects directly avoids id matching. Additive — existing
  `block_aware_cache` / `paged_cache_manager` branches untouched. 5
  ungated unit tests (merge shape/padding, free_all restores pool, mixed
  caches) + 1 gated real-model test (run deferred per memory budget).

## [0.8.73] - 2026-09-04

### Added
- **#770 — store API key in macOS Keychain (`FUSION_KEYCHAIN=on`).** New
  Keychain backend (`fusion_mlx/admin/keychain.py`) using the shipped
  `security` CLI, no extra dependency. Read priority becomes
  CLI > env > Keychain > settings.json when enabled. On startup, a
  plaintext `api_key` in settings.json is migrated into the Keychain and
  cleared from disk. Admin writes route to the Keychain and leave the
  on-disk field empty. Non-macOS / missing CLI falls back to plaintext
  (fail visible, logged). Default off. 9 unit tests (mocked subprocess).
- **#425 — route mxfp8 training to QLoRA 8-bit path.** MLX 0.32.0 has no
  native fp8 dtype, so `mxfp8=True` self-implements by routing to the
  existing QLoRA 8-bit path: `mxfp8=True` forces
  `quantize_base=True` / `quant_bits=8` / `fine_tune_type=qlora`.
  `mxfp8=True` combined with `full` fine-tune raises `ValueError`
  (fail-visible). The existing QLoRA path already handles 8-bit, so no new
  training code. MLX 0.32.0's 8-bit-base LoRA is quantized weights, not
  fp8 compute.
- **#759 — self-implement all-MLX FLUX.2-dev variant.** Replaces the
  flux2_dev fail-visible sentinel with a real all-MLX load path,
  bypassing upstream mflux#707 (no flux2_dev variant, no all-MLX Mistral3
  text encoder). New package `fusion_mlx/engines/flux2_dev/`:
  - `text_encoder.py`: pure-MLX `Mistral3TextEncoder` (hidden_size=5120,
    30 pruned Comfy layers, extract 9/18/27 -> 15360
    joint_attention_dim). Hand-ported decoder layer matching
    `model.layers.N.*` keys; attention uses
    `mx.fast.scaled_dot_product_attention` in float32.
  - `tokenizer.py`: Mistral tokenizer via hf-mirror, wrapped in mflux
    `LanguageTokenizer`. **Critical:** forces `padding_side="right"` —
    the Mistral chat template defaults to left-padding, and fully-masked
    pad query rows under causal attention make MLX
    `scaled_dot_product_attention` return NaN, which leaks into real
    positions via residual + next-layer causal key projection.
    Right-padding fixes it (verified end-to-end: prompt_embeds nan=0,
    all step noise nan=0, decoded finite).
  - `weights.py`: load AITRADER 8-bit MLX DiT/VAE (sharded,
    group_size=64), Comfy bf16 text encoder (sanitize strips
    vision_tower/projector/tekken).
  - `variant.py`: `Flux2Dev` wires mflux `Flux2Transformer` (dev
    overrides: 8 double + 48 single blocks, 48 heads x 128 dim,
    joint_attention_dim 15360, `guidance_embeds=True`) + `Flux2VAE` +
    `Mistral3TextEncoder`; `generate_image` reuses mflux
    Config/scheduler/latent/`Flux2PromptEncoder` flow with real guidance
    routing.
  - `image_gen.py`: `VARIANT_MAP` flux2_dev entry -> native fusion_mlx
    path; fail-visible `RuntimeError` sentinel removed.
  - Tests: 10 unit tests pass + 1 skip (offline tokenizer download).
    `test_mistral_tokenizer_forced_right_padding` guards the static
    source. Verified on real 66GB model load: weights applied missing=0
    unexpected=0, NaN=0 across all denoise steps, valid VAE decode.
    README.md (English) + README_CN.md (Chinese) sections added.

### Changed
- **Paged-KV Phase 2 + Phase 3 — fused decode kernel + shared pool
  (#775).** `fusion_mlx_lm` / `fusion_mlx_vlm` shim packages re-export
  the full upstream mlx_lm / mlx_vlm API identity-identically (only
  `load()` wrapped to apply post-load transforms). `fusion_takeover`:
  `FusionConfig` (parsed from `ModelSettings`, default OFF),
  `FusionModulePatcher` tags linear-like layers (`nn.Linear` AND
  `QuantizedLinear`) with `_fusion_quant` (idempotent, fail-visible;
  GOTCHA: `QuantizedLinear` is NOT an `nn.Linear` subclass — naive
  `isinstance` tree-walker finds 0 layers on real quantized models).
  `fusion_paged_kv`: slab-based lazy-growth `FusionPagedKVCache`
  (64-block slabs, allocated on demand up to `num_blocks` cap) replacing
  the single eager 8192-block tensor that caused a 16GB eager-alloc +
  decode-collapse regression. 6 new `ModelSettings` fields (orthogonal
  to existing mtp/dflash/turboquant). 14 unit tests; bit-exact on
  Qwen3-0.6B-8bit (takeover ON == upstream == takeover OFF).
  **Perf note:** single-stream tok/s overhead (-15% to -37% decode) is
  the Python block-management + per-step concat cost of a raw-KV paged
  view; reclaimed by a future fused GQA decode-attention Metal kernel
  (tracked in #771-#774, not in this release).

## [0.8.71] - 2026-09-02

### Added
- **#743 — code-sandbox reward endpoint for GRPO coding tasks.** New
  `POST /admin/api/fine-tune/reward/code` (admin-gated, `require_admin`)
  runs model-generated `code` + dataset `tests` under a macOS
  `sandbox-exec` deny-by-default profile and returns the unittest
  pass-rate reward, centralizing untrusted-code isolation in fusion-mlx
  so the trainer stays a pure HTTP delegation layer.
  - Accepts `{code, tests, timeout?}`, returns
    `{reward, passed, total, timed_out, stdout, stderr, error}`.
    `reward = passed / total`.
  - **Isolation profile** (`sandbox-exec`): network denied, home tree
    read-only, only the per-run work dir writable, **process-fork
    denied** so `os.system` / `subprocess.run` / `os.fork` cannot spawn
    a sibling — the interpreter runs; further forks are refused.
  - **Fail-visible gate.** `FUSION_CODE_SANDBOX=on` (default OFF).
    Unset → `503` (not a silent `200 reward 0.0`). No `sandbox-exec`
    (non-macOS / absent) → `503` with a clear message; the runner never
    executes untrusted code unsandboxed. Missing/invalid body → `400`;
    runner exception → `500`. `timeout` (default `30`, must be positive)
    is the wall-clock backstop — `unittest` itself has no time cap.
  - New module `fusion_mlx/training/code_sandbox.py`
    (`run_code_reward`, `CodeRewardResult`, `_parse_unittest_results`).
    21 contract tests in `tests/unit/test_code_sandbox.py` (20 pass +
    1 skip on non-macOS): isolation (fork/home-write denied, work-dir
    allowed, timeout), env-gate, unittest-output parsing, and the HTTP
    route wrapper.

## [0.8.70] - 2026-09-02

### Added
- **#754 — server-side HA: drain, instance identity, health richness,
  persistent session state.** Four bounded primitives let a fusion-mlx
  replica participate in graceful failover behind a gateway (or a CLI
  doing health-driven failover) without a shared coordination store —
  each instance runs independently.
  - `POST /v1/drain` / `DELETE /v1/drain` (admin-gated,
    `verify_api_key_or_x_api_key`) toggle a runtime `draining` flag.
    While draining, `/healthz` and `/health/ready` return `503` so a
    gateway routes new requests away, but in-flight work is **not**
    aborted (models stay loaded). Both routes are idempotent and do not
    unload models.
  - `get_instance_id()` (new `fusion_mlx/instance.py`) honors
    `FUSION_INSTANCE_ID` (operator-set) and falls back to a stable
    `<hostname>:<pid>` derivation. Surfaced on `/health`, `/healthz`,
    and the drain responses so a gateway can distinguish replicas.
  - `/health` now returns `version`, `instance_id`, `draining` (bool),
    and a single `status` field (`healthy` / `preloading` / `draining`).
  - `SessionTracker` JSON snapshot persistence: set
    `FUSION_SESSION_STATE_DIR` and per-session token-usage stats
    snapshot to `sessions.json` (debounced ~5 s, atomic `os.replace`)
    and rehydrate on startup, so a failover/restart does not lose
    cumulative context. Off by default (in-memory-only behavior
    preserved).
  - `/healthz` (route handler + ASGI fast-path) carries `instance_id`
    + `version` on every branch; the fast-path/route parity contract
    in `test_probe_fastpath.py` is preserved. 16 contract tests in
    `tests/unit/test_server_ha.py`.

## [0.8.69] - 2026-09-02

### Added
- **#756 — multi-tenant isolation for gateway deployments.** Opt-in mode
  (`FUSION_TENANT_ISOLATION=true`) for fusion-mlx backends serving multiple
  tenants behind fusion-gateway. The gateway derives an authoritative tenant
  from the `api_key` → team binding and stamps it on every upstream request;
  fusion-mlx now enforces the matching backend half. The route guard rejects
  a non-gateway `X-Fusion-Route` value (`403 invalid_route_origin` — a bare
  presence check is insufficient under isolation) and a missing/empty
  `X-Fusion-Tenant` (`403 missing_tenant`). Per-tenant state — session stats
  and context caps on `/v1/sessions/*` and `/v1/context/budget` — is scoped
  by composing the tenant into the per-caller principal (`t:<tenant>:<bucket>`),
  so two tenants sharing a bearer-key shape cannot reach each other's sessions
  (foreign-tenant lookup → `404`, preserving the IDOR non-disclosure guarantee
  cross-tenant). `X-Space-Id` is deliberately ignored for tenant derivation
  (non-authoritative passthrough). `FUSION_ROUTE_TOKEN` (#352, shared secret)
  takes precedence when both are set. Default OFF: single-tenant and
  standalone dev deployments are unaffected. Tenant→model ACL is out of scope
  (follow-up); this release covers per-tenant **state** isolation + origin and
  tenant stamping. New module `fusion_mlx/middleware/tenant.py`; 18 contract
  tests in `tests/unit/test_tenant_isolation.py`.

## [0.8.68] - 2026-09-02

### Added
- **#762/#763 — flat-diffusers LTX-2.5 backend-format load.** Quantized
  community forks (`dgrauet/ltx-2.5-mlx-q8` and similar) ship a *flat
  diffusers* layout distinct from the canonical Comfy single-file layout:
  root-level single-shard `.safetensors` (no Comfy subdirs, not sharded),
  a `split_model.json` with `recipe=ltx-2.5`, a separate `connector`
  file, split `vae_encoder_conv`/`vae_decoder_conv` files, and prefixed
  upscaler files. The LTX-2.5 loader now detects this layout
  (`is_flat_layout`) and routes every component through flat-aware
  paths: connector merged into the transformer model tree, VAE
  encoder/decoder split by *file name* (the flat files carry no
  `encoder.`/`decoder.` sub-prefix), per-channel-statistics keys
  normalized from underscore/bare to the canonical hyphen form, and
  upsampler root prefixes stripped. A second conv-weight layout was
  discovered and handled: the flat checkpoint stores conv weights
  already in MLX layout `(Cout,kd,kh,kw,Cin)` (shape[1]==3), so feeding
  them through the ltx2 sanitize's PyTorch→MLX transpose would
  double-transpose. `_pre_convert_mlx_conv_to_pytorch` reverses the
  transpose first so sanitize produces the correct layout; the
  upsamplers skip the transpose entirely. Verified end-to-end on the
  67GB real q8 checkpoint: all components load and `generate_video`
  produces a valid mp4.

## [0.8.67] - 2026-09-02

### Fixed
- **#761 — Wan2.1-14B i2v checkpoint crashed with a cryptic addmm shape
  mismatch when run as pure text-to-video.** The `Wan2.1-14B` directory is an
  image-to-video checkpoint (`model_type=i2v`, `in_dim=36` after
  `correct_in_dim`), but the no-image path set `is_i2v=False` and ran a pure
  t2v forward on 16-channel noise latents against an i2v `patch_embedding`
  expecting 36 channels, producing `ValueError: [addmm] Last dimension of
  first input with shape (768,64) must match second to last dimension of
  second input with shape (144,5120)` (64=16*4 t2v vs 144=36*4 i2v).
  `generate_video` now fails visibly before any model load with a
  remediation message (`ValueError`) when an i2v checkpoint is requested
  without any conditioning input (`image` / `camera_conditions` /
  `control_video` / `reference_images`). The video route surfaces this as
  HTTP 400 with the message instead of swallowing it into a generic 500,
  so the client sees the actionable error. Any conditioning input still
  exercises the i2v channel-concat path. Rule 12 — fail visibly.

## [0.8.66] - 2026-09-02

### Fixed
- **#758 — HF-cache-backed image/video models not discovered by the model
  pool.** Discovery classified image/video via `_is_task_model`, which
  requires a top-level `configuration.json` (task field) or `model_index.json`
  (diffusers `_class_name`). HF-cache snapshots ship neither, so
  `_is_model_dir` / `_is_hf_cache_mlx_compatible` returned `False` and these
  models were never discovered (404 / LLM misclassification "Model type ...
  not supported"). Three HF-cache layouts verified on disk, all now
  discovered:
  - **FLUX.2-dev** (`AITRADER/FLUX2-dev-mlx-8bit`) — mflux sharded
    `transformer/` + `vae/` dirs, image via `_is_comfy_flux2_layout`.
  - **Canonical LTX-2.5** (`Lightricks/LTX-2.5`) — Comfy `diffusion_models/`
    + `vae/` dirs, video via `_is_comfy_ltx2_5_layout`.
  - **Flat LTX-2.5** (`dgrauet/ltx-2.5-mlx-q8`, the issue's actual repro) —
    root-level `transformer-*.safetensors` + `split_model.json`
    (`recipe=ltx-2.5`) + `embedded_config.json`, no Comfy subdirs. New
    `_is_flat_ltx2_5_layout`, gated on the `split_model.json` recipe +
    root-level transformer weights, tolerant of broken symlinks via
    `_iter_root_safetensors_entries`. Wired into `_is_video_model` and the
    `_is_hf_cache_mlx_compatible` early-accept OR.
- The flat-diffusers repo ships diffusers-format weight keys (`transformer.*`
  prefix) the `ltx2_5` backend `sanitize()` does not yet map, so it is
  discovered as video but not yet loadable. Backend-format load support
  tracked in follow-up **#762** (analogous to #759 for FLUX.2-dev).
  Discovery is correct regardless — an LLM misclassification is strictly
  worse than a clear backend-format error.

### Tests
- `tests/unit/test_model_discovery.py`: +3 regression tests for the flat
  LTX-2.5 layout (accept, reject wrong recipe, reject missing weights).
  Discovery suite 43 passed, 0 failed.

## [0.8.65] - 2026-09-02

### Fixed
- **#751 — GRPO training `RuntimeError: There is no Stream(gpu, N) in current
  thread`** (regression of #430). GRPO training runs `mlx_lm.generate.generate_step`
  in a worker thread (`asyncio.to_thread`). `mlx_lm.generate` captures a
  module-level `generation_stream` at import time on the main thread, and
  `generate_step` does `with mx.stream(generation_stream)` explicitly — so the
  prior #430/PR#432 fix (which only set the *default* stream in the worker) did
  not cover it: the stale main-thread stream is not bound in the worker and
  raises. Fix: `GRPOService._execute_grpo` now rebinds
  `mlx_lm.generate.generation_stream` to a fresh worker-thread-local stream
  (resolved via `importlib.import_module`, since `import mlx_lm.generate as x`
  binds the re-exported `generate()` *function* from `mlx_lm/__init__`, not the
  submodule) and restores the original in a `finally` block so a failed job
  cannot corrupt serve-side generation. Verified end-to-end on a real model:
  GRPO job completes with finite loss and mean_reward.
- **N in `Stream(gpu, N)` is the MLX stream index, not `group_size`.** The
  reporter saw N=4 (group_size=4) and inferred N tracks GRPO config;
  reproduction saw N=8 (stream-creation order). Documented to prevent
  recurrence.

### Tests
- `tests/unit/test_grpo_route.py`: +2 regression tests
  (`test_grpo_execute_grpo_rebinds_generation_stream`,
  `test_grpo_execute_grpo_restores_stream_on_error`) verifying the module global
  is rebound to a distinct worker stream and restored on both success and
  exception paths. 11 passed, 0 failed.

## [0.8.64] - 2026-09-01

### Added
- **#738/#739/#740 — Surface A+B+C ports to ltx2, opensora, uniworld backends.**
  Completes the VAE-encode (Surface A), ControlNet (Surface B), and inpaint
  (Surface C) surfaces for the remaining video backends behind the #653
  surface framework, following the cogvideox reference implementation
  (#731) and the 6-backend replication (#732-#737).
  - **#738 ltx2:** Surface A VAE-encode, Surface B ControlNet conditioning
    in `ltx2/denoise.py`, Surface C inpaint insertion in `ltx2/generate.py`.
  - **#739 opensora:** Surface A VAE-encode, Surface B ControlNet
    conditioning, Surface C inpaint insertion in `opensora/generate.py`.
  - **#740 uniworld:** ruled not-applicable (no per-backend VAE-encode /
    ControlNet / inpaint model surface); `uniworld/backend.py` gains a
    fail-visible `encode_control` refusal matching the #736 convention.
  - Inspection-based contract tests for each backend's surface branch
    (Surface B/C), plus `test_surface_uniworld_not_applicable.py`.

- **#688 step 2-3 — MiniMax-H3 ref2va reference-video-to-video generation.**
  Completes the ref2va partition: step 1 (forwarding plumbing) landed in
  v0.8.60; this lands the actual generation path.
  - **Architecture (corrected):** issue #688 was factually wrong — there is
    no separate `transformer_ref/` or `num_refiner_layers:2` difference.
    Ref2VA/transformer is the same MiniMaxH3DiTModel arch as FL2VA, just
    different weights. The real mechanism: reference videos route through
    the Qwen3-VL `vision_tower` → vision tokens scattered into `input_ids`
    at `<|video_pad|>` positions (`masked_scatter`) → deepstack visual
    embeds injected at the first N LM layers → 3D mrope `position_ids` →
    the LM's layer-49 hidden states become vision-conditioned
    `text_embeds` → the DiT denoises pure-T2V-style (`build_t2va_packed`,
    no latent condition rows).
  - **`MiniMaxH3MultimodalTextEncoder`** (`text_encoder.py`): wraps the
    full qwen3_vl VLM (keeps `vision_tower`), reuses mlx-vlm
    `Model.get_input_embeddings` (vision_tower + masked_scatter + deepstack
    + mrope), truncates the layer loop at layer 49, injects deepstack
    visual embeds, returns raw hidden states (no final norm).
  - **`_load_ref2va_frames`** + **`_encode_prompt_ref2va`** (`generate.py`):
    load reference video frames (mp4 via imageio, image via PIL), build
    Qwen3-VL chat-template content with `<|video_pad|>` placeholders, run
    `Qwen3VLProcessor` to expand + tokenize, then call the multimodal
    encoder for vision-conditioned `text_embeds`.
  - **`generate_video` ref2va branch**: when `reference_images` is set,
    loads the multimodal TE + `Qwen3VLProcessor` (staged — releases TE
    before DiT+VAE load to fit 137G physical RAM), encodes prompt with
    reference videos, then runs `generate_t2va_video`. Mutual-exclusion
    guards refuse ref2va combined with fl2va keyframes or joint audio
    (incompatible `text_embeds` conditioning).
  - **Backend** (`minimax_h3.py`): removed the `NotImplementedError`
    rejection of `reference_images`; now does path-safety then forwards to
    `generate_video`.
  - **Inspection-based contract tests** (`test_minimax_h3_i2v_guard.py`):
    assert ref2va branch present, old gate removed, empty-list
    fail-visible, multimodal encoder signature, mutual-exclusion, path
    safety.
  - No upstream block: mlx-vlm 0.5.0 has full `qwen3_vl`
    (VisionModel/LanguageModel/Model/processing_qwen3_vl) — reused, not
    blind-ported.

## [0.8.63] - 2026-09-01

### Added
- **#731-#737 — Surface B+C ports to 6 video backends.** Replicated the
  #653 pipeline surfaces to cogvideox (reference, #731), cosmos (#732),
  hunyuanvideo (#733), ltx_video_legacy (#734), ltx2_5 (#735),
  minimax_h3 (#736), and svd (#737).
  - **Surface C (inpaint-mask re-composite):** `apply_inpaint_mask(latents,
    init_latent, inpaint_mask)` inserted after each `scheduler.step` +
    `mx.eval` in every backend's denoise loop. DiT-agnostic, latent-space
    only; all-None default is bit-identical T2V passthrough. Ship on all
    7 backends.
  - **Surface B (ControlNet residual threading):** `controlnet_image`
    threaded through `VideoGenParams` + each backend `generate()` into
    `generate_video`/`denoise`. Backends without a per-backend ControlNet
    model (all 7 here — the shared adapter is Wan2-arch only) raise
    `RuntimeError` fail-visible when `controlnet_image` is set, refusing
    silent T2V degrade. No dead residual-injection plumbing.
  - `encode_control()` override on all 7 backends: raises if
    `controlnet_image` set, else logs pure-T2V and returns None.
  - `VideoGenParams` gains `inpaint_mask` and `init_latent` fields.
  - 12 new inspection-based contract tests (Surface B `encode_control` +
    Surface C `apply_inpaint_mask` insertion point per backend). 47 surface
    tests pass, 895 backend regression tests pass.

## [0.8.62] - 2026-09-01

### Added
- **#746 — FineTuneConfig passthrough of `weight_decay`, `max_grad_norm`, and
  `lora_target_modules` to mlx-lm 0.31.3.** Three SFT hyperparameters
  previously accepted by the API but silently dropped before reaching the
  training loop are now wired through end to end:
  - `weight_decay` is forwarded to the optimizer constructor for AdamW, SGD,
    Muon, and Adafactor (which accept it natively). `mlx.optimizers.Adam` has
    no `weight_decay` arg, so a non-zero `weight_decay` with the `adam`
    optimizer now fails visibly in `validate()` (Rule 12) rather than being
    silently ignored.
  - `max_grad_norm` applies global L2 gradient-norm clipping. mlx-lm 0.31.3's
    trainer calls `optimizer.update(model, grad)` inside the compiled step
    with no clip hook, so a thin `_GradClipOptimizer` wrapper overrides
    `update` to clip the gradient tree before delegating. Its `state`
    property proxies to the wrapped optimizer so the trainer's compiled
    `state` list captures the real optimizer state.
  - `lora_target_modules` restricts LoRA adapters to modules whose
    class-name basename is in the set (e.g. `["q_proj", "v_proj"]`). Resolved
    post-load into `config["keys"]` (full module paths), since mlx-lm 0.31.3
    gates adapters by `keys` and has no `--lora-target-modules` CLI flag.
    `None` preserves prior behavior (all linears in the top `lora_layers`).
  Defaults keep prior behavior; full fine-tuning rejects
  `lora_target_modules` (no adapters) and `max_grad_norm <= 0`.

## [0.8.61] - 2026-09-01

### Fixed
- **#741 — SkyReels ControlNet per-step residual failure now fails visibly.**
  The per-step ControlNet residual computation in
  `SkyReelsBasePipeline._denoise_sample` was wrapped in a bare
  `except Exception` that swallowed any failure, set `cn_residuals = None`,
  and ran the DiT forward with no conditioning — silently degrading a
  ControlNet request to T2V. This violated Rule 12 (fail visibly) and the
  same spec §4 invariant enforced for Wan2 `encode_control` in #653 (C1).
  The try/except is removed: `modify_denoise_step`/`get_residuals`
  exceptions now propagate and abort the run, and a `None` residual raises
  `RuntimeError` refusing silent T2V degradation. A caller asking for
  ControlNet conditioning no longer silently gets an unconditioned video.

## [0.8.60] - 2026-09-01

### Changed
- **#688 — MiniMax-H3 ref2va forwarding plumbing (step 1 of 3).**
  `generate_video` and `MiniMaxH3Backend.generate` now accept a
  `reference_images` parameter and forward it through the engine layer,
  making the previously-silent drop of reference images explicit. ref2va
  (reference-image-to-video) generation is **not yet implemented**: it
  requires a separate `transformer_ref` checkpoint (~67GB) and a
  reverse-engineered refiner forward (issue #688 steps 2-3, multi-session).
  Both `generate_video` (direct SDK path) and the backend route (before
  model load, fail-fast) raise `NotImplementedError` with an `issue #688`
  pointer when `reference_images` is provided, so the drop is fail-visible
  rather than silent. No behavior change for t2va/fl2va paths.

## [0.8.59] - 2026-09-01

### Fixed
- **#656 — watermark embed/verify patch (follow-up to v0.8.58).** Broad
  final review found four load-bearing defects that made the v0.8.58
  watermark feature non-functional on real models (all masked by 1D-only
  unit tests + CI-gated real-model tests):
  - **CRITICAL — signature used resolved filesystem path, not logical
    model id.** `compute_signature` was seeded from the resolved
    `model_path`, so embed→redistribute→verify-under-a-different-path
    produced a different signature and verification failed. Fix: sign
    over `request.model` (the caller's logical id), stable across
    relocation. Regression test
    `test_embed_verify_signature_stable_across_relocation`.
  - **2D+ weight tensors raised IndexError.** `embed_bits`/`extract_bits`
    used `np.flatnonzero` (flat indices) but indexed `weights[idx]`
    (axis-0), which only works for 1D arrays. Real 2D/4D weights crashed.
    Fix: flatten via `np.ascontiguousarray(weights).ravel()`, operate on
    the flat buffer, `out.reshape(orig_shape)` on embed.
  - **Carrier positions differed between embed and verify.**
    `generator.choice(eligible, size=k)` selects different positions for
    different sample sizes, so embed (k=payload_bits) and verify
    (k=array_size) read/wrote different slots → verify always failed.
    Fix: `_carrier_order` = a full deterministic
    `generator.permutation(eligible)` independent of count; embed/extract
    slice the same `[:k]` prefix.
  - **Verify returned 500 instead of `verified: false` on tampered
    weights.** Zeroed/quantized-below-epsilon carriers left zero eligible
    slots → `extract_bits` raised `ValueError` → 500. A tamper-evident
    verify must return `verified: false` on corruption. Fix: catch the
    `ValueError` in `_run_verify` and return `verified: false` with a
    corruption reason (fail-visible, Rule 12).

## [0.8.58] - 2026-09-01

### Added
- **#656 — weight-tensor watermark embed/verify endpoints.**
  - `POST /v1/watermark/embed` — embed a secret-seeded LSB spread-spectrum
    watermark into model weight tensors; returns a Hub-aligned signature
    (`sha256(secret:model::payload)[:32]`). Admin + hub-source gated.
    Reuses the convert/merge single-worker executor.
  - `POST /v1/watermark/verify` — extract + verify the embedded payload
    from tensors. Returns `verified`, `payload`, `signature`, `mismatch_rate`.
  - `FMH_WATERMARK_SECRET` env var (shared with Fusion-Model-Hub); route
    503s on default/empty secret.
  - `fusion_mlx.watermark.lsb` pure-numpy core (embed_bits/extract_bits/
    payload_to_bits/bits_to_payload/compute_signature).

### Changed
- Quantized (int) weight tensors are config-driven skipped during
  watermark embed/verify.

## [0.8.57] - 2026-08-31

### Added
- **#653 — VAE-encode / ControlNet / inpaint-mask engine surfaces.**
  - Surface A: `encode(pixels) -> 5D latent` wired on 9 video backends (Wan2,
    SkyReels, ltx_video_legacy, svd, cosmos, hunyuanvideo, cogvideox, minimax_h3,
    ltx2_5). Numpy-bridge + worker-thread `mx.eval` (#630 stream invariant).
    `ltx2` / `opensora` / `uniworld` deferred to follow-up issues.
  - Surface B: `encode_control(controlnet_image=, control_type=, controlnet_strength=)`
    builds a `ControlNet` adapter + control latent on `ControlState`; `denoise(control=...)`
    injects per-step residuals into the DiT block loop (Wan2 + SkyReels).
  - Surface C: `denoise(..., inpaint_mask=, init_latent=)` re-composites frozen regions
    after each denoise step (`mask*latents + (1-mask)*init`). Wan2 + SkyReels default path.
  - `VideoGenEngine.denoise` + `VideoBackend.denoise` thread `inpaint_mask`/`init_latent`
    (backward-compatible defaults `None`).
  - Real-model e2e tests gated behind `FUSION_MLX_REAL_MODEL_TESTS`
    (`tests/unit/test_653_real_model.py`): SkyReels VAE roundtrip, Wan2 ControlNet steer,
    Wan2 + SkyReels inpaint frozen-region preservation.
  - 10 follow-up issues filed for Surface B+C denoise-loop ports on the other backends.

### Changed
- `WanModel.__call__` gains `controlnet_residuals`/`controlnet_stride` kwargs (R1).
- `run_denoise` (Wan2 stage.py) gains `inpaint_mask`/`init_latent` + re-composite after `sched.step`.

## [0.8.56] - 2026-08-31

Patch release — audio speech route contract wiring (F2/F3/F4) + r11_b debt rescue.

### Fixed
- **Audio speech `format` fold + `response_format` validation (#724).** `AudioSpeechRequest` lived on an orphaned `api/models.py` copy with dead `model="kokoro"` / `voice="af_heart"` defaults that the live route never imported. The route now uses the live `audio_models.AudioSpeechRequest`, which validates `response_format` against `_ALLOWED_AUDIO_FORMATS` and folds the legacy `format` alias. Empty/whitespace `input` raises an OpenAI envelope 400 with `param="input"` (not a bare-string `detail`).
- **`voice="default"` never resolved (#725).** `_resolve_default_voice_literal` was defined but never called. Wired into `create_speech` so literal `voice="default"` resolves to the registry `default_voice` for the resolved model, assigned back onto `request.voice` so BOTH streaming and non-streaming paths see the resolved value. No voice allowlist (non-`"default"` passes through) — settled F3 contract.
- **Audio aliases advertised `[]` capabilities (#726).** `/v1/models` listing now shows `[_AUDIO_TYPE_TO_CAPABILITY[type]]` for audio aliases (was `[]`); single-id cards keep `["text"]`; added `/v1/models/{model_id}` retrieve route.
- **Mixed-case TTS alias 404 (#727).** Added case-insensitive TTS alias fallback (`_TTS_MODEL_ALIASES_LOWER`) so mixed-case HF repo names (`Kokoro-82M-bf16` / `KOKORO-82M-8BIT`) resolve instead of 404.

### Test Debt
- `test_audio_r11_b_bundle.py` permanently un-quarantined (32P/0F). Pool-seam rebuild (mirror `test_audio_tts.py`) replaced the stale `audio_route._tts_engine=None` singleton with live `_get_engine_pool()` injection. Pins 7 live contracts (F2-F7).
- `test_audio_r7_c_bundle.py` (#728), `test_audio_r8_a_bundle.py` (#729) stay quarantined with doc verdicts — 33F/31F all `REMOVED-ARCH/CONTRACT` (Rule 9: false coverage). 5 rescuable contracts migrated to `r11_b` as F5/F6/F7.
- `test_api_models.py` regression fixed — import `AudioSpeechRequest` from `audio_models`; re-pinned defaults to the live contract.

## [0.8.55] - 2026-08-31

Patch release — API-key override visibility (#705) + settings.json hardening.

### Fixed
- **Silent cli/env api_key override of `settings.json` (#705, #721).** `Server.__init__` resolved the effective api_key priority (cli `--api-key` > `FUSION_MLX_API_KEY` env > `settings.json auth.api_key`) silently — a cli/env key that differed from the configured settings.json key produced no warning, so clients sending the settings.json key got 401 with no startup signal of the cause. `_resolve_effective_api_key` now emits a `WARNING` when the resolved source is cli or env AND a settings.json key is set AND they differ, naming only the winning source (never the key value). 4 tests added in `tests/unit/test_api_key_priority.py`.
- **`settings.json` file mode tightened to `0o600` (#720).** The plaintext api_key in `settings.json` was written with the default umask mode (often `0o644`, world/group-readable). Save now applies `0o600` (owner read/write only), and load re-applies `0o600` to an existing file if the current mode is broader.

## [0.8.54] - 2026-08-30

Patch release — H3 VideoVAE qk_norm parity fix.

### Fixed
- **H3 VideoVAE attention qk_norm** (#716, closes #715). The MLX port of MiniMax-H3 `VideoVAE` skipped the official `qk_norm` (weightless RMSNorm on query/key before RoPE) declared in `config.json` (`qk_norm_type="rms_norm"`, `qk_norm_affine=false`). This was a silent numerical divergence from the trained model — attention logit scale shifted. Fix adds config-driven `vit_qk_norm_type` / `vit_qk_norm_affine` wired through `TransformerBlock` → `ViT3DDecoder` → `Attention`, applied to q and k before RoPE. `affine=false` means no learnable weights — state dict unchanged. 3 TDD tests added (`tests/unit/test_h3_vae_qk_norm.py`).

## [0.8.53] - 2026-08-30

Patch release — tool-call logits schema extraction crash fix (F-140) + test-debt rescue.

### Fixed
- **Tool-call logits schema extraction crash on malformed tool shapes (F-140).** `_extract_param_schemas` and `validate_param_value` (`api/tool_logits.py`) ran bare `.get()`/`.items()` on tool definitions, so a malformed shape (`parameters: null`/list/scalar, non-dict `properties`, tool or `function` field not a dict) raised `AttributeError` — surfacing as HTTP 500 instead of a clean per-tool skip. Added `isinstance(_, dict)` guards: a malformed tool is skipped (sibling tools still extracted), and a non-dict param schema is treated as no-constraint (value passes). Mirrors the F-031 narrow case plus the full ≥7 known crash family.

### Tests
- Rescued `tests/unit/test_tool_logits_schema_guards.py` from quarantine (was 26f/2p → 28p). Pins the F-140 helper contract: malformed shapes return an empty schema map (never raise), mixed-shape lists keep well-formed siblings, non-dict schema passes validation.

## [0.8.52] - 2026-08-30

Patch release — streaming `/v1/responses` cross-path parity fix (#707).

### Fixed
- **Streaming `/v1/responses` reasoning-item status under `max_output_tokens` (#707).** `_stream_responses` (`routes_internal/responses.py`) hardcoded per-item `"status": "completed"` on the terminal reasoning-item done event, diverging from the non-stream adapter (`build_responses_response`), which flips to `"incomplete"` when `finish_reason == "length"` AND no downstream output shipped (message body stripped or tool_calls present). The stream now mirrors the adapter: reasoning is `"incomplete"` only on a reasoning-only budget cutoff, else `"completed"`.
- **`reasoning_tokens` dropped from stream usage (#707 secondary).** The flat `GenerationOutput` production path never read `completion_tokens_details`, so streaming `usage.output_tokens_details.reasoning_tokens` was silently dropped even when the engine reported it. Now threaded from all three chunk-parse branches (flat / dict / choices-attr) into the terminal `ResponsesUsage`.
- **`response.in_progress` event payload shape.** The streaming `in_progress` event omitted `object`/`model`/`created_at`; now mirrors the `created` event fields.
- **`response.output_text.done` event.** Never emitted on the stream path. Now fires after the last text delta and before any `output_item.done` per the OpenAI Responses SSE contract, gated on a message having shipped.

### Tests
- Added `tests/unit/test_responses_stream_reasoning_status.py` — pins the cross-path parity (reasoning-only-length → `incomplete`, message-then-length → `completed`, reasoning-only-stop → `completed`, usage `reasoning_tokens` echoed). `test_responses_sse_event_order.py`'s two pre-existing failures (`test_response_in_progress_payload_shape`, `test_full_spec_event_order`) now green.

## [0.8.51] - 2026-08-30

Patch release — `--rate-limit 0` disable fix on the model-dir serve path (#692) + Qwen-Image / Qwen-Image-Edit variant registration (#689).

### Added
- **Qwen-Image DiT image variants (#689).** Registered `qwen_image` and `qwen_image_edit` in `ImageGenEngine.VARIANT_MAP`, backed by the vendored `mflux.models.qwen` MMDiT (txt2img `QwenImage` + multimodal-edit `QwenImageEdit`). `_infer_variant` routes HF repo ids (`Qwen/Qwen-Image`, `Qwen/Qwen-Image-2512`, `mlx-community/Qwen-Image-2512-4bit`) to the txt2img variant and `*-edit*` ids to the edit variant (which requires `image_paths`). The edit check runs before the image check because both contain the `qwen-image` substring.

### Fixed
- **`--rate-limit 0` leaked the default limiter on the `serve --model-dir` path (#692).** The module-level `RateLimiter` (`middleware/auth.py`) defaults to `enabled=True` at 60 rpm. `#637` wired `configure_rate_limiter(args.rate_limit, enabled=args.rate_limit > 0)` into `_serve_audio_mode` and `_stage_server_config`, but the third serve path — `_serve_from_model_dir` — built the app directly and never called `configure_rate_limiter`, so the module default leaked and throttled bursty workloads despite the documented-disable flag. The model-dir path now calls `configure_rate_limiter(args.rate_limit, enabled=args.rate_limit > 0)` after the `server._api_key` staging and before `create_app`, matching the `#636` ordering (the limiter is read during app construction the same way the API key is). Regression-pinned in `test_serve_model_dir_uds.py`.

## [0.8.50] - 2026-08-29

Patch release — test-debt rescue: `test_model_auto_config.py` re-joined the active suite (+205 collected tests). No prod code changed.

### Tests
- **`test_model_auto_config.py` rescued** (removed from `tests/unit/debt_modules.txt`, test-debt 124 → 123). All 6 prior failures were stale tests referencing removed/renamed prod symbols, fixed test-only per the migration rule (prod not modified to satisfy quarantined tests):
  - `test_deepseek_v4` asserted `reasoning_parser='deepseek_r1'` for V4/V4-Flash. Prod intentionally returns `reasoning_parser=None` per #893 (codex MED): `_MODEL_PATTERNS` regex `deepseek.*v4` → `ModelConfig(reasoning_parser=None)`, and `_deepseek_template_family` returns `None` for V4. The honest minimal fix is to NOT speculate about V4/V5 reasoning format. Rewrote to assert `None`.
  - `test_table_for_dflash_alias_surfaces_opt_in_flag` asserted `detect_model_config('mlx-community/Qwen3.5-27B-8bit').supports_dflash is True`. `ModelConfig.supports_dflash` is a vestigial dead v1 field, never set `True` in prod. The real opt-in flag is `AliasProfile.supports_dflash2` (from `aliases.json` `supports_dflash2`), covered by `test_dflash_eligibility.py`. False-coverage test asserting dead behavior deleted per Rule 9 (#674 / PR #686 precedent).
  - `test_no_warn_on_v3_alias_with_v3_parser` / `test_warn_on_v3_alias_with_v31_parser` used the dead alias `deepseek-r1-8b-4bit` (renamed to -7b/-14b/-32b; alias removed). Swapped to the working alias `deepseek-v3-4bit` (resolves to `mlx-community/DeepSeek-V3-0324-4bit`, a V3-template checkpoint). Assertions updated: `deepseek_v3` + `deepseek_r1_0528` in-spec on the V3 family; `V3.0` warning string on cross-sub-family `deepseek_v31`.
- File now 205 passed / 0 failed. Active suite: 13092 → 13097 collected (+5 net; the 205-test file replaces a quarantined no-collect slot, but some parametrize rows were trimmed in the stale-test cleanup). Full suite **12451 passed / 0 failed**.

## [0.8.49] - 2026-08-29

Patch release — test-debt rescue: 7 quarantined test files re-joined the active suite (+160 collected tests), plus a cors fixture fix that resolves a latent full-suite failure. No prod code changed.

### Fixed
- **CORS fixture class-identity poison (#641).** `tests/unit/test_cors_env_configurable.py`'s `fresh_app` fixture used `importlib.reload(server_mod)` to reset CORS module state. `reload` re-executes `fusion_mlx.server` and creates a NEW `Server` class object, so `public_api.Server` (bound once at import) was no longer identity-equal to the reloaded copy — broke `test_public_api_reexports_match_internal` (`assert public_api.Server is Server`) only when run in the full suite. Dormant while `test_cors_env_configurable` was quarantined; the rescue activated the polluter. Replaced reload with `monkeypatch.setattr` of `app` + `_cors_mounted=False` + `_cors_origins=None` (auto-reverts after each test → clean per-test state, no class-identity poison). Removed now-unused `import importlib`.

### Tests
- **7 quarantined files rescued** (removed from `tests/unit/debt_modules.txt`): `test_audio_sts`, `test_audio_stt`, `test_audio_tts` (3 audio, Gap B fixtures, no cross-module 429), `test_cors_env_configurable`, `test_r12_m3_responses_stream_leading_items_order`, `test_routes_models_effective_parsers`, `test_v4_multi_session`. All verified genuine — import real prod symbols, not conftest no-op shims (Rule 9). `test_dense_sampler_fastpath` deliberately kept quarantined (passes against the conftest shim, not prod; honors #674 / PR #686). Active suite: 12932 → 13092 collected (+160); full suite 12246 passed / 0 failed.

## [0.8.48] - 2026-08-29

Patch release — staged I2V / VACE / camera conditioning API on `Wan2Backend` (#652). Extends the issue #410 sequential-offload stage API beyond pure T2V so the fusion-comfyui Phase-2 "Transparent Staged Default" covers every Wan2 video path, not just text-to-video. The staged `denoise`/`decode` previously handled only pure-noise T2V; I2V-14B channel-concat, TI2V-5B mask-blend, VACE control latents, and Fun-Camera paths went through the monolith `generate_video(params)`. Now they are stage-encodable.

### Added
- **`Wan2Backend.encode_control(...)` (#652).** Encodes I2V/VACE/camera conditioning up front into a `ControlState` dataclass (`fusion_mlx/video/wan2/stage.py:ControlState`) that the staged `denoise` threads into `run_denoise` bit-exactly mirroring `generate.py`'s per-step conditioning. Dispatches on `model_type`: `vace` → `_prepare_vace_control_latents` → `control_hidden_states`; `i2v` (14B) → VAE-encode first frame + mask → channel-concat `y_i2v` (20ch when `in_dim - vae_z_dim == vae_z_dim + 4`, else 16ch); `ti2v` (5B) → `preprocess_image` + VAE encode → `z_img` + `build_i2v_mask`; camera → reshape `camera_conditions` → `y_camera`. Pure T2V (`image=None`, no camera) returns `None` — the pure-noise path is untouched. Camera skips the VAE-encoder gate; VACE / i2v-channel-concat / i2v-mask-blend require an explicit `load_vae_encoder()` first and raise `RuntimeError("vae_encoder is unloaded; call load_vae_encoder().")` otherwise, matching the existing `dit is unloaded` / `vae is unloaded` stage-gate contract.
- **`Wan2Backend.load_vae_encoder()` / `unload_vae_encoder()` (#652).** Stage entry/exit for the VAE encoder used by `encode_control`. Lazy-loads via the shared `_load_vae_encoder_stage` helper (single weight-loading path, Rule 7). The `vae_encoder` stage flag follows the existing inject-on-load / pop-on-unload convention — it is NOT pre-declared in `_stage_flags`'s base dict.
- **`run_denoise` flat conditioning kwargs (#652).** Conditioning is lifted into `run_denoise` as flat kwargs (`control_hidden_states`, `control_scales`, `y_camera`, `y_i2v`, `z_img`, `i2v_mask`, `i2v_mask_tokens`, `is_i2v_mask_blend`, `is_i2v_channel_concat`); it builds the `ControlState` internally. `denoise(control=None)` stays the T2V pure-noise path.

### Tests
- **Staged I2V/VACE/camera unit suite (#652).** `tests/unit/test_wan2_stage_api.py`: 32 tests covering the 3 new methods + `denoise(control=...)` threading. Dispatch tests for all paths (T2V→`None`, VACE→`control_hidden_states`, i2v-14B→`y_i2v`, ti2v-5B→`i2v_mask`+`z_img`, camera→`y_camera`), the no-VAE-encoder gate (`RuntimeError`), and `run_denoise` kwarg threading (VACE `control_hidden_states`, ti2v `is_i2v_mask_blend`/`i2v_mask`/`z_img`). All fake/mock — no model load. Real-model bit-exact acceptance (staged == monolith, same seed, per variant) gated behind `FUSION_MLX_REAL_MODEL_TESTS` per the #630 convention (4 variants on disk: I2V-14B-480P, TI2V-5B-q8, VACE-14B, Fun-Camera-1.3B).

### Conventions
- `vae_encoder` stage flag is inject-on-load / pop-on-unload (NOT pre-declared), matching the main-branch `unload_vae` `pop` convention. `stop()` and `__init__` base `_stage_flags` dict stays 3 keys (`text_encoder`/`dit`/`vae`).

## [0.8.47] - 2026-08-28

Patch release — distributed KV-cache export/import endpoints (#650). Upstream primitive for fusion-multi-node P3-28 cross-node KV migration: serialize a shard's live KV tensors to base64 `.npy`, restore them on a peer node, resume decode from the prefix without recomputing.

### Added
- **`POST /distributed/kv_cache/export` (#650).** Serializes a shard's live KV-cache key/value tensors (`cache[i].state` → base64 `.npy`) for the shard's `[start, end)` layer slice, returning one entry per layer plus `seq_len` (the cache offset = number of cached tokens). Optional `layer_range` `[start, end)` subset is clamped to the shard's own slice. Reuses the `serialize_activation` b64-`.npy` transport already used by `pipeline_step` activations (bit-exact per mlx dtype, including `bfloat16`). Fails visibly (`400`) if the shard has no active KV cache (no `decode_step` prefill yet) or `seq_len == 0`, on malformed/out-of-slice `layer_range`, and `404` for unknown `shard_id`; oversized payloads hit the `_MAX_ACTIVATION_BYTES` ceiling (256 MiB default, env `FUSION_DIST_MAX_ACTIVATION_BYTES`).
- **`POST /distributed/kv_cache/import` (#650).** Restores previously-exported KV tensors into a loaded model's KV cache via `cache[layer].state = (k, v)` (sets `.offset = seq_len`), then `decode_step` continues as if the prefix had been computed locally. Lazy-inits the full-model-length cache list (`[KVCache() for _ in range(num_layers)]`, same pattern as `decode_step`) if none exists. Fails visibly (`400`) if any layer is outside the shard's slice, if a layer's tensor length `!= seq_len`, if the post-import offset check fails, on empty `layers`, and `404` for unknown `shard_id`.

### Tests
- **KV-cache export/import unit + real-model round-trip (#650).** `tests/unit/test_distributed_kv_cache.py`: 14 mock-based validation/route/round-trip tests (no model load — fake `KVCache` stand-ins with a `.state` property mirroring the real class) covering empty-cache/unknown-shard/bad-`layer_range` rejection, serialized-layer + `seq_len` return, `layer_range` subset, import slice/`seq_len`/empty validation, lazy-init + tensor restore, export→import tensor-equal round-trip, and the two routes (400/404 + 200 round-trip via `TestClient`). Plus one gated real-model acceptance test (`@pytest.mark.real_model` + `FUSION_MLX_REAL_MODEL_TESTS`): prefill → token1; baseline decode token2 (no reset); reset → export fails visibly; re-prefill → export; reset → import; decode same token → MUST equal the baseline token (KV state restored bit-exactly). All pass.

## [0.8.46] - 2026-08-28

Patch release — MiniMax-H3 `last_frame_image` engine-forwarding fix (#687).

### Fixed
- **#687 — `VideoGenEngine.generate` dropped `last_frame_image`.** The engine-layer `VideoGenParams(...)` construction in `fusion_mlx/engines/video.py` forwarded `image=`, `audio=`, `reference_images=`, `quantize=` but omitted `last_frame_image=`, so engine-layer callers (ComfyUI fusion-comfyui plugin, SDK clients using `VideoGenEngine.generate`) could not drive H3 l2va/fl2va last-frame-anchored generation — `params.last_frame_image` stayed `None` and the backend always ran first-frame-only. The HTTP `/v1/videos` route was unaffected (it sets `gen_kwargs["last_frame_image"]` directly). Added `last_frame_image=kwargs.get("last_frame_image")` to the `VideoGenParams(...)` call, mirroring the existing `audio=` / `quantize=` forwarding. `None` default preserves backwards compatibility for all other backends.

### Tests
- **Engine-forwarding regression for `last_frame_image` (#687).** Added `TestEngineForwardsLastFrameImage` to `test_video_quantize_plumbing.py` (mirrors the `quantize` forwarding test): asserts the engine forwards the kwarg into `VideoGenParams`, defaults to `None` when unset, and forwards both first-frame `image=` and last-frame `last_frame_image=` together (fl2va joint). Backend-side coverage already existed (`test_minimax_h3_backend.py`, `test_videos_routes.py`); the gap was the engine layer, which would have caught #687.

## [0.8.45] - 2026-08-28

Patch release — CORS env-var hardening (#675). Ports the four security-adjacent CORS features not landed in #641 and resolves the five tracking `xfail` tests in `test_cors_env_configurable.py`.

### Added
- **`FUSION_MLX_CORS_MAX_AGE` (#675).** Preflight `Access-Control-Max-Age` is now env-configurable (seconds). Malformed/empty values log a WARNING and fall back to a 3600 s default (replaces Starlette's silent 600 s), so preflight results cache longer and OPTIONS traffic drops.
- **`FUSION_MLX_CORS_ALLOW_HEADERS` (#675).** Response `Access-Control-Allow-Headers` is now env-configurable. Env unset → path-appropriate default (see F-091 below). Env present + non-empty → parsed list. Env present + empty → WARNING + fallback.
- **`FUSION_MLX_CORS_ALLOW_CREDENTIALS` opt-in (#675).** Credentials are now opt-in via env (`true`/`1`/`yes`/`on`). Default `False`.

### Changed
- **Credentials default reversed to `False` (#675, reverses #641).** `#641` set `allow_credentials=bool(_cors_origins)`, so any explicit origin auto-enabled `Access-Control-Allow-Credentials: true`. The documented default is now `False`; operators who need cookies must set `FUSION_MLX_CORS_ALLOW_CREDENTIALS=true`. Wildcard `["*"]` origins force `False` per the fetch spec. **Migration:** set `FUSION_MLX_CORS_ALLOW_CREDENTIALS=true` if you relied on the old auto-enable.
- **F-091 header narrowing on the env-driven path (#675).** When origins come from `FUSION_MLX_CORS_ALLOW_ORIGINS` (env), the default `Access-Control-Allow-Headers` narrows from wide-open `["*"]` to `content-type, authorization, x-rapid-mlx-internal`. The legacy `--cors-origins` CLI path keeps `["*"]` (back-compat). **Migration:** env-path operators sending custom headers (`OpenAI-Organization`, `X-Requested-With`, …) must allowlist them via `FUSION_MLX_CORS_ALLOW_HEADERS`.
- **Empty `FUSION_MLX_CORS_ALLOW_METHODS` now warns (#675).** An env value that parses to an empty list (e.g. `" , ,, "`) now logs a WARNING naming the env var and falls back to `POST,GET,OPTIONS` instead of silently broadening.

### Tests
- **CORS env-config suite fully green (#675).** The five `xfail(strict=False)` tests tracking unported Rapid-MLX features (`test_malformed_max_age_falls_back_to_default`, `test_empty_methods_env_warns_and_falls_back`, `test_empty_headers_env_warns_and_falls_back`, `test_credentials_default_false_with_explicit_origin`, `test_env_origins_path_applies_f091_narrowing`) now pass against real env-parse logic. `test_wildcard_logs_warning_and_works` updated to the #675 wildcard+credentials-False contract. `test_cors_env_configurable.py` now 18 pass / 0 fail / 0 xfail.

## [0.8.44] - 2026-08-28

Patch release — TTS `streaming_interval` small-value validation fix + audio server-fixture rebuild rescuing ~75 quarantined xfails.

### Fixed
- **`streaming_interval` rejected too eagerly by Pydantic.** `AudioSpeechRequest.streaming_interval` was constrained `ge=0.1`, which rejected any value below 0.1 with a 422 before the handler ran — defeating the handler's own `MIN_NATIVE_TTS_STREAMING_INTERVAL_SECONDS = 0.01` 400 guard. Relaxed the field to `gt=0.0` (only 0/negative rejected) so the handler owns small-value validation and returns a clean 400 with a diagnostic `detail` mentioning `streaming_interval`. Values `>= 0.01` now pass through to native TTS streaming as intended.

### Tests
- **Audio server-fixture rebuild (Gap B).** `server_audio_client` / `server_tts_client` / `server_sts_client` fixtures rewritten to mount the audio router on a fresh `FastAPI()` app and inject the mock pool via the designed `_get_engine_pool` test seam (previously patched the lazy-built `_server_state` dict, which is not an attr-bag in prod). Inline alias-resolution test bodies patched `_resolve_model` directly. All FastAPI app constructions in the audio suite now override `verify_api_key` + `check_rate_limit` dependencies to `lambda: None`, eliminating a cross-module 429 rate-limit flake (the module-level `RateLimiter` singleton accumulates across ~100 audio tests in one process). 2 TTS `language` tests marked `xfail(strict=False)` — `language` is not in the OpenAI `/v1/audio/speech` spec; TTS omits it by design (mlx-audio `lang_code` is a separate feature). Audio suite now 112 pass / 0 fail / 6 skip / 7 xfail when run together.

## [0.8.43] - 2026-08-28

Patch release — pure-memory-mode 500 fix + test-suite flake stabilization.

### Fixed
- **#681 — `AttributeError` 500 in `preload_matched_blocks` under `hot_cache_only` (pure-memory) mode.** In `hot_cache_only` mode `_cache_dir` is `None` but `save_block` still populates `_index` before the pure-memory early-return; `preload_matched_blocks` then walked the index, called `_get_file_path` (returns `None`), and an unguarded `.exists()` raised `AttributeError` → HTTP 500 on every chat request reaching preload with cold blocks. Guarded `file_path is None` before `.exists()` (#682).
- **Intermittent full-suite flakes.** `test_hard_limit_above_ceiling` compared `hard_limit` and `ceiling` from two separate live memory queries that drifted under load; rewritten to derive all values from a single `_get_ceiling_breakdown()` snapshot and assert the exact invariant. `test_telemetry_cli` help-listing tests used a raw `subprocess.run(timeout=15)` that exceeded 15s under full-suite CPU contention; routed through the file's `_run_cli` helper (30s timeout) (#683).

## [0.8.42] - 2026-08-28

Patch release — VAE-encode public surface, STT/VAE fail-visible guards, launchd TTS timeout, pool status fields, CORS test re-alignment.

### Added
- **VAE-encode surface on `ImageGenEngine` + `public_api` (#653, fixes #670).** `engine.encode(image)` exposes VAE image→latents with batch-norm normalization and packed-channel reshape; round-trip verified against a real Flux2 VAE (#671).
- **`in_use` + TTL fields in pool status (#647).** `GET /v1/models` status now reports per-model `in_use` and idle TTL so clients can decide reuse/eviction (#666).

### Fixed
- **#668 — STT/STS transcription exceptions swallowed before 500.** Audio routes logged only after the handler returned, so a transcription/STS failure produced a bare 500 with no server-side trace. Exceptions now logged before the 500 (#679).
- **#669 — WanVAE.encode accepted unsupported frame counts.** `WanVAE.encode` silently produced corrupt latents for frame counts it cannot handle; it now rejects them up front (fail visible) (#680).
- **#672 — CORS test contract drift.** `test_cors_env_configurable.py` re-aligned to the #641 three-state CORS contract (rescued from quarantine, 13 pass / 5 xfail tracking unported Rapid-MLX features) (#678).
- **#673 — admin UI dead `max_context_window_policy` field.** Dropped the stale policy field from the admin global-settings shape (#678).
- **launchd TTS timeout (#677).** The generated plist now sets `FUSION_TTS_TIMEOUT=600` so long-form TTS generation is not killed by the default 30s launchd wait.

### Tests
- **VLM visual-grounding contract lock (#654, #667).** Regression test pins the VLM image-grounding output shape.

## [0.8.41] - 2026-08-27

Patch release — Hub↔MLX API contract alignment (#646) + client-disconnect metrics (#645).

### Changed
- `POST /v1/models/{model_id}/load` and `/unload` now accept slash-bearing HF repo ids (e.g. `mlx-community/Llama-3.2`) via URL-encoding or raw slash; `/` in the id maps to the registered hyphen id (#646).
- Quantize job terminal status changed from `done` to `completed` (#646).
- gui_compat pool fallbacks (`_resolve_pool_model`/`_unload_pool_model`) now apply the same slash→hyphen resolve as the main load/unload handler, so slash-bearing ids resolve against the pool when the gui router shadows the main route (#646).

### Added
- `source_path` accepted as an alias for `model` on `POST /v1/quantize` (#646).
- `POST /v1/quantize/layered` and its job-status routes now mounted (were written but unreachable) (#646).
- `fusion_mlx_requests_cancelled_total` Prometheus counter for client-disconnected requests, ticked from the live streaming and `/v1/responses` non-stream disconnect handlers (#645).

### Removed
- Dead `_disconnect_guard` streaming wrapper, `_force_abort_request`, and always-no-op telemetry recorder stubs — 0 production callers; streaming routes handle disconnect inline (#645).


## [0.10.1] — 2026-09-19

## [0.8.38] - 2026-08-25

Patch release — HTTP auth infrastructure fix.

- API key priority CLI/env over settings.json (#632, PR #632):
  `Server.__init__` unconditionally ran
  `if self.settings.api_key: set_api_key(self.settings.api_key)`,
  overwriting the CLI/env-resolved key with the `settings.json` key and
  leaving `self.settings.api_key` (read by the `/v1` middleware via
  `global_settings_getter`) as the `settings.json` value. An operator
  launching behind a gateway with `--api-key <X>` (or
  `FUSION_MLX_API_KEY`) while `settings.json` held a different
  `auth.api_key` got 401 "Invalid API key" on every `/v1/*` request
  because the middleware enforced the `settings.json` key, not the
  operator's key. Fix: resolve the effective key once at startup with
  the documented priority `--api-key` > `FUSION_MLX_API_KEY` env >
  `settings.json auth.api_key` (new `_resolve_effective_api_key`
  helper) and sync it to all three read paths (`self.settings.api_key`,
  `set_api_key()`, `cfg.api_key`). Verified live: operator key 200
  (was 401), settings.json key now 401. 5 new unit tests + 1
  `@real_model` live-server test; 444 auth tests pass, 0 regressions.

## [0.8.14] - 2026-08-11

Patch release — Wan2.1-Fun-Camera control_adapter fixes: Conv2d weight
layout, post-patchify token-space injection, camera_conditions log
crash, and i2v channel-concat in_dim gating with stale-config probing.

- Wan2.1-Fun-Camera Conv2d weight layout (#451, closes #451, PR #452):
  `WanModel.sanitize()` passed `control_adapter.conv.weight` through
  without transposing from PyTorch `(out, in, kh, kw)` to MLX
  `(out, kh, kw, in)`. Camera pose conditioning produced garbage
  features. Fix: transpose 4D `control_adapter.*` weights `(0, 2, 3, 1)`.
- Camera adapter post-patchify injection (#453, closes #453, PR #454):
  `WanModel.__call__` injected `control_adapter(y_camera)` into the raw
  latent `x_list` BEFORE `_patchify` (latent space `[C,F,H/8,W/8]`), but
  the adapter output is post-patchify token space `[B,dim,F,H/16,W/16]`
  — a shape-incompatible add. Fix: defer injection to after `_patchify`
  in token space `[B,L,dim]` (transpose + reshape), matching upstream
  ComfyUI `x = patch_embedding(x) + control_adapter(camera_conditions)`.
- camera_conditions log crash (#455, closes #455, PR #454): the generate
  log line used `bool(camera_conditions)`, which raises
  `ValueError: Only length-1 arrays can be converted to Python scalars`
  once camera_conditions is an `mx.array`. Fix: `camera_conditions is not None`.
- i2v channel-concat in_dim gating (#456, closes #456, PR #454): the i2v
  channel-concat path always built `y_i2v = [mask(4), z_video(16)] = 20ch`,
  correct only for in_dim=36 (Wan2.2-14B). For in_dim=32 (Wan2.1-14B,
  Fun-Camera-1.3B) the patch_embedding Conv3d expects 32 channels but
  received 36 → `addmm` shape error (input 128 vs weight 144). Fix: gate
  mask concatenation on `extra_channels == vae_z_dim + 4` (20ch for
  Wan2.2-14B; 16ch video-only for in_dim=32).
- Stale config.json in_dim probing (#456, PR #454): Wan2.1-14B dirs can
  hold an i2v checkpoint with in_dim=36 (from patch_embedding.weight) but
  config.json says 32. `correct_in_dim()` probes the DiT safetensors for
  `patch_embedding.weight` and overrides config.in_dim when it disagrees
  with the weights, mirroring upstream ComfyUI. Wired into all three
  config-load sites (generate.py, wan2 backend, stage.py).

## [0.8.13] - 2026-08-10

Patch release — Flux.2-klein 9B config misclassification fix, image
route alias-resolution 404 fix, flux-2/kokoro aliases, SD3 fp16
quant-reload guard, and TTS audio/speech traceback logging.

- Flux.2-klein 9B config misclassification (#449, closes #449): the
  `_infer_flux2_config` matcher tested the substring "4b" before "9b",
  so quantized model ids like `flux2-klein-9b-4bit` matched "4b" (from
  "4bit") and picked the 4b config (24 heads). The 4b config's
  inner_dim=3072 mismatches the 9b weights' inner_dim=4096, breaking
  the transformer reshape with
  `Cannot reshape array of size 4194304 into shape (1,1024,24,128)`.
  Fix: reorder checks so "9b"/"kv"/"base" are tested before "4b".
  Regression test added. Real-model verified (valid 1024x1024 PNG).
- Image route alias-resolution 404 (#446, closes #446): image
  generation requests with a short alias hit a 404 because the image
  route resolved the model id against the wrong registry. Wired alias
  resolution through the shared `resolve_model_id` path so aliases
  like `flux-2` and `kokoro` resolve before the route lookup.
- flux-2 / kokoro aliases (#447, closes #447): added `flux-2` ->
  `flux2-klein-9b-4bit` and `kokoro` -> `Qwen3-TTS-12Hz-1.7B-Base-8bit`
  to `model-config.json` aliases.
- SD3 fp16 quant-reload guard (#435, closes #435):
  `SD3Pipeline._load_transformer_and_vae` ran `nn.quantize` then
  unconditionally reloaded `load_transformer`, which overwrote uint32
  quantized weights with fp16 checkpoint tensors and broke
  `quantized_matmul` on SD3-Medium. Fix: only reload when the
  checkpoint has quant metadata (.scales/.biases/.qweight); fp16
  checkpoints skip the reload.
- TTS audio/speech traceback logging (#450, closes #450): the
  `/v1/audio/speech` endpoint swallowed engine-load, streaming, and
  synthesize exceptions into a bare 500 with no traceback, making
  failures undiagnosable. Added `logger.exception` to all three
  swallowed except blocks. (The 500 itself no longer reproduces after
  the alias work; the logging is for future diagnosability.)

## [0.8.12] - 2026-08-08

Patch release — GGUF load guard, Wan2 staged VAE decode cross-thread
fix, and a DPO logprobs TypeError fix.

- GGUF load guard (#423): mlx-lm/mlx-vlm/mlx-embeddings have no GGUF
  load path (mx.save_gguf is one-way export); loading a .gguf file or
  GGUF-only dir crashed with an opaque error. New shared guard
  `fusion_mlx/engine/gguf_guard.py` (`assert_not_gguf`) is called
  before every load entry (LLM/VLM/Embedding/Reranker ×3) and raises a
  clear `GGUFLoadError` pointing at `mlx-community` repos or
  `POST /v1/convert`. Non-GGUF targets are a no-op. 10 unit tests.
  Closes the "GGUF 加载桥" audit action item; duplicate-engine debt
  tracked in #422.
- Wan2 staged VAE decode Stream fix (#419, closes #418): the Phase-2
  staged pipeline raised `There is no Stream(gpu, N)` at VAE decode
  because a lazy denoised latent crossed threads. Fix: `mx.eval` the
  5D batch projection on the executor thread before returning; slice
  `latent[0]` inside `_decode` on the executor thread. Real-model e2e
  (Wan2.1-T2V-1.3B) passes, sequential offload confirmed.
- DPO logprobs TypeError fix (#421, closes #420): `_ref_logprobs_pair`
  called `mx.sum` on a Python list; convert to `mx.array` first.

## [0.8.11] - 2026-08-08

Patch release — Wan2 video backend pipeline stage API (#410/#416),
and VL cold-start crash fix verified (#413 closed).

- Wan2 pipeline stage API (#410, PR #416): refactors the Wan2 video
  backend into a staged pipeline so `Wan2Backend` exposes the issue #170
  stage contract (10 methods: `load_text_encoder`/`encode_text`/
  `unload_text_encoder`, `load_dit`/`denoise`/`unload_dit`,
  `load_vae`/`decode`/`decode_tiled`/`unload_vae`). New
  `fusion_mlx/video/wan2/stage.py` shares the weight-loading path with
  `generate.py`. Unblocks Fusion-ComfyUI Phase-2 sequential-offload flow
  (load → use → unload each component so only one heavy model holds
  memory at a time). Text-to-video scope; I2V/VACE stay on the
  monolithic `generate()` path. 20 new unit tests, full suite 8110
  passed 0 failed.
- VL cold-start crash (#413): closed as fixed. Verified on main
  (post-v0.8.10) that cold-start first VL request against
  `Qwen2.5-VL-7B-Instruct-4bit` returns HTTP 200 with no
  `There is no Stream(gpu, N)` error. Root cause (#411/#414, MLX 0.31.3+
  cross-stream weight binding) fixed by binding VLM load to a dedicated
  single-worker MLX executor.

## [0.8.10] - 2026-08-07

Patch release — preference-alignment training, QLoRA quantized-base
fine-tuning, speculative-decoding benchmark, and a VLM cross-stream
load fix.

- DPO/ORPO preference training (#399): new `DPOConfig`/`DPOTrainer`
  pipeline with DPO reference-model loss and ORPO odds-ratio (no ref
  model) variants, exposed via `POST /admin/api/fine-tune/dpo/jobs` and
  `POST /admin/api/fine-tune/orpo/jobs` (+ list/status/cancel routes).
  `DPOService` runs the job queue; saved adapters reuse the existing
  `tree_flatten` adapter path. 15 unit tests cover config validation,
  service lifecycle, and both loss paths.
- QLoRA fine-tune (#402): `FineTuneConfig` gains `quantize_base` /
  `quant_bits` and a `qlora` `fine_tune_type`. Quantizes the frozen base
  weights (4/8-bit) so larger models fit in VRAM during LoRA training,
  then dequantizes for adapter merge/save.
- Speculative-decoding benchmark (#388): `scripts/bench_spec_decode_388.py`
  streaming bench + `BENCHMARK_SPEC_388.md` report. EAGLE3 on
  Llama-3.1-8B-Instruct (dense KV-cache) = 1.445× @ 63.4% acceptance on
  short generation, degrading to 1.033× @ 47.3% on long generation. A
  generic draft model was a 0.78× slowdown (24.6% acceptance) — an
  EAGLE3-trained draft is required, not a generic LM. The PRD target
  Qwen3.6-27B-mxfp8 is hybrid GDN (recurrent `ArraysCache`), so
  draft-model/EAGLE3 spec is auto-gated off by design (`spec_eligible =
  not model_has_recurrent_cache(model)`); only N-gram/suffix/prompt-lookup
  spec runs there — use DFlash for that model.
- VLM cross-stream load fix (#411): MLX 0.31.3+ binds model weights to the
  stream of the thread that first touches them. The VLM on-demand load ran
  on `get_executor("io")` (a 2-worker pool without MLX stream init), so
  weights bound to an io-worker thread's stream while vision-prep + prefill
  ran on the engine's `mlx_executor` → cross-stream access raised
  `There is no Stream(gpu, 0) in current thread` on every VL request when a
  text model was already warm. Load now runs on a dedicated single-worker
  `ThreadPoolExecutor` with `initializer=_init_mlx_step_thread`, reusing
  the engine's owning thread/stream so load + prefill share one stream.
- CI: fixed ruff I001 in `engines/vlm.py` (stdlib import wedged mid
  first-party block) that blocked PR #414's lint job.

## [0.8.9] - 2026-08-07

Patch release.

- LoRA allowed-dirs startup race (#394): `FUSION_LORA_ALLOWED_DIRS` hit a
  startup-order race — `EnginePool` cached an empty allowed-list at init
  (constructed before `server.py`'s auto-add of `~/.fusion-mlx/adapters`),
  then rejected all per-request adapters. `server.py` also joins the env
  with `:` while the historical contract documented `,`, so a colon-joined
  list parsed as one literal segment. `_resolve_allowed_adapter_dirs()`
  now accepts both `,` and `:`; `_validate_adapter_path()` re-resolves from
  env on each call (falls back to the cached list only when env is empty),
  so the late auto-add takes effect.
- Standalone route-guard default (#398): since v0.7.0 `route_guard`
  enforces `X-Fusion-Route` by default; the gateway injects it, but
  `start.sh` is the standalone launcher (loopback, no gateway) — so every
  local /v1/* call was rejected. `preflight()` now defaults
  `FUSION_ROUTE_WARN_ONLY=true` when unset. Gateway deployments override
  with `=false`; pre-existing values are never clobbered.
- Rescued quarantined `test_admin_auth.py` back into the CI gate: fixed
  stale assertions (bound-name patch target for `TestCheckUpdate`,
  loopback-only `skip_api_key_verification` for `TestSkipAdminAuth`,
  renamed `fusionmlx_admin_session` cookie for `TestSessionCookieName`).

## [0.8.8] - 2026-08-07

Patch release.

- Fine-tune models-list route (#397): add static route
  `GET /admin/api/fine-tune/jobs/models` aliasing the existing
  `list_finetunable_models` handler, registered before the parameterized
  `/api/fine-tune/jobs/{job_id}` route. Previously the parametric route
  captured `job_id=="models"` and returned `404 Job not found: models`,
  breaking fusion-trainer's model enumeration. The legacy
  `/api/fine-tune/models` path is unchanged (backward compatible). Same
  payload: `[{model_id, model_type, model_path, loaded}]`.

## [0.8.7] - 2026-08-07

Patch release.

- Incremental `tool_call_delta` streaming (#385): wire the dormant
  `extract_tool_calls_streaming` into the streaming chat generator so tool
  calls emit as `delta.tool_calls` SSE mid-generation (OpenAI standard)
  instead of waiting for `gen.finished` all-at-once. Opt-in only when
  `request.tools` is present; non-tool streams are byte-identical
  (backward compatible). Reuses existing tool parsers via
  `_resolve_streaming_tool_parser` (profile/registry -> `"auto"` fallback);
  dedups emitted calls by `index`. The `gen.finished` finalize fallback is
  preserved (skips re-emit when already streamed; emits all-at-once when no
  inline detection fired).
- Prefix cache session-agnostic documentation (#386): document that the
  prefix cache is keyed purely by token-prefix chain hash (no `session_id`
  dimension), so forked sessions share prefix KV automatically. Closed by
  design; no code change.

## [0.8.6] - 2026-08-05

Patch release.

- In-place LoRA swap (#389): keep a single base engine resident and swap the
  LoRA adapter onto it in place via mlx_lm's `LoRALinear` machinery
  (`load_adapters` / `remove_lora_layers`) instead of reloading the full base
  model per adapter. Correct for 4-bit / 8-bit quantized bases (low-rank arrays
  added beside the quantized linear, never fused into packed weights) and
  allocates no second base copy. A per-base `asyncio.Lock` serializes the
  apply → infer → restore window; bare-base requests wait for any in-flight
  swap to restore. Opt-in via `FUSION_LORA_INPLACE_SWAP=1` (default OFF
  preserves the existing per-adapter derived-engine behavior). Switch latency
  ~7 ms apply / ~1 ms restore on Qwen3-0.6B-4bit. See
  [docs/lora-inplace-swap.md](docs/lora-inplace-swap.md).

## [0.8.5] - 2026-08-05

Patch release.

- Accept HuggingFace repo ids in model resolution (#372): `/v1/chat/completions`
  (and all OpenAI/Anthropic routes) now accept HF repo ids like
  `mlx-community/Qwen3-0.6B-4bit` in addition to registry short names. The
  engine pool normalizes a repo-id request to the discovered entry whose
  `source_repo_id` matches (case-insensitive) before lookup, so clients using
  the OpenAI-standard `org/repo` form no longer hit an opaque 502 through the
  gateway; unmatched ids still raise a clear `ModelNotFoundError` (404) listing
  available short names.
- Fix stale `--lora-path` CLI help (#390): the help text and inline comment
  claimed "Runtime hot-swap is not yet supported", contradicting the
  per-request adapter hot-swap already implemented in `engine_pool`
  (`_adapter_key`/`_make_adapter_entry`, wired into the OpenAI/Anthropic routes
  via the request `adapters` field). Help text now reflects that per-request
  adapter hot-swap is supported.

## [0.8.4] - 2026-08-05

Patch release.

- Add Windows CUDA backend node (#365): optional vLLM-powered
  OpenAI-compatible server for heavy LLM inference (DeepSeek 70B / Qwen 72B
  FP8) on Windows CUDA hosts. New `fusion-mlx cuda-node` subcommand builds a
  FastAPI app embedding vLLM's `AsyncLLMEngine`, serving `/health`,
  `/v1/models`, `/v1/chat/completions`, `/v1/completions`. The node
  self-registers with the cluster via mDNS under `platform=windows-cuda` so a
  fusion-gateway can route heavy-model intents to it (gateway-side platform
  routing landed in v0.8.0). Platform detection (`FUSION_PLATFORM` env →
  `sys.platform` + CUDA probe → `mac`) surfaces a `platform` TXT record on
  every node's mDNS advertisement. vLLM is imported lazily so the package
  stays importable on Mac; starting the node without vLLM raises a clear
  `RuntimeError`. LLM-only scope (diffusion-on-CUDA tracked separately).
  See [docs/cuda-node.md](docs/cuda-node.md).

## [0.8.3] - 2026-08-05

Patch release.

- Add Stable Cascade image generation: native MLX port of the Würstchen
  3-stage pipeline (#370). Unified `StableCascadeUNet` serves both the
  prior (`switch_level=(False,)` → `UpDownBlock2d` 1×1 mapping, no
  spatial change) and decoder (`switch_level=None` → `Conv2d(k=2,s=2)`
  down / `ConvTranspose2d(k=2,s=2)` up), with a PaellaVQModel
  decode-only VQGAN and a CLIP-ViT-bigG text encoder. DDPM-Würstchen
  scheduler (cosine `_alpha_cumprod`, `linspace(1.0,0.0,steps+1)`
  timesteps). Wired into the `image_gen` engine (`stable_cascade`
  variant, auto-detected from `cascade`/`wuerstchen` model names) and
  the `/v1/images/generate` API. Validated end-to-end with real
  stabilityai weights (prior 1550/1550, decoder 1726/1726, VQGAN
  121/122, CLIP 517/517 keys). See [docs/cascade-image.md](docs/cascade-image.md).

## [0.8.2] - 2026-08-06

Patch release.

- Add SDXL image generation: native MLX port of
  `StableDiffusionXLPipeline` with CosXL (`cosxl_edit`) and SDXS variant
  support (#371). Dual text encoders (CLIP-L + OpenCLIP-G, cross-attn
  dim 2048), EulerDiscreteScheduler, AutoencoderKL. Wired into the
  `image_gen` engine (`sdxl`/`cosxl`/`sdxs` variants) and the
  `/v1/images/generate` API. Validated end-to-end with real
  `stabilityai/stable-diffusion-xl-base-1.0` weights.

## [0.8.1] - 2026-08-06

Patch release.

- Fix background fine-tune jobs crashing with `BrokenPipeError` when tqdm
  flushes the closed stderr pipe of the background service (#381). The
  `train()` call is now wrapped in `redirect_stderr(io.StringIO())` so
  tqdm writes to an in-memory buffer instead of the dead pipe.
- Fix 7 pre-existing full-suite test failures that blocked CI green on
  main (#380): url_safety shadowing in the security test fixtures and a
  vlm video load_video path mismatch. No behavior change to runtime code.
  Unit suite now 7937 pass / 0 fail locally; CI test (3.11) drops from a
  2h+ hang to ~15m.

## [0.8.0] - 2026-08-06

Stable Diffusion 3-Medium full MLX txt2img (#369). From-scratch MLX port
of the SD3-Medium MMDiT (24 joint transformer blocks, inner_dim=1536,
joint_attention_dim=4096, pooled_projection_dim=2048) + AutoencoderKL
VAE + FlowMatchEuler rectified-flow scheduler, in `fusion_mlx/image/sd3/`.
Text encoders reuse mflux T5-XXL + CLIP-L (CLIPEncoder) alongside a
custom parametrized CLIPTextModel for CLIP-G (20 heads). Wired into the
image engine: `/v1/images/generate` with `model="sd3-medium"` auto-detects
the sd3 variant, supports `negative_prompt` and `shift` (unlike Flux).
fp8 T5 (`t5xxl_fp8_e4m3fn.safetensors`, decoded via torch) is preferred
over sharded fp16 with automatic fallback. `SD3_LOCAL_DIR` +
`SD3_*_SUBFOLDER`/`_FILE` env vars allow offline/local weight resolution.
Real-model E2E validated (CLIP-L+CLIP-G+T5+MMDiT+VAE → PIL). 28 unit
tests in `test_image_gen_sd3.py`.

## [0.7.11] - 2026-08-05

Video DiT diffusion throughput optimization (#367). HunyuanVideo and
Cosmos diffusion loops ran two full-latent DiT forwards per step
(uncond + cond, standard CFG) — at production frame counts (57-121
frames) every video DiT workflow (2B/7B/13B) exceeded the 1800s budget
before reaching VAEDecode. This release fuses the uncond+cond pair into
a single batched B=2 forward (both DiTs are batch-safe along dim 0),
halving the per-step forward count for ~2x throughput with no quality
change. A single-forward shortcut skips the uncond branch entirely when
`cfg_scale <= 1.0` (useful for guidance-distilled / low-cfg workflows).
Step-level it/s INFO logging replaces the previous debug-only line so
hangs vs. slow steps are diagnosable and ComfyUI can report progress.

### Performance
- HunyuanVideo (`fusion_mlx/video/hunyuanvideo/generate.py`): CFG
  batched guidance (B=2 fused forward), `cfg<=1.0` single-forward
  shortcut, step-level it/s INFO logging.
- Cosmos (`fusion_mlx/video/cosmos/generate.py`): same batched CFG,
  single-forward shortcut, and it/s logging. Masks broadcast to B=2.
- Wan2/VACE already used batched CFG — unchanged.

### Notes
- Verified on real models (HunyuanVideo 13B DiT + Cosmos 7B DiT,
  3-step diffusion): batched vs. two-pass converge with no NaN; relative
  latent diff <1% (Hunyuan 0.86%, Cosmos 0.25%). The residual is MLX
  fp32 kernel reordering across batch sizes — within CFG guidance
  tolerance, does not accumulate across steps.

### Fixed
- `tests/unit/test_gen_acceleration_knobs.py`: update `TestImageGenKnobFlow`
  mocks for the FLUX.1 path (`mflux.models.flux.cli.flux_generate.Flux1`,
  `ModelConfig.schnell()/dev()`) introduced by #368/#375; 3 pre-existing
  failures resolved.

## [0.7.10] - 2026-08-05

Remove the dead engine-method guided-decoding branch on `/v1/responses`
(#373). The route read `engine.supports_guided_generation` and called
`engine.generate_with_schema(...)`, but no engine class defines either
symbol — the branch was dead code and a latent `AttributeError`. The
live constrained path on `/v1/responses` is the R12-4 post-generate
validation branch (`use_strict_postgen_validation`), which is buffered-
only by design (the Responses surface has no guided-streaming SSE
helper).

### Fixed
- **#373 - Dead guided-decoding branch on `/v1/responses`.** Removed the
  `use_guided` / `engine.generate_with_schema` /
  `engine.supports_guided_generation` references from
  `fusion_mlx/routes_internal/responses.py` (`_resolve_strict_context`
  and the `_non_stream` dispatch). Strict `json_schema` requests now go
  straight to the R12-4 post-generate validation + single-repair-retry
  path (the only live constrained path on this surface). Live constrained
  decoding for the chat surface runs through the grammar-compiler
  (xgrammar/llguidance) path in `openai_routes.py`, unchanged. The unused
  `validate_output_against_schema` import was dropped.

### Removed
- `tests/unit/test_responses_chat_template_kwargs.py`: deleted the
  `TestBatchedEngineGuidedHonorsEnableThinking` class (3 tests pinning
  the removed `BatchedEngine.generate_with_schema` +
  `shared_apply_chat_template` contract, previously `@pytest.mark.skip`)
  and `test_strict_via_guided_path_also_auto_disables` (asserted the
  removed `engine.generate_with_schema` call). Simplified the `_Engine`
  mock (dropped `supports_guided` / `generate_with_schema` / `guided_calls`
  / `guided_text`). 15 tests remain green.

## [0.7.9] - 2026-08-05

Fix non-streaming chat completions returning empty `content` for Qwen3
thinking models when speculative decoding finishes the request (#364).

### Fixed
- **#364 - Non-stream `content: null` on Qwen3 thinking models.** The
  EAGLE3 draft-model speculative-decode path (`spec_decode_step` in
  `scheduler/spec_decode.py`) finished the request without setting
  `out.output_text` on the final `RequestOutput`. Non-streaming reads
  `output_text` off the merged final output (`engines/batched.py` →
  `clean_special_tokens`), so `content` came back empty while
  `completion_tokens` was still billed. Streaming (which accumulates
  `new_text` per-token) was unaffected. Mirrored the `output_text`
  decode + assignment already present in the sibling `ngram_spec_step`
  and `dflash_spec_step` finish paths.
- **#364 - `enable_thinking` dropped on `/v1/responses`.** The route
  set `enable_thinking` as a top-level chat kwarg, but `engine.chat`
  only forwards `chat_template_kwargs` to the chat-template render, so
  the Qwen3 template ran in default thinking-on mode and a
  `max_tokens`-truncated response lost the visible answer. Routed
  `enable_thinking` through `chat_template_kwargs` and applied the
  shared disable-by-default (`resolve_enable_thinking_default`) on both
  the stream and non-stream paths, matching the `/v1/chat/completions`
  behavior.
- **Test debt - stale mock targets after `vllm_mlx`→`fusion_mlx` rename.**
  `test_responses_chat_template_kwargs.py::TestAdapterForwarding`
  patched `vllm_mlx.service.helpers.get_config`; corrected to
  `fusion_mlx.config.get_config` (where `_get_cfg_attr` actually
  imports it).

### Skipped
- **#373 - Guided-decoding drift.** Skipped
  `TestBatchedEngineGuidedHonorsEnableThinking` (3 tests): pins
  `BatchedEngine.generate_with_schema` + `shared_apply_chat_template`,
  which were removed when guided decoding moved to the standalone
  `api/guided.py` helper. The `/v1/responses` route still calls the
  removed engine methods; tracked separately in #373.

## [0.7.8] - 2026-08-05

Expose GRPO / logprob endpoints to support real reinforcement-learning
training (#363).

### Added
- **#363 Phase 1 - `logprob` endpoint.** `POST /admin/api/fine-tune/logprob`
  returns `{logprob, token_count, per_token}` for a prompt+completion pair
  under a teacher-forcing single forward pass. Optional `adapter_path`
  scores under a LoRA adapter via native `mlx_lm.load(adapter_path=...)`.
  Backed by `fusion_mlx.training.logprob.compute_logprob` (handles both
  bare-logits and `(logits, cache)` model return shapes).
- **#363 Phase 2 - GRPO training endpoints.**
  - `POST /admin/api/fine-tune/grpo/jobs` creates a Group Relative Policy
    Optimization training job (LoRA policy, on-demand base-model reference).
  - `GET /admin/api/fine-tune/grpo/jobs`, `GET .../{id}`,
    `POST .../{id}/cancel`, `DELETE .../{id}`, `GET .../{id}/stream` (SSE).
  - `fusion_mlx.training.grpo.GRPOTrainer`: PPO-clipped policy loss with
    group-normalized advantages, `generate_step` sampling, configurable
    reward endpoint (`POST {prompt, completions} -> {rewards}`) with a
    length-based fallback, AdamW optimizer over LoRA params.
  - `fusion_mlx.training.grpo_service.GRPOService`: job queue mirroring
    `FineTuneService` lifecycle (persisted to
    `~/.fusion-mlx/adapters/grpo_jobs.json`), load-on-demand reference model
    evicted after each step.

## [0.7.7] - 2026-08-05

Implement the missing `fusion_mlx.positioned_kv_cache` module (#360).

### Added
- **#360 - `positioned_kv_cache` module.** Implements
  `positioned_update_and_fetch(cache, keys, values, position)` — a
  non-appending write that places keys/values at an arbitrary position
  in MLX-LM `KVCache` / `QuantizedKVCache` layers (buffer grows
  step-aligned via `_grow_kv_cache`, offset advances to
  `max(offset, position+num_steps)`). Operates on plain cache layers
  without subclassing, so layers still round-trip through
  `mlx_lm.save_prompt_cache` / `load_prompt_cache`. This is the
  pre-checkpoint write contract referenced by
  `runtime/disk_kv_checkpoint.py:443`. 11 unit tests
  (`tests/unit/test_positioned_kv_cache.py`): positioned writes on
  dense + quantized caches, step-aligned growth, offset semantics,
  negative-position rejection, and save/load round-trip for both cache
  types. The `disk_kv_checkpoint.py` TODO updated to reflect the module
  now exists; the scheduler hook that drives that checkpoint path
  remains unmigrated (tracked by
  `tests/unit/test_scheduler_disk_kv_hook.py` skip-tests).

## [0.7.6] - 2026-08-05

Fine-tune queue-stuck fix (#361) + source-code TODO hygiene.

### Fixed
- **#361 - second fine-tune job stuck in `queued`.**
  `FineTuneService.start_processing()` gated on a sticky `_running` flag
  that was set on the first job and never cleared — so every subsequent
  job was enqueued but `_process_queue()` was never called and the job
  stayed `queued` forever. `_running` is now treated as a one-time
  "initialized" marker (not a concurrency gate); `start_processing()`
  always calls `_process_queue()`, and `_current_job_id is not None` is
  the sole concurrency guard (it already was). Regression tests:
  `test_second_job_processed_after_first_drains`,
  `test_start_processing_idempotent_when_running`.

### Maintenance
- **Stale TODOs removed.** Three placeholder TODOs in
  `runtime/diffusion_lane.py` and `doctor/__init__.py` referenced
  modules that now exist (`model_aliases.resolve_profile`,
  `scheduler.BackpressureError`/`SchedulerConfig`, `bench.tier_runner`)
  — replaced with factual comments.
- **#360 - `fusion_mlx.positioned_kv_cache` not implemented.** The one
  genuinely-missing module referenced by `runtime/disk_kv_checkpoint.py`
  (lines 99/130/443, for `positioned_update_and_fetch` pre-checkpoint
  writes) now has a tracking issue (#360); the in-source TODO updated to
  reference it.

## [0.7.5] - 2026-08-05

Regression-test coverage for the OCR model enumeration crash (#359).

### Tests
- **#359 - `GET /v1/ocr/models` regression tests.** The crash
  (`AttributeError: 'EnginePool' object has no attribute 'engines'` at
  `ocr_routes.py:132`) was fixed on `main` in commit `0c15ff6` by switching to
  the public accessors `get_loaded_model_ids()` + `get_entry()`, but had no
  test coverage. Added `TestListOcrModelsRoute` to `tests/unit/test_ocr_routes.py`
  (2 cases): lists only `is_ocr_model` engines via the accessor contract, and
  no crash on an empty pool. Uses `MagicMock(spec=VLMBatchedEngine)` so the
  route's `isinstance` filter is exercised.

## [0.7.4] - 2026-08-05

Cross-host gateway shared-secret authentication (#352).

### Security
- **#352 - `FUSION_ROUTE_TOKEN` shared secret.** When the `FUSION_ROUTE_TOKEN`
  env var is set, `X-Fusion-Route` is upgraded from spoofable routing provenance
  to a credential: its value must equal the token, validated with
  `hmac.compare_digest` (constant time). Missing/mismatched → `403
  invalid_route_token`. When unset (default), the header keeps its
  presence-only check from #343 — no behavior change for existing single-host
  deployments. Validation lives in `RouteGuardMiddleware` (ASGI layer), so it
  applies uniformly before any route handler. Health probes (`/`, `/health`,
  `/healthz`, `/readyz`, `/livez`, `/openapi.json`, `/docs`, `/redoc`,
  `/favicon.ico`) and `OPTIONS` preflight remain exempt. The token is enforced
  even under `FUSION_ROUTE_WARN_ONLY=true` (stricter wins), so a cross-host
  gateway can't be accidentally downgraded to warn-only. Added
  `tests/unit/test_route_guard_token.py` (8 cases).

## [0.7.3] - 2026-08-05

Packaging fix to enable the PyPI first release (#348). The five git-commit-pinned
dependencies violated PyPI's no-direct-dependency policy
(`400 Can't have direct dependency: mlx-lm @ git+https://...`), blocking upload.

### Packaging
- **#348 - PyPI direct-dependency fix.** Replaced the five `@ git+...@<commit>`
  pins with precise PyPI `==` version pins that map to the same upstream code:
  `mlx-lm==0.31.3`, `mlx-embeddings==0.1.0`, `mlx-vlm==0.5.0`,
  `dflash-mlx==0.1.7`, `mlx-audio[tts,stt,sts]==0.4.3` (audio extra). Both the
  `[project] dependencies` and `[tool.uv] override-dependencies` sections updated.
- **Supply-chain integrity migration.** Replaced `scripts/verify_git_pins.sh`
  (validated git commit SHAs) with `scripts/verify_pypi_hashes.sh`, which locks
  and verifies the SHA256 of each pinned wheel + sdist against pypi.org's
  published digests. Run with `bash scripts/verify_pypi_hashes.sh` (5/5 OK).

## [0.7.2] - 2026-08-05

Patch release shipping fixes for #355, #356, #357, a latent converter weight-loading bug, and CI lint repairs.

### Reliability
- **#355 - load admission KV headroom.** Admission projection now reserves `min(max_kv_cache_memory, 2 GiB)` for the live KV cache + activations, using the last observed post-load footprint when available. Closes the weights-only under-projection that admitted models which then OOMed under concurrent load. Tunable via `FUSION_MLX_ADMISSION_KV_HEADROOM_GB` (0 disables).
- **#357 - `/v1/models/status` route shadowing.** The status route is now registered before the `gui_compat` catch-all `/v1/models/{model_name}`, so status is reachable.
- **Converter SIM118 breakage (latent).** `migrate/converter.py` iterated a `safetensors.safe_open` handle with `for key in f:`, which raises `TypeError` (safe_open has no `__iter__`). Restored `for key in f.keys():` with `# noqa: SIM118`. Runtime weight-mapping path; no test coverage.

### Observability / Docs
- **#356 - unset `iogpu.wired_limit_mb`.** When the sysctl is unset and the Apple Metal cap is within the static ceiling, the startup log is raised from `DEBUG` -> `INFO` with the actionable `sudo sysctl iogpu.wired_limit_mb=N` hint. New README subsection documents when/how to set the sysctl, value guidance, and persistence via `/etc/sysctl.conf`.
- **Admin active_requests counting** restored to a precise count.

### CI/CD
- **Lint job runs on Python 3.13.** black's AST safety check needs runner Python >= highest `target-version` (py313). Bumped `.github/workflows/ci.yml` lint job from 3.12 -> 3.13.
- Reformat `tests/unit/test_active_models_visibility.py` (committed unformatted).


## [0.10.1] — 2026-09-19

### Security
- **Path traversal fix.** `control_video`, `control_mask`, `reference_images`, `camera_conditions` in video routes now validated with `is_safe_local_path()` / `is_safe_url_with_dns()` via new `_validate_path_param()` helper.
- **Auth on all API routes.** 5 previously unauthenticated route files now require `verify_api_key`: `bench_routes`, `analyze_routes`, `migration_routes`, `recommend_routes`, `recommend_batch_routes`.
- **Anonymous access warning.** Server startup logs a WARNING when no API key is configured, guiding operators to set `FUSION_MLX_API_KEY` for production.

### CI/CD
- **Security scanning.** New `security` CI job: `pip-audit` (dependency vulnerabilities) + `bandit` (SAST).
- **Coverage reporting.** `pytest-cov` integrated: `--cov=fusion_mlx --cov-report=xml --cov-fail-under=40`. Coverage config in `pyproject.toml`.
- **Pre-commit hooks.** `.pre-commit-config.yaml` with ruff, ruff-format, trailing-whitespace, end-of-file-fixer, check-yaml, check-added-large-files.

### Reliability
- **Graceful shutdown timeout.** uvicorn `timeout_graceful_shutdown=15` seconds for in-flight request drain.

### Documentation
- **Security Architecture** section in `docs/architecture.md`: auth flow, path safety policy, SSRF protection.
- **Video Generation Pipeline** section: Wan2 backend dispatch, adapter injection, NHWC layout GOTCHA.

### Tests
- **test_url_safety.py**: 11 tests for SSRF, path traversal, null byte, file URI handling.
- **test_auth.py**: 4 new middleware auth tests (anonymous, valid key, wrong key, missing key).

## [0.5.11] - 2026-07-30

### Added
- **Wan2.1-Fun-Camera support (#254).** SimpleCameraAdapter (PixelUnshuffle + Conv2d + ResidualBlocks) for camera pose control. Auto-detection from config.json `add_control_adapter` field. `camera_conditions` parameter through API → backend → generate pipeline.
- **`/v1/node/load` endpoint (#264).** Node-level load snapshot API.

### Fixed
- **Flaky GUI integration test.** `test_memory_auto_unload` now skips when GUI server not running (socket probe + `@gui_required` decorator).

### Changed
- **Branch cleanup.** All 13 merged feature/fix/wire branches deleted (local + remote). Only `main` remains.

## [0.5.8] - 2026-07-29

### Added
- **Debt paydown #50/#71/#80** (PR#240). Removed dead ServerConfig fields (`enable_tool_logits_bias`, `enable_audio_lane`), simplified `_sync_config()`, deleted `routes_internal/completions.py` shim, fixed 7 broken test imports, xfail 4 overflow tests, autouse video pool reset fixture.
- **T5 bfloat16 default + VAE sanitize** (PR#247). Default T5 encoder to bf16 (fp16 overflows on long sequences). Wan2 VAE NaN→0 replacement before clip.
- **`/v1/migration-level` endpoint** (PR#235). Model adaptation assessment API.
- **`/v1/recommend/batch` endpoint** (PR#236). Multi-model evaluation API.
- **`/v1/quantize/layered` endpoint** (PR#237). Per-layer quantization config API.
- **`/v1/benchmarks` endpoint** (PR#238). Real performance data API.
- **`/v1/analyze` endpoint** (PR#239). Model structure analysis API.

## [0.5.7] - 2026-07-28

### Added
- **VACE-14B E2E validated.** T2V coherent 832×480 (4 steps, ~185s on M5 Max). fp8 T5→bf16 auto-detect (fp16 overflows in attention). Control branch + weight remap + generate wiring.
- **UniWorld-V1 pure-MLX backend.** Qwen2.5-VL+SigLIP2+Flux. 65 unit tests.
- **Open-Sora V2 pure-MLX backend.** Flux MMDiT 11B (DoubleStream+SingleStream+3-branch CFG I2V). 26 unit tests.
- **CogVideoX pure-MLX backend.** 2B/5B (2B=no RoPE/Conv2d patch, 5B=3D RoPE/Linear patch). 42 unit tests.
- **Logprobs cross-layer plumbing for streaming chat.** Scaffolding landed, population deferred.

### Fixed
- **fp8 T5 encoder produced 100% NaN.** fp8 weights dequantized to fp16 → q/k/v values ~4000 → attention dot products overflow fp16 ±65504 range. Auto-detect uint8/int8 weights → default to bf16.
- **Wan2 config fallback + VACE backend registration.** model_type detection edge cases.
- **Video backends mx.load + float16 cast + expand_dims.** Weight loading consistency.
- **#228: 29 pre-existing embedding test failures.** EmbeddingRequest.max_length + MLXEmbeddingModel.processor setter.
- **#229: truncated mid-think reasoning_content and incomplete status.** Non-stream truncation dropped reasoning_content.
- **Packaging cleanup.** Removed tracked wheel from packaging/_wheels (1.9G build artifacts untracked via .gitignore).

## [0.4.8] - 2026-07-13

### Added
- **`/v1/convert` + `/v1/quantize` async job API.** Conversion and
  quantization load a full model into memory and write a new artifact, so a
  synchronous endpoint would block a worker for minutes. The new endpoints
  use an async job model: `POST /v1/{convert,quantize}` ->
  `{ "job_id", "status": "queued" }`, polled via
  `GET /v1/{convert,quantize}/jobs/{job_id}` ->
  `{ "status", "progress", "output_path", "error", ... }`. Jobs run on a
  single-worker thread pool (serialized to avoid OOM) and reuse the existing
  `fusion-mlx convert` CLI pipeline as the job body, so API behavior matches
  the CLI. `/v1/quantize` requires `quant_bits` or a float `quant_mode`
  (mxfp4/nvfp4/mxfp8). (`#110`, closes `#103`)

### Fixed
- **Code injection in agent graph Python export (`/v1/agents/.../export`).**
  `_generate_python_script` f-string-interpolated untrusted graph field
  values into generated Python source: `temperature` was interpolated
  unquoted into an expression (direct code injection) and `name` / `model` /
  `system_prompt` were interpolated into quoted strings without escaping
  (quote/newline breakout). All untrusted values are now embedded as a single
  `json.dumps` config literal (a valid, escaped Python dict), and
  `temperature` is coerced to a float and clamped to `[0.0, 2.0]`. (`#109`)

## [0.4.7] - 2026-07-13

### Added
- **Agent Graph API (`/v1/agents/*`).** New CRUD + execution endpoints for
  agent workflow graphs: list/create/read/update/delete graphs, export, and
  run a graph against a loaded model. (`#106`)
- **`/v1/base` endpoint for base-binding detection.** Exposes MLX runtime
  capabilities (version, Metal availability, KV-cache support, quantization
  formats, GPU info) so ecosystem components like Fusion-Model-Hub can verify
  the base before model operations. Honest about mlx limits: `gpu_cores` and
  `metal_family` are not reported by `mx.device_info()` and stay `null` rather
  than fabricated. (`#104`)

### Fixed
- **Wan2.2 `ti2v` models failed to load (`Model type ti2v not supported`).**
  Wan2.2 ti2v ships `config.json` with `model_type="ti2v"` but no
  `configuration.json` task manifest, so `_is_video_model` returned False and
  the model was misdetected as an LLM - mlx-lm then raised on load (HTTP 500).
  The check now falls back to recognizing config.json `model_type` in
  `{t2v, i2v, ti2v}` (still gated on diffusers subdirs). (`#95`)
- **`/v1/completions` silently dropped OpenAI params and mistyped `logprobs`.**
  `CompletionRequest.logprobs` was declared `bool | None` (copy-pasted from
  `ChatCompletionRequest`), but the OpenAI legacy-completions spec - and the
  route's own `0..5` range check at `routes/completions.py:121` - treat it as
  an integer top-k. A `logprobs: 2` request was rejected as `invalid_request`
  ("Input should be a valid boolean") before the route body ran. Additionally,
  `n`, `best_of`, `echo`, `response_format`, and `stream_options` were never
  declared, so Pydantic silently dropped them and the route crashed with
  `AttributeError` once it reached `request.n` / `request.echo`. `logprobs` is
  now `int | None` and the five fields are declared with types mirroring
  `ChatCompletionRequest`. Backward-compatible: `bool` still coerces to `int`.
- **`extract_multimodal_content` dropped `video` / `video_url` / `audio_url`
  parts.** The helper only emitted `image_url` / `input_audio` branches, so
  VLM video/audio inputs were silently lost and `has_multimodal` under-reported
  multimodal requests. All three content types are now preserved and counted.
- **`/v1/completions` logprob extraction crashed on `top_k <= 0`.**
  `_extract_token_logprob` called `np.argpartition` without guarding the
  empty / zero-k case. Added an early-return that emits the sampled token
  with an empty `top_logprobs` list.
- **Memory enforcer double-counted sustained over-ceiling pressure.**
  `_is_emergency_pressure` mutated `_over_ceiling_polls` and was called twice
  per check (initial + post-hot-cache-shrink recheck), inflating the
  sustained-pressure counter and triggering premature emergency eviction.
  Split into a side-effecting `_is_emergency_pressure` + a pure
  `_evaluate_emergency_pressure`; the recheck now uses the pure variant.
- **Engine pool unload blocked the pool lock on slow teardown.** `release_engine`
  / `unload_if_idle_unpinned` performed full engine teardown under the pool
  lock. Split into `_detach_engine` (under lock) + `_settle_unloaded_engine`
  (outside lock); sync `unload_engine` now subtracts `estimated_size` from
  accounting.
- **`fusion-mlx serve --model-dir` ignored `--host` / `--port`.**
  `_serve_from_model_dir` hardcoded `0.0.0.0:8000`. Now reads `args.host` /
  `args.port` (defaulting to `0.0.0.0` / `8000`).
- **LTX-2 distilled denoise returned bf16 latents.** `denoise_distilled`
  computed in f32 then cast back to bf16, losing precision for the downstream
  VAE decode. Now returns f32 latents (mirrors the dev path).
- **`ContentPart` (api/openai_models.py) lacked `video` / `audio_url`.** Added
  the `video` and `audio_url` fields plus an `AudioURL` model, restoring parity
  with the sibling `api/models.py`.

## [0.4.5] - 2026-07-07

### Fixed
- **Performance screen Apply did not persist (macOS app).** `GET /admin/api/global-settings`
  in flat-Settings fallback mode returned hardcoded `scheduler` / `memory` / `cache` /
  `mcp` values (e.g. `max_concurrent_requests: 8`), ignoring what `POST` wrote to
  `settings.json`. The POST handler persisted correctly, but GET never read it back, so
  every Apply looked like a no-op. `_build_fallback_global_settings` now reads those
  sections from `settings.json`, matching the existing `sampling` / `server` / `model` /
  `auth` read path.
- **Service stats showed "data couldn't be read because it is missing" (macOS app).**
  `server_metrics.to_dict()` emitted `total_tokens_prompt`, but the Swift `StatsDTO`
  expects `total_prompt_tokens` (via `convertFromSnakeCase`), so decoding threw
  `keyNotFound` and the Status screen rendered the system error. Unified all four sites
  — `server_metrics.py` (writer) plus `server.py`, `routes/health.py`,
  `routes/metrics.py` (readers) — on `total_prompt_tokens`. No Swift change needed.
- **App icon refresh.** Replaced Dock icon, AppLogo (light/dark), and menubar
  (outline/filled) assets.

## [0.4.2] - 2026-07-04

### Added
- **DSpark block speculative decoding** (DeepSeek DeepSpec). New lossless spec-decode
  mode: `fusion-mlx serve <model> --enable-dspark --dspark-drafter-path <draft>
  --dspark-draft-quant-bits 8`. Self-contained server forked early from normal serve
  init. A 5-layer context-injected drafter taps the target's own hidden states, proposes
  a 7-token block per round, and the target verifies it in a single forward pass via
  distribution-preserving rejection sampling (lossless). STS-calibrated confidence head
  (ECE 0.0846 -> 0.0184, AUROC preserved; `confidence_threshold=0.0` keeps STS inert,
  pruning monotonically hurts). New `supports_dspark` profile flag in `model_aliases`.

### Benchmark
- **Qwen3-8B-bf16 on Apple M5 Max 128GB** (median of 3 end-to-end HTTP serve runs):
  baseline vanilla serve 28.39 tok/s -> DSpark serve 48.15 tok/s = **+69.6%** (target
  was +50%). Lossless; greedy output is semantically equivalent to baseline. Results
  published to bench.dpdns.org (baseline id 2, DSpark id 3). See
  `docs/dspark-benchmark.md` for the full report.

## [0.4.1] - 2026-07-04

### Fixed
- **Speculative decode corruption on hybrid recurrent models.** On Qwen3.6-27B-mxfp8
  and other hybrid architectures (48 GatedDeltaNet recurrent layers + 16 full-attention
  layers, `ArraysCache`), speculative decoding produced incoherent repetition
  (`"useruseruser"`, `"Thinking1000000..."`) and overshot `max_tokens`. Root cause: the
  batched verify forward `model([D1..DK], cache)` computes recurrent state in parallel,
  but `ArraysCache` state must update sequentially — each token depends on the prior
  state — so batching derails it into a repetition fixed-point. Both n-gram and
  draft-model spec share this verify forward, so both corrupted identically.
  Fix: a boot-level gate in `engine_core.py` probes the loaded model's cache via the
  shared `model_has_recurrent_cache()` helper and skips both spec paths when recurrent
  layers are present, falling back to coherent pure decode. Pure-attention models keep
  speculative decode unchanged. The same probe powers `enrich_model_config`, so the boot
  gate and the config gate cannot drift apart.

### Benchmark
- **Coherent decode: ~18 tok/s overall / ~20 tok/s decode** (Apple M5 Max, 128 GB).
  This is the hardware ceiling for this 26.7 GB model — raw `mlx_lm.stream_generate`
  caps at 18.4 tok/s on the same hardware.
- **v0.4.0's reported 29.8 tok/s was a corrupt artifact, not real performance.** The
  0.4.0 benchmark measured speed only (HTTP API, `max_tokens=100`, 3 runs) and never
  coherence-tested the output. Every 0.4.0 spec-enabled run returned
  `completion_tokens=199` for `max_tokens=100` — a 99-token overshoot that is the
  signature of speculative decode — and the emitted text was incoherent repetition.
  0.4.0 running *coherently* (spec disabled) was also ~18 tok/s. **There is no real
  performance regression**: 0.4.1's coherent ~18 tok/s equals 0.4.0's true coherent
  throughput; 0.4.1 additionally fixes the corruption 0.4.0 shipped silently.

### Integrated (from v0.4.1-wip migration commits)
- Rapid-MLX tool parsers, fusion-mlx model patches, oQ quantizer, telemetry, MCP, middleware.

### Tests
- New `tests/unit/test_spec_recurrent_gate.py` (7 cases) covering the recurrent-cache
  probe and config enrichment. Net +7 passing, 0 regressions versus HEAD. 89 pre-existing
  failures from the rapid-mlx merge are documented test debt (broken
  `fusion_mlx.spec_decode` test imports) and are unrelated to this fix.

### macOS app
- The app's server-launch command (`python -m fusion_mlx.cli serve`) is verified coherent
  with this fix. The Swift app code is unchanged. Release `.app` bundles embed the
  `fusion_mlx` package from the worktree, so a rebuilt app includes this fix.

### Added — endpoint timeout inventory + gap closure + timeout-chain doc (#1191)
- **Three gaps closed:** ACE-Step music generate had NO dispatch timeout
  (now 600s, `FUSION_MUSIC_TIMEOUT`); laya `/v1/laya/decide` dispatch was
  unbounded (now 120s, `FUSION_LAYA_DISPATCH_TIMEOUT`, 503 on overrun);
  uniworld backend hardcoded 600s ignoring the shared knob (now uses
  `FUSION_VIDEO_GEN_TIMEOUT` like every other video backend).
- **Inventory committed:** `docs/timeout-chain.md` — every endpoint's
  timeout (value + env knob + source line), the chain diagram, and the
  architecture invariant: `mx.eval` is not interruptible, so request
  timeouts live upstream of eval and the executor watchdog (#1189) is the
  backstop for wedged GPU work.
- **Streaming semantics documented:** streams bound per-chunk by heartbeat,
  never overall — slow-but-progressing streams never time out.
- `ServerConfig.default_timeout` marked deprecated (never read;
  per-modality knobs are the contract).

