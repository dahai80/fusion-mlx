# Fusion Mac capability catch-up implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship authenticated, observable, cache/adapter-capable FusionMLX v0.10.89 with a tested macOS app and DMG release.

**Architecture:** FastAPI owns jobs, leases, namespaces and adapter lifecycle; SwiftUI consumes typed authenticated snapshots. Existing screens gain capabilities, no parallel policy or dashboard. Sequential tasks preserve working increments and production memory.

**Tech Stack:** Python 3.12, FastAPI, pytest; Swift 6, SwiftUI, WebKit, XCTest; XcodeGen, GitHub Actions, DMG.

**Spec:** `docs/superpowers/specs/2026-12-16-fusion-mac-capability-patch-design.md`

## Global Constraints

- Work in an isolated worktree; never edit `/Users/dahai/fusion/fusion-mlx` peer WIP. Activate `/Users/dahai/fusion/.venv/bin/activate` for Python.
- English-only code comments/logs/GitHub artifacts; bilingual English/Chinese UI; no new docstrings; 4-space indentation multiples.
- Loopback only, secrets never in argv/logs/committed files; settings key remains `auth.api_key` and compatibility with existing keys is mandatory.
- No mock model accepted as real-model verification. Download through `https://hf-mirror.com` when needed. Sequential bounded test runs only.
- Failing tests must be root-caused, including unrelated failures. Format/lint every touched Python/Swift file.
- Base is #1993 `c94faf18`, whose failed CI is a release blocker; merge the fixed engine change before app PR.

## Review Focus

- Empty/older responses must show unavailable, not healthy zero — Task 6 DTO tests and Task 7 UI state tests.
- Auth rotation failure must preserve working credentials and never leak them — Task 2 server tests and Task 8 Swift tests.
- Identical prompts across namespaces or adapters must never reuse KV — Task 4 isolation tests and Task 14 live E2E.
- Cancellation between eval/training steps must release lease and end `cancelled` — Task 3 lifecycle tests.
- Adapter list/register success must reflect the loaded engine, including rollback after fencing expiry — Task 5 tests.

## Task 1: Repair #1993 integration base

**Files:** inspect failed PR jobs; modify only root-caused files and their tests.
**Produces:** green #1993 merged into `main`; app branch rebased with `git rebase --onto fusion-mlx/main c94faf18` preserving design commits.

- [ ] Fetch failed job logs with `gh run view <id> --log-failed`; record smallest decisive failure for llm/infra/rest/rest2.
- [ ] Reproduce one failing test at a time; fix root cause and run its file, never rerun blindly.
- [ ] Run affected suites plus lint/format, update PR and monitor `gh pr checks 1993 --watch`.
- [ ] Squash-merge reviewed green #1993, rebase audit branch, and remove only superseded temporary worktrees.

## Task 2: Secure first-run and key rotation

**Files:** `fusion_mlx/server.py`, `fusion_mlx/config_schema.py`, `apps/fusion-mac/Sources/Server/ServerProcess.swift`, `AppConfig.swift`, `AppServices.swift`, `SecurityScreenVM.swift`; tests beside each.
**Interfaces:** managed-child bootstrap filename `bootstrap-auth.json`, mode `0600`, JSON `{api_key: String}`, deleted after successful child read; `AppConfig.apiKey` remains in memory.

- [ ] Write Python tests: generated key persists in `auth.api_key`; no duplicate regeneration; file disappears; argv/log redaction.
- [ ] Write Swift tests: bootstrap file owner permissions, round-trip, missing/invalid file error, anonymous/manual modes unchanged.
- [ ] Implement one shared key-resolution helper for `auth.api_key` and legacy top-level key. App generates only for a managed fresh child; standalone CLI retains server generation.
- [ ] Security changes use `AppServices.rotateManagedAPIKey(_:)`: persist, restart, authenticate, then update client; failure rolls back or surfaces stopped state without discarding old recoverable config.
- [ ] Run focused Python/XCTest, inspect process args and logs for absence of key.

## Task 3: Server-owned eval/training lease jobs

**Files:** create `fusion_mlx/admin/job_lease.py`, `eval_jobs.py`; modify `eval_route.py`, `memory_lease.py`, `training/service.py`, `fine_tune_route.py`, `server.py`.
**Interfaces:** `LeaseManager.snapshot(job_id: str|None)->list[dict]`; acquire response adds `fencing_token:int`; `POST /admin/api/eval/jobs -> {job_id}`; `GET /admin/api/eval/jobs/{id}`; `POST .../cancel`.

- [ ] Write lifecycle tests using an injected worker: acquire, heartbeat steps, RUN/THROTTLE/SOFT_PAUSE/PREEMPT snapshots, success/error/cancel, release in `finally`.
- [ ] Test zero/negative memory rejection, TTL recovery, 409/410 stale fencing, and response compatibility.
- [ ] Implement durable bounded job records and worker task registry; heartbeat originates inside actual work, never UI. Cancellation is cooperative between windows/steps.
- [ ] Keep `POST /api/eval/ppl` as a bounded compatibility endpoint delegating to the same worker; replace only its duplicate lease ownership.
- [ ] Add server-heartbeat adapter to training progress, associate existing training job IDs, and expose read-only lease snapshots with training activity.
- [ ] Run targeted async tests with simulated time/memory; verify cancellation leaves no task or lease.

## Task 4: Real prefix namespace isolation and snapshots

**Files:** `cache/radix_forest.py`, `cache/radix_prefix_cache.py`, `cache/prefix_cache.py`, `cache/pinned_prefix.py`, `scheduler/*` call sites, `admin/prefix_cache_route.py`, new `admin/operations_route.py`; focused cache tests.
**Interfaces:** `cache_namespace:str="default"` on internal request/cache methods; `(namespace, role, prefix_id)` pin key; `GET /admin/api/operations` returns bounded `leases`, `prefixes`, `metrics`, `training_active` and explicit availability.

- [ ] Write failing tests: same tokens in `default` and `canary` cannot hit; same namespace can hit; pin/evict/release stay in domain; old request defaults to `default`.
- [ ] Thread resolved namespace through scheduler lookup/store/pin/evict. Hash zone is only quota accounting and never substitutes for namespace.
- [ ] Enforce per-zone quota with deterministic eviction/spill; remove prefix-index ownership on release so memory does not grow indefinitely.
- [ ] Build admin snapshot from live caches/leases plus documented metrics; bounded record counts, no prompt text or tokens. Role fields are metadata, not authorization.
- [ ] Add request evidence from server terminal accounting: request ID, model, cached/hit/miss tokens, prompt/completion tokens, status/aborted/partial, cache namespace, timestamp. No prompt content.
- [ ] Test concurrent insertion, missing scheduler/cache, empty records, older metrics and 404/503 availability.

## Task 5: One live multi-LoRA lifecycle

**Files:** `adapter/multi_lora.py`, `pool/*`, `admin/fine_tune_route.py`, `engines/*`, request adapter selection; new adapter route/service tests.
**Interfaces:** authenticated `GET/POST /admin/api/adapters`, `POST /admin/api/adapters/{id}/activate`, `/retire`; registry entries are the single source for mounted state.

- [ ] Write tests: register/mount/activate/retire against a fake live pool verifies actual engine mutation, persistence reload, duplicate/path/model failures and rollback.
- [ ] Wire adapter selection into inference. Default share `0` means mounted but not selected; explicit `adapter_id` selects one; multiple adapters cannot share an ambiguous default route.
- [ ] Make old serve/unload call the same lifecycle and preserve old response/alias behavior. Delete remains a separate confirmed disk operation.
- [ ] Fencing checks wrap both old and new mutations; compensation restores previous adapter set on revoked lease. Reject invalid share outside `[0,1]`.
- [ ] Include model KV identity/namespace in adapter-aware cache key so different adapters cannot reuse incorrect KV.
- [ ] Run registry, pool, API and cache tests; ensure no registry-only success responses.

## Task 6: Typed Swift operations and error contracts

**Files:** create `Net/DTO/OperationsDTO.swift`, `EvalDTO.swift`, `HotAdapterDTO.swift`; modify `Endpoints.swift`, `FusionClient.swift`, `StatsDTO.swift`; create fixture tests.
**Interfaces:** `getOperations()`, `listEvalJobs/startEvalJob/cancelEvalJob`, `listHotAdapters/register/activate/retire`, `releasePrefixPin`, `updateModelSettings` retains draft-token fields.

- [ ] Write failing JSON fixtures for complete, absent, old-server, structured error, empty and zero responses. Assert exact namespace/token/status decoding.
- [ ] Make `FusionClientError.description` include capped sanitized `detail` (409/410/422) while never printing request headers/cookies.
- [ ] Implement typed clients using existing snake-case encoder/decoder. Avoid `AnyCodable` for new typed contracts.
- [ ] Add `promptTokensDetails.cachedTokens`, cache hit/miss and provenance fields to request-evidence DTO only where the server emits them.
- [ ] Run DTO fixture suite and client error tests.

## Task 7: Native operational surfaces

**Files:** new `OperationsScreenVM.swift`, `ModelOperationsScreenVM.swift`, reusable `AvailabilityLabel.swift`; modify Server/Status/Performance/Models detail and sidebar copy.
**Interfaces:** VMs accept `FusionClient`, poll while visible, preserve `lastGoodSnapshot`, expose `availability` and `lastError`.

- [ ] Write VM tests for initial loading, empty, unsupported endpoint, transient error preserving last-good data, zero values and polling cancellation.
- [ ] Overview adds evidence, training activity, pressure, queued prompt tokens, HOL waits, KV capacity and bounded request history.
- [ ] Server adds exact memory-limit fields and headroom; Performance adds per-model concurrency/prefill/effective speculative fields. Never synthesize GPU utilization.
- [ ] Model detail tabs add cache namespace/pins and live adapters; release/retire confirmation waits for server success. No token display.
- [ ] Add English and Chinese strings to `Resources/Localizable.xcstrings`; use existing Fusion row/theme components, light/dark support.
- [ ] Run VM/localization tests and compile the app.

## Task 8: Real-weight eval and training UI

**Files:** new `RealEvalScreenVM.swift`; modify Accuracy screen and VM, FineTune VM/screen, `AppServices.swift`; tests.
**Interfaces:** `startRealEval(model:path:window:maxWindows:leaseGB:minLeaseGB:)`, `cancelRealEval()`, persistent `evalJobID`.

- [ ] Test form bounds, variant decode, server job polling, cancellation and terminal failure; no synchronous modal request.
- [ ] Accuracy adds local model/variant/dataset/window fields, NSOpenPanel path, result rendering and cancellation. Persist only final sanitized results.
- [ ] FineTune shows granted GB, directive, heartbeat age, progress and terminal error. No client lease policy.
- [ ] Surface server job continuation across navigation through `AppServices`; bound polling to 2s active/8s idle and stop on terminal state.
- [ ] Run focused Swift tests, UI navigation smoke, and compile.

## Task 9: Agent Canvas production closure

**Files:** `AgentCanvasScreen.swift`, `AgentCanvasScreenVM.swift`, `AppSection.swift`, `AppView.swift`, `SettingsSidebar.swift`, canvas web handler files if needed, tests.
**Interfaces:** `canvasURL(client:)`, shared `HTTPCookieStorage.shared`/`WKWebsiteDataStore.default()`, JavaScript bridge invokes actual canvas save/load events and returns errors.

- [ ] Inspect `canvas.js` DOM/API before choosing bridge selectors. Write tests for configured host/port, non-default endpoint, auth session reuse, graph list and bridge error.
- [ ] Replace hardcoded URL/nonpersistent store. Do not inject API key into JavaScript or URL.
- [ ] Implement native Save/Load against real canvas methods; remove buttons if no callable contract exists and use explicit web-native controls instead.
- [ ] Route Canvas in Tools; bilingual copy, loading/failure/empty states, no unreachable screen.
- [ ] Live WebKit smoke saves and reloads a disposable graph; delete test graph afterwards.

## Task 10: Audit, docs, release automation and full verification

**Files:** create `docs/apps-capability-audit-2026-12-16.md`; update README/README_CN/docs/get-started/CHANGELOG, `_version.py`, app release workflow/build checks.
**Produces:** v0.10.89 Python artifacts, FusionMLX DMG, checksums and complete evidence matrix.

- [ ] Set `__version__ = "0.10.89"`; document all capabilities and unsupported/server-version behavior. Audit lists every finding with final route/file/test evidence, no unimplemented rows marked done.
- [ ] Add a macOS release job that runs XcodeGen/FusionTests, `package_dmg.sh --build`, verifies embedded `_version.py`, attaches DMG/checksum. Preserve existing Python publish workflow.
- [ ] Run `pytest tests/unit -q`, ruff, black, all FusionTests and Release build sequentially. Investigate all failures.
- [ ] Fresh temporary-base E2E: app generates key, child starts, authenticated overview loads, key absent from argv/logs; rotation and restart reconnect.
- [ ] Live HTTP/UI comparisons for memory, metrics, evidence, prefix isolation and adapter rollback. Use smallest local model for bounded PPL and dual-adapter inference; real weights required.
- [ ] Run canvas disposable graph save/load and cleanup; retain final JSON results and logs only.
- [ ] Fresh independent branch review; fix critical/high findings; rerun affected checks.
- [ ] Merge green app PR, create/tag v0.10.89, watch publish/DMG jobs, verify release assets/checksums.
- [ ] Install DMG to a temporary application directory, launch against isolated base, run authenticated health/inference smoke. Install to production `/Applications/FusionMLX.app` only after stopping/restarting its managed service safely; verify production UI/API.
- [ ] Report actual signing/notarization state. Ad-hoc DMG is not claimed as notarized. Clean temporary models/worktrees/process data after final artifacts/logs are retained.
