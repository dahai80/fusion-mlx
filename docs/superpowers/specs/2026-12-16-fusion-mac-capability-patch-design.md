# Fusion Mac capability catch-up and v0.10.89 release

Date: 2026-12-16
Status: Awaiting design approval
Engine integration base: `c94faf18` / PR #1993. Do not merge while its CI is red; merge the corrected engine PR first, then rebase the app patch onto `main`.

## Scope and evidence

`apps/` contains one shipping product, `apps/fusion-mac`: SwiftUI, `FusionClient`, `AppServices`, `AppSection`, XcodeGen, FusionTests, and DMG scripts. Its last substantive feature commit was `e82279aa` (2026-12-06). Engine/API work after that date is therefore the comparison window.

### Audit matrix

| Engine/API capability | Current app | Gap and required closure |
|---|---|---|
| Usage evidence, cached tokens (#1915, #1917) | Aggregate cached-token tile only | Status shows server-issued evidence, aborted/partial usage, cache hit/miss tokens; no reconstructed policy |
| First-run generated API key (#1965, #1969) | 401 login requires key already in AppConfig | App child process must receive the same key without logging or committing it; remote servers retain explicit key entry |
| Training memory leases (#1911) | Fine-tune screen has no directive | Fine-tune shows actual RUN/THROTTLE/SOFT_PAUSE/PREEMPT, granted memory, heartbeat age and terminal errors |
| Fencing tokens (#1975, #1979) | No token passed by app; acquire response omits token | Server acquire returns token; client sends it with mutations; 409/410 visibly block stale actions |
| Training activity (#1943) | No metric display | Overview reads the canonical metric; training-active is distinct from inference-active |
| Memory limits and headroom (#1914, #1930) | RAM and approximate GPU only | Server shows RAM, kernel, effective Metal cap, engine wired limit, headroom configuration and unavailable values |
| Real-weight perplexity (#1947) | Accuracy screen cannot invoke real eval | Accuracy discovers variants, picks local model/dataset/window count, runs bounded eval, preserves logs/results and handles cancellation |
| Routing and scheduler gauges (#1958, #1973) | Waiting/active counts only | Overview/Performance shows queued prompt tokens, HOL waits, prefill rate, active/waiting per model, KV free/cold use, pressure |
| Prefix hit usage (#1981) | No per-request readout | Add a bounded server-side sanitized read model and app history; no prompt contents or secrets |
| Prefix pins and cross-role metadata (#1983) | Clear-all cache only | Models/Cache lists canonical live pins, role metadata and namespace; explicit release with confirmation and 404 handling |
| Namespace radix forest (`c94faf18`) | No production consumers outside tests | Expose authenticated live listing, per-request namespace selection and server-enforced isolation; validate no cross-namespace hits |
| Hot multi-LoRA (`c94faf18`) | Fine-tune only serve/unload legacy adapters | Implement engine registry/list/mount/retire with production consumers and tests first; UI follows the actual live lifecycle |
| Native MTP dispatch (#1974), per-request draft tokens (#1976), n-gram prompt seed (#1954) | Existing model-level toggles only | Model detail exposes effective execution mode and per-run draft width; live server reports unsupported combinations |
| First-run Start Here (#1929) | Welcome has separate first-run path | One onboarding route, Start Here deep link, working security and local-server actions |
| Recent robustness fixes | No direct new UI needed | Document and smoke-test affected app flows; do not manufacture toggles for bug fixes |

## High-priority findings

1. **P0 fresh-install lockout.** `FusionClient.request` only retries 401 through `/admin/api/login` when `apiKey` is populated. A generated server key is not synchronized to the app.
2. **P0 fake completion risk.** `MultiLoRARegistry` and `RadixForest` have no production callers in `c94faf18`. UI over an isolated registry would not enable multi-LoRA serving.
3. **P1 unsafe/incomplete mutation contract.** `LeaseRecord.fencing_token` exists, but lease acquisition does not return it. The existing adapter endpoints accept lease fields and validate server-side.
4. **P1 no operator visibility.** New memory/routing/cache/training signals cannot be diagnosed from the app.
5. **P1 error body discarded.** `FusionClientError.description` prints only HTTP status, hiding structured 409/410/422 detail needed to resolve failed actions.
6. **P1 release gap.** Latest GitHub release is v0.10.88. `publish.yml` builds Python artifacts only; no current macOS DMG release path.
7. **P2 stale UI navigation.** `AgentCanvasScreen` exists but is not routed through `AppSection`; it is not presented as complete until a real production route exists or it is excluded from the release.

## Approaches

### A. Existing app, capability completion (recommended)

Keep `AppServices` and existing screen structure. Extend Server, Overview, Performance, Models, Accuracy, Fine-Tune and Security. Add cache and adapters as Model detail tabs rather than another top-level console. Add canonical server read models where `/metrics` or internal registries are the only source. Build the missing release workflow and signed DMG path.

Advantages: no parallel architecture, real navigation and existing tests reused, all actions reach production endpoints. Cost: several server/app contract changes and an end-to-end release gate.

### B. New Operations screen

One dashboard for memory, training, routing, cache and adapters. Faster UI layout, but duplicates Overview/Performance and encourages a second policy implementation. Rejected.

### C. Report and UI-only polish

Fast but leaves core capabilities unreachable and the registry unwired. Rejected: does not satisfy the requested production completion criterion.

## Proposed design under Approach A

### Data and API rules

- Use the engine as source of truth. Swift never recreates lease policy, memory admission, adapter lifecycle or routing decisions.
- Add authenticated, loopback-only admin read models for the operational snapshots the UI needs. They return bounded aggregates and explicit availability, not internal object dumps.
- Parse the existing Prometheus endpoint only for documented scalar metrics; add typed admin snapshots for lists and structured records.
- Use tolerant DTO decoding and an `availability` field. 404 from a newer endpoint means "server too old", not empty healthy data. Other errors remain visible.
- `FusionClientError` includes sanitized response detail, capped at a fixed length and never includes Authorization, cookies or key values.
- App-managed local child server receives the generated key through an inherited private bootstrap channel/file with owner-only permissions, consumed at launch and removed. `AppConfig` gets the in-memory key. The app never reads or prints a production settings secret in logs. Remote/manual servers use the Security screen's explicit key flow.
- Server acquire response includes `fencing_token`; only in-memory client state retains it. UI does not display it. Stale 409/410 responses invalidate lease state and block retries until reacquisition.
- The engine PR currently has failed `llm`, `infra`, `rest`, and `rest2` checks. Locate and fix those failures before merge. PR #1993 must be green and merged before the release branch is cut.
- If registry work is included after independent merge, its API owns durable state and mounts adapters into the loaded engine; a successful response occurs only after mount/retire is applied. Conflict, missing model, invalid path and revoked lease are surfaced.

### Screen changes

- **Overview:** evidence/cache totals, training activity, pressure, queued prompt tokens, HOL waits, KV hot/cold capacity, and recent bounded request evidence. Missing values show `—` plus reason.
- **Server:** effective memory ceiling and individual limits, actual configured headroom, latest routing/prefill summary, and Start Here.
- **Performance:** per-model concurrency, queue depth, prefill throughput and effective speculative mode; no invented GPU percentage.
- **Models:** cache namespace/pin tab and hot-adapter tab. Destructive release/retire actions require confirmation and show success only after server confirmation.
- **Accuracy:** model/quant variant discovery, local dataset picker, bounded windows, lease request, cancellable real-weight run and persisted final result. Long polling/job semantics must be server-backed; no unbounded modal wait.
- **Fine-Tune:** lease and directive timeline, granted GB, heartbeat state and clear failure for stale fencing; adapter mutations carry token when present.
- **Security:** bootstrap/auth status, explicit reconnection, loopback-only warnings. No duplicate HF-token Keychain use.

### Compatibility and safety

- Preserve anonymous mode and manually supplied keys. Do not widen bind addresses or weaken `/admin` authentication.
- Old servers without new read models retain existing functionality and report unavailable new panels.
- Paths from local pickers are validated server-side. No shell interpolation.
- No prompt text, adapter contents, tokens, keys or cookies in telemetry/logs.
- Namespace isolation is enforced on server cache keys. UI selection is never an authorization boundary.
- Long-running eval and adapter jobs have server IDs, bounded polling, cancellation/timeout, and retained final state across screen navigation.

## Testing and acceptance

1. Swift DTO/fixture tests for old/new responses, structured errors, zero versus absent, snake-case enums and metrics parsing.
2. Server tests for canonical read models, key handoff, fencing-token contract, no-secret logs, bounded history and old-client compatibility.
3. Server tests proving every list/mount/retire action mutates live production state, including revoked leases and rollback.
4. Navigation/localization tests for all new English and Chinese strings and both light/dark themes; no unreachable screens.
5. Full `pytest tests/unit -q`, `ruff check fusion_mlx/ tests/`, `black --check fusion_mlx/ tests/` with no redder baseline; any encountered failure is root-caused.
6. XcodeGen regeneration, complete FusionTests, Release app build. Tests run sequentially with bounded jobs; no heavy local model run while production training is active.
7. Fresh-install E2E with a temporary base directory: launch app, server generates key, app authenticates without manual key copy; verify no secret in app/server logs.
8. Live API E2E for status/memory/routing/cache; verify UI values against HTTP responses and exercise errors.
9. Real-weight perplexity E2E with the smallest available local model, or download via `https://hf-mirror.com`; bound windows and runtime. No mocked model presented as a real-model pass.
10. Multi-LoRA live E2E only if that branch is merged first: register/mount two adapters on one real base model, generate against both, retire one, verify namespace and stale lease rejection.
11. Package v0.10.89, attach Python artifacts and FusionMLX DMG plus checksums; validate bundle and embedded engine versions, install/launch from DMG and run authenticated health/inference smoke.
12. Merge reviewed PR, create GitHub release and verify assets/publish workflow. Production availability is the completion gate. If Developer ID/notarization credentials are unavailable, report unsigned/ad-hoc distribution explicitly rather than claiming notarized delivery.

## Deliverables

- Completed audit report: `docs/apps-capability-audit-2026-12-16.md`, updated with file/route/test evidence and remaining limitations.
- Server/App implementation, tests, bilingual resources and user docs.
- v0.10.89 CHANGELOG and synchronized app version derived from `_version.py`.
- GitHub release with Python distribution, macOS app DMG and checksums.
- Final verification logs; temporary models, worktrees and process data removed after verification except final artifacts/logs.

## Builder-check decisions

The implementation reviewer identified eight contracts that the earlier draft left ambiguous. These are now binding design decisions proposed by this audit, not separate user requirements:

1. **#1993 belongs to v0.10.89.** Fix its CI and production integration before merging. The app patch rebases onto the merged result. No separate later version is promised.
2. **Server jobs own leases.** Accuracy and Fine-Tune become persistent server-side jobs with acquire/heartbeat/release in one job manager. Swift starts/cancels jobs and polls snapshots; it never synthesizes heartbeats for presentation.
3. **App-created training/eval jobs are leased automatically.** Requested/minimum memory are validated request inputs. The manager ties the lease to job ID, sends heartbeats around actual work, applies directives, and releases in `finally`. External lease owners remain visible through the same read model.
4. **One adapter lifecycle.** Legacy single-adapter serve/unload calls become compatibility aliases for the registry lifecycle. The registry owns mounted state; old engine aliases resolve to the same mounted adapter. No parallel traffic-share policy. Existing adapter records migrate on load.
5. **Namespace means cache isolation domain, not the existing hash zone.** Old clients map to `default`. The authenticated identity selects an allowed server-side namespace; an arbitrary request cannot cross that mapping. The existing zone quotas remain a separate accounting layer, wired to the cache admission/eviction path.
6. **Local first-run key is generated by the app for its managed child.** It writes the existing `auth.api_key` settings shape without exposing the key in logs, then passes a one-time bootstrap file using owner-only permissions and inherited context, never argv. The server consumes/removes the file. Standalone CLI retains server-side generation and compatibility with both key fields. `AppConfig` holds the managed key in memory, not a second plaintext copy.
7. **Security key changes coordinate a managed-server restart.** The running client switches only after successful authentication. Remote/manual key entry is never written to the local managed server settings. Failed restart restores the previous usable configuration and displays the failure.
8. **Agent Canvas must be finished or not shipped.** In this patch, use the app's configured endpoint and shared authenticated `HTTPCookieStorage`, implement actual graph save/load and visible failures, add navigation/localization/tests, and validate the web flow against the live server. No no-op toolbar actions remain.

### Server-owned job contract

- `POST` creates a durable job record and returns `job_id`; no synchronous HTTP request spans a full eval/training run.
- Worker lifecycle: validate -> acquire lease -> heartbeat with real step -> execute bounded work -> persist result/error -> release lease.
- Polling returns the server directive, memory grant, last heartbeat, progress, result and terminal error. Cancellation is cooperative between steps, always releases resources and records `cancelled` rather than `succeeded`.
- PPL result schema uses the existing `eval_ppl.compute_ppl` result; accuracy displays exactly those fields and dataset/model identity.
- Fencing tokens are issued by lease acquisition and retained inside the server job context. Administrative manual adapter actions without a lease use the authenticated non-training path; a UI cannot claim to be a lease holder.

### Namespace and cache read contract

- Server-owned namespace registry is backed by authenticated identity mapping, initially one local administrator mapped to `default` plus explicitly created local namespaces.
- Prefix cache lookup, insertion, pin, eviction and accounting all include the resolved namespace. Same content in two namespaces must not produce a cross-namespace hit.
- The app displays returned cache/pin/zone records only. There is no client-computed namespace or quota policy.

## Remaining builder decisions

- Choose the smallest local model already present for real-weight acceptance.
- Use one existing authenticated admin snapshot route if its response can carry the bounded records; avoid a second telemetry policy.
- Keep new detail UI in tabs matching the current model screen.
- Do not merge `rsi/radix-multi-lora` into this patch merely to claim its features; independent merge is prerequisite.
