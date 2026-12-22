---
doc_id: fusion-mlx/docs/apps-capability-audit-2026-12-16
product: fusion-mlx
class: core
entry: service
doc_type: guide
title: { zh: "fusion-mac 能力审计 2026-12-16", en: "apps/fusion-mac Capability Audit 2026-12-16" }
audience: engineer
status: draft
version: 0.10.97
updated: 2026-12-16
owner: "@dahai"
source_of_truth:
  - docs/apps-capability-audit-2026-12-16.md
---

# apps/fusion-mac Capability Audit — 2026-12-16

Branch: `audit/apps-capability-integration`. Plan:
`docs/superpowers/plans/2026-12-16-fusion-mac-capability-patch.md`. Design:
`docs/superpowers/specs/2026-12-16-fusion-mac-capability-patch-design.md`.

Every row lists the final route/file/test evidence. No row is marked done
without a passing check recorded in this session.

## Findings and resolution

| # | Capability gap found | Resolution | Evidence |
|---|----------------------|------------|----------|
| 1 | Real-weight eval unreachable from native UI; legacy accuracy queue only | Durable server-job eval wired into Accuracy screen: form bounds, quant-variant picker, 2s/8s polling, cancel, sanitized history | `RealEvalSection.swift`, `RealEvalScreenVM.swift`; routes `POST/GET /admin/api/eval/jobs`, `POST /admin/api/eval/jobs/{id}/cancel`, `GET /admin/api/eval/quant-variants`; tests `RealEvalScreenVMTests` (7), `RealEvalContractTests` (4), `RealEvalIntegrationTests` (3) |
| 2 | Fine-tune leases invisible | Read-only lease snapshots rendered from server job state; no client lease policy | `FineTuneScreen.swift`, `FineTuneDTO.swift`; test `RealEvalContractTests` |
| 3 | Error bodies discarded (409/410/422 detail hidden) | `FusionClientError` sanitized detail (cap 512, auth patterns redacted) | `FusionClient.swift:31-64`; suite `FusionTests` 258 passed |
| 4 | Eval result key mismatch (`tokens` vs `tokens_evaluated`) | DTO maps production key; stale fixture corrected, no fallback alias | `EvalDTO.swift`, fixture `eval-jobs-complete.json`; `OperationsDTOFixtureTests` |
| 5 | Agent Canvas unrouted, hardcoded URL, nonpersistent store, no-op buttons | Routed in Tools; configured endpoint + `WKWebsiteDataStore.default()`; native Save/Load drive real `getGraphData()`/`loadGraphData()` bridge | `AgentCanvasScreen.swift`, `AgentCanvasScreenVM.swift`; tests `AgentCanvasScreenVMTests` (7); live smoke `task9_canvas_live_smoke.py` PASS |
| 6 | Engine: canvas API 404 at `/admin/admin/...`, page 500 | Canvas router prefix removed (relative to admin router); `TemplateResponse(request, name, ctx)` | `fusion_mlx/admin/canvas_routes.py`; `tests/unit/test_admin_canvas_routes.py` (3) |
| 7 | App-managed server bootstrap unsafe under tests | Bootstrap skipped when `XCTestConfigurationFilePath` present | `AppDelegate.swift`; no production settings writes in test runs |
| 8 | UI navigation coverage hosted full app in XCTest (teardown crashes) | Moved to dedicated `FusionUITests` bundle (XCUITest, isolated base path, port 12435) | `project.yml` target; `RealEvalNavigationSmokeTests.swift` — runner SIGKILLed on this machine (broken Xcode automation stack, see open items) |
| 9 | Operations visibility (memory/metrics/cache/adapter snapshots) | Server, Overview, Performance screens extended with admin read models | Tasks 1–7 commits `7123c021` and earlier; suite green |
| 10 | Prefix-cache namespace isolation not visible | Cache/pin/zone records rendered from server snapshots only | Tasks 1–7; no client-computed namespace policy |

## Release

- Version `0.10.97` (`fusion_mlx/_version.py`). Ruling: plan said 0.10.89 but
  CHANGELOG already carries unreleased 0.10.89–0.10.96 sections (never tagged;
  PyPI max 0.10.88), so 0.10.89 would collide. All of those sections ship in
  this release.
- Python publish workflow preserved; macOS DMG job added (see
  `.github/workflows/publish.yml`).

## Issue/PR sweep (2026-12-21)

Open PRs #2030, #2032, #2044 were CI-green (15/15) and scoped to real failing
tests / a measured cache perf bug; all three merged to main (squash). No open
PR remains. Remaining open issues (#2045, #2043, #2042, #2041, #2039 closed by
#2044, #2037, #2034, #2033, #2031 closed by #2032, #2029 closed by #2030,
#2027, #1985) are model-discovery, scheduler, keychain and lock-pin bugs
outside this branch's app-capability scope; each already has an issue filed.

## Open items (must close before merge or be waived explicitly)

1. **UI navigation smoke blocked by local toolchain.** The dedicated
   FusionUITests runner is SIGKILLed before establishing a connection on this
   machine — Xcode 27.3 `DVTCoreDeviceCore` plugin dlopen fails
   (`Symbol not found: _$s10CoreDevice0aB5ErrorV0aB9UtilitiesE14deviceNotFoundACvgZ`)
   and CoreSimulator additions (1174.21.0) are older than the build Xcode
   requires (1215.3.0). Deterministic across 4 attempts, no crash report, no
   unified-log output. Repair (Xcode component update or reboot) is
   machine-level, outside this branch. Unit-level coverage (258 FusionTests)
   is green; retry the UI smoke after repair, before the release gate.
2. Real-model E2E (bounded PPL + dual-adapter inference) — Task 10 step.
3. Fresh independent whole-branch review — Task 10 step.
