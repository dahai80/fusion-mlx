---
doc_id: fusion-mlx/guide-execution-identity
product: fusion-mlx
class: core
entry: service
doc_type: guide
title:
  zh: "推理与微调的执行身份绑定"
  en: "Execution identity binding for inference and fine-tune"
audience: operator
status: draft
version: 0.10.98
updated: 2026-12-20
owner: "@dahai"
source_of_truth:
  - fusion_mlx/pool/engine_pool.py
  - fusion_mlx/api/openai/chat.py
related:
  - issue #2018
---

# Execution Identity (#2018)

Execution identity answers one question per inference or warm-start SFT
execution: *which exact model bytes, adapter bytes, and engine instance
produced this result?* It exists so callers that care about reproducibility
(fusion-trainer rollouts, benchmark harnesses, promotion gates) can pin an
execution and fail closed when the runtime would silently serve something
else.

The identity is a snapshot, not a lease: it is captured from the live
resident engine at request time and returned as evidence. It never keeps a
model loaded by itself.

## Identity fields

`ExecutionIdentity` carries exactly these fields (also the `to_dict()` wire
shape):

| Field | Meaning |
|-------|---------|
| `model_id` | Model id the request resolved to |
| `model_path` | Canonical on-disk model directory |
| `snapshot_revision` | HF snapshot revision when the path is a `snapshots/<rev>` checkout, else `null` |
| `engine_generation` | Opaque token minted at every engine attach; changes on every (re)load of that model |
| `base_engine_generation` | Generation of the base engine when an adapter entry is resident, else `null` |
| `adapter_path` | Resolved adapter directory, else `null` |
| `adapter_sha256` | SHA-256 of that adapter's `adapters.safetensors` **file bytes only** (config JSON is not covered), else `null` |

`engine_generation` is opaque: treat it as an equality token only. It
changes on every attach and is cleared on detach.

## Pinned requests (chat / completions)

Any of these request fields activates pinned execution:

- `expected_model_path`
- `expected_snapshot_revision`
- `expected_engine_generation`
- `expected_adapter_sha256` (requires `adapters` to be set)
- supplying `adapters` alone (adapter-bearing, unpinned expectations) also
  routes through the identity-returning path and returns evidence, without
  pinning

Semantics:

- Mismatch of any supplied expectation, no live resident engine, or a
  stale generation fails with HTTP **409**
  `execution_identity_mismatch` (`{"error": {message, type, code, field,
  reason}}`) **before any generation**. An alias-resolved request follows
  `alias_of` to the canonical resident entry and reports the canonical
  registry key in the identity; it fails closed only when the canonical
  entry is not a live resident engine.
- A pinned digest is compared against the **current file bytes** at serve
  time (check/use race protection), not against a stored digest.
- Pinned/adapter-bearing requests **bypass the response cache** both on
  read and write. `Cache-Control: only-if-cached` plus pinning returns
  HTTP **504** with code `execution_identity_uncacheable` — a cached body
  cannot carry fresh execution evidence.
- `n > 1` fan-out children must report identical execution identities; a
  conflict fails the merged response with 409.

### Response evidence

- Non-streaming: the response body carries `execution_identity` (the dict
  above).
- Streaming: the terminal chunk (the one with `finish_reason`) carries
  `execution_identity`, and every response carries the
  `X-Fusion-Execution-Identity` header (compact JSON of the same dict).
- Legacy bare requests (no `adapters`, no expectations) keep the original
  resolver and wire format — no identity fields are added.

`/v1/completions` forwards the same expectation fields to the chat lane and
preserves `execution_identity` through the chat→completion remap (body and
streamed chunks).

## Verified adapter reload

`POST /admin/api/adapters/load`:

```json
{
  "base_model_id": "my-model",
  "adapter_path": "/path/to/adapter-dir",
  "expected_adapter_sha256": "<64 lowercase hex>",
  "reload": true
}
```

- Validates the digest syntax (64 lowercase hex) and the adapter path
  against the LoRA allow-list.
- Hashes the **current** file bytes before any mutation; a same-path
  rewrite between validation and use is rejected.
- Requires the base engine to be live and resident; the resident adapter
  digest (when one is loaded) must match the current file bytes.
- Active leases are refused — you cannot swap weights under a caller that
  still holds a verified lease.
- `reload: true` on an idle resident adapter evicts the derived entry and
  re-loads with the expected digest under the base model-graph lock;
  `reload: false` on a stale resident adapter is refused.
- Success returns `{"status": "loaded", "execution_identity": {...}}`.
  Mismatch returns 409 with the standard error shape.

## Warm-start SFT identity contract

`FineTuneConfig` accepts `expected_model_path`, `expected_snapshot_revision`,
`expected_engine_generation`, `expected_init_adapter_sha256` (all default
`""`). Any nonempty field activates **pinned** warm start and requires
`init_adapter_path` plus a valid `expected_init_adapter_sha256`.

- Validation is pure config checking (no digest/network I/O). The bytes are
  verified at execution time.
- Before eviction/spawn the service validates the **live resident** base
  through the engine pool — registered metadata alone never satisfies a
  pin — and hashes the parent adapter bytes. Any mismatch fails the job
  with identity evidence in `job.error`; eviction and spawn counts stay
  zero.
- `init_adapter_path` equal to the output adapter directory is a hard error
  in process, thread, and child paths (the first checkpoint save would
  overwrite the parent being read).
- The spawned child revalidates the parent digest **file-only**
  immediately before `load_weights(..., strict=False)`; it never inspects
  resident base state.
- On completion the child `adapters.safetensors` is hashed before the job
  may be marked completed; `job.child_adapter_identity` carries
  `{"adapter_path", "adapter_sha256"}` of the produced artifact, and
  `job.source_execution_identity` carries the pre-eviction base/parent
  evidence. A missing or unreadable artifact fails the job instead.
- Both identity fields serialize through the job `to_dict()` and survive
  persisted-job recovery.
- Identity-pinned **distributed** submissions are rejected with HTTP 409
  `execution_identity_unsupported` before job creation: workers share no
  engine pool, so worker-local evidence could never be verified.
