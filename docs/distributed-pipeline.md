---
doc_id: fusion-mlx/guide/distributed-pipeline
product: fusion-mlx
class: core
entry: service
doc_type: guide
title: { zh: "Distributed Pipeline Parallelism (#621)", en: "Distributed Pipeline Parallelism (#621)" }
audience: engineer
status: draft
version: 0.10.52
updated: 2026-11-07
owner: "@dahai"
source_of_truth:
  - docs/distributed-pipeline.md
---

# Distributed Pipeline Parallelism (#621)

First-version surface for fusion-multi-node **Pipeline Parallelism**: split a
transformer's layers across nodes, each node runs forward over its slice, and
activation tensors hop the boundary between shards.

This document covers the layer-range semantics, dtype support, and the HTTP
endpoints. Transport-level framing (FMP binary protocol, AES-GCM, compression)
is the scheduler layer's job — these endpoints expose only the forward step.

## Why

A single Apple Silicon node tops out at the model size it can hold in unified
memory. Pipeline parallelism lets a fleet of nodes cooperate on a model bigger
than any one of them: node A holds layers 0–7, node B holds layers 8–15, and
the activation tensor at the boundary is the only thing that crosses the wire.

The core invariant this surface guarantees: **splitting the forward at a layer
boundary, with a serialize→deserialize hop at the boundary, reproduces the
un-split forward bit-exactly.** Verified against
`mlx-community/Llama-3.2-1B-Instruct-4bit` (16 layers, hidden 2048) in
`tests/unit/test_distributed_pipeline.py`.

## Layer-range semantics

`layer_range` is a half-open interval `[start, end)` over the transformer's
decoder layers:

```
shard 0:  layers [0, 8)    embeds input_ids, runs layers 0..7, emits hidden
shard 1:  layers [8, 16)   receives hidden,  runs layers 8..15, emits hidden
```

Rules:

- `end > start` (a shard owns at least one layer).
- `end <= num_layers` (cannot slice past the model's layer count).
- The **first** shard (`shard_index=0`, or any shard called with no
  `hidden_states`) embeds `input_ids` via `embed_tokens`, then runs its layers.
- **Later** shards receive `hidden_states` (base64 `.npy`) and run their layers
  directly — no embedding.
- `load_shard` is idempotent for the same `(model_id, layer_range)` — repeated
  calls reuse the in-memory model (weights already on GPU) and return the same
  `shard_id`.

The forward over a shard is a masked layer loop (#1826): the mask is built
with `create_attention_mask(hidden, None)` — `"causal"` for multi-token
prefill (a bidirectional prefill attention was a real correctness bug in the
first version), `None` for a single token. `pipeline_step` remains stateless
(no KV cache); cache-aware stepping lives in `decode_step` (#630).

### Partial shard loading (#621)

`load_shard` loads **only the shard's layers into memory** — a PP node does
not pay full-model RAM for a layer slice:

- Weight files are scanned via their safetensors headers. Files holding no
  tensors for the shard's layers are never read; intersecting files keep only
  the shard's layer tensors plus all small non-layer tensors (embeddings,
  final norm, `lm_head` — MB-scale, keeps the loader checkpoint-agnostic).
- The model is constructed lazy; off-shard layer modules are released
  (replaced by placeholders that raise `ShardError` if invoked) before any
  evaluation materializes their zero-init parameters.
- Peak RAM ≈ intersecting weight files + the slice, not the full checkpoint.
  Granularity is per-file (`mx.load` is eager per file).
- If a checkpoint defeats partial loading (legacy quantization formats,
  exotic layouts), the endpoint logs a loud warning and falls back to a full
  model load — the call still succeeds.

## Activation tensor format

Activation tensors travel as **base64-encoded `.npy`** bytes:

```
mx.array --mx.save--> .npy bytes --base64--> str --HTTP--> 
str --base64decode--> .npy bytes --mx.load--> mx.array
```

This preserves **every mlx dtype bit-exactly**, including `bfloat16` — a numpy
detour would lose bf16 (numpy has no bf16 host type, so `np.array()` breaks on
PEP 3118 buffer protocol). `mx.save`/`mx.load` round-trip the raw mlx dtype
through the `.npy` container with no conversion.

Supported dtypes (verified in `test_activation_roundtrip_preserves_dtype_and_values`):

| dtype     | bit-exact round-trip |
|-----------|----------------------|
| float32   | yes                  |
| bfloat16  | yes                  |
| int32     | yes                  |

Malformed payloads (bad base64, empty, corrupt `.npy`) raise `ShardError`,
which the routes map to HTTP 400 — never a 500.

## Cross-node activation transport (#1827)

Engines are loopback-only by design (#1492): `--host 0.0.0.0` is refused at
startup and `settings.json server.host` is pinned to `127.0.0.1`. That is
the correct auth posture for a server that executes whatever model it is
handed — but it means two engines on different machines cannot call each
other's `/distributed/*` endpoints directly, and the issue report correctly
called out that there was **no sanctioned route** for cross-node activation
transfer.

The sanctioned transport is **bidirectional ssh tunnels**: every engine bind
stays on loopback on its own machine, and each node pair is joined by one
ssh connection carrying the forwards. This topology was validated on real
hardware in the 2-Mac distributed drill (#1765) — see
`docs/distributed-drill.md` for the full recipe (forward directions, port
preflight, shared api-key auth, failure modes). The shape for a pipeline
cluster:

```bash
# on the node that CALLS the next shard's engine (the orchestrator),
# forward the remote engine's loopback port to a local port:
ssh -N -o ServerAliveInterval=30 \
    -L 11501:127.0.0.1:11434 \
    operator@<shard1-mac-lan>
# the orchestrator now addresses shard 1 as http://127.0.0.1:11501 —
# its own engine stays loopback-only, and so does the remote one.
```

- Every `pipeline_step` / `decode_step` call goes to
  `127.0.0.1:<forwarded-port>`; activations never leave an authenticated
  ssh channel.
- All nodes must share the same API key (the caller forwards its own
  `Authorization` header through the tunnel).
- The tunnel lives on the calling side only — the remote engine needs no
  configuration beyond its normal loopback serve.
- `scripts/distributed_tunnel.sh <user@worker> [--engine-port P]
  [--local-port P] [--reverse R:L] [--dry-run]` builds the ssh forward for
  one node pair (print the command first with `--dry-run`).
- A gateway-level proxy (`fusion-gateway` fronting `/distributed/*` for
  allowlisted engines) is tracked as a follow-up option; until it exists,
  tunnels are the documented transport.

## Endpoints

All endpoints live under `/distributed` and require the API key
(`Depends(verify_api_key)`).

### `POST /distributed/load_shard`

Load a model and register a layer-range shard.

Request:
```json
{
  "model_id": "mlx-community/Llama-3.2-1B-Instruct-4bit",
  "shard_index": 0,
  "layer_range": [0, 8],
  "dtype": null
}
```

- `model_id` — HF repo id, or an absolute/local path. Bare ids resolve
  against (in order) `FUSION_MLX_MODEL_DIR`, `model.model_dirs` from
  `settings.json` (restart-stable — the env var dies with the process),
  and `~/.fusion-mlx/models`; each accepts a plain subdirectory or an
  HF-cache snapshot dir. A bare alias name maps through the server-wide
  alias registry first. Unknown ids fail with a loud 400 instead of
  resolving against the server CWD (#1838).
- `shard_index` — informational shard ordinal (for scheduler bookkeeping).
- `layer_range` — `[start, end)` half-open layer slice.
- `dtype` — informational hint (first version does not cast).

Partial loading (#621): only the `[start, end)` layer tensors (plus small
non-layer tensors) are read from disk and constructed; see
[Partial shard loading](#partial-shard-loading-621) above. `load_shard`
idempotence is keyed on `(model_id, layer_range)` — a partial-load shard and
a full-load shard of the same model are distinct cache entries.

Profile availability: `/distributed/*` routes mount under the `standard` and
`full` profiles (modality `distributed`). Under `lite` the routes are not
mounted; a fallback answers every `/distributed/*` path with HTTP 404
`route_disabled_by_profile` naming the modality and the flag to re-enable
(`--profile standard|full`) — distinguishable from a wrong URL.

Response:
```json
{
  "shard_id": "shard-a1b2c3d4e5f6",
  "model_id": "mlx-community/Llama-3.2-1B-Instruct-4bit",
  "shard_index": 0,
  "layer_range": [0, 8],
  "num_layers": 16,
  "dtype": null
}
```

### `POST /distributed/pipeline_step`

Run forward over the shard's layers.

Request (first shard — embeds):
```json
{
  "shard_id": "shard-a1b2c3d4e5f6",
  "hidden_states": null,
  "input_ids": [1, 2, 3, 4],
  "position_ids": null
}
```

Request (later shard — receives hidden):
```json
{
  "shard_id": "shard-...",
  "hidden_states": "<base64 .npy>",
  "input_ids": null,
  "position_ids": null
}
```

- Exactly one of `hidden_states` / `input_ids` must be present. First shard
  needs `input_ids`; later shards need `hidden_states`.
- `position_ids` is accepted for forward-compat (first version is informational).

Response:
```json
{
  "hidden_states": "<base64 .npy>",
  "shape": [1, 4, 2048],
  "dtype": "mlx.core.bfloat16"
}
```

The returned `hidden_states` feeds the next shard's `pipeline_step`, or — for
the last shard — `decode` (below) applies the final norm + lm_head.

### `POST /distributed/decode` (#630)

Apply the final `norm` + `lm_head` to the **last** shard's hidden states and
return sampled token ids. This closes the gap left by `pipeline_step`, which
runs only the layer loop and returns the **un-normed** post-layer hidden states
— so distributed PIPELINE mode could slice layers but never produced a token.

`decode` is a single forward pass over one position batch; it returns one
sampled token id per position (the last is the next token for autoregressive
generation). The scheduler loops `pipeline_step`+`decode` across nodes for
multi-token output; KV-cache threading is a future streaming-scheduler concern.

Request:
```json
{
  "shard_id": "shard-...",
  "hidden_states": "<base64 .npy of the last shard's hidden states>",
  "temperature": null,
  "top_p": null,
  "return_logits": false
}
```

- `hidden_states` — required; the base64 `.npy` from the last shard's
  `pipeline_step`. Missing → 400.
- `temperature` — sampling temperature. `0` / `null` = greedy `argmax`
  (deterministic, matches a direct `mlx_lm` forward). `>0` routes through
  `make_sampler` with `top_p`.
- `top_p` — nucleus sampling mass (used only with `temperature > 0`).
- `return_logits` — include base64 `.npy` logits in the response. Off by
  default (a `(batch, seq, vocab)` tensor is bandwidth-heavy).

Output projection: tied-embedding models (`args.tie_word_embeddings`) reuse
`inner.embed_tokens.as_linear` (handles quantized matmul); otherwise the
dedicated `model.lm_head` is used. A model with no `lm_head` and
`tie_word_embeddings=False` → 400.

Response:
```json
{
  "token_ids": [128001, 306, 4990, 912],
  "shape": [1, 4],
  "dtype": "mlx.core.int32",
  "logits": null,
  "logits_shape": null,
  "logits_dtype": null
}
```

`token_ids` holds one sampled id per position. With `return_logits=true`, the
three `logits*` fields are populated (base64 `.npy` + shape + dtype of the
`(batch, seq, vocab)` logits tensor).

### `POST /distributed/decode_step` (#630)

Cache-aware forward + optional sample. The successor to the cache-less
`pipeline_step`+`decode` pair above: each shard holds its OWN in-process KV
cache, so only activation tensors cross the wire — KV is never serialized.
Prefill sends multi-token `input_ids` to the first shard; intermediate shards
receive `hidden_states` and forward; the last shard samples. The caller drives
the autoregressive loop, feeding single-token `input_ids`/`hidden_states` per
decode iteration. `decode_step` does not switch on a mode flag — it serves
prefill or decode by input length and `is_last_shard`.

Request (first shard, prefill — embeds multi-token):
```json
{
  "shard_id": "shard-a1b2c3d4e5f6",
  "hidden_states": null,
  "input_ids": [1, 2, 3, 4],
  "is_last_shard": false,
  "temperature": null,
  "top_p": null,
  "return_logits": false
}
```

Request (intermediate shard — receives hidden, forwards):
```json
{
  "shard_id": "shard-...",
  "hidden_states": "<base64 .npy>",
  "input_ids": null,
  "is_last_shard": false,
  "temperature": null,
  "top_p": null,
  "return_logits": false
}
```

Request (last shard — samples):
```json
{
  "shard_id": "shard-...",
  "hidden_states": "<base64 .npy>",
  "input_ids": null,
  "is_last_shard": true,
  "temperature": 0.0,
  "top_p": null,
  "return_logits": false
}
```

- Exactly one of `hidden_states` / `input_ids` must be present. The first
  shard needs `input_ids`; later shards need `hidden_states`.
- `is_last_shard` — true on the shard owning the final layers, which samples.
  `false` → the shard runs its layer range and returns serialized
  `hidden_states` (+ `shape`/`dtype` + `kv_offset`, `token_ids=null`). `true`
  → the shard runs its layers, takes the last-position hidden
  (`hidden[:, -1:, :]`), applies norm + lm_head, samples a token, returns
  `token_ids` (+ `logits` if requested, `hidden_states=null`).
- Prefill vs decode by length: `input_ids` of length >1 = prefill (multi-token,
  builds KV over the whole sequence). Length 1 = decode step (single-token
  autoregressive). The caller drives this; `decode_step` distinguishes only by
  which input is present and `is_last_shard`, not by a mode flag. A
  single-token `input_ids` on an empty cache raises `ShardError` (400) —
  prefill first.
- `temperature` — `0` / `null` = greedy `argmax` (deterministic). `>0` routes
  through `make_sampler` with `top_p`. Used only on the last shard.
- `top_p` — nucleus mass (with `temperature > 0`), last shard only.
- `return_logits` — include base64 `.npy` logits in the response (last shard
  only). Off by default — a `(batch, seq, vocab)` tensor is bandwidth-heavy.

Response (intermediate shard):
```json
{
  "hidden_states": "<base64 .npy>",
  "shape": [1, 4, 2048],
  "dtype": "mlx.core.bfloat16",
  "token_ids": null,
  "logits": null,
  "logits_shape": null,
  "logits_dtype": null,
  "kv_offset": 4
}
```

Response (last shard):
```json
{
  "hidden_states": null,
  "shape": [1, 1, 2048],
  "dtype": "mlx.core.bfloat16",
  "token_ids": [306],
  "logits": null,
  "logits_shape": null,
  "logits_dtype": null,
  "kv_offset": 4
}
```

- `kv_offset` — the shard's cache length after this step (reads
  `cache[start].offset`, where `start` is the shard's first layer). Grows by
  the number of positions processed each call.
- `token_ids` — one sampled id on the last shard; `null` on intermediate
  shards. With `return_logits=true`, the three `logits*` fields are populated.

Output projection on the last shard: tied-embedding models
(`args.tie_word_embeddings`) reuse `inner.embed_tokens.as_linear` (handles
quantized matmul); otherwise the dedicated `model.lm_head` is used. A model
with no `lm_head` and `tie_word_embeddings=False` → 400.

### `POST /distributed/reset_cache` (#630)

Clear a shard's KV cache so a new generation can prefill from scratch without
dropping/reloading the shard (weights stay on GPU). Idempotent: a shard with
no cache returns `prev_offset=0`.

Request:
```json
{
  "shard_id": "shard-..."
}
```

Response:
```json
{
  "shard_id": "shard-...",
  "kv_cleared": true,
  "prev_offset": 4
}
```

- `prev_offset` — the cache length BEFORE clearing (reads `cache[start].offset`
  for the shard's first layer; `0` when no cache was allocated).

**KV lifecycle.** Lazy-init on the first `decode_step` call to a shard —
creates `[KVCache() for _ in range(len(layers))]` (full-model-length list, one
entry per decoder layer; only the shard's `[start, end)` slice is used). Grows
per call as positions are processed. `reset_cache` clears it (sets
`kv_cache=None`, returns the previous offset). `sync_weights` clears it after a
weight swap, so stale KV never follows new weights. `drop_shard` frees it with
the shard registration. KV is per-shard, in-process, never serialized — only
activations cross the wire.

**Concurrency.** One generation per shard at a time. KV is per-shard
process-singleton state — a second generation on the same shard without
`reset_cache` APPENDS into the existing cache, producing semantically wrong
output. Reset is the CALLER's responsibility, not automatic. The cache list is
full-model-length; `kv_offset` reads `cache[start].offset` (the shard's first
layer), NOT `cache[0]` — for a shard whose range starts >0, `cache[0]` is an
unused empty cache.

### `POST /distributed/kv_cache/export` (#650)

Serialize a shard's live KV-cache tensors (the `mx.array` key/value states)
to base64 `.npy` so a peer node can import them and resume decode from this
prefix without recomputing (#650 — upstream prerequisite for fusion-multi-node
P3-28 cross-node KV migration). Mirrors the b64-`.npy` transport already used
by `pipeline_step` activations.

Request:
```json
{
  "shard_id": "shard-...",
  "layer_range": null
}
```

- `layer_range` — optional `[start, end)` subset, clamped to the shard's own
  slice; `null` exports the whole shard slice.

Response:
```json
{
  "shard_id": "shard-...",
  "layers": [
    { "layer": 0, "keys": "<base64 .npy>", "values": "<base64 .npy>",
      "shape": [1, 8, 12, 64], "dtype": "mlx.core.float32" }
  ],
  "seq_len": 12
}
```

- `layers[i].keys` / `.values` — base64 `.npy` of the KV tensors for layer `i`,
  trimmed to the cached length (shape `[B, n_kv_heads, seq_len, head_dim]`).
- `seq_len` — the cache length (`cache[start].offset`), the number of cached
  tokens the destination will resume from.

**Errors.** `400` if the shard has no active KV cache (no `decode_step` prefill
yet) or `seq_len == 0`; `400` if `layer_range` is malformed or outside the
shard's slice; `404` for an unknown `shard_id`. Oversized payloads hit the
`_MAX_ACTIVATION_BYTES` ceiling (256 MiB default, env
`FUSION_DIST_MAX_ACTIVATION_BYTES`).

### `POST /distributed/kv_cache/import` (#650)

Restore previously-exported KV tensors into a loaded model's KV cache on the
destination node, then continue `decode_step` as if the prefix had been
computed locally. Lazy-inits the full-model-length cache list (same as
`decode_step`) if none exists.

Request:
```json
{
  "shard_id": "shard-...",
  "layers": [
    { "layer": 0, "keys": "<base64 .npy>", "values": "<base64 .npy>",
      "shape": [1, 8, 12, 64], "dtype": "mlx.core.float32" }
  ],
  "seq_len": 12
}
```

Response:
```json
{ "shard_id": "shard-...", "imported_layers": 16, "seq_len": 12 }
```

- Writes each layer's keys/values via `cache[layer].state = (k, v)` (sets
  `.offset = seq_len`).
- **Errors.** `400` if any layer is outside the shard's slice, if a layer's
  tensor length `!= seq_len`, or if the offset check fails after import;
  `400` on empty `layers`; `404` for unknown `shard_id`.

**Migration flow.** Node A: `load_shard` → `decode_step` (prefill) →
`kv_cache/export`. Node B: `load_shard` → `kv_cache/import` → `decode_step`
(single-token) → token matches A's local decode. The scheduler (downstream
`fusion-multi-nodes`) wires `sync_kv_cache` to transport these tensors; this
endpoint is the upstream primitive.

### `POST /distributed/sync_weights`

Hot-update a shard's weights (LoRA swap, adapter, weight sync).

Request:
```json
{
  "shard_id": "shard-...",
  "weights": "<base64 .npz of {param_path: array}>",
  "manifest": null
}
```

- `weights` — base64 `.npz` of `{param_path: array}`, applied via
  `model.load_weights(..., strict=False)`.
- `manifest` — forward-compat `{path: pull_url}`; accepted but not yet fetched.
  The scheduler must inline weights for now.

Response:
```json
{ "shard_id": "shard-...", "params_updated": 42 }
```

### `GET /distributed/shards`

List registered shards (ops/debug).

Response:
```json
{
  "shards": [
    { "shard_id": "shard-...", "model_id": "...", "shard_index": 0,
      "layer_range": [0, 8], "dtype": null, "num_layers": 16 }
  ]
}
```

### `DELETE /distributed/shards/{shard_id}`

Drop a shard's registration. The loaded model stays cached for other shards of
the same model.

Response:
```json
{ "shard_id": "shard-...", "dropped": true }
```

## Error mapping

| `ShardError` message prefix | HTTP status |
|-----------------------------|-------------|
| `unknown shard_id`          | 404         |
| `failed to load model`      | 502         |
| everything else             | 400         |

## Single-machine round-trip tests

`tests/unit/test_distributed_pipeline.py::test_pipeline_split_matches_unsplit_forward`
is the activation acceptance test:

1. Load `Llama-3.2-1B-Instruct-4bit`.
2. Reference: un-split forward `embed → layers[0:16]`.
3. Split: `embed → layers[0:8] → serialize → deserialize → layers[8:16]`.
4. Assert `mx.array_equal(split, reference)` — bit-exact.

`test_decode_matches_unsplit_lm_head_forward` is the #630 decode acceptance
test:

1. Two shards over the model (`pipeline_step` on each).
2. `decode` (norm + tied `lm_head` + `argmax`) on the last shard's hidden.
3. Reference: un-split `embed → layers[0:16] → norm → embed_tokens.as_linear
   → argmax`.
4. Assert `decode token_ids == reference argmax` — bit-exact.

Plus: greedy determinism (`test_decode_greedy_is_deterministic`),
`return_logits` round-trip (`test_decode_return_logits_round_trips`), and error
paths (missing hidden / unknown shard).

Skipped when the model is absent or mlx unavailable, so CI on non-Metal runners
passes without a model download.

## Python API

The endpoints are thin wrappers over `fusion_mlx.distributed`:

```python
from fusion_mlx.distributed import (
    ShardManager,
    serialize_activation,
    deserialize_activation,
    ShardError,
)

mgr = ShardManager()
a = mgr.load_shard(model_path, 0, [0, 8])
b = mgr.load_shard(model_path, 1, [8, 16])

# shard A embeds + runs layers [0,8)
out_a = mgr.pipeline_step(a["shard_id"], None, [1, 2, 3], None)
# shard B runs layers [8,16)
out_b = mgr.pipeline_step(b["shard_id"], out_a["hidden_states"], None, None)
# decode: norm + lm_head + argmax over B's hidden -> token ids
dec = mgr.decode(b["shard_id"], out_b["hidden_states"], temperature=0.0)
print(dec["token_ids"])  # one id per position, greedy = deterministic
```

## Out of scope (first version)

- ~~KV-cache / attention-mask threading across shards (streaming scheduler).~~
  **LANDED via `decode_step` (#630)** — each shard holds its own in-process KV
  cache; `create_attention_mask(hidden, cache[start])` threads the mask inside
  the shard's layer range. KV is never transported; only activations cross the
  wire. See `POST /distributed/decode_step` above and the plan
  (`docs/superpowers/plans/2026-08-26-distributed-multitoken-decode.md`) /
  spec (`docs/superpowers/specs/2026-08-26-distributed-multitoken-decode-design.md`).
- ~~Multi-token autoregressive loop inside `decode` — the scheduler composes
  `pipeline_step`+`decode` across nodes; `decode` is a single forward pass.~~
  **LANDED via `decode_step` (#630)** — the caller drives the autoregressive
  loop; `decode_step` is one cache-aware step (prefill or decode). The
  cache-less `pipeline_step`+`decode` pair above remains as the first-version
  surface. See plan / spec links above.
- `manifest` URL pull (scheduler inlines weights for now).
- Cross-process coordination / failure recovery (scheduler layer).
- Compression / encryption of activation tensors (transport layer).
