---
doc_id: fusion-mlx/api-reference
product: fusion-mlx
class: core
entry: service
doc_type: api-reference
title: { zh: "API 参考", en: "API Reference" }
audience: engineer
status: draft
version: 0.10.52
updated: 2026-11-07
owner: "@dahai"
source_of_truth:
  - docs/api-reference.md
---

# API Reference

fusion-mlx exposes OpenAI-compatible, Anthropic-compatible, audio, image, MCP, and OpenClaw Agent endpoints plus a full admin panel.

## Chat Completions (OpenAI)

### `POST /v1/chat/completions`

Generate a chat completion. Supports streaming, tool calling, structured output, and thinking/reasoning mode.

**Execution identity pinning (#2018):** add any of `expected_model_path`,
`expected_snapshot_revision`, `expected_engine_generation`, or
`expected_adapter_sha256` (the last requires `adapters`) to pin the
execution. Supplying `adapters` alone also returns identity evidence
without pinning. Any mismatch — including a stale engine generation or
adapter bytes that no longer match the pinned digest — fails with HTTP 409
`execution_identity_mismatch` before generation. Pinned and
adapter-bearing requests bypass the response cache (`only-if-cached` +
pinning returns 504 `execution_identity_uncacheable`). Non-streaming
responses carry `execution_identity`; streaming responses carry the
`X-Fusion-Execution-Identity` header and the identity on the terminal
chunk. Fan-out (`n > 1`) children must agree on identity. Full contract:
[execution-identity.md](execution-identity.md).

**Request:**
```json
{
    "model": "Qwen3-4B-Q4_K_M",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    "max_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.9,
    "stream": false
}
```

**Response (non-streaming):**
```json
{
    "id": "chatcmpl-abc123",
    "object": "chat.completion",
    "created": 1780501235,
    "model": "Qwen3-4B-Q4_K_M",
    "choices": [{
        "index": 0,
        "message": {
            "role": "assistant",
            "content": "The capital of France is Paris.",
            "tool_calls": null
        },
        "finish_reason": "stop"
    }],
    "usage": {
        "prompt_tokens": 47,
        "completion_tokens": 8,
        "total_tokens": 55,
        "cached_tokens": 0
    }
}
```

**Streaming response (SSE):**
```
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"}}]}

data: {"id":"chatcmpl-2","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"The"}}]}

data: {"id":"chatcmpl-3","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" capital"}}]}

data: {"id":"chatcmpl-4","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{...}}

data: [DONE]
```

**Streaming contract for benchmark harnesses** — when building timing or
throughput measurements against this API, rely only on the authoritative
fields; chunk shape and chunk timing are NOT part of the contract:

1. **Token counts**: pass `stream_options.include_usage=true` and read the
   dedicated final usage chunk. Do not count SSE chunks or content deltas —
   servers may legally buffer or coalesce chunks, which breaks any
   chunk-counting decode-rate computation.
2. **First-token timing (TTFT)**: read `usage.time_to_first_token` from the
   final usage chunk (FusionMLX extension, seconds, server-measured at the
   first content token). Time-to-first-SSE is not TTFT: an empty role chunk
   may arrive before prefill completes.
3. **Decode rate**: read `usage.generation_tokens_per_second` and
   `usage.generation_duration` from the same chunk instead of dividing
   client-side.

**Thinking/reasoning mode** — Models with `<think>` tags (Qwen3, DeepSeek) return reasoning content separately:
```json
{
    "choices": [{
        "message": {
            "content": "2 + 2 = 4",
            "reasoning_content": "Let me think about this simple addition..."
        }
    }]
}
```

Set `"enable_thinking": true` to force thinking mode, or omit to let the model decide.

**Optional parameters:**
- `stream` (bool) — Enable SSE streaming
- `top_k` (int) — Top-k sampling
- `min_p` (float) — Minimum probability threshold
- `repetition_penalty` (float) — Repeat penalty (default 1.0)
- `presence_penalty` (float) — Presence penalty
- `frequency_penalty` (float) — Frequency penalty
- `stop` (list[str]) — Stop sequences
- `tools` (list[dict]) — Tool definitions for function calling
- `tool_choice` (str|dict) — Tool selection strategy
- `response_format` (dict) — JSON schema for structured output
- `enable_thinking` (bool) — Enable reasoning/thinking mode
- `backend_override` (str) — Force specific backend: "mlx", "rapid", "cloud"
- `task_tag` (str) — Priority tag: "claude_code" (REALTIME), "openclaw" (BATCH), "background"

#### Response cache and the `X-Cache` header

Non-streaming chat completions are served by a response cache keyed on the
full request fingerprint (model, messages, sampling params, tools, adapters).
Non-streaming requests with `temperature=0` are FORCE-cached by default:
an identical repeat request returns the full cached completion in ~1-5 ms
with `X-Cache: HIT`. Requests with `temperature > 0` or an unset temperature
bypass the cache. Streaming requests never touch the response cache — they
generate fresh on every call.

Override the per-request policy with the `X-Cache` request header:

| Value | Behavior |
|---|---|
| `bypass` (default for T>0) | Skip cache read and write |
| `force` (default for T=0) | Read cache; store on miss |
| `only-if-cached` | Return 504 `cache_miss` on cache miss |
| `no-store` | Read cache; never store the response |

Responses carry `X-Cache: HIT|MISS`: `HIT` on cache-served responses,
`MISS` on every fresh completion (non-streaming and streaming alike), so
post-run log analysis and benchmark harnesses can split cached repeats
from fresh inference. The serve log mirrors this with a
`Response cache HIT|FRESH` line per request. Unrecognized extra params are
surfaced via `X-Fusion-Ignored-Params`.

**Benchmark methodology note:** a non-streaming, fixed-prompt, multi-rep
benchmark measures the cache from the second rep onward. Use `stream: true`,
send `X-Cache: bypass`, or vary the prompt per rep when measuring
non-streaming decode throughput.

### `POST /v1/completions`

Legacy text completion endpoint. Converts to chat format internally.

**Request:**
```json
{
    "model": "Qwen3-4B-Q4_K_M",
    "prompt": "Once upon a time",
    "max_tokens": 50
}
```

### `GET /v1/models`

List available models in the engine pool.

**Response:**
```json
{
    "object": "list",
    "data": [
        {"id": "Qwen3-4B-Q4_K_M", "object": "model"},
        {"id": "Qwen3.6-27B-mxfp8", "object": "model"}
    ]
}
```

---

## Messages (Anthropic)

### `POST /v1/messages`

Anthropic-compatible Messages API. Supports tools, extended thinking, and streaming.

**Request:**
```json
{
    "model": "Qwen3-4B-Q4_K_M",
    "messages": [
        {"role": "user", "content": "What is the weather in Paris?"}
    ],
    "max_tokens": 256,
    "tools": [{
        "name": "get_weather",
        "description": "Get current weather",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"}
            },
            "required": ["city"]
        }
    }]
}
```

**Response (text):**
```json
{
    "id": "msg_abc123",
    "type": "message",
    "role": "assistant",
    "model": "Qwen3-4B-Q4_K_M",
    "content": [
        {"type": "text", "text": "Let me check the weather in Paris."}
    ],
    "stop_reason": "end_turn",
    "usage": {
        "input_tokens": 35,
        "output_tokens": 8
    }
}
```

**Response (tool call):**
```json
{
    "id": "msg_abc123",
    "type": "message",
    "role": "assistant",
    "model": "Qwen3-4B-Q4_K_M",
    "content": [
        {"type": "tool_use", "id": "toolu_abc123", "name": "get_weather", "input": {"city": "Paris"}}
    ],
    "stop_reason": "tool_use",
    "usage": {
        "input_tokens": 35,
        "output_tokens": 15
    }
}
```

**Streaming** — Set `"stream": true` for SSE events:
- `message_start` — Message metadata
- `content_block_start` — New text or tool_use block
- `content_block_delta` — Text or JSON delta
- `content_block_stop` — Block complete
- `message_delta` — Stop reason, usage
- `message_stop` — Message complete

**Thinking mode** — When the model uses `<think>` tags, reasoning content is returned as:
```json
{
    "content": [
        {"type": "thinking", "thinking": "Let me reason through this..."},
        {"type": "text", "text": "The answer is 42."}
    ]
}
```

### `POST /v1/count_tokens`

Count tokens for a given input.

**Request:**
```json
{
    "model": "Qwen3-4B-Q4_K_M",
    "messages": [{"role": "user", "content": "Hello world"}]
}
```

**Response:**
```json
{"input_tokens": 2}
```

---

## Embeddings

### `POST /v1/embeddings`

Generate text embeddings.

**Request:**
```json
{
    "model": "bge-large-en-v1.5",
    "input": "What is the meaning of life?"
}
```

**Response:**
```json
{
    "object": "list",
    "data": [{
        "object": "embedding",
        "embedding": [0.0023, -0.0094, ...],
        "index": 0
    }],
    "model": "bge-large-en-v1.5",
    "usage": {"prompt_tokens": 7, "total_tokens": 7}
}
```

**Token-level embeddings (opt-in, late chunking):**

Set `"return_token_embeddings": true` to also receive per-token
final-layer hidden states (padded positions trimmed), aligned `token_ids`,
and `token_offsets` (character spans, when the tokenizer provides an offset
mapping). Models or load paths without `last_hidden_state` return HTTP 400.

```json
{
    "model": "bge-m3",
    "input": "hello world",
    "return_token_embeddings": true
}
```

```json
{
    "data": [{
        "object": "embedding",
        "embedding": [0.0023, ...],
        "index": 0,
        "token_embeddings": [[0.1, ...], [0.2, ...]],
        "token_ids": [101, 202],
        "token_offsets": [[0, 5], [6, 11]]
    }]
}
```

**Sparse (lexical) weights (opt-in):**

Set `"return_sparse": true` to also receive learned lexical weights per
input — `{"token_id": weight}` (ids as strings), relu + max-pool over
positions of the BGE-M3 sparse head. The head is loaded lazily from
`sparse_linear.weight` in the model's safetensors, or from
`sparse_linear.pt` (requires torch). Models without a sparse head return
HTTP 400.

```json
{
    "data": [{
        "object": "embedding",
        "embedding": [0.0023, ...],
        "index": 0,
        "sparse": {"101": 0.5, "202": 1.25}
    }]
}
```

---

## Audio

### `POST /v1/audio/transcriptions`

Convert speech to text (STT). Accepts audio file upload.

**Request (multipart/form-data):**
- `file` — Audio file (wav, mp3, m4a, etc.)
- `model` — STT model name (e.g., "whisper-large")
- `language` (optional) — Target language code
- `response_format` (optional) — "json", "text", "srt", "verbose_json"
- `temperature` (optional) — Decoding temperature
- `max_tokens` (optional) — Raise output cap for long audio (e.g., 65536 for VibeVoice-ASR)
- `word_timestamps` (optional) — Enable word-level alignment for Whisper models

**Response:**
```json
{
    "text": "The quick brown fox jumps over the lazy dog.",
    "language": "en",
    "duration": 2.5
}
```

### `WS /v1/audio/stream/asr`

Incremental ASR for duplex voice clients (issue #2177). One utterance per connection.

**Connect:** `ws://host:port/v1/audio/stream/asr?token=<api_key>&model=<stt-model>&language=<code>` — `model`/`language` optional (defaults to the whisper default model). Auth also accepts the `sec-websocket-protocol` prefix as on `/v1/responses/ws`; rejected handshakes close with 4401.

**Client → server frames:**
- Binary — raw 16 kHz mono s16le PCM chunks
- Text `{"type": "end"}` — close the utterance

**Server → client frames (text JSON):**
- `{"type": "ready", "model": "..."}` — engine loaded, safe to stream
- `{"type": "asr.partial", "text": "...", "revision": N, "stable_prefix": "..."}` — emitted per ~640 ms rolling window with new speech; `revision` is monotonic, `stable_prefix` is the longest unchanged prefix vs. the previous partial
- `{"type": "asr.final", "text": "...", "language": ..., "duration": ..., "segments": [...], "revision": N}` — full-session decode through the same batch path as `POST /v1/audio/transcriptions` (accuracy parity); the server then closes with 1000
- `{"type": "error", "error": "..."}` — followed by close: 1008 config error, 1009 session over `FUSION_ASR_STREAM_MAX_SECONDS` (default 300 s), 1013 retryable (audio executor poisoned, restart), 1011 internal

**Silence behavior:** windows below the RMS speech floor (same threshold as the batch VAD pre-trim) are never decoded, so whisper cannot emit phantom text on non-speech. At most one empty `asr.partial` is emitted per silence stretch; continued silence emits nothing. The final always decodes the full session audio, so speech at the tail is never lost.

### `POST /v1/audio/speech`

Convert text to speech (TTS). Returns WAV audio.

**Request:**
```json
{
    "model": "kokoro",
    "input": "Hello, this is a text-to-speech demo.",
    "voice": "default",
    "speed": 1.0,
    "response_format": "wav"
}
```

**Response:** Raw WAV bytes (`Content-Type: audio/wav`)

**Zero-shot voice cloning** (models whose `generate()` accepts `ref_audio`,
e.g. Qwen3-TTS Base, Chatterbox): send a base64-encoded reference clip plus
its transcript.

```json
{
    "model": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
    "input": "Clone this voice.",
    "ref_audio": "<base64 of a WAV/FLAC reference clip>",
    "ref_text": "Transcript of the reference clip."
}
```

| Field | Required | Notes |
|-------|----------|-------|
| `ref_audio` | no | Base64 audio bytes. Max `MAX_REF_AUDIO_BASE64_BYTES` (~15 MB encoded). Invalid base64 → 400, oversize → 413. |
| `ref_text` | with `ref_audio` | Transcript of the reference clip; the route rejects `ref_audio` without it (400). |

The bytes are decoded to a temp file for the engine and deleted after
synthesis. Models without a `ref_audio` generate parameter accept the
request but log `dropping ref_audio` — the clip has no effect there.
Filesystem paths and URLs are deliberately **not** accepted (`ref_audio`
is not a local-file or SSRF entry point); remote clients base64-encode the
clip instead.

**Trained voices** (`#1336`): a voice package produced by the voice
fine-tune job is addressed by `voice_ref`, its directory name under
`~/.fusion-mlx/voices/`. The server resolves it to
`<voice_ref>/voice.safetensors` and hands that path to the kokoro pipeline,
which loads it exactly like a stock voice name.

```json
{
    "model": "mlx-community/Kokoro-82M-bf16",
    "input": "Read this in the trained voice.",
    "voice_ref": "my-voice"
}
```

| Field | Required | Notes |
|-------|----------|-------|
| `voice_ref` | no | Directory name only. Rejected with 404 when the pack is missing; the check runs before any engine load. `/`, `\`, and a leading `.` are rejected, so a ref cannot escape `~/.fusion-mlx/voices/`. An explicit `voice` wins when both are set. |

**Reference-voice bundles** (`#1383`): a directory
`~/.fusion-mlx/voices/<name>/` holding `ref.wav` (or `ref.mp3` /
`ref.flac` / `ref.m4a` / `ref.ogg`) plus `ref.txt` with the transcript is
addressable as a plain `voice` name on cloning-capable models, so clients do
not have to base64-encode their own reference clip.

```json
{
    "model": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
    "input": "Read this in the bundle voice.",
    "voice": "narrator"
}
```

Resolution rules:

- An explicit `ref_audio` in the request always wins over a bundle.
- The bundle only applies when the resolved model's `generate()` accepts
  `ref_audio` (in-context cloning). On a model with preset voices (Kokoro)
  the name is passed through unchanged, so presets keep working.
- The bundle transcript is used unless the request also sends `ref_text`.
- A `voice` that matches no bundle is passed through untouched, so stock
  voice names and the model's own "unsupported voice" error are unchanged.

Create, list and delete bundles through the admin API (API keys cannot
write the voice library):

```bash
curl -X POST http://127.0.0.1:11434/admin/api/audio/voice-bundles \
  -H "X-Admin-Key: $ADMIN_KEY" \
  -F name=narrator -F ref_text="Transcript of the clip" -F file=@narrator.wav
curl http://127.0.0.1:11434/admin/api/audio/voice-bundles -H "X-Admin-Key: $ADMIN_KEY"
curl -X DELETE http://127.0.0.1:11434/admin/api/audio/voice-bundles/narrator -H "X-Admin-Key: $ADMIN_KEY"
```

`POST` returns 409 when the name exists (send `overwrite=true` to replace),
400 on an invalid name / empty transcript / non-audio or undersized clip,
413 above the 25 MB upload cap. `DELETE` never removes a fine-tune pack.

`GET /v1/audio/voices` lists trained packs under `trained_voices` and
bundles under `voice_bundles` alongside the stock voices.

It also returns a flat `catalog` (#1663) for voice casting: every voice
the server can address, one entry per voice with a uniform shape —
`{id, name, lang, kind, preview_url}` — where `kind` is `builtin`
(Kokoro stock voices, `lang` derived from the voice-id prefix) or
`cloned` (ready trained packs and reference bundles, `lang` null).

### `POST /v1/audio/process`

Process audio files — enhancement, source separation, etc.

**Request (multipart/form-data):**
- `file` — Input audio file
- `model` — Processing model name
- `task` — Processing task type

---

## Images

### `POST /v1/images/generate`

Generate images from text prompts using Flux 2.

**Request:**
```json
{
    "prompt": "A golden sunset over a mountain lake",
    "n": 1,
    "width": 1024,
    "height": 1024,
    "steps": 20,
    "guidance": 7.5
}
```

**Response:**
```json
{
    "created": 1780501235,
    "data": [
        {
            "b64_json": "iVBORw0KGgoAAAANSUhEUgAA...",
            "url": null
        }
    ],
    "model": "black-forest-labs/FLUX.1-schnell",
    "requested_model": "black-forest-labs/FLUX.1-dev"
}
```

`model` is the engine that actually produced the image; `requested_model`
is the id the caller sent. They differ only when `quality="fast"` routed
to a distilled sibling.

### Quality tier routing (`/v1/images/generations`)

The OpenAI-compatible images endpoint accepts a `quality` field:

- `"auto"` (default) — always uses the requested model. No substitution.
- `"fast"` — opt-in. Plain txt2img requests on a full-diffusion Flux
  model are routed to the distilled sibling (FLUX.1-dev →
  FLUX.1-schnell, FLUX.2-dev → FLUX.2-klein). Requests with a variant
  (kontext/depth/fill/canny/edit) or image input are never routed; if
  no distilled sibling is loaded the request falls back to the
  requested model.
- `"high"` — always uses the requested model.

A substitution is never silent: it is logged at WARNING (`image quality
tier: quality=fast routed '<model>' -> distilled '<sibling>'`) and the
response echoes both `model` and `requested_model`. Counts appear in
`/metrics`:

```
fusion_mlx_image_quality_tier_total
fusion_mlx_image_quality_tier_by_tier{tier="fast"|"high"}
```

### Dev-tier sampler tuning

Dev-tier requests accept the `scheduler` request parameter. The
contributed `dpmpp_2m` scheduler (DPM-Solver++(2M) for flow matching)
matches the Euler baseline's sigma schedule but integrates 2nd-order,
reaching comparable quality in fewer steps (e.g. 12-20 instead of 28).
Scheduler overrides are logged (`image gen scheduler override=dpmpp_2m
steps=12`).

### Per-request LoRA adapters (`/v1/images/generations`, #1376)

FLUX/FLUX.2 mflux variants accept a `lora` list:

```json
{
    "model": "black-forest-labs/FLUX.1-dev",
    "prompt": "watercolor portrait of a lighthouse",
    "lora": [{"path": "/Users/me/.fusion-mlx/adapters/style.safetensors", "scale": 0.8}]
}
```

- `scale` is the mflux adapter weight (`0.0` no effect, `1.0` fully
  applied, max `2.0`).
- The adapter is applied when the subprocess worker loads weights, so it
  needs the default subprocess mode; an in-process serve rejects the field
  with HTTP 400 instead of silently ignoring it.
- Paths must resolve (after symlinks) inside `FUSION_LORA_ALLOWED_DIRS`
  (`:` or `,` separated) — the same containment rule as chat LoRA
  adapters. `~/.fusion-mlx/adapters` is added automatically. Without that
  variable the field is rejected.
- Only mflux-backed variants (FLUX/FLUX.2/Qwen-Image) support adapters;
  the native MLX pipelines (SD1.5/SD2/SDXL) return an error naming the
  variant.

For multipart `/v1/images/edits` the list travels as a JSON string field:
`lora=[{"path": "...", "scale": 0.9}]`.

### Multi-image edit (`qwen_image_edit`, #1375)

`Qwen/Qwen-Image-Edit-2509` conditions on several images per request.
`/v1/images/edits` forwards the first image as the edit target and every
`image[]` after it as a reference, all in one `image_paths` list, so one
call can combine a character sheet and a scene. Reference images are only
consumed by `redux` and `qwen_image_edit`; other variants log a WARNING
naming how many images were dropped.

### Image matting (`POST /v1/images/matting`, #1663)

Background removal via a BiRefNet-lite matting engine (vendored pure-MLX
port of moonbox-dev/BiRefNet_lite-MLX, MIT). Matting checkpoints are
detected by `config.json` `model_type: "birefnet"` and served as
`image_matting` engines (they are generation models, not image-gen —
the pool routes them to `MattingEngine`, not `ImageGenEngine`).

Multipart request:

- `image` — PNG/JPEG source (required)
- `model` — matting model id, default `birefnet-lite`
- `output` — `cutout` (default): source composited onto transparency as
  RGBA PNG; `mask`: grayscale alpha PNG only (255 = foreground)
- `response_format` — `b64_json` (default) or `url` (data-URL)

Response reuses the standard image envelope:

```json
{"data": [{"b64_json": "..."}], "model": "birefnet-lite", "requested_model": "birefnet-lite"}
```

Errors: unknown model → 404, non-matting engine → 400, no memory → 503,
invalid `output`/`response_format` → 422.

---

## Videos

### `POST /v1/videos/generate`

#### Turbo LoRA few-step preset (Wan2.2, #1217)

Wan2.2-TI2V-5B accepts a `turbo`/`lora` request knob that attaches a
distilled few-step LoRA (community turbo delta extraction of
[Wan2.2-TI2V-5B-Turbo](https://huggingface.co/quanhaol/Wan2.2-TI2V-5B-Turbo),
Self-Forcing 4-step distillation with CFG baked in):

- `"turbo": true` — auto-detect `turbo_lora.safetensors` /
  `*turbo*.safetensors` next to the model directory, then
  `~/.fusion-mlx/models/wan22-turbo-lora/*.safetensors`.
- `"lora": "<path>"` — explicit adapter path (wins over `turbo`).

The ComfyUI extraction format is fully consumed: `lora_down`/`lora_up`
pairs, `diff_b` bias deltas, and `norm_q`/`norm_k`/`norm3` weight deltas,
merged into the DiT weights at load time (weight-space merge + re-quantize
for q8 checkpoints, so the q8 memory/speed profile is kept).

Recommended preset (applied automatically when the knob is on and the
request leaves `num_inference_steps`/`cfg_scale` unset):

| Parameter | Value |
|---|---|
| Steps | 4 (useful range 4–8; above 8 is clamped with a warning) |
| CFG (`guide_scale`) | 1.0 — the distillation bakes guidance in; 1.0 also skips the uncond pass (single forward per step) |
| Scheduler | `unipc` (default) |
| Size | 1280x704 / 704x1280 |

Measured at 1280x704x81f seed 42 (same session, Wan2.2-TI2V-5B q8,
compile ON): turbo 164.4s wall / 39.6s denoise (9.9 s/step) vs the
40-step default 1416.6s wall / 1254.1s denoise (31.4 s/step) — 8.6x
wall-clock, 31.7x denoise. Clean signalstats, no NaN, no black frames.

```bash
curl -X POST /v1/videos/generate -H "Content-Type: application/json" -d '{
  "model": "Anes1032/Wan2.2-TI2V-5B-mlx-q8",
  "prompt": "a golden retriever puppy runs along a beach at sunset",
  "width": 1280, "height": 704, "num_frames": 81,
  "seed": 42, "turbo": true
}'
```

---

## MCP (Model Context Protocol)

### `GET /v1/mcp/tools`

List all available MCP tools.

**Response:**
```json
{
    "tools": [
        {"name": "weather_lookup", "description": "Look up weather by city"},
        {"name": "code_search", "description": "Search code repositories"}
    ]
}
```

### `GET /v1/mcp/servers`

List MCP server status.

### `POST /v1/mcp/execute`

Execute an MCP tool by name.

**Request:**
```json
{
    "tool_name": "weather_lookup",
    "arguments": {"city": "Paris"}
}
```

**Response:**
```json
{
    "tool_name": "weather_lookup",
    "content": [{"type": "text", "text": "22C, partly cloudy"}],
    "is_error": false
}
```

---

## System

### `GET /health`

Health check with MLX memory stats.

**Response:**
```json
{
    "status": "ok",
    "version": "0.3.0",
    "engines": ["Qwen3-4B-Q4_K_M", "Qwen3.6-27B-mxfp8"],
    "mx_memory": {
        "active": "2.5 GB",
        "cached": "1.2 GB",
        "peak": "4.0 GB"
    }
}
```

### `GET /healthz`, `GET /health/ready`, `GET /readyz`

Readiness probes backed by the current engine-pool state. They return 503 while
models are preloading, the instance is draining, an engine is dead, or pool
discovery fails. `/health` uses the same health snapshot and additionally
reports degraded model IDs. `GET /livez` is process liveness only.

### `GET /v1/health`

Read-only memory and OOM-risk status (management-gated). Distinct from the
liveness probe `GET /health` above — this reports system + MLX memory and a
deterministic OOM-risk classifier for proactive detection and MLX OOM
auto-recovery (#564).

**Response:**
```json
{
    "status": "ok",
    "version": "0.8.27",
    "uptime_seconds": 3600,
    "active_models": ["Qwen3-4B-Q4_K_M"],
    "memory": {
        "rss_bytes": 5368709120,
        "used_bytes": 10737418240,
        "free_bytes": 8589934592,
        "total_bytes": 19327352832,
        "mlx_active_bytes": 2684354560,
        "mlx_cache_bytes": 1288490188,
        "mlx_peak_bytes": 4294967296,
        "per_model": [
            {"name": "Qwen3-4B-Q4_K_M", "bytes": 2147483648}
        ]
    },
    "oom_risk": "low"
}
```

`status`: `ok` | `degraded` (high risk) | `oom` (imminent). `oom_risk`:
`none` | `low` | `high` | `imminent`. MLX memory fields are `null` on
CPU-only runners (no Metal). Requires management access (API key).

### `GET /metrics`

Server metrics in Prometheus text format (management access required).
Rendering runs off the event loop with a timeout and single flight. A
concurrent or timed-out scrape returns 503 instead of adding another renderer.
Pool and cache readers prefer maintained read-only snapshots; administrative
statistics retain full maintenance and coherent locking.

Example `/metrics.json` response (JSON aggregate sibling):
**Response:**
```json
{
    "total_requests": 150,
    "successful_requests": 148,
    "failed_requests": 2,
    "total_tokens_generated": 45000,
    "total_tokens_prompt": 12000,
    "active_requests": 3,
    "model_stats": {
        "Qwen3-4B-Q4_K_M": {
            "requests": 100,
            "tokens_generated": 30000
        }
    }
}
```

---

## Admin Panel

The admin panel is accessible at `http://localhost:8000/admin/` and provides:

- **Dashboard** — System overview, memory usage, model status
- **Chat** — Interactive chat interface for testing models
- **Model management** — Load/unload/pin models dynamically, ParoQuant compat detection
- **HuggingFace integration** — Search and download models directly with progress tracking
- **ModelScope integration** — Alternative model source
- **Quantization (oQ)** — Online quantization pipeline
- **Benchmarks** — Throughput and accuracy benchmarking
- **Profiles** — Per-model performance profiles
- **Sub-API keys** — API key management
- **Settings** — Global and per-model configuration
- **Logs** — Real-time log streaming

Key admin API endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/admin/api/models` | List all discovered models |
| POST | `/admin/api/models/{id}/load` | Load a model into memory |
| POST | `/admin/api/models/{id}/unload` | Unload a model |
| PUT | `/admin/api/models/{id}/settings` | Update model settings |
| GET | `/admin/api/global-settings` | Get server configuration |
| POST | `/admin/api/global-settings` | Update server configuration |
| GET | `/admin/api/stats` | Detailed server statistics |
| POST | `/admin/api/stats/clear` | Clear session metrics |
| POST | `/admin/api/stats/clear-alltime` | Clear all-time metrics |
| POST | `/admin/api/ssd-cache/clear` | Clear SSD cache files |
| POST | `/admin/api/hot-cache/clear` | Clear in-memory hot cache |
| POST | `/admin/api/cache/probe` | Probe cache state for messages |
| GET | `/admin/api/hf/models` | Search HuggingFace models |
| POST | `/admin/api/hf/download` | Start a model download |
| GET | `/admin/api/logs` | Tail server.log (file-based, with rotation history) |
| GET | `/admin/api/logs/stream` | SSE log streaming |
| POST | `/admin/api/bench/run` | Run throughput benchmark |
| POST | `/admin/api/bench/accuracy` | Run accuracy benchmark |
| POST | `/admin/api/oq/start` | Start online quantization |
| GET | `/admin/api/subkeys` | List sub-API keys |
| POST | `/admin/api/subkeys` | Create sub-API key |
| DELETE | `/admin/api/subkeys/{id}` | Delete sub-API key |

### Cache Probe

Probe how a chat message list maps to cache state:

```json
POST /admin/api/cache/probe
{
    "model_id": "Qwen3-4B-Q4_K_M",
    "messages": [
        {"role": "user", "content": "Hello"}
    ]
}
```

**Response:**
```json
{
    "model_id": "Qwen3-4B-Q4_K_M",
    "model_loaded": true,
    "total_tokens": 12,
    "block_size": 64,
    "total_blocks": 1,
    "blocks_ssd_hot": 1,
    "blocks_ssd_disk": 0,
    "blocks_cold": 0,
    "ssd_hit_tokens": 64,
    "cold_tokens": 0
}
```

## OpenClaw Agent Protocol

The OpenClaw Agent Protocol extends the standard OpenAI API with agent-specific features: multi-turn session management, tool calling, conversation steering, and SSE event streaming.

**Session lifecycle**: Sessions have a 1-hour TTL (from last access) and a maximum cap of 1000 concurrent sessions. Oldest inactive sessions are evicted via LRU when the cap is reached.

### `POST /v1/openclaw/agent/sessions`

Create a new agent session with optional system prompt and tool definitions.

**Request:**
```json
{
    "model": "Qwen3-4B-Q4_K_M",
    "system_prompt": "You are a helpful assistant with access to weather data.",
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    }]
}
```

**Response:**
```json
{
    "session_id": "a1b2c3d4e5f6",
    "turn_count": 0,
    "active": false,
    "model": "Qwen3-4B-Q4_K_M",
    "tools_count": 1
}
```

### `GET /v1/openclaw/agent/sessions/{session_id}`

Get session metadata and state. Resets the 1h TTL timer.

### `DELETE /v1/openclaw/agent/sessions/{session_id}`

Delete a session and free resources.

### `GET /v1/openclaw/agent/sessions`

List all active sessions. Automatically expires sessions older than 1 hour.

### `POST /v1/openclaw/agent/turns?session_id={id}`

Execute one agent turn. The agent processes input messages and returns either text content or tool call requests. Resets the 1h TTL timer.

**Request:**
```json
{
    "messages": [{"role": "user", "content": "What's the weather in Tokyo?"}],
    "max_tokens": 4096,
    "temperature": 0.7
}
```

**Response (text):**
```json
{
    "content": "Let me check the weather in Tokyo for you.",
    "tool_calls": [],
    "usage": {"prompt_tokens": 12, "completion_tokens": 10},
    "session_id": "a1b2c3d4e5f6"
}
```

**Response (tool call):**
```json
{
    "content": "",
    "tool_calls": [{
        "id": "call_abc123",
        "type": "function",
        "function": {
            "name": "get_weather",
            "arguments": "{\"city\": \"Tokyo\"}"
        }
    }],
    "usage": {"prompt_tokens": 12, "completion_tokens": 15},
    "session_id": "a1b2c3d4e5f6"
}
```

### `POST /v1/openclaw/agent/tool-results`

Submit the result of a tool execution back to the agent for continued processing.

**Request:**
```json
{
    "session_id": "a1b2c3d4e5f6",
    "tool_call_id": "call_abc123",
    "result": "{\"temperature\": 22, \"condition\": \"sunny\"}"
}
```

### `POST /v1/openclaw/agent/steer`

Inject a steering message into an active session. Modes:
- `append` — Add at end of history
- `prepend` — Add before last user message
- `replace` — Replace last message

**Request:**
```json
{
    "session_id": "a1b2c3d4e5f6",
    "message": {"role": "system", "content": "Now respond in Japanese."},
    "mode": "append"
}
```

### `GET /v1/openclaw/agent/stream/{session_id}`

SSE stream of agent events. Events include:
- `connected` — Connection established
- `session_state` — Current session snapshot
- `turn_start` / `turn_end` — Turn lifecycle
- `tool_call` — Agent requested a tool call
- `tool_result` — Tool result was submitted
- `heartbeat` — Keep-alive (every 30s)
- `session_closed` — Session was deleted or expired

**Usage:**
```bash
curl -N http://localhost:8000/v1/openclaw/agent/stream/a1b2c3d4e5f6
```

### Typical Agent Flow

```
1. POST /sessions               → Create session with tools
2. POST /turns?session_id=X     → "What's the weather in Tokyo?"
3. ← Response with tool_calls   → Agent wants to call get_weather("Tokyo")
4. (Caller executes tool)
5. POST /tool-results           → Submit: {"temp": 22, "condition": "sunny"}
6. POST /turns?session_id=X     → Continue with empty message
7. ← Final text response         → "Tokyo is currently 22°C and sunny."
```
