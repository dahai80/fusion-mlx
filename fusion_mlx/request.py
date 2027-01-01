# SPDX-License-Identifier: Apache-2.0
"""Request management for fusion-mlx continuous batching."""

import enum
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_MAX_TOKENS = int(os.environ.get("FUSION_MLX_MAX_TOKENS", "65536"))


def get_default_max_tokens() -> int:
    return _DEFAULT_MAX_TOKENS


class RequestStatus(enum.IntEnum):
    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    FINISHED_STOPPED = enum.auto()
    FINISHED_LENGTH_CAPPED = enum.auto()
    FINISHED_ABORTED = enum.auto()

    @staticmethod
    def is_finished(status: "RequestStatus") -> bool:
        return status > RequestStatus.PREEMPTED

    @staticmethod
    def get_finish_reason(status: "RequestStatus") -> str | None:
        if status == RequestStatus.FINISHED_STOPPED:
            return "stop"
        elif status == RequestStatus.FINISHED_LENGTH_CAPPED:
            return "length"
        elif status == RequestStatus.FINISHED_ABORTED:
            return "abort"
        return None


@dataclass
class SamplingParams:
    max_tokens: int = _DEFAULT_MAX_TOKENS
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    min_p: float = 0.0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    # Mirostat v2 (v2 doc §3.5) — 0 tau = off. Stateful CPU sampler.
    mirostat_tau: float = 0.0
    mirostat_eta: float = 0.1
    mirostat_mode: int = 0
    # DRY sampler (v2 doc §3.5) — 0 multiplier = off. Penalizes recent
    # token-sequence repeats via a suffix trie over the generated window.
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = -1
    stop: list[str] | None = None
    stop_token_ids: list[int] | None = None
    # vLLM-parity: minimum number of generated tokens before EOS is
    # honored. Suppresses EOS in the logits until N tokens have been
    # generated, preventing empty responses on prompts whose first-token
    # distribution ties between a continuation and the EOS token
    # (#1683). 0 = disabled (default; zero overhead).
    min_tokens: int = 0
    logprobs: bool = False
    top_logprobs: int | None = None
    thinking_budget: int | None = None
    compiled_grammar: Any = None
    seed: int | None = None

    # #1528: per-request speculative draft width (native MTP chain-K).
    # 1-4 = override the server default for this request (honored on the
    # single-request pure-decode path; batched traffic falls back to the
    # server default). None = server default.
    spec_draft_tokens: int | None = None

    # Audit 1019 L5: SpecPrefill state lives on ``Request`` only. The dead
    # copies that used to sit here duplicated ``Request.specprefill_system_end``
    # and the per-request ``_specprefill_*`` attributes set by
    # ``EngineCore.add_request``, and nothing ever read them off a
    # SamplingParams instance.

    def __post_init__(self):
        if self.min_tokens < 0:
            raise ValueError(f"min_tokens must be >= 0, got {self.min_tokens}")
        if self.stop is None:
            self.stop = []
        if self.stop_token_ids is None:
            self.stop_token_ids = []


@dataclass
class Request:
    request_id: str
    prompt: str | list[int]
    sampling_params: SamplingParams
    arrival_time: float = field(default_factory=time.monotonic)
    priority: int = 0
    # #2101 Gap 2: steer-in-place epoch cancellation. A new request with the
    # same session_id and a higher epoch_id aborts the older in-flight one
    # before admission (connection stays open — the client re-prompts on the
    # same stream without a reconnect).
    session_id: str | None = None
    epoch_id: int | None = None

    # Set after tokenization
    prompt_token_ids: list[int] | None = None
    num_prompt_tokens: int = 0

    # Generation state
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    token_freqs: Counter = field(default_factory=Counter)
    output_text: str = ""
    generation_started_at: float | None = None
    first_token_at: float | None = None
    last_activity_at: float | None = None

    # For BatchGenerator integration
    batch_uid: int | None = None

    # Prefix cache fields
    prompt_cache: list[Any] | None = None
    cached_tokens: int = 0
    # #1983: optional project/role prefix tag and its matched block length.
    prefix_id: str | None = None
    cache_namespace: str = "default"
    adapter_cache_identity: str = ""
    kv_branch: Any | None = None
    prefix_tokens: int | None = None
    cached_prefix_tokens: int = 0
    remaining_tokens: list[int] | None = None

    # EvolvingInfra P0 loss ledger: per-request admission observation only.
    # Never gates admission or routing; no prompt content is recorded.
    admitted_at: float | None = None
    cache_recovery_source: str = ""
    cache_recovery_ms: float = 0.0
    tokens_recomputed: int = 0
    admission_fallback_reason: str = ""

    # #2000: gateway-stamped tenant namespace (X-Fusion-Tenant). Set only
    # when FUSION_TENANT_ISOLATION is enabled; namespaces the radix prefix
    # cache so one tenant can never hit or evict another tenant's KV prefix.
    tenant_id: str | None = None

    # #1890: bits of the TurboQuant KV conversion applied to this request's
    # cache (set by the scheduler at conversion time). Surfaced per-request
    # so clients can flag/exclude precision-affected generations.
    kv_cache_quantized_bits: float | None = None

    # Paged cache fields
    block_table: Any | None = None
    shared_prefix_blocks: int = 0

    # RFC-012 stage 1a (#1915): which mechanism seeded the KV prefix cache
    # for this request ("kv_resume_disk", "kv_resume_external",
    # "content_warm_start", "paged_prefix"). Empty string = cold start (no
    # prefix reuse) or unknown mechanism.
    cache_source: str = ""

    # Multimodal content
    images: list[Any] | None = None
    videos: list[Any] | None = None

    # VLM fields
    vlm_inputs_embeds: Any | None = None
    vlm_extra_kwargs: dict[str, Any] | None = None
    vlm_image_hash: str | None = None
    vlm_cache_key_start: int = 0
    vlm_cache_key_ranges: list[tuple[int, str]] | None = None
    rope_deltas: float = 0.0

    # SpecPrefill
    specprefill_indices: Any | None = None
    specprefill_total_tokens: int = 0
    specprefill_position_offset: int = 0
    specprefill_system_end: int = 0

    # Per-request spec-decode method (#431 Step 2). Decided once at the first
    # pure-decode step; fixed for the request lifetime. None = not yet
    # decided; "" = decided no-method; else a METHOD_* canonical name.
    _active_spec_method: str | None = None

    # #1638 (TraceSpec V1): request carried a tools payload (tool-call
    # decision type). Telemetry only — set from the chat request at the API
    # boundary, consumed by request_end spec feedback; never affects routing.
    has_tools: bool = False

    # Cache corruption recovery
    cache_corruption_retries: int = 0
    generation_overflow_retries: int = 0

    # #1299: set by the add_request kv_resume re-seed hook when it seeded
    # prompt_cache from a disconnect checkpoint. The checkpoint is often a
    # tiny early-boundary artifact (e.g. 2048 tokens from a canceled
    # prefill) and must not short-circuit the paged-SSD prefix path — the
    # scheduler re-runs prefix prep for hook-seeded requests and keeps
    # whichever seed covers more tokens.
    kv_resume_seeded: bool = False

    # #1606: explicit opt-out from the admission metastability guard shed.
    # When True the request always admits, even while the guard is shedding
    # cold-prefix admissions (hit-rate EMA below floor + deep queue).
    bypass_admission_guard: bool = False

    # Prefill memory-pressure recovery
    prefill_oom_retries: int = 0
    prefill_eviction_retries: int = 0
    prefill_interactivity_retries: int = 0

    # Reasoning model support
    needs_think_prefix: bool = False
    think_prefix_sent: bool = False
    is_harmony_model: bool = False

    # Metadata
    finish_reason: str | None = None

    @property
    def vlm_extra_keys_for_cache(self) -> tuple[str, ...] | None:
        keys = []
        if self.adapter_cache_identity:
            keys.append(f"adapter:{self.adapter_cache_identity}")
        if self.vlm_image_hash:
            keys.append(self.vlm_image_hash)
        return tuple(keys) or None

    @property
    def vlm_extra_key_token_start_for_cache(self) -> int | None:
        if self.vlm_image_hash:
            return self.vlm_cache_key_start
        return None

    @property
    def vlm_extra_key_ranges_for_cache(
        self,
    ) -> list[tuple[int, tuple[str, ...]]] | None:
        if not self.vlm_cache_key_ranges:
            return None
        adapter_keys = (
            (f"adapter:{self.adapter_cache_identity}",)
            if self.adapter_cache_identity
            else ()
        )
        return [(start, (*adapter_keys, h)) for start, h in self.vlm_cache_key_ranges]

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def max_tokens(self) -> int:
        return self.sampling_params.max_tokens

    def is_finished(self) -> bool:
        return RequestStatus.is_finished(self.status)

    def get_finish_reason(self) -> str | None:
        if self.finish_reason:
            return self.finish_reason
        return RequestStatus.get_finish_reason(self.status)

    def append_output_token(self, token_id: int) -> None:
        if self.is_finished():
            logger.error(
                "append_output_token called on finished request %s (status=%s) — "
                "token %d dropped",
                getattr(self, "request_id", "?"),
                self.status,
                token_id,
            )
            return
        self.output_token_ids.append(token_id)
        self.token_freqs[token_id] += 1
        self.num_computed_tokens += 1

    def set_finished(self, status: RequestStatus, reason: str | None = None) -> None:
        self.status = status
        self.finish_reason = reason or RequestStatus.get_finish_reason(status)

    def __lt__(self, other: "Request") -> bool:
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.arrival_time < other.arrival_time

    def __hash__(self) -> int:
        return hash(self.request_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Request):
            return False
        return self.request_id == other.request_id


def queue_wait_seconds(request: "Request") -> float | None:
    # #1717: arrival -> scheduler-insert wait. _admit_time is recorded inside
    # scheduler.add_request (RT-10), which runs on the single-worker executor
    # BEHIND any in-flight step, so this gap covers executor queue time that
    # TTFT (measured from generation start) never sees. None when the request
    # has not been inserted yet.
    admit = getattr(request, "_admit_time", None)
    if admit is None or request.arrival_time is None:
        return None
    return max(0.0, admit - request.arrival_time)


@dataclass
class RequestOutput:
    request_id: str
    new_token_ids: list[int] = field(default_factory=list)
    new_text: str = ""
    output_token_ids: list[int] = field(default_factory=list)
    output_text: str = ""
    finished: bool = False
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generated_at: float | None = None
    generated_until: float | None = None
    time_to_first_token: float | None = None
    tool_calls: list[dict[str, str]] | None = None
    cached_tokens: int = 0
    cached_prefix_tokens: int = 0
    prefix_id: str | None = None
    cache_namespace: str = "default"
    error: str | None = None
    error_code: str | None = None
    error_metadata: dict | None = None
    logprobs: Any = None
    matched_stop: str | None = None
    # #1890: TurboQuant KV bits applied to this request's cache, copied from
    # the scheduler-side request flag by the engine output funnel. None =
    # fp16 / not tracked.
    kv_cache_quantized_bits: float | None = None
    # Audit M22: number of earlier outputs this request's collector dropped
    # under backpressure (oldest first). Non-zero means the delivered stream
    # has holes.
    dropped_outputs: int = 0
    # RFC-012 stage 1a (#1915): cache provenance label, copied from the
    # request at output stamping. Empty = cold start.
    cache_source: str = ""
    # RFC-012 stage 1a (#1915): decode wall-clock seconds for the finished
    # request (generation start -> finish), or None when unknown. Marked
    # missing explicitly instead of guessed from end-to-end latency.
    generation_duration_s: float | None = None

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cached_tokens": self.cached_tokens,
        }
