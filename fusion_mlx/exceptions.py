# SPDX-License-Identifier: Apache-2.0
"""
Custom exception hierarchy for fusion-mlx.

This module provides a structured exception hierarchy for better error handling
and debugging throughout the codebase.

Usage:
    from fusion_mlx.exceptions import CacheCorruptionError, SchedulerError

    try:
        scheduler.step()
    except CacheCorruptionError as e:
        scheduler.recover()
    except SchedulerError as e:
        logger.error(f"Scheduler error: {e}")
"""

from typing import Any


class FusionMLXError(Exception):
    """Base exception for all fusion-mlx errors."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} (details: {self.details})"
        return self.message


class MLEngineError(FusionMLXError):
    """Base exception for all fusion-mlx-derived errors."""

    pass


class MLEngineMemoryError(MLEngineError):
    """Base exception for memory-related errors."""

    pass


# =============================================================================
# Cache-related Exceptions
# =============================================================================


class CacheError(FusionMLXError):
    """Base exception for cache-related errors."""

    pass


class CacheCorruptionError(CacheError):
    """
    KV cache data is corrupted or invalid.

    Recovery typically involves clearing the cache and
    rescheduling affected requests.

    Attributes:
        request_id: The request ID affected by corruption, if known.
        block_id: The block ID that is corrupted, if applicable.
    """

    def __init__(
        self,
        message: str,
        request_id: str | None = None,
        block_id: int | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.request_id = request_id
        self.block_id = block_id


class CacheMissError(CacheError):
    """
    Requested cache entry was not found.

    Typically not fatal — handle by falling back to computation.
    """

    def __init__(
        self,
        message: str,
        key: Any | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.key = key


class CacheEvictionError(CacheError):
    """
    Failed to evict cache entries.

    Can occur when eviction policies fail or when there are no
    evictable entries despite memory pressure.
    """

    pass


class CacheStorageError(CacheError):
    """
    Failed to store or retrieve cache data from storage (paged SSD/disk).

    Indicates I/O issues with the paged SSD cache storage layer.
    """

    def __init__(
        self,
        message: str,
        path: str | None = None,
        operation: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.path = path
        self.operation = operation


class CacheWriteError(CacheError):
    """Failed to write to cache storage."""


class CacheReadError(CacheError):
    """Failed to read from cache storage."""


# =============================================================================
# Scheduler-related Exceptions
# =============================================================================


class SchedulerError(FusionMLXError):
    """Base exception for scheduler-related errors."""

    pass


class RequestError(SchedulerError):
    """
    Error related to a specific request.

    Attributes:
        request_id: The ID of the request that caused the error.
    """

    def __init__(
        self,
        message: str,
        request_id: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.request_id = request_id


class RequestAbortedError(RequestError):
    """Request was aborted before completion."""

    pass


class SchedulerQueueFullError(SchedulerError):
    """
    Waiting queue depth cap exceeded.

    Raised when admission control rejects a request because the scheduler's
    waiting queue is already at the configured depth cap. Server layer maps
    this to HTTP 503 with a short Retry-After.

    Attributes:
        current_depth: Current number of waiting requests.
        max_depth: Configured queue depth cap.
    """

    def __init__(
        self,
        current_depth: int,
        max_depth: int,
        details: dict | None = None,
    ):
        super().__init__(
            f"Scheduler waiting queue full: {current_depth} >= {max_depth}",
            details,
        )
        self.current_depth = current_depth
        self.max_depth = max_depth


class RequestTimeoutError(SchedulerError):
    """An request timed out waiting for resources."""

    pass


# =============================================================================
# Model-related Exceptions
# =============================================================================


class ModelError(MLEngineError):
    """Base exception for model-related errors."""

    pass


class ModelLoadError(ModelError):
    """
    Failed to load the model.

    Attributes:
        model_name: The name/path of the model that failed to load.
    """

    def __init__(
        self,
        message: str,
        model_name: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.model_name = model_name


class ModelInferenceError(ModelError):
    """Error during model inference/generation."""

    pass


# =============================================================================
# API-related Exceptions
# =============================================================================


class APIError(MLEngineError):
    """Base exception for API-related errors."""

    pass


class InvalidRequestError(APIError):
    """
    The API request is invalid.

    Attributes:
        field: The field that is invalid, if applicable.
    """

    def __init__(
        self,
        message: str,
        field: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.field = field


class RateLimitError(APIError):
    """Request was rate limited."""

    pass


class AuthenticationError(APIError):
    """Authentication failed."""

    pass


# =============================================================================
# Configuration-related Exceptions
# =============================================================================


class ConfigurationError(MLEngineError):
    """
    Configuration is invalid or inconsistent.

    Attributes:
        config_key: The configuration key that is invalid.
    """

    def __init__(
        self,
        message: str,
        config_key: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.config_key = config_key


# =============================================================================
# Memory-related Exceptions
# =============================================================================


class OutOfMemoryError(MLEngineMemoryError):
    """
    Out of memory error.

    Typically indicates that the system has run out of GPU/CPU memory
    and cannot allocate more resources.
    """

    def __init__(
        self,
        message: str,
        requested_bytes: int | None = None,
        available_bytes: int | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.requested_bytes = requested_bytes
        self.available_bytes = available_bytes


class PrefillMemoryExceededError(MLEngineMemoryError):
    """
    Prefill would exceed memory limits.

    Raised by the pre-flight memory guard when the estimated peak memory
    for a prefill operation (model weights + KV cache + SDPA attention matrix)
    exceeds the hard memory limit. This prevents kernel panics from large
    context windows on memory-constrained systems.

    Attributes:
        request_id: The request that was rejected.
        estimated_bytes: Estimated peak memory in bytes.
        limit_bytes: Hard memory limit in bytes.
    """

    def __init__(
        self,
        message: str,
        request_id: str | None = None,
        estimated_bytes: int | None = None,
        limit_bytes: int | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, details)
        self.request_id = request_id
        self.estimated_bytes = estimated_bytes
        self.limit_bytes = limit_bytes


# =============================================================================
# Engine Pool Exceptions
# =============================================================================


class EnginePoolError(FusionMLXError):
    """Base exception for engine pool errors."""

    pass


class GenerationTimeoutError(RuntimeError):
    """
    Non-streaming generation hit the engine wall-clock watchdog.

    Distinct from a generic 500 so clients can tell a wedged/aborted
    engine apart from a legitimately long generation and retry with
    streaming or a raised FUSION_MLX_GENERATE_TIMEOUT_S.

    Attributes:
        request_id: The aborted request.
        timeout_s: The effective wall-clock limit that fired.
    """

    def __init__(self, request_id: str, timeout_s: float):
        self.request_id = request_id
        self.timeout_s = timeout_s
        super().__init__(
            f"Request {request_id} timed out after {timeout_s:.0f}s "
            f"(non-streaming generation wall clock; raise "
            f"FUSION_MLX_GENERATE_TIMEOUT_S or use streaming)"
        )


def _fuzzy_match(query: str, candidates: list[str], max_dist: int = 3) -> str | None:
    if not query or not candidates:
        return None
    q = query.lower()
    best = None
    best_d = max_dist + 1
    for c in candidates:
        cl = c.lower()
        if q == cl:
            continue
        d = _edit_distance(q, cl)
        if d < best_d:
            best_d = d
            best = c
    return best if best_d <= max_dist else None


def _edit_distance(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


class EngineDisabledError(EnginePoolError):
    """Raised when a modality is disabled by the active server profile (R-7)."""

    def __init__(self, modality: str, profile_name: str):
        self.modality = modality
        self.profile_name = profile_name
        super().__init__(
            f"Modality '{modality}' is not enabled in profile '{profile_name}'. "
            f"Enable it via settings.json (profile='standard'/'full') or "
            f"--profile flag."
        )


class ModelNotFoundError(EnginePoolError):
    """Raised when a requested model is not found."""

    def __init__(
        self,
        model_id: str,
        available_models: list[str] | None = None,
        message: str | None = None,
    ):
        self.model_id = model_id
        self.available_models = available_models or []
        if message is None:
            models_str = (
                ", ".join(self.available_models) if self.available_models else "(none)"
            )
            message = f"Model '{model_id}' not found. Available models: {models_str}"
            hint = _fuzzy_match(model_id, self.available_models)
            if hint:
                message += f" Did you mean '{hint}'?"
        super().__init__(message)


class ModelTooLargeError(EnginePoolError):
    """Raised when a model cannot fit under the current memory ceiling."""

    def __init__(
        self,
        model_id: str,
        model_size: int,
        ceiling: int,
        message: str | None = None,
    ):
        self.model_id = model_id
        self.model_size = model_size
        self.ceiling = ceiling
        if message is None:
            from .pool.model_discovery import format_size

            message = (
                f"Model '{model_id}' ({format_size(model_size)}) "
                f"does not fit under the memory ceiling "
                f"({format_size(ceiling)}). "
                f"Free system memory or lower memory_guard_tier."
            )
        super().__init__(message)


class InsufficientMemoryError(EnginePoolError):
    """Raised when there's not enough memory even after eviction."""

    def __init__(
        self,
        required: int = 0,
        current: int = 0,
        message: str | None = None,
        model_id: str | None = None,
        loaded_models: list[dict] | None = None,
        ceiling: int = 0,
    ):
        self.required = required
        self.current = current
        self.model_id = model_id
        self.loaded_models = loaded_models or []
        self.ceiling = ceiling
        if message is None:
            message = f"Insufficient memory: required {required}, current {current}"
        super().__init__(message)

    def to_error_detail(self) -> dict:
        mb = 1024 * 1024
        avail = (
            (self.ceiling - self.current) // mb
            if self.ceiling and self.ceiling > self.current
            else 0
        )
        return {
            "type": "model_unavailable",
            "message": f"Model {self.model_id} not loaded and insufficient memory",
            "required_memory_mb": self.required // mb if self.required else 0,
            "used_memory_mb": self.current // mb if self.current else 0,
            "ceiling_memory_mb": self.ceiling // mb if self.ceiling else 0,
            "available_memory_mb": avail,
            "loaded_models": self.loaded_models,
        }


class ModelLoadingError(EnginePoolError):
    """Raised when a model is already being loaded."""

    def __init__(self, model_id: str, message: str | None = None):
        self.model_id = model_id
        if message is None:
            message = f"Model '{model_id}' is already being loaded"
        super().__init__(message)


class AdapterPathError(EnginePoolError):
    """Raised when a request-supplied LoRA adapter path is invalid or outside
    the configured allow-list. Maps to HTTP 400 (client error)."""

    def __init__(self, path: str, message: str | None = None):
        self.path = path
        if message is None:
            message = (
                f"Adapter path '{path}' is empty, invalid, or outside the "
                f"allowed adapter directories. Set FUSION_LORA_ALLOWED_DIRS "
                f"(comma-separated) to enable per-request LoRA adapters."
            )
        super().__init__(message)


class AdapterIdentityMismatchError(EnginePoolError):
    """Raised when adapter bytes on disk do not match the caller's expected
    SHA-256, or the expected hash cannot be established (#2018). Maps to
    HTTP 400 like AdapterPathError: serving would silently use weights the
    caller did not authorize."""

    def __init__(self, path: str, expected_sha256: str, actual_sha256: str | None):
        self.path = path
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256
        if actual_sha256 is None:
            message = (
                f"Adapter '{path}' has no readable adapters.safetensors, so the "
                f"expected content identity {expected_sha256[:12]}... cannot be verified."
            )
        else:
            message = (
                f"Adapter '{path}' content SHA-256 {actual_sha256[:12]}... does not "
                f"match expected {expected_sha256[:12]}...; refusing to serve "
                f"unverified weights (#2018)."
            )
        super().__init__(message)


class ModelBusyError(EnginePoolError):
    """Raised when an operation would unload a model that is currently in use."""

    def __init__(self, model_id: str, operation: str):
        self.model_id = model_id
        self.operation = operation
        super().__init__(
            f"Model '{model_id}' is busy; cannot {operation} until active "
            f"requests finish or are aborted"
        )


# =============================================================================
# Routing Exceptions (fusion-mlx only)
# =============================================================================


class RouterError(FusionMLXError):
    """Base exception for routing errors."""

    pass


# =============================================================================
# MCP Errors
# =============================================================================


class MCPError(MLEngineError):
    """Base exception for MCP-related errors."""

    pass


class MCPConnectionError(MCPError):
    """Failed to connect to MCP server."""

    pass


# =============================================================================
# Helper Functions
# =============================================================================

# Patterns that indicate cache corruption (used by scheduler recovery logic)
CACHE_CORRUPTION_PATTERNS = [
    "'NoneType' object is not subscriptable",
    # Heterogeneous-batch crash: when one row has logits_processors=[proc]
    # and another has None, mlx-lm's GenerationBatch._step does
    # ``for p in self.logits_processors[e]`` over a None slot and raises
    # this exact message.  See vllm-mlx-patched commit 8d4052b for the same
    # root cause.  Issue #934.
    "'NoneType' object is not iterable",
    "BatchKVCache",
    "KVCache",
    "cache.keys",
    "cache.values",
    "'NoneType' object has no attribute",
    "not broadcastable",
    "cannot be broadcast",
    "shape mismatch",
]

# TypeError/AttributeError messages that are NOT cache corruption —
# they are application logic bugs that should surface normally rather than
# trigger cache-clear + re-prefill.
_NON_CORRUPTION_PATTERNS = [
    # None vs float/int comparison in sampling params (temperature, top_p, etc.)
    # These are input validation bugs, not cache corruption.
    "not supported between instances of 'NoneType' and 'float'",
    "not supported between instances of 'NoneType' and 'int'",
]


def is_cache_corruption_error(error: Exception) -> bool:
    """
    Check if an error indicates cache corruption.

    Examines the error message against known cache corruption patterns.
    CacheCorruptionError always matches. For TypeError/AttributeError/
    ValueError, only match if the message aligns with known corruption
    patterns — NOT arbitrary None comparisons in sampling params.

    Args:
        error: The exception to check.

    Returns:
        True if the error appears to be cache corruption.
    """
    if isinstance(error, CacheCorruptionError):
        return True
    error_str = str(error)
    # Exclude known non-corruption patterns first
    for pat in _NON_CORRUPTION_PATTERNS:
        if pat in error_str:
            return False
    # For generic TypeError/AttributeError/ValueError, only match
    # if the error message contains a known cache-corruption pattern.
    # This prevents arbitrary None comparisons (e.g. temperature > 0.0
    # where temperature is None) from triggering cache clear + re-prefill.
    if isinstance(error, (TypeError, AttributeError, ValueError)):
        return any(pattern in error_str for pattern in CACHE_CORRUPTION_PATTERNS)
    return any(pattern in error_str for pattern in CACHE_CORRUPTION_PATTERNS)


class GrammarCompileError(FusionMLXError):
    """A requested grammar (json_schema / regex / choice / lark) failed to
    compile in the active grammar backend. Raised on definite compilation
    failures so the serving surface can answer 400 instead of silently
    dropping the constraint (#2004)."""
