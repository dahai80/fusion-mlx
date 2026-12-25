"""fusion-mlx — unified local model management for Apple Silicon.

Merges the best of fusion-mlx (long-context, memory control, multi-model
concurrency) with Rapid-MLX (speculative decoding, multi-modal,
cloud routing) into a single codebase.

Key features:
- EnginePool with LRU eviction, pinning, TTL auto-unload
- 4-tier ProcessMemoryEnforcer (safe/balanced/aggressive/custom)
- Paged KV cache with SSD cold layer
- Block-aware prefix cache with copy-on-write
- Speculative decoding (SuffixDecoding, DFlash, MTP, VLM-MTP)
- OpenAI/Anthropic/Responses API compatibility
- Claude Code, OpenClaw, ComfyUI integrations

Public API: 下游推荐用 `from fusion_mlx.public_api import X`（稳定承诺）。
直接 import 子模块路径（fusion_mlx.engines.* / .model_registry / .config /
.video.*.pipeline）属内部 API，不保证稳定。详见 `public_api.py`。
"""

from ._version import __version__
from .config import MemoryConfig, MemoryTier, ServerConfig
from .dispatch import CloudRouter, RequestRouter
from .request import Request, RequestOutput, RequestStatus, SamplingParams

_LAZY_ENGINES: dict[str, tuple[str, str]] = {
    "Server": (".server", "Server"),
    "create_app": (".server", "create_app"),
    "Scheduler": (".scheduler", "Scheduler"),
    "SchedulerConfig": (".scheduler", "SchedulerConfig"),
    "SchedulingPolicy": (".scheduler", "SchedulingPolicy"),
    "SchedulerOutput": (".scheduler", "SchedulerOutput"),
    "AsyncEngineCore": (".engine_core", "AsyncEngineCore"),
    "EngineConfig": (".engine_core", "EngineConfig"),
    "EnginePool": (".pool", "EnginePool"),
    "ProcessMemoryEnforcer": (".pool", "ProcessMemoryEnforcer"),
    "MemoryProfile": (".pool", "MemoryProfile"),
    "ModelDiscovery": (".pool", "ModelDiscovery"),
    "BaseEngine": (".engines", "BaseEngine"),
    "BaseNonStreamingEngine": (".engines", "BaseNonStreamingEngine"),
    "GenerationOutput": (".engines", "GenerationOutput"),
    "BatchedEngine": (".engines", "BatchedEngine"),
    "VLMBatchedEngine": (".engines", "VLMBatchedEngine"),
    "EmbeddingEngine": (".engines", "EmbeddingEngine"),
    "RerankerEngine": (".engines", "RerankerEngine"),
    "STTEngine": (".engines", "STTEngine"),
    "TTSEngine": (".engines", "TTSEngine"),
    "STSEngine": (".engines", "STSEngine"),
    "ImageGenEngine": (".engines", "ImageGenEngine"),
    "VideoGenEngine": (".engines", "VideoGenEngine"),
}


def __getattr__(name: str):
    entry = _LAZY_ENGINES.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    submod, attr = entry
    import importlib

    mod = importlib.import_module(submod, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


__all__ = [
    # Version
    "__version__",
    # Server
    "Server",
    "create_app",
    "ServerConfig",
    "MemoryConfig",
    "MemoryTier",
    # Scheduler
    "Scheduler",
    "SchedulerConfig",
    "SchedulingPolicy",
    "SchedulerOutput",
    # Engine core
    "AsyncEngineCore",
    "EngineConfig",
    # Request
    "Request",
    "RequestOutput",
    "RequestStatus",
    "SamplingParams",
    # Engines
    "BaseEngine",
    "BaseNonStreamingEngine",
    "GenerationOutput",
    "BatchedEngine",
    "VLMBatchedEngine",
    "EmbeddingEngine",
    "RerankerEngine",
    "STTEngine",
    "TTSEngine",
    "STSEngine",
    "ImageGenEngine",
    "VideoGenEngine",
    # Pool
    "EnginePool",
    "ProcessMemoryEnforcer",
    "MemoryProfile",
    "ModelDiscovery",
    # Router
    "RequestRouter",
    "CloudRouter",
]
