# fusion-migration shim: mlx_lm.models.muse_spark.model is missing from
# installed mlx-lm 0.32.3.dev8. inkling2 only imports
# shard_experts_inplace, which is multi-GPU sharding — single-GPU serving
# never reaches it. Fail visibly instead of silently no-op'ing.

import mlx.core as mx
import mlx.nn as nn

__all__ = ["shard_experts_inplace"]


def shard_experts_inplace(
    module: nn.Module, sharding: str, group: mx.distributed.Group
) -> None:
    raise NotImplementedError(
        "Multi-GPU expert sharding for inkling2 requires"
        " mlx_lm.models.muse_spark.model.shard_experts_inplace from"
        " mlx-lm 'New models layout' (#2082), not present in the pinned"
        " mlx-lm. Single-GPU serving does not use it."
    )
