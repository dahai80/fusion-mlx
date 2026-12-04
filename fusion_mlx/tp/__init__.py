# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel primitives (TP milestone 1).

v2 (post expert review): native sharded linear wrappers (4 quant modes),
subgroup-disciplined topology, offline pack-aware sharder, and the complete
control-plane StepPlan instruction set. The 3-D (DP x PP x TP) orthogonal
split is deferred until 2-rank TP proves its value; subgroup discipline in
topology.make_tp_group already encodes the M2 extension path.
"""

from .async_control import SlotTokenTable, StepWatchdog, dynamic_step_timeout
from .driver import TPDriver
from .embedding import sharded_embed_lookup, validate_vocab_shard
from .mem_quota import procs_on_host, recommended_mem_fraction
from .models_adapter import (
    TPMLP,
    BlockGeometry,
    TPAttention,
    TPEmbedding,
    TPModelConfig,
    block_geometry,
)
from .parallel_linear import (
    MODE_DEFAULTS,
    ColumnParallelLinear,
    RowParallelLinear,
    pack_factor,
)
from .penalties import apply_local_penalties, slot_rng_key
from .step_plan import Admission, BatchEntry, SamplingParams, StepPlan
from .topology import TPContext, make_tp_group, resolve_tp_context
from .transport import TcpControlChannel, broadcast_step_plan
from .vocab_parallel import (
    K_CAND,
    candidate_probs,
    global_logit_stats,
    greedy_next_token,
    renormalize_candidates,
)

__all__ = [
    "ColumnParallelLinear",
    "RowParallelLinear",
    "MODE_DEFAULTS",
    "pack_factor",
    "StepPlan",
    "Admission",
    "BatchEntry",
    "SamplingParams",
    "broadcast_step_plan",
    "TcpControlChannel",
    "TPContext",
    "resolve_tp_context",
    "make_tp_group",
    "global_logit_stats",
    "greedy_next_token",
    "candidate_probs",
    "renormalize_candidates",
    "K_CAND",
    "sharded_embed_lookup",
    "validate_vocab_shard",
    "SlotTokenTable",
    "StepWatchdog",
    "dynamic_step_timeout",
    "procs_on_host",
    "recommended_mem_fraction",
    "BlockGeometry",
    "TPAttention",
    "TPMLP",
    "TPEmbedding",
    "TPModelConfig",
    "block_geometry",
    "TPDriver",
    "apply_local_penalties",
    "slot_rng_key",
]
