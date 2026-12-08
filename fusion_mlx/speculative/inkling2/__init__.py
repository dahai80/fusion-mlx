# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 DSpark block drafter (#1782).

Ports the oMLX (Apache-2.0) Inkling2DSpark drafter for checkpoints that
ship ``mtp.safetensors`` with ``mtp_config.markov_head_type ==
"rnn_hidden"``. The drafter mixes the target's per-visit context taps
with its own softmax weights, attends over the [anchor, masks] block and
proposes through the target LM head plus an RNN Markov head.
"""

from .block_drafter import (
    Inkling2BlockDrafter,
    attach_inkling2_drafter,
    detach_inkling2_drafter,
    load_inkling2_dspark_drafter,
)
from .dspark_drafter import (
    Inkling2DSparkConfig,
    Inkling2DSparkModel,
    Inkling2MarkovHead,
    bundled_inkling2_dspark_path,
    load_inkling2_dspark_model,
)

__all__ = [
    "Inkling2BlockDrafter",
    "Inkling2DSparkConfig",
    "Inkling2DSparkModel",
    "Inkling2MarkovHead",
    "attach_inkling2_drafter",
    "bundled_inkling2_dspark_path",
    "detach_inkling2_drafter",
    "load_inkling2_dspark_drafter",
    "load_inkling2_dspark_model",
]
