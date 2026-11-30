# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 DSpark block drafter (#1782).

Ports the oMLX (Apache-2.0) Inkling2DSpark drafter for checkpoints that
ship ``mtp.safetensors`` with ``mtp_config.markov_head_type ==
"rnn_hidden"``. The drafter mixes the target's per-visit context taps
with its own softmax weights, attends over the [anchor, masks] block and
proposes through the target LM head plus an RNN Markov head.
"""

from .dspark_drafter import (
    Inkling2DSparkConfig,
    Inkling2DSparkModel,
    Inkling2MarkovHead,
    bundled_inkling2_dspark_path,
    load_inkling2_dspark_model,
)

__all__ = [
    "Inkling2DSparkConfig",
    "Inkling2DSparkModel",
    "Inkling2MarkovHead",
    "bundled_inkling2_dspark_path",
    "load_inkling2_dspark_model",
]
