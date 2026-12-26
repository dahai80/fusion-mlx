# Copyright (c) fusion-mlx contributors
# Licensed under the Apache License, Version 2.0
"""Per-verify-cycle expert-activation footprint telemetry for MoE targets.

#2106: the grouped expert GEMM in a MoE layer pays per *activated* expert,
not per draft token, so a token-count cost model mis-prices verify-cycle
cost. This module accumulates a per-layer routed-expert histogram on the
GPU (bincount only — no host synchronization in the decode loop) and
drains it lazily from a metrics read path.
"""

import logging
import os
import threading

import mlx.core as mx

logger = logging.getLogger(__name__)

_ENV_FLAG = "FUSION_MLX_EXPERT_FOOTPRINT"


def _enabled() -> bool:
    return os.environ.get(_ENV_FLAG, "1") != "0"


class ExpertFootprint:
    """GPU-side expert histogram accumulator with lazy host-side drain."""

    def __init__(self):
        self._lock = threading.Lock()
        self._num_layers = 0
        self._num_experts = 0
        self._hists: list[mx.array] = []
        self._samples = 0
        self._verify_active = False

    def configure(self, num_layers: int, num_experts: int) -> None:
        with self._lock:
            self._num_layers = num_layers
            self._num_experts = num_experts
            self._hists = [
                mx.zeros((num_experts,), mx.int32) for _ in range(num_layers)
            ]
            self._samples = 0
            logger.info(
                "expert footprint telemetry configured: layers=%d experts=%d",
                num_layers,
                num_experts,
            )

    def register_layer(self, num_experts: int) -> None:
        # MoE blocks self-register at model construction (SparseMoeBlock
        # init); configure() remains for direct tests.
        with self._lock:
            if self._num_experts and self._num_experts != num_experts:
                raise ValueError(
                    f"expert footprint: num_experts mismatch "
                    f"({self._num_experts} registered, {num_experts} new)"
                )
            self._num_layers += 1
            self._num_experts = num_experts
            self._hists.append(mx.zeros((num_experts,), mx.int32))

    def set_verify_active(self, active: bool) -> None:
        self._verify_active = bool(active)

    def accumulate(self, layer_idx: int, idx: mx.array) -> None:
        if not _enabled() or not self._verify_active:
            return
        with self._lock:
            if layer_idx < 0 or layer_idx >= len(self._hists):
                return
            flat = idx.reshape(-1).astype(mx.int32)
            # No mx.bincount/mx.one_hot on the pinned MLX; the at-style
            # scatter-add is the version-safe equivalent.
            hist = (
                mx.zeros((self._num_experts,), mx.int32)
                .at[flat]
                .add(mx.ones(flat.shape, mx.int32))
            )
            self._hists[layer_idx] = self._hists[layer_idx] + hist
            self._samples += 1

    def drain(self, metrics=None) -> dict:
        with self._lock:
            samples = self._samples
            hists = self._hists
            self._hists = (
                [mx.zeros((h.shape[0],), mx.int32) for h in hists] if hists else []
            )
            self._samples = 0
        if not hists:
            snap = {
                "layers": [],
                "distinct_total": 0,
                "samples": samples,
            }
        else:
            for h in hists:
                mx.eval(h)
            counts = [h.tolist() for h in hists]
            layers = []
            total = 0
            for c in counts:
                distinct = sum(1 for v in c if v > 0)
                total += distinct
                layers.append({"counts": c, "distinct": distinct})
            snap = {
                "layers": layers,
                "distinct_total": total,
                "samples": samples,
            }
        if metrics is not None and snap["samples"] > 0:
            try:
                metrics.record_expert_footprint(
                    distinct_total=snap["distinct_total"],
                    samples=snap["samples"],
                )
            except Exception:
                logger.debug("expert footprint metric record failed", exc_info=True)
        return snap


_instance: ExpertFootprint | None = None
_instance_lock = threading.Lock()


def get_expert_footprint() -> ExpertFootprint:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = ExpertFootprint()
        return _instance


def reset() -> None:
    global _instance
    with _instance_lock:
        _instance = None
