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
import math
import os
import threading

import mlx.core as mx

logger = logging.getLogger(__name__)

_ENV_FLAG = "FUSION_MLX_EXPERT_FOOTPRINT"
_POLICY_ENV_FLAG = "FUSION_MLX_EXPERT_FOOTPRINT_POLICY"


def _enabled() -> bool:
    return os.environ.get(_ENV_FLAG, "1") != "0"


def policy_enabled() -> bool:
    # Issue #2117: depth-policy footprint correction is opt-in (default off);
    # when off, all cost models keep byte-identical behavior.
    return os.environ.get(_POLICY_ENV_FLAG, "") == "1"


def expert_relative_cost(hint: dict | None, depth: int, ref_depth: int) -> float | None:
    # Issue #2117: relative verify cost of `depth` vs `ref_depth` under an
    # expert-activation saturation model E(d) = N * (1 - exp(-alpha * d)).
    # Returns None when no usable hint is available (callers keep their
    # token-count pricing in that case).
    if not hint:
        return None
    alpha = hint.get("alpha", 0.0)
    if alpha <= 0.0 or depth <= 0 or ref_depth <= 0:
        return None
    e_d = 1.0 - math.exp(-alpha * depth)
    e_ref = 1.0 - math.exp(-alpha * ref_depth)
    if e_ref <= 0.0:
        return None
    return e_d / e_ref


class ExpertFootprint:
    """GPU-side expert histogram accumulator with lazy host-side drain."""

    def __init__(self):
        self._lock = threading.Lock()
        self._num_layers = 0
        self._num_experts = 0
        self._hists: list[mx.array] = []
        self._samples = 0
        self._verify_active = False
        self._win_cycles = 0
        self._win_depth_sum = 0
        self._policy_hint: dict | None = None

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

    def note_verify_window(self, depth: int) -> None:
        # Host-side per-cycle depth note (issue #2117): the depth is already
        # a Python int at the call site, so this never touches the GPU.
        if depth <= 0:
            return
        with self._lock:
            self._win_cycles += 1
            self._win_depth_sum += int(depth)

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
        self._update_policy_hint(snap)
        return snap

    def _update_policy_hint(self, snap: dict) -> None:
        # Issue #2117: fit the saturation curve alpha from the drained window
        # (mean distinct experts per layer-forward + mean verify depth).
        # Host ints/floats only; the callers of policy_hint() must never
        # trigger a GPU sync.
        with self._lock:
            win_cycles, win_depth_sum = self._win_cycles, self._win_depth_sum
            self._win_cycles, self._win_depth_sum = 0, 0
            if not self._num_layers or self._num_experts <= 0:
                self._policy_hint = None
                return
            if snap["samples"] <= 0:
                self._policy_hint = None
                return
            # distinct per layer-forward: each accumulate() call is one
            # (layer, verify-forward) router output.
            distinct_pf = snap["distinct_total"] / snap["samples"]
            if win_cycles <= 0 or distinct_pf <= 0.0:
                self._policy_hint = None
                return
            avg_depth = win_depth_sum / win_cycles
            frac = distinct_pf / self._num_experts
            if frac >= 1.0 or avg_depth <= 0.0:
                self._policy_hint = None
                return
            alpha = -math.log(1.0 - frac) / avg_depth
            self._policy_hint = {
                "alpha": alpha,
                "distinct_per_forward": distinct_pf,
                "avg_depth": avg_depth,
                "num_experts": self._num_experts,
            }

    def policy_hint(self) -> dict | None:
        with self._lock:
            return dict(self._policy_hint) if self._policy_hint else None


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
