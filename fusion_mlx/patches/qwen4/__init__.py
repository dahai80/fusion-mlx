# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (qwen4_moe) model registration for the pinned mlx-lm.

The pinned mlx-lm (0d4d3d04f) predates upstream qwen4 support, and its
internals (mlx_lm.layers package, new cache API, sparse_attention kernels)
diverged from what upstream main expects. This vendored port targets the
pinned API instead: the model file registers as ``mlx_lm.models.qwen4_moe``
so ``mlx_lm.load`` picks it up by ``model_type``, with relative imports
resolving against ``mlx_lm.models`` (step3p7 pattern).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_APPLIED = False


def _register_module() -> None:
    qualname = "mlx_lm.models.qwen4_moe"
    if qualname in sys.modules:
        return

    here = Path(__file__).parent
    file_path = here / "qwen4_moe_model.py"
    spec = importlib.util.spec_from_file_location(qualname, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for {qualname} from {file_path}")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = "mlx_lm.models"
    sys.modules[qualname] = module
    spec.loader.exec_module(module)

    import mlx_lm.models as models_pkg

    models_pkg.qwen4_moe = module
    # Upstream mlx-lm names this architecture qwen4_exp (Preview checkpoints
    # carry model_type "qwen4_exp"); register the same module under both.
    # import_module resolves submodules through sys.modules, so the alias
    # needs a sys.modules entry, not just a package attribute.
    sys.modules["mlx_lm.models.qwen4_exp"] = module
    models_pkg.qwen4_exp = module
    logger.info("Registered %s from %s", qualname, file_path.name)


def _patch_transformers_config() -> None:
    # Phase E (engine serving of the LastKV Preview checkpoint): the engine
    # tokenizer load path resolves the model config through transformers
    # AutoConfig, whose strict qwen4_exp validation whitelists only
    # linear_attention/qwen_sparse_attention. Preview checkpoints carry
    # indexed_attention consumers; relax exactly that entry and keep every
    # other invariant enforced. The check runs from the class validator
    # registry (huggingface_hub strict dataclasses), so the registry entry
    # is replaced, not just the method.
    try:
        from transformers.models.qwen4_exp import configuration_qwen4_exp as c4e
        import transformers.configuration_utils as cfg_utils
    except Exception:
        return

    # The base PretrainedConfig field validator gates layer_types against
    # this module-level tuple at call time; rebind it so indexed_attention
    # passes the generic check too.
    allowed = getattr(cfg_utils, "ALLOWED_ATTN_LAYER_TYPES", ())
    if allowed and "indexed_attention" not in allowed:
        cfg_utils.ALLOWED_ATTN_LAYER_TYPES = tuple(allowed) + ("indexed_attention",)
        logger.info(
            "transformers ALLOWED_ATTN_LAYER_TYPES extended with indexed_attention"
        )

    cls = c4e.Qwen4ExpTextConfig
    validators = list(getattr(cls, "__class_validators__", []) or [])
    if any(getattr(v, "_lastkv_relaxed", False) for v in validators):
        return

    supported = {"linear_attention", "qwen_sparse_attention", "indexed_attention"}

    def validate_architecture(self):
        unsupported_layer_types = sorted(set(self.layer_types) - supported)
        if unsupported_layer_types:
            raise ValueError(
                f"Unsupported Qwen4-Exp layer types: {unsupported_layer_types}."
            )
        output_gate_type = self.output_gate_type or self.hidden_act
        if output_gate_type not in {"sigmoid", "silu"}:
            raise ValueError(
                f"Unsupported Qwen4-Exp output gate activation: {output_gate_type}."
            )
        if self.hc_count <= 1:
            raise ValueError(f"Qwen4-Exp requires hc_count > 1, got {self.hc_count}.")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be > 0, got {self.num_experts}.")
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError(
                "num_experts_per_tok must be in [1, num_experts], "
                f"got {self.num_experts_per_tok} and {self.num_experts}."
            )
        if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
            raise ValueError(
                "moe_intermediate_size and shared_expert_intermediate_size must be > 0."
            )
        qsa_fields = (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
        qsa_values = {name: getattr(self, name) for name in qsa_fields}
        if any(value is not None for value in qsa_values.values()):
            missing = [name for name, value in qsa_values.items() if value is None]
            if missing:
                raise ValueError(f"QSA config is missing required fields: {missing}.")
            if any(value <= 0 for value in qsa_values.values()):
                raise ValueError(f"QSA config values must be positive: {qsa_values}.")
            if self.indexer_kv_heads != 1:
                raise ValueError("Qwen4-Exp QSA requires indexer_kv_heads=1.")
            if self.indexer_budget % self.indexer_compress_ratio != 0:
                raise ValueError(
                    "indexer_budget must be divisible by indexer_compress_ratio."
                )
            partial_rotary_factor = (self.rope_parameters or {}).get(
                "partial_rotary_factor", 1.0
            )
            rotary_dim = int(self.head_dim * partial_rotary_factor)
            if rotary_dim > self.indexer_head_dim:
                raise ValueError(
                    "Qwen4-Exp attention RoPE dimensions must fit the QSA index "
                    f"head: rotary_dim={rotary_dim}, "
                    f"indexer_head_dim={self.indexer_head_dim}."
                )
        if self.ple_layer_ids:
            ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if (
                ngram_heads <= 0
                or self.ple_embed_dim <= 0
                or self.ple_embed_dim % ngram_heads != 0
            ):
                raise ValueError(
                    "ple_embed_dim and the total number of n-gram heads must be "
                    "positive, and ple_embed_dim must be divisible by the number "
                    f"of heads: {self.ple_embed_dim} % {ngram_heads} != 0."
                )
            invalid_ple_layers = [
                layer_id
                for layer_id in self.ple_layer_ids
                if layer_id < 1 or layer_id > self.num_hidden_layers
            ]
            if invalid_ple_layers:
                raise ValueError(
                    f"ple_layer_ids must contain one-indexed ids in "
                    f"[1, {self.num_hidden_layers}], got {invalid_ple_layers}."
                )
            non_linear_ple_layers = [
                layer_id
                for layer_id in self.ple_layer_ids
                if self.layer_types[layer_id - 1] != "linear_attention"
            ]
            if non_linear_ple_layers:
                raise ValueError(
                    "Qwen4-Exp PLE is only supported on linear_attention layers, "
                    f"got PLE on layers {non_linear_ple_layers}."
                )
            if self.eos_token_id is None or (
                isinstance(self.eos_token_id, list) and not self.eos_token_id
            ):
                raise ValueError(
                    "eos_token_id must be set when Qwen4-Exp PLE layers are enabled."
                )

    validate_architecture._lastkv_relaxed = True
    replaced = False
    for i, v in enumerate(validators):
        if getattr(v, "__name__", "") == "validate_architecture":
            validators[i] = validate_architecture
            replaced = True
            break
    if not replaced:
        return
    cls.__class_validators__ = validators
    logger.info("transformers qwen4_exp config whitelist relaxed for indexed_attention")


def apply_qwen4_patch() -> bool:
    """Register ``mlx_lm.models.qwen4_moe`` when upstream does not provide it."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        importlib.import_module("mlx_lm.models.qwen4_moe")
        logger.info("mlx-lm provides qwen4_moe natively; vendored port not applied")
        return False
    except ImportError:
        pass

    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        logger.debug("mlx_lm not importable - qwen4 patch skipped")
        return False

    _register_module()
    _patch_transformers_config()
    _APPLIED = True
    logger.info("qwen4_moe vendored port applied")
    return True
