# SPDX-License-Identifier: Apache-2.0
"""Model loading utilities."""

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _w4a8_requested(model_settings: Any | None) -> bool:
    # Env FUSION_MLX_W4A8=1 forces W4A8 on even when settings are absent;
    # explicit settings field wins over env when present.
    if model_settings is not None and getattr(model_settings, "w4a8_enabled", False):
        return True
    return os.environ.get("FUSION_MLX_W4A8", "") == "1"


def _moe_compile_requested(model_settings: Any | None) -> bool:
    # Env FUSION_MLX_MOE_COMPILE=1 forces MoE compile on even when settings
    # are absent; explicit settings field wins over env when present.
    if model_settings is not None and getattr(
        model_settings, "moe_compile_enabled", False
    ):
        return True
    return os.environ.get("FUSION_MLX_MOE_COMPILE", "") == "1"


def _apply_moe_compile(model: Any) -> Any:
    # Wrap each MoE block's mlp with mx.compile. The router/dispatch path
    # (gate, grouped topk, gather_mm chain) is ~10 small ops per MoE layer;
    # compiling the block fuses them into one graph and cuts per-op launch
    # overhead on the decode path. Measured on Kimi-Linear-48B-A3B b1 decode
    # (M5 Max, real weights): 8.46 -> 7.37 ms/token (-13%). Dense mlps are
    # left untouched: their GEMMs are already bandwidth-bound.
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers:
        logger.debug("moe compile: no decoder layers found, skipping")
        return model
    import mlx.core as mx

    n = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or "moe" not in type(mlp).__name__.lower():
            continue
        layer.mlp = mx.compile(mlp)
        n += 1
    logger.info("post-load MoE compile: %d MoE blocks wrapped with mx.compile", n)
    return model


def _nvfp4_dequant_requested(model_settings: Any | None) -> bool:
    if model_settings is not None and getattr(
        model_settings, "nvfp4_dequant_enabled", False
    ):
        return True
    return os.environ.get("FUSION_MLX_NVFP4_DEQUANT", "") == "1"


def _fused_divisive_norm_requested(model_settings: Any | None) -> bool:
    if model_settings is not None and getattr(
        model_settings, "fused_gdn_enabled", False
    ):
        return True
    return os.environ.get("FUSION_MLX_FUSED_GDN", "") == "1"


def _apply_nvfp4_dequant(model: Any) -> Any:
    # Post-load NVFP4 parameter-tree rewrite. Walks model.parameters() (a
    # nested {key: array|dict}) into a flat dotted dict, runs the NVFP4
    # reader, and if any tensors changed, writes them back via
    # model.update(). No-op (debug log) for non-NVFP4 checkpoints.
    try:
        from ..custom_kernels.nvfp4 import dequant_nvfp4_weights
    except Exception as e:
        logger.warning("NVFP4 dequant import failed: %s", e)
        return model
    params = model.parameters() if hasattr(model, "parameters") else None
    if params is None:
        logger.debug("NVFP4 dequant: model has no parameters(), skip")
        return model

    def _flatten(tree, prefix=""):
        out = {}
        for k, v in tree.items():
            key = f"{prefix}{k}"
            if hasattr(v, "items"):
                out.update(_flatten(v, f"{key}."))
            else:
                out[key] = v
        return out

    flat = _flatten(params)
    before_ids = {k: id(v) for k, v in flat.items()}
    flat = dequant_nvfp4_weights(flat)
    changed = [k for k, v in flat.items() if id(v) != before_ids.get(k)]
    if not changed:
        logger.debug(
            "NVFP4 dequant: no NVFP4 (uint8 + block-scale) tensors found "
            "(expected — non-NVFP4 checkpoint)"
        )
        return model
    logger.info("NVFP4 dequant: rewrote %d tensors", len(changed))

    def _inject(tree, prefix, flat):
        for k, v in tree.items():
            key = f"{prefix}{k}"
            if hasattr(v, "items"):
                _inject(v, f"{key}.", flat)
            elif key in flat:
                tree[k] = flat[key]

    _inject(params, "", flat)
    try:
        model.update(params)
    except Exception as e:
        logger.warning("NVFP4 dequant: model.update() failed: %s", e)
    return model


def materialize_lazy_state(state: dict[str, Any]) -> dict[str, Any]:
    """Force-evaluate any lazy tensors in the model state dict."""
    result = {}
    for key, value in state.items():
        if hasattr(value, "materialize"):
            value.materialize()
        result[key] = value
    return result


_QWEN4_ARCH_TYPES = ("qwen4_moe", "qwen4_exp", "qwen4_exp_text")


def _is_qwen4_type(model_type: Any, config: dict) -> bool:
    if model_type in _QWEN4_ARCH_TYPES:
        return True
    text_cfg = config.get("text_config") or {}
    return (
        isinstance(text_cfg, dict) and text_cfg.get("model_type") in _QWEN4_ARCH_TYPES
    )


def _has_mtp_heads(config: dict) -> bool:
    """True iff the model config declares any MTP head layers."""
    if int(config.get("mtp_num_hidden_layers", 0) or 0) > 0:
        return True
    if int(config.get("num_nextn_predict_layers", 0) or 0) > 0:
        return True
    text_cfg = config.get("text_config") or {}
    if int(text_cfg.get("mtp_num_hidden_layers", 0) or 0) > 0:
        return True
    if int(text_cfg.get("num_nextn_predict_layers", 0) or 0) > 0:
        return True
    return False


_MTP_WEIGHT_PREFIXES = (
    "mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "model.language_model.mtp.",
)


def _checkpoint_has_mtp_weights(model_path: str | Path) -> bool:
    """True iff the checkpoint at model_path ships any mtp.* weight tensor."""
    p = Path(model_path)
    if not p.is_dir():
        return False

    index_path = p / "model.safetensors.index.json"
    if index_path.exists():
        try:
            data = json.loads(index_path.read_text())
            weight_map = data.get("weight_map") or {}
            return any(k.startswith(_MTP_WEIGHT_PREFIXES) for k in weight_map)
        except Exception as e:
            logger.debug("Failed to read %s for mtp weight scan: %s", index_path, e)

    shards = sorted(p.glob("*.safetensors"))
    if not shards:
        return False
    try:
        import safetensors
    except Exception as e:
        logger.debug("safetensors import failed for mtp weight scan: %s", e)
        return False

    for shard in shards:
        try:
            with safetensors.safe_open(str(shard), framework="numpy") as f:
                for k in f.keys():  # noqa: SIM118
                    if k.startswith(_MTP_WEIGHT_PREFIXES):
                        return True
        except Exception as e:
            logger.debug("Failed to read %s header for mtp weight scan: %s", shard, e)
    return False


def _qwen35_layers(model: Any) -> list | None:
    # Layer list of a loaded qwen3_5 model: the ForConditionalGeneration
    # wrapper nests them at language_model.model.layers; a text-only load
    # nests them at model.layers.
    holder = getattr(model, "language_model", None) or model
    inner = getattr(holder, "model", None)
    layers = getattr(inner, "layers", None)
    return layers if isinstance(layers, list) else None


def _apply_lsa_wrap(model: Any, model_settings: Any) -> Any:
    map_path = getattr(model_settings, "lsa_map_path", None)
    if not map_path:
        raise ValueError("lsa_enabled without lsa_map_path - the LSA path needs a map")
    if getattr(model, "model_type", "") != "qwen3_5":
        raise ValueError(
            f"lsa_enabled targets model_type qwen3_5, got {getattr(model, 'model_type', None)!r}"
        )
    layers = _qwen35_layers(model)
    if not layers:
        raise ValueError(
            "lsa_enabled could not locate the decoder layer list on the model"
        )
    text_config = getattr(getattr(model, "args", None), "text_config", None) or {}
    head_dim = int(text_config.get("head_dim", 0))
    kv_heads = int(text_config.get("num_key_value_heads", 0))
    if head_dim <= 0 or kv_heads <= 0:
        raise ValueError(
            "lsa_enabled requires head_dim and num_key_value_heads in text_config"
        )
    rotary_dim = int(head_dim * float(text_config.get("partial_rotary_factor", 0.25)))
    latent_dim = kv_heads * (head_dim - rotary_dim)
    from fusion_lsa.convert.map_converter import LsaMap

    lsa_map = LsaMap(
        map_path, "qwen38_27b", num_layers=len(layers), latent_dim=latent_dim
    )
    from ..patches.qwen35_lsa.attention import wrap_lsa_layers

    tier_config = None
    tier_path = getattr(model_settings, "tier_weights_path", None)
    if tier_path:
        from ..patches.qwen35_lsa.tier import load_tier_config

        tier_config = load_tier_config(
            tier_path,
            num_layers=len(layers),
            latent_clamp=getattr(model_settings, "tier_latent_clamp", None),
        )
    wrap_lsa_layers(layers, lsa_map, rotary_dim, kv_heads, tier_config=tier_config)
    return model


def resolve_lastkv_alphas_path(model: Any, model_dir: str | Path) -> None:
    # Phase E (LastKV Preview serving): config.json carries
    # lastkv_alphas_path relative to the model dir, but the vendored port
    # has no model-dir context (the offline gate overrides it post-load,
    # the serve path does not). Absolutize in place; leave unknown values
    # untouched so genuine errors still surface in mx.load.
    inner = getattr(model, "model", model)
    al = getattr(inner, "_lastkv_alphas_path", None)
    if not al:
        return
    al_path = Path(al)
    if al_path.is_absolute() or al_path.is_file():
        return
    candidate = Path(model_dir) / al
    if candidate.is_file():
        inner._lastkv_alphas_path = str(candidate)


def apply_post_load_transforms(model: Any, model_settings: Any | None = None) -> Any:
    # Centralized post-load transform entry point. Dispatches per-setting
    # transforms that mutate the loaded model in-place. Returns the model
    # unchanged (same object) so callers can treat this as a pass-through
    # pipeline. Settings that are None/absent are no-ops.
    #
    # IndexCache: index_cache_freq is parsed from admin UI / engine_pool
    # settings (model_settings.index_cache_freq) but, without this entry
    # point, apply_index_cache was never called from any load path — the
    # feature was half-wired (settings stored, transform dead). freq<2 is
    # a no-op (apply_index_cache itself rejects <2); None/absent no-op.
    # MoE decode compile (opt-in, default off). Dispatched before the
    # settings-None early return so the FUSION_MLX_MOE_COMPILE=1 env
    # fallback works even when no settings overlay is provided.
    if _moe_compile_requested(model_settings):
        model = _apply_moe_compile(model)
    # GDN in-proj fusion (#2132 batched-decode axis): stack the four
    # GatedDeltaNet input projections into one quantized matmul per layer,
    # bitwise-identical outputs (per-layer probe at install). Default on
    # for models with GDN layers; FUSION_MLX_GDN_PROJ_FUSION=0 disables.
    try:
        from ..patches.qwen35_gdn_proj_fusion import install_gdn_proj_fusion

        install_gdn_proj_fusion(model)
    except Exception as e:
        logger.warning("GDN in-proj fusion dispatch failed: %s", e)
    if model_settings is None:
        return model
    # Fusion takeover: settings-driven lower-layer takeover (quant tagging,
    # paged kv). Runs before index_cache dispatch; independent of
    # index_cache_freq. Default OFF (fusion_takeover_enabled absent/False)
    # is a no-op passthrough.
    try:
        from ..fusion_takeover import apply_fusion_takeover

        model = apply_fusion_takeover(model, model_settings)
    except Exception as e:
        logger.warning("fusion takeover dispatch failed: %s", e)
    # LSA (latent sparse attention) for qwen3_5 checkpoints. Fail-loud on
    # purpose: a bad map or a shape mismatch must stop the boot here, not
    # degrade into a silently wrong decode path.
    if getattr(model_settings, "lsa_enabled", False):
        model = _apply_lsa_wrap(model, model_settings)
    # Phase C #4: W4A8 activation-int8 linear conversion. Replaces nn.Linear
    # and nn.QuantizedLinear with W4A8Linear (int8 activation path). Runs
    # after fusion_takeover so takeover-tagged layers are skipped by the
    # W4A8 walker (they are not bare nn.Linear). Default OFF.
    if _w4a8_requested(model_settings):
        try:
            from ..custom_kernels.phase_c import convert_to_w4a8

            group_size = (
                getattr(model_settings, "w4a8_group_size", 64)
                if model_settings is not None
                else 64
            )
            model, n = convert_to_w4a8(model, group_size=group_size)
            logger.info("post-load W4A8 conversion: %d layers", n)
        except Exception as e:
            logger.warning("post-load W4A8 conversion failed: %s", e)
    # Phase C #4: fused GDN megakernel. No in-repo model consumes standalone
    # GDN today; the converter is a no-op scan unless a module declares
    # _is_gdn. Logged at debug so the "no GDN found" message is visible
    # only when an operator explicitly opts in.
    if _fused_divisive_norm_requested(model_settings):
        try:
            from ..custom_kernels.phase_c import apply_fused_divisive_norm

            model = apply_fused_divisive_norm(model)
        except Exception as e:
            logger.warning("post-load fused GDN conversion failed: %s", e)
    # Phase C #4: NVFP4 load-time dequant. Flattens the model parameter tree
    # to a {dotted.key: array} dict and runs dequant_nvfp4_weights, which only
    # fires on uint8 weights with a sibling block-scale tensor (1 scale per 16
    # elements). A normal fp16/bf16/W4 LLM checkpoint has no such pairs → the
    # pass is a no-op logged at debug. This is a format-compatibility bridge
    # (4-bit storage win is NOT retained at inference); blocked on upstream
    # mlx#2962 for a native speed path. See custom_kernels/nvfp4.py.
    if _nvfp4_dequant_requested(model_settings):
        model = _apply_nvfp4_dequant(model)
    freq = getattr(model_settings, "index_cache_freq", None)
    if freq is None:
        return model
    try:
        freq_int = int(freq)
    except (TypeError, ValueError):
        logger.debug("index_cache_freq not int (%r), skipping transforms", freq)
        return model
    if freq_int < 2:
        logger.debug("index_cache_freq=%d < 2, skipping IndexCache", freq_int)
        return model
    try:
        from ..patches.index_cache import apply_index_cache

        applied = apply_index_cache(model, freq_int)
        if applied:
            logger.info("post-load IndexCache applied (freq=%d)", freq_int)
        else:
            logger.debug(
                "post-load IndexCache not applied (model unsupported, freq=%d)",
                freq_int,
            )
    except Exception as e:
        logger.warning("post-load IndexCache transform failed: %s", e)
    return model


def maybe_apply_pre_load_patches(
    model_name: str,
    model_settings: Any | None = None,
    for_vlm: bool = False,
) -> None:
    """Apply patches that need to run before mlx_lm.load() runs.

    Safe to call repeatedly; the patches are idempotent.
    """
    from ..patches.mlx_lm_mtp import set_mtp_active

    set_mtp_active(False)

    # Importing subpackages below triggers self-registration into the central
    # patch registry (patches/registry.py) for audit visibility. The dispatch
    # conditionals below remain explicit — they encode startswith/nested/
    # for_vlm logic that registry string-match cannot safely replace.
    from ..patches import ensure_all_registered

    ensure_all_registered()

    config_path = Path(model_name) / "config.json"
    if not config_path.exists() and "/" in model_name and not Path(model_name).is_dir():
        # HF repo id (e.g. "mlx-community/Kimi-Linear-..."): the serve path
        # passes the repo id, not a local directory, and every pre-load
        # patch dispatch below would be silently skipped. Resolve the
        # already-cached snapshot (no network) before giving up.
        try:
            from huggingface_hub import snapshot_download

            local = snapshot_download(model_name, local_files_only=True)
            # keep the original config_path on any garbage return (tests
            # stub snapshot_download); only a real file counts
            candidate = Path(local) / "config.json"
            if candidate.is_file():
                config_path = candidate
        except Exception as e:
            logger.debug(
                "No local config.json for pre-load patch dispatch (%s): %s",
                model_name,
                e,
            )
    if not config_path.exists():
        return
    try:
        config = json.loads(config_path.read_text())
    except Exception as e:
        logger.debug(
            "Could not read %s for pre-load patch dispatch: %s", config_path, e
        )
        return

    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type.startswith("deepseek_v4"):
        from ..patches.deepseek_v4 import apply_deepseek_v4_patch

        if apply_deepseek_v4_patch():
            logger.info("DeepSeek V4 pre-load patch applied for %s", model_name)

    if model_type == "glm_moe_dsa":
        from ..patches.glm_moe_dsa import apply_glm_moe_dsa_patch

        if apply_glm_moe_dsa_patch():
            logger.info("GLM MoE DSA pre-load patch applied for %s", model_name)

    if model_type == "inkling2_loop":
        from ..patches.inkling2 import apply_inkling2_patch

        if apply_inkling2_patch():
            logger.info("Inkling-2 pre-load patch applied for %s", model_name)

    if model_type == "kimi_linear":
        from ..patches.moe_fused_router import apply_moe_fused_router_patch

        if apply_moe_fused_router_patch():
            logger.info("Fused MoE router pre-load patch applied for %s", model_name)

        from ..patches.moe_ffn_native import apply_moe_ffn_native_patch

        if apply_moe_ffn_native_patch():
            logger.info("Native MoE FFN pre-load patch applied for %s", model_name)

    if model_type == "qwen3_5":
        # LSA arms only when the model settings carry lsa_enabled; the map is
        # validated here so a bad --lsa-map fails the boot, not the first decode
        _lsa_enabled = bool(
            model_settings is not None and getattr(model_settings, "lsa_enabled", False)
        )
        if _lsa_enabled:
            from ..patches import qwen35_lsa

            qwen35_lsa.activate(getattr(model_settings, "lsa_map_path", None))
            from ..patches.qwen35_lsa import apply_qwen35_lsa_patch

            apply_qwen35_lsa_patch()

    # step3p7: register mlx_lm.models.step3p7 when upstream lacks it. The
    # config may carry model_type="step3p7" at the top level or nested under
    # text_config (step3p7-on-step3p5 architecture).
    _effective_type = model_type
    if _effective_type != "step3p7":
        text_cfg = config.get("text_config") or {}
        if isinstance(text_cfg, dict) and text_cfg.get("model_type") == "step3p7":
            _effective_type = "step3p7"
    if _effective_type == "step3p7":
        from ..patches.step3p7 import apply_step3p7_patch

        if apply_step3p7_patch():
            logger.info("step3p7 pre-load patch applied for %s", model_name)

    # qwen4 (qwen4_moe / qwen4_exp): register the vendored port when the
    # pinned mlx-lm lacks it. The config carries the architecture type at
    # the top level (VLM wrapper) or nested in text_config; "qwen4_exp" is
    # the upstream name (Preview checkpoints), "qwen4_moe" the local one.
    if _is_qwen4_type(model_type, config):
        from ..patches.qwen4 import apply_qwen4_patch

        if apply_qwen4_patch():
            logger.info(
                "qwen4 pre-load patch applied for %s (model_type=%s)",
                model_name,
                model_type,
            )

    if for_vlm and model_type == "diffusion_gemma":
        # mlx-vlm quantized soft-embedding dequantize needs the mode kwarg.
        from ..patches.mlx_vlm_diffusion import apply_mlx_vlm_diffusion_patch

        if apply_mlx_vlm_diffusion_patch():
            logger.info("mlx-vlm diffusion pre-load patch applied for %s", model_name)

    if for_vlm and model_type == "qwen2_5_vl":
        # mlx-vlm 0.5.0 + MLX 0.32: mx.repeat rejects mx.array repeats, so
        # every qwen2.5-VL image request 500s in the vision tower.
        from ..patches.mlx_vlm_qwen_vl_repeat import (
            apply_mlx_vlm_qwen_vl_repeat_patch,
        )

        if apply_mlx_vlm_qwen_vl_repeat_patch():
            logger.info("qwen2.5-VL mx.repeat compat patch applied for %s", model_name)

    if _has_mtp_heads(config) and model_type:
        mtp_enabled = bool(
            model_settings is not None and getattr(model_settings, "mtp_enabled", False)
        )
        from ..patches.mlx_lm_mtp import (
            apply_mlx_lm_mtp_patch,
            set_mtp_active,
        )

        if apply_mlx_lm_mtp_patch():
            set_mtp_active(mtp_enabled)
            logger.info(
                "mlx-lm MTP pre-load patch applied for %s (mtp_enabled=%s)",
                model_name,
                mtp_enabled,
            )

        if for_vlm:
            try:
                from ..patches.mlx_vlm_mtp import (
                    apply_mlx_vlm_mtp_patch,
                    apply_mlx_vlm_mtp_runtime_patch,
                    set_mtp_attach_enabled,
                )

                # The runtime patch attaches an MTPModule whenever the config
                # declares mtp_num_hidden_layers > 0. Checkpoints that declare
                # it but ship no mtp.* tensors (issue #1426, and the MLX
                # Qwen3.5-4B build used on the serve path) then fail strict
                # load_weights with "Missing N parameters". Gate the attach on
                # the checkpoint actually carrying the weights.
                has_mtp_weights = _checkpoint_has_mtp_weights(model_name)
                set_mtp_attach_enabled(has_mtp_weights)
                if not has_mtp_weights:
                    logger.warning(
                        "VLM checkpoint %s declares MTP heads but ships no "
                        "mtp.* weights; MTP head attach disabled for this load",
                        model_name,
                    )

                apply_mlx_vlm_mtp_patch()
                apply_mlx_vlm_mtp_runtime_patch()
            except Exception as e:
                logger.debug("mlx-vlm MTP patches skipped: %s", e)

    if for_vlm and model_type and model_type.startswith("qwen3_5_moe"):
        try:
            from ..patches.qwen3_6_nested_visual import (
                apply_qwen3_6_nested_visual_patch,
            )

            if apply_qwen3_6_nested_visual_patch():
                logger.info(
                    "qwen3_6 nested-visual sanitize wrap applied for %s",
                    model_name,
                )
        except Exception as e:
            logger.debug("qwen3_6 nested-visual patch import failed: %s", e)

    if for_vlm and model_type == "minimax_m3_vl":
        try:
            from ..patches.minimax_m3_sparse_attention import (
                apply_minimax_m3_sparse_attention_patch,
            )

            if apply_minimax_m3_sparse_attention_patch():
                logger.info(
                    "minimax_m3 sparse-attention left-padding patch applied for %s",
                    model_name,
                )
        except Exception as e:
            logger.debug("minimax_m3 sparse-attention patch import failed: %s", e)


def maybe_load_custom_quantization(model_name, *, is_vlm=False):
    return None


def expand_per_layer_quant_keys(config):
    pass


def get_tokenizer_config(model_name, *, trust_remote_code=False):
    return None


def is_metal_command_buffer_timeout(exc: BaseException) -> bool:
    """True for a Metal GPU command-buffer timeout raised during model load."""
    text = str(exc)
    return "GPU Timeout" in text or "Command buffer" in text


def load_with_gpu_timeout_retry(load_fn, *args, **kwargs):
    """#1711: run a model load, retrying once on a Metal command-buffer
    timeout. Under memory pressure a single command buffer can time out
    mid-load (kIOGPUCommandBufferCallbackErrorTimeout) and fail the whole
    engine boot; the transient pressure often clears between attempts.
    All other exceptions propagate unchanged.
    """
    try:
        return load_fn(*args, **kwargs)
    except RuntimeError as e:
        if not is_metal_command_buffer_timeout(e):
            raise
        logger.warning(
            "Model load hit a Metal command-buffer timeout (%s); "
            "retrying once (#1711)",
            e,
        )
        return load_fn(*args, **kwargs)
