# SPDX-License-Identifier: Apache-2.0
"""Perplexity evaluation + quant-variant discovery (#1914 part 3, #1947).

Contract: the model's weights are really loaded and forwarded — metadata
arithmetic is never reported as a benchmark. The dataset text is fixed
(vendored wikitext-2-raw validation prefix) so ppl deltas across
quantization variants of one model are comparable.
"""

import json
import logging
import math
from pathlib import Path

logger = logging.getLogger(__name__)

_EVAL_DATA = Path(__file__).parent / "eval_data" / "ppl_wikitext2_valid_prefix.txt"
_MODELS_ROOT = Path.home() / ".fusion-mlx" / "models"
_DEFAULT_WINDOW = 2048

_BUILTIN_DATASET_LABEL = "wikitext2-valid-prefix-300k"


def load_dataset_text(dataset_path: str | None = None) -> tuple[str, str]:
    """Return (text, label). A caller-supplied path overrides the vendored
    prefix; both are labeled so results carry their dataset provenance."""
    if dataset_path:
        text = Path(dataset_path).read_text(encoding="utf-8", errors="replace")
        return text, f"path:{dataset_path}"
    return _EVAL_DATA.read_text(encoding="utf-8"), _BUILTIN_DATASET_LABEL


def compute_ppl(
    model,
    tokenizer,
    text: str,
    window: int = _DEFAULT_WINDOW,
    max_windows: int | None = None,
    progress_callback=None,
) -> dict:
    """Windowed token NLL over `text`; ppl = exp(mean NLL).

    Non-overlapping windows of `window` tokens. The trailing partial
    window is evaluated too (it still carries evidence). Returns raw
    counters — the caller labels the response.
    """
    import mlx.core as mx
    import mlx.nn as nn

    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise ValueError("dataset too short to evaluate (need >= 2 tokens)")

    windows = []
    for start in range(0, len(ids) - 1, window):
        chunk = ids[start : start + window + 1]
        windows.append(chunk)
    if max_windows is not None:
        windows = windows[:max_windows]

    total_nll = 0.0
    total_tokens = 0
    for step, chunk in enumerate(windows, start=1):
        src = mx.array([chunk[:-1]])
        tgt = mx.array([chunk[1:]])
        logits = model(src)
        log_probs = nn.log_softmax(logits.astype(mx.float32), axis=-1)
        picked = mx.take_along_axis(log_probs, tgt[:, :, None], axis=-1).squeeze(-1)
        nll = -picked.sum().item()
        total_nll += nll
        total_tokens += int(tgt.size)
        if progress_callback is not None:
            progress_callback(step)

    mean_nll = total_nll / total_tokens
    ppl = math.exp(mean_nll) if mean_nll < 700 else float("inf")
    logger.info(
        "ppl-eval: tokens=%d windows=%d nll/tok=%.4f ppl=%.3f",
        total_tokens,
        len(windows),
        mean_nll,
        ppl,
    )
    return {
        "ppl": ppl,
        "nll_per_token": mean_nll,
        "tokens_evaluated": total_tokens,
        "windows": len(windows),
        "window": window,
    }


def _quantization_label(config: dict) -> dict:
    q = config.get("quantization")
    if not q:
        return {"quantized": False}
    return {
        "quantized": True,
        "bits": q.get("bits"),
        "group_size": q.get("group_size"),
    }


def discover_quant_variants(model: str) -> list[dict]:
    """Enumerate on-disk variants of one model under ~/.fusion-mlx/models.

    A variant is any directory whose name shares the base stem of `model`
    (the model name with known quant/dtype suffixes stripped) and that
    carries a config.json. Quantization facts come from each config.json —
    never guessed from the directory name.
    """
    stem = Path(model).name
    for suffix in ("-4bit-fused", "-4bit", "-8bit", "-bf16", "-fused"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if "--" in stem:
        stem = stem.split("--")[-1]

    variants = []
    if not _MODELS_ROOT.is_dir():
        return variants
    for entry in sorted(_MODELS_ROOT.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if stem not in entry.name:
            continue
        config_path = entry / "config.json"
        if not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("quant-variants: unreadable config %s", config_path)
            continue
        variants.append(
            {
                "name": entry.name,
                "path": str(entry),
                **_quantization_label(config),
            }
        )
    return variants
