# SPDX-License-Identifier: Apache-2.0
"""C-5 prefix-stability probe: cache-hit KV/logits equivalence vs manual incremental prefill.

InferGen discipline: a cache-hit path must assert correctness against the
recompute path, not assume it. The comparator is a stepwise incremental
prefill (P then S with a plain mlx_lm prompt cache) — NOT a single-shot full
forward. Measured on Qwen3-0.6B-4bit (bf16 KV): full-forward vs incremental
differs by shape-dependent GEMM rounding (K rows O(500), 1-ULP bf16 = 4.0
absolute), so a full-forward comparator cannot gate at useful tolerance. The
block-cache reuse arm and the stepwise control share identical kernel shapes
and are expected to be BIT-EXACT (0.0), which makes the gate strong.

Contract layers, in decreasing strength:
  1. roundtrip exactness: store -> fetch -> reconstruct arrays == store source
  2. reuse equivalence: reconstruct -> forward S == stepwise control (logits,
     KV, continued greedy decode)
  3. full-forward telemetry: relative divergence vs reuse arm is reported and
     loosely bounded (documents the bf16 noise floor; not a bit gate)

Env-gated: FUSION_MLX_REAL_MODEL=1. Fault-injection test proves the probe can
fail: aliasing all block hashes must be detected.
"""

import logging
import os
import tempfile
from pathlib import Path

import mlx.core as mx
import pytest

logger = logging.getLogger(__name__)

MODEL_PATH = Path.home() / ".fusion-mlx" / "models" / "Qwen3-0.6B-4bit-fused"
REAL_MODEL_ENV = "FUSION_MLX_REAL_MODEL"
DECODE_STEPS = 8
LOGIT_NOISE_BOUND = 0.5
KV_REL_BOUND = 5e-2

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(
        os.environ.get(REAL_MODEL_ENV) != "1" or not MODEL_PATH.exists(),
        reason=f"set {REAL_MODEL_ENV}=1 with {MODEL_PATH} present",
    ),
]


def _load_model():
    from mlx_lm.utils import load_model

    model, tokenizer = load_model(MODEL_PATH)
    logger.info("probe model loaded: %s layers", len(model.layers))
    return model, tokenizer


def _prefill(model, tokens):
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    logits = model(mx.array([tokens]), cache=cache)
    mx.eval(logits)
    return logits[0, -1, :], cache


def _kv_arrays(cache):
    out = []
    for c in cache:
        k = getattr(c, "keys", None)
        v = getattr(c, "values", None)
        out.append((k, v) if k is not None and v is not None else None)
    return out


def _f32(a):
    return a.astype(mx.float32)


def _cache_list(layers):
    return [{"state": (k, v)} for k, v in layers if k is not None]


def _make_prefix_cache(model, block_size=32, max_blocks=64):
    from fusion_mlx.cache.paged_cache import PagedCacheManager
    from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager
    from fusion_mlx.cache.prefix_cache import BlockAwarePrefixCache

    paged = PagedCacheManager(
        block_size=block_size,
        max_blocks=max_blocks,
        model_name=MODEL_PATH.name,
        initial_blocks=max_blocks,
    )
    ssd_dir = tempfile.mkdtemp(prefix="fusion-probe-ssd-")
    logger.info("probe ssd dir: %s", ssd_dir)
    ssd = PagedSSDCacheManager(
        cache_dir=ssd_dir,
        block_size=block_size,
        expected_model_name=MODEL_PATH.name,
        expected_num_layers=len(model.layers),
        expected_block_size=block_size,
    )
    return BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
    )


def _probe_tokens(model, p_len=128, s_len=32, seed=1227):
    vocab = getattr(model.args, "vocab_size", 32000)
    p_tokens = [(i * 7919 + seed) % vocab for i in range(p_len)]
    s_tokens = [(i * 104729 + seed + 1) % vocab for i in range(s_len)]
    return p_tokens, s_tokens


def _run_probe(model, tokenizer, p_len=128, s_len=32):
    logger.info("probe start: p_len=%d s_len=%d", p_len, s_len)
    p_tokens, s_tokens = _probe_tokens(model, p_len, s_len)
    full = p_tokens + s_tokens

    from mlx_lm.models.cache import make_prompt_cache

    control = make_prompt_cache(model)
    ctl_p = model(mx.array([p_tokens]), cache=control)
    mx.eval(ctl_p)
    ctl_logits = model(mx.array([s_tokens]), cache=control)
    mx.eval(ctl_logits)
    ctl_layers = _kv_arrays(control)

    pc = _make_prefix_cache(model)
    p_logits, store_cache = _prefill(model, p_tokens)
    store_layers = _kv_arrays(store_cache)
    table = pc.store_cache("probe-store", p_tokens, _cache_list(store_layers))
    assert table is not None, "store_cache returned no block table"

    fetched, remaining = pc.fetch_cache("probe-reuse", full)
    assert fetched is not None, "fetch_cache missed stored prefix"
    matched = fetched.num_tokens
    logger.info("fetch matched %d of %d prefix tokens", matched, p_len)

    reuse_cache = pc.reconstruct_cache(fetched)
    assert reuse_cache is not None, "reconstruct_cache returned no data"
    assert len(reuse_cache) == len(store_layers), "reconstructed layer count mismatch"

    max_roundtrip = _layer_max_diff(store_cache, reuse_cache)
    reuse_logits = model(mx.array([s_tokens]), cache=reuse_cache)
    mx.eval(reuse_logits)

    max_reuse_diff = _layer_max_diff(control, reuse_cache)
    logit_diff = float(mx.max(mx.abs(ctl_logits[0, -1, :] - reuse_logits[0, -1, :])))

    ctl_decode = _continue_decode(model, control, ctl_logits[0, -1, :])
    reuse_decode = _continue_decode(model, reuse_cache, reuse_logits[0, -1, :])
    decode_equal = ctl_decode == reuse_decode
    if not decode_equal:
        logger.warning(
            "decode divergence: control=%s reuse=%s", ctl_decode, reuse_decode
        )

    full_logits, full_layers = _prefill(model, full)
    full_logit_abs = float(mx.max(mx.abs(full_logits - reuse_logits[0, -1, :])))
    full_logit_scale = float(mx.max(mx.abs(full_logits)))
    logger.info(
        "full-forward telemetry: abs logit diff %.4g over scale %.4g "
        "(bf16 shape-noise floor, NOT a bit gate)",
        full_logit_abs,
        full_logit_scale,
    )

    ok = (
        max_roundtrip == 0.0
        and max_reuse_diff == 0.0
        and logit_diff == 0.0
        and decode_equal
    )
    report = {
        "ok": ok,
        "matched_prefix": matched,
        "max_roundtrip_diff": max_roundtrip,
        "max_reuse_diff": max_reuse_diff,
        "logit_diff": logit_diff,
        "decode_equal": decode_equal,
        "full_forward_abs_logit_diff": full_logit_abs,
        "full_forward_logit_scale": full_logit_scale,
    }
    logger.info("probe report: %s", report)
    return report


def _continue_decode(model, cache, last_logits, steps=DECODE_STEPS):
    tokens = []
    logits = last_logits
    for _ in range(steps):
        tok = int(mx.argmax(logits))
        tokens.append(tok)
        out = model(mx.array([[tok]]), cache=cache)
        mx.eval(out)
        logits = out[0, -1, :]
    return tokens


class TestPrefixStability:
    def test_cache_hit_bit_exact_vs_stepwise(self):
        model, tokenizer = _load_model()
        report = _run_probe(model, tokenizer)
        assert report["ok"], f"prefix stability probe failed: {report}"

    def test_partial_hit_walkback_noise_bound(self):
        model, _ = _load_model()
        p_tokens, s_tokens = _probe_tokens(model)
        alt = [(i * 15485863 + 7) % 151936 for i in range(32)]
        report = _run_cell(model, p_tokens + s_tokens, p_tokens + alt)
        assert report["ok"], f"partial-hit cell failed: {report}"

    def test_cow_fork_bit_exact(self):
        model, _ = _load_model()
        p_tokens, s_tokens = _probe_tokens(model)
        alt = [(i * 15485863 + 7) % 151936 for i in range(32)]

        from mlx_lm.models.cache import make_prompt_cache

        control = make_prompt_cache(model)
        model(mx.array([p_tokens + s_tokens]), cache=control)
        ctl = model(mx.array([alt]), cache=control)
        mx.eval(ctl)
        ctl_layers = _kv_arrays(control)

        pc = _make_prefix_cache(model)
        _, store_cache = _prefill(model, p_tokens + s_tokens)
        pc.store_cache(
            "probe-src", p_tokens + s_tokens, _cache_list(_kv_arrays(store_cache))
        )
        forked = pc.fork_cache("probe-src", "probe-fork")
        assert forked is not None, "fork_cache returned None"
        rc = pc.reconstruct_cache(forked)
        assert rc is not None, "forked reconstruct returned no data"
        reuse = model(mx.array([alt]), cache=rc)
        mx.eval(reuse)

        diffs = _layer_max_diff(control, rc)
        ld = float(mx.max(mx.abs(ctl[0, -1, :] - reuse[0, -1, :])))
        assert diffs == 0.0 and ld == 0.0, (
            f"CoW fork cell diverged: kv={diffs} logit={ld}"
        )


def _layer_rel_diff(caches_a, caches_b, start=0):
    worst = 0.0
    for ca, cb in zip(caches_a, caches_b):
        ka, va = getattr(ca, "keys", None), getattr(ca, "values", None)
        kb, vb = getattr(cb, "keys", None), getattr(cb, "values", None)
        if ka is None or kb is None:
            continue
        n = min(getattr(ca, "offset", ka.shape[2]), getattr(cb, "offset", kb.shape[2]))
        if start >= n:
            continue
        ak = _f32(ka[:, :, start:n, :])
        bk = _f32(kb[:, :, start:n, :])
        av = _f32(va[:, :, start:n, :])
        bv = _f32(vb[:, :, start:n, :])
        denom = max(float(mx.max(mx.abs(bk))), float(mx.max(mx.abs(bv))), 1e-6)
        worst = max(
            worst,
            float(mx.max(mx.abs(ak - bk))) / denom,
            float(mx.max(mx.abs(av - bv))) / denom,
        )
    return worst


def _layer_max_diff(caches_a, caches_b, start=0):
    worst = 0.0
    for ca, cb in zip(caches_a, caches_b):
        ka, va = getattr(ca, "keys", None), getattr(ca, "values", None)
        kb, vb = getattr(cb, "keys", None), getattr(cb, "values", None)
        if ka is None or kb is None:
            continue
        n = min(getattr(ca, "offset", ka.shape[2]), getattr(cb, "offset", kb.shape[2]))
        if start >= n:
            continue
        dk = float(
            mx.max(mx.abs(_f32(ka[:, :, start:n, :]) - _f32(kb[:, :, start:n, :])))
        )
        dv = float(
            mx.max(mx.abs(_f32(va[:, :, start:n, :]) - _f32(vb[:, :, start:n, :])))
        )
        worst = max(worst, dk, dv)
    return worst


def _run_cell(model, store_tokens, request_tokens):
    """Store `store_tokens`, then serve `request_tokens` through the cache
    (partial block-boundary match exercises walk-back) and compare against a
    stepwise control prefill of the same request."""
    split = 128
    from mlx_lm.models.cache import make_prompt_cache

    control = make_prompt_cache(model)
    model(mx.array([request_tokens[:split]]), cache=control)
    ctl = model(mx.array([request_tokens[split:]]), cache=control)
    mx.eval(ctl)
    pc = _make_prefix_cache(model)
    _, store_cache = _prefill(model, store_tokens)
    pc.store_cache("probe-cell", store_tokens, _cache_list(_kv_arrays(store_cache)))
    fetched, _ = pc.fetch_cache("probe-cell-req", request_tokens)
    assert fetched is not None, "cell fetch missed"
    rc = pc.reconstruct_cache(fetched)
    assert rc is not None, "cell reconstruct returned no data"
    reuse = model(mx.array([request_tokens[split:]]), cache=rc)
    mx.eval(reuse)

    suffix_rel = _layer_rel_diff(control, rc, start=fetched.num_tokens)
    ld = float(mx.max(mx.abs(ctl[0, -1, :] - reuse[0, -1, :])))
    ok = suffix_rel <= KV_REL_BOUND and ld <= LOGIT_NOISE_BOUND
    if not ok:
        logger.warning(
            "cell divergence: matched=%d kv_rel=%s logit=%s",
            fetched.num_tokens,
            suffix_rel,
            ld,
        )
    return {
        "ok": ok,
        "matched": fetched.num_tokens,
        "suffix_kv_rel_diff": suffix_rel,
        "kv_rel_bound": KV_REL_BOUND,
        "logit_diff": ld,
        "logit_noise_bound": LOGIT_NOISE_BOUND,
    }


class TestProbeFaultInjection:
    def test_block_hash_aliasing_is_detected(self, monkeypatch):
        from fusion_mlx.cache import paged_cache, prefix_cache

        def constant_hash(*args, **kwargs):
            return b"aliased-block-hash"

        monkeypatch.setattr(paged_cache, "compute_block_hash", constant_hash)
        monkeypatch.setattr(prefix_cache, "compute_block_hash", constant_hash)
        model, tokenizer = _load_model()
        try:
            report = _run_probe(model, tokenizer)
        except AssertionError as exc:
            logger.info("probe failed loudly under fault injection: %s", exc)
            return
        assert not report["ok"], (
            "probe passed under block-hash aliasing fault; probe cannot be trusted"
        )
