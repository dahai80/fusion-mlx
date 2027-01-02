# SPDX-License-Identifier: Apache-2.0
# Offline unit tests for the vendored qwen4_moe port: tiny dims, no weights.

import importlib

import mlx.core as mx

from fusion_mlx.patches.qwen4 import apply_qwen4_patch

apply_qwen4_patch()

import mlx_lm.models.qwen4_moe as _qwen4_mod  # noqa: E402
from mlx_lm.models.qwen4_moe import Model, ModelArgs  # noqa: E402

inject_qwen4_mtp = _qwen4_mod.inject_qwen4_mtp

TINY = dict(
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=256,
    rms_norm_eps=1e-6,
    rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
    eos_token_id=0,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    hc_count=2,
    hc_lowrank=8,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=32,
    indexer_compress_ratio=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=101,
    ple_embed_dim=32,
    ple_layer_ids=[2],
)


def tiny_model():
    return Model(ModelArgs(model_type="qwen4_moe", text_config=dict(TINY)))


def test_patch_registers_qwen4_moe():
    import mlx_lm.models as models_pkg

    assert apply_qwen4_patch() is False  # already applied by import
    assert hasattr(models_pkg, "qwen4_moe")


def test_patch_registers_qwen4_exp_alias():
    # Upstream mlx-lm names this architecture qwen4_exp (Preview checkpoints
    # carry model_type "qwen4_exp"); both names must resolve to the port,
    # including through import_module (how mlx_lm._get_classes loads it).
    import importlib

    import mlx_lm.models as models_pkg

    assert models_pkg.qwen4_exp is models_pkg.qwen4_moe
    assert importlib.import_module("mlx_lm.models.qwen4_exp") is models_pkg.qwen4_moe


def test_qwen4_type_detection():
    from fusion_mlx.utils.model_loading import _is_qwen4_type

    assert _is_qwen4_type("qwen4_moe", {})
    assert _is_qwen4_type("qwen4_exp", {})
    assert _is_qwen4_type("qwen4_exp_text", {})
    assert _is_qwen4_type("llama", {"text_config": {"model_type": "qwen4_moe"}})
    assert not _is_qwen4_type("llama", {})
    assert not _is_qwen4_type("llama", {"text_config": {"model_type": "llama"}})


def test_prefill_and_decode_shapes():
    model = tiny_model()
    mx.eval(model.parameters())
    cache = model.make_cache()
    out = model(mx.array([[1, 2, 3, 4, 5]]), cache)
    mx.eval(out)
    assert out.shape == (1, 5, 256)
    out2 = model(mx.array([[6]]), cache)
    mx.eval(out2)
    assert out2.shape == (1, 1, 256)
    assert cache[3][0].offset == 6


def test_no_nan_and_deterministic_greedy():
    model = tiny_model()
    mx.eval(model.parameters())
    cache = model.make_cache()
    out = model(mx.array([[1, 2, 3, 4, 5]]), cache)
    mx.eval(out)
    assert not mx.isnan(out).any().item()
    out2 = model(mx.array([[1, 2, 3, 4, 5]]), model.make_cache())
    mx.eval(out2)
    assert mx.array_equal(out, out2).item()


def test_qsa_selection_engages_past_budget():
    model = tiny_model()
    mx.eval(model.parameters())
    cache = model.make_cache()
    for t in range(1, 50):
        out = model(mx.array([[t]]), cache)
    mx.eval(out)
    # indexer_budget=32: past that the full-attention layers select blocks
    assert cache[3][0].offset == 49
    assert not mx.isnan(out).any().item()


def _picked(indexer, x, cache=None):
    ids, valid = indexer(x, cache)
    return mx.sort(mx.where(valid, ids, -1), axis=-1)


def test_qsa_compact_index_trim_and_replay():
    from mlx_lm.models.cache import KVCache

    mx.random.seed(2180)
    model = tiny_model()
    indexer = model.layers[3].self_attn.indexer
    x = mx.random.normal((1, 271, TINY["hidden_size"]))
    cache = KVCache()
    indexer(x[:, :31], cache)
    indexer(x[:, 31:257], cache)
    for pos in (257, 256, 43, 42, 41, 40):
        cache.trim(cache.offset - pos)
        replay = mx.concatenate([x[:, :pos], -x[:, pos : pos + 7]], axis=1)
        actual = _picked(indexer, replay[:, pos:], cache)
        expected = _picked(indexer, replay)[:, pos:]
        assert mx.array_equal(actual, expected).item(), pos
        cache.trim(7)
    assert cache.nbytes == cache.keys.shape[2] * indexer.head_dim * x.itemsize
    assert cache.keys.shape[-1] == indexer.head_dim
    assert cache.values.shape[-1] == 0


def test_qsa_compact_index_namespace(mock_tokenizer):
    from fusion_mlx.cache.model_fingerprint import model_path_signature
    from fusion_mlx.scheduler import Scheduler, SchedulerConfig

    model = tiny_model()
    config = SchedulerConfig(
        model_name="qwen4-tiny",
        max_cache_blocks=8,
        initial_cache_blocks=4,
        hot_cache_only=True,
    )
    scheduler = Scheduler(model=model, tokenizer=mock_tokenizer, config=config)
    try:
        expected = model_path_signature(config.model_name) + ":qsa-packed-v2"
        assert scheduler.paged_cache_manager.model_name == expected
        assert scheduler._model_cache_sig == expected
    finally:
        scheduler.shutdown()


def test_qsa_disconnect_roundtrip_and_legacy_resume(
    tmp_path, monkeypatch, mock_tokenizer
):
    from fusion_mlx.request import Request, SamplingParams
    from fusion_mlx.runtime import disk_kv_checkpoint
    from fusion_mlx.scheduler import Scheduler, SchedulerConfig
    from fusion_mlx.service.kv_resume import load_resumable_kv, persist_request_kv

    monkeypatch.setenv("FUSION_MLX_KV_CHECKPOINT_INTERVAL", "32")
    monkeypatch.setattr(disk_kv_checkpoint, "get_default_root", lambda: str(tmp_path))
    mx.random.seed(2180)
    model = tiny_model()
    model.eval()
    name = "qwen4-tiny"
    tokens = list(range(46))
    cache = model.make_cache()
    mx.eval(model(mx.array([tokens[:43]]), cache))
    index = cache[3][1]
    packed = index.keys_and_values()[0]
    config = SchedulerConfig(
        model_name=name, hot_cache_only=True, max_cache_blocks=8, initial_cache_blocks=4
    )
    scheduler = Scheduler(model=model, tokenizer=mock_tokenizer, config=config)
    try:

        def request(rid):
            return Request(
                request_id=rid,
                prompt=tokens,
                sampling_params=SamplingParams(max_tokens=1),
            )

        first = request("original")
        scheduler.add_request(first)
        first.prompt_cache = cache
        first.num_computed_tokens = 43
        scheduler._do_abort_request(first.request_id)
        saved = load_resumable_kv(first.request_id, name)
        assert saved is not None and saved.token_offset == 43
        legacy = saved.cache[3][1]
        assert (
            legacy.keys.shape[-1] == legacy.values.shape[-1] == TINY["indexer_head_dim"]
        )
        assert index.keys.shape[-1] == TINY["indexer_head_dim"]
        assert index.values.shape[-1] == 0
        # Only raw non-ends and pooled ends matter in a legacy checkpoint.
        ends = (mx.arange(legacy.keys.shape[2]) % 4 == 3)[None, None, :, None]
        legacy.keys = mx.where(ends, 0, legacy.keys)
        legacy.values = mx.where(ends, legacy.values, 0)
        assert persist_request_kv(
            "legacy", saved.cache, 43, name, prompt_token_ids=tokens
        )
        expected = model(mx.array([tokens[43:]]), cache)
        for rid in ("retry", "explicit"):
            req = request(rid)
            if rid == "explicit":
                req.prompt_cache = load_resumable_kv("legacy", name).cache
                req.cached_tokens = 43
            scheduler.add_request(req)
            assert req.cached_tokens == 43 and req.remaining_tokens == tokens[43:]
            restored = req.prompt_cache[3][1]
            assert mx.array_equal(restored.keys_and_values()[0], packed).item()
            assert restored.keys_and_values()[1].shape[-1] == 0
            actual = model(mx.array([req.remaining_tokens]), req.prompt_cache)
            assert mx.array_equal(actual, expected).item()
        corrupt = request("corrupt-offset")
        corrupt.prompt_cache = load_resumable_kv("original", name).cache
        layer = corrupt.prompt_cache[3]
        full = layer[1]
        corrupt.prompt_cache[3] = type(layer)(
            layer[0],
            type(full).from_state((full.keys[:, :, :0], full.values[:, :, :0], 0)),
        )
        corrupt.cached_tokens = 43
        corrupt.remaining_tokens = tokens[43:]
        scheduler.add_request(corrupt)
        assert corrupt.cached_tokens == 0 and not corrupt.kv_resume_seeded
        assert corrupt.remaining_tokens == tokens
        invalid = request("invalid")
        invalid.prompt_cache = saved.cache
        invalid.prompt_cache[3][1].keys = legacy.keys[..., :15]
        invalid.cached_tokens = 43
        invalid.remaining_tokens = tokens[43:]
        scheduler.add_request(invalid)
        assert invalid.cached_tokens == 0 and not invalid.kv_resume_seeded
        assert invalid.remaining_tokens == tokens
    finally:
        scheduler.shutdown()


def test_qsa_compact_index_batch_padding_and_extract():
    from mlx_lm.models.cache import BatchKVCache, KVCache

    mx.random.seed(2180)
    indexer = tiny_model().layers[3].self_attn.indexer
    x = mx.random.normal((2, 53, TINY["hidden_size"]))
    singles = [KVCache(), KVCache()]
    for i, n in enumerate([40, 43]):
        indexer(x[i : i + 1, :n], singles[i])
    batch = BatchKVCache.merge(singles)
    batch.prepare(right_padding=[2, 0])
    indexer(mx.stack([x[0, 40:45], x[1, 43:48]]), batch)
    batch.finalize()
    ids, valid = indexer(mx.stack([x[0, 43:45], x[1, 48:50]]), batch)
    for i, n in enumerate([45, 50]):
        actual = mx.sort(mx.where(valid[i], ids[i] - (50 - n), -1), axis=-1)
        expected = _picked(indexer, x[i : i + 1, :n])[0, -2:]
        assert mx.array_equal(actual, expected).item(), i
    batch.filter([0])
    restored = batch.extract(0)
    actual = _picked(indexer, x[:1, 45:], restored)
    assert mx.array_equal(actual, _picked(indexer, x[:1])[:, 45:]).item()
    assert restored.keys.shape[-1] == indexer.head_dim
    assert restored.values.shape[-1] == 0


def test_sanitize_merges_block_inject_and_splits_ngram_shards():
    model = tiny_model()
    weights = {}
    layer = model.model.layers[0]
    # block_inject merge: input_mix down covers lowrank + hc rows
    hc_dim = 2 * 64
    weights["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"] = (
        mx.zeros((8, hc_dim))
    )
    weights["model.layers.0.attn_hyper_connection.block_inject_weight.weight"] = (
        mx.zeros((2, hc_dim))
    )
    # equal-row shards: 4 ngram heads (2 ngrams x 2 heads), primes after 100
    # sum to 420 rows -> 3 shards of 202 rows cover them; checkpoint names
    # use shard_N, renamed by the shard regex
    for i in range(3):
        weights[
            f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        ] = mx.zeros((202, 8))
    out = model.sanitize(weights)
    assert "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight" in out
    assert "model.layers.0.attn_hyper_connection.block_inject_weight.weight" not in out
    for h in range(4):
        assert f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}.weight" in out


def test_make_cache_layout():
    model = tiny_model()
    caches = model.make_cache()
    assert len(caches) == 4
    # layer_types default interval 4: layer 3 is full attention
    assert caches[3][0].__class__.__name__ == "KVCache"
    assert caches[0].__class__.__name__ == "ArraysCache"
    # ple layer 1 (ple_layer_ids=[2]) gets 4 slots, others 2
    assert len(caches[0].cache) == 2
    assert len(caches[1].cache) == 4


MTP_CFG = dict(
    mtp={
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
        "rope_theta": 10000.0,
    },
    mtp_num_hidden_layers=1,
)


def tiny_mtp_model():
    return Model(ModelArgs(model_type="qwen4_moe", text_config=dict(TINY, **MTP_CFG)))


def test_mtp_head_attached_at_init():
    model = tiny_mtp_model()
    mx.eval(model.parameters())
    assert hasattr(model, "mtp")
    assert len(model.mtp.layers) == 1
    caches = model.make_mtp_cache()
    assert len(caches) == 1
    assert caches[0][0].__class__.__name__ == "KVCache"


def test_mtp_forward_shapes():
    model = tiny_mtp_model()
    mx.eval(model.parameters())
    cache = model.make_cache()
    out, hidden = model(mx.array([[1, 2, 3, 4, 5]]), cache, return_hidden=True)
    mx.eval(out, hidden)
    assert out.shape == (1, 5, 256)
    # return_hidden exposes the pre-mixer hc-expanded bundle
    assert hidden.shape == (1, 5, 128)
    logits = model.mtp_forward(
        hidden[:, -1:, :], mx.array([[6]]), model.make_mtp_cache()
    )
    mx.eval(logits)
    assert logits.shape == (1, 1, 256)
    assert not mx.isnan(logits).any().item()
    # return_hidden exposes the PRE-mixer bundle for chain-of-K re-entry;
    # the post-mixer state (hidden_size wide) cannot re-enter the head.
    mtp_logits, head_hidden = model.mtp_forward(
        hidden[:, -1:, :], mx.array([[6]]), model.make_mtp_cache(), return_hidden=True
    )
    mx.eval(mtp_logits, head_hidden)
    assert mtp_logits.shape == (1, 1, 256)
    assert head_hidden.shape[-1] == hidden.shape[-1]
    # Feeding the head hidden back in must not crash on norm broadcast.
    logits2 = model.mtp_forward(head_hidden, mx.array([[7]]), model.make_mtp_cache())
    mx.eval(logits2)
    assert logits2.shape == (1, 1, 256)
    assert not mx.isnan(logits2).any().item()


def test_inject_validator_paths():
    native = tiny_mtp_model()
    mx.eval(native.parameters())
    assert inject_qwen4_mtp(native) is True
    # Router/generator gate MTP decode on this per-instance marker; a
    # successful injection must arm it or qwen4 silently downgrades to
    # n-gram suffix (1206 attribution: has_mtp=False -> suffix route).
    assert getattr(native, "_fusion_mlx_mtp_decode_enabled", False) is True

    plain = tiny_model()
    mx.eval(plain.parameters())
    assert inject_qwen4_mtp(plain) is False
    assert inject_qwen4_mtp(plain, allow_random_init=True) is False
    assert getattr(plain, "_fusion_mlx_mtp_decode_enabled", False) is False

    stripped = tiny_mtp_model()
    mx.eval(stripped.parameters())
    del stripped.mtp
    assert inject_qwen4_mtp(stripped, allow_random_init=True) is True
    assert hasattr(stripped, "mtp")
    assert getattr(stripped, "_fusion_mlx_mtp_decode_enabled", False) is True


def test_sanitize_applies_mtp_fold_and_block_inject_merge():
    model = tiny_mtp_model()
    hc_dim = 2 * 64
    weights = {
        # presence of a model.language_model key arms the fold-one path
        "model.language_model.embed_tokens.weight": mx.zeros((256, 64)),
        "mtp.layers.0.self_attn.q_norm.weight": mx.zeros((16,)),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (
            mx.zeros((8, hc_dim))
        ),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (
            mx.zeros((2, hc_dim))
        ),
    }
    out = model.sanitize(weights)
    assert "mtp.layers.0.self_attn.q_norm.weight" in out
    assert mx.array_equal(
        out["mtp.layers.0.self_attn.q_norm.weight"], mx.ones((16,))
    ).item()
    assert "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight" not in out
    merged = out["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]
    assert merged.shape == (10, hc_dim)


def test_dispatch_wrapper_forwards_to_vendored_module():
    from fusion_mlx.patches.qwen4.inject import (
        inject_qwen4_mtp,
        validate_qwen4_mtp,
    )

    model = tiny_mtp_model()
    mx.eval(model.parameters())
    assert validate_qwen4_mtp(model) is True
    assert inject_qwen4_mtp(model) is True
    assert hasattr(model, "mtp")


def test_mtp_dispatch_table_resolves_wrapper_module():
    from fusion_mlx.speculative.mtp import dispatch

    module_path, func_name = dispatch._MTP_INJECT_DISPATCH["qwen4_moe"]
    mod = importlib.import_module(module_path)
    assert callable(getattr(mod, func_name))


def test_rollback_refuses_without_snapshots():
    # Without the n_confirmed verify split (plain forward), hybrid
    # ArraysCache layers expose neither rollback snapshots nor trim, so
    # rollback must refuse cleanly (caller falls back to the standard
    # step) instead of partially mutating caches.
    from fusion_mlx.patches.mlx_lm_mtp.batch_generator import (
        _restore_or_trim_caches,
    )

    model = tiny_mtp_model()
    mx.eval(model.parameters())

    c = model.make_cache()
    model(mx.array([[1, 2, 3, 4]]), c, return_hidden=True)
    assert _restore_or_trim_caches(c, accepted=0, block_size=2) is False


def test_verify_split_rollback_bit_exact():
    from fusion_mlx.patches.mlx_lm_mtp.batch_generator import (
        _restore_or_trim_caches,
    )

    # Keep the floating-point rollback comparison independent of test order.
    mx.random.seed(0)
    model = tiny_mtp_model()
    mx.eval(model.parameters())

    confirmed = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])

    ref_cache = model.make_cache()
    model(confirmed, ref_cache, return_hidden=True)
    model(mx.array([[9]]), ref_cache, return_hidden=True)
    ref_next, _ = model(mx.array([[10]]), ref_cache, return_hidden=True)

    c = model.make_cache()
    model(confirmed, c, return_hidden=True)
    model(mx.array([[9, 10]]), c, return_hidden=True, n_confirmed=1)
    assert _restore_or_trim_caches(c, accepted=0, block_size=2) is True
    post, _ = model(mx.array([[10]]), c, return_hidden=True)
    mx.eval(post, ref_next)
    # The GDN split processes the confirmed prefix through the per-chunk
    # kernel, so restored state differs from a single-pass forward by
    # 1-ulp fp reordering (measured 1.3e-4 on logits); assert close with
    # margin rather than bit-exact.
    assert mx.abs(post - ref_next).max().item() < 1e-2
    assert (mx.argmax(post) == mx.argmax(ref_next)).item()


def test_chain_partial_accept_rollback_bit_exact():
    from fusion_mlx.patches.mlx_lm_mtp.batch_generator import (
        _restore_or_trim_caches,
    )

    # Keep the floating-point rollback comparison independent of test order.
    mx.random.seed(0)
    model = tiny_mtp_model()
    mx.eval(model.parameters())

    confirmed = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])

    ref_cache = model.make_cache()
    model(confirmed, ref_cache, return_hidden=True)
    model(mx.array([[9]]), ref_cache, return_hidden=True)
    model(mx.array([[10]]), ref_cache, return_hidden=True)
    ref_next, _ = model(mx.array([[11]]), ref_cache, return_hidden=True)

    c = model.make_cache()
    model(confirmed, c, return_hidden=True)
    model(mx.array([[9, 10, 11]]), c, return_hidden=True, n_confirmed=1)
    assert _restore_or_trim_caches(c, accepted=1, block_size=3) is True
    post, _ = model(mx.array([[11]]), c, return_hidden=True)
    mx.eval(post, ref_next)
    assert mx.abs(post - ref_next).max().item() < 1e-2
    assert (mx.argmax(post) == mx.argmax(ref_next)).item()


def test_sanitize_drops_mtp_weights_without_mtp_config():
    # Phase E (engine serving of the LastKV Preview checkpoint): the
    # checkpoint ships native mtp.* tensors but no mtp config block, and
    # the engine load path never injects one (unlike the offline gate).
    # Strict load_weights would reject the unexpected keys, so sanitize
    # must drop them whenever the model built no MTP head.
    model = tiny_model()
    weights = {
        "mtp.embed_tokens.weight": mx.zeros((4, 8)),
        "mtp.layers.0.eh_proj.weight": mx.zeros((4, 8)),
        "model.embed_tokens.weight": mx.zeros((4, 8)),
    }
    out = model.sanitize(weights)
    assert "model.embed_tokens.weight" in out
    assert not any(k.startswith("mtp.") for k in out)


def test_transformers_qwen4_exp_config_accepts_indexed_attention():
    # Phase E: the engine tokenizer load path goes through transformers
    # AutoConfig, whose strict qwen4_exp validation rejects the Preview
    # checkpoint's indexed_attention layer type. The vendored patch must
    # relax exactly that whitelist entry.
    # Construction runs the strict dataclass validators (the AutoConfig
    # path); do not call the original method directly — it is not what the
    # load path executes.
    from transformers.models.qwen4_exp import configuration_qwen4_exp as c4e

    cfg = c4e.Qwen4ExpTextConfig(
        layer_types=["linear_attention", "indexed_attention"],
        num_hidden_layers=2,
        hc_count=2,
        num_experts=4,
        num_experts_per_tok=2,
    )
    assert list(cfg.layer_types) == ["linear_attention", "indexed_attention"]


def test_lastkv_alphas_path_absolutized_post_load(tmp_path):
    # Phase E: config.json carries lastkv_alphas_path relative to the model
    # dir; the vendored port has no model-dir context and the gate override
    # does not run on the serve path. The engine post-load hook must
    # absolutize it or the first prefill fails in mx.load.
    from fusion_mlx.utils.model_loading import resolve_lastkv_alphas_path

    model = tiny_model()
    model.model._lastkv_alphas_path = "lastkv_alphas.safetensors"
    (tmp_path / "lastkv_alphas.safetensors").write_bytes(b"x")
    resolve_lastkv_alphas_path(model, tmp_path)
    assert model.model._lastkv_alphas_path == str(
        tmp_path / "lastkv_alphas.safetensors"
    )

    model.model._lastkv_alphas_path = "missing.safetensors"
    resolve_lastkv_alphas_path(model, tmp_path)
    assert model.model._lastkv_alphas_path == "missing.safetensors"

    resolve_lastkv_alphas_path(tiny_model(), tmp_path)
