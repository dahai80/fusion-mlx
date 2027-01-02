import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import CacheList

from fusion_mlx.patches.qwen4.inject import _vendored

_q = _vendored()
Model = _q.Model
ModelArgs = _q.ModelArgs
TextArgs = _q.TextArgs

H = 16
HKV = 2
D = 256


def tiny_config(layer_types, **over):
    cfg = dict(
        hidden_size=256,
        num_hidden_layers=len(layer_types),
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=D,
        vocab_size=128,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        eos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        hc_count=2,
        hc_lowrank=8,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=2,
        ngram_size=2,
        heads_per_ngram=1,
        ngram_vocab_size_base=64,
        ple_embed_dim=8,
        ple_layer_ids=[],
        layer_types=layer_types,
    )
    cfg.update(over)
    return cfg


def tiny_text_args(layer_types, **over):
    return TextArgs.from_dict(tiny_config(layer_types, **over))


LASTKV_FIELDS = dict(
    lastkv_chunk_size=8,
    lastkv_sink_tokens=2,
    lastkv_donor_layers=[5],
    lastkv_use_cross_head_dual_donor=True,
    lastkv_use_dyn_adapter=True,
    lastkv_dyn_adapter_rank=8,
    lastkv_use_kv_adapter=True,
    lastkv_use_prev_chunk_blend=False,
)

IDX_TYPES = ["linear_attention"] * 8
for i in (2, 5, 7):
    IDX_TYPES[i] = "indexed_attention"


def write_identity_alphas(path, consumers):
    rows = len(consumers)
    tensors = {
        "blend_params.mk_nope_hi": mx.array(
            np.tile(np.eye(192, dtype=np.float32), (2, 2))[None].repeat(rows, 0)
        ),
        "blend_params.mk_rope_a_hi": mx.ones((rows, 2, 2, 32)),
        "blend_params.mk_rope_b_hi": mx.zeros((rows, 2, 2, 32)),
        "blend_params.mv_hi": mx.array(
            np.eye(512, dtype=np.float32)[None].repeat(rows, 0)
        ),
        "blend_params.dynq_w1": mx.zeros((rows, H, 192, 8)),
        "blend_params.dynq_w2": mx.zeros((rows, H, 8, 384)),
        "blend_params.dynq_w3": mx.zeros((rows, H, 192, 8)),
        "blend_params.dyno_w1": mx.zeros((rows, H, 512, 8)),
        "blend_params.dyno_w2": mx.zeros((rows, H, 8, D)),
        "blend_params.dyno_wq": mx.zeros((rows, H, 192, 8)),
    }
    mx.save_safetensors(str(path), tensors)


def build_lastkv_model(tmp_path):
    alphas = tmp_path / "alphas.safetensors"
    write_identity_alphas(alphas, [2, 7])
    model = Model(
        ModelArgs(
            model_type="qwen4_exp",
            text_config=tiny_config(
                IDX_TYPES, lastkv_alphas_path=str(alphas), **LASTKV_FIELDS
            ),
        )
    )
    model.eval()
    return model


class TestTextArgsLastKV:
    def test_accepts_lastkv_fields(self):
        args = tiny_text_args(IDX_TYPES, **LASTKV_FIELDS)
        assert args.lastkv_chunk_size == 8
        assert args.lastkv_sink_tokens == 2
        assert args.lastkv_donor_layers == [5]
        assert args.lastkv_alphas_path is None

    def test_first_attention_falls_back_to_indexed(self):
        model = Model(
            ModelArgs(model_type="qwen4_exp", text_config=tiny_config(IDX_TYPES))
        )
        assert model.model.first_attention == 2


class TestMakeCacheLastKV:
    def test_consumer_wiring(self, tmp_path):
        model = build_lastkv_model(tmp_path)
        caches = model.make_cache()
        assert isinstance(caches[2], CacheList)
        assert isinstance(caches[5], CacheList)
        assert model.model.layers[2].self_attn.lastkv_donor_kv is caches[5][0]
        assert model.model.layers[7].self_attn.lastkv_donor_kv is caches[5][0]
        assert model.model.layers[5].self_attn.lastkv_donor_kv is None
        assert model.model.layers[2].self_attn.lastkv_params is not None
        assert model.model.layers[7].self_attn.lastkv_params is not None

    def test_forward_prefill_and_decode(self, tmp_path):

        model = build_lastkv_model(tmp_path)
        caches = model.make_cache()
        ids = mx.array(
            [[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4]]
        )
        logits = model(ids, cache=caches)
        assert logits.shape == (1, 24, 128)
        nxt = model(mx.array([[7]]), cache=caches)
        assert nxt.shape == (1, 1, 128)
