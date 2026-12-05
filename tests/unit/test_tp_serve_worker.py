# M3 incr-2: TPServeWorker lockstep serving tests (tp1 greedy parity vs
# full recompute + plan offset guards + tp2 shard loading). Needs real
# mlx (no conftest mock): builds a tiny dense Qwen3 checkpoint in tmp.
import json

import pytest

mx = pytest.importorskip("mlx.core", reason="real mlx required")
import mlx.core as mx

from fusion_mlx.tp.qwen3_forward import Qwen3TPShard
from fusion_mlx.tp.serve_worker import TPServeWorker

VOCAB = 32
LAYERS = 2


def _tiny_params(seed=11):
    # Same tensor-name layout loader.shard_qwen3 expects on disk.
    shapes = []
    for i in range(LAYERS):
        a = f"model.layers.{i}"
        shapes += [
            (f"{a}.self_attn.q_proj.weight", (32, 16)),
            (f"{a}.self_attn.k_proj.weight", (16, 16)),
            (f"{a}.self_attn.v_proj.weight", (16, 16)),
            (f"{a}.self_attn.o_proj.weight", (16, 32)),
            (f"{a}.mlp.gate_proj.weight", (32, 16)),
            (f"{a}.mlp.up_proj.weight", (32, 16)),
            (f"{a}.mlp.down_proj.weight", (16, 32)),
            (f"{a}.input_layernorm.weight", (16,)),
            (f"{a}.post_attention_layernorm.weight", (16,)),
            (f"{a}.self_attn.q_norm.weight", (8,)),
            (f"{a}.self_attn.k_norm.weight", (8,)),
        ]
    shapes += [("model.embed_tokens.weight", (VOCAB, 16)), ("model.norm.weight", (16,))]
    out = {}
    for idx, (name, shape) in enumerate(shapes):
        k = mx.random.key(seed * 100 + idx)
        scale = 0.3 / (shape[0] ** 0.5 if len(shape) > 1 else 1.0)
        out[name] = (mx.random.normal(shape, key=k) * scale).astype(mx.float32)
    return out


@pytest.fixture()
def tiny_model_dir(tmp_path):
    d = tmp_path / "tiny-qwen3"
    d.mkdir()
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 16,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 32,
        "vocab_size": VOCAB,
        "tie_word_embeddings": False,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 0,
    }
    (d / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(d / "model.safetensors"), _tiny_params())
    return str(d)


def _run_worker(model_dir, prompts, steps):
    w = TPServeWorker(model_dir, 0, 1, None, max_slots=8, eos_token_id=-1)
    from fusion_mlx.tp.step_plan import Admission, SamplingParams, StepPlan

    adm = StepPlan(
        step_id=0,
        rng_seed=1,
        is_prefill=True,
        admitted=tuple(
            Admission(
                slot_id=i, tokens=tuple(t), sampling=SamplingParams(temperature=0.0)
            )
            for i, t in enumerate(prompts)
        ),
    )
    w.apply_admissions(adm)
    remaining = {i: len(t) for i, t in enumerate(prompts)}
    live = sorted(remaining)
    out = {i: [] for i in live}
    sid = 0
    while sid < steps:
        prefill = [(s, remaining[s]) for s in live if remaining.get(s, 0) > 0]
        decode = [s for s in live if remaining.get(s, 0) == 0]
        if not prefill and not decode:
            break
        for s, _ in prefill:
            remaining[s] = 0
        plan = w.build_step_plan(sid + 1, 1, prefill, decode)
        res = w.run_step(plan)
        for slot, t in zip(res.slots, res.tokens):
            out[slot].append(int(t) if not hasattr(t, "item") else int(t.item()))
        sid += 1
    return w, out


def test_tp1_worker_greedy_matches_full_recompute(tiny_model_dir):
    prompts = [[3, 7, 11, 5], [2, 13]]
    _, out = _run_worker(tiny_model_dir, prompts, steps=4)
    shard = Qwen3TPShard(
        __import__("fusion_mlx.tp.loader", fromlist=["load_config"]).load_config(
            tiny_model_dir, 1
        ),
        mx.load(f"{tiny_model_dir}/model.safetensors"),
        0,
        1,
    )
    for i, p in enumerate(prompts):
        seq = list(p)
        for _ in range(4):
            logits = shard.logits(shard.forward_hidden(mx.array([seq]), lambda o: o))
            seq.append(int(mx.argmax(logits[0, -1, :], axis=-1).item()))
        assert out[i] == seq[len(p) :]


def test_worker_offset_guard(tiny_model_dir):
    from fusion_mlx.tp.step_plan import Admission, BatchEntry, SamplingParams, StepPlan

    w = TPServeWorker(tiny_model_dir, 0, 1, None, max_slots=8)
    adm = StepPlan(
        step_id=0,
        rng_seed=1,
        is_prefill=True,
        admitted=(Admission(slot_id=0, tokens=(3, 7, 11), sampling=SamplingParams()),),
    )
    w.apply_admissions(adm)
    bad = StepPlan(
        step_id=1,
        rng_seed=1,
        is_prefill=False,
        batch=(BatchEntry(slot_id=0, token_id=0, seq_offset=2, chunk_len=1),),
        batch_slots=(0,),
        sample_indices=(0,),
    )
    with pytest.raises(ValueError, match="seq_offset"):
        w.forward(bad)


def test_tp2_sharded_workers_load(tiny_model_dir):
    w0 = TPServeWorker(tiny_model_dir, 0, 2, None, max_slots=8)
    w1 = TPServeWorker(tiny_model_dir, 1, 2, None, max_slots=8)
    assert w0.shard.local_vocab == VOCAB // 2
    assert w1.shard.vocab_start == VOCAB // 2
    assert w0.driver.vocab_end == VOCAB // 2
    assert w1.driver.vocab_end == VOCAB
