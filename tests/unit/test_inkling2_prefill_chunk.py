# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from fusion_mlx.patches.inkling2.omlx_impl.dspark import (
    Inkling2DSparkConfig,
    Inkling2DSparkModel,
)
from fusion_mlx.patches.mlx_lm_mtp import batch_generator as bg
from fusion_mlx.speculative.inkling2.block_drafter import (
    Inkling2BlockDrafter,
    attach_inkling2_drafter,
    detach_inkling2_drafter,
)


def _tiny_dspark_config():
    return Inkling2DSparkConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        local_layer_ids=[0],
        sliding_window=16,
        block_size=4,
        markov_rank=4,
        target_layer_ids=[0, 1],
        vocab_size=32,
        unpadded_vocab_size=32,
        final_logit_softcapping=0.0,
    )


class _DummyTarget(nn.Module):
    def __init__(self, hidden: int = 16, vocab: int = 32):
        super().__init__()
        self.model = SimpleNamespace(
            embed=nn.Embedding(vocab, hidden),
            embed_norm=nn.RMSNorm(hidden),
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.layers = [SimpleNamespace()]
        self._omlx_mtp_row_exact_verify = False
        self.calls: list[dict] = []

    def __call__(
        self,
        inputs,
        cache=None,
        return_hidden: bool = False,
        capture_layer_ids=None,
        **kwargs,
    ):
        drafter = getattr(self, "_omlx_drafter", None)
        scope = getattr(drafter, "scope_uids", None)
        b, seq = int(inputs.shape[0]), int(inputs.shape[1])
        if cache:
            dummy_kv = mx.zeros((b, 1, seq, 4), dtype=mx.bfloat16)
            for c in cache:
                if hasattr(c, "update_and_fetch"):
                    c.update_and_fetch(dummy_kv, dummy_kv)
        self.calls.append(
            {
                "shape": (b, seq),
                "return_hidden": return_hidden,
                "capture_layer_ids": capture_layer_ids,
                "scope": scope,
            }
        )
        observe = bool(
            capture_layer_ids is None
            and not return_hidden
            and scope
            and seq == 1
            and b == len(scope)
        )
        # Deterministic logits: predict (token + 1) % 32
        nxt = (inputs.astype(mx.int32) + 1) % 32
        logits = mx.zeros((b, seq, 32), dtype=mx.float32)
        oh = mx.eye(32, dtype=mx.float32)[nxt]
        logits = logits + oh * 10.0

        taps = [mx.ones((b, seq, 16), dtype=mx.bfloat16) for _ in range(2)]
        if observe:
            drafter.observe(scope, taps)
            return logits
        if return_hidden:
            return SimpleNamespace(
                logits=logits,
                hidden_states=taps + [mx.ones((b, seq, 16), dtype=mx.bfloat16)],
                gdn_states=None,
            )
        if capture_layer_ids is not None:
            return SimpleNamespace(logits=logits, hidden_states=taps)
        return logits

    def mtp_partial_rollback(self, cache, accepted, num_drafts: int) -> bool:
        rejected = int(num_drafts) - int(accepted)
        if rejected <= 0:
            return True
        for c in cache:
            if hasattr(c, "trim"):
                c.trim(rejected)
        return True


def _make_drafter():
    cfg = _tiny_dspark_config()
    target = _DummyTarget(hidden=cfg.hidden_size, vocab=cfg.vocab_size)
    draft_model = Inkling2DSparkModel(cfg).bind(target)
    drafter = Inkling2BlockDrafter(draft_model, source_path="test", depth=3)
    attach_inkling2_drafter(target, drafter, max_batch_size=1)
    return target, drafter


def test_block_drafter_prefix_cache_roundtrip():
    target, drafter = _make_drafter()
    prompt_a = [1, 2, 3, 4, 5, 6]
    # Simulate prefill capture on request A
    taps_a = [mx.ones((1, 5, 16), dtype=mx.bfloat16) for _ in range(2)]
    drafter.seed_request("req-a", taps_a, position=0)
    drafter.bind_uid("req-a", 10)
    # Run one draft step to commit history
    drafts, _, _ = drafter.draft_one(
        10,
        [mx.ones((1, 1, 16), dtype=mx.bfloat16) for _ in range(2)],
        mx.array([6], dtype=mx.int32),
    )
    assert int(drafts.shape[0]) == 3

    # Release request A with full token history -> populates _kept
    drafter.release_request("req-a", tokens=prompt_a + [7, 8])
    drafter.release([10])
    assert "req-a" in drafter._kept

    # Request B hits prefix cache for first 6 tokens -> restores context
    prompt_b = [1, 2, 3, 4, 5, 6, 9, 10]
    restored = drafter.prepare_request("req-b", prompt_b, cached=6)
    assert restored == 6
    drafter.bind_uid("req-b", 20)
    assert drafter._rows[20].restored is not None

    # Detach clears all state
    detach_inkling2_drafter(target)
    assert getattr(target, "_omlx_drafter", None) is None
    assert len(drafter._rows) == 0
    assert len(drafter._kept) == 0


def test_batch_generator_dynamic_concurrency_switching():
    bg.apply()
    target, drafter = _make_drafter()

    # Create a real GenerationBatch-like sequence via BatchGenerator
    from mlx_lm.generate import BatchGenerator

    gen = BatchGenerator(target, max_tokens=12, stop_tokens={99})
    try:
        # 1) Single request starts -> should enter block-drafter MTP path
        uid1 = gen.insert([[1, 2, 3]], max_tokens=[12])[0]
        drafter.seed_request(
            "r1", [mx.ones((1, 2, 16), dtype=mx.bfloat16) for _ in range(2)], position=0
        )
        drafter.bind_uid("r1", uid1)

        out1 = []
        # Step several tokens in singleton mode (including prompt processing step)
        for _ in range(10):
            _, resps = gen._next()
            for r in resps:
                if r.uid == uid1:
                    out1.append(r.token)
            if len(out1) >= 4:
                break
        assert out1 == [4, 5, 6, 7]
        # Verify at least one multi-row verify call occurred in singleton mode
        assert any(
            c["return_hidden"] and c["shape"][1] > 1 for c in target.calls
        ), f"Expected singleton block-drafter verify call, got {target.calls}"

        # 2) Second request arrives mid-generation -> dynamic switch 1 -> 2 (pure batch)
        uid2 = gen.insert([[10, 11]], max_tokens=[3])[0]
        drafter.seed_request(
            "r2", [mx.ones((1, 1, 16), dtype=mx.bfloat16) for _ in range(2)], position=0
        )
        drafter.bind_uid("r2", uid2)

        out2 = []
        saw_batch2 = False
        calls_before_merge = len(target.calls)
        for _ in range(30):
            p_resps, resps = gen._next()
            if not p_resps and not resps:
                break
            if len(resps) >= 2:
                saw_batch2 = True
            for r in resps:
                if r.uid == uid1:
                    out1.append(r.token)
                elif r.uid == uid2:
                    out2.append(r.token)

        assert saw_batch2, "Expected dynamic switch to batch>=2 pure batching"
        # Batch>=2 calls must use plain decode (return_hidden=False), never MTP
        batch2_calls = [
            c for c in target.calls[calls_before_merge:] if c["shape"][0] >= 2
        ]
        assert batch2_calls
        assert all(not c["return_hidden"] for c in batch2_calls)

        # Verify bit-exact outputs for both requests across 1 -> 2 -> 1 transitions
        assert out1 == [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        assert out2 == [12, 13, 14]

        # 3) After uid2 finishes (max_tokens=3) and uid1 continues alone (2 -> 1),
        # singleton MTP should recover seamlessly
        post_batch2_verify = [
            c
            for c in target.calls[calls_before_merge:]
            if c["shape"][0] == 1 and c["return_hidden"] and c["shape"][1] > 1
        ]
        assert post_batch2_verify, "Expected MTP recovery after batch shrunk back to 1"
    finally:
        gen.close()
        detach_inkling2_drafter(target)


def test_prefill_chunk_seeds_only_drafter_window():
    target, drafter = _make_drafter()
    # Window is sliding_window - 1 = 15
    assert drafter.window == 15
    # Prompt length 25 -> only positions [10, 25) fall in drafter window
    taps = [mx.ones((1, 10, 16), dtype=mx.bfloat16) for _ in range(2)]
    drafter.seed_request("long-req", taps, position=10)
    drafter.bind_uid("long-req", 7)
    assert drafter._rows[7].pending_len == 10
    assert drafter._rows[7].fed == 10
    detach_inkling2_drafter(target)


def test_context_copy_integration_in_block_drafter_cycle():
    bg.apply()
    target, drafter = _make_drafter()
    from mlx_lm.generate import BatchGenerator

    # Repeating pattern longer than _ENTER_MATCH (12) so ContextCopy triggers
    pattern = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    prompt = pattern + pattern[:-2]
    gen = BatchGenerator(target, max_tokens=10, stop_tokens={99})
    try:
        uid = gen.insert([prompt], max_tokens=[10])[0]
        drafter.seed_request(
            "cc-req",
            [mx.ones((1, 15, 16), dtype=mx.bfloat16) for _ in range(2)],
            position=len(prompt) - 16,
        )
        drafter.bind_uid("cc-req", uid)
        out = []
        for _ in range(20):
            p_resps, resps = gen._next()
            if not p_resps and not resps:
                break
            for r in resps:
                if r.uid == uid:
                    out.append(r.token)
        assert len(out) == 10
        # DummyTarget predicts (tok + 1) % 32 starting from prompt[-1] = 14
        assert out == [(14 + i + 1) % 32 for i in range(10)]
    finally:
        gen.close()
        detach_inkling2_drafter(target)


def test_response_cache_fingerprint_includes_chat_template_kwargs():
    from fusion_mlx.cache.response_cache import ResponseCache

    rc = ResponseCache()
    msgs = [{"role": "user", "content": "hi"}]
    k_default = rc.fingerprint(model="m", messages=msgs, temperature=0.0)
    k_think_on = rc.fingerprint(
        model="m",
        messages=msgs,
        temperature=0.0,
        chat_template_kwargs={"enable_thinking": True},
    )
    k_think_off = rc.fingerprint(
        model="m",
        messages=msgs,
        temperature=0.0,
        chat_template_kwargs={"enable_thinking": False},
    )
    assert k_think_on != k_think_off
    assert k_think_on != k_default
    assert k_think_off != k_default


def test_inkling2_skips_default_system_prompt():
    from fusion_mlx.engines.batched import BatchedEngine

    eng = BatchedEngine.__new__(BatchedEngine)
    eng._inkling2_flag = True
    msgs = [{"role": "user", "content": "hello"}]
    assert eng._sort_system_first(msgs) == msgs

    eng._inkling2_flag = False
    out = eng._sort_system_first(msgs)
    assert out[0]["role"] == "system"
    assert out[1]["role"] == "user"
