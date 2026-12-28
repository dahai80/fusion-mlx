# Tests for #1862 serve wiring: ContentCacheAdapter store gate + warm start.
import pytest

mx = pytest.importorskip("mlx.core", reason="real mlx required")
import numpy as np

from fusion_mlx.cache.content_block_index import ContentCacheAdapter, rope_bhsd

BS = 4
N_KV = 2
HD = 8


class _Cfg:
    rope_theta = 10000.0
    num_key_value_heads = N_KV
    head_dim = HD
    num_attention_heads = 4
    hidden_size = 32


class _FakeModel:
    # Stand-in for an mlx-lm model: appends deterministic per-token KV
    # (keys = token_id broadcast, values = token_id + 1) so warm-start
    # assembly can be verified positionally.
    def __init__(self):
        self.config = _Cfg()
        self.calls = 0

    def __call__(self, inputs, cache=None):
        self.calls += 1
        s = int(inputs.shape[1])
        tok1 = np.asarray(inputs, dtype=np.float32)[0]
        for c in cache or []:
            k = mx.array(np.broadcast_to(tok1[None, None, :, None], (1, N_KV, s, HD)))
            v = k + 1.0
            if getattr(c, "keys", None) is not None:
                k = mx.concatenate([c.keys, k], axis=2)
                v = mx.concatenate([c.values, v], axis=2)
            c.keys = k
            c.values = v
            c.offset = int(k.shape[2])
        return None


def _block_state(tokens, src_pos):
    # Simulate a stored block: rotated keys at src_pos with known content.
    raw = mx.zeros((1, N_KV, BS, HD)) + 3.0
    keys = rope_bhsd(raw, src_pos, 10000.0)
    values = mx.zeros((1, N_KV, BS, HD)) + 7.0
    return [{"state": (keys, values), "cache_type": "KVCache"}]


def _adapter():
    # Mechanics tests opt out of the prefill-cost admission gate (the fake
    # model has no real parameter count and prompts are tiny).
    return ContentCacheAdapter(
        _FakeModel(), BS, max_blocks=64, min_weight_bytes=0, min_prompt_tokens=0
    )


def test_probe_enabled():
    a = _adapter()
    assert a.enabled
    assert a.rope_base == 10000.0
    assert a.num_kv_heads == N_KV
    assert a.head_dim == HD


def test_probe_disabled_without_config():
    class _Bare:
        pass

    a = ContentCacheAdapter(_Bare(), BS)
    assert not a.enabled
    assert a.warm_start([1, 2, 3, 4, 5]) is None


def test_store_block_and_warm_start_mid_edit():
    a = _adapter()
    prompt_a = list(range(16))
    for i in range(4):
        a.store_block(
            prompt_a[i * BS : (i + 1) * BS],
            _block_state(prompt_a[i * BS : (i + 1) * BS], i * BS),
            i * BS,
            ["KVCache"] * 1,
        )
    # Edit block 1 only; blocks 0/2/3 keep identical content.
    prompt_b = list(range(4)) + [99, 98, 97, 96] + list(range(8, 16))
    model = _FakeModel()
    a.model = model
    warm = a.warm_start(prompt_b)
    assert warm is not None
    cache_list, cached = warm
    assert cached == 12  # 3 blocks; last block left for normal kickoff
    assert len(cache_list) == 1
    c = cache_list[0]
    assert int(c.offset) == 12
    assert tuple(c.keys.shape) == (1, N_KV, 12, HD)
    assert model.calls == 1  # only the 1-block gap was prefilled
    # Gap KV (positions 4..8) came from the fake model with prompt_b tokens.
    gap_tok = np.asarray(c.keys[0, 0, 4:8, 0])
    assert gap_tok.tolist() == [99.0, 98.0, 97.0, 96.0]


def test_warm_start_none_when_full_prefix_hit():
    a = _adapter()
    prompt = list(range(16))
    for i in range(4):
        a.store_block(
            prompt[i * BS : (i + 1) * BS],
            _block_state(prompt[i * BS : (i + 1) * BS], i * BS),
            i * BS,
            ["KVCache"],
        )
    # Identical prompt: every block hits; paged chained path handles it.
    assert a.warm_start(prompt) is None


def test_warm_start_none_when_no_suffix_hit():
    a = _adapter()
    prompt_a = list(range(16))
    for i in range(4):
        a.store_block(
            prompt_a[i * BS : (i + 1) * BS],
            _block_state(prompt_a[i * BS : (i + 1) * BS], i * BS),
            i * BS,
            ["KVCache"],
        )
    # Edit blocks 1..3: suffix run empty, nothing beyond chained.
    prompt_b = list(range(4)) + list(range(100, 112))
    assert a.warm_start(prompt_b) is None


def test_warm_start_none_when_gap_too_large():
    a = _adapter()
    prompt_a = list(range(40))
    for i in range(10):
        a.store_block(
            prompt_a[i * BS : (i + 1) * BS],
            _block_state(prompt_a[i * BS : (i + 1) * BS], i * BS),
            i * BS,
            ["KVCache"],
        )
    # Blocks 1..6 edited: gap = 6 blocks > MAX_GAP_BLOCKS (4).
    prompt_b = list(range(4)) + list(range(100, 124)) + list(range(28, 40))
    assert a.warm_start(prompt_b) is None


def test_store_gate_rejects_non_kvcache_layers():
    a = _adapter()
    a.store_block(
        [1, 2, 3, 4], _block_state([1, 2, 3, 4], 0), 0, ["KVCache", "RotatingKVCache"]
    )
    assert a.warm_start(list(range(1, 17))) is None


def test_store_gate_rejects_bad_geometry():
    a = _adapter()
    bad = [
        {"state": (mx.zeros((1, N_KV, BS + 1, HD)), mx.zeros((1, N_KV, BS + 1, HD)))}
    ]
    a.store_block([1, 2, 3, 4], bad, 0, ["KVCache"])
    assert a.warm_start(list(range(1, 17))) is None


def test_position_shifted_hit_remaps():
    # All blocks stored at src positions 100+; the served prompt edits
    # block 1, so blocks 0/2/3 hit at shifted positions and must remap.
    a = _adapter()
    toks = [7, 8, 9, 10]
    a.store_block(toks, _block_state(toks, 100), 100, ["KVCache"])
    for j, seg in enumerate([[50, 51, 52, 53], [60, 61, 62, 63], [70, 71, 72, 73]]):
        a.store_block(
            seg, _block_state(seg, 100 + (j + 1) * BS), 100 + (j + 1) * BS, ["KVCache"]
        )
    # Identical prompt would be a full chained-equivalent hit → None.
    full = toks + [50, 51, 52, 53] + [60, 61, 62, 63] + [70, 71, 72, 73]
    assert a.warm_start(full) is None
    # Edit block 1: prefix hit (remap 100->0), gap of 1 block, suffix run.
    prompt = toks + [91, 92, 93, 94] + [60, 61, 62, 63] + [70, 71, 72, 73]
    a.model = _FakeModel()
    warm = a.warm_start(prompt)
    assert warm is not None
    cache_list, cached = warm
    assert cached == 12
    c = cache_list[0]
    # Block 0 keys must equal a fresh rotation at position 0 (remapped from 100).
    raw = mx.zeros((1, N_KV, BS, HD)) + 3.0
    expected = rope_bhsd(raw, 0, 10000.0)
    assert mx.abs(c.keys[:, :, :BS, :] - expected).max().item() < 1e-5
    # Suffix block at dst 8 must equal its remap from src 108.
    seg = [60, 61, 62, 63]
    expected2 = rope_bhsd(
        rope_bhsd(_block_state(seg, 108)[0]["state"][0], 108, 10000.0, sign=-1.0),
        8,
        10000.0,
    )
    assert mx.abs(c.keys[:, :, 8:12, :] - expected2).max().item() < 1e-5


def test_index_bytes_eviction():
    a = ContentCacheAdapter(_FakeModel(), BS, max_blocks=1000, max_bytes=1)
    a.store_block([1, 2, 3, 4], _block_state([1, 2, 3, 4], 0), 0, ["KVCache"])
    # max_bytes=1 forces eviction down to empty.
    assert len(a.index._blocks) == 0
    assert a.index._bytes == 0


def _store_prefix_blocks(a, prompt, n_blocks):
    for i in range(n_blocks):
        a.store_block(
            prompt[i * BS : (i + 1) * BS],
            _block_state(prompt[i * BS : (i + 1) * BS], i * BS),
            i * BS,
            ["KVCache"],
        )


def test_warm_start_gated_on_small_model_by_default():
    # Default admission gate: the fake model exposes no real parameter
    # count (below min_model_params), so warm start is refused even when
    # the content index has hits.
    a = ContentCacheAdapter(_FakeModel(), BS, max_blocks=64)
    prompt = list(range(16))
    _store_prefix_blocks(a, prompt, 4)
    edited = list(range(4)) + list(range(100, 108)) + list(range(8, 16))
    assert a.warm_start(edited) is None


def test_warm_start_gate_opt_out_restores_mechanics():
    a = _adapter()
    prompt = list(range(16))
    _store_prefix_blocks(a, prompt, 4)
    edited = list(range(4)) + list(range(100, 108)) + list(range(8, 16))
    assert a.warm_start(edited) is not None


def test_warm_start_gated_on_short_prompt_even_big_model():
    a = ContentCacheAdapter(_FakeModel(), BS, max_blocks=64, min_weight_bytes=0)
    a._weight_bytes = 8_000_000_000
    prompt = list(range(16))
    _store_prefix_blocks(a, prompt, 4)
    edited = list(range(4)) + list(range(100, 108)) + list(range(8, 16))
    # 16 tokens < min_prompt_tokens: below the break-even regime.
    assert a.warm_start(edited) is None


def test_warm_start_gate_passes_big_model_long_prompt():
    n_blocks = ContentCacheAdapter.DEFAULT_MIN_PROMPT_TOKENS // BS
    a = ContentCacheAdapter(
        _FakeModel(), BS, max_blocks=n_blocks + 8, min_weight_bytes=0
    )
    a._weight_bytes = 8_000_000_000
    prompt = list(range(n_blocks * BS))
    _store_prefix_blocks(a, prompt, n_blocks)
    # Same-length mutation of one middle block: aligned suffix hits.
    mid = n_blocks // 2
    edited = list(prompt)
    edited[mid * BS + 1] = 999
    warm = a.warm_start(edited)
    assert warm is not None
    cache_list, covered = warm
    assert covered >= (n_blocks - 1) * BS


def test_gate_counts_real_model_weight_bytes():
    # The adapter must derive the weight size from model.parameters()
    # (a NESTED dict) when available, falling back to 0 for bare stand-ins.
    class _SizedArray:
        def __init__(self, nbytes):
            self.nbytes = nbytes

    class _SizedModel(_FakeModel):
        def parameters(self):
            return {"block": {"w": _SizedArray(4_500_000_000)}}

    a = ContentCacheAdapter(_SizedModel(), BS, max_blocks=64)
    assert a._weight_bytes == 4_500_000_000
    b = ContentCacheAdapter(_FakeModel(), BS, max_blocks=64)
    assert b._weight_bytes == 0


def test_gate_admits_real_weight_bytes_nested_dict():
    # Nested parameters dicts (real mlx nn module trees) must be walked.
    class _SizedArray:
        def __init__(self, nbytes):
            self.nbytes = nbytes

    class _NestedModel(_FakeModel):
        def parameters(self):
            return {"layers": [_SizedArray(1_000_000_000), _SizedArray(1_500_000_000)]}

    a = ContentCacheAdapter(_NestedModel(), BS, max_blocks=64)
    assert a._weight_bytes == 2_500_000_000
    assert a.min_weight_bytes == ContentCacheAdapter.DEFAULT_MIN_WEIGHT_BYTES
