# SPDX-License-Identifier: Apache-2.0
"""Prompt seeding for n-gram speculative decode.

on_new_request resets the suffix drafter per request; without prompt
seeding the predictor only learns from generated output, so on long-ctx
workloads whose output echoes prompt phrasing (summarization, RAG) the
D1 rate stays under break-even and spec never engages. Seeding indexes
the prompt tail at request start (CPU-side, lossless verify unchanged).
"""

import types

import fusion_mlx.scheduler.ngram_spec as ns
from fusion_mlx.scheduler.ngram_spec import NGramSpecState, ngram_spec_step


def _phrase_tokens():
    # Distinct tokens so k-gram matches are unambiguous.
    return [100 + i for i in range(24)]


def test_seeded_prompt_yields_draft_after_few_generated_tokens():
    st = NGramSpecState()
    prompt = _phrase_tokens() * 4  # repeated document unit
    st.predictor.add_tokens(prompt)
    # Generated output starts echoing the prompt phrase.
    for t in prompt[:2]:
        st.predictor.add_token(t)
    draft = st.predictor.predict()
    assert draft, "seeded drafter should propose a continuation"
    assert draft[0] == prompt[2]


def test_step_seeds_prompt_on_new_request():
    st = NGramSpecState()
    st.prompt_seed_tokens = 4096
    calls = {"n": 0}
    orig_add = st.predictor.add_tokens

    def _count(tokens):
        calls["n"] += 1
        orig_add(tokens)

    st.predictor.add_tokens = _count
    st.should_speculate = lambda: False  # stop right after seeding

    req = types.SimpleNamespace(prompt_token_ids=_phrase_tokens())
    sched = types.SimpleNamespace(_ngram_spec_state=st, running={"r1": req})
    out = ngram_spec_step(sched, output=None, current_token=7, request_id="r1")
    assert out == []
    assert calls["n"] == 1, "prompt must be seeded exactly once at request start"
    assert st._last_request_id == "r1"


def test_step_does_not_reseed_same_request():
    st = NGramSpecState()
    st.prompt_seed_tokens = 4096
    calls = {"n": 0}
    orig_add = st.predictor.add_tokens

    def _count(tokens):
        calls["n"] += 1
        orig_add(tokens)

    st.predictor.add_tokens = _count
    st.should_speculate = lambda: False

    req = types.SimpleNamespace(prompt_token_ids=[1, 2, 3])
    sched = types.SimpleNamespace(_ngram_spec_state=st, running={"r1": req})
    for _ in range(3):
        ngram_spec_step(sched, output=None, current_token=5, request_id="r1")
    assert calls["n"] == 1


def test_seed_cap_keeps_tail():
    st = NGramSpecState()
    st.prompt_seed_tokens = 10
    calls = {"kept": None}
    orig_add = st.predictor.add_tokens

    def _cap(tokens):
        calls["kept"] = list(tokens)
        orig_add(tokens)

    st.predictor.add_tokens = _cap
    st.should_speculate = lambda: False
    prompt = list(range(100, 130))
    req = types.SimpleNamespace(prompt_token_ids=prompt)
    sched = types.SimpleNamespace(_ngram_spec_state=st, running={"r1": req})
    ngram_spec_step(sched, output=None, current_token=1, request_id="r1")
    assert calls["kept"] == prompt[-10:]


def test_seed_disabled():
    st = NGramSpecState()
    st.prompt_seed_tokens = 0
    calls = {"n": 0}
    orig_add = st.predictor.add_tokens

    def _count(tokens):
        calls["n"] += 1
        orig_add(tokens)

    st.predictor.add_tokens = _count
    st.should_speculate = lambda: False
    req = types.SimpleNamespace(prompt_token_ids=[1, 2, 3])
    sched = types.SimpleNamespace(_ngram_spec_state=st, running={"r1": req})
    ngram_spec_step(sched, output=None, current_token=1, request_id="r1")
    assert calls["n"] == 0


def test_seed_handles_empty_prompt():
    st = NGramSpecState()
    st.prompt_seed_tokens = 16
    calls = {"n": 0}
    orig_add = st.predictor.add_tokens

    def _count(tokens):
        calls["n"] += 1
        orig_add(tokens)

    st.predictor.add_tokens = _count
    st.should_speculate = lambda: False
    req = types.SimpleNamespace(prompt_token_ids=None)
    sched = types.SimpleNamespace(_ngram_spec_state=st, running={"r1": req})
    out = ngram_spec_step(sched, output=None, current_token=1, request_id="r1")
    assert out == []
    assert calls["n"] == 0
