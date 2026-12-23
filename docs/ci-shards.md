---
doc_id: fusion-mlx/guide/ci-shards
product: fusion-mlx
class: core
entry: service
doc_type: guide
title: { zh: "CI test shards", en: "CI test shards" }
audience: engineer
status: draft
version: 0.10.97
updated: 2026-12-23
owner: "@dahai"
source_of_truth:
  - .github/workflows/ci.yml
  - scripts/shard_tests.py
  - scripts/pytest_shard.py
---

# CI Test Shards

CI splits `tests/unit` into keyword-based shards (see `scripts/shard_tests.py`):
`core`, `llm`, `modal`, `infra`, `exp`, `rest`, `rest2` (`rest`/`rest2` are an
even/odd split of the catch-all). The `test-versions` job repeats the `core`
shard on Python 3.11 and 3.13.

## Reproduce a shard locally

From the repository root:

```bash
python -m pytest -p scripts.pytest_shard --ci-shard core tests/unit --collect-only -q
```

Add the CI flags for a full reproduction (CI=true enables the macOS skip
markers applied by `tests/unit/conftest.py`):

```bash
CI=true python -m pytest -p scripts.pytest_shard --ci-shard core tests/unit \
    -v --tb=short --cov=fusion_mlx --cov-report=term-missing \
    --cov-fail-under=0 --timeout=600
```

Use `python scripts/shard_tests.py core` to inspect the manifest — never as a
list of pytest arguments. Passing hundreds of explicit file paths to pytest
re-traverses the whole package per argument; the `scripts/pytest_shard.py`
plugin collects the directory once and filters before module imports, which
cut per-shard collection from ~24 min to seconds with identical test selection.

Per-shard coverage is reported, not gated (`--cov-fail-under=0`): each shard
exercises only its slice of `fusion_mlx/`. Coverage artifacts remain uploaded
for cross-shard combining.

## Latency triage

When a shard job is slow, distinguish where the time goes before acting:

- **Runner-assignment delay** — job created vs job started. A `cancelled`
  job with no runner assigned establishes nothing about test health; rerun it.
- **Time to first test** — collection phase. Should be seconds with the
  plugin; minutes mean collection regressed.
- **Test runtime** — read `--durations=15` in the log tail.

On retried attempts, exclude inherited results from the earlier attempt
(compare step start times) before drawing conclusions.
