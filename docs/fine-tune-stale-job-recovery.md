---
doc_id: fusion-mlx/guide-fine-tune-stale-job-recovery
product: fusion-mlx
class: core
entry: training
doc_type: guide
title:
  zh: "重启后微调任务的状态恢复语义"
  en: "Fine-tune stale-job recovery semantics on restart"
audience: operator
status: draft
version: 0.10.97
updated: 2026-12-18
owner: "@dahai"
source_of_truth:
  - fusion_mlx/training/service.py
related:
  - issue #2014
  - docs/runbook-sigterm-recovery.md
---

# Fine-tune stale-job recovery on restart

## Problem

Before this fix, `FineTuneService._load_jobs` mapped persisted `running` /
`queued` jobs to in-memory `cancelled` on restart, but never persisted that
transition, stamped no terminal timestamp, and recorded no reason. Every
subsequent restart re-read the same ambiguous `running` state on disk, and
operators (and `ft status`, which reads the same admin route) could not tell
whether a job was genuinely in-flight or orphaned by a dead worker.

## Semantics: explicit cancellation, not silent resume

A persisted `running`/`queued` job whose worker process is gone cannot safely
resume — checkpoint/optimizer/adapter artifacts may be partial. Recovery is
therefore an **explicit cancellation**, not a silent resume:

- The job transitions to `CANCELLED`.
- `finished_at` is stamped (if absent) so the job has a terminal timestamp.
- A truthful `error` records the restart/recovery reason, e.g.
  `recovered on restart: previous running state could not be resumed (worker
  process gone); cancelled explicitly`.
- The transition is **persisted atomically** (temp-file + `os.replace`, fsync)
  before load returns, so a second restart observes `cancelled` on disk rather
  than the original ambiguous `running`.

Terminal jobs (`completed`, `failed`, `cancelled`) are untouched. A
config-only adapter directory (an `adapter_config.json` but no
`adapters.safetensors` weights) is never treated as completed/resumable after
recovery.

## What is preserved

- Unknown-job tolerance: an unreadable or truncated `jobs.json` does not crash
  load; the offending job simply is not returned.
- Unknown status strings map to `FAILED` rather than raising.
- Unknown config keys are tolerated (forward/backward schema compatibility).
- No spurious rewrite: when no job is stale the store file is left byte-identical.

## Concurrency

Multiple service instances (e.g. threads during an API reload) may load the
store concurrently. Persistence uses `os.replace`, which is atomic on POSIX,
so the file always parses and reflects the cancelled state; the terminal
timestamp is stable across reloads.

## Operator verification

After a restart that had in-flight fine-tune jobs:

```bash
# Job detail — status must be cancelled with a restart reason and finished_at.
curl -s http://127.0.0.1:11434/admin/api/fine-tune/jobs/<job_id>

# fusion-trainer's ft CLI reads the same route; status must agree.
ft status <job_id>
```

Acceptance: `status == "cancelled"`, `finished_at` non-null, `error` mentions
restart/recovery, and a second identical read returns the same `finished_at`
(no re-stamping).

## Regression coverage

`tests/unit/test_stale_job_recovery_2014.py` covers: running/queued recovery
and persistence, terminal-job preservation, truthful reason, mixed
stale/terminal stores, no-spurious-rewrite, a two-instance reload integration
test, a true cross-process subprocess restart, an admin-route API-reload test,
concurrent-load integrity, config-only adapter handling, and truncated-JSON
tolerance.

## Related

- fusion-mlx issue #2014 (source defect)
- `docs/runbook-sigterm-recovery.md` (server-level SIGTERM recovery)
