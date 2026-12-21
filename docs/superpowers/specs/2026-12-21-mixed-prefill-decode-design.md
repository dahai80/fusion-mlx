# Mixed prefill/decode design for #2037

## Intent

Replace sequential prefill-forward/decode-forward interference with a shared, decode-first forward on compatible cache/model paths. Preserve exact sequential greedy behavior and KV ownership.

## Constraints

- Work only in the #2037 worktree; no service restart or self-merge.
- Default-on chunked prefill is not evidence of production mixed scheduling.
- Every unsupported cache/model must retain sequential execution.
- Do not relabel mixed forward wall time as pure decode.
- No performance claim without paired real-model measurements.

## Approaches

1. Merge real `KVCache` rows through `BatchKVCache`, run one right-padded forward, then restore independent caches. This reuses existing cache conversion and sampling state. It is the selected approach.
2. Duplicate GenerationBatch forward, sampler, grammar, and token-history logic in the scheduler. Rejected: high regression risk and two decode implementations.
3. Paged-cache mixed views. Rejected for this change: paged KV parity is not established.

## Implementation

- Decode rows are selected before prefill chunks.
- Mixed forward token count is capped by `max_num_batched_tokens`; configured prefill chunk size remains the smaller cap.
- Decode rows use one token; prefill rows use remaining capacity.
- The implementation requires plain `KVCache` rows, a `BatchKVCache` generation batch, one full layer per row, and no mRoPE/paged/rotating/quantized/speculative/VLM state.
- Unequal histories are left-padded by `BatchKVCache.merge()`. RoPE uses each row's absolute cache offset, while the causal mask uses the shared storage offset `_idx`; these positions are intentionally different.

- Inputs are right-padded. Valid decode logits are gathered at their sole non-padding column, not `logits[:, -1, :]`.
- The merged cache mask includes left and right padding.
- After forward and cache finalization, decode rows return to GenerationBatch and prefill rows return to their resumable `_PrefillState` objects.
- Existing optimized GenerationBatch post-forward code handles processors, grammar, sampler selection, token histories, and async evaluation.
- Mixed enqueue accounts work without mutating cache-dependent request state. Cache finalization and completed-request insertion occur only after a successful forward and logits handoff. Errors propagate to existing fail-visible engine cleanup; no blind sequential retry occurs after possible cache mutation.

## Tests

- RED: real tiny model shared forward matches separate prefill/decode token sequences and final KV tensors.
- Decode-first budget, no decode displacement, chunk resume, completion insertion, cache ownership.
- Prefix hit, completion, abort, error, preemption/rescheduling cleanup.
- Unsupported caches take sequential fallback; unequal histories use per-row RoPE positions and storage-position causal masks.
- Mixed metrics count prefill tokens/wall time and decode-delayed steps separately.

## Delivery

Full active unit suite, Ruff, Black, paired real-model benchmark, English owner-reviewed PR. Production requires a later enabled rollout and live evidence.

## Remaining builder decisions

- Put mixed forward helpers in `sched_batch.py`; reuse GenerationBatch's optimized post-forward path through an explicit logits argument.
- Keep mixed capability checks conservative; feature flags can compare sequential and mixed arms without changing unrelated admission policy.
