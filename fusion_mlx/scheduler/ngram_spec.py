# SPDX-License-Identifier: Apache-2.0
"""N-gram speculative decode integration.

Uses NGramPredictor (CPU-side) to draft K tokens from n-gram patterns,
then verifies them in a single forward pass of the target model.

Unlike draft-model spec decode, this has ZERO GPU overhead for drafting —
predictions come from a CPU hash table. The only GPU cost is the verify
pass, which processes K tokens in one batch.

Token flow:
  1. Regular _step() produces token T
  2. ngram_spec_step looks up n-gram predictions [D1, D2, ..., DK]
  3. Feed [D1, D2, ..., DK] to target model for verification
  4. Accepted drafts + resampled token are emitted as RequestOutputs
"""

import copy
import logging
import time

import mlx.core as mx

from ..request import RequestOutput
from ..speculative.ngram_predictor import NGramPredictor

logger = logging.getLogger(__name__)

# Predictor backend: "suffix" (SuffixDecodingDrafter — variable-length suffix
# + majority vote + confidence truncation, higher acceptance) or "ngram"
# (basic fixed-order NGramPredictor). Suffix wins on repetitive output because
# it matches longer context and votes across all occurrences instead of
# most-frequent-continuation. Env-gated for A/B.
NGRAM_SPEC_PREDICTOR = __import__("os").environ.get(
    "FUSION_NGRAM_SPEC_PREDICTOR", "suffix"
)
NGRAM_SPEC_SUFFIX_MAX_DRAFT = int(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_SUFFIX_MAX_DRAFT", "4")
)
NGRAM_SPEC_SUFFIX_MAX_LEN = int(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_SUFFIX_MAX_LEN", "8")
)
NGRAM_SPEC_SUFFIX_MIN_CONF = float(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_SUFFIX_MIN_CONF", "0.3")
)


class SuffixDrafterAdapter:
    # NGramPredictor-compatible shim over SuffixDecodingDrafter. Exposes the
    # exact surface NGramSpecState calls (reset/add_token/add_tokens/predict/
    # predict_top1/record_accepted/get_stats/num_draft) so the spec verify path
    # is predictor-agnostic. Suffix drafter's majority-vote + confidence
    # truncation yields higher per-step acceptance than fixed-order most-frequent
    # continuation, directly raising decode_tps on repetitive output.
    def __init__(self, num_draft: int, max_suffix_len: int, min_conf: float):
        from ..speculative.suffix_decoding import SuffixDecodingDrafter

        self._drafter = SuffixDecodingDrafter(
            max_draft_tokens=num_draft,
            max_suffix_len=max_suffix_len,
            min_confidence=min_conf,
        )
        self.num_draft = num_draft
        self.order = max_suffix_len

    def reset(self):
        d = self._drafter
        d._tokens.clear()
        d._shift = 0
        for bucket in d._suffix_index:
            bucket.clear()
        d.stats = type(d.stats)()

    def add_token(self, token: int):
        self._drafter.add_generated_token(token)

    def add_tokens(self, tokens: list[int]):
        self._drafter.add_prompt_tokens(tokens)

    def predict(self, context: list[int] | None = None) -> list[int]:
        return self._drafter.get_draft()

    def predict_top1(self, context: list[int] | None = None) -> int | None:
        draft = self._drafter.get_draft()
        return draft[0] if draft else None

    def record_accepted(self, n_accepted: int):
        self._drafter.record_acceptance(n_accepted)

    def get_stats(self) -> dict:
        return self._drafter.stats_dict()


NGRAM_SPEC_ENABLED = (
    __import__("os").environ.get("FUSION_NGRAM_SPEC_ENABLED", "1") == "1"
)
NGRAM_SPEC_WARMUP = int(__import__("os").environ.get("FUSION_NGRAM_SPEC_WARMUP", "5"))
NGRAM_SPEC_MIN_ACCEPT = float(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_MIN_ACCEPT", "0.05")
)
# Conservative break-even used until real T_verify/T_decode is measured.
# GDN verify forwards are expensive (recurrent layers don't batch), so a
# model-specific V/K is computed online; this default just keeps spec off
# until V is known on workloads where D1 match rate is mediocre.
NGRAM_SPEC_DEFAULT_BREAK_EVEN = float(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_BREAK_EVEN", "0.5")
)
# Predictor geometry. order=5 needs a 5-token exact repeat before firing,
# which is too strict for short repetitive patterns (code, lists) where spec
# otherwise wins big. order=3 fires ~4x more often with no false-accept cost
# (rejected drafts are bounded by K). Tunable without code changes.
NGRAM_SPEC_ORDER = int(__import__("os").environ.get("FUSION_NGRAM_SPEC_ORDER", "5"))
NGRAM_SPEC_NUM_DRAFT = int(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_NUM_DRAFT", "3")
)
# Adaptive draft-length ceiling. The suffix drafter is built with this cap
# and the controller trims proposals to a dynamic K that follows the rolling
# acceptance: predictable spans (counting, boilerplate, repeated lists)
# sustain high acceptance and win from longer drafts — more accepted tokens
# per verify forward, and the verify forward cost grows sublinearly with K
# because b1 decode is weight-bandwidth-bound. Diverse text stays at the
# base K. Verify is exact greedy rejection, so any K preserves output
# identity (lossless by construction).
NGRAM_SPEC_K_MAX = int(__import__("os").environ.get("FUSION_NGRAM_SPEC_K_MAX", "16"))
NGRAM_SPEC_ADAPTIVE_K = (
    __import__("os").environ.get("FUSION_NGRAM_SPEC_ADAPTIVE_K", "1") == "1"
)
# Rolling-window acceptance thresholds for K up/downshift. Upshift requires
# strong acceptance (drafts are reliable); downshift keeps a band between
# the break-even pause and the upshift point so K settles instead of
# oscillating.
NGRAM_SPEC_K_UPSHIFT_RATE = float(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_K_UPSHIFT_RATE", "0.8")
)
NGRAM_SPEC_K_DOWNSHIFT_RATE = float(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_K_DOWNSHIFT_RATE", "0.5")
)
# Seed the suffix drafter with the tail of each request's prompt at request
# start. Without this the predictor starts empty per request (on_new_request
# resets it) and only learns from generated output — on long-ctx workloads
# whose output echoes prompt phrasing (summarization of a document, RAG
# answers, code edits) the D1 rate stays under break-even and spec stays
# paused for the whole request. Prompt seeding is pure CPU-side indexing
# (zero GPU cost) and drafts stay lossless (exact greedy verify). 0 = off.
NGRAM_SPEC_PROMPT_SEED_TOKENS = int(
    __import__("os").environ.get("FUSION_NGRAM_SPEC_PROMPT_SEED_TOKENS", "16384")
)


class NGramSpecState:
    """Per-scheduler n-gram speculative decode state.

    Adaptive gating: the verify forward costs Vx a regular decode (V varies
    by model — GDN recurrent layers don't batch, so V is high). Spec only
    wins when per-step acceptance exceeds V/K. We measure V from real
    verify/decode timings and pause spec when acceptance falls below that
    break-even, so n-gram spec never regresses throughput on hostile
    workloads (diverse text) while still accelerating repetitive ones.
    """

    def __init__(
        self,
        predictor: NGramPredictor | None = None,
        order: int | None = None,
        num_draft: int | None = None,
        break_even: float | None = None,
    ):
        self.predictor = predictor or self._make_predictor(order, num_draft)
        self.prompt_seed_tokens = NGRAM_SPEC_PROMPT_SEED_TOKENS
        self._break_even_default = (
            break_even if break_even is not None else NGRAM_SPEC_DEFAULT_BREAK_EVEN
        )
        # Adaptive K: base K is the historical num_draft; the drafter is
        # built with the K_MAX ceiling so predict() can propose up to
        # NGRAM_SPEC_K_MAX tokens and get_drafts() trims to _current_k.
        # _k_ema tracks the ACTUAL proposals per spec step so the dynamic
        # break-even stays meaningful as K moves (the configured num_draft
        # would drift from reality after an upshift).
        self._base_k = min(NGRAM_SPEC_NUM_DRAFT, self.predictor.num_draft)
        self._current_k = self._base_k
        self._k_ema = float(self._base_k)
        self.steps = 0
        self.total_spec_steps = 0
        self.total_draft_proposed = 0
        self.total_draft_accepted = 0
        self._req_draft_proposed = 0
        self._req_draft_accepted = 0
        self._last_request_id = None
        self._recent_rates = []
        self._paused = False
        self._window = 12
        # D1 match rate (cheap, no GPU): how often the n-gram's top-1
        # prediction agrees with the model's own next token. Upper-bounds
        # K-draft acceptance, so D1 rate < break-even means spec would
        # certainly regress — gate spec on it BEFORE spending a GPU verify.
        self._d1_rates = []
        self._d1_min_samples = 6
        # EMA of GPU timings (seconds) for dynamic break-even. verify is the
        # spec verify forward; decode is the regular 1-token forward.
        self._verify_dt_ema = None
        self._decode_dt_ema = None
        self._last_K = 3
        self._alpha = 0.3
        # Probe-based resume: while paused, run one spec step every
        # _probe_interval regular steps to re-check acceptance. A probe that
        # beats break-even resumes spec; otherwise spec stays paused.
        self._probe_interval = 64
        self._probe_counter = 0
        self._probing = False
        # Verify-timing warmup: the first few verify forwards include
        # one-time Metal kernel JIT compile + cache-fill cost (observed
        # 80ms cold vs 13ms warm — 6x). If these cold samples feed the
        # verify_dt EMA, break_even spikes to its 0.9 cap, spec pauses,
        # no further verify runs, the EMA never decays, and spec stays
        # paused for the entire request. Discard the first
        # _verify_warmup_target verify timings and do not pause during
        # warmup so enough warm samples accumulate to initialize the EMA.
        self._verify_warmup_count = 0
        self._verify_warmup_target = int(
            __import__("os").environ.get("FUSION_NGRAM_SPEC_VERIFY_WARMUP", "5")
        )

    @staticmethod
    def _make_predictor(order: int | None, num_draft: int | None):
        import os

        backend = os.environ.get("FUSION_NGRAM_SPEC_PREDICTOR", "suffix")
        if num_draft is not None:
            nd = num_draft
        elif NGRAM_SPEC_ADAPTIVE_K:
            nd = NGRAM_SPEC_K_MAX
        else:
            nd = NGRAM_SPEC_NUM_DRAFT
        if backend == "suffix":
            # order maps to max_suffix_len when explicitly given (config plumbing);
            # otherwise fall back to the suffix module default.
            msl = (
                order
                if order is not None
                else int(os.environ.get("FUSION_NGRAM_SPEC_SUFFIX_MAX_LEN", "8"))
            )
            return SuffixDrafterAdapter(
                num_draft=nd,
                max_suffix_len=msl,
                min_conf=float(
                    os.environ.get("FUSION_NGRAM_SPEC_SUFFIX_MIN_CONF", "0.3")
                ),
            )
        return NGramPredictor(
            order=order if order is not None else NGRAM_SPEC_ORDER,
            num_draft=nd,
        )

    def reset(self):
        self.predictor.reset()
        self.steps = 0
        self._last_request_id = None

    def on_new_request(self, request_id: str):
        # #1074: total_spec_steps / total_draft_proposed / total_draft_accepted
        # are lifecycle (cumulative) counters matching eagle3/DSpark/dflash —
        # they feed Prometheus _total gauges and accumulate across requests.
        # Only per-request adaptive state resets here.
        # #2072: learned adaptive state (_paused, _recent_rates, _d1_rates)
        # persists across requests. Resetting it made every request re-pay
        # the rejected-draft verify cost from scratch: the drafter fires,
        # measures 0-8% acceptance against a 50% break-even, pauses, and the
        # next request starts from zero again. The probe-based resume path
        # re-checks a persisted pause every _probe_interval steps, so a
        # workload change recovers without a hard re-arm.
        if self._last_request_id != request_id:
            self.predictor.reset()
            self._last_request_id = request_id
            self.steps = 0
            self._probe_counter = 0
            self._probing = False
            self._req_draft_proposed = 0
            self._req_draft_accepted = 0

    def cleanup_request(self, request_id: str):
        # #1038 abort path: the scheduler warns when a present spec state has
        # no cleanup_request, because that means per-request state can leak.
        # N-gram state holds no KV or generator, but it does keep the adaptive
        # bookkeeping for the request that owned it; drop it so the next
        # request starts clean and the abort stops logging a false leak.
        # #2072: like on_new_request, keep the learned pause/acceptance
        # history — only the predictor index and per-request counters die.
        if self._last_request_id == request_id:
            self.predictor.reset()
            self._last_request_id = None
            self.steps = 0
            self._probe_counter = 0
            self._probing = False

    def add_token(self, token: int):
        # Reset per-step; should_speculate sets it True when allowing a probe.
        self._probing = False
        self.steps += 1
        self.predictor.add_token(token)

    def track_d1_match(self, model_token: int | None):
        """Record whether the n-gram's top-1 matches the model's last token.

        Cheap (CPU-only): one hash lookup, no GPU. ``model_token`` is the
        token the model just produced (already a Python int from
        ``resp.token`` — zero sync). Call this BEFORE ``add_token`` so
        ``predict_top1`` predicts exactly ``model_token`` from the prior
        history. The resulting D1 match rate upper-bounds K-draft
        acceptance, so D1 rate < break-even means spec would certainly
        regress — gate spec on it BEFORE spending a GPU verify.
        """
        if model_token is None:
            return
        d1 = self.predictor.predict_top1()
        # No n-gram hit -> spec wouldn't emit anyway; count as a miss so a
        # sparse table keeps spec disabled.
        matched = 1 if (d1 is not None and d1 == model_token) else 0
        self._d1_rates.append(matched)
        if len(self._d1_rates) > self._window:
            self._d1_rates.pop(0)

    def should_speculate(self) -> bool:
        if self.steps < NGRAM_SPEC_WARMUP:
            return False
        # Verify-timing warmup: force spec on (ignore D1 gate and pause
        # state) until enough warm verify samples accumulate to initialize
        # the EMA. Cold-start verify is Metal JIT (~6x warm cost) and would
        # otherwise spike break_even to 0.9, pause spec, and freeze the EMA.
        if self._verify_warmup_count < self._verify_warmup_target:
            return True
        # D1 gate: until we have enough cheap D1 samples, stay off (no GPU
        # spent probing). Once we do, require D1 rate >= break-even.
        if len(self._d1_rates) >= self._d1_min_samples:
            d1_rate = sum(self._d1_rates) / len(self._d1_rates)
            if d1_rate < self._break_even():
                return False
        if self._paused:
            if self._probe_counter <= 0:
                self._probe_counter = self._probe_interval
                self._probing = True
                return True
            self._probe_counter -= 1
            return False
        return True

    def get_drafts(self) -> list[int]:
        drafts = self.predictor.predict()
        # Adaptive K trims the drafter's proposal to the current dynamic K.
        # The drafter is built with the K_MAX ceiling; predictable spans
        # upshift _current_k so a single verify forward carries more tokens.
        if NGRAM_SPEC_ADAPTIVE_K and len(drafts) > self._current_k:
            return drafts[: self._current_k]
        return drafts

    def _break_even(self) -> float:
        # Spec wins iff (n_accepted + 1) / V > 1, because the verify forward
        # produces n_accepted matched drafts PLUS one bonus token (the first
        # mismatch or, on full-accept, the extra query). So the break-even is
        # n_accepted > V - 1, and per-step acceptance rate = (V - 1) / K.
        # K is the EMA of ACTUAL proposals per spec step (_k_ema): neither
        # the configured num_draft (stale after an adaptive-K upshift) nor
        # the oscillating _last_K (which swings 1/2/4 and makes the
        # threshold jump between 0.9-cap and 0.15 — pausing spec at 70%
        # acceptance where it wins, or running at 40% where it loses).
        K = max(1, int(round(self._k_ema)))
        if self._verify_dt_ema is None or self._decode_dt_ema is None:
            return self._break_even_default
        v = self._verify_dt_ema / max(self._decode_dt_ema, 1e-6)
        return min(0.9, max(NGRAM_SPEC_MIN_ACCEPT, (v - 1) / max(K, 1)))

    def record_result(
        self,
        n_accepted: int,
        n_total: int,
        verify_dt: float | None = None,
        decode_dt: float | None = None,
    ):
        self.total_spec_steps += 1
        self.total_draft_proposed += n_total
        self.total_draft_accepted += n_accepted
        self._req_draft_proposed += n_total
        self._req_draft_accepted += n_accepted
        self.predictor.record_accepted(n_accepted)

        if n_total > 0:
            self._last_K = n_total
            self._k_ema = (1 - self._alpha) * self._k_ema + self._alpha * n_total
        if verify_dt is not None and verify_dt > 0:
            # Discard cold-start verify timings (Metal JIT compile +
            # cache fill). The first _verify_warmup_target samples are
            # ~6x the warm cost and would poison the EMA.
            if self._verify_warmup_count < self._verify_warmup_target:
                self._verify_warmup_count += 1
            elif self._verify_dt_ema is None:
                self._verify_dt_ema = verify_dt
            else:
                self._verify_dt_ema = (
                    1 - self._alpha
                ) * self._verify_dt_ema + self._alpha * verify_dt
        if decode_dt is not None and decode_dt > 0:
            if self._decode_dt_ema is None:
                self._decode_dt_ema = decode_dt
            else:
                self._decode_dt_ema = (
                    1 - self._alpha
                ) * self._decode_dt_ema + self._alpha * decode_dt

        rate = n_accepted / n_total if n_total > 0 else 0.0

        # A probe step resumes only if its own acceptance beats break-even.
        # Probe samples are sparse by design (1 per _probe_interval) so they
        # are not folded into the rolling window — they would skew the mean.
        if self._probing:
            threshold = self._break_even()
            if rate >= threshold:
                self._paused = False
                self._recent_rates.clear()
                logger.info(
                    "ngram_spec: resuming after probe rate %.0f%% >= %.0f%%",
                    rate * 100,
                    threshold * 100,
                )
            return

        if n_total > 0:
            self._recent_rates.append(rate)
        if len(self._recent_rates) > self._window:
            self._recent_rates.pop(0)

        if len(self._recent_rates) >= self._window:
            avg_rate = sum(self._recent_rates) / len(self._recent_rates)
            threshold = self._break_even()
            if avg_rate < threshold and not self._paused:
                self._paused = True
                # A pause means this workload segment stopped rewarding
                # speculation; drop K back to base so the resume probe
                # re-measures at the conservative draft length.
                self._current_k = self._base_k
                v_ratio = (self._verify_dt_ema or 0) / max(
                    self._decode_dt_ema or 1e-6, 1e-6
                )
                logger.info(
                    "ngram_spec: pausing — avg rate %.1f%% < break-even %.1f%% "
                    "(V=%.2fx, K=%d)",
                    avg_rate * 100,
                    threshold * 100,
                    v_ratio,
                    self._last_K,
                )
            elif NGRAM_SPEC_ADAPTIVE_K and not self._paused:
                # Adaptive draft length: strong acceptance earns a longer
                # draft (more tokens per verify forward); mediocre
                # acceptance in the band between break-even and upshift
                # walks K back toward base without pausing spec outright.
                k_ceiling = self.predictor.num_draft
                if (
                    avg_rate >= NGRAM_SPEC_K_UPSHIFT_RATE
                    and self._current_k < k_ceiling
                ):
                    new_k = min(k_ceiling, self._current_k * 3)
                    logger.info(
                        "ngram_spec: K upshift %d -> %d (avg rate %.0f%%, "
                        "window %d)",
                        self._current_k,
                        new_k,
                        avg_rate * 100,
                        len(self._recent_rates),
                    )
                    self._current_k = new_k
                elif (
                    avg_rate < NGRAM_SPEC_K_DOWNSHIFT_RATE
                    and self._current_k > self._base_k
                ):
                    new_k = max(self._base_k, self._current_k // 2)
                    logger.info(
                        "ngram_spec: K downshift %d -> %d (avg rate %.0f%%, "
                        "window %d)",
                        self._current_k,
                        new_k,
                        avg_rate * 100,
                        len(self._recent_rates),
                    )
                    self._current_k = new_k

    def get_stats(self) -> dict:
        rate = (
            self.total_draft_accepted / self.total_draft_proposed
            if self.total_draft_proposed > 0
            else 0.0
        )
        stats = {
            "spec_steps": self.total_spec_steps,
            "draft_proposed": self.total_draft_proposed,
            "draft_accepted": self.total_draft_accepted,
            "acceptance_rate": rate,
            "paused": self._paused,
            "current_k": self._current_k,
        }
        stats["ngram"] = self.predictor.get_stats()
        return stats

    def pop_request_stats(self, request_id: str) -> dict:
        """Per-request draft accept totals for the request-end telemetry
        record; resets the counters (total_* fields stay cumulative).
        Returns {} when the request never speculated (no record noise)."""
        if self._last_request_id != request_id:
            return {}
        if not self._req_draft_proposed and not self._req_draft_accepted:
            return {}
        stats = {
            "spec_draft_proposed": self._req_draft_proposed,
            "spec_draft_accepted": self._req_draft_accepted,
        }
        self._req_draft_proposed = 0
        self._req_draft_accepted = 0
        return stats


_snapshot_last_log = 0.0


def _snapshot_non_trimmable(prompt_cache: list) -> list | None:
    global _snapshot_last_log
    try:
        from mlx_lm.models.cache import ArraysCache
    except Exception:
        ArraysCache = None
    snapshots = []
    for i, c in enumerate(prompt_cache):
        non_trimmable = ArraysCache is not None and isinstance(c, ArraysCache)
        if not non_trimmable and hasattr(c, "is_trimmable"):
            non_trimmable = not c.is_trimmable()
        if non_trimmable:
            snapshots.append((i, copy.deepcopy(c)))
    if snapshots:
        # High-acceptance hybrid-GDN sessions snapshot nearly every spec
        # step (~30 lines/s at DEBUG), which floods server.log onto the
        # event loop's synchronous logging path (#1505). Throttle to one
        # line per minute; the count is stable for a given model.
        now = time.monotonic()
        if now - _snapshot_last_log >= 60.0:
            _snapshot_last_log = now
            logger.debug(
                "ngram_spec: snapshotted %d non-trimmable cache(s) for rollback",
                len(snapshots),
            )
    return snapshots if snapshots else None


def _restore_non_trimmable(prompt_cache: list, snapshots: list):
    for i, snapshot in snapshots:
        prompt_cache[i] = snapshot


def _trim_trimmable(prompt_cache: list, num_tokens: int):
    """Trim each trimmable cache (KVCache) by ``num_tokens`` in place.

    Unlike ``mlx_cache.trim_prompt_cache`` this is NOT a no-op when the cache
    list contains non-trimmable layers (hybrid GDN models have ArraysCache
    layers): it trims the trimmable caches and skips the rest. Used by the
    n-gram rejection path to drop the rejected drafts (and the duplicates the
    replay wrote) from KVCache layers.
    """
    for c in prompt_cache:
        if getattr(c, "is_trimmable", None) and c.is_trimmable():
            c.trim(num_tokens)


def _rollback_spec_cache(
    prompt_cache: list,
    snapshots,
    draft_tokens: list[int],
    n_accepted: int,
    cache_tokens_processed: int,
    model,
    stream,
):
    """Roll back cache state after a rejected n-gram verify pass.

    Verify wrote all ``cache_tokens_processed`` (= K) drafts to every cache.
    On rejection only ``n_accepted`` of them should be kept.

    Hybrid models (``snapshots is not None``): non-trimmable recurrent
    caches (ArraysCache) were snapshotted before verify and are restored,
    then the accepted prefix is replayed to re-derive their state. That
    replay also appends ``n_accepted`` duplicates to the trimmable KVCache,
    so each KVCache holds K + n_accepted entries; trimming by K leaves
    exactly the n_accepted accepted drafts.

    Pure-trimmable models (``snapshots is None``): no snapshot to restore
    and no replay, so the KVCache still holds exactly the K drafts verify
    wrote. Trim only the (K - n_accepted) rejected drafts to retain the
    accepted prefix for the bonus-token regular step.
    """
    if snapshots is not None:
        _restore_non_trimmable(prompt_cache, snapshots)
        if n_accepted > 0:
            accepted_prefix = draft_tokens[:n_accepted]
            replay_input = mx.array(accepted_prefix, mx.uint32)
            with mx.stream(stream):
                replay_logits = model(replay_input[None], cache=prompt_cache)
                mx.eval(replay_logits)
        # The replay appended n_accepted duplicates on top of the K drafts
        # verify wrote, so each trimmable KVCache now holds K + n_accepted;
        # trimming by K leaves exactly the n_accepted accepted drafts.
        trim_count = cache_tokens_processed
    else:
        # Pure-trimmable model (no ArraysCache to snapshot/restore, so no
        # replay ran): the KVCache still holds exactly the K drafts verify
        # wrote. Trim only the (K - n_accepted) REJECTED drafts so the
        # accepted prefix survives for the bonus-token regular step below.
        # Trimming by K here drops the accepted drafts too, leaving the
        # next regular step to decode its bonus token against a cache
        # missing the accepted prefix -> silent corruption (r5 B-03).
        trim_count = cache_tokens_processed - n_accepted
    if trim_count > 0:
        _trim_trimmable(prompt_cache, trim_count)


def _verify_drafts(
    model,
    draft_tokens: list[int],
    prompt_cache: list,
    sampled_from_regular: int | None = None,
) -> tuple[list[int], int, int]:
    """Verify n-gram draft tokens against target model.

    Returns (verified_tokens, n_accepted, cache_tokens_processed).
    """
    K = len(draft_tokens)

    # Verify D1 against regular step's prediction
    if sampled_from_regular is not None and draft_tokens[0] != sampled_from_regular:
        return [sampled_from_regular], 0, 0

    n_accepted = 1 if sampled_from_regular is not None else 0

    if K == 1:
        return draft_tokens[:1], n_accepted, 0

    # Feed [D1, ..., DK] through model
    verify_input = mx.array(draft_tokens, mx.uint32)
    logits = model(verify_input[None], cache=prompt_cache)
    logits = logits.squeeze(0)

    sampled = mx.argmax(logits, axis=-1)
    mx.eval(sampled)
    sampled_list = sampled.tolist()

    # Compare logits[i] with D_{i+1}
    for i in range(K - 1):
        if sampled_list[i] == draft_tokens[i + 1]:
            n_accepted += 1
        else:
            break
    else:
        n_accepted = K

    # Build verified list. The bonus token is the model's prediction AFTER the
    # last accepted draft, i.e. sampled[n_accepted - 1] (sampled[i] is the pred
    # after draft_tokens[i]). Using min(n_accepted, K-1) picks the pred after
    # the first REJECTED draft on rejection paths, which corrupts the bonus.
    resample_idx = max(0, n_accepted - 1)
    verified = draft_tokens[:n_accepted]
    verified.append(sampled_list[resample_idx])

    return verified, n_accepted, K


def ngram_spec_step(
    scheduler,
    output,
    current_token: int,
    request_id: str,
) -> list[RequestOutput]:
    """Run n-gram speculative decode after a regular decode step."""
    spec_state = scheduler._ngram_spec_state
    if spec_state is None:
        return []

    request = scheduler.running.get(request_id)
    if request is None:
        return []

    if spec_state._last_request_id != request_id:
        spec_state.on_new_request(request_id)
        # Prompt seeding: index the prompt tail so k-grams the output is
        # about to echo (document phrasing, definitions, identifiers) are
        # already in the drafter at step 1 instead of after enough output
        # has accumulated. CPU-side only; capped by prompt_seed_tokens
        # (0 disables). prompt_token_ids is the tokenized prompt, already
        # available without a sync.
        seed_n = getattr(spec_state, "prompt_seed_tokens", 0)
        if seed_n:
            prompt_ids = getattr(request, "prompt_token_ids", None) or []
            if len(prompt_ids) > seed_n:
                prompt_ids = prompt_ids[-seed_n:]
            if prompt_ids:
                spec_state.predictor.add_tokens([int(t) for t in prompt_ids])

    # Free D1 gate (no GPU sync): current_token is already a Python int
    # (resp.token). predict_top1 reads history as it stood BEFORE this
    # token, so it predicts exactly current_token — the right comparison.
    # Must run BEFORE add_token advances the history.
    spec_state.track_d1_match(current_token)
    spec_state.add_token(current_token)

    if not spec_state.should_speculate():
        return []

    draft_tokens = spec_state.get_drafts()
    if not draft_tokens:
        return []

    K = len(draft_tokens)

    bg = scheduler.batch_generator
    if bg is None:
        return []

    gen = bg._generation_batch
    if gen is None:
        return []

    prompt_cache = gen.prompt_cache
    model = gen.model

    # ``gen._next_tokens`` is the regular step's freshly-sampled token (the
    # one the next _step would process). Reading it lets us validate D1
    # WITHOUT a GPU forward: if the n-gram's first draft already disagrees
    # with the model's own prediction, we skip verify entirely and just
    # emit the regular token. mx arrays expose ``.item()`` (not ``.flat``).
    # This is a GPU sync, so it ONLY runs when should_speculate already
    # approved spec (rare on hostile workloads) — never per-step.
    sampled_from_regular = None
    if gen._next_tokens is not None:
        try:
            sampled_from_regular = int(gen._next_tokens.item())
        except Exception:
            pass

    # Only the K>=2 verify path mutates the cache (it feeds all K drafts
    # through the model, appending to every cache). The K=1 path and the
    # D1-mismatch path both return WITHOUT a GPU forward and WITHOUT cache
    # mutation, so they need no snapshot. Snapshots deepcopy all ~48
    # ArraysCache recurrent states — doing that unconditionally on every
    # step is the dominant overhead at low acceptance, so gate it here.
    d1 = draft_tokens[0]
    d1_matches = (sampled_from_regular is None) or (d1 == sampled_from_regular)
    needs_snapshot = (K >= 2) and d1_matches
    non_trimmable_snapshots = (
        _snapshot_non_trimmable(prompt_cache) if needs_snapshot else None
    )

    with mx.stream(scheduler._stream):
        t0 = time.perf_counter()
        verified, n_accepted, cache_tokens_processed = _verify_drafts(
            model,
            draft_tokens,
            prompt_cache,
            sampled_from_regular=sampled_from_regular,
        )
    dt = time.perf_counter() - t0

    # Cache rollback for rejected tokens
    if cache_tokens_processed > 0 and n_accepted < K:
        _rollback_spec_cache(
            prompt_cache,
            non_trimmable_snapshots,
            draft_tokens,
            n_accepted,
            cache_tokens_processed,
            model,
            scheduler._stream,
        )

    spec_state.record_result(
        n_accepted,
        K,
        # Only real GPU verifies (K>=2, D1 match) contribute to the verify
        # EMA. K=1 / D1-mismatch paths skip the GPU (dt ~ 0) and would
        # falsely deflate V if folded in.
        verify_dt=dt if cache_tokens_processed > 0 else None,
        decode_dt=scheduler._last_decode_dt,
    )

    if spec_state.total_spec_steps % 25 == 1:
        stats = spec_state.get_stats()
        fire_rate = spec_state.total_spec_steps / max(spec_state.steps, 1)
        v_ratio = (spec_state._verify_dt_ema or 0) / max(
            spec_state._decode_dt_ema or 1e-6, 1e-6
        )
        logger.info(
            "ngram_spec: step=%d/%d fire=%.0f%% K=%d acc=%d/%d "
            "verify=%.1fms dec=%.1fms V=%.2fx rate=%.1f%% be=%.1f%%",
            spec_state.total_spec_steps,
            spec_state.steps,
            fire_rate * 100,
            K,
            n_accepted,
            K,
            dt * 1000,
            (scheduler._last_decode_dt or 0) * 1000,
            v_ratio,
            stats["acceptance_rate"] * 100,
            spec_state._break_even() * 100,
        )

    if not verified:
        return []

    # Add accepted draft tokens to n-gram predictor
    accepted_only = verified[:-1]
    for t in accepted_only:
        spec_state.predictor.add_token(t)

    # Set up next token for regular decode
    last_token = verified[-1]
    gen._next_tokens = mx.array([last_token], mx.uint32)

    if gen.tokens and len(gen.tokens) > 0:
        for t in accepted_only:
            gen.tokens[0].append(t)
        # Sync the batch generator's per-row output counter (#1792): it
        # increments only on regular decode steps, so spec-accepted
        # tokens leave it behind and the length-cap check in the
        # generator emits the difference as extra completion tokens
        # (measured 268 completion tokens against max_tokens=256).
        gen._num_tokens[0] += len(accepted_only)

    # Build RequestOutputs
    outputs = []
    step_now = time.monotonic()

    for i, token in enumerate(accepted_only):
        request.append_output_token(token)
        request.last_activity_at = step_now

        detokenizer = scheduler._get_detokenizer(request_id)
        if detokenizer is not None:
            detokenizer.add_token(token)
            new_text = detokenizer.last_segment
        else:
            new_text = scheduler.tokenizer.decode([token])

        eos_ids = (
            scheduler.tokenizer.eos_token_id
            if hasattr(scheduler.tokenizer, "eos_token_id")
            else []
        )
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        is_eos = token in eos_ids
        is_length = request.num_output_tokens >= request.max_tokens
        is_finished = is_eos or is_length

        out = RequestOutput(
            request_id=request_id,
            new_token_ids=[token],
            new_text="" if is_eos else new_text,
            completion_tokens=request.num_output_tokens,
            prompt_tokens=request.num_prompt_tokens,
            cached_tokens=request.cached_tokens,
            cached_prefix_tokens=getattr(request, "cached_prefix_tokens", 0),
            prefix_id=getattr(request, "prefix_id", None),
            finished=is_finished,
            finish_reason="stop" if is_eos else ("length" if is_length else None),
        )

        if is_finished:
            from ..request import RequestStatus

            request.set_finished(
                RequestStatus.FINISHED_STOPPED
                if is_eos
                else RequestStatus.FINISHED_LENGTH_CAPPED
            )
            out.output_token_ids = list(request.output_token_ids)
            # Non-streaming responses read ``output_text`` off the final
            # RequestOutput (``engine_core.generate`` returns the last
            # output). The regular finalize path in ``sched_response``
            # that normally sets ``output_text`` is bypassed when the
            # spec path finishes the request, so mirror it here — decode
            # the full token list, leaving special-token scrubbing to
            # the engine layer (``clean_special_tokens``). Without this
            # the non-streaming ``content`` comes back empty while
            # streaming (which uses ``new_text``) stays correct.
            out.output_text = scheduler.tokenizer.decode(request.output_token_ids)
            request.output_text = out.output_text

        outputs.append(out)
        if is_finished:
            break

    return outputs
