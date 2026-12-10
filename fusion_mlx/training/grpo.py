import logging
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

logger = logging.getLogger(__name__)

# macOS kills long Metal command buffers with kIOGPUCommandBufferCallback
# ErrorImpactingInteractivity when WindowServer competes for the GPU (active
# desktop session). Re-running ``mx.eval`` on the same graph is NOT a retry:
# MLX marks arrays evaluated (and detaches their graph) as soon as they are
# encoded into a command buffer, and the buffer error only surfaces at the
# next synchronize. A second eval therefore returns immediately with whatever
# the killed buffer left behind. Worse, ``optimizer.update`` has already
# swapped the model's trainable parameters and the optimizer state for the
# new (now poisoned) arrays, so the previous values are gone. The only safe
# retry is: snapshot trainable params + optimizer state before the step,
# restore them after a kill, and recompute loss/grad/update from scratch.
_METAL_INTERACTIVITY_ERR = "ImpactingInteractivity"


def _is_metal_interactivity_kill(exc):
    return isinstance(exc, RuntimeError) and _METAL_INTERACTIVITY_ERR in str(exc)


def _eval_train_step(*arrays):
    # The optimizer-step eval; the one Metal sync point a kill surfaces at.
    mx.eval(*arrays)


@dataclass
class GRPOConfig:
    group_size: int = 4
    iters: int = 50
    batch_size: int = 2
    learning_rate: float = 1e-5
    lora_layers: int = 16
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    max_completion_len: int = 64
    clip_ratio: float = 0.2
    reward_endpoint: str = ""
    temperature: float = 1.0
    seed: int = 0
    # #1565: admission-gate budget forwarded to the training memory
    # preflight; 0 = auto (60%-of-physical default). Same semantics as
    # FineTuneConfig.memory_limit_gb.
    memory_limit_gb: float = 0.0
    # #1564: resume pointer to a staged adapter dir (adapters.safetensors
    # or the latest NNNNNNN_adapters.safetensors numbered checkpoint).
    # Weights load into the freshly built LoRA layers before the loop.
    init_adapter_path: str = ""
    # #1564: save a numbered policy checkpoint every N steps (0 = only the
    # final adapters.safetensors, the pre-#1564 behavior).
    save_every: int = 0
    reward_timeout: float = 30.0
    # #1768: policy objective. "grpo" keeps the PPO-clipped sequence-level
    # loss (bit-identical to the pre-#1768 behavior); "cispo" uses the
    # MiniMax-M1 importance-sampling reweighted objective (arXiv 2506.10985):
    # token-level, IS weight clamped from above and treated as a constant so
    # clipped-away ratios cannot starve the gradient on long rollouts.
    objective: str = "grpo"
    # CISPO epsilon: IS weight is clamped to max=1+cispo_epsilon (paper
    # default 1.0 -> clip at 2.0).
    cispo_epsilon: float = 1.0
    # #1821: sample from the assistant distribution. When True (default),
    # prompts are encoded via the tokenizer's chat template with
    # add_generation_prompt; raw-continuation sampling made instruct models
    # fall into repetition sinks and thinking blocks. Tokenizers without a
    # chat template fall back to raw encode with a warning.
    use_chat_template: bool = True
    # #1821: repetition penalty forwarded to the rollout sampler. 1.0
    # restores the pre-#1821 behavior; the default 1.1 suppresses the
    # degenerate "proper escaping, proper escaping, ..." loops that collapsed
    # usable reward density to ~10-15% on live GRPO rounds.
    repetition_penalty: float = 1.1
    # #1877: host free-memory floor enforced DURING rollout generation (the
    # enforcer only reacts between iterations; a runaway rollout drove the
    # host to 0% free mid-iteration). 0 = auto (follow
    # FUSION_MLX_TRAIN_GENERATION_FREE_FLOOR_GB, else max(4GB, 5% of
    # physical)). Explicit 0 here still follows the env/auto default — set
    # the env knob to 0 to opt out globally.
    generation_free_floor_gb: float = 0.0

    def __post_init__(self):
        # Fail visibly on unknown objectives (route handlers construct this
        # config from arbitrary JSON bodies).
        if self.objective not in ("grpo", "cispo"):
            raise ValueError(
                f"GRPOConfig.objective must be 'grpo' or 'cispo', got {self.objective!r}"
            )
        if self.cispo_epsilon <= 0:
            raise ValueError(
                f"GRPOConfig.cispo_epsilon must be > 0, got {self.cispo_epsilon}"
            )

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class GRPOStepResult:
    loss: float
    mean_reward: float
    mean_ratio: float
    n_samples: int


def _model_forward_logits(model, input_ids):
    # Forward returning (1, L, V) logits, handling both array and
    # (logits, cache) returns from mlx_lm models.
    out = model(input_ids[None, :])
    return out[0] if isinstance(out, tuple) else out


def _seq_logprob_differentiable(model, prompt_ids, completion_ids):
    # Differentiable per-token log p(completion | prompt) under the model.
    # Returns (per_token_logprobs array [n_comp], sum scalar).
    full = mx.concatenate([prompt_ids, completion_ids])
    logits = _model_forward_logits(model, full)
    n_prompt = int(prompt_ids.shape[0])
    n_comp = int(completion_ids.shape[0])
    start = n_prompt - 1
    predictor = logits[0, start : start + n_comp, :].astype(mx.float32)
    log_probs = nn.log_softmax(predictor)
    targets = completion_ids[..., None]
    per_token = mx.take_along_axis(log_probs, targets, axis=-1)[..., 0]
    return per_token, mx.sum(per_token)


class GRPOTrainer:
    # Group Relative Policy Optimization with LoRA. Samples G completions per
    # prompt, scores rewards via an HTTP callback, computes group-normalized
    # advantages, and runs PPO-clipped policy-gradient updates against LoRA
    # params. Reference logprobs use a load-on-demand base model (evict after).

    def __init__(self, model, tokenizer, model_path, config, job_id: str = ""):
        self.model = model
        self.tokenizer = tokenizer
        self.model_path = model_path
        self.config = config
        # #1877: job id for the in-iteration memory/abort probe (empty when
        # the trainer is driven outside a service, e.g. tests/scripts).
        self.job_id = job_id
        self.optimizer = optim.AdamW(learning_rate=config.learning_rate)
        self._reward_history = []

    def _encode_prompt(self, prompt_text):
        # #1821: encode through the chat template (assistant distribution)
        # with a raw-encode fallback for template-less tokenizers. Returns
        # a list of token ids either way.
        if not self.config.use_chat_template:
            return self.tokenizer.encode(prompt_text)
        try:
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                add_generation_prompt=True,
                tokenize=True,
            )
            return list(ids)
        except Exception as e:
            logger.warning(
                "GRPO: chat template unavailable (%s), falling back to raw encode", e
            )
            return self.tokenizer.encode(prompt_text)

    def _sample_completions(self, prompt_ids, group_size):
        # Temperature sampling via mlx_lm.generate_step. temperature<=0 = greedy.
        # #1821: repetition-penalty logit processors gate the degenerate
        # repetition loops the raw-continuation sampler produced.
        from mlx_lm.generate import generate_step

        from .abort import GENERATION_PROBE_EVERY_TOKENS, check_generation_memory

        completions = []
        prompt_arr = (
            mx.array(prompt_ids) if not isinstance(prompt_ids, mx.array) else prompt_ids
        )
        sampler = None
        logits_processors = []
        if self.config.temperature > 0:
            from mlx_lm.sample_utils import make_sampler

            sampler = make_sampler(self.config.temperature, 0.0)
        if self.config.repetition_penalty != 1.0:
            from mlx_lm.sample_utils import make_logits_processors

            logits_processors = make_logits_processors(
                repetition_penalty=self.config.repetition_penalty
            )
        for g in range(group_size):
            tokens = []
            for token_id, _ in generate_step(
                prompt_arr,
                self.model,
                max_tokens=self.config.max_completion_len,
                sampler=sampler,
                logits_processors=logits_processors,
            ):
                tid = int(token_id)
                tokens.append(tid)
                if tid == self.tokenizer.eos_token_id:
                    break
                # #1877: in-iteration memory probe — the enforcer only sees
                # pressure between iterations; a long rollout (group_size x
                # max_completion_len tokens) can starve the host unseen.
                if len(tokens) % GENERATION_PROBE_EVERY_TOKENS == 0:
                    check_generation_memory(
                        self.job_id, self.config.generation_free_floor_gb
                    )
            completions.append(tokens)
        return completions

    def _compute_rewards(self, prompt_text, completion_texts):
        # HTTP POST to reward_endpoint: {prompt, completions} -> {rewards}.
        # Falls back to length-based reward when no endpoint configured.
        if not self.config.reward_endpoint:
            logger.warning(
                "GRPO: no reward_endpoint, using length-based sandbox reward"
            )
            return [float(len(c)) for c in completion_texts]

        import json
        import urllib.error
        import urllib.request

        payload = json.dumps(
            {"prompt": prompt_text, "completions": completion_texts}
        ).encode()
        req = urllib.request.Request(
            self.config.reward_endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.config.reward_timeout
            ) as resp:
                data = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            # #1742: a rejected scoring call (e.g. 400 from the reward/score
            # endpoint) must not kill the whole GRPO job with a bare 500.
            # Degrade loudly: zero rewards for this batch, job stays
            # observable via the warning + the reward history.
            body = e.read().decode(errors="replace")[:500]
            logger.warning(
                "GRPO: reward_endpoint HTTP %s, degrading batch to zero rewards: %s",
                e.code,
                body,
            )
            return [0.0] * len(completion_texts)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            logger.warning(
                "GRPO: reward_endpoint unreachable (%s), degrading batch to "
                "zero rewards",
                e,
            )
            return [0.0] * len(completion_texts)
        rewards = data.get("rewards", [])
        if len(rewards) != len(completion_texts):
            raise ValueError(
                f"reward_endpoint returned {len(rewards)} rewards for "
                f"{len(completion_texts)} completions"
            )
        return [float(r) for r in rewards]

    @staticmethod
    def _advantages(rewards):
        n = len(rewards)
        if n == 0:
            return []
        mean = sum(rewards) / n
        var = sum((r - mean) ** 2 for r in rewards) / n
        std = var**0.5
        eps = 1e-8
        if std < eps:
            return [0.0 for _ in rewards]
        return [(r - mean) / (std + eps) for r in rewards]

    def _ref_logprob_detail(self, prompt_ids, completion_ids):
        # Load base model (no adapter), score, evict. Standalone load-and-evict.
        # Returns (sum_logprob, per_token_logprobs list). #1768: CISPO needs
        # per-token reference logprobs for the token-level IS weight.
        import gc

        import mlx_lm.utils as mlx_utils

        model, _ = mlx_utils.load(self.model_path, adapter_path=None)
        try:
            from fusion_mlx.training.logprob import compute_logprob

            total, _, per_token = compute_logprob(model, prompt_ids, completion_ids)
            return total, per_token
        finally:
            del model
            gc.collect()
            mx.clear_cache()

    def _ref_logprob(self, prompt_ids, completion_ids):
        # Sequence-sum form kept for the PPO path and back-compat.
        total, _ = self._ref_logprob_detail(prompt_ids, completion_ids)
        return total

    def _cispo_loss(self, model, batch):
        # #1768: CISPO objective (MiniMax-M1, arXiv 2506.10985). Token-level:
        #   w_t = stop_gradient(clip(ratio_t, max=1 + cispo_epsilon))
        #   obj = mean_t(w_t * advantage * policy_logprob_t); loss = -obj
        # The IS weight is a constant multiplier on the policy logprob, so
        # the gradient never starves when a ratio clips away (the failure
        # mode that motivates CISPO on long rollouts). ratio_t uses the
        # per-token reference logprobs stored at sampling time
        # ("ref_logprobs"); advantage and ref logprobs are constants.
        losses = []
        ratios = []
        for sample in batch:
            completion_ids = sample["completion_ids"]
            if not completion_ids:
                continue
            prompt_ids = mx.array(sample["prompt_ids"])
            completion_arr = mx.array(completion_ids)
            per_token, _ = _seq_logprob_differentiable(
                model, prompt_ids, completion_arr
            )
            ref_lps = mx.array(sample["ref_logprobs"])
            advantage = mx.array(sample["advantage"])
            ratio = mx.exp(per_token - ref_lps)
            w = mx.stop_gradient(mx.clip(ratio, None, 1 + self.config.cispo_epsilon))
            obj = w * advantage * per_token
            losses.append(-mx.mean(obj))
            ratios.append(mx.mean(ratio))
        if not losses:
            # All-empty batch: zero loss, zero ratio (no NaNs into the optimizer).
            return mx.array(0.0), mx.array(0.0)
        loss = mx.mean(mx.stack(losses))
        mean_ratio = mx.mean(mx.stack(ratios))
        return loss, mean_ratio

    def _grpo_loss(self, model, batch):
        # batch: list of dicts {prompt_ids, completion_ids, ref_logprob, advantage}.
        # Returns (loss, mean_ratio). Gradients flow through policy logprob only;
        # ref_logprob and advantage are constants.
        losses = []
        ratios = []
        for sample in batch:
            prompt_ids = mx.array(sample["prompt_ids"])
            completion_ids = mx.array(sample["completion_ids"])
            _, policy_lp_sum = _seq_logprob_differentiable(
                model, prompt_ids, completion_ids
            )
            ref_lp = mx.array(sample["ref_logprob"])
            advantage = mx.array(sample["advantage"])
            ratio = mx.exp(policy_lp_sum - ref_lp)
            clipped = mx.clip(
                ratio,
                1 - self.config.clip_ratio,
                1 + self.config.clip_ratio,
            )
            obj = mx.minimum(ratio * advantage, clipped * advantage)
            losses.append(-obj)
            ratios.append(ratio)
        loss = mx.mean(mx.stack(losses))
        mean_ratio = mx.mean(mx.stack(ratios))
        return loss, mean_ratio

    def _snapshot_train_state(self):
        # MLX arrays are immutable, so holding references to the current
        # (evaluated) arrays is a full snapshot; tree_map only copies the
        # containers, which optimizer.update mutates in place.
        params = tree_map(lambda x: x, self.model.trainable_parameters())
        state = tree_map(lambda x: x, self.optimizer.state)
        # Materialize first: on the very first step the LoRA init and the
        # optimizer scalars may still be lazy and would otherwise be
        # evaluated (and poisoned) inside the step that gets killed.
        mx.eval(params, state)
        return params, state

    def _restore_train_state(self, snapshot):
        params, state = snapshot
        self.model.update(params)
        self.optimizer.state = tree_map(lambda x: x, state)

    def _step_with_metal_retry(self, step_fn, attempts=3, backoff=5.0):
        # Whole-step retry on a Metal ImpactingInteractivity kill: restore the
        # pre-step params/optimizer state, then recompute loss, grads and the
        # update. On final failure the pre-step state is restored before the
        # error propagates, so a saved adapter is never the poisoned one.
        snapshot = self._snapshot_train_state()
        for i in range(attempts):
            try:
                return step_fn()
            except RuntimeError as e:
                if not _is_metal_interactivity_kill(e):
                    raise
                self._restore_train_state(snapshot)
                mx.clear_cache()
                if i == attempts - 1:
                    raise
                wait = backoff * (i + 1)
                logger.warning(
                    "Metal command buffer killed (ImpactingInteractivity) — "
                    "GPU contended by WindowServer; restored pre-step "
                    "params/optimizer state, recomputing step %d/%d in %.0fs",
                    i + 1,
                    attempts - 1,
                    wait,
                )
                time.sleep(wait)

    def train_step(self, prompts_batch):
        # One GRPO step over a batch of prompts. Samples completions, queries
        # rewards, computes advantages + reference logprobs, then takes one
        # optimizer step on the configured policy loss (#1768: PPO-clipped
        # "grpo" or token-level "cispo").
        cfg = self.config
        is_cispo = cfg.objective == "cispo"
        loss_fn = self._cispo_loss if is_cispo else self._grpo_loss
        loss_value_and_grad = nn.value_and_grad(self.model, loss_fn)

        all_samples = []
        all_rewards = []
        for prompt_text in prompts_batch:
            prompt_ids = self._encode_prompt(prompt_text)
            completions = self._sample_completions(prompt_ids, cfg.group_size)
            completion_texts = [self.tokenizer.decode(c) for c in completions]
            rewards = self._compute_rewards(prompt_text, completion_texts)
            advantages = self._advantages(rewards)
            all_rewards.extend(rewards)

            for comp_ids, adv in zip(completions, advantages):
                ref_lp, ref_per_token = self._ref_logprob_detail(prompt_ids, comp_ids)
                sample = {
                    "prompt_ids": prompt_ids,
                    "completion_ids": comp_ids,
                    "ref_logprob": ref_lp,
                    "advantage": adv,
                }
                if is_cispo:
                    sample["ref_logprobs"] = list(ref_per_token)
                all_samples.append(sample)

        # #1949: probes inside the step. The #1877 rollout probes stop once
        # sampling ends, but ref-logprob scoring, gradient graph construction
        # and the optimizer eval allocate the bulk of the step's working set
        # unprobed — a pending cooperative-abort request sat unread until the
        # next iteration boundary, after the enforcer had already fatal-exited
        # the engine. Each probe also flushes a pending abort request.
        from .abort import check_generation_memory

        def _optimizer_step():
            check_generation_memory(self.job_id, cfg.generation_free_floor_gb)
            (loss, mean_ratio), grad = loss_value_and_grad(self.model, all_samples)
            self.optimizer.update(self.model, grad)
            check_generation_memory(self.job_id, cfg.generation_free_floor_gb)
            _eval_train_step(
                self.model.parameters(), self.optimizer.state, loss, mean_ratio
            )
            return loss, mean_ratio

        loss, mean_ratio = self._step_with_metal_retry(_optimizer_step)

        mean_reward = sum(all_rewards) / max(len(all_rewards), 1)
        self._reward_history.append(mean_reward)
        result = GRPOStepResult(
            loss=float(loss),
            mean_reward=float(mean_reward),
            mean_ratio=float(mean_ratio),
            n_samples=len(all_samples),
        )
        logger.info(
            "GRPO step: loss=%.6f mean_ratio=%.4f mean_reward=%.4f n_samples=%d",
            result.loss,
            result.mean_ratio,
            result.mean_reward,
            result.n_samples,
        )
        return result

    def save_adapter(self, adapter_path):
        from mlx.utils import tree_flatten

        weights = dict(tree_flatten(self.model.trainable_parameters()))
        mx.save_safetensors(adapter_path, weights)
        logger.info("GRPO: saved adapter to %s", adapter_path)
