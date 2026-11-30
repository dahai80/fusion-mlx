# SPDX-License-Identifier: Apache-2.0
# Per-sample loss weighting for SFT (#1787, fusion-trainer #145 on-policy
# distillation): train.jsonl rows may carry a float field (e.g. "weight")
# that scales that row's token losses — teacher-endorsement weighted CE.
#
# mlx_lm's train() takes a single (loss, iterate_batches) pair shared by the
# train loop AND evaluate(), with batches carrying only padded token ids —
# no row identity. So the weighted iterator records the dataset-row indices
# behind each yielded batch in a ContextVar, and the weighted loss closure
# reads them back. Datasets without an entry in the weight map (e.g. the
# validation set) train/eval unweighted, matching default_loss exactly.

import logging
from contextvars import ContextVar

logger = logging.getLogger(__name__)

_batch_rows: ContextVar = ContextVar("sample_weight_batch_rows", default=None)


def read_sample_weights(data_path, key: str) -> list[float]:
    # Read the per-row weights from <data_path>/train.jsonl, aligned with
    # mlx_lm's load_local_dataset row order (one dataset row per JSONL line).
    import json
    from pathlib import Path

    train_file = Path(data_path) / "train.jsonl"
    weights = []
    with open(train_file) as fid:
        for line_no, line in enumerate(fid, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if key not in row:
                raise ValueError(
                    f"sample_weight_key={key!r} missing on train.jsonl "
                    f"line {line_no} (sample_weight_key requires the "
                    f"field on every row)"
                )
            value = row[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(
                    f"sample_weight_key={key!r} on train.jsonl line "
                    f"{line_no} is not a number: {value!r}"
                )
            if value < 0:
                raise ValueError(
                    f"sample_weight_key={key!r} on train.jsonl line "
                    f"{line_no} is negative: {value!r}"
                )
            weights.append(float(value))
    if not weights:
        raise ValueError(f"No rows with weights found in {train_file}")
    logger.info(
        "Loaded %d sample weights (key=%s): min=%.4f max=%.4f mean=%.4f",
        len(weights),
        key,
        min(weights),
        max(weights),
        sum(weights) / len(weights),
    )
    return weights


def make_iterate_batches_with_indices():
    # Mirror of mlx_lm.tuner.trainer.iterate_batches that additionally
    # records (dataset object id, row indices) per yielded batch. Kept in
    # lockstep with the mlx-lm 0.32.x implementation (sort by length,
    # per-epoch permutation, pad_to=32 truncation) so weighted and
    # unweighted runs see identical batches.
    import numpy as np
    from mlx_lm.tuner.datasets import CacheDataset

    def iterate_batches(
        dataset,
        batch_size,
        max_seq_length,
        loop=False,
        seed=None,
        comm_group=None,
    ):
        import mlx.core as mx
        from mlx_lm.cli_ui import rprint

        len_fn = lambda idx: (
            dataset.itemlen(idx)
            if isinstance(dataset, CacheDataset)
            else len(dataset[idx][0])
        )
        idx = sorted(range(len(dataset)), key=len_fn)
        if len(dataset) < batch_size:
            raise ValueError(
                f"Dataset must have at least batch_size={batch_size}"
                f" examples but only has {len(dataset)}."
            )

        if comm_group is not None:
            offset = comm_group.rank()
            step = comm_group.size()
        else:
            offset = 0
            step = 1
        if batch_size % step != 0:
            raise ValueError(
                "The batch size must be divisible by the number of workers"
            )

        batch_idx = [
            idx[i + offset : i + offset + batch_size : step]
            for i in range(0, len(idx) - batch_size + 1, batch_size)
        ]
        if seed is not None:
            np.random.seed(seed)
        dataset_key = id(dataset)
        while True:
            indices = np.random.permutation(len(batch_idx))
            for i in indices:
                rows = batch_idx[i]
                batch = [dataset[j] for j in rows]
                if len(batch[0]) == 2:
                    batch, offsets = zip(*batch)
                else:
                    offsets = [0] * len(batch)
                lengths = [len(x) for x in batch]
                if max(lengths) > max_seq_length:
                    rprint(
                        f"[WARNING] Some sequences are longer than {max_seq_length} "
                        "tokens. The longest sentence "
                        f"{max(lengths)} will be truncated to {max_seq_length}. "
                        "Consider pre-splitting your data to save memory."
                    )

                pad_to = 32
                max_length_in_batch = 1 + pad_to * (
                    (max(lengths) + pad_to - 1) // pad_to
                )
                max_length_in_batch = min(max_length_in_batch, max_seq_length)

                batch_arr = np.zeros(
                    (batch_size // step, max_length_in_batch), np.int32
                )
                for j in range(batch_size // step):
                    truncated_length = min(lengths[j], max_seq_length)
                    batch_arr[j, :truncated_length] = batch[j][:truncated_length]
                    lengths[j] = truncated_length
                token_batch = mx.array(batch_arr)
                token_batch = (token_batch, mx.array(list(zip(offsets, lengths))))
                yield token_batch, (dataset_key, list(rows))
            if not loop:
                break

    return iterate_batches


def make_weighted_loss(weights_by_dataset: dict):
    # Weighted CE: each row's token losses scaled by its sample weight,
    # normalized by the sum of weighted mask positions (weighted mean CE).
    # Datasets absent from weights_by_dataset (validation set) fall back
    # to default_loss semantics (unweighted).
    import mlx.core as mx
    import mlx.nn as nn

    def loss(model, batch, lengths):
        meta = _batch_rows.get()
        weights = None
        if meta is not None:
            dataset_key, rows = meta
            weights = weights_by_dataset.get(dataset_key)
        if weights is None:
            from mlx_lm.tuner.trainer import default_loss

            return default_loss(model, batch, lengths)

        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        logits = model(inputs)
        steps = mx.arange(1, targets.shape[1] + 1)
        mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
        w = mx.array([weights[j] for j in rows], dtype=mx.float32)
        wmat = w[:, None] * mask.astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, targets) * wmat
        ntoks = mask.sum()
        denom = wmat.sum()
        ce = ce.astype(mx.float32).sum() / denom
        return ce, ntoks

    return loss


def wire_index_capture(iterate_batches):
    # Adapter: mlx_lm's train()/evaluate() zip against the iterator and
    # hand `loss(model, *batch)`; our iterator yields (token_batch, meta).
    # Wrap the pair into the (batch, lengths) shapes both sides expect.
    def captured(dataset, batch_size, max_seq_length, **kwargs):
        for token_batch, meta in iterate_batches(
            dataset, batch_size, max_seq_length, **kwargs
        ):
            _batch_rows.set(meta)
            yield token_batch

    return captured


def make_loss_and_iterator(weights_by_dataset: dict):
    # Public entry: returns (loss, iterate_batches) for train_kwargs.
    inner = make_iterate_batches_with_indices()
    return make_weighted_loss(weights_by_dataset), wire_index_capture(inner)
