# SPDX-License-Identifier: Apache-2.0
"""Shard manager + activation (de)serialization for pipeline parallelism (#621).

A ``ShardManager`` keeps loaded mlx_lm models in memory keyed by model_id and
hands out shard ids. Each shard runs a contiguous slice of the transformer
layers forward over hidden states handed from the previous shard. The first
shard embeds token ids; subsequent shards receive hidden states.

Serialization: ``mx.save`` writes the single array in numpy ``.npy`` format
to a temp path, base64-encode the bytes for HTTP transport, decode + ``mx.load``
on the other side. This preserves every mlx dtype bit-exactly (bfloat16
included — numpy cannot host bf16, so a np.array detour would lose it).
"""

from __future__ import annotations

import base64
import glob
import json
import logging
import os
import tempfile
import threading
import uuid
from pathlib import Path

import mlx.core as mx

logger = logging.getLogger(__name__)

_NPY_SUFFIX = ".npy"

# Defense-in-depth ceilings on decoded payloads (the body-size middleware
# caps the raw HTTP body; these cap the decoded tensor/weights bytes so a
# path-traversal / oversized-payload caller can't exhaust disk/memory).
# Overridable via env. Activations: a 1x8192x8192 bf16 tensor ≈ 128 MiB;
# weights: a small LoRA is well under 1 GiB.
_MAX_ACTIVATION_BYTES = int(
    os.environ.get("FUSION_DIST_MAX_ACTIVATION_BYTES", 0) or 0
) or (256 * 1024 * 1024)
_MAX_WEIGHTS_BYTES = int(os.environ.get("FUSION_DIST_MAX_WEIGHTS_BYTES", 0) or 0) or (
    1024 * 1024 * 1024
)
_MAX_INPUT_IDS = int(os.environ.get("FUSION_DIST_MAX_INPUT_IDS", 0) or 0) or 8192


def _safetensors_keys(path: str) -> list[str]:
    # Read a safetensors file header without loading tensors: 8-byte LE
    # header length, then a JSON header keyed by tensor name.
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        hdr = json.loads(fh.read(n))
    return [k for k in hdr if k != "__metadata__"]


class _FilteredMxProxy:
    # Stands in for `mlx.core` inside mlx_lm.utils while a partial shard load
    # runs: mx.load(file) returns only the shard-relevant keys of that file,
    # and files with no relevant keys are not read at all. Everything else
    # delegates to the real module. Only mlx_lm.utils sees the proxy, and
    # only for the duration of one load_model call (init-time, single-thread).
    def __init__(self, real, allowed_keys: set[str]):
        self._real = real
        self._allowed = allowed_keys

    def load(self, path):
        try:
            keys = _safetensors_keys(path)
        except Exception:
            keys = None
        if keys is not None and not any(k in self._allowed for k in keys):
            return {}
        full = self._real.load(path)
        filtered = {k: v for k, v in full.items() if k in self._allowed}
        if len(filtered) != len(full):
            logger.debug(
                "distributed: partial load dropped %d tensors from %s",
                len(full) - len(filtered),
                path,
            )
        return filtered

    def __getattr__(self, name):
        return getattr(self._real, name)


class _ReleasedLayer:
    # Placeholder swapped in for off-shard layers after a partial load so the
    # discarded module subtree can be garbage-collected before any mx.eval
    # materializes its (lazy) zero-init parameters. Never called: the shard
    # forward loop only touches [start, end).
    def __call__(self, x, mask=None, cache=None):
        raise ShardError("off-shard layer invoked — pipeline step out of range")


def _load_model_partial(path: str, start: int, end: int):
    # #621: build the model with only layers [start, end) resident. mlx_lm
    # loads weights per safetensors file; we intercept mx.load so off-shard
    # files are skipped entirely and intersecting files keep only the
    # shard's tensors (+ all small non-layer tensors: embeddings, norm,
    # lm_head — loaded on every shard; they are MB-scale vs GB-scale layers
    # and keep the loader checkpoint-agnostic). The model is constructed
    # lazy, off-shard layer modules are released BEFORE any eval, so their
    # zero-init parameters never materialize. Peaked RAM ≈ intersecting
    # files + the slice, not the full checkpoint.
    import glob

    import mlx_lm.utils as mlx_utils

    path_obj = Path(path)
    weight_files = sorted(glob.glob(str(path_obj / "model*.safetensors")))
    if not weight_files:
        raise ShardError(f"no safetensors files under {path}")

    def _layer_idx(key: str):
        # keys look like "model.layers.12.self_attn.q_proj.weight"
        parts = key.split(".")
        try:
            li = parts.index("layers")
            return int(parts[li + 1])
        except (ValueError, IndexError):
            return None

    needed: set[str] = set()
    in_slice = 0
    for wf in weight_files:
        for key in _safetensors_keys(wf):
            idx = _layer_idx(key)
            if idx is None:
                needed.add(key)  # embeddings / norm / lm_head / misc buffers
            elif start <= idx < end:
                needed.add(key)
                in_slice += 1
    if in_slice == 0:
        raise ShardError(
            f"no tensors found for layers [{start},{end}) in {path} — "
            "layer index mapping mismatch"
        )

    proxy = _FilteredMxProxy(mx, needed)
    orig_mx = mlx_utils.mx
    mlx_utils.mx = proxy
    try:
        model, _config = mlx_utils.load_model(path_obj, lazy=True, strict=False)
    finally:
        mlx_utils.mx = orig_mx

    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if layers is None:
        raise ShardError("model has no .model.layers — not a layer-slicable LM")
    for i in range(len(layers)):
        if not (start <= i < end):
            layers[i] = _ReleasedLayer()
    logger.info(
        "distributed: partial shard load %s layers=[%d,%d) — %d tensors "
        "(%d in slice), model lazy; off-shard layers released",
        path,
        start,
        end,
        len(needed),
        in_slice,
    )
    return model


class ShardError(Exception):
    """Shard lifecycle / forward error surfaced as HTTP 4xx/5xx."""


def _settings_model_dirs() -> list[str]:
    # #1838: model.model_dirs from ~/.fusion-mlx/settings.json — restart-stable
    # resolution source (an exported FUSION_MLX_MODEL_DIR dies with the
    # process, e.g. after crash auto-recovery). Mirrors
    # config._model_dirs_from_settings; lazy import to avoid an import cycle.
    try:
        from ..config import _model_dirs_from_settings

        return [
            os.path.realpath(os.path.expanduser(d))
            for d in _model_dirs_from_settings(str(Path.home() / ".fusion-mlx"))
        ]
    except Exception as exc:
        logger.debug("distributed: settings model_dirs unavailable: %s", exc)
        return []


def _model_lookup_dirs() -> list[str]:
    # Bare-name lookup order: env model dir, settings model_dirs, then the
    # default ~/.fusion-mlx/models (deduped, realpath'd).
    home = os.path.realpath(os.path.expanduser("~"))
    ordered: list[str] = []
    env_dir = os.environ.get("FUSION_MLX_MODEL_DIR", "").strip()
    if env_dir:
        ordered.append(os.path.realpath(os.path.expanduser(env_dir)))
    ordered.extend(_settings_model_dirs())
    ordered.append(os.path.join(home, ".fusion-mlx", "models"))
    seen: set[str] = set()
    out: list[str] = []
    for d in ordered:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _hf_cache_snapshots(root: str, hf_id: str) -> list[str]:
    # HF-hub cache layout: <root>/models--<org>--<name>/snapshots/<hash>/.
    org, _, name = hf_id.partition("/")
    pattern = os.path.join(root, f"models--{org}--{name}", "snapshots", "*")
    return [p for p in glob.glob(pattern) if os.path.isdir(p)]


def _local_candidate(mid: str, roots: list[str]) -> str | None:
    # Resolve one candidate id against the lookup dirs, accepting either a
    # plain subdirectory or an HF-cache snapshot dir; result must stay under
    # an allowed root (same confinement as the rest of the server).
    for d in _model_lookup_dirs():
        for candidate in (os.path.join(d, mid),) + tuple(
            _hf_cache_snapshots(d, mid) if "/" in mid else ()
        ):
            if os.path.exists(candidate):
                resolved = os.path.realpath(candidate)
                if any(Path(resolved).is_relative_to(Path(r)) for r in roots):
                    return resolved
    return None


def _allowed_model_roots() -> list[str]:
    # Mirrors fusion_mlx.model_aliases._allowed_model_dirs so distributed
    # load_shard uses the same confinement as the rest of the server.
    # #1838: settings-configured model_dirs are allowed roots too.
    home = os.path.realpath(os.path.expanduser("~"))
    roots = [
        os.path.join(home, ".fusion-mlx", "models"),
        os.path.join(home, ".cache", "huggingface"),
    ]
    roots.extend(_settings_model_dirs())
    env_dir = os.environ.get("FUSION_MLX_MODEL_DIR", "").strip()
    if env_dir:
        roots.append(os.path.realpath(os.path.expanduser(env_dir)))
    cwd = os.path.realpath(os.getcwd())
    if cwd != "/":
        roots.append(cwd)
    return roots


def _resolve_model_path(model_id: str) -> str:
    """Resolve a model_id to a filesystem path confined to an allowed root.

    Resolution order (#1838): FUSION_MLX_MODEL_DIR, settings model_dirs
    (restart-stable), default ~/.fusion-mlx/models — each accepting a plain
    subdirectory or an HF-cache snapshot dir. A bare alias name is first
    mapped through the server-wide alias registry. Absolute or relative
    paths are realpath'd and rejected unless they sit under one of the
    allowed roots — blocks path traversal (``..``) and arbitrary-file
    loads. Returns the confined path (str)."""
    if not model_id or not model_id.strip():
        raise ShardError("model_id is empty")
    mid = model_id.strip()
    roots = _allowed_model_roots()
    if not os.path.isabs(mid) and "/" not in mid:
        # Bare alias name: map through the alias registry first so
        # load_shard accepts the same ids the rest of the server does.
        try:
            from ..model_aliases import resolve_model

            mapped = resolve_model(mid)
            if mapped and mapped != mid and "/" in mapped:
                local = _local_candidate(mapped, roots)
                if local:
                    logger.info(
                        "distributed: resolved alias '%s' -> %s", model_id, local
                    )
                    return local
                mid = mapped  # fall through with the HF id
        except ShardError:
            raise
        except Exception as exc:
            logger.debug("distributed: alias resolution skipped for %s: %s", mid, exc)
        local = _local_candidate(mid, roots)
        if local:
            return local
        # #1838: a bare id that matches no configured model dir fails loudly
        # here instead of silently resolving against the server CWD and
        # 502ing later on a missing checkpoint.
        raise ShardError(
            f"model_id '{model_id}' not found in FUSION_MLX_MODEL_DIR, "
            "settings model_dirs, or ~/.fusion-mlx/models"
        )
    else:
        # HF repo id with '/' may already be in the local HF cache.
        local = _local_candidate(mid, roots)
        if local:
            return local
    # Anything else (HF repo id with '/', or a path) -> resolve + confine.
    resolved = os.path.realpath(os.path.expanduser(mid))
    if not any(Path(resolved).is_relative_to(Path(r)) for r in roots):
        raise ShardError(
            f"model_id '{model_id}' resolves outside allowed model directories"
        )
    return resolved


def serialize_activation(arr: mx.array) -> str:
    """Serialize a single ``mx.array`` to a base64 string (bit-exact, dtype
    preserved via .npy). Round-trips with :func:`deserialize_activation`."""
    with tempfile.NamedTemporaryFile(suffix=_NPY_SUFFIX, delete=False) as fh:
        path = fh.name
    try:
        mx.save(path, arr)
        with open(path, "rb") as fh:
            return base64.b64encode(fh.read()).decode("ascii")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def deserialize_activation(b64: str) -> mx.array:
    """Inverse of :func:`serialize_activation`. Raises :class:`ShardError`
    on malformed input so the route returns a clean 400, not a 500."""
    try:
        raw = base64.b64decode(b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise ShardError(f"activation base64 invalid: {exc}") from exc
    if not raw:
        raise ShardError("activation payload empty")
    if len(raw) > _MAX_ACTIVATION_BYTES:
        raise ShardError(
            f"activation payload {len(raw)} bytes exceeds cap {_MAX_ACTIVATION_BYTES}"
        )
    with tempfile.NamedTemporaryFile(suffix=_NPY_SUFFIX, delete=False) as fh:
        path = fh.name
        fh.write(raw)
    try:
        return mx.load(path)
    except Exception as exc:
        raise ShardError(f"activation .npy decode failed: {exc}") from exc
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


class ShardManager:
    """Holds loaded models + shard registry. Single-process, single-node —
    the distributed scheduler spawns one fusion-mlx process per node, each
    owning its shard's model. First-version: no cross-process coordination."""

    def __init__(self) -> None:
        self._models: dict[str, object] = {}
        self._shards: dict[str, dict] = {}
        # (model_id, layer_range) -> shard_id, so repeated load_shard of the
        # same slice reuses the in-memory model (weights already on GPU).
        self._by_key: dict[tuple[str, tuple[int, int]], str] = {}
        # R-20 (#811): guard the registries. Without a lock two concurrent
        # load_shard of the same model_id each ran mlx_lm.load (two full
        # weight sets resident, orphan entry, GPU leak) and raced on
        # _by_key/sync_weights vs decode_step reading stale weights. RLock
        # because _load_model is re-entered from load_shard.
        self._lock = threading.RLock()

    def _load_model(self, model_id: str, layer_range: list[int] | None = None):
        # layer_range given: load only the shard's layers (#621 semantics —
        # a PP node must not pay full-model RAM for a layer slice). Returns
        # the model; the caller keys it by (model_id, range).
        with self._lock:
            cache_key = (model_id, tuple(layer_range)) if layer_range else model_id
            if cache_key in self._models:
                return self._models[cache_key]
            path = _resolve_model_path(model_id)
            if layer_range is not None:
                try:
                    model = _load_model_partial(path, layer_range[0], layer_range[1])
                    self._models[cache_key] = model
                    return model
                except ShardError:
                    raise
                except Exception as exc:
                    # Loud one-time fallback: partial load is an optimization;
                    # a full load keeps the endpoint usable on exotic
                    # checkpoints (legacy quant formats, exotic weight layouts).
                    logger.warning(
                        "distributed: partial shard load failed for %s [%d,%d), "
                        "falling back to FULL model load: %s",
                        model_id,
                        layer_range[0],
                        layer_range[1],
                        exc,
                    )
            logger.info("distributed: loading model %s from %s", model_id, path)
            try:
                import mlx_lm

                model, _tokenizer = mlx_lm.load(path)
            except Exception as exc:
                raise ShardError(f"failed to load model {model_id}: {exc}") from exc
            self._models[cache_key] = model
            return model

    def _num_layers(self, model: object) -> int:
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "layers"):
            raise ShardError("model has no .model.layers — not a layer-slicable LM")
        return len(inner.layers)

    def load_shard(
        self,
        model_id: str,
        shard_index: int,
        layer_range: list[int],
        dtype: str | None = None,
    ) -> dict:
        """Load ``model_id`` and register a shard over ``layer_range``
        ``[start, end)``. Returns ``{"shard_id", "num_layers", "layer_range",
        "dtype"}``. Idempotent for the same (model_id, layer_range)."""
        if len(layer_range) != 2:
            raise ShardError("layer_range must be [start, end]")
        start, end = int(layer_range[0]), int(layer_range[1])
        if start < 0 or end <= start:
            raise ShardError(f"invalid layer_range [{start}, {end})")
        with self._lock:
            # #621: partial load — only layers [start,end) resident on this
            # node. total comes from the loaded model; a partial-load model
            # keeps the full layer list (off-shard slots are placeholders),
            # so num_layers still reflects the checkpoint.
            model = self._load_model(model_id, layer_range=[start, end])
            total = self._num_layers(model)
            if end > total:
                raise ShardError(f"layer_range end {end} > num_layers {total}")
            key = (model_id, (start, end))
            if key in self._by_key:
                sid = self._by_key[key]
                logger.info(
                    "distributed: reuse shard %s for %s layers [%d,%d)",
                    sid,
                    model_id,
                    start,
                    end,
                )
                return self._shards[sid]
            shard_id = f"shard-{uuid.uuid4().hex[:12]}"
            # #621: partial-load models are cached per (model_id, range); the
            # shard records which _models entry to use for forward calls.
            self._shards[shard_id] = {
                "shard_id": shard_id,
                "model_id": model_id,
                "_model_cache_key": (model_id, (start, end)),
                "shard_index": shard_index,
                "layer_range": [start, end],
                "dtype": dtype,
                "num_layers": total,
                "kv_cache": None,
            }
            self._by_key[key] = shard_id
            logger.info(
                "distributed: registered shard %s model=%s layers=[%d,%d) of %d",
                shard_id,
                model_id,
                start,
                end,
                total,
            )
            return self._shards[shard_id]

    def _get_shard(self, shard_id: str) -> dict:
        with self._lock:
            if shard_id not in self._shards:
                raise ShardError(f"unknown shard_id {shard_id}")
            return self._shards[shard_id]

    def pipeline_step(
        self,
        shard_id: str,
        hidden_states_b64: str | None,
        input_ids: list[int] | None,
        position_ids: list[int] | None,
    ) -> dict:
        """Run forward over the shard's ``layer_range``.

        First shard (``hidden_states_b64`` is None, ``input_ids`` given):
        embed the token ids, then run layers [start:end).
        Later shard (``hidden_states_b64`` given): deserialize the incoming
        hidden states, run layers [start:end).

        Returns ``{"hidden_states": <b64>, "shape": [...], "dtype": "..."}``
        for the next shard to consume."""
        shard = self._get_shard(shard_id)
        model = self._models[shard.get("_model_cache_key", shard["model_id"])]
        inner = model.model
        start, end = shard["layer_range"]
        layers = inner.layers

        if hidden_states_b64:
            hidden = deserialize_activation(hidden_states_b64)
            logger.debug(
                "distributed: step %s received hidden shape=%s dtype=%s",
                shard_id,
                hidden.shape,
                hidden.dtype,
            )
        else:
            if not input_ids:
                raise ShardError("first shard needs input_ids when no hidden_states")
            if len(input_ids) > _MAX_INPUT_IDS:
                raise ShardError(
                    f"input_ids length {len(input_ids)} exceeds cap {_MAX_INPUT_IDS}"
                )
            ids = mx.array(input_ids, dtype=mx.int32)
            # mlx_lm embed_tokens expects shape (seq,) or (batch, seq).
            if ids.ndim == 1:
                hidden = inner.embed_tokens(ids[None, :])  # (1, seq, hidden)
            else:
                hidden = inner.embed_tokens(ids)
            logger.debug(
                "distributed: step %s embedded %d tokens -> %s",
                shard_id,
                len(input_ids),
                hidden.shape,
            )

        # #1826: multi-token hidden states need a causal mask. Layer
        # __call__ defaults mask=None, which mlx_lm attention treats as
        # bidirectional on prefill — pipeline outputs diverged from the full
        # model (e.g. "The capital of France is" → "The" instead of " Paris").
        # create_attention_mask(h, None) returns "causal" for seq>1 and None
        # for a single token, mirroring LlamaModel.__call__'s cacheless path.
        from mlx_lm.models.base import create_attention_mask

        mask = create_attention_mask(hidden, None)
        for i in range(start, end):
            hidden = layers[i](hidden, mask)

        # Force eval so the returned buffer is materialized before the next
        # shard (cross-node) consumes it — lazy graphs don't serialize.
        mx.eval(hidden)
        return {
            "hidden_states": serialize_activation(hidden),
            "shape": list(hidden.shape),
            "dtype": str(hidden.dtype),
        }

    def _project_and_sample(
        self,
        model: object,
        hidden: mx.array,
        temperature: float | None,
        top_p: float | None,
        return_logits: bool,
    ) -> dict:
        inner = model.model
        # pipeline_step applies norm upstream; decode_step lands post-norm so
        # the last shard must norm here before the lm_head projection.
        h = inner.norm(hidden)
        # probe args (not hasattr) so QuantizedEmbedding exposes as_linear as
        # the tied lm_head; a plain hasattr check would miss the quantized path.
        tie = bool(getattr(model.args, "tie_word_embeddings", False))
        if tie:
            logits = inner.embed_tokens.as_linear(h)
        else:
            if not hasattr(model, "lm_head"):
                raise ShardError(
                    "model has no lm_head and tie_word_embeddings is False — "
                    "cannot produce logits"
                )
            logits = model.lm_head(h)
        mx.eval(logits)
        temp = float(temperature) if temperature is not None else 0.0
        tp = float(top_p) if top_p is not None else 0.0
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temp, top_p=tp)
        sampled = sampler(logits)
        mx.eval(sampled)
        token_ids = [int(t) for t in sampled.reshape(-1).tolist()]
        # return sampled shape/dtype (not logits) so callers see the emitted
        # token's tensor shape even when return_logits is False.
        out: dict = {
            "token_ids": token_ids,
            "shape": list(sampled.shape),
            "dtype": str(sampled.dtype),
        }
        if return_logits:
            out["logits"] = serialize_activation(logits)
            out["logits_shape"] = list(logits.shape)
            out["logits_dtype"] = str(logits.dtype)
        return out

    def decode(
        self,
        shard_id: str,
        hidden_states_b64: str | None,
        temperature: float | None = None,
        top_p: float | None = None,
        return_logits: bool = False,
    ) -> dict:
        """Apply the final norm + ``lm_head`` to the last shard's hidden
        states and return sampled token ids (#630).

        ``pipeline_step`` runs only the layer loop and returns the
        **un-normed** hidden states of the last layer; the final
        ``inner.norm`` + ``lm_head`` step that turns hidden states into vocab
        logits was never exposed, so distributed PIPELINE mode could schedule
        and slice layers but never produced a token. This closes that gap.

        Tied-embedding models (``args.tie_word_embeddings``) reuse
        ``inner.embed_tokens.as_linear`` as the output projection; otherwise
        ``model.lm_head`` is used. Sampling: ``temperature=0`` (or None) is
        greedy argmax — deterministic, matches a direct ``mlx_lm`` forward;
        ``temperature>0`` + ``top_p`` route through ``make_sampler``.

        Returns ``{"token_ids": [int, ...], "logits"?: <b64>, "shape",
        "dtype"}``. ``token_ids`` holds one sampled id per sequence position
        (the last is the next token for autoregressive generation); the
        scheduler loops pipeline_step+decode across nodes for multi-token
        output, so this is a single forward pass."""
        shard = self._get_shard(shard_id)
        model = self._models[shard.get("_model_cache_key", shard["model_id"])]
        if not hidden_states_b64:
            raise ShardError("decode needs hidden_states from the last shard")
        hidden = deserialize_activation(hidden_states_b64)
        logger.debug(
            "distributed: decode %s received hidden shape=%s dtype=%s",
            shard_id,
            hidden.shape,
            hidden.dtype,
        )
        out = self._project_and_sample(model, hidden, temperature, top_p, return_logits)
        logger.info(
            "distributed: decode %s produced %d token ids (temp=%s)",
            shard_id,
            len(out["token_ids"]),
            float(temperature) if temperature is not None else 0.0,
        )
        return out

    def decode_step(
        self,
        shard_id: str,
        hidden_states_b64: str | None,
        input_ids: list[int] | None,
        is_last_shard: bool,
        temperature: float | None = None,
        top_p: float | None = None,
        return_logits: bool = False,
    ) -> dict:
        # Cache-aware forward + optional sample (#630). Serves prefill
        # (multi-token input_ids) and decode (single-token input) by input
        # length, no prefill flag. KV is in-process per shard, never
        # transported. is_last_shard=True: norm + lm_head on the LAST
        # position + sample; is_last_shard=False: return the outgoing
        # activation for the next shard. kv_offset reads cache[start].offset.
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import KVCache

        shard = self._get_shard(shard_id)

        if hidden_states_b64 and input_ids:
            raise ShardError(
                "decode_step: provide exactly one of hidden_states / input_ids"
            )
        if not hidden_states_b64 and not input_ids:
            raise ShardError("decode_step: needs hidden_states or input_ids")

        cache = shard["kv_cache"]
        # Single-token input_ids on an empty cache is a decode call with no
        # prefill — wrong attention over nothing. Fail visibly. (The
        # hidden_states path cannot hit this: an intermediate shard always
        # receives multi-token activations on prefill and [1,hidden] on decode
        # only AFTER shard 0 prefilled and grew this shard's cache via the
        # decode loop — so the cache is never None when a [1,hidden] arrives.)
        if cache is None and input_ids is not None and len(input_ids) == 1:
            raise ShardError(
                "decode_step single-token input but KV empty — prefill first"
            )

        model = self._models[shard.get("_model_cache_key", shard["model_id"])]
        inner = model.model
        start, end = shard["layer_range"]
        layers = inner.layers

        if hidden_states_b64:
            hidden = deserialize_activation(hidden_states_b64)
            if hidden.ndim == 1:
                hidden = hidden[None, None, :]  # [hidden] -> [1,1,hidden]
            elif hidden.ndim == 2:
                hidden = hidden[None, :, :]  # [seq,hidden] -> [1,seq,hidden]
        else:
            if len(input_ids) > _MAX_INPUT_IDS:
                raise ShardError(
                    f"input_ids length {len(input_ids)} exceeds cap {_MAX_INPUT_IDS}"
                )
            ids = mx.array(input_ids, dtype=mx.int32)
            hidden = inner.embed_tokens(ids[None, :])  # (1, seq, hidden)

        # Lazy-init the full-model-length cache list on first decode_step.
        if cache is None:
            cache = [KVCache() for _ in range(len(layers))]
            shard["kv_cache"] = cache
            logger.info(
                "distributed: decode_step lazy-init KV cache shard %s (%d layers)",
                shard_id,
                len(layers),
            )

        # Build the mask from a cache INSIDE this shard's slice (mirrors
        # LlamaModel.__call__'s create_attention_mask(h, cache[fa_idx])).
        # cache[start] is the first cache this shard touches; using a cache
        # outside [start,end) would read an empty offset=0 and build a wrong
        # mask. Validated bit-exact vs generate_step in the pre-plan probe.
        mask = create_attention_mask(hidden, cache[start])
        for i in range(start, end):
            hidden = layers[i](hidden, mask, cache=cache[i])
        mx.eval(hidden)

        kv_offset = int(cache[start].offset)

        if is_last_shard:
            # Sample from the LAST position only (prefill: position P-1;
            # decode: the single position).
            out = self._project_and_sample(
                model,
                hidden[:, -1:, :],
                temperature,
                top_p,
                return_logits,
            )
            out["hidden_states"] = None
            out["kv_offset"] = kv_offset
            logger.info(
                "distributed: decode_step %s (last) token=%s kv_offset=%d",
                shard_id,
                out["token_ids"],
                kv_offset,
            )
            return out

        out = {
            "hidden_states": serialize_activation(hidden),
            "shape": list(hidden.shape),
            "dtype": str(hidden.dtype),
            "token_ids": None,
            "kv_offset": kv_offset,
        }
        logger.debug(
            "distributed: decode_step %s -> shape=%s kv_offset=%d",
            shard_id,
            hidden.shape,
            kv_offset,
        )
        return out

    def reset_cache(self, shard_id: str) -> dict:
        # Clear a shard's KV-cache so a new generation can prefill from
        # scratch without dropping/reloading the shard (weights stay on
        # GPU). Idempotent on kv_cache=None (prev_offset=0). The cache
        # list is full-model-length; read cache[start].offset, NOT
        # cache[0] — cache[0] is an unused empty cache for a shard whose
        # range starts >0.
        shard = self._get_shard(shard_id)
        start = shard["layer_range"][0]
        cache = shard["kv_cache"]
        prev = int(cache[start].offset) if cache is not None else 0
        shard["kv_cache"] = None
        logger.info(
            "distributed: reset KV cache shard %s (was offset %d)",
            shard_id,
            prev,
        )
        return {"shard_id": shard_id, "kv_cleared": True, "prev_offset": prev}

    def export_kv_cache(
        self, shard_id: str, layer_range: list[int] | None = None
    ) -> dict:
        # Serialize a shard's live KV-cache tensors (the mx.array key/value
        # states) to base64 .npy so a peer node can import them and resume
        # decode from this prefix without recomputing (#650). Mirrors the
        # b64-.npy transport already used by pipeline_step activations.
        # layer_range clamps to [start,end) of the shard's own slice; None
        # exports the whole shard slice. Fail visibly on an empty cache (no
        # active generation to migrate).
        shard = self._get_shard(shard_id)
        start, end = shard["layer_range"]
        cache = shard["kv_cache"]
        if cache is None:
            raise ShardError(
                f"export_kv_cache: shard {shard_id} has no active KV cache — "
                "prefill first"
            )

        if layer_range is not None:
            if len(layer_range) != 2:
                raise ShardError("layer_range must be [start, end) or null")
            lo, hi = int(layer_range[0]), int(layer_range[1])
            if lo < start or hi > end or hi <= lo:
                raise ShardError(
                    f"layer_range [{lo},{hi}) outside shard slice [{start},{end})"
                )
            layers_iter = range(lo, hi)
        else:
            lo, hi = start, end
            layers_iter = range(start, end)

        seq_len = int(cache[start].offset)
        if seq_len == 0:
            raise ShardError(
                f"export_kv_cache: shard {shard_id} KV offset is 0 — no tokens cached"
            )

        layers_out = []
        for i in layers_iter:
            k, v = cache[i].state  # trimmed-to-offset (B,nh,seq,hd)
            layers_out.append(
                {
                    "layer": i,
                    "keys": serialize_activation(k),
                    "values": serialize_activation(v),
                    "shape": list(k.shape),
                    "dtype": str(k.dtype),
                }
            )
        logger.info(
            "distributed: exported KV cache shard %s layers [%d,%d) seq_len=%d",
            shard_id,
            lo,
            hi,
            seq_len,
        )
        return {"shard_id": shard_id, "layers": layers_out, "seq_len": seq_len}

    def import_kv_cache(self, shard_id: str, layers: list[dict], seq_len: int) -> dict:
        # Restore KV-cache tensors previously exported by export_kv_cache onto
        # a loaded model's KV cache (#650). Lazy-inits the full-model-length
        # cache list (same as decode_step) if none exists. Each entry's
        # keys/values are deserialized and written via cache[i].state = (k, v),
        # which also sets offset = k.shape[2]. Fails visibly on offset mismatch
        # (corrupt/inconsistent import) or a layer outside the shard's slice.
        from mlx_lm.models.cache import KVCache

        shard = self._get_shard(shard_id)
        start, end = shard["layer_range"]
        total = shard["num_layers"]

        cache = shard["kv_cache"]
        if cache is None:
            cache = [KVCache() for _ in range(total)]
            shard["kv_cache"] = cache
            logger.info(
                "distributed: import_kv_cache lazy-init KV cache shard %s "
                "(%d layers)",
                shard_id,
                total,
            )

        if not layers:
            raise ShardError("import_kv_cache: empty layers payload")

        imported = 0
        imported_layers: list[int] = []
        for entry in layers:
            li = int(entry["layer"])
            if li < start or li >= end:
                raise ShardError(
                    f"import_kv_cache: layer {li} outside shard slice [{start},{end})"
                )
            k = deserialize_activation(entry["keys"])
            v = deserialize_activation(entry["values"])
            if k.shape[2] != seq_len or v.shape[2] != seq_len:
                raise ShardError(
                    f"import_kv_cache: layer {li} cache len {k.shape[2]} "
                    f"!= seq_len {seq_len}"
                )
            # mlx-lm >= 0.32: KVCache.state setter expects the 3-tuple
            # (keys, values, offset); keys/values here are trimmed to
            # seq_len so offset == seq_len.
            cache[li].state = (k, v, seq_len)
            imported += 1
            imported_layers.append(li)

        # Verify every imported layer landed at seq_len.
        for li in imported_layers:
            if int(cache[li].offset) != seq_len:
                raise ShardError(
                    f"import_kv_cache: layer {li} offset {cache[li].offset} "
                    f"!= seq_len {seq_len} after import"
                )
        logger.info(
            "distributed: imported KV cache shard %s %d layers seq_len=%d",
            shard_id,
            imported,
            seq_len,
        )
        return {
            "shard_id": shard_id,
            "imported_layers": imported,
            "seq_len": seq_len,
        }

    def sync_weights(
        self, shard_id: str, weights_b64: str | None, manifest: dict | None
    ) -> dict:
        """Hot-update a shard's model weights. First-version accepts a single
        serialized weight dict via ``weights_b64`` (a base64-encoded .npz of
        {param_path: array}). ``manifest`` (path → pull URL) is accepted for
        forward-compat but not yet fetched — the scheduler must inline the
        weights for now. Returns the updated param count."""
        shard = self._get_shard(shard_id)
        with self._lock:
            model = self._models[shard.get("_model_cache_key", shard["model_id"])]
            if weights_b64 is None and manifest is None:
                raise ShardError("sync_weights needs weights_b64 or manifest")
            if weights_b64 is None:
                # FUNC-P4-6 (#0907 audit): manifest (path → pull URL) hot-fetch
                # is accepted for forward-compat but not implemented — the
                # distributed scheduler must inline weights_b64. Implementing
                # remote pull safely needs an SSRF-validated, size-capped,
                # streamed download to a temp file then mx.load; that is a
                # future feature, not a one-line fix, so fail visibly with a
                # clear message instead of silently swallowing manifest.
                logger.warning(
                    "sync_weights(shard=%s) received manifest only — manifest "
                    "pull is not implemented in this build; the distributed "
                    "scheduler must inline weights_b64. Drop manifest and pass "
                    "weights_b64, or upgrade to a build with remote pull.",
                    shard_id,
                )
                raise ShardError(
                    "manifest pull not implemented in this build; inline "
                    "weights_b64 (distributed is inline-only for now)"
                )
            try:
                raw = base64.b64decode(weights_b64, validate=True)
            except (ValueError, TypeError) as exc:
                raise ShardError(f"weights base64 invalid: {exc}") from exc
            if len(raw) > _MAX_WEIGHTS_BYTES:
                raise ShardError(
                    f"weights payload {len(raw)} bytes exceeds cap {_MAX_WEIGHTS_BYTES}"
                )
            with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as fh:
                path = fh.name
                fh.write(raw)
            try:
                tree = mx.load(path)
            except Exception as exc:
                raise ShardError(f"weights .npz decode failed: {exc}") from exc
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            if not isinstance(tree, dict) or not tree:
                raise ShardError(
                    "weights payload must be a non-empty {path: array} dict"
                )
            model.load_weights(list(tree.items()), strict=False)
            updated = len(tree)
            logger.info(
                "distributed: synced %d weight params into shard %s", updated, shard_id
            )
            shard["kv_cache"] = None
            logger.info(
                "distributed: cleared KV cache on shard %s after weight sync",
                shard_id,
            )
            return {"shard_id": shard_id, "params_updated": updated}

    def drop_shard(self, shard_id: str) -> dict:
        """Release a shard's registration (model stays cached for other
        shards of the same model)."""
        with self._lock:
            shard = self._shards.get(shard_id)
            if shard is None:
                raise ShardError(f"unknown shard_id {shard_id}")
            key = (shard["model_id"], tuple(shard["layer_range"]))
            self._by_key.pop(key, None)
            self._shards.pop(shard_id, None)
            logger.info("distributed: dropped shard %s", shard_id)
            return {"shard_id": shard_id, "dropped": True}

    def list_shards(self) -> list[dict]:
        with self._lock:
            out = []
            for s in self._shards.values():
                start = s["layer_range"][0]
                cache = s.get("kv_cache")
                offset = cache[start].offset if cache is not None else 0
                row = dict(s)
                row["kv_offset"] = offset
                out.append(row)
            return out


# Process-singleton — the routes module grabs this.
_manager: ShardManager | None = None


def get_manager() -> ShardManager:
    global _manager
    if _manager is None:
        _manager = ShardManager()
    return _manager
