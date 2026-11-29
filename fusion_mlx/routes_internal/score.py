# SPDX-License-Identifier: Apache-2.0
# #1779: teacher-forced scoring of a GIVEN completion span against a loaded
# model. Consumed by fusion-trainer #128 (SeTPO reverse-KL teacher term):
# the trainer passes a fixed (prompt, completion) pair and reads per-token
# logprobs — no echo overload on /v1/completions, no local teacher weights.
# Raw tokenizer.encode on both spans (NO chat template) — the trainer owns
# any templating. A standalone forward outside the scheduler batch, so a
# repeated score of the same input is deterministic in isolation.
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..middleware.auth import verify_api_key

logger = logging.getLogger(__name__)

router = APIRouter()


class ScoreRequest(BaseModel):
    model: str
    prompt: str = Field(min_length=1)
    completion: str = Field(min_length=1)


class ScoreResponse(BaseModel):
    model: str
    logprob: float
    token_count: int
    per_token: list[float]


def _resolve_engine(model_id: str):
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    if pool is None:
        raise HTTPException(503, "engine pool not initialized")
    entry = pool.get_entry(model_id)
    if entry is None:
        known = pool.get_model_ids()
        raise HTTPException(404, f"model '{model_id}' not found; known: {known[:10]}")
    engine = entry.engine
    if engine is None:
        raise HTTPException(409, f"model '{model_id}' discovered but not loaded")
    if not hasattr(engine, "score_completion"):
        raise HTTPException(
            409,
            f"model '{model_id}' engine does not support scoring "
            "(score_completion requires a batched LLM engine)",
        )
    if callable(getattr(engine, "is_degraded", None)) and engine.is_degraded():
        raise HTTPException(
            503,
            f"model '{model_id}' engine is degraded "
            f"({getattr(engine, 'degraded_reason', 'unknown')})",
        )
    return engine


@router.post("/v1/score", response_model=ScoreResponse)
async def score(req: ScoreRequest, _auth: bool = Depends(verify_api_key)):
    engine = _resolve_engine(req.model)
    try:
        result = await engine.score_completion(req.prompt, req.completion)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    except Exception:
        logger.exception("score failed model=%s", req.model)
        raise HTTPException(500, "scoring failed (see server logs)") from None
    logger.info(
        "score model=%s prompt_len=%d completion_len=%d tokens=%d logprob=%.6f",
        req.model,
        len(req.prompt),
        len(req.completion),
        result["token_count"],
        result["logprob"],
    )
    return ScoreResponse(
        model=req.model,
        logprob=result["logprob"],
        token_count=result["token_count"],
        per_token=result["per_token"],
    )
