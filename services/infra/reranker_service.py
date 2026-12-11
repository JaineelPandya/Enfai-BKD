"""
app/services/infra/reranker_service.py
shared CrossEncoder reranker singleton + a reusable rerank/cut helper.

Relocated from app/services/search/search_service.py::get_reranker() so the
unified search orchestrator (app/orchestrator/reranker.py) and SearchService
share one loaded CrossEncoder instead of each loading their own copy of the
same model. app/api/inspection.py keeps its own independent reranker
singleton unchanged - it does not import from here.

NEW: rerank_items() scores candidates with the cross-encoder AND drops the ones
that are not relevant. The cross-encoder is the only scorer in the pipeline that
reads the query and the document together, so it is the right place to decide
"is this result relevant at all?".
"""

from typing import Any, Callable, Optional

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_reranker = None


def get_shared_reranker() -> Any:
    global _reranker
    if not settings.reranker_model_name.strip():
        return None
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(settings.reranker_model_name)
            logger.info(f"CrossEncoder loaded: {settings.reranker_model_name}")
        except Exception as exc:
            logger.warning(f"CrossEncoder unavailable, skipping rerank: {exc}")
            _reranker = False
    return None if _reranker is False else _reranker


def rerank_items(
    query: str,
    items: list[dict],
    text_fn: Callable[[dict], str],
    min_score: Optional[float] = None,
    rel_delta: Optional[float] = None,
    top_n: Optional[int] = None,
    max_chars: int = 2000,
) -> tuple[list[dict], bool]:
    """
    Score `items` against `query`, sort best-first and drop irrelevant ones.

    Returns (items, applied):
      applied=False -> reranker unavailable / failed; items are returned unchanged
                       and the caller must apply its own fallback gate.
      applied=True  -> each kept item has "rerank_score".

    Cut-off rules (an item must pass BOTH):
      1. absolute floor:   score >= min_score
      2. relative window:  score >= best_score - rel_delta

    Defaults depend on the score range of the model:
      * 0..1 (sigmoid output, the CrossEncoder default for 1-label models):
            min_score=0.05, rel_delta=0.35
      * unbounded logits:
            min_score=-4.0, rel_delta=5.0
    Override with settings.rerank_min_score / settings.rerank_rel_delta once you
    have calibrated them on a labelled query set.
    """
    reranker = get_shared_reranker()
    if not reranker or not items:
        return list(items), False

    try:
        pairs = [(query, (text_fn(it) or "")[:max_chars]) for it in items]
        scores = [float(s) for s in reranker.predict(pairs)]
    except Exception as exc:
        logger.error(f"Reranking failed: {exc}")
        return list(items), False

    for it, s in zip(items, scores):
        it["rerank_score"] = s

    ranked = sorted(items, key=lambda x: x["rerank_score"], reverse=True)

    lo, hi = min(scores), max(scores)
    sigmoid_like = lo >= 0.0 and hi <= 1.0

    if min_score is None:
        min_score = getattr(settings, "rerank_min_score", None)
    if min_score is None:
        min_score = 0.05 if sigmoid_like else -4.0

    if rel_delta is None:
        rel_delta = getattr(settings, "rerank_rel_delta", None)
    if rel_delta is None:
        rel_delta = 0.35 if sigmoid_like else 5.0

    best = ranked[0]["rerank_score"]
    kept = [
        it for it in ranked
        if it["rerank_score"] >= min_score and it["rerank_score"] >= best - rel_delta
    ]
    if top_n:
        kept = kept[:top_n]

    logger.info(
        f"[Rerank] {len(items)} candidates -> {len(kept)} kept "
        f"(best={best:.3f}, floor={min_score}, delta={rel_delta}, sigmoid_like={sigmoid_like})"
    )
    return kept, True
