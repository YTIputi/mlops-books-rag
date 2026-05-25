import logging

from sentence_transformers import CrossEncoder

from .config import settings
from .metrics import set_model_loaded

log = logging.getLogger(__name__)

_model: CrossEncoder | None = None


def get_model() -> CrossEncoder:
    global _model
    if _model is None:
        log.info(f"Loading cross-encoder reranker: {settings.reranker_model}")
        _model = CrossEncoder(settings.reranker_model)
        log.info("  Reranker loaded.")
        set_model_loaded(settings.reranker_model, "reranker", True)
    return _model


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """
    Принимает список candidate-чанков (с полями score, text, ...) и возвращает
    top-k из них, отсортированных по cross-encoder-score.

    Cross-encoder-score добавляется в каждый чанк как поле `rerank_score`.
    Исходный bi-encoder-score сохраняется в поле `score` для сравнения.
    """
    if not candidates:
        return []
    model = get_model()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs, show_progress_bar=False)

    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)

    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[:top_k]
