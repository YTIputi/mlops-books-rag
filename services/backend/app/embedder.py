import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import settings
from .metrics import set_model_loaded

log = logging.getLogger(__name__)

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        log.info(f"Loading embedding model: {settings.embedding_model}")
        _model = SentenceTransformer(settings.embedding_model)
        log.info(f"  Loaded. Dim = {_model.get_sentence_embedding_dimension()}")
        set_model_loaded(settings.embedding_model, "embedder", True)
    return _model


def embed(text: str) -> np.ndarray:
    return get_model().encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
