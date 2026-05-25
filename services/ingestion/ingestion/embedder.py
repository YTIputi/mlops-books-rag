import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import settings

log = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embedding_model
        log.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        log.info(f"  Loaded. Embedding dim = {self.dim}")

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Возвращает L2-нормализованные эмбеддинги (для cosine similarity в Qdrant)."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
