import logging

from qdrant_client import QdrantClient

from .config import settings
from .embedder import embed

log = logging.getLogger(__name__)

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url, timeout=30.0)
    return _client


def search(query: str, top_k: int = 5) -> list[dict]:
    """Embed query and retrieve top-k chunks from Qdrant."""
    emb = embed(query)
    hits = get_client().search(
        collection_name=settings.qdrant_collection,
        query_vector=emb.tolist(),
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "score": float(h.score),
            "book_id": h.payload["book_id"],
            "title": h.payload["title"],
            "author": h.payload["author"],
            "chunk_idx": h.payload["chunk_idx"],
            "text": h.payload["text"],
        }
        for h in hits
    ]
