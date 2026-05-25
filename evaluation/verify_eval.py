import json
import logging
import sys

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    stream=sys.stdout)
log = logging.getLogger(__name__)


def main():
    queries = []
    with open("/app/evaluation/queries.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    log.info(f"Loaded {len(queries)} queries")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    qdrant = QdrantClient(url="http://qdrant:6333", timeout=30.0)

    hits_count = 0
    misses = []

    for q in queries:
        emb = model.encode(q["query"], normalize_embeddings=True, convert_to_numpy=True)
        results = qdrant.search(
            collection_name="book_chunks",
            query_vector=emb.tolist(),
            limit=10,
            with_payload=True,
        )

        retrieved = [(h.payload["book_id"], h.payload["chunk_idx"]) for h in results]
        relevant = {(q["book_id"], ci) for ci in q["relevant_chunks"]}
        hit = any(r in relevant for r in retrieved)

        book_hits = sum(1 for r in retrieved if r[0] == q["book_id"])

        if hit:
            hits_count += 1
            mark = "✓"
        else:
            mark = "✗"
            misses.append((q["id"], q["query"][:60], book_hits))

        log.info(f"{mark} {q['id']:8s} | book_hits={book_hits}/10 | {q['query'][:60]}")

    log.info("=" * 70)
    log.info(f"recall@10 (exact chunk match): {hits_count}/{len(queries)} = "
             f"{hits_count/len(queries):.1%}")
    log.info("")
    if misses:
        log.info(f"Missed queries ({len(misses)}):")
        for qid, q, bh in misses:
            log.info(f"  {qid}: {q}  (но {bh}/10 чанков из правильной книги)")


if __name__ == "__main__":
    main()
