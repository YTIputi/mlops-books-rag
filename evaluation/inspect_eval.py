import json

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


def main():
    queries = []
    with open("/app/evaluation/queries.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    qdrant = QdrantClient(url="http://qdrant:6333", timeout=30.0)

    for q in queries:
        emb = model.encode(q["query"], normalize_embeddings=True, convert_to_numpy=True)
        results = qdrant.search(
            collection_name="book_chunks",
            query_vector=emb.tolist(),
            limit=10,
            with_payload=True,
        )
        same_book = [h for h in results if h.payload["book_id"] == q["book_id"]]

        print("=" * 80)
        print(f"[{q['id']}] {q['query']}")
        print(f"    book: {q['book_title']}")
        print(f"    current relevant_chunks: {q['relevant_chunks']}")
        print("    actual top-10 chunk_idx (same book only):")
        for h in same_book[:10]:
            preview = h.payload["text"][:120].replace("\n", " ")
            print(f"        {h.payload['chunk_idx']:4d}  score={h.score:.3f}  | {preview}...")
        print()


if __name__ == "__main__":
    main()
