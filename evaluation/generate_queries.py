import argparse
import json
import logging
import random
import sys

import httpx
from qdrant_client import QdrantClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

QDRANT_URL = "http://qdrant:6333"
COLLECTION = "book_chunks"
LLM_URL = "http://host.docker.internal:11434/v1/chat/completions"
LLM_MODEL = "llama3.2:1b"

PROMPT = """You are creating an evaluation dataset for a literary search engine.

Read the following passage from a classic novel. Generate ONE concrete, specific
question that:
  - has a clear, factual answer contained in this passage,
  - is phrased the way a real reader would ask it,
  - is NOT trivially answerable from the title alone,
  - does NOT directly quote the passage.

Output ONLY the question, with no preamble.

PASSAGE (from "{title}" by {author}):
{text}

QUESTION:"""


def fetch_random_chunks(client: QdrantClient, n: int) -> list[dict]:
    """Грубая выборка случайных чанков через scroll + random."""
    all_points = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        all_points.extend(points)
        if offset is None:
            break
    log.info(f"Total chunks in index: {len(all_points)}")
    return random.sample(all_points, min(n, len(all_points)))


def generate_question(chunk_text: str, title: str, author: str) -> str | None:
    """Один LLM-вызов для генерации вопроса по чанку."""
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user",
                      "content": PROMPT.format(title=title, author=author, text=chunk_text)}],
        "temperature": 0.7,
    }
    try:
        r = httpx.post(LLM_URL, json=payload, timeout=180.0,
                       headers={"Authorization": "Bearer ollama"})
        if r.status_code != 200:
            log.warning(f"LLM error {r.status_code}: {r.text[:200]}")
            return None
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log.warning(f"LLM exception: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=50, help="Number of candidates to generate")
    ap.add_argument("--output", default="/app/evaluation/candidates.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    client = QdrantClient(url=QDRANT_URL, timeout=30.0)
    chunks = fetch_random_chunks(client, args.num)

    log.info(f"Generating {len(chunks)} question candidates...")
    out_path = args.output
    written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, p in enumerate(chunks, 1):
            payload = p.payload
            q = generate_question(payload["text"], payload["title"], payload["author"])
            if not q:
                continue
            record = {
                "id": f"cand_{i:03d}",
                "query": q,
                "book_id": payload["book_id"],
                "book_title": payload["title"],
                "relevant_chunks": [payload["chunk_idx"]],
                "notes": "auto-generated, requires manual review",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            written += 1
            log.info(f"[{i}/{len(chunks)}] {payload['title'][:30]:30s} | {q[:80]}")

    log.info(f"=== DONE: wrote {written} candidates to {out_path} ===")
    log.info("Next: manually filter to produce queries.jsonl")


if __name__ == "__main__":
    main()
