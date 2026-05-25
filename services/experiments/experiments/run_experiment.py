import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from .metrics import aggregate_metrics, precision_at_k, recall_at_k, reciprocal_rank_at_k
from .reindex import reindex

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    stream=sys.stdout)
log = logging.getLogger(__name__)


EVAL_PATH = "/app/evaluation/queries.jsonl"
EXPERIMENT_NAME = "books-rag-retrieval"
K_VALUES = (1, 3, 5, 10)


def load_eval_set(path: str) -> list[dict]:
    queries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def evaluate(
    embedder: SentenceTransformer,
    qdrant: QdrantClient,
    queries: list[dict],
    top_k: int,
    reranker: CrossEncoder | None = None,
    rerank_top_n: int = 20,
) -> tuple[list[dict], dict]:
    """
    Прогоняет все вопросы. Если reranker не None — после retrieval идёт
    cross-encoder-стадия: выбираем top_n из Qdrant, затем реранкером
    оставляем top_k.
    """
    per_query = []
    use_reranker = reranker is not None
    retrieval_n = rerank_top_n if use_reranker else top_k

    for q in queries:
        relevant = {(q["book_id"], ci) for ci in q["relevant_chunks"]}

        t0 = time.time()
        emb = embedder.encode(q["query"], normalize_embeddings=True, convert_to_numpy=True)
        results = qdrant.search(
            collection_name="book_chunks",
            query_vector=emb.tolist(),
            limit=retrieval_n,
            with_payload=True,
        )
        retrieval_ms = (time.time() - t0) * 1000.0

        reranker_ms = 0.0
        if use_reranker and results:
            t0 = time.time()
            pairs = [(q["query"], h.payload["text"]) for h in results]
            scores = reranker.predict(pairs, show_progress_bar=False)
            scored = sorted(zip(results, scores), key=lambda p: p[1], reverse=True)
            results = [r for r, _ in scored[:top_k]]
            reranker_ms = (time.time() - t0) * 1000.0
        elif not use_reranker:
            results = results[:top_k]

        retrieved = [(h.payload["book_id"], h.payload["chunk_idx"]) for h in results]
        total_ms = retrieval_ms + reranker_ms

        row = {
            "query_id": q["id"],
            "query": q["query"],
            "book_id": q["book_id"],
            "relevant_chunks": ",".join(map(str, sorted(relevant))),
            "retrieved": ",".join(f"({b},{c})" for b, c in retrieved),
            "latency_ms": total_ms,
            "retrieval_ms": retrieval_ms,
            "reranker_ms": reranker_ms,
        }
        for k in K_VALUES:
            row[f"recall_at_{k}"] = recall_at_k(retrieved, relevant, k)
            row[f"rr_at_{k}"] = reciprocal_rank_at_k(retrieved, relevant, k)
            row[f"precision_at_{k}"] = precision_at_k(retrieved, relevant, k)
        per_query.append(row)

    metrics = aggregate_metrics(per_query, k_values=K_VALUES)

    if use_reranker:
        rerank_lats = [r["reranker_ms"] for r in per_query]
        retr_lats = [r["retrieval_ms"] for r in per_query]
        metrics["reranker_ms_mean"] = sum(rerank_lats) / len(rerank_lats)
        metrics["retrieval_only_ms_mean"] = sum(retr_lats) / len(retr_lats)

    return per_query, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--chunk-overlap", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=10,
                    help="Финальное число чанков. Если есть реранкер — это top_k после него.")
    ap.add_argument("--skip-reindex", action="store_true")
    ap.add_argument("--reranker-model", default=None,
                    help="Если задан — включается cross-encoder реранкер. "
                         "Например: cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--rerank-top-n", type=int, default=20,
                    help="Сколько кандидатов достать из Qdrant перед реранкером")
    ap.add_argument("--tag", action="append", default=[])
    args = ap.parse_args()

    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment(EXPERIMENT_NAME)

    log.info(f"=== EXPERIMENT: {args.run_name} ===")
    use_reranker = args.reranker_model is not None
    log.info(f"  reranker = {'ON: ' + args.reranker_model if use_reranker else 'OFF'}")

    with mlflow.start_run(run_name=args.run_name) as run:
        params = {
            "embedding_model": args.embedding_model,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "top_k_eval": args.top_k,
            "eval_set_path": EVAL_PATH,
            "use_reranker": use_reranker,
            "reranker_model": args.reranker_model or "none",
            "rerank_top_n": args.rerank_top_n if use_reranker else 0,
        }
        mlflow.log_params(params)
        for t in args.tag:
            if "=" in t:
                k, v = t.split("=", 1)
                mlflow.set_tag(k.strip(), v.strip())
        mlflow.set_tag("phase", "stage_4" if use_reranker else "stage_3")
        mlflow.set_tag("pipeline_stages", "3" if use_reranker else "2")

        if not args.skip_reindex:
            stats = reindex(args.embedding_model, args.chunk_size, args.chunk_overlap)
            mlflow.log_metric("reindex_total_s", stats["reindex_total_s"])
            mlflow.log_metric("model_load_s", stats["model_load_s"])
            mlflow.log_metric("embedding_dim", stats["embedding_dim"])
            mlflow.log_metric("total_chunks", stats["total_chunks"])
            mlflow.log_param("books_count", stats["books_count"])
        else:
            log.info("Skipping reindex (using existing collection)")

        queries = load_eval_set(EVAL_PATH)
        mlflow.log_param("eval_set_size", len(queries))
        log.info(f"Loaded {len(queries)} eval queries")

        embedder = SentenceTransformer(args.embedding_model)
        qdrant = QdrantClient(url="http://qdrant:6333", timeout=30.0)
        reranker = None
        if use_reranker:
            log.info(f"Loading reranker: {args.reranker_model}")
            t_r = time.time()
            reranker = CrossEncoder(args.reranker_model)
            mlflow.log_metric("reranker_load_s", time.time() - t_r)

        _ = embedder.encode("warmup", normalize_embeddings=True, convert_to_numpy=True)
        if reranker is not None:
            _ = reranker.predict([("a", "b")], show_progress_bar=False)

        per_query, metrics = evaluate(
            embedder, qdrant, queries,
            top_k=args.top_k,
            reranker=reranker,
            rerank_top_n=args.rerank_top_n,
        )

        log.info("=== METRICS ===")
        for k, v in sorted(metrics.items()):
            log.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
            mlflow.log_metric(k, v)

        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "per_query_results.csv"
            fieldnames = list(per_query[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(per_query)
            mlflow.log_artifact(str(csv_path))

        log.info(f"=== RUN {run.info.run_id} done ===")
        log.info(f"View at: http://localhost:5001/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}")


if __name__ == "__main__":
    main()
