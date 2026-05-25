import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    stream=sys.stdout)
log = logging.getLogger(__name__)


EXPERIMENT_NAME = "books-rag-retrieval"
SNAPSHOT_FILENAME = "system_snapshot.yaml"


def find_best_run(client: MlflowClient, experiment_name: str, metric: str,
                  exclude_run_names: list[str]) -> dict:
    """
    Находит лучший run по заданной метрике, исключая «провальные» запуски
    (например, chunk_500 / chunk_1500, у которых ground truth неприменим).
    """
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(f"Experiment '{experiment_name}' not found in MLflow")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=50,
    )
    if not runs:
        raise RuntimeError(f"No runs in experiment '{experiment_name}'")

    log.info(f"Found {len(runs)} runs total, filtering out: {exclude_run_names}")
    for r in runs:
        run_name = r.data.tags.get("mlflow.runName", "")
        if any(excl in run_name for excl in exclude_run_names):
            log.info(f"  skip {run_name} (excluded)")
            continue
        return {
            "run_id": r.info.run_id,
            "run_name": run_name,
            "params": r.data.params,
            "metrics": r.data.metrics,
            "tags": r.data.tags,
        }
    raise RuntimeError("No eligible run after filtering")


def build_snapshot(run: dict) -> dict:
    """Формирует YAML-снапшот конфигурации retrieval-системы.

    На Этапе 4 снапшот может содержать третий компонент — reranker, если
    в исходном run эта опция была включена."""
    p = run["params"]
    m = run["metrics"]

    components = {
        "embedder": {
            "model": p.get("embedding_model"),
            "embedding_dim": int(m.get("embedding_dim", 0)),
        },
        "chunker": {
            "chunk_size": int(p.get("chunk_size", 0)),
            "chunk_overlap": int(p.get("chunk_overlap", 0)),
        },
        "retriever": {
            "qdrant_collection": "book_chunks",
            "top_k_default": int(p.get("top_k_eval", 5)),
            "distance": "cosine",
        },
    }

    use_reranker = str(p.get("use_reranker", "False")).lower() == "true"
    if use_reranker:
        components["reranker"] = {
            "model": p.get("reranker_model"),
            "rerank_top_n": int(p.get("rerank_top_n", 0)),
            "rerank_top_k": int(p.get("top_k_eval", 5)),
        }

    return {
        "name": "books-rag-retrieval",
        "version_source_run_id": run["run_id"],
        "version_source_run_name": run["run_name"],
        "pipeline_stages": 3 if use_reranker else 2,
        "components": components,
        "evaluation": {
            "eval_set_path": p.get("eval_set_path"),
            "eval_set_size": int(p.get("eval_set_size", 0)),
            "metrics": {
                "recall_at_1": round(float(m.get("recall_at_1", 0)), 4),
                "recall_at_5": round(float(m.get("recall_at_5", 0)), 4),
                "recall_at_10": round(float(m.get("recall_at_10", 0)), 4),
                "mrr_at_10": round(float(m.get("mrr_at_10", 0)), 4),
                "latency_ms_p95": round(float(m.get("latency_ms_p95", 0)), 2),
            },
        },
        "notes": (
            "System snapshot — a coordinated set of components that constitute "
            "a deployable retrieval configuration. Replacing any single component "
            "(embedder, chunker, reranker) requires re-validation of the entire snapshot."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="recall_at_5",
                    help="Метрика для выбора лучшего run-а")
    ap.add_argument("--model-name", default="books-rag-retrieval-prod",
                    help="Имя модели в MLflow Model Registry")
    ap.add_argument("--exclude", action="append",
                    default=["chunk_500", "chunk_1500"],
                    help="Подстроки в имени run-а, которые исключить из выбора")
    ap.add_argument("--stage", default="Production",
                    choices=["None", "Staging", "Production", "Archived"],
                    help="MLflow Model stage для зарегистрированной версии")
    args = ap.parse_args()

    mlflow.set_tracking_uri("http://mlflow:5000")
    client = MlflowClient()

    log.info("=== REGISTER BEST MODEL ===")
    log.info(f"Experiment: {EXPERIMENT_NAME}")
    log.info(f"Selection metric: {args.metric} (descending)")
    log.info(f"Excluded run-name patterns: {args.exclude}")

    best = find_best_run(client, EXPERIMENT_NAME, args.metric, args.exclude)
    log.info("")
    log.info(f"BEST RUN: {best['run_name']}  (id={best['run_id']})")
    log.info(f"  {args.metric} = {best['metrics'].get(args.metric):.4f}")
    log.info(f"  recall_at_10 = {best['metrics'].get('recall_at_10'):.4f}")
    log.info(f"  mrr_at_10    = {best['metrics'].get('mrr_at_10'):.4f}")
    log.info(f"  embedding_model = {best['params'].get('embedding_model')}")
    log.info(f"  chunk_size = {best['params'].get('chunk_size')}")

    snapshot = build_snapshot(best)
    log.info("")
    log.info("--- system_snapshot.yaml ---")
    snapshot_yaml = yaml.dump(snapshot, sort_keys=False, allow_unicode=True)
    for line in snapshot_yaml.splitlines():
        log.info(f"  {line}")

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"register_{args.model_name}") as reg_run:
        mlflow.set_tag("phase", "stage_3_registry")
        mlflow.set_tag("registry_action", "register")
        mlflow.set_tag("source_run_id", best["run_id"])
        mlflow.log_params({k: v for k, v in best["params"].items()})
        mlflow.log_metrics({k: float(v) for k, v in best["metrics"].items()
                            if isinstance(v, (int, float))})

        with tempfile.TemporaryDirectory() as tmp:
            snap_path = Path(tmp) / SNAPSHOT_FILENAME
            snap_path.write_text(snapshot_yaml, encoding="utf-8")
            mlflow.log_artifact(str(snap_path), artifact_path="snapshot")

            json_path = Path(tmp) / "system_snapshot.json"
            json_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False))
            mlflow.log_artifact(str(json_path), artifact_path="snapshot")

        artifact_uri = f"runs:/{reg_run.info.run_id}/snapshot"
        log.info("")
        log.info(f"Snapshot logged at: {artifact_uri}")

        try:
            client.create_registered_model(args.model_name)
            log.info(f"Created new registered model: {args.model_name}")
        except Exception:
            log.info(f"Registered model '{args.model_name}' already exists, creating new version")

        mv = client.create_model_version(
            name=args.model_name,
            source=artifact_uri,
            run_id=reg_run.info.run_id,
            description=(
                f"System snapshot for retrieval configuration. "
                f"Source run: {best['run_name']} ({best['run_id']}). "
                f"Selection metric: {args.metric}={best['metrics'].get(args.metric):.4f}"
            ),
        )
        log.info(f"Created model version: {args.model_name} v{mv.version}")

        client.set_model_version_tag(args.model_name, mv.version, "embedding_model",
                                     best["params"].get("embedding_model", "n/a"))
        client.set_model_version_tag(args.model_name, mv.version, "chunk_size",
                                     str(best["params"].get("chunk_size", "n/a")))
        client.set_model_version_tag(args.model_name, mv.version, "selection_metric",
                                     args.metric)
        client.set_model_version_tag(args.model_name, mv.version,
                                     f"metric_{args.metric}",
                                     f"{best['metrics'].get(args.metric):.4f}")

        if args.stage != "None":
            client.transition_model_version_stage(
                name=args.model_name,
                version=mv.version,
                stage=args.stage,
                archive_existing_versions=True,
            )
            log.info(f"Transitioned {args.model_name} v{mv.version} to '{args.stage}'")

    log.info("")
    log.info("=== DONE ===")
    log.info(f"View in MLflow UI: http://localhost:5001/#/models/{args.model_name}")


if __name__ == "__main__":
    main()
