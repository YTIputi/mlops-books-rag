from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

http_requests_total = Counter(
    "http_requests_total",
    "Number of HTTP requests received by endpoint and status",
    labelnames=("endpoint", "method", "status"),
)

http_request_duration_seconds = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency by endpoint",
    labelnames=("endpoint", "method"),
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0),
)

rag_stage_duration_seconds = Histogram(
    "rag_stage_duration_seconds",
    "Duration of each RAG pipeline stage in seconds",
    labelnames=("stage",),  # stage ∈ {retrieval, reranker, llm}
    buckets=(0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0),
)

rag_pipeline_total = Counter(
    "rag_pipeline_total",
    "Number of RAG pipeline invocations by configuration",
    labelnames=("used_reranker",),  # "true" / "false"
)

model_loaded = Gauge(
    "model_loaded",
    "1 if the model is loaded in memory, else 0",
    labelnames=("model_name", "model_kind"),
)


def metrics_response():
    """Возвращает (body, content_type) для /metrics endpoint."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def record_rag_stage(stage: str, duration_s: float):
    """Записать задержку стадии RAG-конвейера."""
    rag_stage_duration_seconds.labels(stage=stage).observe(duration_s)


def record_rag_invocation(used_reranker: bool):
    """Записать факт вызова RAG-конвейера с заданной конфигурацией."""
    rag_pipeline_total.labels(used_reranker=str(used_reranker).lower()).inc()


def set_model_loaded(model_name: str, model_kind: str, loaded: bool):
    """Отметить факт загрузки модели в память."""
    model_loaded.labels(model_name=model_name, model_kind=model_kind).set(1.0 if loaded else 0.0)
