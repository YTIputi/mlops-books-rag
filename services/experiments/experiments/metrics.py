from __future__ import annotations

import statistics
from typing import Iterable


def recall_at_k(retrieved: list[tuple[int, int]],
                relevant: set[tuple[int, int]],
                k: int) -> float:
    """
    Бинарный recall@k: 1 если хотя бы один релевантный чанк есть в top-k, иначе 0.
    Это стандартное определение для информационного поиска, когда нас в первую
    очередь интересует, нашёлся ли вообще релевантный документ.
    """
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    return 1.0 if any(item in relevant for item in top_k) else 0.0


def reciprocal_rank_at_k(retrieved: list[tuple[int, int]],
                         relevant: set[tuple[int, int]],
                         k: int) -> float:
    """
    Reciprocal rank@k: 1/rank первого релевантного чанка в top-k, либо 0.
    Среднее значение по всем запросам даёт MRR@k.
    """
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def precision_at_k(retrieved: list[tuple[int, int]],
                   relevant: set[tuple[int, int]],
                   k: int) -> float:
    """Precision@k: доля релевантных среди top-k."""
    if k == 0:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def aggregate_metrics(per_query: list[dict], k_values: Iterable[int] = (1, 3, 5, 10)) -> dict:
    """
    Из списка per-query результатов считает агрегированные метрики:
      - recall@k для каждого k
      - MRR@k для каждого k
      - precision@k для каждого k
      - latency_ms_mean, latency_ms_p50, latency_ms_p95
    """
    n = len(per_query)
    if n == 0:
        return {}

    out = {}
    for k in k_values:
        out[f"recall_at_{k}"] = sum(q[f"recall_at_{k}"] for q in per_query) / n
        out[f"mrr_at_{k}"] = sum(q[f"rr_at_{k}"] for q in per_query) / n
        out[f"precision_at_{k}"] = sum(q[f"precision_at_{k}"] for q in per_query) / n

    latencies = [q["latency_ms"] for q in per_query]
    out["latency_ms_mean"] = statistics.mean(latencies)
    out["latency_ms_p50"] = statistics.median(latencies)
    if n >= 2:
        sorted_lat = sorted(latencies)
        p95_idx = max(0, min(n - 1, int(0.95 * n) - 1))
        out["latency_ms_p95"] = sorted_lat[p95_idx]
    else:
        out["latency_ms_p95"] = latencies[0]

    return out
