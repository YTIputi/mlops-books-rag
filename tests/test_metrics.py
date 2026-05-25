"""
Unit-тесты для experiments.metrics.

Эти тесты гарантируют корректность расчёта retrieval-метрик.
Они выполняются в рамках CI на каждый push без необходимости
поднимать инфраструктуру.
"""
import pytest
from experiments.metrics import aggregate_metrics, precision_at_k, recall_at_k, reciprocal_rank_at_k

# ============================================================================
# recall@k
# ============================================================================

class TestRecallAtK:
    def test_first_position_match(self):
        retrieved = [(1, 7), (1, 5), (2, 3)]
        relevant = {(1, 7)}
        assert recall_at_k(retrieved, relevant, k=1) == 1.0

    def test_no_match_in_top_k(self):
        retrieved = [(1, 5), (2, 3)]
        relevant = {(1, 7)}
        assert recall_at_k(retrieved, relevant, k=2) == 0.0

    def test_match_in_second_position(self):
        retrieved = [(1, 5), (1, 7), (2, 3)]
        relevant = {(1, 7)}
        assert recall_at_k(retrieved, relevant, k=1) == 0.0
        assert recall_at_k(retrieved, relevant, k=2) == 1.0

    def test_empty_relevant_returns_zero(self):
        assert recall_at_k([(1, 5)], set(), k=5) == 0.0

    def test_multiple_relevant_any_match_counts(self):
        retrieved = [(1, 5), (1, 7)]
        relevant = {(1, 7), (3, 11), (4, 22)}
        assert recall_at_k(retrieved, relevant, k=2) == 1.0


# ============================================================================
# reciprocal_rank_at_k (basis for MRR)
# ============================================================================

class TestReciprocalRank:
    def test_first_position(self):
        assert reciprocal_rank_at_k([(1, 7)], {(1, 7)}, k=10) == 1.0

    def test_second_position(self):
        retrieved = [(1, 5), (1, 7)]
        assert reciprocal_rank_at_k(retrieved, {(1, 7)}, k=10) == 0.5

    def test_third_position(self):
        retrieved = [(1, 5), (2, 3), (1, 7)]
        assert abs(reciprocal_rank_at_k(retrieved, {(1, 7)}, k=10) - 1.0/3.0) < 1e-9

    def test_no_match_returns_zero(self):
        retrieved = [(1, 5), (2, 3)]
        assert reciprocal_rank_at_k(retrieved, {(1, 7)}, k=10) == 0.0

    def test_only_first_match_counts(self):
        retrieved = [(1, 7), (3, 11)]
        relevant = {(1, 7), (3, 11)}
        # Должен взять reciprocal rank ПЕРВОГО совпадения
        assert reciprocal_rank_at_k(retrieved, relevant, k=10) == 1.0

    def test_truncated_by_k(self):
        retrieved = [(1, 5), (1, 7)]
        # Совпадение есть, но за пределами k
        assert reciprocal_rank_at_k(retrieved, {(1, 7)}, k=1) == 0.0


# ============================================================================
# precision@k
# ============================================================================

class TestPrecisionAtK:
    def test_one_hit_in_four(self):
        retrieved = [(1, 5), (1, 7), (2, 3), (1, 9)]
        assert precision_at_k(retrieved, {(1, 7)}, k=4) == 0.25

    def test_all_relevant(self):
        retrieved = [(1, 7), (1, 8)]
        assert precision_at_k(retrieved, {(1, 7), (1, 8)}, k=2) == 1.0

    def test_zero_k_returns_zero(self):
        assert precision_at_k([(1, 7)], {(1, 7)}, k=0) == 0.0


# ============================================================================
# aggregate_metrics — комплексный тест
# ============================================================================

class TestAggregateMetrics:
    def test_two_queries_averaging(self):
        per_query = [
            {
                "recall_at_1": 1.0, "rr_at_1": 1.0, "precision_at_1": 1.0,
                "recall_at_3": 1.0, "rr_at_3": 1.0, "precision_at_3": 0.33,
                "recall_at_5": 1.0, "rr_at_5": 1.0, "precision_at_5": 0.2,
                "recall_at_10": 1.0, "rr_at_10": 1.0, "precision_at_10": 0.1,
                "latency_ms": 100.0,
            },
            {
                "recall_at_1": 0.0, "rr_at_1": 0.0, "precision_at_1": 0.0,
                "recall_at_3": 0.0, "rr_at_3": 0.0, "precision_at_3": 0.0,
                "recall_at_5": 0.0, "rr_at_5": 0.0, "precision_at_5": 0.0,
                "recall_at_10": 1.0, "rr_at_10": 0.1, "precision_at_10": 0.1,
                "latency_ms": 50.0,
            },
        ]
        agg = aggregate_metrics(per_query, k_values=(1, 3, 5, 10))
        assert agg["recall_at_5"] == 0.5
        assert agg["recall_at_10"] == 1.0
        assert agg["mrr_at_5"] == 0.5
        assert agg["mrr_at_10"] == 0.55
        assert agg["latency_ms_p50"] == 75.0  # медиана из [50, 100]

    def test_empty_input_returns_empty(self):
        assert aggregate_metrics([], k_values=(5,)) == {}
