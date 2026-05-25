"""
Smoke-тест: проверяет, что запущенная инфраструктура функционирует.

Тест не запускает Docker сам — он предполагает, что стек уже поднят
(локально через `make up` или в CI через docker compose action).

Что проверяет:
    - GET /health — backend жив
    - GET /health/services — все зависимости (S3, Qdrant, MLflow) отвечают
    - POST /search — retrieval работает на дефолтном запросе

LLM (Ollama / OpenAI) НЕ проверяется: smoke-тест должен работать
в окружениях без LLM-провайдера (например, в GitHub Actions).
Полная проверка /chat выполняется отдельно в integration-тестах.

Запуск:
    pytest tests/test_smoke.py
    BACKEND_URL=http://localhost:8000 pytest tests/test_smoke.py
"""
import os

import httpx
import pytest

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
TIMEOUT = float(os.getenv("SMOKE_TIMEOUT", "30"))


@pytest.fixture(scope="module")
def client():
    return httpx.Client(base_url=BACKEND_URL, timeout=TIMEOUT)


def test_root_responds(client):
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "mlops-books-rag"


def test_health_liveness(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_services_all_up(client):
    """Проверяем, что все внешние зависимости backend-а отвечают."""
    r = client.get("/health/services")
    assert r.status_code == 200
    data = r.json()
    assert "services" in data
    # Все три ключевые зависимости должны присутствовать
    for svc in ("s3", "qdrant", "mlflow"):
        assert svc in data["services"], f"missing service {svc} in /health"
        assert data["services"][svc]["status"] == "ok", \
            f"service {svc} not ok: {data['services'][svc]}"


def test_search_endpoint_works(client):
    """Семантический поиск возвращает релевантные чанки на детерминированный запрос."""
    r = client.post("/search", json={"query": "monster confronts creator", "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert "hits" in data
    assert len(data["hits"]) > 0, "no hits returned"
    # Любой hit должен иметь обязательные поля контракта
    h = data["hits"][0]
    for field in ("score", "book_id", "title", "author", "chunk_idx", "text"):
        assert field in h, f"missing field {field}"
    # Score должен быть в диапазоне (-1, 1)
    assert -1.0 <= h["score"] <= 1.0


def test_search_validates_input(client):
    """Пустой запрос — ошибка валидации Pydantic (422)."""
    r = client.post("/search", json={"query": "", "top_k": 5})
    assert r.status_code == 422


def test_search_top_k_limit(client):
    """top_k > 20 запрещён схемой."""
    r = client.post("/search", json={"query": "anything", "top_k": 100})
    assert r.status_code == 422
