import logging
import time

from fastapi import FastAPI, HTTPException, Request, Response

from .health import router as health_router
from .llm import LLMError
from .metrics import http_request_duration_seconds, http_requests_total, metrics_response
from .rag import answer
from .retriever import search
from .schemas import ChatRequest, ChatResponse, SearchRequest, SearchResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = FastAPI(
    title="MLOps Books RAG — Backend",
    description="Курсовая работа: демонстрация MLOps-практик на мульти-модельной RAG-системе",
    version="0.6.0",
)

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    endpoint = request.url.path

    if endpoint == "/metrics":
        return await call_next(request)

    t0 = time.time()
    response = await call_next(request)
    duration = time.time() - t0

    method = request.method
    status = str(response.status_code)
    http_requests_total.labels(endpoint=endpoint, method=method, status=status).inc()
    http_request_duration_seconds.labels(endpoint=endpoint, method=method).observe(duration)

    return response


app.include_router(health_router)


@app.get("/")
def root():
    return {
        "name": "mlops-books-rag",
        "version": "0.6.0",
        "phase": 6,
        "endpoints": ["/health", "/health/services", "/search", "/chat",
                      "/metrics", "/docs"],
    }


@app.get("/metrics")
def metrics():
    """Prometheus exposition endpoint. Скрейпится Prometheus-сервисом."""
    body, content_type = metrics_response()
    return Response(content=body, media_type=content_type)


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest):
    """
    Семантический поиск без LLM. Полезен для:
      - быстрой проверки качества retrieval-стадии
      - eval-набора на Этапе 3 (recall@k, MRR — без затрат на LLM)
    """
    try:
        hits = search(req.query, top_k=req.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")
    return {"query": req.query, "hits": hits}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """
    Полный RAG-конвейер: retrieval → (reranker) → LLM.
    Поле use_reranker позволяет включить/отключить вторую стадию для A/B-тестов.
    """
    try:
        result = await answer(req.query, top_k=req.top_k, use_reranker=req.use_reranker)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG failed: {e}")
    return result
