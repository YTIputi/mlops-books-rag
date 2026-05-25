.PHONY: up down logs ps health clean rebuild backend-rebuild ingest ingest-quick ingest-all verify test-search test-chat verify-eval inspect-eval exp-build exp-baseline exp-topk-3 exp-topk-5 exp-chunk-500 exp-chunk-1500 exp-all register-best exp-no-reranker exp-reranker exp-reranker-pair lint test-unit test-smoke ci-local load-test

# ---------- main lifecycle ----------
up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

ps:
	docker compose ps

clean:
	docker compose down -v

rebuild:
	docker compose build --no-cache

backend-rebuild:
	# Перебилд только backend (для смены reranker и т.п.)
	docker compose build backend
	docker compose up -d backend

# ---------- diagnostics ----------
health:
	@curl -s http://localhost:8000/health/services | python3 -m json.tool

verify:
	@echo "=== Qdrant collection: book_chunks ==="
	@curl -s http://localhost:6333/collections/book_chunks | python3 -m json.tool || echo "(коллекция ещё не создана — запусти make ingest)"

# ---------- API smoke tests ----------
test-search:
	@curl -sX POST http://localhost:8000/search \
	  -H "Content-Type: application/json" \
	  -d '{"query":"monster confronts creator","top_k":3}' | python3 -m json.tool

test-chat:
	@curl -sX POST http://localhost:8000/chat \
	  -H "Content-Type: application/json" \
	  -d '{"query":"What does Mr Darcy think of Elizabeth at the ball?","top_k":5}' | python3 -m json.tool

# ---------- evaluation ----------
verify-eval:
	# sanity-check eval-набора: проверка, что baseline retrieval находит правильные чанки
	docker compose run --rm ingestion python -m evaluation.verify_eval

inspect-eval:
	# выводит фактические top-10 чанки для каждого вопроса — для ручной правки ground truth
	docker compose run --rm ingestion python -m evaluation.inspect_eval

# ---------- experiments (Stage 3) ----------
exp-build:
	docker compose --profile jobs build experiments

exp-baseline:
	# Baseline: MiniLM-L6 + chunk_size=1000 + overlap=100 + top_k=10
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.run_experiment \
	    --run-name baseline_minilm_1000_100 \
	    --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
	    --chunk-size 1000 --chunk-overlap 100 --top-k 10 \
	    --tag varies=none --tag note=baseline

# --- top_k variations (без переиндексации — быстрые) ---
exp-topk-3:
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.run_experiment \
	    --run-name topk_3 --skip-reindex \
	    --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
	    --chunk-size 1000 --chunk-overlap 100 --top-k 3 \
	    --tag varies=top_k

exp-topk-5:
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.run_experiment \
	    --run-name topk_5 --skip-reindex \
	    --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
	    --chunk-size 1000 --chunk-overlap 100 --top-k 5 \
	    --tag varies=top_k

# --- chunk_size variations (с переиндексацией) ---
exp-chunk-500:
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.run_experiment \
	    --run-name chunk_500 \
	    --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
	    --chunk-size 500 --chunk-overlap 50 --top-k 10 \
	    --tag varies=chunk_size

exp-chunk-1500:
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.run_experiment \
	    --run-name chunk_1500 \
	    --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
	    --chunk-size 1500 --chunk-overlap 150 --top-k 10 \
	    --tag varies=chunk_size

# --- run the whole series ---
exp-all: exp-baseline exp-topk-3 exp-topk-5 exp-chunk-500 exp-chunk-1500
	@echo ""
	@echo "=== ALL EXPERIMENTS DONE ==="
	@echo "Open MLflow: http://localhost:5001"

# --- registry: regiter the best run as `books-rag-retrieval-prod` Production ---
register-best:
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.register_best_model \
	    --metric recall_at_5 \
	    --model-name books-rag-retrieval-prod \
	    --stage Production

# ---------- Stage 4 experiments: reranker on / off ----------
exp-no-reranker:
	# Контрольный запуск без реранкера (две стадии: retrieval + LLM)
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.run_experiment \
	    --run-name s4_no_reranker --skip-reindex \
	    --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
	    --chunk-size 1000 --chunk-overlap 100 --top-k 5 \
	    --tag stage=4 --tag varies=reranker --tag reranker=off

exp-reranker:
	# Эксперимент С реранкером (три стадии: retrieval-20 + reranker → top-5 + LLM)
	docker compose --profile jobs run --rm experiments \
	  python -m experiments.run_experiment \
	    --run-name s4_with_reranker --skip-reindex \
	    --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
	    --chunk-size 1000 --chunk-overlap 100 --top-k 5 \
	    --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
	    --rerank-top-n 20 \
	    --tag stage=4 --tag varies=reranker --tag reranker=on

exp-reranker-pair: exp-no-reranker exp-reranker
	@echo ""
	@echo "=== STAGE 4 COMPARISON DONE ==="
	@echo "Open MLflow and compare s4_no_reranker vs s4_with_reranker"
	@echo "  → http://localhost:5001"

# ---------- Stage 5: CI/CD ----------
# Эти цели позволяют запустить локально те же шаги, что выполняются в GitHub Actions.

lint:
	# Проверка стиля и неиспользуемых импортов через ruff (как в CI)
	@which ruff > /dev/null 2>&1 || pip install --user ruff==0.8.4
	ruff check .

test-unit:
	# Юнит-тесты (без поднятой инфраструктуры): metrics, chunker
	# PYTHONPATH задан явно, чтобы тесты находили experiments.metrics
	# и ingestion.chunker независимо от настроек pytest.
	@which pytest > /dev/null 2>&1 || pip install --user pytest==8.3.4 httpx==0.28.1
	PYTHONPATH=services/experiments:services/ingestion pytest tests/test_metrics.py tests/test_chunker.py

test-smoke:
	# Smoke-тест: проверяет /health/services и /search на запущенном backend.
	# Перед запуском убедись: docker compose up -d, корпус проиндексирован.
	@which pytest > /dev/null 2>&1 || pip install --user pytest==8.3.4 httpx==0.28.1
	BACKEND_URL=http://localhost:8000 pytest tests/test_smoke.py

ci-local: lint test-unit
	@echo ""
	@echo "=== local CI passed (lint + unit tests) ==="
	@echo "For full CI also run: make up && make ingest-quick && make test-smoke"

# ---------- Stage 6: monitoring ----------
load-test:
	# Простая нагрузка для генерации данных в дашборде Grafana.
	# 30 запросов /search подряд — генерирует временные ряды,
	# чтобы дашборд показывал что-то осмысленное.
	@for i in $$(seq 1 30); do \
	  curl -s -X POST http://localhost:8000/search \
	    -H "Content-Type: application/json" \
	    -d '{"query":"monster confronts creator","top_k":5}' > /dev/null; \
	  echo "request $$i done"; \
	  sleep 0.3; \
	done
	@echo "=== 30 requests sent. Open Grafana: http://localhost:3000 ==="

# ---------- ingestion ----------
ingest-quick:
	# 3 коротких книги — быстрая проверка end-to-end (~2-3 минуты)
	docker compose run --rm ingestion python -m ingestion.run --limit 3

ingest:
	# 5 книг — стандартный сценарий
	docker compose run --rm ingestion python -m ingestion.run --limit 5

ingest-all:
	# Весь дефолтный список (20 книг, ~10-15 минут)
	docker compose run --rm ingestion python -m ingestion.run
