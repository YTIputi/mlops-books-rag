# MLOps Books RAG

Курсовой проект: демонстрация MLOps-практик для поддержки и интеграции
нескольких ML-моделей в единой системе на примере мульти-модельной
RAG-системы для работы с книгами.

## Стек

| Слой | Сервис | Назначение |
|---|---|---|
| Объектное хранилище | **MinIO** (S3-compat) | книги, чанки, артефакты MLflow; включено версионирование |
| Векторная БД | **Qdrant** | поиск по эмбеддингам |
| Метаданные | **PostgreSQL** | backend store для MLflow |
| Трекинг ML | **MLflow** | эксперименты + Model Registry |
| API | **FastAPI** | backend |
| UI | **Streamlit** | frontend |

## Дорожная карта

| Этап | Что добавляется | Какую MLOps-практику демонстрирует |
|---|---|---|
| **0 (готово)** | docker-compose со всеми сервисами, health-check | контейнеризация (теор. 2.3.3) |
| 1 | парсинг EPUB → чанки → эмбеддинги → Qdrant | data pipeline, версионирование данных в S3 |
| 2 | /search, /chat (LLM), eval-набор | мульти-модель: эмбеддер + LLM |
| 3 | серия экспериментов в MLflow | трекинг, воспроизводимость (теор. 6) |
| 4 | реранкер + Model Registry + системные «снапшоты» | мульти-модельная координация (теор. 3) |
| 5 | CI/CD pipeline | автоматизация (теор. 2.2, 2.3.3) |
| 6 | Prometheus + Grafana | мониторинг (теор. 2.2, 2.3.4) |

## Запуск

```bash
cp .env.example .env       # отредактируй, если нужно (LLM появится с Этапа 2)
make up                    # docker compose up -d --build
make ps                    # проверить, что все сервисы Up
make health                # проверка зависимостей через backend
```

Первый запуск — ~3–5 минут на сборку образов и скачивание базовых.

## Web UIs

| Сервис | URL | Логин/пароль |
|---|---|---|
| Frontend | http://localhost:8501 | — |
| Backend (Swagger) | http://localhost:8000/docs | — |
| MinIO Console | http://localhost:9001 | `minioadmin` / `minioadmin` |
| Qdrant Dashboard | http://localhost:6333/dashboard | — |
| MLflow UI | http://localhost:5000 | — |

## Проверка Этапа 0

После `make up` открой http://localhost:8501 — на дашборде должно быть **All services OK**.
Если какой-то сервис в состоянии `error` — `make logs` и смотри.

## Структура

```
mlops-books-rag/
├── docker-compose.yml
├── Makefile
├── .env.example
├── services/
│   ├── backend/          # FastAPI
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── app/
│   │       ├── main.py
│   │       ├── config.py
│   │       └── health.py
│   ├── frontend/         # Streamlit
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── app.py
│   └── mlflow/
│       └── Dockerfile
├── data/                 # локальные книги (gitignored)
├── eval/                 # eval-наборы для Этапа 3
└── notebooks/            # эксперименты
```
