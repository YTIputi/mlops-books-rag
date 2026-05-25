import boto3
import httpx
from botocore.client import Config
from fastapi import APIRouter
from qdrant_client import QdrantClient

from .config import settings

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
def liveness():
    """Простая проверка: процесс backend живой."""
    return {"status": "ok"}


@router.get("/services")
async def services_status():
    """Пингует внешние зависимости. Возвращает агрегированный статус."""
    statuses: dict = {}

    try:
        s3 = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )
        buckets = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
        statuses["s3"] = {"status": "ok", "buckets": buckets}
    except Exception as e:
        statuses["s3"] = {"status": "error", "error": str(e)}

    try:
        qd = QdrantClient(url=settings.qdrant_url, timeout=5.0)
        collections = [c.name for c in qd.get_collections().collections]
        statuses["qdrant"] = {"status": "ok", "collections": collections}
    except Exception as e:
        statuses["qdrant"] = {"status": "error", "error": str(e)}

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{settings.mlflow_uri}/health")
            ok = r.status_code == 200
            statuses["mlflow"] = {"status": "ok" if ok else "error", "code": r.status_code}
    except Exception as e:
        statuses["mlflow"] = {"status": "error", "error": str(e)}

    overall = "ok" if all(v["status"] == "ok" for v in statuses.values()) else "degraded"
    return {"overall": overall, "services": statuses}
