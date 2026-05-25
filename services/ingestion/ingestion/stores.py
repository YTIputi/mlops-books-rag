import json
import logging

import boto3
import numpy as np
from botocore.client import Config
from botocore.exceptions import ClientError
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from .config import settings

log = logging.getLogger(__name__)


class S3Store:
    """Клиент для bucket-ов `books` (исходники) и `chunks` (чанки)."""

    def __init__(self):
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )

    def get_book(self, key: str) -> bytes | None:
        try:
            r = self.client.get_object(Bucket=settings.s3_bucket_books, Key=key)
            return r["Body"].read()
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404"):
                return None
            raise

    def put_book(self, key: str, body: bytes) -> str:
        r = self.client.put_object(
            Bucket=settings.s3_bucket_books,
            Key=key,
            Body=body,
            ContentType="application/epub+zip",
        )
        version = r.get("VersionId", "null")
        log.info(f"  Saved s3://{settings.s3_bucket_books}/{key} (version={version})")
        return version

    def put_chunks(self, book_id: int, records: list[dict]) -> str:
        """Сохраняет чанки одной книги как JSONL в versioned bucket."""
        key = f"{book_id}/chunks.jsonl"
        body = "\n".join(json.dumps(r, ensure_ascii=False) for r in records).encode("utf-8")
        r = self.client.put_object(
            Bucket=settings.s3_bucket_chunks,
            Key=key,
            Body=body,
            ContentType="application/jsonl",
        )
        version = r.get("VersionId", "null")
        log.info(
            f"  Saved {len(records)} chunks to "
            f"s3://{settings.s3_bucket_chunks}/{key} (version={version})"
        )
        return version


class QdrantStore:
    """Клиент Qdrant с методами для (пере)индексации книг."""

    def __init__(self):
        self.client = QdrantClient(url=settings.qdrant_url, timeout=30.0)
        self.collection = settings.qdrant_collection

    def ensure_collection(self, dim: int) -> None:
        """Создаёт коллекцию, если её нет. Cosine distance — для нормализованных эмбеддингов."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection in existing:
            log.info(f"Qdrant collection '{self.collection}' уже существует")
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qmodels.VectorParams(
                size=dim,
                distance=qmodels.Distance.COSINE,
            ),
        )
        log.info(f"Создана коллекция '{self.collection}' (dim={dim})")

    def upsert_chunks(
        self,
        book_id: int,
        records: list[dict],
        embeddings: np.ndarray,
    ) -> None:
        """
        Идемпотентная индексация чанков одной книги:
        сначала удаляются все её предыдущие точки, затем заливаются новые.
        Это позволяет безопасно перезапускать ингестию.
        """
        self.client.delete(
            collection_name=self.collection,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(
                        key="book_id",
                        match=qmodels.MatchValue(value=book_id),
                    )]
                )
            ),
        )

        points = [
            qmodels.PointStruct(
                id=int(book_id * 1_000_000 + rec["chunk_idx"]),
                vector=emb.tolist(),
                payload={
                    "book_id": rec["book_id"],
                    "title": rec["title"],
                    "author": rec["author"],
                    "chunk_idx": rec["chunk_idx"],
                    "text": rec["text"],
                },
            )
            for rec, emb in zip(records, embeddings)
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        log.info(f"  Upserted {len(points)} points → Qdrant '{self.collection}'")
