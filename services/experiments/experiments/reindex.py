import logging
import time
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO

import boto3
from botocore.client import Config
from ingestion.chunker import chunk_text

from ingestion.parser import epub_to_text
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)


COLLECTION = "book_chunks"


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url="http://minio:9000",
        aws_access_key_id="minioadmin",
        aws_secret_access_key="minioadmin",
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )


def _extract_metadata(epub_bytes: bytes) -> tuple[str, str]:
    """Локальная копия — чтобы не тащить весь ingestion.download (который
    импортирует ingestion.stores → ingestion.config → pydantic_settings)."""
    try:
        with zipfile.ZipFile(BytesIO(epub_bytes)) as z:
            with z.open("META-INF/container.xml") as f:
                container = ET.parse(f)
            ns_c = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
            rootfile = container.find(".//c:rootfile", ns_c)
            if rootfile is None:
                return "Unknown", "Unknown"
            opf_path = rootfile.attrib.get("full-path", "")
            with z.open(opf_path) as f:
                opf = ET.parse(f)
            ns_dc = {"dc": "http://purl.org/dc/elements/1.1/"}
            title_el = opf.find(".//dc:title", ns_dc)
            author_el = opf.find(".//dc:creator", ns_dc)
            title = (title_el.text or "Unknown").strip() if title_el is not None else "Unknown"
            author = (author_el.text or "Unknown").strip() if author_el is not None else "Unknown"
            return title, author
    except Exception as e:
        log.warning(f"  Could not extract metadata: {e}")
        return "Unknown", "Unknown"


def list_books_in_s3() -> list[int]:
    """Возвращает список book_id, имеющихся в bucket `books`."""
    s3 = _s3_client()
    r = s3.list_objects_v2(Bucket="books")
    book_ids = []
    for obj in r.get("Contents", []):
        key = obj["Key"]
        if key.endswith(".epub"):
            try:
                book_ids.append(int(key.replace(".epub", "")))
            except ValueError:
                continue
    return sorted(book_ids)


def reindex(
    embedding_model_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> dict:
    """
    Полностью пересоздаёт коллекцию Qdrant под заданную конфигурацию.
    Возвращает статистику переиндексации (время, число чанков, dim).
    """
    t0 = time.time()
    log.info("=== REINDEX ===")
    log.info(f"  embedding_model = {embedding_model_name}")
    log.info(f"  chunk_size = {chunk_size}, chunk_overlap = {chunk_overlap}")

    t_model = time.time()
    model = SentenceTransformer(embedding_model_name)
    dim = model.get_sentence_embedding_dimension()
    model_load_s = time.time() - t_model
    log.info(f"  Loaded embedder in {model_load_s:.1f}s, dim = {dim}")

    qdrant = QdrantClient(url="http://qdrant:6333", timeout=60.0)
    if any(c.name == COLLECTION for c in qdrant.get_collections().collections):
        qdrant.delete_collection(COLLECTION)
        log.info("  Deleted existing collection")
    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
    )
    log.info(f"  Created collection (dim={dim})")

    book_ids = list_books_in_s3()
    log.info(f"  Books in S3: {book_ids}")

    s3 = _s3_client()
    total_chunks = 0
    for book_id in book_ids:
        body = s3.get_object(Bucket="books", Key=f"{book_id}.epub")["Body"].read()

        title, author = _extract_metadata(body)
        text = epub_to_text(body)

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
        log.info(f"  Book {book_id} '{title[:30]}': {len(chunks)} chunks")

        embeddings = model.encode(
            chunks,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        points = [
            qmodels.PointStruct(
                id=int(book_id * 1_000_000 + idx),
                vector=emb.tolist(),
                payload={
                    "book_id": book_id,
                    "title": title,
                    "author": author,
                    "chunk_idx": idx,
                    "text": chunk,
                },
            )
            for idx, (chunk, emb) in enumerate(zip(chunks, embeddings))
        ]
        qdrant.upsert(collection_name=COLLECTION, points=points, wait=True)
        total_chunks += len(chunks)

    total_s = time.time() - t0
    stats = {
        "reindex_total_s": total_s,
        "model_load_s": model_load_s,
        "embedding_dim": dim,
        "total_chunks": total_chunks,
        "books_count": len(book_ids),
    }
    log.info(f"=== REINDEX DONE in {total_s:.1f}s, {total_chunks} chunks total ===")
    return stats
