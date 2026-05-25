import argparse
import logging
import sys
import time
import traceback

from .chunker import chunk_text
from .config import settings
from .download import download_book
from .embedder import Embedder
from .parser import epub_to_text
from .stores import QdrantStore, S3Store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


DEFAULT_BOOK_IDS = [
    1342,   # Pride and Prejudice — Austen
    84,     # Frankenstein — Shelley
    11,     # Alice's Adventures in Wonderland — Carroll
    1661,   # The Adventures of Sherlock Holmes — Doyle
    345,    # Dracula — Stoker
    174,    # The Picture of Dorian Gray — Wilde
    98,     # A Tale of Two Cities — Dickens
    1400,   # Great Expectations — Dickens
    35,     # The Time Machine — Wells
    36,     # The War of the Worlds — Wells
    768,    # Wuthering Heights — E. Brontë
    1260,   # Jane Eyre — C. Brontë
    76,     # Adventures of Huckleberry Finn — Twain
    219,    # Heart of Darkness — Conrad
    43,     # Strange Case of Dr Jekyll and Mr Hyde — Stevenson
    120,    # Treasure Island — Stevenson
    103,    # Around the World in Eighty Days — Verne
    74,     # The Adventures of Tom Sawyer — Twain
    158,    # Emma — Austen
    1184,   # The Count of Monte Cristo — Dumas
]


def parse_args():
    p = argparse.ArgumentParser(description="Ingest English classics into the RAG system")
    p.add_argument("--books", type=str, default=None,
                   help="CSV of Gutenberg book IDs (overrides default list)")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit count of books taken from default list")
    p.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    return p.parse_args()


def main():
    args = parse_args()

    if args.books:
        book_ids = [int(x.strip()) for x in args.books.split(",") if x.strip()]
    else:
        book_ids = DEFAULT_BOOK_IDS[: args.limit] if args.limit else DEFAULT_BOOK_IDS

    log.info("=== INGESTION PIPELINE START ===")
    log.info(f"Books to process: {len(book_ids)}")
    log.info(f"Chunk size = {args.chunk_size}, overlap = {args.chunk_overlap}")
    log.info(f"Embedding model = {settings.embedding_model}")

    s3 = S3Store()
    qdrant = QdrantStore()
    embedder = Embedder()
    qdrant.ensure_collection(dim=embedder.dim)

    total_chunks = 0
    success = 0
    failed = 0
    t0 = time.time()

    for i, book_id in enumerate(book_ids, 1):
        log.info(f"--- [{i}/{len(book_ids)}] Book {book_id} ---")
        try:
            epub_bytes, title, author = download_book(book_id, s3)
            text = epub_to_text(epub_bytes)
            log.info(f"  Parsed: {len(text):,} chars — '{title}' by {author}")
            chunks = chunk_text(text, chunk_size=args.chunk_size, overlap=args.chunk_overlap)
            log.info(f"  Chunked: {len(chunks)} chunks")
            if not chunks:
                log.warning("  No chunks produced, skipping")
                failed += 1
                continue
            embeddings = embedder.encode(chunks)
            log.info(f"  Embedded: shape={embeddings.shape}")

            chunk_records = [
                {
                    "book_id": book_id,
                    "title": title,
                    "author": author,
                    "chunk_idx": idx,
                    "text": chunk,
                }
                for idx, chunk in enumerate(chunks)
            ]
            s3.put_chunks(book_id, chunk_records)

            qdrant.upsert_chunks(book_id, chunk_records, embeddings)

            total_chunks += len(chunks)
            success += 1

        except Exception as e:
            log.error(f"  FAILED: {e}")
            log.debug(traceback.format_exc())
            failed += 1
            continue

    elapsed = time.time() - t0
    log.info("=" * 60)
    log.info(f"=== DONE in {elapsed:.1f}s ===")
    log.info(f"  Books succeeded: {success}/{len(book_ids)}")
    log.info(f"  Books failed:    {failed}")
    log.info(f"  Total chunks indexed: {total_chunks:,}")


if __name__ == "__main__":
    main()
