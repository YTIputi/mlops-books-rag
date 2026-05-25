import logging
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO

import httpx

from .config import settings
from .stores import S3Store

log = logging.getLogger(__name__)


def _gutenberg_epub_url(book_id: int) -> str:
    return f"{settings.gutenberg_base_url}/cache/epub/{book_id}/pg{book_id}.epub"


def _extract_metadata(epub_bytes: bytes) -> tuple[str, str]:
    """Quickly extract <dc:title> and <dc:creator> from the EPUB's OPF file."""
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


def download_book(book_id: int, s3: S3Store) -> tuple[bytes, str, str]:
    """
    Download (or retrieve from cache) the EPUB for a given Gutenberg book ID.
    Returns (epub_bytes, title, author).
    """
    s3_key = f"{book_id}.epub"

    cached = s3.get_book(s3_key)
    if cached is not None:
        log.info(f"  Cache hit: book {book_id} retrieved from S3")
        title, author = _extract_metadata(cached)
        return cached, title, author

    url = _gutenberg_epub_url(book_id)
    log.info(f"  Cache miss, downloading {url}")
    r = httpx.get(url, timeout=60.0, follow_redirects=True)
    r.raise_for_status()
    epub_bytes = r.content
    log.info(f"  Downloaded {len(epub_bytes):,} bytes")

    s3.put_book(s3_key, epub_bytes)

    title, author = _extract_metadata(epub_bytes)
    return epub_bytes, title, author
