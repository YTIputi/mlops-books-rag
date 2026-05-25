import logging
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub

log = logging.getLogger(__name__)


def epub_to_text(epub_bytes: bytes) -> str:
    """
    Extract concatenated readable text from all chapters of an EPUB.
    ebooklib expects a file path, so we write to a temp file.
    """
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as f:
        f.write(epub_bytes)
        tmp_path = Path(f.name)

    try:
        book = epub.read_epub(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    parts: list[str] = []
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        lines = [ln.strip() for ln in text.splitlines()]
        text = "\n".join(ln for ln in lines if ln)
        if text:
            parts.append(text)
    return "\n\n".join(parts)
