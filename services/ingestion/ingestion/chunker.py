def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    """
    Разбивает текст на перекрывающиеся чанки длиной примерно chunk_size символов.
    Точка разбиения выбирается из приоритетного списка разделителей в пределах
    второй половины окна, что позволяет избежать разрезания посреди слова.
    """
    if not text:
        return []
    text_len = len(text)
    if text_len <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    separators = ["\n\n", ". ", "\n", " "]

    while start < text_len:
        end = start + chunk_size

        if end >= text_len:
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        min_break = start + chunk_size // 2
        break_point = -1
        for sep in separators:
            bp = text.rfind(sep, min_break, end)
            if bp != -1:
                break_point = bp + len(sep)
                break
        if break_point == -1:
            break_point = end

        chunk = text[start:break_point].strip()
        if chunk:
            chunks.append(chunk)

        next_start = break_point - overlap
        start = next_start if next_start > start else break_point

    return chunks
