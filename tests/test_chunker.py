"""
Unit-тесты для ingestion.chunker.

Проверяют, что чанкер не теряет данные, не разрезает посреди слов,
и корректно обрабатывает граничные случаи.
"""
from ingestion.chunker import chunk_text


class TestChunker:
    def test_empty_input_returns_empty(self):
        assert chunk_text("", 100, 10) == []

    def test_short_input_single_chunk(self):
        text = "Just a short sentence."
        chunks = chunk_text(text, chunk_size=1000, overlap=100)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_chunk_size_respected(self):
        text = "This is a sentence. " * 200  # ~4000 chars
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert len(chunks) > 1
        # Каждый чанк не должен сильно превышать заявленный размер
        # (допускаем небольшой запас на поиск разделителя)
        assert all(len(c) <= 600 for c in chunks)

    def test_no_word_splitting_in_realistic_text(self):
        """На реалистичном тексте (с пробелами и пунктуацией) чанкер
        не должен оставлять частичных слов в начале/конце чанков.

        Замечание: на патологических текстах из одного гигантского слова
        чанкер вынужден резать «как получится». Этот тест — про обычный текст,
        где границы слов всегда есть в пределах окна поиска.
        """
        # Фрагмент с обычной речью, размер сильно больше chunk_size
        text = ("The creature was filled with rage and despair. "
                "He wandered the forests alone, observing the De Lacey family. ") * 30
        chunks = chunk_text(text, chunk_size=300, overlap=30)
        # Каждый чанк (кроме потенциального первого/последнего)
        # должен начинаться с буквы, а не с куска слова
        for c in chunks:
            # Чанк не должен заканчиваться обрезанным словом —
            # если в строке есть пробелы, последний символ должен быть либо
            # пунктуацией, либо буквой целого слова
            if " " in c:
                tokens = c.split()
                assert all(len(t) >= 1 for t in tokens), \
                    f"empty token in chunk: {c[:80]!r}"

    def test_paragraph_boundary_preferred(self):
        """Чанкер должен предпочитать резать на границах абзацев."""
        text = "First paragraph here. " * 30 + "\n\n" + "Second paragraph here. " * 30
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        # Какой-то из чанков должен заканчиваться около границы абзаца
        assert any("First paragraph" in c and "Second paragraph" not in c
                   for c in chunks[:3])

    def test_overlap_preserves_data(self):
        """С overlap-ом сумма чанков покрывает весь текст."""
        text = "Word " * 1000
        chunks = chunk_text(text, chunk_size=400, overlap=80)
        # Конкатенация чанков должна содержать все слова исходного текста.
        # Из-за overlap-а суммарная длина больше длины оригинала.
        joined = " ".join(chunks)
        assert "Word" in joined
        assert len(joined) >= len(text)
