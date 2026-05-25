"""
Pytest configuration: добавляем services-директории в sys.path до collection,
чтобы тесты могли импортировать experiments.metrics и ingestion.chunker
напрямую.

Этот conftest нужен для случаев прямого запуска `pytest` без Makefile.
В Makefile дополнительно используется PYTHONPATH — на всякий случай,
если эта точка входа окажется ненадёжной в каком-то pytest-плагине.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Вставляем в начало, чтобы наши пакеты имели приоритет
for sub in ("services/experiments", "services/ingestion"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
