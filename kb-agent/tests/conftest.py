from pathlib import Path

import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore
from kb.tools import KnowledgeTools


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    (root / "Страви").mkdir(parents=True)
    (root / "Страви" / "Суп.md").write_text(
        '---\ntags: [soup, dish]\nsource: "https://example.org/soup"\nupdated: "2026-12-30"\n---\n'
        '# Суп\n\n## Інгредієнти\n\nКартопля, морква та вода.\n\n'
        '## Приготування\n\nВари овочі до м’якості. Посилання [[Варіння]].\n',
        encoding="utf-8",
    )
    (root / "Страви" / "Салат.md").write_text(
        '---\ntags: [salad]\nsource: "https://example.org/salad"\nupdated: "2026-12-30"\n---\n'
        '# Салат\n\n## Інгредієнти\n\nОгірок, помідор і перець.\n',
        encoding="utf-8",
    )
    return root


@pytest.fixture
def store():
    client = chromadb.EphemeralClient()
    return KnowledgeStore(HashEmbedder(), "test_kb", client=client)


@pytest.fixture
def tools(vault, store):
    index_vault(vault, store, chunk_chars=400)
    return KnowledgeTools(store, vault, top_k=4, max_distance=1.2)
