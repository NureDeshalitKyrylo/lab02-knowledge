from pathlib import Path

import pytest

from kb.chunker import chunk_note
from kb.indexer import index_vault
from kb.tools import KnowledgeTools
from kb.vault import parse_note, read_vault, resolve_note_path


def test_read_properties_and_wikilinks(vault):
    note = next(item for item in read_vault(vault) if item.title == "Суп")
    assert note.tags == ("soup", "dish")
    assert note.source.startswith("https://")
    assert note.links == ("Варіння",)


def test_read_note_rejects_path_outside_vault(vault):
    with pytest.raises(ValueError, match="outside"):
        resolve_note_path(vault, "../outside.md")


def test_chunker_keeps_heading_context(vault):
    note = parse_note(vault, vault / "Страви" / "Суп.md")
    chunks = chunk_note(note, chunk_chars=400)
    assert any("Розділ: Суп > Інгредієнти" in chunk.text for chunk in chunks)
    assert any("Розділ: Суп > Приготування" in chunk.text for chunk in chunks)


def test_indexer_adds_updates_and_removes_notes(vault, store):
    first = index_vault(vault, store, chunk_chars=400)
    assert first.added == 2
    assert first.chunks >= 2
    repeated = index_vault(vault, store, chunk_chars=400)
    assert repeated.unchanged == 2
    soup = vault / "Страви" / "Суп.md"
    soup.write_text(soup.read_text(encoding="utf-8") + "\nНова примітка про порції.\n", encoding="utf-8")
    updated = index_vault(vault, store, chunk_chars=400)
    assert updated.updated == 1
    (vault / "Страви" / "Салат.md").unlink()
    deleted = index_vault(vault, store, chunk_chars=400)
    assert deleted.deleted == 1
    assert store.list_paths() == {"Страви/Суп.md"}


def test_filter_by_tag(tools):
    hits = tools.store.search("Картопля, морква та вода", k=4, tag="soup")
    assert hits
    assert all("soup" in hit.tags for hit in hits)


def test_threshold_returns_not_found(vault, store):
    index_vault(vault, store)
    strict = KnowledgeTools(store, vault, max_distance=0.0)
    assert strict.search_knowledge("Космічний корабель").startswith("NOT_FOUND")


def test_read_note_returns_note_content(tools):
    result = tools.read_note("Страви/Суп.md")
    assert '<note source="[[Суп]]"' in result
    assert "Картопля" in result


def test_read_note_rejects_path_traversal(tools):
    assert tools.read_note("../../outside.md").startswith("ERROR:")
