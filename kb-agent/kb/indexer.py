"""Incrementally index Markdown notes into Chroma."""

from dataclasses import dataclass
import hashlib
import json

from .chunker import chunk_note
from .config import load_config
from .embedder import GeminiEmbedder
from .store import KnowledgeStore
from .vault import read_vault


@dataclass(frozen=True)
class IndexReport:
    added: int
    updated: int
    deleted: int
    unchanged: int
    chunks: int


def index_vault(vault, store: KnowledgeStore, chunk_chars: int = 1200) -> IndexReport:
    notes = read_vault(vault)
    counts = {"added": 0, "updated": 0, "deleted": 0, "unchanged": 0}
    current_paths = {note.path for note in notes}
    for note in notes:
        digest = hashlib.sha256(json.dumps(
            {"body": note.body, "tags": note.tags, "source": note.source, "updated": note.updated},
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest()
        previous = store.note_hash(note.path)
        if previous == digest:
            counts["unchanged"] += 1
            continue
        counts["updated" if previous else "added"] += 1
        store.delete_path(note.path)
        chunks = chunk_note(note, chunk_chars)
        if chunks:
            vectors = store.embedder.embed_documents([chunk.text for chunk in chunks])
            store.add_chunks(chunks, vectors, digest)
    for stale in store.list_paths() - current_paths:
        store.delete_path(stale)
        counts["deleted"] += 1
    return IndexReport(**counts, chunks=store.count())


def build_store():
    cfg = load_config()
    store = KnowledgeStore(GeminiEmbedder(cfg.embed_model, cfg.embed_dim), cfg.collection,
                           str(cfg.chroma_path))
    return cfg, store


def main() -> None:
    cfg, store = build_store()
    print(json.dumps(index_vault(cfg.vault_path, store, cfg.chunk_chars).__dict__,
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
