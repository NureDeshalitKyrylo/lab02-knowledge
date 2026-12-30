"""Chroma collection wrapper with embedding compatibility checks."""

from dataclasses import dataclass
import hashlib

import chromadb

from .embedder import Embedder


def tag_field(tag: str) -> str:
    return "tag_" + hashlib.sha256(tag.casefold().encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    path: str
    title: str
    heading: str
    tags: tuple[str, ...]
    distance: float


class EmbedderMismatch(RuntimeError):
    """Raised when a persisted collection was made with another vector space."""


class KnowledgeStore:
    def __init__(self, embedder: Embedder, collection_name: str,
                 chroma_path: str | None = None, client=None):
        self.embedder = embedder
        self.client = client or chromadb.PersistentClient(path=chroma_path or "chroma_data")
        metadata = {
            "hnsw:space": "cosine",
            "embedding_model": embedder.model_id,
            "embedding_dimension": int(getattr(embedder, "dimension", 0)),
        }
        self.collection = self.client.get_or_create_collection(collection_name, metadata=metadata)
        actual = self.collection.metadata or {}
        if actual.get("embedding_model") != embedder.model_id:
            raise EmbedderMismatch(
                f"collection uses {actual.get('embedding_model')!r}, embedder uses {embedder.model_id!r}"
            )
        if actual.get("embedding_dimension") != int(getattr(embedder, "dimension", 0)):
            raise EmbedderMismatch("collection embedding dimension does not match configured embedder")
        if actual.get("hnsw:space") != "cosine":
            raise EmbedderMismatch("collection must use cosine distance")

    def count(self) -> int:
        return self.collection.count()

    def add_chunks(self, chunks, embeddings: list[list[float]], note_hash: str) -> None:
        if not chunks:
            return
        metadatas = []
        for chunk in chunks:
            metadata = {
                "path": chunk.path, "title": chunk.title, "heading": chunk.heading,
                "tags": ",".join(chunk.tags), "source": chunk.source, "note_hash": note_hash,
            }
            metadata.update({tag_field(tag): True for tag in chunk.tags})
            metadatas.append(metadata)
        self.collection.upsert(
            ids=[chunk.id for chunk in chunks], documents=[chunk.text for chunk in chunks],
            metadatas=metadatas, embeddings=embeddings,
        )

    def delete_path(self, path: str) -> int:
        current = self.collection.get(where={"path": path}, include=[])
        ids = current.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def list_paths(self) -> set[str]:
        result = self.collection.get(include=["metadatas"])
        return {metadata["path"] for metadata in result.get("metadatas", []) if metadata}

    def note_hash(self, path: str) -> str | None:
        result = self.collection.get(where={"path": path}, include=["metadatas"], limit=1)
        metadata = (result.get("metadatas") or [None])[0]
        return metadata.get("note_hash") if metadata else None

    def search(self, query: str, k: int = 4, tag: str | None = None) -> list[Hit]:
        count = self.count()
        if count == 0 or k < 1:
            return []
        kwargs = {
            "query_embeddings": [self.embedder.embed_query(query)],
            "n_results": min(k, count),
            "include": ["documents", "metadatas", "distances"],
        }
        if tag:
            kwargs["where"] = {tag_field(tag): True}
        result = self.collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [Hit(
            id=identifier, text=document or "", path=metadata["path"], title=metadata["title"],
            heading=metadata["heading"],
            tags=tuple(x for x in metadata.get("tags", "").split(",") if x),
            distance=float(distance),
        ) for identifier, document, metadata, distance in zip(ids, docs, metadatas, distances)]
