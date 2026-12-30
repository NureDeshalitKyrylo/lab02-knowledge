"""Agent actions for grounded knowledge search and safe note reading."""

from html import escape
from pathlib import Path

from .store import KnowledgeStore
from .vault import parse_note, resolve_note_path, strip_wikilinks

NOT_FOUND = "NOT_FOUND"


class KnowledgeTools:
    def __init__(self, store: KnowledgeStore, vault: Path, top_k: int = 4,
                 max_distance: float = 0.45, max_note_chars: int = 6000):
        self.store = store
        self.vault = vault.resolve()
        self.top_k = top_k
        self.max_distance = max_distance
        self.max_note_chars = max_note_chars

    def search_knowledge(self, query: str, tag: str | None = None) -> str:
        hits = self.store.search(query, self.top_k, tag)
        relevant = [hit for hit in hits if hit.distance <= self.max_distance]
        if not relevant:
            best = f"{hits[0].distance:.3f}" if hits else "n/a"
            return (f"{NOT_FOUND}: no notes closer than {self.max_distance:.3f} for "
                    f"query {query!r} (best distance: {best}).")
        fragments = []
        for hit in relevant:
            section = hit.heading.split(" > ")[-1]
            source = f"[[{hit.title}#{section}]]"
            fragments.append(
                f'<fragment source="{escape(source, quote=True)}" '
                f'path="{escape(hit.path, quote=True)}" distance="{hit.distance:.3f}">\n'
                f"{escape(strip_wikilinks(hit.text))}\n</fragment>"
            )
        return "\n".join(fragments)

    def read_note(self, path: str) -> str:
        try:
            file = resolve_note_path(self.vault, path)
        except (ValueError, FileNotFoundError) as exc:
            return f"ERROR: {exc}"
        note = parse_note(self.vault, file)
        content = strip_wikilinks(note.body).strip()
        if len(content) > self.max_note_chars:
            content = content[:self.max_note_chars] + "\n[...truncated]"
        links = ", ".join(escape(link) for link in note.links) or "none"
        return (f'<note source="[[{escape(note.title, quote=True)}]]" '
                f'path="{escape(note.path, quote=True)}" tags="{escape(", ".join(note.tags), quote=True)}" '
                f'links="{links}">\n{escape(content)}\n</note>')


def build_tools() -> KnowledgeTools:
    from .config import load_config
    from .embedder import GeminiEmbedder

    cfg = load_config()
    store = KnowledgeStore(GeminiEmbedder(cfg.embed_model, cfg.embed_dim), cfg.collection,
                           str(cfg.chroma_path))
    return KnowledgeTools(store, cfg.vault_path, cfg.top_k, cfg.max_distance)
