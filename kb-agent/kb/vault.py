"""Read and validate Markdown notes from an Obsidian vault."""

from dataclasses import dataclass
from pathlib import Path
import re

import frontmatter


WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")


@dataclass(frozen=True)
class Note:
    path: str
    title: str
    body: str
    tags: tuple[str, ...]
    source: str
    updated: str
    links: tuple[str, ...]


def strip_wikilinks(text: str) -> str:
    """Keep visible labels while removing Obsidian link syntax."""
    return WIKILINK_RE.sub(lambda m: m.group(1).split("|")[-1].split("#")[-1], text)


def parse_note(vault: Path, file: Path) -> Note:
    """Read note text and required frontmatter properties."""
    vault = vault.resolve()
    file = file.resolve()
    try:
        relative = file.relative_to(vault)
    except ValueError as exc:
        raise ValueError("note path is outside the vault") from exc
    post = frontmatter.load(file)
    metadata = post.metadata
    tags_value = metadata.get("tags", [])
    if isinstance(tags_value, str):
        tags_value = [tags_value]
    if not isinstance(tags_value, list) or not all(isinstance(x, str) for x in tags_value):
        raise ValueError(f"invalid tags in {relative.as_posix()}")
    for key in ("source", "updated"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"missing {key} in {relative.as_posix()}")
    links = tuple(
        match.group(1).split("|")[0].split("#")[0].strip()
        for match in WIKILINK_RE.finditer(post.content)
    )
    return Note(
        path=relative.as_posix(),
        title=file.stem,
        body=post.content.strip(),
        tags=tuple(tags_value),
        source=metadata["source"],
        updated=metadata["updated"],
        links=links,
    )


def read_vault(vault: Path) -> list[Note]:
    """Read all Markdown notes, excluding Obsidian's internal directory."""
    vault = vault.resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"vault does not exist: {vault}")
    files = sorted(p for p in vault.rglob("*.md") if ".obsidian" not in p.parts)
    return [parse_note(vault, file) for file in files]


def resolve_note_path(vault: Path, path: str) -> Path:
    """Resolve a vault-relative path or unique note title without escaping."""
    root = vault.resolve()
    if not isinstance(path, str) or not path.strip():
        raise ValueError("note path must be non-empty")
    raw = Path(path.strip())
    candidates = [raw] if raw.suffix else [raw.with_suffix(".md")]
    resolved: Path | None = None
    for candidate in candidates:
        target = (root / candidate).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError("note path is outside the vault") from exc
        if target.is_file() and target.suffix.lower() == ".md":
            resolved = target
            break
    if resolved is None and not raw.is_absolute() and len(raw.parts) == 1:
        matches = list(root.rglob(raw.name if raw.suffix else raw.name + ".md"))
        matches = [p.resolve() for p in matches if ".obsidian" not in p.parts]
        if len(matches) > 1:
            raise ValueError("note title is ambiguous; use its vault-relative path")
        if matches:
            resolved = matches[0]
    if resolved is None:
        raise FileNotFoundError(path)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("note path is outside the vault") from exc
    return resolved
