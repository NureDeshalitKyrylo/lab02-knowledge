"""Heading-aware chunking for Obsidian Markdown notes."""

from dataclasses import dataclass
import re

from .vault import Note, strip_wikilinks


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    path: str
    title: str
    heading: str
    tags: tuple[str, ...]
    source: str


def _split_long(text: str, limit: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    result: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > limit:
            if current:
                result.append(current)
                current = ""
            result.extend(paragraph[i:i + limit].strip() for i in range(0, len(paragraph), limit))
        elif not current:
            current = paragraph
        elif len(current) + len(paragraph) + 2 <= limit:
            current += "\n\n" + paragraph
        else:
            result.append(current)
            current = paragraph
    if current:
        result.append(current)
    return result


def chunk_note(note: Note, chunk_chars: int = 1200) -> list[Chunk]:
    """Split by Markdown headings, then by paragraph boundaries when needed."""
    if chunk_chars < 100:
        raise ValueError("chunk_chars must be at least 100")
    sections: list[tuple[str, list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading = note.title
    lines: list[str] = []
    for line in note.body.splitlines():
        match = HEADING_RE.match(line)
        if match:
            if lines:
                sections.append((current_heading, lines))
            level, label = len(match.group(1)), match.group(2).strip()
            heading_stack = [(depth, name) for depth, name in heading_stack if depth < level]
            heading_stack.append((level, label))
            current_heading = " > ".join(name for _, name in heading_stack)
            lines = []
        else:
            lines.append(line)
    if lines:
        sections.append((current_heading, lines))

    chunks: list[Chunk] = []
    for heading, section_lines in sections:
        content = strip_wikilinks("\n".join(section_lines)).strip()
        if not content:
            continue
        context = f"Нотатка: {note.title}\nРозділ: {heading}\nТеги: {', '.join(note.tags)}\n\n"
        content_limit = max(80, chunk_chars - len(context))
        for part_number, piece in enumerate(_split_long(content, content_limit)):
            text = context + piece
            chunk_id = f"{note.path}::{heading}::{part_number}"
            chunks.append(Chunk(chunk_id, text, note.path, note.title, heading, note.tags, note.source))
    return chunks
