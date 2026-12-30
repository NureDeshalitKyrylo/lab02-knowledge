"""Environment-backed settings for the knowledge base."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Config:
    vault_path: Path
    chroma_path: Path
    collection: str = "recipe_knowledge"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768
    top_k: int = 4
    max_distance: float = 0.34
    chunk_chars: int = 1200
    gemini_model: str = "gemini-3.8-flash"
    genai_timeout_ms: int = 60000


def load_config() -> Config:
    """Load settings. Paths are resolved relative to the project root."""
    def path_setting(key: str, default: str) -> Path:
        raw = Path(os.getenv(key, default)).expanduser()
        return (PROJECT_ROOT / raw).resolve() if not raw.is_absolute() else raw.resolve()

    cfg = Config(
        vault_path=path_setting("VAULT_PATH", "../../kb-vault"),
        chroma_path=path_setting("CHROMA_PATH", "./chroma_data"),
        collection=os.getenv("CHROMA_COLLECTION", "recipe_knowledge"),
        embed_model=os.getenv("EMBED_MODEL", "gemini-embedding-001"),
        embed_dim=int(os.getenv("EMBED_DIM", "768")),
        top_k=int(os.getenv("KB_TOP_K", "4")),
        max_distance=float(os.getenv("KB_MAX_DISTANCE", "0.34")),
        chunk_chars=int(os.getenv("CHUNK_CHARS", "1200")),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        genai_timeout_ms=int(os.getenv("GENAI_TIMEOUT_MS", "60000")),
    )
    if cfg.embed_dim < 1 or cfg.top_k < 1 or cfg.chunk_chars < 100:
        raise ValueError("EMBED_DIM and KB_TOP_K must be positive; CHUNK_CHARS must be at least 100.")
    if not 0 <= cfg.max_distance <= 2:
        raise ValueError("KB_MAX_DISTANCE must be between 0 and 2 for cosine distance.")
    return cfg
