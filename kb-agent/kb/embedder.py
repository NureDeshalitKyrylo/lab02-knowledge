"""Gemini embeddings and deterministic offline embeddings for tests."""

import hashlib
import math
import os
import re
from typing import Protocol


class Embedder(Protocol):
    model_id: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    def __init__(self, model: str = "gemini-embedding-001", dimension: int = 768):
        self.model_id = f"{model}:{dimension}"
        self.model = model
        self.dimension = dimension
        self.calls = 0
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
                raise RuntimeError("Set GEMINI_API_KEY in the local .env file.")
            from google import genai
            from google.genai import types
            timeout = int(os.getenv("GENAI_TIMEOUT_MS", "60000"))
            self._client = genai.Client(http_options=types.HttpOptions(
                timeout=timeout,
                retry_options=types.HttpRetryOptions(attempts=1),
            ))
        return self._client

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            response = self._get_client().models.embed_content(
                model=self.model,
                contents=texts[start:start + 64],
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension,
                ),
            )
            self.calls += 1
            vectors.extend(list(item.values) for item in response.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    """Stable lexical vectors for API-free unit tests and local smoke checks."""

    def __init__(self, dimension: int = 256):
        self.dimension = dimension
        self.model_id = f"hash-test:{dimension}"
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        terms = re.findall(r"[\w’'-]+", text.casefold(), flags=re.UNICODE)
        for term in terms:
            digest = hashlib.sha256(term.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += len(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)
