"""Embedding provider for lily.memory.

Default implementation uses OpenAI (`text-embedding-3-small` at 512 dims —
a third of the full width to store and compare). The provider is injectable so tests — and any future
local model — can swap it out. Failures always degrade to lexical-only
search, never to an error the caller sees.
"""
from __future__ import annotations

import logging

log = logging.getLogger("lily.memory.embed")


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", dimensions: int = 512) -> None:
        self.model = model
        self.dimensions = dimensions

    async def embed(self, texts: list[str], timeout: float = 5.0) -> list[list[float]] | None:
        """Embed a batch of texts. Returns None on any failure (degrade, don't raise)."""
        if not texts:
            return []
        try:
            from lily.summarizer import get_client

            response = await get_client().embeddings.create(
                model=self.model,
                input=texts,
                dimensions=self.dimensions,
                timeout=timeout,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            log.warning("embedding failed (%d texts): %s", len(texts), e)
            return None


class NullEmbedder:
    """Disables semantic search; lily.memory runs lexical-only."""

    dimensions = 0

    async def embed(self, texts: list[str], timeout: float = 5.0) -> None:
        return None
