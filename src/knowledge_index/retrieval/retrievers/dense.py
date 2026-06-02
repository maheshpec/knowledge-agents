"""Dense vector retriever (SPEC §7.6.3).

Embeds the query (preferring the HyDE passage, then a rewrite, then the raw form)
and asks the index for the nearest dense neighbours. ACL principals are pushed into
the filter so the store enforces access control.
"""

from __future__ import annotations

from common.schemas import Query, RetrievalCandidate
from harness.observability.tracing import traced
from knowledge_index.retrieval.retrievers.base import (
    SupportsEmbedQuery,
    SupportsSearch,
    build_search_filters,
)


class DenseRetriever:
    """Single-vector dense retrieval over Convoy B's ``Index.search_dense``."""

    name = "dense"

    def __init__(self, index: SupportsSearch, embedder: SupportsEmbedQuery) -> None:
        self._index = index
        self._embedder = embedder

    def _query_text(self, query: Query) -> str:
        """Pick the text to embed: HyDE passage > rewrite > raw query.

        Query ops populate different fields (HyDE → ``hyde``, Rewriter/Stepback →
        ``rewrites``). HyDE generates a hypothetical *answer* document specifically
        so its embedding lands near real answer chunks in vector space (SPEC §7.6.2),
        so it is the strongest dense target and takes precedence. A rewrite is the
        next-best target — a cleaner phrasing than the raw conversational query.
        """
        if query.hyde:
            return query.hyde[0]
        if query.rewrites:
            return query.rewrites[0]
        return query.raw

    @traced(span_name="retrieval.dense")
    async def retrieve(self, query: Query, k: int) -> list[RetrievalCandidate]:
        vec = await self._embedder.embed_query(self._query_text(query))
        return await self._index.search_dense(vec, k, build_search_filters(query))


__all__ = ["DenseRetriever"]
