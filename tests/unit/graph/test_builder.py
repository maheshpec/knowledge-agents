"""Tests for EntityGraphBuilder over chunks (SPEC §7.7)."""

from __future__ import annotations

from common.schemas import Chunk
from knowledge_index.graph.base import Entity, Triple
from knowledge_index.graph.builder import COOCCURS, EntityGraphBuilder


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=f"doc-{cid}", text=text)


class _StubEntities:
    """Entity extractor returning a fixed entity list, ignoring text."""

    def __init__(self, names: list[str]) -> None:
        self._names = names

    async def extract_entities(self, text: str) -> list[Entity]:
        return [Entity(name=n) for n in self._names]


class _StubRelations:
    """Relation extractor returning a fixed triple list, ignoring text."""

    def __init__(self, triples: list[tuple[str, str, str]]) -> None:
        self._triples = triples

    async def extract_triples(self, text: str) -> list[Triple]:
        return [Triple(subject=s, predicate=p, object=o) for s, p, o in self._triples]


async def test_build_links_entities_to_chunks():
    chunks = [_chunk("c1", "Acme Corp acquired Globex.")]
    store = await EntityGraphBuilder().build(chunks)
    assert await store.has_entity("acme corp")
    assert await store.has_entity("globex")
    linked = {c.chunk_id for c in await store.chunks_for("acme corp")}
    assert "c1" in linked


async def test_build_adds_typed_and_cooccurrence_edges():
    chunks = [_chunk("c1", "Acme Corp acquired Globex.")]
    store = await EntityGraphBuilder().build(chunks)
    rels = await store.neighbors("acme corp")
    preds = {r.predicate for r in rels}
    assert "acquired" in preds
    assert COOCCURS in preds  # both entities co-occur in c1


async def test_build_traversal_connects_entities_across_chunks():
    # c1 mentions A and B; c2 mentions B and C. Traversing from A reaches C in 2 hops
    # (A—B co-occurrence in c1, B—C co-occurrence in c2) — the multi-hop property.
    chunks = [
        _chunk("c1", "Acme Corp acquired Globex."),
        _chunk("c2", "Globex was founded by Jane Doe."),
    ]
    store = await EntityGraphBuilder().build(chunks)
    reached = await store.traverse(["acme corp"], depth=2)
    assert "jane doe" in reached


async def test_cooccurrence_can_be_disabled():
    chunks = [_chunk("c1", "Acme Corp acquired Globex.")]
    store = await EntityGraphBuilder(cooccurrence=False).build(chunks)
    preds = {r.predicate for r in await store.neighbors("acme corp")}
    assert COOCCURS not in preds
    assert "acquired" in preds


async def test_build_empty_chunks():
    store = await EntityGraphBuilder().build([])
    assert store.entity_count() == 0


async def test_cooccurrence_includes_relation_only_endpoints():
    # Regression (ka-8jk): when entity and relation extraction return
    # non-overlapping sets (the independent-prompt case with LLMExtractor), an
    # endpoint introduced *only* via relation extraction must still get a
    # co-occurrence edge to the chunk's other mentions — otherwise the
    # "two entities mentioned together are one hop apart" invariant breaks.
    builder = EntityGraphBuilder(
        entity_extractor=_StubEntities(["Acme Corp"]),
        relation_extractor=_StubRelations([("Acme Corp", "acquired", "Globex")]),
    )
    store = await builder.build([_chunk("c1", "Acme Corp acquired Globex.")])

    # "globex" is introduced only via the relation; it must co-occur with "acme corp".
    cooccurs = {
        frozenset((r.subject, r.object))
        for r in await store.neighbors("acme corp")
        if r.predicate == COOCCURS
    }
    assert frozenset(("acme corp", "globex")) in cooccurs

    # And the co-occurrence edge is symmetric/traversable from the relation-only node.
    preds = {r.predicate for r in await store.neighbors("globex")}
    assert COOCCURS in preds


async def test_cooccurrence_connects_two_relation_only_endpoints():
    # Both endpoints come only from relation extraction (entity extractor finds an
    # unrelated term). All three should co-occur in the chunk.
    builder = EntityGraphBuilder(
        entity_extractor=_StubEntities(["Widget"]),
        relation_extractor=_StubRelations([("Beta", "partnered_with", "Gamma")]),
    )
    store = await builder.build([_chunk("c1", "Beta partnered with Gamma re Widget.")])

    reached = await store.traverse(["beta"], depth=1)
    assert {"gamma", "widget"} <= reached
