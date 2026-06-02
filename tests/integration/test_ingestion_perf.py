"""Phase 1B ingestion performance benchmark (SPEC §7.1, §11 acceptance; ka-hvl).

SPEC §7.1 sets the ingestion acceptance gate: *100 mixed-format documents
ingested in <60s on a laptop*. This benchmark exercises the real end-to-end
ingestion pipeline (parse → normalize → dedup → chunk → enrich → embed → index)
via :meth:`IngestionPipeline.ingest_paths` and asserts that gate, then reports a
1000-doc run so scaling behaviour is visible (per the Phase 1 acceptance note,
SPEC §10: "can ingest 1000 docs").

Everything is deterministic and CI-safe: a synthetic mixed-format corpus
(markdown / HTML / plain text / code) is generated from the document index with
no randomness, no network, and no optional parser dependencies (PDF/DOCX are
excluded because they require extra libs). The index is a small in-memory stand-in
and the embedder is the dependency-free :class:`HashEmbedder`, so the wall-clock
is dominated by the ingestion work itself, not external services.

The <60s gate has enormous head-room for this workload (it completes in well
under a second), so the assertion is a true regression guard rather than a flaky
timing race; it holds even on heavily loaded shared CI runners. The 1000-doc
timing is reported (and sanity-bounded) but its tighter expectations are skipped
under ``CI`` where shared runners make absolute timing meaningless.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from common.schemas import Chunk, RetrievalCandidate
from knowledge_index.chunking import SentenceWindowChunker
from knowledge_index.embedding import HashEmbedder
from knowledge_index.enrichment import TitleEnricher
from knowledge_index.indexing.base import SnapshotRef
from knowledge_index.pipeline import IngestionPipeline, IngestStats

DIM = 64


class _MemoryIndex:
    """Minimal in-memory :class:`Index` for the benchmark (no qdrant_client).

    The ingestion pipeline only calls :meth:`upsert`; the rest of the contract
    is implemented just enough to satisfy the protocol so the benchmark stays
    dependency-free and CI-safe while still exercising the real upsert stage.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}

    async def upsert(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            self._chunks[c.chunk_id] = c

    async def delete(self, chunk_ids: list[str]) -> None:
        for cid in chunk_ids:
            self._chunks.pop(cid, None)

    async def search_dense(
        self, vec: list[float], k: int, filters: dict
    ) -> list[RetrievalCandidate]:
        return []

    async def search_sparse(self, query: str, k: int, filters: dict) -> list[RetrievalCandidate]:
        return []

    async def snapshot(self) -> SnapshotRef:
        return SnapshotRef(collection="perf", name="mem", count=len(self._chunks))

    async def restore(self, ref: SnapshotRef) -> None:  # pragma: no cover - unused
        pass


# The SPEC §7.1 acceptance gate: 100 mixed-format docs in under 60 seconds.
GATE_DOCS = 100
GATE_SECONDS = 60.0

# Scaling corpus size (SPEC §10 Phase 1 acceptance: "can ingest 1000 docs").
SCALE_DOCS = 1000


# --- synthetic mixed-format corpus (deterministic, dependency-free) ----------


# (extension, builder) for each format. Cycled by document index so a corpus of
# N docs is an even mix of markdown, HTML, plain text and code — all formats
# whose parsers need no optional third-party libraries.
def _markdown_doc(i: int) -> str:
    return (
        f"# Document {i}: Knowledge Note\n\n"
        f"This note covers topic number {i} in the synthetic corpus. It exists to "
        f"exercise the markdown parser, structure extraction and chunking stages.\n\n"
        f"## Background\n\n"
        f"Topic {i} relates to entities entity_{i % 17} and entity_{i % 29}. "
        f"The recursive chunker should split this body into several overlapping "
        f"chunks of roughly five hundred characters each.\n\n"
        f"## Data\n\n"
        f"| key | value |\n| --- | --- |\n| id | {i} |\n| group | {i % 7} |\n\n"
        f"```python\ndef topic_{i}() -> int:\n    return {i}\n```\n\n"
        f"## Notes\n\n" + " ".join(f"sentence{i}_{w}" for w in range(40)) + "\n"
    )


def _html_doc(i: int) -> str:
    body = " ".join(f"term{i}_{w}" for w in range(60))
    return (
        f"<html><head><title>HTML Document {i}</title></head><body>"
        f"<h1>Section {i}</h1><p>{body}</p>"
        f"<p>Reference to entity_{i % 17} appears here for cross-document linking.</p>"
        f"</body></html>"
    )


def _plain_doc(i: int) -> str:
    paras = [" ".join(f"plain{i}_{p}_{w}" for w in range(35)) for p in range(4)]
    return f"Plain Text Report {i}\n\n" + "\n\n".join(paras) + "\n"


def _code_doc(i: int) -> str:
    return (
        f'"""Module {i} of the synthetic code corpus."""\n\n'
        f"import math\n\n\n"
        f"def compute_{i}(x: float) -> float:\n"
        f"    # references entity_{i % 29}\n"
        f"    return math.sqrt(x) * {i}\n\n\n"
        f"class Widget{i}:\n"
        f"    value = {i}\n\n"
        f"    def describe(self) -> str:\n"
        f'        return f"widget {i} group {i % 7}"\n'
    )


_FORMATS = (
    (".md", _markdown_doc),
    (".html", _html_doc),
    (".txt", _plain_doc),
    (".py", _code_doc),
)


def _write_corpus(root: Path, n: int) -> list[Path]:
    """Write ``n`` deterministic mixed-format docs under ``root``; return paths."""
    paths: list[Path] = []
    for i in range(n):
        ext, builder = _FORMATS[i % len(_FORMATS)]
        p = root / f"doc_{i:05d}{ext}"
        p.write_text(builder(i), encoding="utf-8")
        paths.append(p)
    return paths


def _build_pipeline() -> IngestionPipeline:
    """A fully in-memory, dependency-free ingestion pipeline for benchmarking."""
    return IngestionPipeline(
        chunker=SentenceWindowChunker(window_size=2),
        enricher=TitleEnricher(),
        embedder=HashEmbedder(dim=DIM),
        index=_MemoryIndex(),
    )


async def _timed_ingest(root: Path, n: int) -> tuple[IngestStats, float]:
    """Ingest ``n`` synthetic docs from ``root``; return (stats, wall_seconds)."""
    paths = _write_corpus(root, n)
    pipeline = _build_pipeline()
    start = time.perf_counter()
    stats = await pipeline.ingest_paths(paths, acl=[])
    elapsed = time.perf_counter() - start
    return stats, elapsed


# --- the acceptance gate -----------------------------------------------------


async def test_ingest_100_docs_under_60s(tmp_path):
    """SPEC §7.1 gate: 100 mixed-format docs ingest end-to-end in <60s."""
    stats, elapsed = await _timed_ingest(tmp_path, GATE_DOCS)

    # All docs ingested and chunked — the pipeline actually did the work.
    assert stats.docs == GATE_DOCS, stats
    assert stats.chunks >= GATE_DOCS, f"expected >=1 chunk/doc, got {stats.chunks}"

    rate = GATE_DOCS / elapsed if elapsed else float("inf")
    print(
        f"\n[ingestion-perf] {GATE_DOCS} mixed-format docs -> "
        f"{stats.chunks} chunks in {elapsed:.3f}s ({rate:.0f} docs/s)"
    )
    assert elapsed < GATE_SECONDS, (
        f"ingestion of {GATE_DOCS} docs took {elapsed:.2f}s, exceeds "
        f"the SPEC §7.1 gate of {GATE_SECONDS:.0f}s"
    )


# --- scaling report (1000-doc corpus) ----------------------------------------


async def test_ingest_1000_docs_scaling(tmp_path):
    """SPEC §10: ingest a 1000-doc corpus and report scaling throughput."""
    stats, elapsed = await _timed_ingest(tmp_path, SCALE_DOCS)

    assert stats.docs == SCALE_DOCS, stats
    assert stats.chunks >= SCALE_DOCS

    rate = SCALE_DOCS / elapsed if elapsed else float("inf")
    per_100 = elapsed / (SCALE_DOCS / GATE_DOCS)
    print(
        f"\n[ingestion-perf] {SCALE_DOCS} mixed-format docs -> "
        f"{stats.chunks} chunks in {elapsed:.3f}s "
        f"({rate:.0f} docs/s, ~{per_100:.3f}s per 100 docs)"
    )

    # Sanity bound that holds even on slow shared runners: 1000 docs is 10x the
    # gate corpus, so a linear-ish pipeline must stay well under 10x the gate.
    assert elapsed < GATE_SECONDS * 10, (
        f"1000-doc ingestion took {elapsed:.2f}s; scaling regression"
    )

    if os.getenv("CI"):
        pytest.skip("absolute scaling timing is unreliable on shared CI runners")
    # Locally we expect the per-100-doc cost to stay near the gate budget.
    assert per_100 < GATE_SECONDS, (
        f"per-100-doc cost {per_100:.2f}s regressed beyond the {GATE_SECONDS:.0f}s gate"
    )
