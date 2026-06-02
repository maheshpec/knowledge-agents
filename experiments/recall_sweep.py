"""Throwaway sweep harness for ka-8t7: close the offline recall@10 gap.

Ingests the seed corpus ONCE, then runs the dev gold set through several
HybridPipeline variants sharing the same index/embedder, printing
recall@5/10/20 + mrr + ndcg@10 for each. Lets us compare tuning routes cheaply
(ingestion is the slow part; pipeline assembly is free).

Run: uv run experiments/recall_sweep.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from harness.observability.logging import configure_logging  # noqa: E402

configure_logging(level="CRITICAL")  # silence the per-query JSON event stream

from evaluation.datasets import corpus_dir, load_dataset  # noqa: E402
from evaluation.metrics import default_metrics  # noqa: E402
from evaluation.runners import EvalRunner, OrchestratorPipelineRunner  # noqa: E402
from harness.citation import CitationEnforcer, CitedDraft, CitedSegment  # noqa: E402
from harness.context import DefaultPacker  # noqa: E402
from harness.orchestrator import OrchestratorDeps, build_orchestrator  # noqa: E402
from harness.planning import ReactPlanner  # noqa: E402
from knowledge_index.chunking import RecursiveChunker  # noqa: E402
from knowledge_index.embedding import HashEmbedder  # noqa: E402
from knowledge_index.enrichment import TitleEnricher  # noqa: E402
from knowledge_index.indexing import QdrantIndex  # noqa: E402
from knowledge_index.pipeline import IngestionPipeline  # noqa: E402
from knowledge_index.retrieval import (  # noqa: E402
    DenseRetriever,
    HybridPipeline,
    MMRDiversifier,
    NullReranker,
    RRFFuser,
    SparseBM25Retriever,
)
from knowledge_index.retrieval.fusion.weighted import WeightedFuser  # noqa: E402
from self_improvement.registry.pipeline_config import PipelineConfig  # noqa: E402

DIM = 96


async def _draft(question: str, candidates: list) -> CitedDraft:  # type: ignore[type-arg]
    if not candidates:
        return CitedDraft(refused=True, refusal_reason="no evidence")
    top = candidates[0].chunk
    return CitedDraft(segments=[CitedSegment(text=top.text, citation_ids=[top.chunk_id])])


def _orch(pipeline: HybridPipeline) -> Any:
    deps = OrchestratorDeps(
        pipeline=pipeline,
        enforcer=CitationEnforcer(draft_fn=_draft),
        packer=DefaultPacker(),
        planner=ReactPlanner(),
    )
    return build_orchestrator(deps)


async def _score(name: str, pipeline: HybridPipeline, dataset: Any) -> None:
    runner = OrchestratorPipelineRunner(_orch(pipeline), strictness="strict")
    er = EvalRunner(runner, concurrency=16, k=20)
    rep = await er.run(PipelineConfig(), dataset, default_metrics())
    a = rep.aggregated
    print(
        f"{name:42s} r@5={a['recall@5']:.3f} r@10={a['recall@10']:.3f} "
        f"r@20={a['recall@20']:.3f} mrr={a['mrr']:.3f} ndcg@10={a['ndcg@10']:.3f}"
    )


async def main() -> None:
    index = QdrantIndex("eval-offline", dim=DIM, location=":memory:")
    embedder = HashEmbedder(dim=DIM)
    ingest = IngestionPipeline(
        chunker=RecursiveChunker(chunk_size=500, chunk_overlap=75),
        enricher=TitleEnricher(),
        embedder=embedder,
        index=index,
    )
    await ingest.ingest_dir(str(corpus_dir()), acl=[])
    dataset = load_dataset("dev")

    dense = DenseRetriever(index, embedder)
    bm25 = SparseBM25Retriever(index)

    variants: list[tuple[str, HybridPipeline]] = [
        (
            "baseline (D+B, RRF, MMR0.5)",
            HybridPipeline(
                retrievers=[dense, bm25],
                reranker=NullReranker(),
                fuser=RRFFuser(),
                post_processors=[MMRDiversifier(embedder.embed_query, lambda_=0.5)],
            ),
        ),
        (
            "no MMR (D+B, RRF)",
            HybridPipeline(retrievers=[dense, bm25], reranker=NullReranker(), fuser=RRFFuser()),
        ),
        (
            "MMR lambda=1.0 (D+B, RRF)",
            HybridPipeline(
                retrievers=[dense, bm25],
                reranker=NullReranker(),
                fuser=RRFFuser(),
                post_processors=[MMRDiversifier(embedder.embed_query, lambda_=1.0)],
            ),
        ),
        (
            "BM25-only, no MMR",
            HybridPipeline(retrievers=[bm25], reranker=NullReranker(), fuser=RRFFuser()),
        ),
        (
            "BM25-only + MMR0.5",
            HybridPipeline(
                retrievers=[bm25],
                reranker=NullReranker(),
                fuser=RRFFuser(),
                post_processors=[MMRDiversifier(embedder.embed_query, lambda_=0.5)],
            ),
        ),
        (
            "weighted fusion bm25=3 dense=1, no MMR",
            HybridPipeline(
                retrievers=[dense, bm25],
                reranker=NullReranker(),
                fuser=WeightedFuser({"sparse_bm25": 3.0, "dense": 1.0}),
            ),
        ),
    ]

    for name, pipe in variants:
        await _score(name, pipe, dataset)


if __name__ == "__main__":
    asyncio.run(main())
