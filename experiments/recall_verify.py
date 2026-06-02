"""Cross-split verification for ka-8t7 — guard against dev-overfit.

Runs the top candidate offline configs across dev / rotating / frozen and prints
recall@5/10/20. Generalization gate: the chosen config must clear recall@10 on
ALL THREE splits, not just dev. Frozen is loaded with allow_frozen (we are not in
evolution mode — this is final verification, permitted by SPEC §9.1 / §13).

Run: uv run experiments/recall_verify.py
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from harness.observability.logging import configure_logging

configure_logging(level="CRITICAL")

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


async def _score(pipeline: HybridPipeline, dataset: Any) -> dict[str, float]:
    runner = OrchestratorPipelineRunner(_orch(pipeline), strictness="strict")
    er = EvalRunner(runner, concurrency=16, k=20)
    rep = await er.run(PipelineConfig(), dataset, default_metrics())
    return rep.aggregated


async def main() -> None:
    async def build_index(dim: int) -> tuple[Any, HashEmbedder]:
        index = QdrantIndex(f"eval-offline-{dim}", dim=dim, location=":memory:")
        embedder = HashEmbedder(dim=dim)
        ingest = IngestionPipeline(
            chunker=RecursiveChunker(chunk_size=500, chunk_overlap=75),
            enricher=TitleEnricher(),
            embedder=embedder,
            index=index,
        )
        await ingest.ingest_dir(str(corpus_dir()), acl=[])
        return index, embedder

    idx96, emb96 = await build_index(96)
    idx1024, emb1024 = await build_index(1024)

    # name -> factory(returns pipeline)
    configs: dict[str, Callable[[], HybridPipeline]] = {
        "baseline D+B RRF MMR0.5 (dim96)": lambda: HybridPipeline(
            retrievers=[DenseRetriever(idx96, emb96), SparseBM25Retriever(idx96)],
            reranker=NullReranker(),
            fuser=RRFFuser(),
            post_processors=[MMRDiversifier(emb96.embed_query, lambda_=0.5)],
        ),
        "BM25-only no-MMR (dim96)": lambda: HybridPipeline(
            retrievers=[SparseBM25Retriever(idx96)], reranker=NullReranker(), fuser=RRFFuser()
        ),
        "D+B RRF no-MMR (dim96)": lambda: HybridPipeline(
            retrievers=[DenseRetriever(idx96, emb96), SparseBM25Retriever(idx96)],
            reranker=NullReranker(),
            fuser=RRFFuser(),
        ),
        "D+B weighted(b3,d1) no-MMR (dim96)": lambda: HybridPipeline(
            retrievers=[DenseRetriever(idx96, emb96), SparseBM25Retriever(idx96)],
            reranker=NullReranker(),
            fuser=WeightedFuser({"sparse_bm25": 3.0, "dense": 1.0}),
        ),
        "D+B RRF no-MMR (dim1024)": lambda: HybridPipeline(
            retrievers=[DenseRetriever(idx1024, emb1024), SparseBM25Retriever(idx1024)],
            reranker=NullReranker(),
            fuser=RRFFuser(),
        ),
        "D+B RRF MMR0.5 (dim1024)": lambda: HybridPipeline(
            retrievers=[DenseRetriever(idx1024, emb1024), SparseBM25Retriever(idx1024)],
            reranker=NullReranker(),
            fuser=RRFFuser(),
            post_processors=[MMRDiversifier(emb1024.embed_query, lambda_=0.5)],
        ),
    }

    splits = {name: load_dataset(name, allow_frozen=True) for name in ("dev", "rotating", "frozen")}

    print(f"{'config':38s} {'split':9s} {'r@5':>6s} {'r@10':>6s} {'r@20':>6s}")
    print("-" * 72)
    for cfg_name, factory in configs.items():
        for split_name, ds in splits.items():
            a = await _score(factory(), ds)
            flag = "  <-- below 0.85" if a["recall@10"] < 0.85 and split_name == "frozen" else ""
            print(
                f"{cfg_name:38s} {split_name:9s} "
                f"{a['recall@5']:6.3f} {a['recall@10']:6.3f} {a['recall@20']:6.3f}{flag}"
            )
        print()


if __name__ == "__main__":
    asyncio.run(main())
