"""Hybrid BM25 + Dense retriever using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.preprocessing.cards import CardDocument, load_and_preprocess_cards
from src.retrieval.base import RetrievalResult
from src.retrieval.bm25_cards import BM25CardRetriever
from src.retrieval.dense_cards import (
    DEFAULT_INDEX_DIR,
    DEFAULT_MODEL_NAME,
    DenseCardRetriever,
)


class HybridCardRetriever:
    """Combines BM25 and dense rankings via Reciprocal Rank Fusion."""

    name = "hybrid"

    def __init__(
        self,
        bm25: BM25CardRetriever,
        dense: DenseCardRetriever,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_k: int = 100,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_k = candidate_k

    @classmethod
    def from_json(
        cls,
        json_path: Path | str = "data/cards.json",
        model_name: str = DEFAULT_MODEL_NAME,
        index_dir: Path | str | None = DEFAULT_INDEX_DIR,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_k: int = 100,
    ) -> HybridCardRetriever:
        docs: list[CardDocument] = load_and_preprocess_cards(json_path)
        bm25 = BM25CardRetriever(docs)
        dense = DenseCardRetriever(docs, model_name=model_name, index_dir=index_dir)
        return cls(
            bm25=bm25,
            dense=dense,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
            candidate_k=candidate_k,
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        pool_k = max(self.candidate_k, top_k)
        bm25_hits = self.bm25.search(query, top_k=pool_k, filters=filters)
        dense_hits = self.dense.search(query, top_k=pool_k, filters=filters)

        fused_scores: dict[int, float] = {}
        card_map: dict[int, RetrievalResult] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            fused_scores[hit.card_id] = (
                fused_scores.get(hit.card_id, 0.0)
                + self.bm25_weight / (self.rrf_k + rank)
            )
            card_map[hit.card_id] = hit

        for rank, hit in enumerate(dense_hits, start=1):
            fused_scores[hit.card_id] = (
                fused_scores.get(hit.card_id, 0.0)
                + self.dense_weight / (self.rrf_k + rank)
            )
            card_map.setdefault(hit.card_id, hit)

        ranked_ids = sorted(
            fused_scores, key=lambda cid: fused_scores[cid], reverse=True
        )[:top_k]

        return [
            RetrievalResult(
                card_id=card_map[cid].card_id,
                name=card_map[cid].name,
                score=fused_scores[cid],
                kind=card_map[cid].kind,
                card_type=card_map[cid].card_type,
                text=card_map[cid].text,
            )
            for cid in ranked_ids
        ]