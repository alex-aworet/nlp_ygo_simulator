"""Hybrid RRF + Cross-Encoder re-ranker for Yu-Gi-Oh! cards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sentence_transformers import CrossEncoder

from src.retrieval.base import RetrievalResult
from src.retrieval.hybrid_cards import HybridCardRetriever

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankCardRetriever:
    """Two-stage retriever: Hybrid RRF top-50 candidates re-ranked by a cross-encoder."""

    name = "rerank"

    def __init__(
        self,
        hybrid: HybridCardRetriever,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        rerank_top_k: int = 50,
    ) -> None:
        self.hybrid = hybrid
        self.reranker_model = reranker_model
        self.rerank_top_k = rerank_top_k
        self.cross_encoder = CrossEncoder(reranker_model)

    @classmethod
    def from_json(
        cls,
        json_path: Path | str = "data/cards.json",
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        rerank_top_k: int = 50,
    ) -> RerankCardRetriever:
        hybrid = HybridCardRetriever.from_json(json_path)
        return cls(
            hybrid=hybrid,
            reranker_model=reranker_model,
            rerank_top_k=rerank_top_k,
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        candidates = self.hybrid.search(
            query,
            top_k=max(self.rerank_top_k, top_k),
            filters=filters,
        )
        if not candidates:
            return []

        pairs = [(query, cand.text) for cand in candidates]
        scores = self.cross_encoder.predict(pairs)

        rescored = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )[:top_k]

        return [
            RetrievalResult(
                card_id=cand.card_id,
                name=cand.name,
                score=float(score),
                kind=cand.kind,
                card_type=cand.card_type,
                text=cand.text,
            )
            for cand, score in rescored
        ]