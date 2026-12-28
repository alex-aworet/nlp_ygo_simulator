"""BM25 baseline retriever for Yu-Gi-Oh! cards."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.preprocessing.cards import CardDocument, load_and_preprocess_cards
from src.retrieval.base import RetrievalResult, matches_filters

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Simple lowercased alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25CardRetriever:
    """Lexical BM25Okapi retriever over preprocessed card documents."""

    name = "bm25"

    def __init__(
        self,
        documents: list[CardDocument],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._corpus_tokens = [tokenize(doc.text) for doc in documents]
        self._bm25 = BM25Okapi(self._corpus_tokens, k1=k1, b=b)

    @classmethod
    def from_json(
        cls,
        json_path: Path | str = "data/cards.json",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25CardRetriever:
        docs = load_and_preprocess_cards(json_path)
        return cls(docs, k1=k1, b=b)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        if filters:
            valid_indices = [
                idx for idx, doc in enumerate(self.documents) if matches_filters(doc, filters)
            ]
            if not valid_indices:
                return []
            valid_scores = scores[valid_indices]
            order = np.argsort(valid_scores)[::-1][:top_k]
            top_indices = [valid_indices[i] for i in order]
        else:
            k = min(top_k, len(self.documents))
            top_indices = np.argpartition(scores, -k)[-k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            RetrievalResult(
                card_id=self.documents[idx].card_id,
                name=self.documents[idx].name,
                score=float(scores[idx]),
                kind=self.documents[idx].kind,
                card_type=self.documents[idx].card_type,
                text=self.documents[idx].text,
            )
            for idx in top_indices
        ]


if __name__ == "__main__":
    retriever = BM25CardRetriever.from_json("data/cards.json")
    test_queries = [
        "trap that destroys a monster when it is summoned",
        "spell that destroys all monsters on the field",
        "special summon a monster from either graveyard",
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        for rank, hit in enumerate(retriever.search(q, top_k=5), start=1):
            print(f"  {rank}. [{hit.card_id}] {hit.name} ({hit.kind}) — score={hit.score:.3f}")