"""Shared types and metadata filtering for card retrieval models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol

from src.preprocessing.cards import CardDocument


@dataclass(frozen=True)
class RetrievalResult:
    """Single card hit returned by any retriever."""

    card_id: int
    name: str
    score: float
    kind: str
    card_type: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CardRetriever(Protocol):
    """Common interface implemented by BM25, dense, hybrid, and reranker."""

    name: str

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]: ...


def matches_filters(doc: CardDocument, filters: dict[str, Any] | None) -> bool:
    """Check whether a card matches optional metadata filters.

    Supported filter keys:
      - card_ids: iterable of allowed int card IDs (e.g. a decklist / pool / zone)
      - kind: "monster", "spell", or "trap" (or a collection of them)
      - card_type: exact YGOPRODeck type string (e.g. "Trap Card", "Effect Monster")
      - attribute: monster attribute (e.g. "DARK", "LIGHT")
      - race: card race/subtype (e.g. "Dragon", "Normal", "Continuous")
    """
    if not filters:
        return True

    if "card_ids" in filters and filters["card_ids"] is not None:
        if doc.card_id not in filters["card_ids"]:
            return False

    if "kind" in filters and filters["kind"] is not None:
        allowed = filters["kind"]
        if isinstance(allowed, str):
            if doc.kind != allowed.lower():
                return False
        elif doc.kind not in {str(k).lower() for k in allowed}:
            return False

    if "card_type" in filters and filters["card_type"] is not None:
        if doc.card_type.lower() != str(filters["card_type"]).lower():
            return False

    if "attribute" in filters and filters["attribute"] is not None:
        if (doc.attribute or "").lower() != str(filters["attribute"]).lower():
            return False

    if "race" in filters and filters["race"] is not None:
        if doc.race.lower() != str(filters["race"]).lower():
            return False

    return True