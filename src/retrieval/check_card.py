"""Agent-facing check_card tool with metadata filtering (pool, zone, card_type).

Provides a single entry point for the LLM duel agent and evaluation scripts,
always returning canonical YGOPRODeck integer card IDs.

`decks_only=True` indexes only the cards of the deck files (data/decks/*.json), about 100
cards instead of the whole database. The pool filter is applied before ranking, so a query
filtered to a deck is ranked among the same cards either way: the dense and cross-encoder scores
are the same, only BM25's IDF changes (it is computed on the indexed corpus). The duel agent uses
this index (it only plays these decks, and the tool loads in seconds); the retrieval evaluation
uses the whole database.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.retrieval.base import CardRetriever

DEFAULT_CARDS_PATH = Path("data/cards.json")
DEFAULT_DECKS_DIR = Path("data/decks")


def _load_deck_ids(decks_dir: Path) -> dict[str, set[int]]:
    pools: dict[str, set[int]] = {}
    if not decks_dir.exists():
        return pools
    for path in decks_dir.glob("*.json"):
        cards = json.loads(path.read_text(encoding="utf-8"))
        pools[path.stem.lower()] = {int(c["id"]) for c in cards}
    return pools


def deck_documents(cards_path: Path | str = DEFAULT_CARDS_PATH,
                   decks_dir: Path | str = DEFAULT_DECKS_DIR) -> list:
    """The preprocessed documents of the cards found in the deck files, and only those."""
    from src.preprocessing.cards import load_and_preprocess_cards

    ids = set().union(*_load_deck_ids(Path(decks_dir)).values())
    docs = [d for d in load_and_preprocess_cards(cards_path) if d.card_id in ids]
    missing = ids - {d.card_id for d in docs}
    if missing:
        raise ValueError(f"deck cards missing from {cards_path}: {sorted(missing)}")
    return docs


def retriever_from_documents(retriever_name: str, docs: list) -> CardRetriever:
    """The same four retrievers, built on a given list of documents. The dense index is small
    and encoded in memory (no cache on disk: the cache of the whole database stays untouched)."""
    from src.retrieval.bm25_cards import BM25CardRetriever

    if retriever_name == "bm25":
        return BM25CardRetriever(docs)
    from src.retrieval.dense_cards import DenseCardRetriever

    dense = DenseCardRetriever(docs, index_dir=None)
    if retriever_name == "dense":
        return dense
    from src.retrieval.hybrid_cards import HybridCardRetriever

    hybrid = HybridCardRetriever(bm25=BM25CardRetriever(docs), dense=dense)
    if retriever_name == "hybrid":
        return hybrid
    if retriever_name == "rerank":
        from src.retrieval.rerank_cards import RerankCardRetriever

        return RerankCardRetriever(hybrid=hybrid)
    raise ValueError(f"Unknown retriever: {retriever_name}")


class CheckCardTool:
    """High-level wrapper around a CardRetriever supporting game-state filters."""

    def __init__(
        self,
        retriever: CardRetriever,
        deck_pools: dict[str, set[int]] | None = None,
    ) -> None:
        self.retriever = retriever
        self.deck_pools = deck_pools or {}

    @classmethod
    def create(
        cls,
        retriever_name: str = "rerank",
        cards_path: Path | str = DEFAULT_CARDS_PATH,
        decks_dir: Path | str = DEFAULT_DECKS_DIR,
        decks_only: bool = False,
    ) -> CheckCardTool:
        if decks_only:
            retriever = retriever_from_documents(retriever_name, deck_documents(cards_path, decks_dir))
            return cls(retriever=retriever, deck_pools=_load_deck_ids(Path(decks_dir)))
        if retriever_name == "bm25":
            from src.retrieval.bm25_cards import BM25CardRetriever

            retriever: CardRetriever = BM25CardRetriever.from_json(cards_path)
        elif retriever_name == "dense":
            from src.retrieval.dense_cards import DenseCardRetriever

            retriever = DenseCardRetriever.from_json(cards_path)
        elif retriever_name == "hybrid":
            from src.retrieval.hybrid_cards import HybridCardRetriever

            retriever = HybridCardRetriever.from_json(cards_path)
        elif retriever_name == "rerank":
            from src.retrieval.rerank_cards import RerankCardRetriever

            retriever = RerankCardRetriever.from_json(cards_path)
        else:
            raise ValueError(f"Unknown retriever: {retriever_name}")

        return cls(retriever=retriever, deck_pools=_load_deck_ids(Path(decks_dir)))

    def __call__(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        zone_card_ids: dict[str, list[int] | set[int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Search cards and return dicts with canonical `card_id` fields.

        Supported `filters` keys:
          - pool: deck name (e.g. "yugi", "kaiba", "yugi_playable", "kaiba_playable")
                  or a key in `zone_card_ids` (e.g. "my_decklist", "opponent_decklist")
          - zone: key in `zone_card_ids` (e.g. "hand", "graveyard", "field")
          - card_ids: explicit list/set of allowed integer card IDs
          - kind: "monster", "spell", or "trap"
          - card_type: exact YGOPRODeck card type (e.g. "Trap Card")
          - attribute / race: optional monster/card attributes
        """
        resolved = self._resolve_filters(filters, zone_card_ids)
        hits = self.retriever.search(query=query, top_k=top_k, filters=resolved)
        return [hit.to_dict() for hit in hits]

    def _resolve_filters(
        self,
        filters: dict[str, Any] | None,
        zone_card_ids: dict[str, list[int] | set[int]] | None,
    ) -> dict[str, Any] | None:
        if not filters:
            return None

        resolved = dict(filters)
        allowed_ids: set[int] | None = None

        if "card_ids" in resolved and resolved["card_ids"] is not None:
            allowed_ids = {int(cid) for cid in resolved["card_ids"]}

        pool_key = resolved.pop("pool", None)
        if pool_key:
            key = str(pool_key).lower()
            pool_ids = None
            if zone_card_ids and key in zone_card_ids:
                pool_ids = {int(cid) for cid in zone_card_ids[key]}
            elif key in self.deck_pools:
                pool_ids = self.deck_pools[key]
            if pool_ids is not None:
                allowed_ids = pool_ids if allowed_ids is None else (allowed_ids & pool_ids)

        zone_key = resolved.pop("zone", None)
        if zone_key and zone_card_ids:
            key = str(zone_key).lower()
            if key in zone_card_ids:
                z_ids = {int(cid) for cid in zone_card_ids[key]}
                allowed_ids = z_ids if allowed_ids is None else (allowed_ids & z_ids)

        if allowed_ids is not None:
            resolved["card_ids"] = allowed_ids

        return resolved or None


if __name__ == "__main__":
    tool = CheckCardTool.create(retriever_name="hybrid")
    res = tool(
        "trap that destroys a monster when it is summoned",
        top_k=3,
        filters={"pool": "kaiba", "kind": "trap"},
    )
    for rank, item in enumerate(res, start=1):
        print(f"{rank}. [{item['card_id']}] {item['name']} ({item['kind']}) — score={item['score']:.4f}")