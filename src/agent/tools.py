"""The agent's tools, backed by the team's retrieval systems (docs/tools_contract.md).

- check_card: src/retrieval/check_card.py (Prudhomme), hybrid BM25 + dense + cross-encoder
  re-ranker, on the index of the deck cards only (`decks_only`, 71 cards: the agent only plays
  these decks). The query is a description written by the model; the pool is a deck, and a kind
  filter ("monster", or spells and traps) comes from where the card is looked for.
- check_rules: src/retrieval/check_rules.py (Gabrielle), cross-encoder re-ranker over the `###`
  sections of data/rules/RULES.md.
- card_text: the text of a card the agent can name (its own cards, the opponent's face-up cards).
  This is a dictionary lookup, not retrieval: a card name is an entity, found by matching
  (project plan, "name lookups go through a dictionary").

The retrieval models are loaded once per process, on the first search. Tests swap the backend for
a lexical one (`set_backend(LexicalBackend())`), which needs no model.
"""
from functools import lru_cache

from . import lookup

# The agent names the decks "yugi" and "kaiba" (its "hat"); the decks played are the playable ones.
DECK_POOL = {"yugi": "yugi_playable", "kaiba": "kaiba_playable"}


def engine_info(name: str) -> dict:
    """How the engine plays a card: scripted (with its R-EFF section), vanilla or normal."""
    c = lookup.card_catalogue().get(name)
    if c is None:
        return {"engine": None, "rules_id": None}
    return {"engine": c["engine"], "rules_id": c["rules_id"]}


class RetrievalBackend:
    """The real tools."""
    name = "retrieval"

    def __init__(self, card_retriever: str = "rerank", rules_retriever: str = "rerank"):
        self.card_retriever, self.rules_retriever = card_retriever, rules_retriever

    @lru_cache(maxsize=1)
    def _card_tool(self):
        from src.retrieval.check_card import CheckCardTool
        return CheckCardTool.create(retriever_name=self.card_retriever, decks_only=True)

    def check_card(self, query: str, pool: str = "all", kind=None, k: int = 3) -> dict:
        tool = self._card_tool()
        if pool == "all":
            ids = tool.deck_pools["yugi_playable"] | tool.deck_pools["kaiba_playable"]
            filters = {"card_ids": ids}
        else:
            filters = {"pool": DECK_POOL[pool]}
        if kind:
            filters["kind"] = kind
        hits = tool(query, top_k=k, filters=filters)
        return {"tool": "check_card", "query": query, "pool": pool, "kind": kind,
                "match": "search", "retriever": self.card_retriever,
                "results": [{"name": h["name"], "kind": h["kind"], "card_id": h["card_id"],
                             "text": h["text"], "score": round(float(h["score"]), 4),
                             **engine_info(h["name"])} for h in hits]}

    def check_rules(self, question: str, k: int = 2) -> dict:
        from src.retrieval.check_rules import check_rules
        return {**check_rules(question, k=k, retriever=self.rules_retriever),
                "retriever": self.rules_retriever}


class LexicalBackend:
    """The first, temporary tools (lookup.py: BM25 over the deck cards and the rules), for tests
    and for a machine without the retrieval models. Same output as RetrievalBackend."""
    name = "lexical"

    def check_card(self, query: str, pool: str = "all", kind=None, k: int = 3) -> dict:
        res = lookup.check_card(query, pool=pool, k=len(lookup.card_catalogue()))
        kinds = None if kind is None else ({kind} if isinstance(kind, str) else set(kind))
        hits = [c for c in res["results"] if kinds is None or c["kind"] in kinds][:k]
        return {**res, "kind": kind, "retriever": "lexical",
                "results": [{**c, "text": c["text"]} for c in hits]}

    def check_rules(self, question: str, k: int = 2) -> dict:
        return {**lookup.check_rules(question, k=k), "retriever": "lexical"}


_BACKEND = None


def backend():
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = RetrievalBackend()
    return _BACKEND


def set_backend(b) -> None:
    """Swap the tools (tests: LexicalBackend). None goes back to the real tools."""
    global _BACKEND
    _BACKEND = b


def card_text(name: str) -> dict:
    """The card's text, from the deck catalogue (dictionary lookup)."""
    c = lookup.card_catalogue().get(name)
    return {"tool": "card_text", "query": name, "results": [c] if c else []}
