"""Temporary backend for the agent's tools: check_card and check_rules (docs/tools_contract.md).

The real retrieval systems are built in src/retrieval by the card and rules owners. This module
gives the agent the same interface now, with the simplest sound method:
- an exact-name lookup first (a gazetteer of the 2 decklists: a card name is an entity, it should be
  found by matching, not by similarity);
- otherwise Okapi BM25 over the card texts or over the `###` sections of data/rules/RULES.md.

BM25 scores a document d for a query q as
    sum over terms t of q:  idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
k1 = 1.5 limits how much a repeated word counts (saturation); b = 0.75 normalises by document length.
These are the usual defaults (Robertson & Zaragoza, 2009); they are not tuned here.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from src.engine.cards import SCRIPTED, VANILLA, Kind, load_deck

RULES_PATH = Path("data/rules/RULES.md")
DECK_PATHS = {"yugi": Path("data/decks/yugi_playable.json"),
              "kaiba": Path("data/decks/kaiba_playable.json")}
SEAT_DECK = {0: "yugi", 1: "kaiba"}

K1, B = 1.5, 0.75

# Function words that carry no meaning for matching (kept short on purpose: words like "not",
# "can" or "attack" matter in rules questions and must stay).
STOPWORDS = frozenset("""a an the of to in on at for by with and or is are be it its this that
these those as from your you their do does if then so when what which who how""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words, hyphenated names split (Man-Eater -> man, eater), stopwords removed."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


@dataclass
class BM25:
    docs: list[list[str]]
    k1: float = K1
    b: float = B
    df: Counter = field(init=False)
    avgdl: float = field(init=False)

    def __post_init__(self):
        self.df = Counter(t for d in self.docs for t in set(d))
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        self.tfs = [Counter(d) for d in self.docs]

    def idf(self, t: str) -> float:
        n = len(self.docs)
        return math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tfs, self.docs):
            s = 0.0
            for t in query:
                if tf[t]:
                    s += self.idf(t) * tf[t] * (self.k1 + 1) / (
                        tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


# --------------------------------------------------------------------------- rules
@lru_cache(maxsize=1)
def rule_sections(path: Path = RULES_PATH) -> list[dict]:
    """The `###` sections of RULES.md: one self-contained rule each, with its stable ID."""
    sections, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^### (R-[A-Z]+-\d+) (.+)$", line)
        if m:
            cur = {"id": m.group(1), "title": m.group(2).strip(), "lines": []}
            sections.append(cur)
        elif line.startswith("## ") or line.startswith("---"):
            cur = None
        elif cur is not None:
            cur["lines"].append(line)
    return [{"id": s["id"], "title": s["title"], "text": "\n".join(s["lines"]).strip()}
            for s in sections]


@lru_cache(maxsize=1)
def _rules_index():
    secs = rule_sections()
    return secs, BM25([tokenize(s["title"] + " " + s["text"]) for s in secs])


def effect_rule_ids() -> dict[str, str]:
    """Card name -> its R-EFF section, read from the section titles ("Trap Hole (Trap)")."""
    return {s["title"].split(" (")[0]: s["id"] for s in rule_sections()
            if s["id"].startswith("R-EFF-") and "(" in s["title"]}


def check_rules(question: str, k: int = 2) -> dict:
    secs, bm25 = _rules_index()
    scores = bm25.scores(tokenize(question))
    best = sorted(range(len(secs)), key=lambda i: -scores[i])[:k]
    return {"tool": "check_rules", "question": question,
            "results": [{**secs[i], "score": round(scores[i], 3)} for i in best if scores[i] > 0]}


# --------------------------------------------------------------------------- cards
@lru_cache(maxsize=1)
def card_catalogue() -> dict[str, dict]:
    """One record per distinct card name of the 2 playable decks."""
    eff_ids = effect_rule_ids()
    cards: dict[str, dict] = {}
    for deck, path in DECK_PATHS.items():
        for c in load_deck(path):
            if c.name in cards:
                if deck not in cards[c.name]["decks"]:
                    cards[c.name]["decks"].append(deck)
                continue
            monster = c.kind == Kind.MONSTER
            engine = ("scripted" if c.name in SCRIPTED else
                      "vanilla" if c.name in VANILLA else "normal")
            cards[c.name] = {
                "name": c.name, "kind": c.kind.value,
                "level": c.level if monster else None,
                "atk": c.atk if monster else None,
                "defense": c.defense if monster else None,
                "decks": [deck], "text": c.text, "engine": engine,
                "rules_id": eff_ids.get(c.name) if engine == "scripted"
                else ("R-EFF-20" if engine == "vanilla" else None),
            }
    return cards


@lru_cache(maxsize=None)
def decklist(deck: str) -> tuple:
    """The 40 cards of a deck, copies included. Both decklists are known to both players."""
    return tuple(load_deck(DECK_PATHS[deck]))


def _pool_names(pool: str, seat: int | None) -> list[str]:
    cards = card_catalogue()
    if pool == "all":
        return list(cards)
    if pool in ("my_decklist", "opp_decklist"):
        if seat not in SEAT_DECK:
            raise ValueError(f"pool {pool!r} needs seat 0 or 1")
        pool = SEAT_DECK[seat] if pool == "my_decklist" else SEAT_DECK[1 - seat]
    if pool not in DECK_PATHS:
        raise ValueError(f"unknown pool {pool!r}")
    return [n for n, c in cards.items() if pool in c["decks"]]


def deck_of(names) -> str | None:
    """The deck a player uses, from the names of their own cards they can see (hand, field,
    graveyard): the deck that holds the cards found in only one decklist. 7 of the 61 card names
    are in both decks (15 % of the copies), so a 5-card hand almost always decides it. None while
    no seen card decides it, or if the cards point to both decks (a card not from these decks)."""
    cards = card_catalogue()
    found = {cards[n]["decks"][0] for n in names if n in cards and len(cards[n]["decks"]) == 1}
    return found.pop() if len(found) == 1 else None


def other_deck(deck: str) -> str:
    return next(d for d in DECK_PATHS if d != deck)


def check_card(query: str, pool: str = "all", k: int = 3, seat: int | None = None) -> dict:
    cards = card_catalogue()
    names = _pool_names(pool, seat)
    out = {"tool": "check_card", "query": query, "pool": pool}
    exact = [n for n in names if n.lower() == query.strip().lower()]
    if exact:
        return {**out, "match": "exact", "results": [{**cards[exact[0]], "score": 1.0}]}
    bm25 = BM25([tokenize(n + " " + cards[n]["text"]) for n in names])
    scores = bm25.scores(tokenize(query))
    best = sorted(range(len(names)), key=lambda i: -scores[i])[:k]
    return {**out, "match": "search",
            "results": [{**cards[names[i]], "score": round(scores[i], 3)} for i in best if scores[i] > 0]}
