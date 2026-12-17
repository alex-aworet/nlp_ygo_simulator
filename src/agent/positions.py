"""Build game positions by hand: few-shot examples, benchmark positions, demo scenarios.

A position is a GameState placed card by card, then wrapped in an Engine with Engine.from_state,
so the moves and the view come from the real engine and not from text written by hand.
Positions are described in JSON (data/agent_bench/positions.json) and built by `build`.
"""
import json
from functools import lru_cache
from pathlib import Path

from src.engine.cards import CardData, load_deck
from src.engine.effects import EFFECTS
from src.engine.engine import Engine
from src.engine.state import CardInstance, GameState, Phase, PlayerState, Pos

BENCH = Path("data/agent_bench/positions.json")
DECKS = {0: "data/decks/yugi_playable.json", 1: "data/decks/kaiba_playable.json"}
FILLER = {0: "Feral Imp", 1: "Ryu-Kishin"}      # face-down deck cards, never seen by the agent
POS = {"atk": Pos.ATK, "def": Pos.DEF, "set": Pos.SET}


class Position:
    def __init__(self, turn: int = 3, phase: Phase = Phase.MAIN1, active: int = 0):
        self.s = GameState(players=[PlayerState(), PlayerState()], turn=turn, phase=phase,
                           active=active)
        self._uid = 0

    def _card(self, data: CardData, p: int) -> CardInstance:
        self._uid += 1
        return CardInstance(self._uid, data, owner=p, controller=p)

    def hand(self, data: CardData, p: int = 0) -> CardInstance:
        c = self._card(data, p)
        self.s.players[p].hand.append(c)
        return c

    def deck(self, data: CardData, p: int = 0, n: int = 1) -> None:
        for _ in range(n):
            self.s.players[p].deck.append(self._card(data, p))

    def monster(self, data: CardData, p: int = 0, pos: Pos = Pos.ATK, placed: int = 1,
                pos_changed: bool = False) -> CardInstance:
        c = self._card(data, p)
        c.pos, c.turn_placed, c.pos_changed = pos, placed, pos_changed
        pl = self.s.players[p]
        pl.monsters[pl.free_monster_zone()] = c
        return c

    def spell_trap(self, data: CardData, p: int = 0, placed: int = 1) -> CardInstance:
        c = self._card(data, p)
        c.pos, c.turn_placed = Pos.SET, placed
        pl = self.s.players[p]
        pl.spells[pl.free_spell_zone()] = c
        return c

    def graveyard(self, data: CardData, p: int = 0) -> CardInstance:
        c = self._card(data, p)
        self.s.players[p].graveyard.append(c)
        return c

    def lp(self, p: int, value: int) -> None:
        self.s.players[p].lp = value

    def engine(self, effects=EFFECTS) -> Engine:
        self.s.cards_owned = [sum(c.owner == p for c in self.s.all_cards()) for p in (0, 1)]
        return Engine.from_state(self.s, effects)


# ------------------------------------------------------------------ positions described in JSON
def load_positions(*splits: str) -> list[dict]:
    """Labelled positions of the given splits ("train", "dev", "test"); all of them by default."""
    ps = json.loads(BENCH.read_text(encoding="utf-8"))["positions"]
    return [p for p in ps if not splits or p["split"] in splits]


@lru_cache(maxsize=1)
def deck_cards() -> dict[int, dict[str, CardData]]:
    """Seat -> card name -> CardData, from the playable decks (real ids, stats and effects)."""
    return {seat: {c.name: c for c in load_deck(path)} for seat, path in DECKS.items()}


def build(spec: dict) -> Engine:
    """Engine at the position, with the agent (seat spec['seat']) to decide.

    Monsters are [name, "atk"|"def"|"set"] or [name, pos, "changed"]: "changed" means the monster
    already changed position this turn, so the engine offers no position change for it (R-POS-02).
    A "before" move is played by the opponent first, to open a response window.
    """
    cards = deck_cards()
    me, opp = spec["seat"], 1 - spec["seat"]
    window = spec.get("before")
    b = Position(turn=spec["turn"], phase=Phase(spec["phase"]), active=opp if window else me)
    for p, side in ((me, spec.get("me", {})), (opp, spec.get("opp", {}))):
        deck = cards[p]
        b.lp(p, side.get("lp", 8000))
        for name in side.get("hand", []):
            b.hand(deck[name], p)
        for name, pos, *flags in side.get("monsters", []):
            b.monster(deck[name], p, POS[pos], placed=1, pos_changed="changed" in flags)
        for name in side.get("st", []):
            b.spell_trap(deck[name], p, placed=1)
        for name in side.get("gy", []):
            b.graveyard(deck[name], p)
        b.deck(deck[FILLER[p]], p, n=15)
    eng = b.engine()
    if window:
        found = [m for m in eng.moves_for(opp) if matches(m, window, eng)]
        assert len(found) == 1, f"{spec['id']}: 'before' matches {len(found)} moves"
        eng.step_index(found[0]["index"])
    assert eng.decider() == me, f"{spec['id']}: the agent is not the one to decide"
    return eng


def matches(move: dict, matcher: dict, eng) -> bool:
    """A matcher names a move type, the card played and/or the name of its first target."""
    if "type" in matcher and move["type"] != matcher["type"]:
        return False
    if "card" in matcher and move["card_name"] != matcher["card"]:
        return False
    if "target" in matcher:
        if not move["targets"]:
            return False
        t = eng.find(move["targets"][0])
        if t is None or t.data.name != matcher["target"]:
            return False
    return True


def good_indices(spec: dict, eng, moves: list[dict]) -> set[int]:
    return {m["index"] for m in moves if any(matches(m, g, eng) for g in spec["good"])}
