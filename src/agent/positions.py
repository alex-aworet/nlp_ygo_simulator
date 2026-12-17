"""Build game positions by hand: few-shot examples, demo scenarios, benchmark positions.

A position is a GameState placed card by card, then wrapped in an Engine with Engine.from_state,
so the moves and the view come from the real engine and not from text written by hand.
Same idea as tests/engine/helpers.Board, kept in src/ because the agent needs it at run time.
"""
from src.engine.cards import CardData
from src.engine.effects import EFFECTS
from src.engine.engine import Engine
from src.engine.state import CardInstance, GameState, Phase, PlayerState, Pos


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

    def monster(self, data: CardData, p: int = 0, pos: Pos = Pos.ATK, placed: int = 1) -> CardInstance:
        c = self._card(data, p)
        c.pos, c.turn_placed = pos, placed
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
