"""Hand-built boards for engine tests."""
from src.engine.cards import CardData, Kind
from src.engine.effects import Effect
from src.engine.engine import Engine
from src.engine.state import CardInstance, GameState, Phase, PlayerState, Pos

LV4 = CardData(1, "Celtic Guardian", Kind.MONSTER, level=4, atk=1400, defense=1200)
LV4B = CardData(2, "Feral Imp", Kind.MONSTER, level=4, atk=1300, defense=1400)
LV7 = CardData(3, "Dark Magician", Kind.MONSTER, level=7, atk=2500, defense=2100)
BIG = CardData(8, "Battle Ox", Kind.MONSTER, level=4, atk=1700, defense=1000)
FLIP = CardData(4, "Man-Eater Bug", Kind.MONSTER, level=2, atk=450, defense=600, effect="Man-Eater Bug")
SPELL = CardData(5, "Test Spell", Kind.SPELL, effect="Test Spell")
TRAP = CardData(7, "Test Trap", Kind.TRAP, effect="Test Trap")


class Board:
    """Empty board on turn 3, player 0 active in Main Phase 1."""
    def __init__(self, turn=3, phase=Phase.MAIN1):
        self.s = GameState(players=[PlayerState(), PlayerState()], turn=turn, phase=phase)
        self._uid = 0

    def card(self, data, owner=0):
        self._uid += 1
        return CardInstance(self._uid, data, owner=owner, controller=owner)

    def hand(self, data, p=0):
        c = self.card(data, p)
        self.s.players[p].hand.append(c)
        return c

    def deck(self, data, p=0, n=1):
        for _ in range(n):
            self.s.players[p].deck.append(self.card(data, p))

    def monster(self, data, p=0, pos=Pos.ATK, placed=1, zone=None):
        c = self.card(data, p)
        c.pos, c.turn_placed = pos, placed
        pl = self.s.players[p]
        pl.monsters[pl.free_monster_zone() if zone is None else zone] = c
        return c

    def st(self, data, p=0, placed=1):
        c = self.card(data, p)
        c.pos, c.turn_placed = Pos.SET, placed
        self.s.players[p].spells[self.s.players[p].free_spell_zone()] = c
        return c

    def engine(self, effects=None) -> Engine:
        self.s.cards_owned = [sum(c.owner == p for c in self.s.all_cards()) for p in (0, 1)]
        return Engine.from_state(self.s, effects if effects is not None else {})


def effect(target_options=None, can_respond=None, resolve=None, window=None):
    """Build a fake Effect from plain functions."""
    class Fake(Effect):
        pass
    e = Fake()
    e.window = window
    if target_options:
        e.target_options = target_options
    if can_respond:
        e.can_respond = can_respond
    if resolve:
        e.resolve = resolve
    return e
