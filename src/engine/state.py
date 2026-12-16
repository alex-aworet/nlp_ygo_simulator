"""Game state (F2): the whole board as plain, serializable dataclasses.

CardData (cards.py) is what a card *is*; CardInstance is one physical copy in
one game, identified by a uid that is unique within that game.
"""
import random
from dataclasses import asdict, dataclass, field
from enum import Enum

from .cards import CardData, Kind

START_LP = 8000
START_HAND = 5
ZONES = 5


class Pos(str, Enum):
    ATK = "atk"   # face-up attack position
    DEF = "def"   # face-up defense position
    SET = "set"   # face-down (defense position for a monster)


class Phase(str, Enum):
    DRAW = "draw"
    MAIN1 = "main1"
    BATTLE = "battle"
    MAIN2 = "main2"
    END = "end"


@dataclass
class CardInstance:
    uid: int
    data: CardData
    owner: int
    controller: int
    pos: Pos | None = None       # None while not on the field
    turn_placed: int = -1        # turn the card arrived on the field
    attacked: bool = False
    pos_changed: bool = False
    atk_mod: int = 0             # temporary bonus until end of turn (Reinforcements)
    def_mod: int = 0             # temporary bonus until end of turn (Castle Walls)

    @property
    def atk(self) -> int:
        return max(0, self.data.atk + self.atk_mod)

    @property
    def defense(self) -> int:
        return max(0, self.data.defense + self.def_mod)

    @property
    def face_up(self) -> bool:
        return self.pos in (Pos.ATK, Pos.DEF)


@dataclass
class PlayerState:
    lp: int = START_LP
    deck: list[CardInstance] = field(default_factory=list)   # top of deck = last element
    hand: list[CardInstance] = field(default_factory=list)
    monsters: list[CardInstance | None] = field(default_factory=lambda: [None] * ZONES)
    spells: list[CardInstance | None] = field(default_factory=lambda: [None] * ZONES)
    graveyard: list[CardInstance] = field(default_factory=list)
    normal_summon_used: bool = False
    no_battle_damage: bool = False       # Waboku
    no_battle_destroy: bool = False      # Waboku

    def field_monsters(self) -> list[CardInstance]:
        return [m for m in self.monsters if m]

    def field_spells(self) -> list[CardInstance]:
        return [s for s in self.spells if s]

    def free_monster_zone(self) -> int | None:
        return next((i for i, m in enumerate(self.monsters) if m is None), None)

    def free_spell_zone(self) -> int | None:
        return next((i for i, s in enumerate(self.spells) if s is None), None)

    def all_cards(self) -> list[CardInstance]:
        """Every card in this player's zones (including cards they control but don't own)."""
        return (self.deck + self.hand + self.graveyard
                + self.field_monsters() + self.field_spells())


@dataclass
class Window:
    """Response window without chains: one player may respond, once."""
    event: str                    # "summon" or "attack"
    responder: int
    source_uid: int               # the summoned monster or the attacker
    target_uid: int | None = None


@dataclass
class GameState:
    players: list[PlayerState]
    turn: int = 1
    active: int = 0
    phase: Phase = Phase.DRAW
    window: Window | None = None
    winner: int | None = None     # 0, 1, or -1 for a draw
    log: list[dict] = field(default_factory=list)
    cards_owned: list[int] = field(default_factory=lambda: [0, 0])  # set at game start

    @property
    def me(self) -> PlayerState:
        return self.players[self.active]

    @property
    def opp(self) -> PlayerState:
        return self.players[1 - self.active]

    def all_cards(self) -> list[CardInstance]:
        return self.players[0].all_cards() + self.players[1].all_cards()

    def find(self, uid: int) -> CardInstance | None:
        """The card with this uid, wherever it is."""
        return next((c for c in self.all_cards() if c.uid == uid), None)

    def find_on_field(self, uid: int) -> CardInstance | None:
        """The card with this uid if it is on the field, else None (e.g. destroyed)."""
        for p in self.players:
            for c in p.field_monsters() + p.field_spells():
                if c.uid == uid:
                    return c
        return None

    def check_invariants(self):
        """Raise AssertionError if the board is inconsistent."""
        cards = self.all_cards()
        uids = [c.uid for c in cards]
        assert len(uids) == len(set(uids)), "a card is in two places at once"
        for p in (0, 1):
            owned = sum(1 for c in cards if c.owner == p)
            assert owned == self.cards_owned[p], f"player {p} owns {owned} cards, expected {self.cards_owned[p]}"
        for i, pl in enumerate(self.players):
            assert len(pl.monsters) == ZONES and len(pl.spells) == ZONES
            for c in pl.field_monsters():
                assert c.controller == i and c.pos is not None and c.data.kind == Kind.MONSTER
            for c in pl.field_spells():
                assert c.controller == i and c.data.kind != Kind.MONSTER
            for c in pl.deck + pl.hand + pl.graveyard:
                assert c.pos is None, f"{c.data.name} has a position off the field"

    # Serialization, for saved game positions (scenarios) and debugging.
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GameState":
        def card(c):
            if c is None:
                return None
            data = CardData(**{**c["data"], "kind": Kind(c["data"]["kind"])})
            return CardInstance(**{**c, "data": data, "pos": Pos(c["pos"]) if c["pos"] else None})

        def player(p):
            lists = {k: [card(c) for c in p[k]]
                     for k in ("deck", "hand", "monsters", "spells", "graveyard")}
            return PlayerState(**{**p, **lists})

        return cls(**{**d,
                      "players": [player(p) for p in d["players"]],
                      "phase": Phase(d["phase"]),
                      "window": Window(**d["window"]) if d["window"] else None})


def new_game(deck0: list[CardData], deck1: list[CardData], seed: int, first: int = 0) -> GameState:
    """Shuffle both decks with the seed, deal 5 cards each, return the starting state."""
    rng = random.Random(seed)
    uids = iter(range(10_000))
    players = []
    for p, deck in enumerate((deck0, deck1)):
        # Shuffle first, then number: a uid must not reveal a card's place in the
        # (known) decklist, or a face-down card's uid would give away its identity.
        shuffled = list(deck)
        rng.shuffle(shuffled)
        cards = [CardInstance(next(uids), c, owner=p, controller=p) for c in shuffled]
        players.append(PlayerState(deck=cards))
    for pl in players:
        for _ in range(START_HAND):
            pl.hand.append(pl.deck.pop())
    return GameState(players=players, active=first,
                     cards_owned=[len(deck0), len(deck1)])
