import json

import pytest

from src.engine.cards import CardData, Kind, load_deck
from src.engine.state import GameState, Pos, new_game


@pytest.fixture
def decks():
    return (load_deck("data/decks/yugi_playable.json"),
            load_deck("data/decks/kaiba_playable.json"))


def test_new_game_deals_five_cards(decks):
    s = new_game(*decks, seed=42)
    for p in s.players:
        assert len(p.hand) == 5 and len(p.deck) == 35 and p.lp == 8000
    s.check_invariants()


def test_uids_are_unique_even_for_copies(decks):
    s = new_game(*decks, seed=42)
    uids = [c.uid for c in s.all_cards()]
    assert len(uids) == len(set(uids)) == 80


def test_same_seed_same_shuffle(decks):
    a, b, c = (new_game(*decks, seed=k) for k in (1, 1, 2))
    names = lambda s: [x.data.name for x in s.players[0].deck]
    assert names(a) == names(b)
    assert names(a) != names(c)


def test_invariant_counts_by_owner(decks):
    """Monster Reborn on an opponent's monster moves it to my zone; ownership stays."""
    s = new_game(*decks, seed=42)
    opp = s.players[1]
    stolen = next(c for c in opp.deck if c.data.kind == Kind.MONSTER)
    opp.deck.remove(stolen)
    stolen.controller, stolen.pos = 0, Pos.ATK
    s.players[0].monsters[0] = stolen
    s.check_invariants()
    assert stolen.owner == 1


def test_invariant_catches_lost_card(decks):
    s = new_game(*decks, seed=42)
    s.players[0].hand.pop()
    with pytest.raises(AssertionError):
        s.check_invariants()


def test_modifiers_never_go_below_zero():
    from src.engine.state import CardInstance
    c = CardInstance(0, CardData(1, "X", Kind.MONSTER, atk=300, defense=200), 0, 0)
    c.atk_mod, c.def_mod = -500, 500
    assert c.atk == 0 and c.defense == 700


def test_json_round_trip(decks):
    s = new_game(*decks, seed=42)
    m = s.players[0].hand.pop()
    m.pos, m.turn_placed = Pos.SET, 1
    s.players[0].monsters[2] = m
    restored = GameState.from_dict(json.loads(json.dumps(s.to_dict())))
    assert restored == s
    assert restored.find_on_field(m.uid).pos == Pos.SET
