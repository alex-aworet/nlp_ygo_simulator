import json

import pytest

from src.engine.cards import load_deck
from src.engine.engine import HAND_LIMIT, Engine, IllegalMove
from src.engine.state import Phase, Pos


@pytest.fixture(scope="module")
def decks():
    return (load_deck("data/decks/yugi_playable.json"),
            load_deck("data/decks/kaiba_playable.json"))


def test_first_turn_no_draw(decks):
    eng = Engine(*decks, seed=1, first=0)
    s = eng.s
    assert (s.turn, s.active, s.phase) == (1, 0, Phase.MAIN1)
    assert len(s.players[0].hand) == 5 and len(s.players[0].deck) == 35


def test_no_battle_phase_on_turn_1(decks):
    eng = Engine(*decks, seed=1)
    eng.next_phase()
    assert eng.s.phase == Phase.MAIN2


def test_full_phase_sequence_on_turn_2(decks):
    eng = Engine(*decks, seed=1, first=0)
    eng.end_turn()
    s = eng.s
    assert (s.turn, s.active, s.phase) == (2, 1, Phase.MAIN1)
    assert len(s.players[1].hand) == 6                 # second player drew
    phases = []
    for _ in range(2):
        eng.next_phase()
        phases.append(s.phase)
    assert phases == [Phase.BATTLE, Phase.MAIN2]
    eng.next_phase()                                   # Main 2 -> End -> next turn
    assert (s.turn, s.active, s.phase) == (3, 0, Phase.MAIN1)


def test_end_phase_resets_turn_flags(decks):
    eng = Engine(*decks, seed=1, first=0)
    s = eng.s
    m = next(c for c in s.players[1].deck if c.data.atk)   # a monster of the non-turn player
    s.players[1].deck.remove(m)
    m.pos, m.turn_placed = Pos.ATK, 0
    m.attacked = m.pos_changed = True
    m.atk_mod, m.def_mod = 500, 500
    s.players[1].monsters[0] = m
    s.players[0].normal_summon_used = True
    s.players[1].no_battle_damage = s.players[1].no_battle_destroy = True
    eng.end_turn()
    assert not (m.attacked or m.pos_changed) and m.atk_mod == m.def_mod == 0
    assert not s.players[0].normal_summon_used
    assert not (s.players[1].no_battle_damage or s.players[1].no_battle_destroy)


def test_hand_limit_discards_lowest_atk(decks):
    eng = Engine(*decks, seed=1, first=0)
    s = eng.s
    me = s.players[0]
    for _ in range(3):                                 # 8 cards in hand
        me.hand.append(me.deck.pop())
    lowest = sorted(me.hand, key=lambda c: c.atk)[:2]
    eng.end_turn()
    assert len(me.hand) == HAND_LIMIT
    assert all(c in me.graveyard for c in lowest)
    s.check_invariants()


@pytest.mark.parametrize("first", [0, 1])
def test_end_turn_only_game_ends_by_deck_out(decks, first):
    """35 cards left each: the second player cannot draw on turn 72 and loses."""
    eng = Engine(*decks, seed=7, first=first)
    s = eng.s
    while s.winner is None:
        eng.end_turn()
        s.check_invariants()
        assert all(len(p.hand) <= HAND_LIMIT + 1 for p in s.players)   # +1: the card just drawn
    assert s.winner == first and s.turn == 72
    assert s.log[-1] == {"turn": 72, "player": 1 - first, "phase": "draw",
                         "kind": "game_over", "winner": first, "reason": "deck_out"}


def test_no_action_after_game_over(decks):
    eng = Engine(*decks, seed=7)
    while eng.s.winner is None:
        eng.end_turn()
    with pytest.raises(IllegalMove):
        eng.end_turn()
    with pytest.raises(IllegalMove):
        eng.next_phase()


def test_draw_log_hides_the_card(decks):
    eng = Engine(*decks, seed=1)
    eng.end_turn()
    draws = [e for e in eng.s.log if e["kind"] == "draw"]
    assert draws and all("card" not in e and "uid" not in e for e in draws)


def test_same_seed_same_log(decks):
    def run():
        eng = Engine(*decks, seed=3)
        while eng.s.winner is None:
            eng.end_turn()
        return json.dumps(eng.s.log)
    assert run() == run()
