"""F5: applying moves, response windows and battle."""
import random
from dataclasses import replace

import pytest

from src.engine.cards import load_deck
from src.engine.engine import Engine, IllegalMove
from src.engine.moves import MT, Move
from src.engine.state import Phase, Pos

from .helpers import BIG, FLIP, LV4, LV4B, LV7, SPELL, TRAP, Board, effect


def find_move(eng, type_, card=None, **kw):
    return next(m for m in eng.legal_moves() if m.type == type_
                and (card is None or m.card == card)
                and all(getattr(m, k) == v for k, v in kw.items()))


# ------------------------------------------------------------------- battle
def battle(attacker_atk, target, target_pos):
    """Player 0 attacks a player-1 monster; returns (engine, attacker, defender)."""
    b = Board(phase=Phase.BATTLE)
    a = b.monster(attacker_atk)
    d = b.monster(target, p=1, pos=target_pos)
    eng = b.engine()
    eng.step(find_move(eng, MT.ATTACK, a.uid))
    return eng, a, d


def on_field(eng, c):
    return eng.s.find_on_field(c.uid) is not None


def lp(eng):
    return [p.lp for p in eng.s.players]


def test_atk_vs_atk_higher():
    eng, a, d = battle(BIG, LV4, Pos.ATK)                 # 1700 vs 1400
    assert on_field(eng, a) and not on_field(eng, d) and lp(eng) == [8000, 7700]


def test_atk_vs_atk_equal():
    eng, a, d = battle(LV4, LV4, Pos.ATK)
    assert not on_field(eng, a) and not on_field(eng, d) and lp(eng) == [8000, 8000]


def test_atk_vs_atk_lower():
    eng, a, d = battle(LV4, BIG, Pos.ATK)                 # 1400 vs 1700
    assert not on_field(eng, a) and on_field(eng, d) and lp(eng) == [7700, 8000]


def test_atk_vs_def_higher():
    eng, a, d = battle(BIG, LV4, Pos.DEF)                 # 1700 vs DEF 1200
    assert not on_field(eng, d) and lp(eng) == [8000, 8000]


def test_atk_vs_def_equal():
    eng, a, d = battle(LV4, LV4B, Pos.DEF)                # 1400 vs DEF 1400
    assert on_field(eng, a) and on_field(eng, d) and lp(eng) == [8000, 8000]


def test_atk_vs_def_lower():
    eng, a, d = battle(LV4B, LV4B, Pos.DEF)               # 1300 vs DEF 1400
    assert on_field(eng, a) and on_field(eng, d) and lp(eng) == [7900, 8000]


def test_direct_attack():
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV7)
    eng = b.engine()
    eng.step(find_move(eng, MT.DIRECT_ATTACK, a.uid))
    assert lp(eng) == [8000, 5500] and a.attacked


def test_attacking_face_down_flips_it():
    eng, a, d = battle(LV7, LV4, Pos.SET)                 # 2500 vs DEF 1200
    assert not on_field(eng, d)
    assert any(e["kind"] == "flip" for e in eng.s.log)


def test_lethal_damage_ends_the_game():
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV7)
    b.s.players[1].lp = 2000
    eng = b.engine()
    eng.step(find_move(eng, MT.DIRECT_ATTACK, a.uid))
    assert eng.s.winner == 0 and eng.legal_moves() == []


# --------------------------------------------------------- waboku-like trap
def waboku():
    def resolve(eng, card, targets):
        p = eng.s.players[card.controller]
        p.no_battle_damage = p.no_battle_destroy = True
    return effect(can_respond=lambda s, c, w: w.event == "attack", resolve=resolve, window="attack")


def test_waboku_prevents_battle_damage_and_destruction():
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV7)                                    # 2500
    d = b.monster(LV4, p=1)                               # 1400 in attack
    b.st(TRAP, p=1)
    eng = b.engine({"Test Trap": waboku()})
    eng.step(find_move(eng, MT.ATTACK, a.uid))
    assert eng.decider() == 1                             # attack window for player 1
    eng.step(find_move(eng, MT.RESPOND))
    assert on_field(eng, d) and lp(eng) == [8000, 8000]
    assert eng.s.window is None and eng.decider() == 0


# ------------------------------------------------------------------ summons
def test_normal_summon():
    b = Board()
    c = b.hand(LV4)
    eng = b.engine()
    eng.step(find_move(eng, MT.NORMAL_SUMMON, c.uid))
    assert c.pos == Pos.ATK and c.turn_placed == 3 and eng.s.players[0].normal_summon_used
    assert eng.s.players[0].monsters[0] is c


def test_tribute_summon_tributes_are_not_destroyed():
    b = Board()
    dm = b.hand(LV7)
    m1, m2 = b.monster(LV4), b.monster(LV4B)
    eng = b.engine()
    eng.step(find_move(eng, MT.TRIBUTE_SUMMON, dm.uid))
    gy = eng.s.players[0].graveyard
    assert m1 in gy and m2 in gy and dm.pos == Pos.ATK
    kinds = [e["kind"] for e in eng.s.log]
    assert kinds.count("tribute") == 2 and "destroy" not in kinds


def test_set_monster_hides_the_name_and_opens_no_window():
    b = Board()
    c = b.hand(LV4)
    b.st(TRAP, p=1)
    eng = b.engine({"Test Trap": effect(can_respond=lambda s, c, w: True, resolve=lambda *a: None)})
    eng.step(find_move(eng, MT.SET_MONSTER, c.uid))
    entry = eng.s.log[-1]
    assert c.pos == Pos.SET and eng.s.window is None
    assert "card" not in entry and "Celtic Guardian" not in entry["text"]


def test_set_spell_trap():
    b = Board()
    c = b.hand(TRAP)
    eng = b.engine()
    eng.step(find_move(eng, MT.SET_ST, c.uid))
    assert eng.s.players[0].spells[0] is c and c.turn_placed == 3 and c.pos == Pos.SET
    assert "Test Trap" not in eng.s.log[-1]["text"]


def test_flip_summon_resolves_flip_effect_then_window():
    order = []
    b = Board()
    bug = b.monster(FLIP, pos=Pos.SET, placed=1)
    b.st(TRAP, p=1)
    effects = {
        "Man-Eater Bug": effect(resolve=lambda eng, c, t: order.append("flip")),
        "Test Trap": effect(can_respond=lambda s, c, w: w.event == "summon",
                            resolve=lambda eng, c, t: order.append("trap")),
    }
    eng = b.engine(effects)
    eng.step(find_move(eng, MT.FLIP_SUMMON, bug.uid))
    assert bug.pos == Pos.ATK and bug.pos_changed and eng.decider() == 1
    eng.step(find_move(eng, MT.RESPOND))
    assert order == ["flip", "trap"]


def test_change_position():
    b = Board()
    m = b.monster(LV4, placed=1)
    eng = b.engine()
    eng.step(find_move(eng, MT.CHANGE_POS, m.uid))
    assert m.pos == Pos.DEF and m.pos_changed
    assert not any(x.type == MT.CHANGE_POS for x in eng.legal_moves())


# ----------------------------------------------------------------- windows
def trap_hole():
    return effect(can_respond=lambda s, c, w: w.event == "summon" and s.find(w.source_uid).atk >= 1000,
                  resolve=lambda eng, c, t: eng.destroy(eng.s.find(eng.s.window.source_uid)))


def test_summon_window_trap_destroys_summoned_monster():
    b = Board()
    c = b.hand(BIG)
    b.st(TRAP, p=1)
    eng = b.engine({"Test Trap": trap_hole()})
    eng.step(find_move(eng, MT.NORMAL_SUMMON, c.uid))
    assert eng.decider() == 1
    assert [m.type for m in eng.legal_moves()] == [MT.RESPOND, MT.PASS]
    eng.step(find_move(eng, MT.RESPOND))
    assert c in eng.s.players[0].graveyard and eng.decider() == 0
    assert eng.s.players[1].spells == [None] * 5            # the trap went to the graveyard


def test_no_window_when_no_eligible_trap():
    b = Board()
    c = b.hand(replace(LV4, name="Weak", atk=500))   # ATK < 1000
    b.st(TRAP, p=1)
    eng = b.engine({"Test Trap": trap_hole()})
    eng.step(find_move(eng, MT.NORMAL_SUMMON, c.uid))
    assert eng.s.window is None and eng.decider() == 0


def test_pass_resolves_the_paused_attack():
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV7)
    b.st(TRAP, p=1)
    eng = b.engine({"Test Trap": waboku()})
    eng.step(find_move(eng, MT.DIRECT_ATTACK, a.uid))
    assert lp(eng) == [8000, 8000]                          # paused during the window
    eng.step(Move(MT.PASS))
    assert lp(eng) == [8000, 5500]
    assert not any(e["kind"] == "pass" for e in eng.s.log)  # passing is not revealed


def test_attack_lost_if_target_leaves_the_field():
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV7)
    d = b.monster(LV4, p=1)
    b.st(TRAP, p=1)
    kill_target = effect(can_respond=lambda s, c, w: True,
                         resolve=lambda eng, c, t: eng.destroy(eng.s.find(eng.s.window.target_uid)))
    eng = b.engine({"Test Trap": kill_target})
    eng.step(find_move(eng, MT.ATTACK, a.uid))
    eng.step(find_move(eng, MT.RESPOND))
    assert not on_field(eng, d) and lp(eng) == [8000, 8000] and a.attacked
    assert eng.s.log[-1]["kind"] == "attack_lost"


def test_flip_effect_resolves_before_damage():
    """Man-Eater Bug attacked face-down destroys the attacker: no damage calculation."""
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV4B)                                     # 1300 vs DEF 600 would win
    bug = b.monster(FLIP, p=1, pos=Pos.SET)
    def kill_strongest(eng, card, targets):
        opp = eng.s.players[1 - card.controller].field_monsters()
        eng.destroy(max(opp, key=lambda m: m.atk))
    eng = b.engine({"Man-Eater Bug": effect(resolve=kill_strongest)})
    eng.step(find_move(eng, MT.ATTACK, a.uid))
    assert not on_field(eng, a) and on_field(eng, bug) and bug.pos == Pos.DEF
    assert lp(eng) == [8000, 8000]


# ------------------------------------------------------------------ spells
def test_spell_from_hand_resolves_and_goes_to_graveyard():
    b = Board()
    sp = b.hand(SPELL)
    eng = b.engine({"Test Spell": effect(resolve=lambda eng, c, t: eng.heal(c.controller, 1000))})
    eng.step(find_move(eng, MT.ACTIVATE, sp.uid))
    assert lp(eng) == [9000, 8000]
    assert sp in eng.s.players[0].graveyard and eng.s.players[0].spells == [None] * 5


# ------------------------------------------------------------------- safety
def test_illegal_move_is_rejected_and_changes_nothing():
    b = Board()
    c = b.hand(LV7)                                         # no tributes available
    eng = b.engine()
    before = eng.s.to_dict()
    with pytest.raises(IllegalMove):
        eng.step(Move(MT.NORMAL_SUMMON, c.uid))
    with pytest.raises(IllegalMove):
        eng.step_index(99)
    assert eng.s.to_dict() == before


@pytest.fixture(scope="module")
def decks():
    return (load_deck("data/decks/yugi_playable.json"),
            load_deck("data/decks/kaiba_playable.json"))


@pytest.mark.parametrize("seed", range(30))
def test_random_games_run_to_the_end(decks, seed):
    rng = random.Random(seed)
    eng = Engine(*decks, seed=seed, first=seed % 2)
    while eng.s.winner is None:
        moves = eng.legal_moves()
        pool = [m for m in moves if m.type != MT.END_TURN] if rng.random() < 0.9 else moves
        eng.step(rng.choice(pool or moves))
        eng.s.check_invariants()
    for e in eng.s.log:
        if e["kind"] in ("set_monster", "set_spell_trap"):
            assert "card" not in e
