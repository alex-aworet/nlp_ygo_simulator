"""F6: one test per scripted effect, scenario 1 of the brief, random games with effects."""
import random

import pytest

from src.engine.cards import SCRIPTED, CardData, Kind, load_deck
from src.engine.effects import EFFECTS
from src.engine.engine import Engine
from src.engine.moves import MT, Move
from src.engine.state import Phase, Pos

from .helpers import BIG, LV4, LV4B, LV7, Board


def spell(name):
    return CardData(100, name, Kind.SPELL, effect=name)


def trap(name):
    return CardData(200, name, Kind.TRAP, effect=name)


BEWD = CardData(300, "Blue-Eyes White Dragon", Kind.MONSTER, level=8, atk=3000, defense=2500)
WEAK = CardData(301, "Kaibaman", Kind.MONSTER, level=3, atk=200, defense=700)
BUG = CardData(302, "Man-Eater Bug", Kind.MONSTER, level=2, atk=450, defense=600, effect="Man-Eater Bug")
TMASTER = CardData(303, "Trap Master", Kind.MONSTER, level=3, atk=500, defense=1100, effect="Trap Master")


def engine(b):
    return b.engine(EFFECTS)


def moves_of(eng, type_, card=None):
    return [m for m in eng.legal_moves() if m.type == type_ and (card is None or m.card == card)]


def play(eng, type_, card=None, targets=None):
    ms = [m for m in moves_of(eng, type_, card) if targets is None or m.targets == targets]
    eng.step(ms[0])


def on_field(eng, c):
    return eng.s.find_on_field(c.uid) is not None


def lp(eng):
    return [p.lp for p in eng.s.players]


def test_registry_matches_scripted_cards():
    assert set(EFFECTS) == set(SCRIPTED)


# -------------------------------------------------------------------- spells
def test_dark_hole():
    b = Board()
    dh = b.hand(spell("Dark Hole"))
    mine, theirs = b.monster(LV4), b.monster(BIG, p=1)
    eng = engine(b)
    play(eng, MT.ACTIVATE, dh.uid)
    assert not on_field(eng, mine) and not on_field(eng, theirs)
    assert dh in eng.s.players[0].graveyard


def test_dark_hole_needs_a_monster():
    b = Board()
    dh = b.hand(spell("Dark Hole"))
    assert not moves_of(engine(b), MT.ACTIVATE, dh.uid)


def test_monster_reborn_from_opponent_graveyard_opens_no_window():
    b = Board()
    mr = b.hand(spell("Monster Reborn"))
    for _ in range(2):                                     # two identical copies: one move
        c = b.card(BEWD, owner=1)
        b.s.players[1].graveyard.append(c)
    b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    options = moves_of(eng, MT.ACTIVATE, mr.uid)
    assert len(options) == 1
    eng.step(options[0])
    bewd = eng.s.players[0].monsters[0]
    assert bewd.data.name == "Blue-Eyes White Dragon" and bewd.pos == Pos.ATK
    assert bewd.controller == 0 and bewd.owner == 1
    assert eng.s.window is None                            # Trap Hole cannot respond


def test_monster_reborn_needs_a_free_zone():
    b = Board()
    mr = b.hand(spell("Monster Reborn"))
    b.s.players[1].graveyard.append(b.card(BEWD, owner=1))
    for _ in range(5):
        b.monster(LV4)
    assert not moves_of(engine(b), MT.ACTIVATE, mr.uid)


def test_fissure_destroys_lowest_face_up():
    b = Board()
    f = b.hand(spell("Fissure"))
    strong, weak = b.monster(BIG, p=1), b.monster(LV4B, p=1)
    hidden = b.monster(WEAK, p=1, pos=Pos.SET)            # lower ATK but face-down: ignored
    eng = engine(b)
    play(eng, MT.ACTIVATE, f.uid)
    assert not on_field(eng, weak) and on_field(eng, strong) and on_field(eng, hidden)


def test_fissure_ignores_face_down_only():
    b = Board()
    f = b.hand(spell("Fissure"))
    b.monster(LV4, p=1, pos=Pos.SET)
    assert not moves_of(engine(b), MT.ACTIVATE, f.uid)


def test_dian_keto():
    b = Board()
    dk = b.hand(spell("Dian Keto the Cure Master"))
    eng = engine(b)
    play(eng, MT.ACTIVATE, dk.uid)
    assert lp(eng) == [9000, 8000]


def test_de_spell_destroys_a_spell_but_not_a_trap():
    b = Board()
    ds = b.hand(spell("De-Spell"))
    set_spell = b.st(spell("Dark Hole"), p=1)
    set_trap = b.st(trap("Waboku"), p=1)
    eng = engine(b)
    play(eng, MT.ACTIVATE, ds.uid, targets=(set_trap.uid,))
    assert on_field(eng, set_trap)
    assert eng.s.log[-1]["kind"] == "no_effect" and "Waboku" not in eng.s.log[-1]["text"]
    ds2 = b.hand(spell("De-Spell"))
    play(eng, MT.ACTIVATE, ds2.uid, targets=(set_spell.uid,))
    assert not on_field(eng, set_spell)


def test_remove_trap():
    b = Board()
    rt = b.hand(spell("Remove Trap"))
    set_spell = b.st(spell("Dark Hole"), p=1)
    set_trap = b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    assert {m.targets for m in moves_of(eng, MT.ACTIVATE, rt.uid)} == {(set_spell.uid,), (set_trap.uid,)}
    play(eng, MT.ACTIVATE, rt.uid, targets=(set_trap.uid,))
    assert not on_field(eng, set_trap)
    rt2 = b.hand(spell("Remove Trap"))
    play(eng, MT.ACTIVATE, rt2.uid, targets=(set_spell.uid,))
    assert on_field(eng, set_spell)


def test_mystical_space_typhoon_never_targets_itself():
    b = Board()
    mst = b.st(spell("Mystical Space Typhoon"))
    target = b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    assert [m.targets for m in moves_of(eng, MT.ACTIVATE, mst.uid)] == [(target.uid,)]
    play(eng, MT.ACTIVATE, mst.uid)
    assert not on_field(eng, target) and mst in eng.s.players[0].graveyard


def test_giant_trunade_returns_cards_to_owners():
    b = Board()
    gt = b.hand(spell("Giant Trunade"))
    mine = b.st(trap("Waboku"))
    theirs = b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    play(eng, MT.ACTIVATE, gt.uid)
    assert mine in eng.s.players[0].hand and theirs in eng.s.players[1].hand
    assert gt in eng.s.players[0].graveyard
    assert all("Trap Hole" not in e.get("text", "") for e in eng.s.log)   # stayed hidden


# --------------------------------------------------------------------- traps
def test_trap_hole_destroys_normal_summoned_monster():
    b = Board()
    ox = b.hand(BIG)
    b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    play(eng, MT.NORMAL_SUMMON, ox.uid)
    assert eng.decider() == 1
    play(eng, MT.RESPOND)
    assert not on_field(eng, ox)


def test_trap_hole_on_tribute_summon():
    b = Board()
    dm = b.hand(LV7)                                      # Level 7: 2 tributes
    b.monster(LV4), b.monster(LV4B)
    b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    play(eng, MT.TRIBUTE_SUMMON, dm.uid)
    play(eng, MT.RESPOND)
    assert not on_field(eng, dm)


def test_trap_hole_ignores_weak_monsters_and_sets():
    b = Board()
    weak, ox = b.hand(WEAK), b.hand(BIG)
    b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    play(eng, MT.NORMAL_SUMMON, weak.uid)                 # 200 ATK
    assert eng.s.window is None
    b.s.players[0].normal_summon_used = False
    play(eng, MT.SET_MONSTER, ox.uid)                     # a Set is not a summon
    assert eng.s.window is None


def test_just_desserts_is_effect_damage():
    b = Board()
    ox = b.hand(BIG)
    b.monster(LV4)
    b.st(trap("Just Desserts"), p=1)
    b.s.players[0].no_battle_damage = True               # Waboku would not stop it
    eng = engine(b)
    play(eng, MT.NORMAL_SUMMON, ox.uid)
    play(eng, MT.RESPOND)
    assert lp(eng) == [7000, 8000]                       # 2 monsters x 500


def test_reinforcements_changes_the_battle():
    b = Board(phase=Phase.BATTLE)
    ox = b.monster(BIG)                                  # 1700
    guard = b.monster(LV4, p=1)                          # 1400 -> 1900
    b.st(trap("Reinforcements"), p=1)
    eng = engine(b)
    play(eng, MT.ATTACK, ox.uid)
    play(eng, MT.RESPOND, targets=(guard.uid,))
    assert not on_field(eng, ox) and on_field(eng, guard) and lp(eng) == [7800, 8000]
    eng.end_turn()
    assert guard.atk == 1400                             # bonus ends with the turn


def test_castle_walls():
    b = Board(phase=Phase.BATTLE)
    ox = b.monster(BIG)                                  # 1700
    wall = b.monster(LV4, p=1, pos=Pos.DEF)              # DEF 1200 -> 1700: tie
    b.st(trap("Castle Walls"), p=1)
    eng = engine(b)
    play(eng, MT.ATTACK, ox.uid)
    play(eng, MT.RESPOND, targets=(wall.uid,))
    assert on_field(eng, ox) and on_field(eng, wall) and lp(eng) == [8000, 8000]


def test_waboku_only_in_attack_window():
    b = Board()
    ox = b.hand(BIG)
    b.st(trap("Waboku"), p=1)
    eng = engine(b)
    play(eng, MT.NORMAL_SUMMON, ox.uid)
    assert eng.s.window is None                          # no summon window for Waboku


def test_waboku_protects_from_battle():
    b = Board(phase=Phase.BATTLE)
    dm = b.monster(LV7)                                  # 2500
    guard = b.monster(LV4, p=1)                          # 1400
    b.st(trap("Waboku"), p=1)
    eng = engine(b)
    play(eng, MT.ATTACK, dm.uid)
    play(eng, MT.RESPOND)
    assert on_field(eng, guard) and lp(eng) == [8000, 8000]


def test_two_pronged_attack():
    b = Board(phase=Phase.BATTLE)
    ox = b.monster(BIG)
    a, c = b.monster(LV4, p=1), b.monster(LV4B, p=1)
    b.st(trap("Two-Pronged Attack"), p=1)
    eng = engine(b)
    play(eng, MT.ATTACK, ox.uid)
    assert [m.targets for m in moves_of(eng, MT.RESPOND)] == [(a.uid, c.uid, ox.uid)]
    play(eng, MT.RESPOND)
    assert not any(on_field(eng, x) for x in (ox, a, c))
    assert eng.s.log[-1]["kind"] == "attack_stopped"


def test_two_pronged_attack_needs_two_monsters():
    b = Board(phase=Phase.BATTLE)
    ox = b.monster(BIG)
    b.monster(LV4, p=1)
    b.st(trap("Two-Pronged Attack"), p=1)
    eng = engine(b)
    play(eng, MT.ATTACK, ox.uid)
    assert eng.s.window is None                          # not eligible: no window


# ------------------------------------------------------------- flip monsters
def test_man_eater_bug_flip_summon():
    b = Board()
    bug = b.monster(BUG, pos=Pos.SET, placed=1)
    strong, weak = b.monster(BEWD, p=1), b.monster(LV4, p=1)
    eng = engine(b)
    play(eng, MT.FLIP_SUMMON, bug.uid)
    assert not on_field(eng, strong) and on_field(eng, weak)


def test_man_eater_bug_attacked_face_down_destroys_attacker():
    b = Board(phase=Phase.BATTLE)
    ox = b.monster(BIG)
    bug = b.monster(BUG, p=1, pos=Pos.SET)
    eng = engine(b)
    play(eng, MT.ATTACK, ox.uid)
    assert not on_field(eng, ox) and on_field(eng, bug) and lp(eng) == [8000, 8000]


def test_trap_master_destroys_first_set_trap():
    b = Board()
    tm = b.monster(TMASTER, pos=Pos.SET, placed=1)
    set_spell = b.st(spell("Dark Hole"), p=1)
    set_trap = b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    play(eng, MT.FLIP_SUMMON, tm.uid)
    assert not on_field(eng, set_trap) and on_field(eng, set_spell)


# ------------------------------------------------------------- scenario 1
def test_scenario_1_dark_hole_then_monster_reborn_dodges_trap_hole():
    """Brief, scenario 1: the opponent has Blue-Eyes and a Set Trap Hole."""
    b = Board()
    dh, mr = b.hand(spell("Dark Hole")), b.hand(spell("Monster Reborn"))
    b.monster(BEWD, p=1)
    trap_hole = b.st(trap("Trap Hole"), p=1)
    eng = engine(b)
    play(eng, MT.ACTIVATE, dh.uid)
    play(eng, MT.ACTIVATE, mr.uid)
    assert eng.s.window is None and on_field(eng, trap_hole)
    bewd = eng.s.players[0].monsters[0]
    eng.step(Move(MT.NEXT_PHASE))
    play(eng, MT.DIRECT_ATTACK, bewd.uid)
    assert lp(eng) == [8000, 5000]


# ---------------------------------------------------------- random games
@pytest.fixture(scope="module")
def decks():
    return (load_deck("data/decks/yugi_playable.json"),
            load_deck("data/decks/kaiba_playable.json"))


@pytest.mark.parametrize("seed", range(50))
def test_random_games_with_effects(decks, seed):
    rng = random.Random(seed)
    eng = Engine(*decks, seed=seed, first=seed % 2)
    used = set()
    while eng.s.winner is None:
        moves = eng.legal_moves()
        pool = [m for m in moves if m.type != MT.END_TURN] if rng.random() < 0.9 else moves
        m = rng.choice(pool or moves)
        if m.type in (MT.ACTIVATE, MT.RESPOND):
            used.add(eng.s.find(m.card).data.name)
        eng.step(m)
        eng.s.check_invariants()
    assert eng.s.winner in (0, 1)
