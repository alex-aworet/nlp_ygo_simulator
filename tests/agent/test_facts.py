"""Agent v3's Main Phase facts (src/agent/facts.py): the right words on chosen boards, and in agreement
with the engine on every Main Phase move of real games."""
import re

import pytest

from src.agent.battle_bench import decisions
from src.agent.facts import fact, with_facts
from src.agent.lookup import SEAT_DECK
from src.agent.move_values import clone
from src.agent.outcomes import battle_result
from src.agent.positions import build
from src.engine.battle import resolve_attack
from src.engine.engine import Engine
from src.engine.state import Phase, Pos


def board(hand=(), mine=(), theirs=(), my_st=(), opp_st=(), turn=3, phase="main1", grave=()):
    """The agent plays Yugi's deck (seat 0) in a Main Phase; the opponent plays Kaiba's."""
    eng = build({"id": "t", "seat": 0, "turn": turn, "phase": phase,
                 "me": {"hand": list(hand), "monsters": list(mine), "spells_traps": list(my_st),
                        "graveyard": list(grave)},
                 "opp": {"monsters": list(theirs), "spells_traps": list(opp_st)}})
    return eng.view(0), eng.moves_for(0)


def said(view, moves, kind, name=None, deck="kaiba"):
    return fact(view, next(m for m in moves if m["type"] == kind and name in (None, m["card_name"])), deck)


@pytest.mark.parametrize("theirs, summon, set_", [
    ([], "it can attack directly this turn, for 1400 LP", "it cannot attack this turn"),
    ([["Ryu-Kishin", "atk"]],                                                    # ATK 1000
     "it can destroy the opponent's Ryu-Kishin this turn; no face-up monster of the opponent can destroy it",
     "it cannot attack this turn; no face-up monster of the opponent can destroy it"),
    ([["Rude Kaiser", "atk"]],                                                   # ATK 1800
     "it can destroy no monster of the opponent this turn; the opponent's Rude Kaiser (ATK 1800) can destroy it",
     "it cannot attack this turn; the opponent's Rude Kaiser (ATK 1800) can destroy it"),
])
def test_a_monster_from_the_hand(theirs, summon, set_):
    view, moves = board(hand=["Celtic Guardian"], theirs=theirs)                 # ATK 1400, DEF 1200
    assert said(view, moves, "normal_summon") == summon
    assert said(view, moves, "set_monster") == set_


def test_a_face_down_monster_is_counted_in_the_opponents_deck():
    view, moves = board(hand=["Celtic Guardian"], theirs=[["Rude Kaiser", "set"]])
    text = said(view, moves, "normal_summon")
    k, n = map(int, re.search(r"destroys (\d+) of the (\d+) that may be hidden there", text).groups())
    assert 0 < k < n
    assert said(view, moves, "normal_summon", deck=None) == "it can attack a face-down monster this turn"


def test_no_battle_on_the_first_turn_nor_in_main_phase_2():
    for turn, phase in ((1, "main1"), (3, "main2")):
        view, moves = board(hand=["Celtic Guardian"], turn=turn, phase=phase)
        assert said(view, moves, "normal_summon") == "it cannot attack this turn"
    view, moves = board(mine=[["Celtic Guardian", "atk"]], turn=1)
    assert said(view, moves, "next_phase") == "there is no Battle Phase on the first turn"


def test_the_phase_moves():
    view, moves = board(hand=["Celtic Guardian"], mine=[["Dark Magician", "atk"], ["Celtic Guardian", "def"]])
    assert said(view, moves, "next_phase") == "1 of your monsters can attack"
    assert said(view, moves, "end_turn") == "1 of your monsters could attack and will not"
    view, moves = board(hand=["Celtic Guardian"])
    assert said(view, moves, "next_phase") == "you have no monster that can attack"
    assert said(view, moves, "end_turn") == "the opponent plays"


def test_the_spells():
    view, moves = board(hand=["Dark Hole", "Fissure"], mine=[["Celtic Guardian", "atk"]],
                        theirs=[["Rude Kaiser", "atk"], ["Ryu-Kishin", "def"]])
    assert said(view, moves, "activate", "Dark Hole") == "it destroys 2 of the opponent's monsters and 1 of yours"
    assert said(view, moves, "activate", "Fissure") == "it destroys the opponent's Ryu-Kishin (ATK 1000)"
    assert said(view, moves, "set_spell_trap", "Dark Hole") == "a Spell does nothing while it is face-down"


def test_only_main_phase_moves_get_a_fact_and_the_moves_are_not_changed():
    view, moves = board(hand=["Celtic Guardian"])
    before = [dict(m) for m in moves]
    shown = with_facts(view, moves, "kaiba")
    assert moves == before
    assert all(b["description"].startswith(a["description"] + ". Result: ") for a, b in zip(moves, shown))
    view, moves = board(mine=[["Celtic Guardian", "atk"]], phase="battle")
    assert with_facts(view, moves, "kaiba") == moves


# ------------------------------------------------------------------- against the engine
def destroyed_by(eng, seat, uid, foe_uid):
    """True if the opponent's monster, in attack position, destroys this card in battle."""
    s = clone(eng.s)
    s.active, s.phase, s.window = 1 - seat, Phase.BATTLE, None
    s.find(foe_uid).pos = Pos.ATK
    e = Engine.from_state(s)
    resolve_attack(e, foe_uid, uid)
    return not any(m.uid == uid for m in s.players[seat].field_monsters())


def check(eng, seat, move, text):
    """Play the move on a copy without the opponent's traps and compare with what the text says."""
    s = clone(eng.s)
    foe = s.players[1 - seat]
    count = lambda p: len(p.field_monsters())
    before = {"opp": count(foe), "own": count(s.players[seat]), "lp": s.players[seat].lp,
              "cards": [[c.uid for c in p.field_spells()] for p in s.players]}
    after = Engine.from_state(s, effects={**eng.effects})
    for t in foe.field_spells():
        t.turn_placed = s.turn                       # a trap Set this turn cannot answer (R-TRP-01)
    after.step(after.legal_moves()[move["index"]])
    uid, kind = move["card"], move["type"]
    if kind == "activate" and move["card_name"] == "Monster Reborn":
        uid = move["targets"][0]

    if m := re.search(r"it destroys (\d+) of the opponent's monsters and (\d+) of yours", text):
        assert (before["opp"] - count(foe), before["own"] - count(s.players[seat])) == tuple(map(int, m.groups()))
        return "dark hole"
    if m := re.match(r"it destroys the opponent's (.+) \(ATK (\d+)\)", text):
        assert foe.graveyard[-1].data.name == m[1] and count(foe) == before["opp"] - 1
        return "fissure"
    if text == "you gain 1000 LP":
        assert s.players[seat].lp == before["lp"] + 1000
        return "heal"
    if kind == "activate" and "graveyard" not in move["description"]:
        gone = [len(b) - len([u for u in b if s.find_on_field(u)]) for b in before["cards"]]
        gone[seat] -= any(c.uid == move["card"] for c in eng.s.players[seat].field_spells())
        if m := re.match(r"(\d+) face-down cards of the opponent and (\d+) of yours", text):
            assert (gone[1 - seat], gone[seat]) == tuple(map(int, m.groups()))
        elif text.startswith("it destroys your own") or text.startswith("nothing, your own"):
            assert gone[seat] == text.startswith("it destroys")
        elif text == "the opponent's face-down card is destroyed":
            assert gone[1 - seat] == 1
        else:
            wanted = "trap" if "is a Trap" in text else "spell"
            hit = eng.s.find(move["targets"][0]).data.kind.value == wanted
            assert gone[1 - seat] == hit
        return "spell on cards"
    if text.startswith("its effect destroys the opponent's strongest"):
        assert count(foe) == before["opp"] - 1
        return "bug"
    if kind in ("next_phase", "end_turn", "set_spell_trap"):
        if m := re.match(r"(\d+) of your monsters can attack", text):
            attackers = {x.card for x in after.legal_moves() if x.type.value in ("attack", "direct_attack")}
            assert len(attackers) == int(m[1])
        elif "no monster that can attack" in text:
            assert not any(x.type.value in ("attack", "direct_attack") for x in after.legal_moves())
        return kind

    if "if it is attacked, its effect destroys the opponent's strongest monster" in text:
        best = max(foe.field_monsters(), key=lambda f: f.atk, default=None)
        assert best is None or not destroyed_by(after, seat, uid, best.uid)
        return "set bug"

    # a monster: who can destroy it, then what it can attack this turn
    foes = [f for f in foe.field_monsters() if f.face_up]
    killers = [f.data.name for f in foes if destroyed_by(after, seat, uid, f.uid)]
    if m := re.search(r"; the opponent's ([^;]+) \(ATK \d+\) can destroy it", text):
        assert m[1] in killers
    else:
        assert not killers and ("can destroy it" in text) == bool(foes)
    attacks = []
    if s.phase == Phase.MAIN1 and s.turn > 1:
        after.next_phase()
        attacks = [m for m in after.moves_for(seat) if m["card"] == uid and "attack" in m["type"]]
    view = after.view(seat)
    results = {m["target_cards"][0].get("name", "?"): battle_result(view, m) for m in attacks if m["target_cards"]}
    if "cannot attack this turn" in text:
        assert not attacks
    elif "attack directly" in text:
        assert attacks[0]["type"] == "direct_attack" and f"for {attacks[0]['atk']} LP" in text
    elif m := re.search(r"it can destroy the opponent's ([^;]+) this turn", text):
        assert results[m[1]]["opp_destroyed"] and not results[m[1]]["own_destroyed"]
    elif m := re.search(r"it can only destroy the opponent's ([^;]+) together with itself", text):
        assert results[m[1]]["opp_destroyed"] and results[m[1]]["own_destroyed"]
    elif "attack a face-down monster" in text:
        assert {"known": False} in results.values()
    else:
        assert "it can destroy no monster of the opponent this turn" in text
        assert results and not any(r["opp_destroyed"] for r in results.values() if r["known"])
    return kind


def test_the_facts_agree_with_the_engine_on_every_main_phase_move_of_real_games():
    checked = {}
    for seed in range(4910, 4918):
        for _k, eng, seat in decisions(seed):
            if eng.s.window is not None or eng.s.phase == Phase.BATTLE:
                continue
            view, deck = eng.view(seat), SEAT_DECK[1 - seat]
            for move in eng.moves_for(seat):
                text = fact(view, move, deck)
                assert text, move["description"]
                what = check(eng, seat, move, text)
                checked[what] = checked.get(what, 0) + 1
    assert set(checked) >= {"normal_summon", "set_monster", "flip_summon", "change_position", "next_phase",
                            "end_turn", "set_spell_trap", "dark hole", "fissure", "heal", "spell on cards"}, checked
    assert sum(checked.values()) > 1000, checked
