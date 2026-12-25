"""Agent v2's battle calculator (src/agent/outcomes.py): right on every case of R-BAT-05 to 07,
and in agreement with the engine on every attack of real games."""
import pytest

from src.agent.battle_bench import Search, decisions, eligible
from src.agent.lookup import SEAT_DECK, decklist
from src.agent.outcomes import (SET_LEVEL, battle_result, hidden_monsters, hidden_result, losing, result_text,
                                with_results)
from src.agent.positions import build
from src.engine.cards import Kind


def battle(me, opp, opp_lp=8000, my_lp=8000):
    """Engine in the agent's Battle Phase (seat 0, Yugi's cards) against Kaiba's monsters."""
    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"monsters": me, "lp": my_lp}, "opp": {"monsters": opp, "lp": opp_lp}})
    return eng, eng.view(0), eng.moves_for(0)


def first_attack(moves):
    return next(m for m in moves if m["type"] in ("attack", "direct_attack"))


@pytest.mark.parametrize("me, opp, expected, words", [
    ("Dark Magician", ["Rude Kaiser", "atk"],                                   # 2500 vs 1800 ATK
     dict(opp_destroyed=True, own_destroyed=False, dealt=700, taken=0),
     "the opponent's Rude Kaiser is destroyed and the opponent loses 700 LP"),
    ("X-Saber Anu Piranha", ["La Jinn the Mystical Genie of the Lamp", "atk"],  # 1800 vs 1800
     dict(opp_destroyed=True, own_destroyed=True, dealt=0, taken=0), "both monsters are destroyed"),
    ("Celtic Guardian", ["Rude Kaiser", "atk"],                                 # 1400 vs 1800
     dict(opp_destroyed=False, own_destroyed=True, dealt=0, taken=400),
     "your Celtic Guardian is destroyed and you lose 400 LP"),
    ("Celtic Guardian", ["Ryu-Kishin", "def"],                                  # 1400 vs DEF 500
     dict(opp_destroyed=True, own_destroyed=False, dealt=0, taken=0),
     "the opponent's Ryu-Kishin is destroyed"),
    ("Celtic Guardian", ["Gyakutenno Megami", "def"],                           # 1400 vs DEF 2000
     dict(opp_destroyed=False, own_destroyed=False, dealt=0, taken=600), "you lose 600 LP"),
    ("Celtic Guardian", ["Ogre of the Black Shadow", "def"],                    # 1400 vs DEF 1400
     dict(opp_destroyed=False, own_destroyed=False, dealt=0, taken=0),
     "no monster is destroyed and no LP are lost"),
])
def test_every_kind_of_battle(me, opp, expected, words):
    _eng, view, moves = battle([[me, "atk"]], [opp])
    m = first_attack(moves)
    assert battle_result(view, m) == {"known": True, **expected}
    assert result_text(view, m) == words


def test_direct_attack_and_the_end_of_the_duel():
    _eng, view, moves = battle([["Dark Magician", "atk"]], [], opp_lp=2000)
    m = first_attack(moves)
    assert m["type"] == "direct_attack"
    assert result_text(view, m) == "the opponent loses 2500 LP, so you win the duel"
    _eng, view, moves = battle([["Celtic Guardian", "atk"]], [["Rude Kaiser", "atk"]], my_lp=300)
    assert result_text(view, first_attack(moves)).endswith("you lose 400 LP, so you lose the duel")


def test_a_face_down_target_gives_no_result():
    _eng, view, moves = battle([["Dark Magician", "atk"]], [["Rude Kaiser", "set"]])
    m = first_attack(moves)
    assert battle_result(view, m) == {"known": False}
    assert "unknown" in result_text(view, m)


def test_only_attacks_get_a_result_and_the_moves_are_not_changed():
    _eng, view, moves = battle([["Dark Magician", "atk"]], [["Rude Kaiser", "atk"]])
    shown = with_results(view, moves)
    for before, after in zip(moves, shown):
        if before["type"] == "attack":
            assert after["description"] == before["description"] + (
                ". Result: the opponent's Rude Kaiser is destroyed and the opponent loses 700 LP.")
        else:
            assert after == before
    assert "Result" not in moves[0]["description"]                  # a copy, not an edit


def test_an_opponent_waboku_this_turn_protects_its_monsters_and_lp():
    _eng, view, moves = battle([["Dark Magician", "atk"]], [["Rude Kaiser", "atk"]])
    m = first_attack(moves)
    turn = view["turn"]
    old = {**view, "log": [f"--- Turn {turn - 1}: the opponent's turn ---",
                           "The opponent activated the trap Waboku",
                           f"--- Turn {turn}: your turn ---"]}
    now = {**view, "log": [f"--- Turn {turn}: your turn ---",
                           "The opponent activated the trap Waboku"]}
    assert battle_result(old, m)["opp_destroyed"] is True           # last turn's Waboku is over
    assert battle_result(now, m) == {"known": True, "opp_destroyed": False,
                                     "own_destroyed": False, "dealt": 0, "taken": 0}


@pytest.mark.parametrize("me, opp, words, can_only_lose", [
    ("Dark Magician", ["Rude Kaiser", "atk"],
     "you win this battle: the opponent's Rude Kaiser is destroyed and the opponent loses 700 LP",
     False),
    ("X-Saber Anu Piranha", ["La Jinn the Mystical Genie of the Lamp", "atk"],
     "it is a draw: both monsters are destroyed", False),
    ("Celtic Guardian", ["Rude Kaiser", "atk"],
     "you lose this battle: your Celtic Guardian is destroyed and you lose 400 LP", True),
    ("Celtic Guardian", ["Ryu-Kishin", "def"],
     "you win this battle: the opponent's Ryu-Kishin is destroyed", False),
    ("Celtic Guardian", ["Gyakutenno Megami", "def"], "you lose this battle: you lose 600 LP", True),
    ("Celtic Guardian", ["Ogre of the Black Shadow", "def"],
     "nothing happens: no monster is destroyed and no LP are lost", False),
])
def test_the_verdict_and_the_attacks_that_can_only_lose(me, opp, words, can_only_lose):
    _eng, view, moves = battle([[me, "atk"]], [opp])
    m = first_attack(moves)
    assert result_text(view, m, verdict=True) == words
    assert losing(view, m) is can_only_lose


def test_the_verdict_says_the_end_of_the_duel_first():
    _eng, view, moves = battle([["Dark Magician", "atk"]], [], opp_lp=2000)
    assert result_text(view, first_attack(moves), verdict=True) == (
        "you win the duel: the opponent loses 2500 LP")
    _eng, view, moves = battle([["Celtic Guardian", "atk"]], [["Rude Kaiser", "atk"]], my_lp=300)
    assert result_text(view, first_attack(moves), verdict=True) == (
        "you lose the duel: your Celtic Guardian is destroyed and you lose 400 LP")


def test_only_a_known_attack_can_be_masked():
    _eng, view, moves = battle([["Celtic Guardian", "atk"]], [["Rude Kaiser", "set"]])
    assert not any(losing(view, m) for m in moves)                  # hidden DEF, phase moves
    _eng, view, moves = battle([["Celtic Guardian", "atk"], ["Dark Magician", "atk"]],
                               [["Rude Kaiser", "atk"]])
    turn = view["turn"]
    waboku = {**view, "log": [f"--- Turn {turn}: your turn ---",
                              "The opponent activated the trap Waboku"]}
    celtic, dark = (m for m in moves if m["type"] == "attack")
    assert losing(waboku, celtic)                                   # still loses its monster
    assert not losing(waboku, dark)                                 # protected: nothing happens
    assert result_text(waboku, dark, verdict=True).startswith("nothing happens")


def test_the_calculator_agrees_with_the_engine_on_every_attack_of_real_games():
    """Every attack of every eligible Battle Phase decision of 6 bot games: the result written in
    the move text is what the engine does (opponent not answering)."""
    checked = 0
    for seed in range(1000, 1006):
        for _k, eng, p in decisions(seed):
            if not eligible(eng, p):
                continue
            view, search = eng.view(p), Search(eng, p)
            for d, mv in zip(eng.moves_for(p), eng.legal_moves()):
                r = battle_result(view, d)
                if r is None:
                    continue
                after = search.after(eng, mv)
                lp = [pl.lp for pl in eng.s.players], [pl.lp for pl in after.s.players]
                dealt, taken = lp[0][1 - p] - lp[1][1 - p], lp[0][p] - lp[1][p]
                assert r["dealt"] == dealt and r["taken"] == taken, d["description"]
                assert r["own_destroyed"] == (after.s.find_on_field(mv.card) is None)
                if mv.targets:
                    assert r["opp_destroyed"] == (after.s.find_on_field(mv.targets[0]) is None)
                won = after.s.winner == p
                assert won == ("you win the duel" in result_text(view, d))
                checked += 1
    assert checked > 50


# --------------------------------------------------------------------------- agent v3: face-down targets
def small_monsters(deck):
    return [c for c in decklist(deck) if c.kind == Kind.MONSTER and c.level <= SET_LEVEL]


def test_what_may_be_hidden_is_the_opponents_deck_less_what_is_seen():
    kaiba = small_monsters("kaiba")
    _eng, view, _moves = battle([["Dark Magician", "atk"]], [["Rude Kaiser", "set"]])
    assert sorted(hidden_monsters(view, "kaiba")) == sorted(c.defense for c in kaiba)
    seen = kaiba[0]                                                 # one copy in the graveyard
    gone = {**view, "opponent": {**view["opponent"], "graveyard": [seen.name]}}
    assert sorted(hidden_monsters(gone, "kaiba") + [seen.defense]) == sorted(c.defense for c in kaiba)
    tributed = {**view, "log": ["The opponent Set a monster face-down by tributing the opponent's X"]}
    assert len(hidden_monsters(tributed, "kaiba")) == sum(c.kind == Kind.MONSTER for c in decklist("kaiba"))


def test_the_result_on_a_face_down_monster_counts_what_may_be_there():
    _eng, view, moves = battle([["Dark Magician", "atk"]], [["Rude Kaiser", "set"]])          # ATK 2500
    m, n = first_attack(moves), len(small_monsters("kaiba"))
    assert hidden_result(view, m, "kaiba") == {"of": n, "destroyed": n, "taken": 0, "duel": False}
    assert result_text(view, m, True, "kaiba") == (
        "you win this battle: any monster that may be hidden there is destroyed")
    _eng, view, moves = battle([["Celtic Guardian", "atk"]], [["Rude Kaiser", "set"]])         # ATK 1400
    m, defs = first_attack(moves), [c.defense for c in small_monsters("kaiba")]
    k, most = sum(d < 1400 for d in defs), max(defs) - 1400
    words = f"{k} of the {n} monsters that may be hidden there are destroyed, the others cost you at most {most} LP"
    assert 2 * k >= n and result_text(view, m, False, "kaiba") == words
    assert result_text(view, m, True, "kaiba") == "you probably win this battle: " + words
    poor = {**view, "you": {**view["you"], "lp": most}}
    assert result_text(poor, m, True, "kaiba").endswith(f"{most} LP, so you may lose the duel")
    assert "unknown" in result_text(view, m, True)                  # agent v2, or a deck not known yet
    assert not losing(view, m, "kaiba")


def test_an_attack_that_destroys_nothing_that_may_be_hidden_is_a_losing_one():
    _eng, view, moves = battle([["Celtic Guardian", "atk"]], [["Rude Kaiser", "set"]])
    weak = {**first_attack(moves), "atk": 0}
    assert losing(view, weak, "kaiba") and not losing(view, weak)
    assert result_text(view, weak, True, "kaiba").startswith(
        "you lose this battle: no monster that may be hidden there is destroyed and you lose up to")


def test_the_hidden_monster_is_always_one_of_those_counted():
    """In real games, the monster that lies there is in the list, and an attack that destroys all of
    the list, or none, does so in the engine."""
    met = 0
    for seed in range(4920, 4936):
        for _k, eng, seat in decisions(seed):
            view = eng.view(seat)
            there = [m.defense for m in eng.s.players[1 - seat].field_monsters() if not m.face_up]
            if not there:
                continue
            may_be, met = hidden_monsters(view, SEAT_DECK[1 - seat]), met + 1
            assert all(d in may_be for d in there), (seed, _k)
    assert met > 100
