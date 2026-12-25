"""The habits of the model: where each one applies, how often it is counted, what the bot plays when
it follows one, and the face-down positions put to another version of the agent."""
from pathlib import Path

import pytest

from src.agent import habits
from src.agent.game_analysis import V2, best_attack, breakdown, replay_game
from src.agent.habits import (HABITS, WithHabits, ask, ask_report, chances, costs, frequencies,
                              model_decisions)
from src.agent.outcomes import losing
from src.agent.players import factory
from src.agent.positions import build
from src.engine.bots import ScriptedBot
from src.eval import games

from .fake_llm import FakeLLM

pytestmark = pytest.mark.skipif(
    not all(Path(p).exists() for p in games.DECK_PATHS.values()),
    reason="playable decks not built (data/decks/*.json are not in git)")


def position(phase, me, opp):
    """View and moves of the agent (seat 0, Yugi's cards)."""
    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": phase, "me": me, "opp": opp})
    return eng.view(0), eng.moves_for(0)


def scripted(view, moves):
    return moves[ScriptedBot().choose(view, moves)]


@pytest.mark.parametrize("opp, best", [
    ([], "direct"),
    ([["Ryu-Kishin", "atk"], ["Rude Kaiser", "set"]], "winning"),              # 1400 against 1000
    ([["Rude Kaiser", "atk"], ["Ryu-Kishin", "set"]], "face-down"),            # 1400 against 1800
    ([["Rude Kaiser", "atk"]], "other"),
])
def test_best_attack(opp, best):
    view, moves = position("battle", {"monsters": [["Celtic Guardian", "atk"]]}, {"monsters": opp})
    assert best_attack(view, moves) == best


def test_no_attack():
    view, moves = position("main1", {"hand": ["Celtic Guardian"]}, {"monsters": []})
    assert best_attack(view, moves) is None


def options(habit, view, moves):
    return habits.options(habit, view, moves, scripted(view, moves))


def test_the_agent_stops_before_a_face_down_monster_only():
    stop = "stops before a face-down monster"
    me = {"monsters": [["Celtic Guardian", "atk"]]}                            # the bot attacks: 1400 > 1200
    view, moves = position("battle", me, {"monsters": [["Ryu-Kishin", "set"]]})
    assert [m["type"] for m in options(stop, view, moves)] == ["next_phase"]
    view, moves = position("battle", me, {"monsters": [["Ryu-Kishin", "atk"]]})
    assert scripted(view, moves)["type"] == "attack" and options(stop, view, moves) == []


def test_the_monster_is_set_or_summoned_instead():
    sets, summons = "Sets a monster the bot summons", "summons a monster the bot Sets"
    me = {"hand": ["Celtic Guardian", "Feral Imp"]}
    view, moves = position("main1", me, {"monsters": []})
    bot = scripted(view, moves)
    assert (bot["type"], bot["card_name"]) == ("normal_summon", "Celtic Guardian")
    [m] = options(sets, view, moves)
    assert (m["type"], m["card"]) == ("set_monster", bot["card"])
    assert options(summons, view, moves) == []
    assert {m["card_name"] for m in options("takes another monster than the bot", view, moves)} == {
        "Feral Imp"}
    view, moves = position("main1", me, {"monsters": [["Rude Kaiser", "atk"]]})
    bot = scripted(view, moves)                                                # 1800: it Sets instead
    assert bot["type"] == "set_monster" and options(sets, view, moves) == []
    [m] = options(summons, view, moves)
    assert (m["type"], m["card"]) == ("normal_summon", bot["card"])


def test_a_spell_is_left_out_or_activated_too_early():
    out, early = "leaves out a spell", "activates a spell the bot keeps"
    me = {"hand": ["Dark Hole", "Celtic Guardian"]}
    view, moves = position("main1", me, {"monsters": [["Rude Kaiser", "atk"]]})
    assert scripted(view, moves)["card_name"] == "Dark Hole"
    [m] = options(out, view, moves)
    assert m["card_name"] == "Celtic Guardian" and options(early, view, moves) == []
    me = {"hand": ["Dark Hole"], "monsters": [["Celtic Guardian", "atk"]]}
    view, moves = position("main1", me, {"monsters": []})        # it would destroy only its own monster
    assert [m["card_name"] for m in options(early, view, moves)] == ["Dark Hole"]
    assert options(out, view, moves) == []


def first_move(texts, opts):
    """A fake model that plays the first legal move."""
    return [-float(i) for i in range(len(opts))]


def last_move(texts, opts):
    """A fake model that plays the last legal move: it stops as soon as it can."""
    return [float(i) for i in range(len(opts))]


def recorded(policy, n=4):
    make = factory(V2, llm=FakeLLM(policy))
    return [games.play_one(i, 42, make, factory("scripted"), games.load_decks(), "test")
            for i in range(n)]


def test_the_decisions_of_the_model_and_their_counts():
    rows = recorded(first_move)
    decisions = model_decisions(rows, workers=1)
    assert len(decisions) == sum(len(r["agent_traces"]) for r in rows) > 0
    assert [(d["game"], d["call"], d["answer"]) for d in decisions] == [
        (r["game"], t["call"], t["answer"]) for r in rows for t in r["agent_traces"]]
    for d in decisions[::7]:
        assert d["bot"] == ScriptedBot().choose(d["view"], d["moves"])
    freq = frequencies(decisions)
    assert set(freq) == set(HABITS) and all(0 <= a <= b for a, b in freq.values())
    # the first legal move of a Battle Phase is an attack, that of a window a trap
    assert freq["stops before a face-down monster"][0] == 0
    a, b = freq["activates a trap the bot keeps"]
    assert a == b
    total = breakdown([replay_game(r) for r in rows])
    assert total["of_which_scripted_passes"] == a
    battles = total["model_attacks_by_best_on_offer"]
    assert sum(n for _, n in battles.values()) == total["model_decisions"]["battle"]
    assert all(attacked == n for attacked, n in battles.values())


def test_a_model_that_stops_is_counted():
    freq = frequencies(model_decisions(recorded(last_move, 8), workers=1))
    a, b = freq["stops before a face-down monster"]
    assert a == b                                           # the last move of a Battle Phase: stop
    assert freq["activates a trap the bot keeps"][0] == 0   # the last answer to a window: pass


def test_chances_against_a_face_down_monster():
    """Kaiba's deck can Set 23 monsters without a Tribute; the highest DEF is 1500."""
    def decision(attackers, answer, target="set"):
        view, moves = position("battle", {"monsters": [[a, "atk"] for a in attackers]},
                               {"monsters": [["Ryu-Kishin", target]]})
        index = next(m["index"] for m in moves if m["type"] == answer)
        return {"view": view, "moves": moves, "answer": index, "opponent_deck": "kaiba"}

    got = chances([decision(["Celtic Guardian", "Dark Magician"], "next_phase"),       # 1400, 2500
                   decision(["Celtic Guardian"], "attack"),
                   decision(["Celtic Guardian"], "attack", target="atk")])             # not hidden
    assert got["stops"] == [1.0]
    hidden = [c.defense for c in games.load_decks()["kaiba"]
              if c.kind.value == "monster" and c.level <= 4]
    assert got["attacks"] == [sum(x < 1400 for x in hidden) / len(hidden)] and got["attacks"][0] < 1


class _Spy:
    def __init__(self, player, asked):
        self.player, self.asked, self.name = player, asked, "spy"

    def choose(self, view, moves):
        self.asked.append((view, moves, self.player.choose(view, moves)))
        return self.asked[-1][2]


@pytest.mark.parametrize("habit", list(HABITS))
def test_the_bot_follows_a_habit_always_or_never(habit):
    decks, applied = games.load_decks(), 0
    for rate in (0.0, 1.0):
        asked = []
        for i in range(8):
            games.play_one(i, 7, lambda seed: _Spy(WithHabits({habit: rate}, seed), asked),
                           factory("scripted"), decks, "test")
        for view, moves, answer in asked:
            bot = scripted(view, moves)
            found = habits.options(habit, view, moves, bot)
            if found and rate:
                applied += 1
                assert answer in [m["index"] for m in found]
                assert habits.shows(habit, moves[answer], bot)      # what is played is what is counted
            else:
                assert answer == bot["index"]
    assert applied


def test_costs():
    said = []
    freq = {h: [0, 0] for h in HABITS} | {"stops before a face-down monster": [10, 10],
                                          "leaves out a spell": [0, 5]}
    out = costs(freq, 12, workers=1, log=said.append)
    assert list(out) == ["none: the scripted bot", "stops before a face-down monster",
                         "leaves out a spell", "all those outside the Main Phases",
                         "all those in the Main Phases", "all of them"]
    bot = out["none: the scripted bot"]["won"]
    assert out["leaves out a spell"]["won"] == bot                   # never followed: the bot's games
    stops = out["stops before a face-down monster"]
    assert stops["diff"][0] == pytest.approx((stops["won"] - bot) / 12)
    assert out["all of them"]["won"] == stops["won"]
    assert "10 of 10 (100%)" in said[2]


def test_ask_again_and_resume(tmp_path):
    decisions = [d for d in model_decisions(recorded(first_move, 8), workers=1)
                 if best_attack(d["view"], d["moves"]) == "face-down"]
    assert len(decisions) > 1
    out = tmp_path / "asked.jsonl"
    llm = FakeLLM(last_move)
    ask(decisions[:1], "llm:mask", llm, out, log=lambda *_: None)
    ask(decisions, "llm:mask", llm, out, log=lambda *_: None)
    rows = habits.read(out)
    assert [(r["game"], r["call"]) for r in rows] == [(d["game"], d["call"]) for d in decisions]
    assert len(llm.score_calls) == len(decisions)                    # the first one is not asked twice
    assert all(r["type"] in habits.STOPS and 0 <= r["p_attack"] <= 1 for r in rows)
    assert [r["offered"] for r in rows] == [
        sum(not losing(d["view"], m) for m in d["moves"]) for d in decisions]
    n, played = len(rows), len({r["game"] for r in rows})
    asked = ask_report(rows, "llm:mask", log=lambda *_: None)
    assert asked["all"] == [n, played, n, 0]        # decisions, games, attacks before and after
    long = [{**r, "offered": 11, "type": "attack"} for r in rows[:1]]
    asked = ask_report(rows[1:] + long, "llm:mask", log=lambda *_: None)
    assert asked["up to 10 moves offered"][::2] == [n - 1, n - 1]
    assert asked["more than 10 moves offered"] == [1, 1, 1, 1]
    assert habits.read(tmp_path / "nothing.jsonl") == []
