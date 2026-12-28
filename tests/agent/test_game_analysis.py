"""Two versions of the agent on the same games, the control with a random choice, and the replays of
recorded games."""
from collections import Counter
from pathlib import Path

import pytest

from src.agent.game_analysis import (ChanceModel, ReplayError, breakdown, damage_by_source, lp_margin,
                                     replay_game, versions_report, versions_series)
from src.agent.players import V2, V3, condition_part, factory, make_agent
from src.agent.positions import build
from src.eval import games, winrate

from .fake_llm import FakeLLM

decks_built = pytest.mark.skipif(
    not all(Path(p).exists() for p in games.DECK_PATHS.values()),
    reason="playable decks not built (data/decks/*.json are not in git)")


@decks_built
@pytest.mark.parametrize("spec, opponent, game", [(V2, "scripted", 0), (V3, "scripted", 1),
                                                  ("llm", "random", 3)])
def test_a_recorded_game_is_played_again_exactly(spec, opponent, game):
    line = games.play_one(game, 42, factory(spec, llm=FakeLLM()), factory(opponent),
                          games.load_decks(), "test")
    assert line["agent_traces"]                       # the fake model made some decisions
    r = replay_game(line)
    assert r["same"]
    agent = [e for e in r["decisions"] if e["who"] == "agent"]
    assert len(agent) == line["agent_decisions"]
    assert sum(e["mode"] == "llm" for e in agent) == len(line["agent_traces"])
    assert r["events"][-1]["kind"] == "game_over"
    b = breakdown([r])
    assert b["replays_identical"] == 1 and b["games"] == 1
    if "mask" in spec:
        assert b["losing_attacks_chosen"] == 0       # the mask never offers them

    # an answer that the model did not give leads the replay off the recorded game
    changed = dict(line, agent_lp=line["agent_lp"] + 1)
    assert not replay_game(changed)["same"]
    first = line["agent_traces"][0]
    moved = dict(line, agent_traces=[dict(first, call=first["call"] + 1000)] + line["agent_traces"][1:])
    with pytest.raises(ReplayError):
        replay_game(moved)


@decks_built
def test_a_game_of_the_scripted_bot_is_played_again_too():
    """It has no settings and no answer of a model in its line."""
    line = games.play_one(0, 42, factory("scripted"), factory("scripted"), games.load_decks(), "test")
    r = replay_game(line)
    assert r["same"] and {e["mode"] for e in r["decisions"] if e["who"] == "agent"} == {"bot"}


def test_damage_by_source():
    ev = lambda kind, **k: {"kind": kind, **k}
    events = [
        ev("phase", phase="battle"),
        ev("direct_attack", player=1), ev("damage", target=0, amount=1500, battle=True),
        ev("attack", player=1), ev("damage", target=0, amount=200, battle=True),
        ev("phase", phase="main2"),
        ev("damage", target=0, amount=500, battle=False),            # an effect (Just Desserts)
        ev("phase", phase="battle"),
        ev("attack", player=0), ev("damage", target=0, amount=300, battle=True),
        ev("attack", player=0), ev("damage", target=1, amount=900, battle=True),
    ]
    assert damage_by_source(events, 0) == {"direct": 1500, "attacked": 200, "effect": 500,
                                           "own attack": 300}
    assert damage_by_source(events, 1) == {"attacked": 900}


def test_lp_margin():
    assert lp_margin({"agent_lp": -1050, "opponent_lp": 8000}) == -8000
    assert lp_margin({"agent_lp": 3000, "opponent_lp": -200}) == 3000


@pytest.mark.parametrize("spec", [V2, V3])
def test_the_control_chooses_at_random_among_the_moves_offered(spec):
    """Lists and questions: every move that the agent offers is chosen about as often, the others never."""
    agent, left_out = make_agent(spec, llm=ChanceModel(1)), 0
    for phase in ("main1", "battle"):
        eng = build({"id": "t", "seat": 0, "turn": 3, "phase": phase, "opp": {"monsters": [["Ryu-Kishin", "atk"]]},
                     "me": {"hand": ["De-Spell", "Feral Imp"], "st": ["Trap Hole"],
                            "monsters": [["Celtic Guardian", "atk"], ["Great White", "atk"], ["Trap Master", "atk"]]}})
        view, moves = eng.view(0), eng.moves_for(0)
        kept = [m["index"] for m in agent.offered(view, moves)]
        chosen = Counter(agent.choose(view, moves) for _ in range(600))
        assert len(kept) > 2 and set(chosen) == set(kept)
        assert all(abs(chosen[i] / 600 - 1 / len(kept)) < 0.1 for i in kept)
        left_out += len(moves) - len(kept)
    assert left_out


@decks_built
def test_versions_series_and_report(tmp_path):
    """Two versions of the agent on the same games: the recorded ones are kept, and the test is read once."""
    v3, quiet = V2 + ",odds,facts,letters", lambda *_: None
    recorded, out, llm = tmp_path / "games", tmp_path / "versions", FakeLLM()
    files = {k: f"{condition_part(spec)}_vs_scripted.jsonl" for k, spec in (("old", V2), ("new", v3))}
    old = games.run(files["old"][:-6], factory(V2, llm=llm), factory("scripted"), 2, 42,
                    recorded / files["old"], log=quiet)
    versions_series(V2, v3, 3, 42, out, llm, recorded=recorded, log=quiet)
    rows = {k: winrate.load(out / f) for k, f in files.items()}
    assert rows["old"][:2] == old and [r["game"] for r in rows["new"]] == [0, 1, 2]      # copied, not played again
    assert len(winrate.load(recorded / files["old"])) == 2                               # and left as they were
    calls = len(llm.score_calls)
    versions_series(V2, v3, 3, 42, out, llm, recorded=recorded, log=quiet)
    assert calls and len(llm.score_calls) == calls                                       # nothing is played twice
    rep = versions_report(V2, v3, out, new_from=2, log=quiet)
    control = winrate.load(out / f"{condition_part(v3)}_chance_vs_scripted.jsonl")       # the same rules, no model
    assert rep["chance"]["wins"] == sum(r["agent_won"] for r in control) and len(control) == 3
    assert rep["p_chance"] == winrate.paired_test(rows["new"], control)["mcnemar_p"]
    assert all(replay_game(r)["same"] for r in control)
    assert rep["new"]["wins"] - rep["old"]["wins"] == rep["new"]["all"]["only"] - rep["new"]["all"]["only_old"]
    for part, lines in (("all", slice(0, 3)), ("first", slice(0, 2)), ("new", slice(2, 3))):
        mine, theirs = ([*map(lp_margin, rows[k][lines])] for k in ("new", "old"))
        assert rep["new"][part]["margin_diff"][0] == pytest.approx(sum(mine) / len(mine) - sum(theirs) / len(theirs))
    assert rep["p"] == winrate.paired_test(rows["new"], rows["old"])["mcnemar_p"]
    f = out / files["old"]
    f.write_text("".join(f.read_text(encoding="utf-8").splitlines(True)[:2]), encoding="utf-8")
    with pytest.raises(SystemExit, match="new version has played 3 games and the old one 2"):
        versions_report(V2, v3, out, log=quiet)
