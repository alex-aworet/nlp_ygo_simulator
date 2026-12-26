"""Replays of recorded games, the breakdown of where LP are lost, the phase mixes of the bot, and
the agent with half of its decisions made by the bot."""
from pathlib import Path

import pytest

from src.agent.game_analysis import (V2, V3, FirstMove, HalfAgent, PhaseMix, ReplayError, breakdown,
                                     damage_by_source, halves, halves_report, halves_series,
                                     lp_margin, replay_game)
from src.agent.players import factory
from src.engine.bots import ScriptedBot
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


def test_phase_mix_sends_each_decision_to_its_phase():
    class Fixed:
        def __init__(self, i):
            self.i = i

        def choose(self, view, moves):
            return self.i

    mix = PhaseMix(Fixed(1), Fixed(2), "test")
    mix.window = Fixed(3)
    moves = [{"index": i, "type": "pass"} for i in range(4)]
    assert mix.choose({"phase": "main1", "window": None}, moves) == 1
    assert mix.choose({"phase": "main2", "window": None}, moves) == 1
    assert mix.choose({"phase": "battle", "window": None}, moves) == 2
    assert mix.choose({"phase": "battle", "window": {"event": "attack"}}, moves) == 3
    assert FirstMove().choose({}, moves) == 0


def first_move(texts, opts):
    """A fake model that plays the first legal move: unlike the default one, it reaches battles."""
    return [-float(i) for i in range(len(opts))]


class _Spy:
    """Plays like `player` and keeps every (view, moves, answer) it was asked."""

    def __init__(self, player):
        self.player, self.asked = player, []

    def choose(self, view, moves):
        self.asked.append((view, moves, self.player.choose(view, moves)))
        return self.asked[-1][2]


@decks_built
@pytest.mark.parametrize("bot_plays", ["main", "battle"])
def test_half_agent_shares_the_decisions_with_the_bot(bot_plays):
    seen = {}

    def make(seed):
        seen["player"] = HalfAgent(factory(V2, llm=FakeLLM(first_move))(seed), bot_plays)
        seen["spy"] = _Spy(seen["player"])
        return seen["spy"]

    line = games.play_one(2, 42, make, factory("scripted"), games.load_decks(), "test")
    agent, asked = iter(seen["player"].records), seen["spy"].asked
    assert len(asked) == line["agent_decisions"]
    kinds = set()
    for view, moves, answer in asked:
        main = view["window"] is None and view["phase"] != "battle"
        kinds.add(main)
        if main == (bot_plays == "main"):                    # the bot's half: exactly its move
            assert answer == ScriptedBot().choose(view, moves)
        else:                                                # the agent's half: one record each
            rec = next(agent)
            assert (rec["turn"], rec["phase"], rec["answer"]) == (view["turn"], view["phase"], answer)
    assert kinds == {True, False} and next(agent, None) is None


@decks_built
@pytest.mark.parametrize("bot_plays", ["main", "battle"])
def test_half_agent_in_the_runner_and_in_the_replay(bot_plays):
    make = factory(V2, llm=FakeLLM(first_move))
    line = games.play_one(2, 42, lambda seed: HalfAgent(make(seed), bot_plays), factory("scripted"),
                          games.load_decks(), "test")
    assert line["agent"] == f"{V2}+bot-{bot_plays}"
    cfg = line["agent_config"]
    assert cfg["spec"] == V2 and cfg["bot_plays"] == bot_plays and cfg["mask"]
    r = replay_game(line)
    assert r["same"]
    mine = [e for e in r["decisions"] if e["who"] == "agent"]
    assert {e["mode"] == "bot" for e in mine if not e["window"] and e["phase"] != "battle"} == {
        bot_plays == "main"}
    assert {e["mode"] == "bot" for e in mine if e["window"] or e["phase"] == "battle"} == {
        bot_plays == "battle"}
    # the traces are the model's decisions only, at their place in the game
    assert [t["call"] for t in line["agent_traces"]] == [
        i for i, e in enumerate(mine, start=1) if e["mode"] == "llm"]
    assert all(e["move"] == e["bot"] for e in mine if e["mode"] == "bot")


@decks_built
def test_halves_series_and_report(tmp_path):
    recorded, out = tmp_path / "games", tmp_path / "halves"
    names = {k: condition for k, (condition, _) in halves().items()}
    llm = FakeLLM()
    old = games.run(names["alone"], factory(V2, llm=llm), factory("scripted"), 2, 42,
                    recorded / f"{names['alone']}.jsonl", log=lambda *_: None)
    halves_series(4, 42, out, llm, recorded=recorded, log=lambda *_: None)
    assert {p.stem for p in out.iterdir()} == set(names.values())
    rows = {k: winrate.load(out / f"{condition}.jsonl") for k, condition in names.items()}
    assert all([r["game"] for r in v] == [0, 1, 2, 3] for v in rows.values())
    assert rows["alone"][:2] == old                          # copied, not played again
    assert len(winrate.load(recorded / f"{names['alone']}.jsonl")) == 2      # and left as it was

    calls = len(llm.score_calls)
    halves_series(4, 42, out, llm, recorded=recorded, log=lambda *_: None)
    assert calls and len(llm.score_calls) == calls           # finished games are not played again

    rep = halves_report(out, new_from=2, log=lambda *_: None)
    for k, v in rows.items():
        assert rep[k]["wins"] == sum(r["agent_won"] for r in v) and rep[k]["games"] == 4
        assert rep[k]["wins_new"] == sum(r["agent_won"] for r in v[2:])
    for k in ("main", "battle", "bot"):
        for part, lines in (("all", slice(0, 4)), ("first", slice(0, 2)), ("new", slice(2, 4))):
            r, mine, alone = rep[k][part], rows[k][lines], rows["alone"][lines]
            assert r["only"] - r["only_alone"] == (sum(x["agent_won"] for x in mine)
                                                   - sum(x["agent_won"] for x in alone))
            assert r["margin_diff"][0] == pytest.approx(
                sum(map(lp_margin, mine)) / len(mine) - sum(map(lp_margin, alone)) / len(alone))
    assert rep["p"] == winrate.paired_test(rows["main"], rows["alone"])["mcnemar_p"]
    assert replay_game(rows["bot"][0])["same"]               # a line of the bot replays too

    # a series that is not complete is left out, and stops everything if the test needs it
    def cut(name):
        f = out / f"{names[name]}.jsonl"
        f.write_text("".join(f.read_text(encoding="utf-8").splitlines(True)[:3]), encoding="utf-8")

    cut("battle")
    rest = halves_report(out, new_from=2, log=lambda *_: None)
    assert set(rest) == {"main", "alone", "bot", "p"} and rest["p"] == rep["p"]
    cut("alone")
    with pytest.raises(SystemExit, match="main has played 4 games and alone 3"):
        halves_report(out, log=lambda *_: None)


def test_lp_margin():
    assert lp_margin({"agent_lp": -1050, "opponent_lp": 8000}) == -8000
    assert lp_margin({"agent_lp": 3000, "opponent_lp": -200}) == 3000


@pytest.mark.parametrize("spec", [V2, V3])
def test_the_control_chooses_at_random_among_the_moves_offered(spec):
    """Lists and questions: every move that the agent offers is chosen about as often, the others never."""
    from collections import Counter

    from src.agent.game_analysis import ChanceModel
    from src.agent.players import make_agent
    from src.agent.positions import build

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


def test_versions_series_and_report(tmp_path):
    """Two versions of the agent on the same games: the recorded ones are kept, and the test is read once."""
    from src.agent.game_analysis import versions_report, versions_series
    from src.agent.players import condition_part

    v3, quiet = V2 + ",odds,facts,letters", lambda *_: None
    recorded, out, llm = tmp_path / "halves", tmp_path / "versions", FakeLLM()
    files = {k: f"{condition_part(spec)}_vs_scripted.jsonl" for k, spec in (("old", V2), ("new", v3))}
    old = games.run(files["old"][:-6], factory(V2, llm=llm), factory("scripted"), 2, 42,
                    recorded / files["old"], log=quiet)
    versions_series(V2, v3, 3, 42, out, llm, recorded=recorded, log=quiet)
    rows = {k: winrate.load(out / f) for k, f in files.items()}
    assert rows["old"][:2] == old and [r["game"] for r in rows["new"]] == [0, 1, 2]
    rep = versions_report(V2, v3, out, new_from=2, log=quiet)
    control = winrate.load(out / f"{condition_part(v3)}_chance_vs_scripted.jsonl")       # the same rules, no model
    assert rep["chance"]["wins"] == sum(r["agent_won"] for r in control) and len(control) == 3
    assert rep["p_chance"] == winrate.paired_test(rows["new"], control)["mcnemar_p"]
    assert all(replay_game(r)["same"] for r in control)
    assert rep["new"]["wins"] - rep["old"]["wins"] == rep["new"]["all"]["only"] - rep["new"]["all"]["only_old"]
    assert rep["p"] == winrate.paired_test(rows["new"], rows["old"])["mcnemar_p"]
    f = out / files["old"]
    f.write_text("".join(f.read_text(encoding="utf-8").splitlines(True)[:2]), encoding="utf-8")
    with pytest.raises(SystemExit, match="new version has played 3 games and the old one 2"):
        versions_report(V2, v3, out, log=quiet)
