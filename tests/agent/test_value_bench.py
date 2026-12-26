"""The benchmark of agent v3: decisions of real games whose moves are valued by simulated games."""
import json
import statistics

import pytest

from src.agent import battle_bench, value_bench as vb
from src.agent.agent import PRUNABLE
from src.agent.benchmark import FixedPolicy
from src.agent.players import make_agent
from src.agent.prompts import GAME_EXAMPLES
from src.engine.bots import ScriptedBot
from src.engine.state import Phase

from .fake_llm import FakeLLM

needs_bench = pytest.mark.skipif(not vb.BENCH.exists(), reason="the positions are not built")


def small_build():
    return vb.build(seeds={"dev": range(4800, 4805)}, per_kind={"dev": 1}, draws=2, quick=2, workers=1,
                    log=lambda *a: None)


@pytest.fixture(scope="module")
def small():
    return small_build()


def test_the_build_is_reproducible_and_keeps_what_it_says(small):
    """A very small benchmark, twice: the same positions and the same values."""
    data = small
    assert small_build() == data and json.loads(json.dumps(data)) == data
    assert [p["kind"] for p in data["positions"]] == list(vb.KINDS)
    for p in data["positions"]:
        eng, view, moves = vb.rebuild(p)                              # the replay gives the same moves
        assert vb.kind_of(eng, p["seat"]) == p["kind"]
        assert len(p["won"]) == len(moves) and all(0 <= w <= 2 for w in p["won"])
        assert p["moves"][p["bot"]] == moves[ScriptedBot().choose(view, moves)]["description"]
    with pytest.raises(RuntimeError):
        vb.rebuild({**data["positions"][0], "fingerprint": "0"})
    main = {"meta": data["meta"], "positions": [{**p, "won": None} for p in data["positions"] if p["kind"] == "main"]}
    assert [p["won"] is None for p in vb.merge(data, main)["positions"]] == [k == "main" for k in vb.KINDS]


@needs_bench
def test_the_positions_of_the_benchmark():
    ps = vb.load()
    assert len({p["id"] + p["kind"] for p in ps}) == len(ps)
    for split, seeds in vb.SPLIT_SEEDS.items():
        for kind in vb.KINDS:
            chosen = [p for p in ps if (p["split"], p["kind"]) == (split, kind)]
            assert len(chosen) == vb.PER_KIND[split]
            assert len({p["seed"] for p in chosen}) == len(chosen)    # one per game and kind
            assert all(p["seed"] in seeds for p in chosen)
            assert all((p["offered"] > vb.SHORT) == (kind == "long") for p in chosen)
    others = {s for r in battle_bench.SPLIT_SEEDS.values() for s in r}
    assert not others & {p["seed"] for p in ps}                       # no game of the v2 benchmark


@needs_bench
@pytest.mark.parametrize("part", range(4))
def test_the_stored_positions_are_those_of_the_games(part):
    for p in vb.load()[part::24]:
        eng, view, moves = vb.rebuild(p)
        assert vb.kind_of(eng, p["seat"]) == p["kind"] and p["phase"] == eng.s.phase.value
        assert [m["description"] for m in moves] == p["moves"] and max(p["won"]) <= p["draws"]
        shown = vb.offered(view, moves)
        assert len(shown) == p["offered"] and not {m["type"] for m in shown} <= PRUNABLE
        if p["kind"] == "window":
            assert {m["type"] for m in moves} == {"respond", "pass"}
        if p["kind"] == "main":                                       # not only a trap to Set
            assert eng.s.phase in (Phase.MAIN1, Phase.MAIN2) and {m["type"] for m in shown} & vb.AT_STAKE
        if p["kind"] == "hidden":
            assert eng.s.phase == Phase.BATTLE
            assert any(not m.face_up for m in eng.s.players[1 - p["seat"]].field_monsters())


@needs_bench
def test_the_solved_examples_are_the_clearest():
    """The rule of choice, on the dev positions (the real examples come from other games)."""
    ps = [p for p in vb.load("dev") if p["kind"] in ("hidden", "main")]
    chosen = vb.choose_examples(ps)
    assert [e["kind"] for e in chosen] == ["hidden", "main", "main"]
    assert chosen[0]["what"] == "attack" and chosen[1]["what"] != chosen[2]["what"]
    assert chosen[1]["margin"] >= chosen[2]["margin"]
    for e in chosen:
        types = [m["type"] for m in e["moves"]]
        assert e["won"][e["bad"]] == min(e["won"])
        assert e["margin"] == e["won"][e["good"]] - max(w for i, w in enumerate(e["won"]) if i != e["good"]) >= 0
        assert [m["index"] for m in e["moves"]] == list(range(len(types))) and len(types) <= vb.SHORT
        assert e["what"] == types[e["good"]] not in PRUNABLE


@pytest.mark.skipif(not GAME_EXAMPLES.exists(), reason="the examples are not chosen yet")
def test_the_stored_examples_are_decisions_of_their_own_games():
    """As the engine gives them, on seeds used for nothing else."""
    data = json.loads(GAME_EXAMPLES.read_text(encoding="utf-8"))
    assert [e["kind"] for e in data["examples"]] == ["hidden", "main", "main"]
    for e in data["examples"]:
        seed, k = map(int, e["id"].split("-"))
        eng, seat = battle_bench.replay(seed, k)
        view, moves = eng.view(seat), eng.moves_for(seat)
        shown = [{**m, "index": j} for j, m in enumerate(vb.offered(view, moves))]
        assert json.loads(json.dumps([view, shown])) == [e["view"], e["moves"]]
        assert seed in vb.EXAMPLE_SEEDS and e["margin"] > 0
    used = {s for r in (*vb.SPLIT_SEEDS.values(), *battle_bench.SPLIT_SEEDS.values()) for s in r}
    assert not used & set(vb.EXAMPLE_SEEDS)


POSITION = {"won": [10, 40, 20, 20], "draws": 40, "bot": 1, "types": ["attack", "attack", "next_phase", "end_turn"]}


def test_what_a_position_is_worth():
    w = vb.worth(POSITION)
    assert w == {"bot": 1.0, "best": 1.0, "worst": 0.25, "random": pytest.approx(0.5625), "stop": 0.5}


def rows(values, kind="hidden"):
    return [{"id": f"{i}", "kind": kind, "value": v, "bot": 0.6, "best": 0.7, "random": 0.4, "stop": 0.3,
             "type": "attack" if v > 0.3 else "next_phase", "first": i == 0, "latency_s": 1.0}
            for i, v in enumerate(values)]


def test_compare_is_paired():
    a, b = rows([0.3, 0.3, 0.5, 0.6]), rows([0.6, 0.6, 0.5, 0.5])
    r = vb.compare(a, b)
    assert set(r) == {"all", "hidden"} and r["all"] == r["hidden"]
    assert r["all"]["diff"][0] == pytest.approx((0.3 + 0.3 + 0 - 0.1) / 4)
    assert (r["all"]["more"], r["all"]["less"], r["all"]["p"]) == (2, 1, 1.0)
    with pytest.raises(ValueError):
        vb.compare(a, b[:-1])
    s = vb.summary(a)["hidden"]
    assert s["n"] == 4 and s["stops"] == 0.5 and s["first"] == 0.25
    assert s["minus_bot"][0] == pytest.approx(statistics.mean([0.3, 0.3, 0.5, 0.6]) - 0.6)
    assert "hidden" in vb.table(a) and "4 positions" in vb.compare_text("a", "b", r)


def test_a_random_choice_is_worth_the_mean_of_the_moves_offered(small):
    ps = small["positions"]
    alone = vb.chance("llm", ps)                                          # v1 is offered every legal move
    assert [r["value"] for r in alone] == [pytest.approx(vb.worth(p)["random"]) for p in ps]
    agent = make_agent("llm:outcomes,mask,stay,useful", llm=FakeLLM())
    for r, p in zip(vb.chance("llm:outcomes,mask,stay,useful", ps), ps):
        _eng, view, moves = vb.rebuild(p)
        kept = [p["won"][m["index"]] / 2 for m in agent.offered(view, moves)]
        assert min(kept) <= r["value"] <= max(kept) and r["value"] == pytest.approx(statistics.mean(kept))


def test_a_run_stores_the_value_of_each_move_and_goes_on_where_it_stopped(small, tmp_path):
    ps, out = small["positions"], tmp_path / "r.jsonl"
    quiet = lambda *a: None
    first = vb.run_policy(ScriptedBot(), ps[:2], out, log=quiet)
    assert [r["value"] for r in first] == [p["won"][p["bot"]] / 2 for p in ps[:2]]
    everything = vb.run_policy(FixedPolicy("pass"), ps, out, log=quiet)
    assert everything[:2] == first and len(everything) == len(ps)      # the two positions done are kept
    assert everything[2]["value"] == everything[2]["stop"] and vb.read(out) == everything
    agent = make_agent("llm:outcomes,verdict,mask,odds,facts,letters", llm=FakeLLM())
    for r, p in zip(vb.run_policy(agent, ps, log=quiet), ps):
        assert r["value"] == p["won"][r["answer"]] / 2 and r["mode"] == "llm"
        assert len(r["all_probs"]) == len(p["moves"]) and max(r["all_probs"]) == r["all_probs"][r["answer"]]
        assert r["first"] == (r["answer"] == 0)          # the fake model takes the first label
