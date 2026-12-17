"""Decision benchmark: positions are valid, labels match moves, statistics are right."""
from src.agent import benchmark as bm


def test_positions_build_and_are_not_trivial():
    ps = bm.load_positions("all")
    rows = bm.check_positions(ps)
    assert len(rows) == 44
    assert {p["split"] for p in ps} == {"dev", "test"}
    assert sum(p["split"] == "dev" for p in ps) == 22
    for cat in {p["category"] for p in ps}:          # 2 dev + 2 test per category
        assert sorted(p["split"] for p in ps if p["category"] == cat) == ["dev", "dev", "test", "test"]


def test_response_positions_open_a_window_for_the_agent():
    spec = next(p for p in bm.load_positions("all") if p["id"] == "W2")
    eng = bm.build(spec)
    view = eng.view(spec["seat"])
    assert view["window"]["event"] == "attack" and not view["your_turn"]
    moves = eng.moves_for(spec["seat"])
    good = bm.good_indices(spec, eng, moves)
    # Reinforcements on Battle Ox is good, on the attacker it is not
    assert len(good) == 1 and "Battle Ox" in moves[good.pop()]["description"]


def test_bootstrap_interval():
    lo, hi = bm.bootstrap_ci([1.0] * 10)
    assert lo == hi == 1.0
    lo, hi = bm.bootstrap_ci([0.0, 1.0] * 20)
    assert lo < 0.5 < hi
    mean, (lo, hi) = bm.paired_diff_ci([0.0] * 10, [1.0] * 10)
    assert mean == lo == hi == 1.0


def test_fixed_baselines():
    ps = bm.load_positions("dev")
    rows = bm.run_agent(bm.FixedPolicy("pass"), ps)
    s = bm.summarize(rows)
    assert s["passivity"] == 1.0 and 0 < s["accuracy"] < s["random_expected"]


def test_shuffled_moves_keep_the_same_good_moves():
    ps = bm.load_positions("dev")
    plain = bm.run_agent(bm.FixedPolicy("pass"), ps)
    shuf = bm.run_agent(bm.FixedPolicy("pass"), ps, shuffle_seed=1)
    # a policy that reads move types, not places, gives the same answers in any order
    assert [r["correct"] for r in plain] == [r["correct"] for r in shuf]
    first = bm.summarize(bm.run_agent(bm.FixedPolicy("first"), ps, shuffle_seed=1))
    assert first["accuracy"] < 0.59                       # the first-move baseline loses its edge
