"""Decision benchmark: positions are valid, labels match moves, statistics are right."""
from src.agent import benchmark as bm
from src.agent.positions import build, good_indices, load_positions


def test_positions_build_and_are_not_trivial():
    ps = load_positions("dev", "test")
    rows = bm.check_positions(ps)
    assert len(rows) == 48 and sum(p["split"] == "dev" for p in ps) == 24
    for cat in {p["category"] for p in ps}:          # 2 dev + 2 test per category
        assert sorted(p["split"] for p in ps if p["category"] == cat) == ["dev", "dev", "test", "test"]
    assert len({p["id"] for p in load_positions()}) == len(load_positions())
    assert [p["id"] for p in load_positions("train")] == ["E1", "E2", "E3"]
    assert max(r["n_moves"] for r in rows) >= 12      # two-digit labels are tested too


def test_changed_monsters_offer_no_position_change():
    """A monster marked "changed" already changed position this turn (R-POS-02)."""
    spec = next(p for p in load_positions() if p["id"] == "T1")
    moves = build(spec).moves_for(spec["seat"])
    assert not [m for m in moves if m["type"] == "change_position"]
    spec = {**spec, "me": {**spec["me"], "monsters": [[n, pos] for n, pos, _ in spec["me"]["monsters"]]}}
    moves = build(spec).moves_for(spec["seat"])
    assert len([m for m in moves if m["type"] == "change_position"]) == 2


def test_response_positions_open_a_window_for_the_agent():
    spec = next(p for p in load_positions() if p["id"] == "W2")
    eng = build(spec)
    view = eng.view(spec["seat"])
    assert view["window"]["event"] == "attack" and not view["your_turn"]
    moves = eng.moves_for(spec["seat"])
    good = good_indices(spec, eng, moves)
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
    ps = load_positions("dev")
    rows = bm.run_agent(bm.FixedPolicy("pass"), ps)
    s = bm.summarize(rows)
    assert s["passivity"] == 1.0 and 0 < s["accuracy"] < s["random_expected"]


def test_shuffled_moves_keep_the_same_good_moves():
    ps = load_positions("dev")
    plain = bm.run_agent(bm.FixedPolicy("pass"), ps)
    shuf = bm.run_agent(bm.FixedPolicy("pass"), ps, shuffle_seed=1)
    # a policy that reads move types, not places, gives the same answers in any order
    assert [r["correct"] for r in plain] == [r["correct"] for r in shuf]
    first = bm.summarize(bm.run_agent(bm.FixedPolicy("first"), ps, shuffle_seed=1))
    assert first["accuracy"] < 0.59                       # the first-move baseline loses its edge


def _row(pid: str, ok: bool) -> dict:
    return {"id": pid, "category": "c", "n_moves": 2, "n_good": 1, "correct": ok,
            "chosen_type": "attack", "good_is_active": True, "p_good": None, "latency_s": 1.0}


def test_order_table_pools_the_three_orders(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "OUT", tmp_path)
    results = {"baseline-first": ([1, 0], [0, 0], [0, 0]),   # P1, P2 in each of the 3 orders
               "m": ([1, 1], [1, 0], [0, 1])}
    for stem, orders in results.items():
        for o, res in zip(bm.ORDERS, orders):
            bm.save(f"{stem}{o}_dev", {}, [_row(p, bool(c)) for p, c in zip(("P1", "P2"), res)])
    assert bm.order_means("m", "dev") == {"P1": 2 / 3, "P2": 2 / 3}
    table = bm.order_table("dev")
    # baseline 1/6, model 4/6: +0.5, paired by position
    assert "| baseline-first | 0.167 |" in table and "| m | 0.667 |" in table and "+0.500" in table
