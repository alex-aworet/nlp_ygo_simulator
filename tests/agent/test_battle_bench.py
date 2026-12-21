"""The battle benchmark of agent v2 (src/agent/battle_bench.py): labels by the engine, stored
positions that replay to the same position, balanced splits, statistics."""
import json
from collections import Counter

import pytest

from src.agent import battle_bench as bb
from src.agent.positions import build


def labelled(me, opp, opp_lp=8000):
    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"monsters": me}, "opp": {"monsters": opp, "lp": opp_lp}})
    return eng.moves_for(0), bb.label(eng, 0)


def kinds_and_good(moves, lab):
    return lab["kind"], [moves[i]["description"].split(" with ")[0] for i in lab["good"]]


def test_a_winning_attack_is_good_and_passing_is_not():
    moves, lab = labelled([["Dark Magician", "atk"]], [["Rude Kaiser", "atk"]])
    assert lab["kind"] == "attack" and [moves[i]["type"] for i in lab["good"]] == ["attack"]


def test_a_losing_attack_is_bad_and_both_phase_moves_are_good():
    moves, lab = labelled([["Celtic Guardian", "atk"]], [["Rude Kaiser", "atk"]])
    assert lab["kind"] == "pass"
    assert sorted(moves[i]["type"] for i in lab["good"]) == ["end_turn", "next_phase"]


def test_both_monsters_destroyed_has_no_clear_answer():
    _moves, lab = labelled([["X-Saber Anu Piranha", "atk"]],
                           [["La Jinn the Mystical Genie of the Lamp", "atk"]])
    assert lab["kind"] is None


def test_the_target_must_be_chosen():
    moves, lab = labelled([["Celtic Guardian", "atk"]], [["Rude Kaiser", "atk"], ["Ryu-Kishin", "atk"]])
    assert kinds_and_good(moves, lab) == ("choose", ["Attack the opponent's Ryu-Kishin (ATK 1000, attack position)"])


def test_the_rest_of_the_battle_counts():
    """Curse of Dragon (2000) and Mystic Clown (1500) against La Jinn (1800) and The Wicked Worm
    Beast (1400). Curse on La Jinn then Clown on the Worm destroys both (3200 ATK, 300 LP); Curse
    on the Worm deals more damage (600 LP) but the Clown cannot beat La Jinn: the two cannot be
    compared, so both first attacks are good, and the Clown on the Worm (then Curse on La Jinn)
    too. Only the Clown on La Jinn loses, and passing gives up a sure gain."""
    moves, lab = labelled([["Curse of Dragon", "atk"], ["Mystic Clown", "atk"]],
                          [["La Jinn the Mystical Genie of the Lamp", "atk"], ["The Wicked Worm Beast", "atk"]])
    good = {(moves[i]["card_name"], moves[i]["target_cards"][0]["name"]) for i in lab["good"]}
    assert lab["kind"] == "choose" and good == {
        ("Curse of Dragon", "La Jinn the Mystical Genie of the Lamp"),
        ("Curse of Dragon", "The Wicked Worm Beast"), ("Mystic Clown", "The Wicked Worm Beast")}
    assert lab["front"] == [[0, 1400, 0, 600, 0], [0, 3200, 0, 300, 0]]


def test_winning_the_duel_beats_everything():
    """Opponent at 1500 LP. Dark Magician on Ryu-Kishin (1000 ATK) wins the duel at once; Dark
    Magician on La Jinn then Celtic Guardian on Ryu-Kishin destroys more ATK (2800) but leaves the
    opponent at 400 LP; Celtic Guardian on La Jinn (lost) then Dark Magician on Ryu-Kishin also
    wins, but costs Celtic Guardian and 400 LP: only the winning attack that costs nothing is good."""
    moves, lab = labelled([["Dark Magician", "atk"], ["Celtic Guardian", "atk"]],
                          [["La Jinn the Mystical Genie of the Lamp", "atk"], ["Ryu-Kishin", "atk"]],
                          opp_lp=1500)
    assert lab["kind"] == "choose" and lab["front"] == [[1, 0, 0, 0, 0]]
    assert [(moves[i]["card_name"], moves[i]["target_cards"][0]["name"]) for i in lab["good"]] == [
        ("Dark Magician", "Ryu-Kishin")]


def test_every_attack_that_wins_the_duel_is_good():
    """Three direct attacks against 200 LP: they all win, whatever the damage (found in position
    1002-50 of the first build, where only the strongest attack was labelled good). Throwing a
    monster away before winning is not good (test_winning_the_duel_beats_everything)."""
    moves, lab = labelled([["Silver Fang", "atk"], ["Claw Reacher", "atk"], ["Magical Ghost", "atk"]],
                          [], opp_lp=200)
    assert lab["kind"] == "attack" and lab["front"] == [[1, 0, 0, 0, 0]]
    assert sorted(moves[i]["card_name"] for i in lab["good"]) == ["Claw Reacher", "Magical Ghost",
                                                                  "Silver Fang"]


def test_better_is_a_strict_partial_order():
    o = bb.Outcome
    assert bb.better(o(1, 0, 3000, 0, 5000), o(0, 9000, 0, 8000, 0))            # winning first
    assert not bb.better(o(0, 1800, 0, 200, 0), o(0, 1000, 0, 800, 0))          # incomparable
    assert bb.better(o(0, 1800, 0, 200, 0), o(0, 1800, 0, 100, 0))
    assert not bb.better(o(0, 0, 0, 0, 0), o(0, 0, 0, 0, 0))


def test_mcnemar_exact():
    assert bb.mcnemar_exact(0, 0) == 1.0
    assert bb.mcnemar_exact(9, 1) == pytest.approx(2 * 11 / 1024)
    assert bb.mcnemar_exact(1, 9) == bb.mcnemar_exact(9, 1)


@pytest.fixture(scope="module")
def stored():
    return json.loads(bb.BENCH.read_text(encoding="utf-8"))


def test_stored_positions_are_balanced_and_split_by_game(stored):
    ps = stored["positions"]
    for split, n in bb.PER_KIND.items():
        assert Counter(p["kind"] for p in ps if p["split"] == split) == {k: n for k in bb.KINDS}
    dev = {p["seed"] for p in ps if p["split"] == "dev"}
    test = {p["seed"] for p in ps if p["split"] == "test"}
    assert not dev & test
    assert max(Counter((p["split"], p["seed"], p["kind"]) for p in ps).values()) == 1
    assert all(0 < len(p["good"]) < p["n_moves"] for p in ps)


def test_stored_positions_replay_to_the_same_position_and_label(stored):
    ps = stored["positions"]
    for pos in ps[::15]:                         # a sample: replaying all of them takes a minute
        eng, view, moves = bb.rebuild(pos)
        assert [m["description"] for m in moves] == pos["moves"]
        lab = bb.label(eng, pos["seat"])
        assert lab["good"] == pos["good"] and lab["kind"] == pos["kind"]
        assert view["phase"] == "battle" and view["your_turn"]


def test_the_mask_never_hides_a_good_move(stored):
    """On every stored position, the attacks that can only lose (outcomes.losing) are bad moves:
    removing them cannot cost a right answer. On a `pass` position they are all the attacks, so
    the masked agent passes without the model; on an `attack` position there are none."""
    from src.agent.outcomes import losing

    for pos in stored["positions"]:
        _eng, view, moves = bb.rebuild(pos)
        hidden = {m["index"] for m in moves if losing(view, m)}
        attacks = {m["index"] for m in moves if m["type"] in ("attack", "direct_attack")}
        assert not hidden & set(pos["good"]), pos["id"]
        if pos["kind"] == "pass":
            assert hidden == attacks, pos["id"]
        elif pos["kind"] == "attack":
            assert not hidden, pos["id"]


def test_position_bias_is_measured_on_the_moves_shown():
    def row(answer, masked=(), mode="llm", kind="choose"):
        return {"id": str(answer), "category": kind, "n_moves": 4, "n_good": 1, "answer": answer,
                "correct": answer == 1, "chosen_type": "attack", "good_is_active": True,
                "p_good": None, "latency_s": 1.0, "mode": mode, "masked": list(masked)}

    rows = [row(0), row(1, masked=[0]), row(2, masked=[0]), row(2, masked=[0, 1], mode="pruned",
                                                                 kind="pass")]
    out = bb.summary_of(rows)
    assert bb.first_shown(rows[1]) == 1 and bb.first_shown(rows[3]) == 2
    assert out["decided_by_the_model"] == 3 and out["positions_with_masked_moves"] == 3
    assert out["first_shown_move_chosen"] == round(2 / 3, 3)    # 0 and 1 were first; 2 was not
    assert "first_shown_move_chosen" not in bb.summary_of([row(0, mode="policy")])   # a bot


def test_compare_counts_changed_positions(tmp_path, monkeypatch):
    monkeypatch.setattr(bb, "OUT", tmp_path)
    rows_a = [{"id": str(i), "correct": i < 2, "category": "pass"} for i in range(6)]
    rows_b = [{"id": str(i), "correct": i < 5, "category": "pass"} for i in range(6)]
    for name, rows in (("a", rows_a), ("b", rows_b)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = bb.compare("a", "b")
    assert "0.333 -> 0.833" in text and "right only with b: 3; right only with a: 0" in text
    assert "pass: 2/6 -> 5/6" in text
