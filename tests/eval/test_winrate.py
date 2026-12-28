"""F11: win rates, Wilson intervals, McNemar test, report and cost estimate."""
import csv
import json

import pytest

from src.eval import games, winrate


def game(i: int, won: bool, seed: int = 42, **extra) -> dict:
    """A result line like src.eval.games writes it."""
    return {"game": i, "condition": "c", "base_seed": seed, "seed": seed + i, **games.schedule(i),
            "agent_won": won, "winner": "agent" if won else "opponent", "reason": "lp", "turns": 10,
            "agent_lp": 3000 if won else -200, "opponent_lp": -100 if won else 5000,
            "agent_decisions": 20, "opponent_decisions": 20, "agent_invalid": 0, "opponent_invalid": 0,
            "agent_defaults": 0, "opponent_defaults": 0, "agent_time_s": 2.0, "opponent_time_s": 0.0,
            **extra}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_wilson_matches_known_values():
    p, lo, hi = winrate.wilson(15, 30)
    assert p == 0.5 and lo == pytest.approx(0.3315, abs=1e-3) and hi == pytest.approx(0.6685, abs=1e-3)
    p, lo, hi = winrate.wilson(30, 30)                       # never above 100%, still uncertain
    assert p == 1 and hi == 1 and lo == pytest.approx(0.8865, abs=1e-3)
    assert winrate.wilson(0, 0) == (0.0, 0.0, 0.0)


def test_summary_and_breakdowns():
    rows = [game(i, won=i < 3) for i in range(4)]            # games 0-1 as Yugi, 2-3 as Kaiba
    s = winrate.summarize("c", rows)
    assert (s["wins"], s["n"], s["win_rate"]) == (3, 4, 0.75)
    assert s["win_rate_as_yugi"] == 1.0 and s["win_rate_as_kaiba"] == 0.5
    assert s["win_rate_going_first"] == 1.0 and s["win_rate_going_second"] == 0.5
    assert s["mean_agent_lp_left"] == 2250                   # a lost game counts 0 LP, not -200
    assert s["seconds_per_decision"] == pytest.approx(0.1)
    assert "input_tokens_per_decision" not in s              # bots have no traces


def test_summary_reads_agent_traces():
    traces = [{"call": 1, "tool_calls": [{"tool": "check_card"}], "input_tokens": 1000, "output_tokens": 50},
              {"call": 2, "tool_calls": [], "input_tokens": 3000, "output_tokens": 150}]
    s = winrate.summarize("c", [game(0, True, agent_traces=traces)])
    assert s["tool_calls_per_decision"] == 0.5
    assert s["input_tokens_per_decision"] == 2000 and s["output_tokens_per_decision"] == 100


def test_mcnemar_counts_only_the_games_whose_result_changed():
    a = [game(i, won) for i, won in enumerate([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])]
    b = [game(i, won) for i, won in enumerate([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])]
    t = winrate.paired_test(a, b)
    assert (t["both_won"], t["a_only"], t["b_only"], t["both_lost"]) == (2, 6, 0, 2)
    assert t["mcnemar_p"] == pytest.approx(2 * 0.5 ** 6)    # 6 changes, all the same way
    same = winrate.paired_test(a, a)
    assert same["mcnemar_p"] == 1.0 and same["a_only"] == same["b_only"] == 0


def test_mcnemar_is_symmetric_and_balanced_changes_are_not_significant():
    a = [game(i, won) for i, won in enumerate([1, 0, 1, 0, 1, 0])]
    b = [game(i, won) for i, won in enumerate([0, 1, 0, 1, 0, 1])]
    assert winrate.paired_test(a, b)["mcnemar_p"] == 1.0
    a2 = [game(i, won) for i, won in enumerate([1, 1, 1, 0])]
    b2 = [game(i, won) for i, won in enumerate([0, 0, 0, 0])]
    assert winrate.paired_test(a2, b2)["mcnemar_p"] == winrate.paired_test(b2, a2)["mcnemar_p"]


def test_pairing_refuses_different_seeds_and_skips_unpaired_games():
    with pytest.raises(ValueError, match="same --seed"):
        winrate.paired_test([game(0, True, seed=42)], [game(0, True, seed=7)])
    t = winrate.paired_test([game(i, True) for i in range(5)], [game(i, False) for i in range(3)])
    assert t["paired_games"] == 3 and t["unpaired_games"] == 2


def test_default_pairs_and_order():
    conds = ["scripted_vs_random", "llm_tools-off_vs_scripted", "llm_tools-on_vs_scripted",
             "llm_tools-on_vs_random"]
    assert winrate.default_pairs(conds) == [("llm_tools-on_vs_scripted", "llm_tools-off_vs_scripted")]
    assert sorted(conds, key=winrate.order) == ["llm_tools-on_vs_scripted", "llm_tools-on_vs_random",
                                                "llm_tools-off_vs_scripted", "scripted_vs_random"]
    assert winrate.label("llm_tools-off_vs_random") == "Agent, tools off vs random bot"
    on, off = (f"llm-mistral-medium-latest_tools-{x}_vs_scripted" for x in ("on", "off"))
    assert winrate.default_pairs([on, off, conds[1]]) == [(on, off)]          # never two models together
    assert winrate.label(on) == "Agent (mistral-medium), tools on vs scripted bot"
    assert winrate.order(on) < winrate.order(off) < winrate.order("scripted_vs_random")


def test_report_writes_table_ablation_and_figure(tmp_path):
    res = tmp_path / "games"
    res.mkdir()
    write(res / "llm_tools-on_vs_scripted.jsonl", [game(i, i % 3 != 0) for i in range(12)])
    write(res / "llm_tools-off_vs_scripted.jsonl", [game(i, i % 3 == 0) for i in range(12)]
          + [{"game": 12, "condition": "c", "error": "RuntimeError('API down')"}])
    table, tests = winrate.report(res, tmp_path / "out", log=lambda *_: None)
    assert [r["condition"] for r in table] == ["llm_tools-on_vs_scripted", "llm_tools-off_vs_scripted"]
    assert table[1]["n"] == 12                               # the failed game is left out
    assert len(tests) == 1 and tests[0]["a_only"] == 8 and tests[0]["b_only"] == 4
    rows = list(csv.DictReader((tmp_path / "out" / "winrate_table.csv").open()))
    assert rows[0]["win_rate"] == "0.6667"
    assert (tmp_path / "out" / "ablation.csv").exists()
    assert (tmp_path / "out" / "figures" / "winrate.png").stat().st_size > 10_000


def test_report_refuses_a_missing_condition(tmp_path):
    write(tmp_path / "a_vs_b.jsonl", [game(0, True)])
    with pytest.raises(SystemExit):
        winrate.report(tmp_path, tmp_path / "out", extra_pairs=[("a_vs_b", "missing")], log=lambda *_: None)


def test_cost_estimate():
    e = winrate.cost(games=120, decisions=40, calls=1.5, in_tokens=4000, out_tokens=300,
                     in_price=3, out_price=15)
    assert e["api_calls"] == 7200
    assert e["dollars"] == pytest.approx(7200 * (4000 * 3 + 300 * 15) / 1e6)
