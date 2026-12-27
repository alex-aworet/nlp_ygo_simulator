"""Win rates, confidence intervals and the tools ablation (F11).

    python -m src.eval.winrate report                 # every condition in results/games/
    python -m src.eval.winrate report --pair scripted_vs_scripted random_vs_scripted
    python -m src.eval.winrate cost --in-tokens 4000 --out-tokens 300 --in-price 3 --out-price 15

`report` reads results/games/*.jsonl (written by src.eval.games) and writes:
- reports/winrate_table.csv: one row per condition (win rate, 95% Wilson interval, secondary metrics);
- reports/ablation.csv: one row per compared pair of conditions (exact McNemar test);
- reports/figures/winrate.png: win rate of each condition with its interval.

Pairs compared automatically: `llm_tools-on_vs_X` with `llm_tools-off_vs_X` for each opponent X.
Others can be added with --pair A B. Games are paired by their number: game i of A and game i
of B use the same seed, deck and first player (src.eval.games checks this design, and so do we).

Every game has a winner (the engine has no draw), so a game is either won or lost by the agent.
"""
import argparse
import csv
import json
import re
import math
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

RESULTS_DIR = Path("results/games")
REPORTS_DIR = Path("reports")
PAIRING_KEYS = ("seed", "agent_deck", "agent_first")


# --------------------------------------------------------------------------- loading
def load(path: Path) -> list[dict]:
    """Finished games of one result file (lines with an `error` field are left out)."""
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return sorted((r for r in rows if "error" not in r), key=lambda r: r["game"])


AGENT_ORDER = ["llm_tools-on", "llm_tools-off", "scripted", "random"]
OPPONENT_ORDER = ["scripted", "random"]


def order(condition: str):
    """Agent conditions first, tools on next to tools off, then the bot baselines."""
    agent, _, opponent = condition.partition("_vs_")
    rank = lambda xs, x: xs.index(x) if x in xs else len(xs)
    agent = re.sub(r"^llm-.+?(?=_tools-)", "llm", agent)       # another model: same place
    return rank(AGENT_ORDER, agent), rank(OPPONENT_ORDER, opponent), condition


def load_all(results_dir: Path = RESULTS_DIR) -> dict[str, list[dict]]:
    paths = sorted(Path(results_dir).glob("*.jsonl"), key=lambda p: order(p.stem))
    return {p.stem: load(p) for p in paths}


# --------------------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Win rate and its 95% Wilson interval (better than p +- 1.96 se for n = 30 or p near 0/1)."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def _mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _rate(rows) -> float | None:
    return _mean(r["agent_won"] for r in rows)


def summarize(condition: str, rows: list[dict]) -> dict:
    """One row of the win-rate table."""
    n = len(rows)
    wins = sum(r["agent_won"] for r in rows)
    p, lo, hi = wilson(wins, n)
    decisions = sum(r["agent_decisions"] for r in rows)
    out = {
        "condition": condition, "n": n, "wins": wins,
        "win_rate": p, "ci_low": lo, "ci_high": hi,
        "win_rate_as_yugi": _rate(r for r in rows if r["agent_deck"] == "yugi"),
        "win_rate_as_kaiba": _rate(r for r in rows if r["agent_deck"] == "kaiba"),
        "win_rate_going_first": _rate(r for r in rows if r["agent_first"]),
        "win_rate_going_second": _rate(r for r in rows if not r["agent_first"]),
        "mean_turns": _mean(r["turns"] for r in rows),
        "mean_agent_lp_left": _mean(max(r["agent_lp"], 0) for r in rows),
        "decisions_per_game": _mean(r["agent_decisions"] for r in rows),
        "invalid_per_game": _mean(r["agent_invalid"] for r in rows),
        "defaults_per_game": _mean(r["agent_defaults"] for r in rows),
        "seconds_per_decision": sum(r["agent_time_s"] for r in rows) / decisions if decisions else None,
    }
    traces = [t for r in rows for t in r.get("agent_traces", [])]
    if traces:                                # written by the LLM agent, see src/eval/games.py
        out["tool_calls_per_decision"] = _mean(len(t.get("tool_calls", [])) for t in traces)
        out["input_tokens_per_decision"] = _mean(t.get("input_tokens", 0) for t in traces)
        out["output_tokens_per_decision"] = _mean(t.get("output_tokens", 0) for t in traces)
    return out


def paired_test(a: list[dict], b: list[dict], name_a: str = "a", name_b: str = "b") -> dict:
    """Exact McNemar test on the games both conditions played.

    Only the games whose result changed carry information: `a_only` (A won, B lost) and
    `b_only` (B won, A lost). If A and B were equally good, each changed game would go either
    way with probability 1/2, so the p-value is the two-sided binomial test of a_only out of
    a_only + b_only. Fisher's exact test on the win/loss totals is given as a complement; it
    ignores the pairing, so it is less powerful.
    """
    by_game_b = {r["game"]: r for r in b}
    pairs = [(r, by_game_b[r["game"]]) for r in a if r["game"] in by_game_b]
    for x, y in pairs:
        for k in PAIRING_KEYS:
            if x[k] != y[k]:
                raise ValueError(f"game {x['game']}: {k} differs ({x[k]} in {name_a}, {y[k]} in {name_b}): "
                                 "the two conditions were not run with the same --seed")
    both = sum(x["agent_won"] and y["agent_won"] for x, y in pairs)
    a_only = sum(x["agent_won"] and not y["agent_won"] for x, y in pairs)
    b_only = sum(y["agent_won"] and not x["agent_won"] for x, y in pairs)
    n = len(pairs)
    changed = a_only + b_only
    wins_a, wins_b = both + a_only, both + b_only
    return {
        "a": name_a, "b": name_b, "paired_games": n,
        "unpaired_games": len(a) + len(b) - 2 * n,
        "win_rate_a": wins_a / n if n else None, "win_rate_b": wins_b / n if n else None,
        "both_won": both, "a_only": a_only, "b_only": b_only, "both_lost": n - both - a_only - b_only,
        "mcnemar_p": binomtest(a_only, changed, 0.5).pvalue if changed else 1.0,
        "fisher_p": fisher_exact([[wins_a, n - wins_a], [wins_b, n - wins_b]])[1] if n else 1.0,
    }


def default_pairs(conditions) -> list[tuple[str, str]]:
    """Tools on vs tools off, for each model and opponent that have both."""
    pairs = []
    for c in sorted(conditions):
        if re.match(r"llm(-.+)?_tools-on_vs_", c):       # llm-<model> for another model than Qwen 1.5B
            off = c.replace("tools-on", "tools-off", 1)
            if off in conditions:
                pairs.append((c, off))
    return pairs


# --------------------------------------------------------------------------- figure
INK, INK_2, GRID, SERIES = "#191919", "#666666", "#e6e6e6", "#257de0"


def label(condition: str) -> str:
    """'llm_tools-on_vs_scripted' -> 'Agent, tools on, vs scripted bot'."""
    agent, _, opponent = condition.partition("_vs_")
    names = {"llm_tools-on": "Agent, tools on", "llm_tools-off": "Agent, tools off",
             "scripted": "Scripted bot", "random": "Random bot"}
    model = re.match(r"llm-(.+?)(_tools-(?:on|off))$", agent)
    if model:
        agent = names["llm" + model[2]].replace("Agent", f"Agent ({model[1].removesuffix('-latest')})")
    return f"{names.get(agent, agent)} vs {opponent} bot" if opponent else condition


def plot(table: list[dict], out: Path):
    """Dot = win rate, line = 95% Wilson interval, one row per condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = table[::-1]                                       # first condition on top
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(rows) + 1.3), dpi=200)
    y = list(range(len(rows)))
    for i, r in zip(y, rows):
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=SERIES, lw=2, solid_capstyle="round", zorder=3)
        ax.plot(r["win_rate"], i, "o", ms=8, color=SERIES, mec="white", mew=2, zorder=4)
        ax.text(min(r["ci_high"] + 0.025, 1.02), i, f"{r['win_rate']:.0%}", va="center",
                fontsize=9, color=INK)
    ax.axvline(0.5, color=INK_2, lw=1.5, ls=(0, (6, 4)), zorder=2)
    ax.text(0.51, len(rows) - 0.45, "50%: even", ha="left", va="bottom", fontsize=8, color=INK_2)
    ax.set_yticks(y, [f"{label(r['condition'])}  (n = {r['n']})" for r in rows], fontsize=9, color=INK)
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=INK_2)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Agent win rate, with 95% Wilson interval", fontsize=9, color=INK_2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- outputs
def write_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def report(results_dir: Path = RESULTS_DIR, out_dir: Path = REPORTS_DIR, extra_pairs=(), log=print):
    data = {c: rows for c, rows in load_all(results_dir).items() if rows}
    if not data:
        raise SystemExit(f"no results in {results_dir}: run src.eval.games first")
    table = [summarize(c, rows) for c, rows in data.items()]
    pairs = default_pairs(data) + [tuple(p) for p in extra_pairs]
    for a, b in pairs:
        missing = [c for c in (a, b) if c not in data]
        if missing:
            raise SystemExit(f"no results for {', '.join(missing)} in {results_dir}")
    tests = [paired_test(data[a], data[b], a, b) for a, b in pairs]

    write_csv(table, out_dir / "winrate_table.csv")
    if tests:
        write_csv(tests, out_dir / "ablation.csv")
    plot(table, out_dir / "figures" / "winrate.png")

    log("Win rate of the agent (95% Wilson interval)")
    for r in table:
        log(f"  {r['condition']:<28} {r['wins']:>3}/{r['n']:<3} {r['win_rate']:>5.0%}  "
            f"[{r['ci_low']:.0%}, {r['ci_high']:.0%}]  turns {r['mean_turns']:.1f}  "
            f"invalid/game {r['invalid_per_game']:.2f}")
    for t in tests:
        log(f"\n{t['a']} vs {t['b']} on {t['paired_games']} paired games:")
        log(f"  both won {t['both_won']}, only {t['a']} won {t['a_only']}, "
            f"only {t['b']} won {t['b_only']}, both lost {t['both_lost']}")
        log(f"  exact McNemar p = {t['mcnemar_p']:.4f}   (Fisher, unpaired: p = {t['fisher_p']:.4f})")
        if t["unpaired_games"]:
            log(f"  warning: {t['unpaired_games']} game(s) played in only one condition were left out")
    log(f"\nwritten: {out_dir / 'winrate_table.csv'}"
        + (f", {out_dir / 'ablation.csv'}" if tests else "") + f", {out_dir / 'figures' / 'winrate.png'}")
    return table, tests


def cost(games: int, decisions: float, calls: float, in_tokens: int, out_tokens: int,
         in_price: float, out_price: float) -> dict:
    """Estimated LLM cost of a run, before launching it. Prices in $ per million tokens."""
    n_calls = games * decisions * calls
    tok_in, tok_out = n_calls * in_tokens, n_calls * out_tokens
    return {"api_calls": n_calls, "input_tokens": tok_in, "output_tokens": tok_out,
            "dollars": (tok_in * in_price + tok_out * out_price) / 1e6}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Win rates, intervals and ablation tests (F11).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report", help="table, ablation tests and figure from results/games/")
    r.add_argument("--results", type=Path, default=RESULTS_DIR)
    r.add_argument("--out", type=Path, default=REPORTS_DIR)
    r.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                   help="also compare conditions A and B (McNemar), e.g. two bots")

    c = sub.add_parser("cost", help="estimate the LLM cost of the runs before launching them")
    c.add_argument("--games", type=int, default=120, help="4 conditions x 30 games")
    c.add_argument("--decisions", type=float,
                   help="agent decisions per game (default: mean over results/games/)")
    c.add_argument("--calls-per-decision", type=float, default=1.0,
                   help="API calls per decision: a tool call adds one call that resends the context")
    c.add_argument("--in-tokens", type=int, required=True, help="input tokens per API call")
    c.add_argument("--out-tokens", type=int, required=True, help="output tokens per API call")
    c.add_argument("--in-price", type=float, required=True, help="$ per million input tokens")
    c.add_argument("--out-price", type=float, required=True, help="$ per million output tokens")
    a = ap.parse_args(argv)

    if a.cmd == "report":
        report(a.results, a.out, a.pair)
    else:
        decisions = a.decisions
        if decisions is None:
            # the LLM agent if it has played, else the scripted bot (the random bot plays
            # far more moves than a sensible player: it rarely ends its turn)
            rows = [r for rows in load_all().values() for r in rows]
            for kind in ("llm", "scripted"):
                chosen = [r for r in rows if r["condition"].startswith(kind)]
                if chosen:
                    break
            if not chosen:
                raise SystemExit("no LLM or scripted-bot results to estimate decisions per game: "
                                 "pass --decisions")
            decisions = _mean(r["agent_decisions"] for r in chosen)
            print(f"decisions per game: {decisions:.1f}, mean over the {kind} agent's {len(chosen)} games")
        e = cost(a.games, decisions, a.calls_per_decision, a.in_tokens, a.out_tokens, a.in_price, a.out_price)
        print(f"{a.games} games x {decisions:.1f} decisions x {a.calls_per_decision:g} calls "
              f"= {e['api_calls']:,.0f} API calls")
        print(f"{e['input_tokens'] / 1e6:.1f} M input tokens, {e['output_tokens'] / 1e6:.2f} M output tokens "
              f"-> about ${e['dollars']:,.2f}")


if __name__ == "__main__":
    main()
