"""Decision benchmark: is the agent's move a good one, on positions labelled by hand?

    python -m src.agent.benchmark --split dev                       # 0.5B, few-shot, scoring
    python -m src.agent.benchmark --split dev --zero-shot
    python -m src.agent.benchmark --split dev --model Qwen/Qwen2.5-1.5B-Instruct
    python -m src.agent.benchmark --baselines                       # random / first / pass, no model

Positions: data/agent_bench/positions.json (11 categories x 4, dev / test). Each one is built card by
card with the real engine, so the moves the agent sees are exactly the engine's moves.

Metrics, per run:
- accuracy: share of positions where the chosen move is labelled good, with a 95 % bootstrap
  interval (10,000 resamples of the positions, percentile method, seed 0);
- passivity: among positions where only non-phase moves are good, share of answers that are a
  phase move (next_phase / end_turn / pass), the failure seen in full games;
- p(good): probability the model puts on the good moves (scoring mode), a softer view of accuracy;
- seconds and tokens per decision.
Two runs on the same positions are compared with a paired bootstrap of the accuracy difference.
"""
import argparse
import json
import random
import time
from pathlib import Path

from src.engine.cards import load_deck
from src.engine.state import Phase, Pos

from .agent import PHASE_MOVES, AgentConfig, LLMAgent
from .positions import Position

BENCH = Path("data/agent_bench/positions.json")
OUT = Path("results/agent_bench")
DECKS = {0: "data/decks/yugi_playable.json", 1: "data/decks/kaiba_playable.json"}
FILLER = {0: "Feral Imp", 1: "Ryu-Kishin"}       # face-down deck cards, never seen
POS = {"atk": Pos.ATK, "def": Pos.DEF, "set": Pos.SET}
BOOT, SEED = 10_000, 0


def load_positions(split: str | None = None) -> list[dict]:
    ps = json.loads(BENCH.read_text(encoding="utf-8"))["positions"]
    return [p for p in ps if split in (None, "all", p["split"])]


def _cards():
    out = {}
    for seat, path in DECKS.items():
        out[seat] = {c.name: c for c in load_deck(path)}
    return out


def matches(move: dict, matcher: dict, eng) -> bool:
    if "type" in matcher and move["type"] != matcher["type"]:
        return False
    if "card" in matcher and move["card_name"] != matcher["card"]:
        return False
    if "target" in matcher:
        if not move["targets"]:
            return False
        t = eng.find(move["targets"][0])
        if t is None or t.data.name != matcher["target"]:
            return False
    return True


def build(spec: dict, cards=None):
    """Engine at the position, ready for the agent (seat spec['seat']) to decide."""
    cards = cards or _cards()
    me, opp = spec["seat"], 1 - spec["seat"]
    window = spec.get("before")
    b = Position(turn=spec["turn"], phase=Phase(spec["phase"]), active=opp if window else me)
    for p, side in ((me, spec.get("me", {})), (opp, spec.get("opp", {}))):
        deck = cards[p]
        b.lp(p, side.get("lp", 8000))
        for name in side.get("hand", []):
            b.hand(deck[name], p)
        for name, pos in side.get("monsters", []):
            b.monster(deck[name], p, POS[pos], placed=1)
        for name in side.get("st", []):
            b.spell_trap(deck[name], p, placed=1)
        for name in side.get("gy", []):
            b.graveyard(deck[name], p)
        b.deck(deck[FILLER[p]], p, n=15)
    eng = b.engine()
    if window:
        m = [m for m in eng.moves_for(opp) if matches(m, window, eng)]
        assert len(m) == 1, f"{spec['id']}: 'before' matches {len(m)} moves"
        eng.step_index(m[0]["index"])
    assert eng.decider() == me, f"{spec['id']}: the agent is not the one to decide"
    return eng


def good_indices(spec: dict, eng, moves: list[dict]) -> set[int]:
    return {m["index"] for m in moves if any(matches(m, g, eng) for g in spec["good"])}


def check_positions(positions: list[dict]) -> list[dict]:
    """Every position builds, has a good move, and is not trivial (some move is not good)."""
    cards, rows = _cards(), []
    for spec in positions:
        eng = build(spec, cards)
        moves = eng.moves_for(spec["seat"])
        good = good_indices(spec, eng, moves)
        assert good, f"{spec['id']}: no legal move is labelled good"
        assert len(good) < len(moves), f"{spec['id']}: every move is good"
        rows.append({"id": spec["id"], "n_moves": len(moves), "n_good": len(good)})
    return rows


def bootstrap_ci(xs: list[float], n: int = BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_diff_ci(a: list[float], b: list[float], n: int = BOOT, seed: int = SEED):
    """95 % interval of mean(b - a) over the same positions (resampled together)."""
    d = [y - x for x, y in zip(a, b)]
    return sum(d) / len(d), bootstrap_ci(d, n, seed)


def summarize(rows: list[dict]) -> dict:
    acc = [float(r["correct"]) for r in rows]
    active = [r for r in rows if r["good_is_active"]]
    passive = [float(r["chosen_type"] in PHASE_MOVES) for r in active]
    lo, hi = bootstrap_ci(acc)
    out = {"n": len(rows), "accuracy": round(sum(acc) / len(acc), 3), "ci95": [round(lo, 3), round(hi, 3)],
           "passivity": round(sum(passive) / max(len(passive), 1), 3),
           "random_expected": round(sum(r["n_good"] / r["n_moves"] for r in rows) / len(rows), 3)}
    pg = [r["p_good"] for r in rows if r.get("p_good") is not None]
    if pg:
        out["mean_p_good"] = round(sum(pg) / len(pg), 3)
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    if lat:
        out["mean_latency_s"] = round(sum(lat) / len(lat), 2)
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["correct"])
    out["by_category"] = {c: f"{sum(v)}/{len(v)}" for c, v in cats.items()}
    return out


def shuffled(moves: list[dict], seed: int) -> list[dict]:
    """The same moves in another order, re-indexed 0..n-1; 'engine_index' keeps the original index."""
    order = list(range(len(moves)))
    random.Random(seed).shuffle(order)
    return [{**moves[j], "index": i, "engine_index": moves[j]["index"]} for i, j in enumerate(order)]


def run_agent(agent, positions: list[dict], shuffle_seed: int | None = None) -> list[dict]:
    """Ask the agent each position. With shuffle_seed, the moves are shown in a random order: an
    agent that reads the position does not care, an agent with a bias for a label or a place does."""
    cards, rows = _cards(), []
    for k, spec in enumerate(positions):
        eng = build(spec, cards)
        view, moves = eng.view(spec["seat"]), eng.moves_for(spec["seat"])
        if shuffle_seed is not None:
            moves = shuffled(moves, shuffle_seed * 1000 + k)
        good = good_indices(spec, eng, moves)
        agent.game_id = spec["id"]
        t0 = time.perf_counter()
        ans = agent.choose(view, moves)
        rec = agent.records[-1] if hasattr(agent, "records") and agent.records else {}
        probs = rec.get("all_probs")
        rows.append({
            "id": spec["id"], "split": spec["split"], "category": spec["category"],
            "n_moves": len(moves), "n_good": len(good), "answer": ans,
            "correct": ans in good,
            "chosen_type": moves[ans]["type"] if 0 <= ans < len(moves) else "invalid",
            "chosen": moves[ans]["description"] if 0 <= ans < len(moves) else None,
            "good_is_active": all(moves[i]["type"] not in PHASE_MOVES for i in good),
            "p_good": round(sum(probs[i] for i in good), 4) if probs else None,
            "tool_calls": rec.get("tool_calls"), "prompt_tokens": rec.get("prompt_tokens"),
            "latency_s": round(time.perf_counter() - t0, 3)})
        print(f"{spec['id']:>3} {'OK ' if rows[-1]['correct'] else 'BAD'} "
              f"{rows[-1]['chosen_type']:<15} p_good={rows[-1]['p_good']} "
              f"{rows[-1]['latency_s']} s", flush=True)
    return rows


class FixedPolicy:
    """Baselines without a model: 'first' legal move, or 'pass' (a phase move whenever possible)."""
    def __init__(self, kind: str):
        self.kind, self.name, self.records = kind, kind, []

    def choose(self, view, moves):
        if self.kind == "pass":
            for t in ("pass", "next_phase", "end_turn"):
                for m in moves:
                    if m["type"] == t:
                        return m["index"]
        return moves[0]["index"]


def report(split: str, reference: str | None = None) -> str:
    """Markdown table of every saved run on `split`; with `reference`, the paired difference."""
    runs = sorted(OUT.glob(f"*_{split}.summary.json"))
    ref_rows = None
    if reference:
        ref_rows = [json.loads(l) for l in (OUT / f"{reference}.jsonl").read_text().splitlines()]
    lines = ["| Run | Accuracy | 95 % CI | Passivity | p(good) | s / decision | vs reference |",
             "|---|---|---|---|---|---|---|"]
    for f in runs:
        s = json.loads(f.read_text(encoding="utf-8"))
        diff = ""
        if ref_rows is not None and s["run"] != reference:
            rows = [json.loads(l) for l in (OUT / f"{s['run']}.jsonl").read_text().splitlines()]
            d, (lo, hi) = paired_diff_ci([float(r["correct"]) for r in ref_rows],
                                         [float(r["correct"]) for r in rows])
            diff = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(f"| {s['run']} | {s['accuracy']:.3f} | {s['ci95'][0]:.3f}-{s['ci95'][1]:.3f} | "
                     f"{s['passivity']:.2f} | {s.get('mean_p_good', '')} | {s.get('mean_latency_s', '')} | {diff} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Decision benchmark of the agent.")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--model", default=None)
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--choice", choices=["score", "generate"], default="score")
    ap.add_argument("--calibrate", action="store_true", help="contextual calibration of the labels")
    ap.add_argument("--baselines", action="store_true", help="only the no-model baselines")
    ap.add_argument("--shuffle", type=int, default=None, metavar="SEED",
                    help="show the moves in a random order (position-bias control)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--report", metavar="REFERENCE_RUN", nargs="?", const="",
                    help="print the table of saved runs on --split (paired difference vs a run)")
    a = ap.parse_args()
    if a.report is not None:
        print(report(a.split, a.report or None))
        return

    positions = load_positions(a.split)
    check_positions(positions)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.baselines:
        for kind in ("first", "pass"):
            rows = run_agent(FixedPolicy(kind), positions, a.shuffle)
            print(kind, json.dumps(summarize(rows)))
        return

    from .llm import DEFAULT_MODEL, LocalLLM
    model = a.model or DEFAULT_MODEL
    cfg = AgentConfig(few_shot=not a.zero_shot, tools=a.tools, choice=a.choice, calibrate=a.calibrate)
    llm = LocalLLM(model)
    agent = LLMAgent(llm, cfg)
    run = (f"{model.split('/')[-1]}_{'zs' if a.zero_shot else 'fs'}{'_tools' if a.tools else ''}"
           f"_{a.choice}{'_cal' if a.calibrate else ''}"
           f"{f'_shuf{a.shuffle}' if a.shuffle is not None else ''}{a.tag}_{a.split}")
    rows = run_agent(agent, positions, a.shuffle)
    summary = {"run": run, "config": agent.describe(), **summarize(rows)}
    with open(OUT / f"{run}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (OUT / f"{run}.summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
