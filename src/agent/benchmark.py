"""Decision benchmark: is the agent's move a good one, on positions labelled by hand?

    python -m src.agent.benchmark --split dev                       # Mistral Medium (API), few-shot
    python -m src.agent.benchmark --split dev --zero-shot
    python -m src.agent.benchmark --split dev --model Qwen/Qwen2.5-1.5B-Instruct
    python -m src.agent.benchmark --split dev --baselines           # first / pass, no model
    python -m src.agent.benchmark --split dev --report <reference run>
    python -m src.agent.benchmark --split dev --orders              # selection metric, 3 move orders
    python -m src.agent.benchmark --split dev --outcomes            # agent v2 on these positions

Positions: data/agent_bench/positions.json, 12 categories x 4 (2 dev, 2 test each), plus the 3
few-shot examples (split "train", never scored). Each one is built card by card with the real engine
(src/agent/positions.py), so the moves the agent sees are exactly the engine's moves. Settings are
chosen on dev; test is run once, with the settings fixed before (docs/agent.md).

Metrics, per run:
- accuracy: share of positions where the chosen move is labelled good, with a 95 % bootstrap
  interval (10,000 resamples of the positions, percentile method, seed 0);
- passivity: among positions where only non-phase moves are good, share of answers that are a
  phase move (next_phase / end_turn / pass), the failure seen in full games;
- p(good): probability the model puts on the good moves (scoring mode), a softer view of accuracy;
- invalid: answers that are not a legal move (generation mode only; scoring cannot produce one);
- seconds and tokens per decision.
Two runs on the same positions are compared with a paired bootstrap of the accuracy difference.
The final configuration is chosen on the accuracy pooled over 3 move orders (--orders).
"""
import argparse
import json
import random
import time
from pathlib import Path

from .agent import PHASE_MOVES, AgentConfig, LLMAgent
from .positions import build, good_indices, load_positions

OUT = Path("results/agent_bench")
BOOT, SEED = 10_000, 0
ORDERS = ("", "_shuf1", "_shuf2")      # engine order, then the 2 shuffled orders of the protocol


def check_positions(positions: list[dict]) -> list[dict]:
    """Every position builds, has a good move, and is not trivial (some move is not good)."""
    rows = []
    for spec in positions:
        eng = build(spec)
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
           "invalid": sum(r["chosen_type"] == "invalid" for r in rows),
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
    rows = []
    for k, spec in enumerate(positions):
        eng = build(spec)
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
    lines = ["| Run | Accuracy | 95 % CI | Passivity | Invalid | p(good) | s / decision | vs reference |",
             "|---|---|---|---|---|---|---|---|"]
    for f in runs:
        s = json.loads(f.read_text(encoding="utf-8"))
        diff = ""
        if ref_rows is not None and s["run"] != reference:
            rows = [json.loads(l) for l in (OUT / f"{s['run']}.jsonl").read_text().splitlines()]
            d, (lo, hi) = paired_diff_ci([float(r["correct"]) for r in ref_rows],
                                         [float(r["correct"]) for r in rows])
            diff = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(f"| {s['run']} | {s['accuracy']:.3f} | {s['ci95'][0]:.3f}-{s['ci95'][1]:.3f} | "
                     f"{s['passivity']:.2f} | {s.get('invalid', '')} | {s.get('mean_p_good', '')} | {s.get('mean_latency_s', '')} | {diff} |")
    return "\n".join(lines)


def load_rows(run: str) -> list[dict]:
    return [json.loads(l) for l in (OUT / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()]


def order_means(stem: str, split: str) -> dict[str, float]:
    """Per position, the mean result of one configuration over the 3 move orders of ORDERS."""
    res: dict[str, list[float]] = {}
    for o in ORDERS:
        for r in load_rows(f"{stem}{o}_{split}"):
            res.setdefault(r["id"], []).append(float(r["correct"]))
    assert all(len(v) == len(ORDERS) for v in res.values()), f"{stem}: an order is missing"
    return {pid: sum(v) / len(v) for pid, v in res.items()}


def order_table(split: str, reference: str = "baseline-first") -> str:
    """Selection metric (docs/agent.md, section 5): accuracy pooled over the engine order and the 2
    shuffles, for every configuration saved in the 3 orders. The 3 answers to one position are not
    independent, so the interval resamples positions with their 3 orders together (cluster
    bootstrap), and the difference with `reference` is paired by position."""
    stems = sorted(f.name[:-len(f"_shuf1_{split}.jsonl")] for f in OUT.glob(f"*_shuf1_{split}.jsonl"))
    stems = [s for s in stems if all((OUT / f"{s}{o}_{split}.jsonl").exists() for o in ORDERS)]
    ref = order_means(reference, split)
    ids = sorted(ref)
    lines = [f"| Configuration | Accuracy, 3 orders | 95 % CI | vs {reference} | s / decision |",
             "|---|---|---|---|---|"]
    for stem in stems:
        m = order_means(stem, split)
        assert sorted(m) == ids, f"{stem}: not the same positions as {reference}"
        xs = [m[i] for i in ids]
        lo, hi = bootstrap_ci(xs)
        diff = ""
        if stem != reference:
            d, (dlo, dhi) = paired_diff_ci([ref[i] for i in ids], xs)
            diff = f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        lat = [json.loads((OUT / f"{stem}{o}_{split}.summary.json").read_text(encoding="utf-8"))
               .get("mean_latency_s", 0.0) for o in ORDERS]
        lines.append(f"| {stem} | {sum(xs) / len(xs):.3f} | {lo:.3f}-{hi:.3f} | {diff} | "
                     f"{sum(lat) / len(lat):.2f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Decision benchmark of the agent.")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--model", default=None)
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--choice", choices=["score", "generate"], default="score")
    ap.add_argument("--calibrate", action="store_true", help="contextual calibration of the labels")
    ap.add_argument("--outcomes", action="store_true", help="agent v2: attack results in the moves")
    ap.add_argument("--verdict", action="store_true", help="agent v2: each result starts with its verdict")
    ap.add_argument("--mask", action="store_true", help="agent v2: attacks that can only lose are not offered")
    ap.add_argument("--baselines", action="store_true", help="only the no-model baselines")
    ap.add_argument("--shuffle", type=int, default=None, metavar="SEED",
                    help="show the moves in a random order (position-bias control)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--report", metavar="REFERENCE_RUN", nargs="?", const="",
                    help="print the table of saved runs on --split (paired difference vs a run)")
    ap.add_argument("--orders", action="store_true",
                    help="print the accuracy pooled over the 3 move orders (selection metric)")
    a = ap.parse_args()
    if a.report is not None:
        print(report(a.split, a.report or None))
        return
    if a.orders:
        print(order_table(a.split))
        return

    positions = load_positions(a.split)
    check_positions(positions)
    OUT.mkdir(parents=True, exist_ok=True)
    shuf = f"_shuf{a.shuffle}" if a.shuffle is not None else ""
    if a.baselines:
        for kind in ("first", "pass"):
            rows = run_agent(FixedPolicy(kind), positions, a.shuffle)
            save(f"baseline-{kind}{shuf}{a.tag}_{a.split}", {"policy": kind}, rows)
        return

    from .llm import DEFAULT_MODEL, load_llm
    model = a.model or DEFAULT_MODEL
    cfg = AgentConfig(few_shot=not a.zero_shot, tools=a.tools, choice=a.choice, calibrate=a.calibrate,
                      outcomes=a.outcomes, verdict=a.verdict, mask=a.mask)
    llm = load_llm(model)
    agent = LLMAgent(llm, cfg)
    run = (f"{model.split('/')[-1]}_{'zs' if a.zero_shot else 'fs'}{'_tools' if a.tools else ''}"
           f"_{a.choice}{'_cal' if a.calibrate else ''}{'_outcomes' if a.outcomes else ''}"
           f"{'_verdict' if a.verdict else ''}{'_mask' if a.mask else ''}{shuf}{a.tag}_{a.split}")
    save(run, agent.describe(), run_agent(agent, positions, a.shuffle))
    if hasattr(llm, "usage"):
        print("API usage:", llm.usage)


def save(run: str, config: dict, rows: list[dict]) -> None:
    """One line per position in <run>.jsonl, the summary in <run>.summary.json."""
    summary = {"run": run, "config": config, **summarize(rows)}
    with open(OUT / f"{run}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (OUT / f"{run}.summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
