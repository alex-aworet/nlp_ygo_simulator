"""Decisions of real games, each move valued by simulated games: the benchmark of agent v3.

    python -m src.agent.value_bench build                         # writes data/agent_bench/value_positions.json
    python -m src.agent.value_bench stats                         # what the positions are made of
    python -m src.agent.value_bench examples                      # the solved examples of agent v3
    python -m src.agent.value_bench show 5012-33                  # one position and what its moves are worth
    python -m src.agent.value_bench baselines --split dev         # without a model
    python -m src.agent.value_bench run llm:outcomes,verdict,mask --split dev --low-memory    # agent v2
    python -m src.agent.value_bench compare llm:outcomes,verdict,mask llm --split dev         # paired
    python -m src.agent.value_bench chance llm:outcomes,verdict,mask --split dev  # a random choice among its moves

Why another benchmark. The one of agent v2 (battle_bench.py) leaves out the positions with a face-down
monster, and the direct test (docs/agent.md 10.1) found the worst fault of v2 there. It has no Main
Phase either, where the agent loses as many games. Its labels come from the battle alone; here a move
is worth the games it wins (move_values.py), so every kind of decision is measured in the same unit.

Positions. The games of battle_bench.py (the scripted bot against the random one, both decks and both
turn orders) on seeds of their own. Four kinds of decision, the first three being those that agent v3 is
made for:
- hidden: a Battle Phase where the best attack on offer is on a face-down monster (no direct attack, no
          attack that wins for sure), ten moves on offer at most;
- main:   a Main Phase with a monster to play or to turn, or a spell to activate, ten moves on offer at
          most (Setting a trap or not costs nothing either way, docs/agent.md 10.3);
- long:   more than ten moves on offer, in a Main Phase or a Battle Phase;
- window: a response window, to activate a trap or not. Nothing in v3 is about the traps, but a new way
          of asking the model changes these decisions too.
The moves "on offer" are those that agent v2 is shown: the attacks that can only lose are left out
(outcomes.losing). A decision that the agent makes without the model is not kept.

At most one position per game and kind, drawn at random. Positions of games already won or lost are
left out: whatever is played there, nothing changes. A game is open if a quick first simulation gives
the player between 10 % and 90 % of the games on average over its moves; the values kept in the file
come from other draws. No model plays any part in the choice.
"""
import argparse
import json
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from src.engine.bots import ScriptedBot
from src.engine.engine import Engine
from src.engine.state import Phase

from .agent import PRUNABLE
from .battle_bench import decisions, fingerprint, mcnemar_exact, replay
from .benchmark import FixedPolicy, bootstrap_ci, paired_diff_ci
from .game_analysis import ChanceModel, best_attack
from .move_values import values
from .outcomes import losing
from .players import FINAL_MODEL, condition_part, make_agent
from .prompts import GAME_EXAMPLES

BENCH = Path("data/agent_bench/value_positions.json")
OUT = Path("results/value_bench")
SPLIT_SEEDS = {"dev": range(4000, 4200), "test": range(5000, 5400)}     # used nowhere else
EXAMPLE_SEEDS = range(4200, 4400)                                       # the solved examples of agent v3
PER_KIND = {"dev": 40, "test": 60}
KINDS = ("hidden", "main", "long", "window")
SHORT = 10                               # moves on offer with one-digit labels
AT_STAKE = {"normal_summon", "tribute_summon", "flip_summon", "set_monster", "change_position", "activate"}
DRAWS = 100                              # simulated games per move
QUICK, OPEN = 20, (0.1, 0.9)             # the first simulation, and the games it keeps
QUICK_SEED = 999                         # its draws are not those of the values


# --------------------------------------------------------------------------- positions
def offered(view: dict, moves: list[dict]) -> list[dict]:
    """The moves that agent v2 is shown."""
    return [m for m in moves if not losing(view, m)]


def kind_of(eng: Engine, seat: int) -> str | None:
    """The kind of the decision, or None if it is not one the benchmark keeps."""
    view, moves = eng.view(seat), eng.moves_for(seat)
    if eng.s.window is not None:
        return "window" if len(moves) > 1 else None
    shown = offered(view, moves)
    if {m["type"] for m in shown} <= PRUNABLE:
        return None
    if len(shown) > SHORT:
        return "long"
    if eng.s.phase != Phase.BATTLE:
        return "main" if {m["type"] for m in shown} & AT_STAKE else None
    return "hidden" if best_attack(view, shown) == "face-down" else None


def candidates(seed: int) -> dict[str, list[int]]:
    """{kind: numbers of the decisions of this game}"""
    out = {k: [] for k in KINDS}
    for k, eng, seat in decisions(seed):
        kind = kind_of(eng, seat)
        if kind:
            out[kind].append(k)
    return out


def is_open(eng: Engine, seat: int, quick: int = QUICK) -> bool:
    won = values(eng, seat, quick, seed=QUICK_SEED)
    return OPEN[0] <= statistics.mean(won) / quick <= OPEN[1]


def position(job: tuple) -> dict | None:
    """One position with the value of its moves, or None if the game is already decided."""
    split, kind, seed, k, draws, quick = job
    eng, seat = replay(seed, k)
    if not is_open(eng, seat, quick):
        return None
    view, moves = eng.view(seat), eng.moves_for(seat)
    return {"id": f"{seed}-{k}", "split": split, "kind": kind, "seed": seed, "k": k, "seat": seat,
            "turn": eng.s.turn, "phase": eng.s.phase.value, "offered": len(offered(view, moves)),
            "bot": ScriptedBot().choose(view, moves), "types": [m["type"] for m in moves],
            "moves": [m["description"] for m in moves], "won": values(eng, seat, draws),
            "draws": draws, "fingerprint": fingerprint(moves)}


def build(seeds=SPLIT_SEEDS, per_kind=PER_KIND, draws: int = DRAWS, quick: int = QUICK,
          sample_seed: int = 0, workers: int = 5, kinds=KINDS, log=print) -> dict:
    """The benchmark: per_kind positions of each kind in each split, from games in a random order. The
    draw of a kind does not depend on the other ones, so they can be built apart (merge)."""
    out, meta = [], {"seeds": {s: [r.start, r.stop - 1] for s, r in seeds.items()}, "draws": draws,
                     "per_kind": per_kind, "sample_seed": sample_seed, "candidates": {}, "decided": {}}
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        run = pool.map if pool else map
        for split, games in seeds.items():
            found = dict(zip(games, run(candidates, games)))
            meta["candidates"][split] = {k: sum(len(c[k]) for c in found.values()) for k in KINDS}
            for kind in kinds:
                rng = random.Random(f"{sample_seed} {split} {kind}")
                order = [g for g in games if found[g][kind]]
                rng.shuffle(order)
                jobs = [(split, kind, g, rng.choice(found[g][kind]), draws, quick) for g in order]
                kept, closed, need = [], 0, per_kind[split]
                while len(kept) < need and jobs:
                    n = min(len(jobs), max(workers, need - len(kept)))
                    for p in run(position, jobs[:n]):
                        if p is None:
                            closed += len(kept) < need
                        elif len(kept) < need:
                            kept.append(p)
                    jobs = jobs[n:]
                assert len(kept) == need, f"{split}: only {len(kept)} '{kind}' positions"
                meta["decided"][f"{split} {kind}"] = closed
                out += sorted(kept, key=lambda p: (p["seed"], p["k"]))
                log(f"{split} {kind}: {need} positions, {closed} games already decided left out")
    return {"meta": meta, "positions": out}


def merge(old: dict, new: dict) -> dict:
    """The kinds of `new` in place of the same kinds of `old`."""
    kinds = {p["kind"] for p in new["positions"]}
    ps = [p for p in old["positions"] if p["kind"] not in kinds] + new["positions"]
    ps.sort(key=lambda p: (p["split"], KINDS.index(p["kind"]), p["seed"], p["k"]))
    return {"meta": {**new["meta"], "decided": {**old["meta"]["decided"], **new["meta"]["decided"]}},
            "positions": ps}


def choose_examples(positions: list[dict]) -> list[dict]:
    """The solved examples of agent v3 (option `examples`, prompts.py): an attack on a face-down monster,
    and two Main Phases whose best moves are of two types. An example needs one good answer: these are the
    positions whose best move wins the most games above the second best. It is not a phase move: to end the
    turn is sometimes the best only because the bot, which plays the rest, would waste a card."""
    found = {"hidden": [], "main": []}
    for pos in positions:
        _eng, view, moves = rebuild(pos)
        shown = offered(view, moves)
        won = [pos["won"][m["index"]] for m in shown]
        order = sorted(range(len(won)), key=lambda i: -won[i])
        good, second, bad = order[0], order[1], order[-1]
        if shown[good]["type"] not in PRUNABLE:
            found[pos["kind"]].append(
                {"id": pos["id"], "kind": pos["kind"], "what": shown[good]["type"], "good": good, "bad": bad,
                 "margin": won[good] - won[second], "won": won, "draws": pos["draws"], "view": view,
                 "moves": [{**m, "index": j} for j, m in enumerate(shown)]})
    attack, main = (sorted(found[k], key=lambda e: (-e["margin"], e["id"])) for k in ("hidden", "main"))
    return [attack[0], main[0], next(e for e in main if e["what"] != main[0]["what"])]


def load(*splits: str) -> list[dict]:
    ps = json.loads(BENCH.read_text(encoding="utf-8"))["positions"]
    return [p for p in ps if not splits or p["split"] in splits]


def rebuild(pos: dict) -> tuple[Engine, dict, list[dict]]:
    """Engine, view and moves of a stored position, checked against its fingerprint."""
    eng, seat = replay(pos["seed"], pos["k"])
    moves = eng.moves_for(seat)
    if seat != pos["seat"] or fingerprint(moves) != pos["fingerprint"]:
        raise RuntimeError(f"{pos['id']}: the replay gives another position (engine or bots changed)")
    return eng, eng.view(seat), moves


def worth(pos: dict) -> dict:
    """What a position is worth (share of the simulated games won) by the way of choosing the move."""
    v = [w / pos["draws"] for w in pos["won"]]
    stop = next(i for t in ("pass", "next_phase", "end_turn") for i, x in enumerate(pos["types"]) if x == t)
    return {"bot": v[pos["bot"]], "random": statistics.mean(v), "best": max(v), "worst": min(v),
            "stop": v[stop]}


# --------------------------------------------------------------------------- runs
def run_policy(player, positions: list[dict], out: Path | None = None, log=print) -> list[dict]:
    """The player's move in every position, one line each. With `out`, the lines are written as they
    come and a stopped run goes on where it stopped."""
    rows = read(out) if out else []
    done = {r["id"] for r in rows}
    f = out.open("a", encoding="utf-8") if out else None
    for pos in positions:
        if pos["id"] in done:
            continue
        _eng, view, moves = rebuild(pos)
        t0 = time.perf_counter()
        answer = player.choose(view, moves)
        seconds = time.perf_counter() - t0
        records = getattr(player, "records", None)
        rec = records[-1] if records else {}
        rows.append({"id": pos["id"], "split": pos["split"], "kind": pos["kind"], "answer": answer,
                     "type": moves[answer]["type"], "move": moves[answer]["description"],
                     "first": answer == offered(view, moves)[0]["index"],
                     "value": pos["won"][answer] / pos["draws"], **worth(pos),
                     "all_probs": rec.get("all_probs"), "mode": rec.get("mode", "policy"),
                     "prompt_tokens": rec.get("prompt_tokens"), "latency_s": round(seconds, 2)})
        if f:
            f.write(json.dumps(rows[-1]) + "\n")
            f.flush()
        r = rows[-1]
        log(f"{r['id']:>9} {r['kind']:<6} {r['value']:.2f} (bot {r['bot']:.2f}, best {r['best']:.2f}) "
            f"{r['latency_s']:>5} s  {r['move'][:90]}")
    if f:
        f.close()
    return rows


def read(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def by_kind(rows: list[dict]) -> dict[str, list[dict]]:
    return {k: [r for r in rows if r["kind"] == k] for k in KINDS if any(r["kind"] == k for r in rows)}


def summary(rows: list[dict]) -> dict:
    """Mean value of the chosen moves, over all the positions and by kind, with the references; how
    often the first move on offer is taken, and how often the player stops (passes, next phase, end)."""
    out = {}
    for name, rs in {"all": rows, **by_kind(rows)}.items():
        mean = lambda key: round(statistics.mean(r[key] for r in rs), 4)
        lo, hi = bootstrap_ci([r["value"] - r["bot"] for r in rs])
        out[name] = {"n": len(rs), "value": mean("value"), **{k: mean(k) for k in ("bot", "best", "random", "stop")},
                     "minus_bot": [round(mean("value") - mean("bot"), 4), round(lo, 4), round(hi, 4)],
                     "first": round(sum(r["first"] for r in rs) / len(rs), 3),
                     "stops": round(sum(r["type"] in PRUNABLE | {"pass"} for r in rs) / len(rs), 3),
                     "latency_s": mean("latency_s")}
    return out


def table(rows: list[dict]) -> str:
    lines = ["kind       n  value    bot   best  random   stop   value - bot, in points   first  stops  s"]
    for name, s in summary(rows).items():
        d, lo, hi = (100 * x for x in s["minus_bot"])
        lines.append(f"{name:<8}{s['n']:>4}  {s['value']:.3f}  {s['bot']:.3f}  {s['best']:.3f}   {s['random']:.3f}"
                     f"  {s['stop']:.3f}   {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]     {s['first']:>4.0%}   {s['stops']:>4.0%}"
                     f"  {s['latency_s']:.1f}")
    return "\n".join(lines)


def compare(a: list[dict], b: list[dict]) -> dict:
    """What the moves of b are worth against those of a, position by position: mean difference with a
    95 % paired bootstrap interval, and the positions where b's move is worth more, or less."""
    a, b = ({r["id"]: r for r in rows} for rows in (a, b))
    if sorted(a) != sorted(b):
        raise ValueError("the two runs are not on the same positions")
    out = {}
    for name in ("all", *by_kind(list(a.values()))):
        ids = [i for i in sorted(a) if name in ("all", a[i]["kind"])]
        if ids:
            va, vb = ([x[i]["value"] for i in ids] for x in (a, b))
            diff, (lo, hi) = paired_diff_ci(va, vb)
            more, less = (sum(s * (y - x) > 0 for x, y in zip(va, vb)) for s in (1, -1))
            out[name] = {"n": len(ids), "a": statistics.mean(va), "b": statistics.mean(vb),
                         "diff": (diff, lo, hi), "more": more, "less": less,
                         "p": mcnemar_exact(more, less)}
    return out


def compare_text(a_name: str, b_name: str, res: dict) -> str:
    lines = [f"{b_name} against {a_name}: games won after the chosen move"]
    for name, r in res.items():
        d, lo, hi = (100 * x for x in r["diff"])
        lines.append(f"{name:<7} {r['n']:>3} positions: {r['a']:.3f} -> {r['b']:.3f}, {d:+.1f} points "
                     f"[{lo:+.1f}, {hi:+.1f}]; worth more in {r['more']}, less in {r['less']} "
                     f"(exact sign test p = {r['p']:.2g})")
    return "\n".join(lines)


def chance(spec: str, positions: list[dict]) -> list[dict]:
    """A random choice among the moves that a version of the agent offers to its model, as the lines of a
    run: what its rules are worth on these positions without the model."""
    agent, rows = make_agent(spec, llm=ChanceModel()), []
    for pos in positions:
        _eng, view, moves = rebuild(pos)
        won = [pos["won"][m["index"]] for m in agent.offered(view, moves)]
        rows.append({"id": pos["id"], "kind": pos["kind"], "value": statistics.mean(won) / pos["draws"]})
    return rows


# --------------------------------------------------------------------------- command line
def stats_text(data: dict) -> str:
    lines = [f"decisions of each kind in the games: {json.dumps(data['meta']['candidates'])}",
             f"games already decided, left out: {json.dumps(data['meta']['decided'])}"]
    for split in SPLIT_SEEDS:
        for kind in KINDS:
            ps = [p for p in data["positions"] if (p["split"], p["kind"]) == (split, kind)]
            if not ps:
                continue
            w = [worth(p) for p in ps]
            mean = lambda f: 100 * statistics.mean(map(f, w))
            lines.append(
                f"{split} {kind:<6} n={len(ps)}, moves on offer median {statistics.median(p['offered'] for p in ps):.0f} "
                f"(max {max(p['offered'] for p in ps)}), Battle Phases {sum(p['phase'] == 'battle' for p in ps)}; "
                f"value of the bot's move {mean(lambda x: x['bot']):.0f} %, best - worst {mean(lambda x: x['best'] - x['worst']):.0f} "
                f"points; against the best move, a random one loses {mean(lambda x: x['best'] - x['random']):.1f}, stopping "
                f"{mean(lambda x: x['best'] - x['stop']):.1f}, the bot {mean(lambda x: x['best'] - x['bot']):.1f}")
    return "\n".join(lines)


def show(pid: str) -> str:
    from .render import render_board
    pos = next(p for p in load() if p["id"] == pid)
    _eng, view, moves = rebuild(pos)
    rows = [f"{100 * w / pos['draws']:>4.0f} %{' *' if i == pos['bot'] else '  '} {m['description']}"
            for i, (w, m) in enumerate(zip(pos["won"], moves))]
    return (render_board(view) + f"\n\n[{pos['split']}, {pos['kind']}] games won after each move, of "
            f"{pos['draws']} (* the scripted bot's move)\n" + "\n".join(rows))


def path_of(name: str, split: str) -> Path:
    """The file of a run: a player's spec (llm:...) or the name of a baseline."""
    return OUT / f"{condition_part(name) if name.startswith('llm') else name}_{split}.jsonl"


BASELINES = {"scripted": ScriptedBot(), "first": FixedPolicy("first"), "stop": FixedPolicy("pass")}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Decisions valued by simulated games (agent v3).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bd = sub.add_parser("build", help="choose the positions and value their moves (no model)")
    bd.add_argument("--workers", type=int, default=5)
    bd.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS, help="build these kinds only again")
    ex = sub.add_parser("examples", help="choose the solved examples of agent v3 (option examples)")
    ex.add_argument("--workers", type=int, default=5)
    sub.add_parser("stats", help="what the positions are made of")
    sub.add_parser("show", help="one position and the value of its moves").add_argument("id")
    b = sub.add_parser("baselines", help="the scripted bot, the first legal move, stopping")
    r = sub.add_parser("run", help="put the positions to a version of the agent; restartable")
    r.add_argument("spec")
    r.add_argument("--low-memory", action="store_true", help="3.6 GB instead of 6 (src/agent/llm.py)")
    t = sub.add_parser("table", help="the results of finished runs")
    t.add_argument("specs", nargs="+")
    ch = sub.add_parser("chance", help="a random choice among the moves offered to a version, and its run against it")
    ch.add_argument("spec")
    c = sub.add_parser("compare", help="what the moves of the second run are worth against the first")
    c.add_argument("a")
    c.add_argument("b")
    for p in (b, r, t, c, ch):
        p.add_argument("--split", choices=list(SPLIT_SEEDS), default="dev")
        p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    args = ap.parse_args(argv)

    if args.cmd == "build":
        data = build(workers=args.workers, kinds=args.kinds)
        if set(args.kinds) != set(KINDS):
            data = merge(json.loads(BENCH.read_text(encoding="utf-8")), data)
        BENCH.write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(stats_text(data))
    elif args.cmd == "examples":
        pool = OUT / "example_pool.json"
        if not pool.exists():
            parts = [build({"examples": EXAMPLE_SEEDS}, {"examples": n}, workers=args.workers, kinds=(kind,))
                     for kind, n in (("hidden", 40), ("main", 100))]
            OUT.mkdir(parents=True, exist_ok=True)
            pool.write_text(json.dumps({"meta": parts[1]["meta"], "positions": [p for part in parts for p in part["positions"]]}),
                            encoding="utf-8")
        data = json.loads(pool.read_text(encoding="utf-8"))
        chosen = choose_examples(data["positions"])
        GAME_EXAMPLES.write_text(json.dumps({"meta": data["meta"], "examples": chosen}, indent=1), encoding="utf-8")
        for e in chosen:
            print(f"{e['id']} ({e['what']}): {e['won']} games won of {e['draws']}, by move; "
                  f"best: {e['moves'][e['good']]['description']}")
    elif args.cmd == "stats":
        print(stats_text(json.loads(BENCH.read_text(encoding="utf-8"))))
    elif args.cmd == "show":
        print(show(args.id))
    elif args.cmd in ("compare", "table"):
        runs = {x: [r for r in read(path_of(x, args.split)) if r["kind"] in args.kinds]
                for x in (args.specs if args.cmd == "table" else (args.a, args.b))}
        if args.cmd == "compare":
            print(compare_text(args.a, args.b, compare(runs[args.a], runs[args.b])))
            return
        for x, rows in runs.items():
            print(x)
            print(table(rows))
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        positions = [p for p in load(args.split) if p["kind"] in args.kinds]
        if args.cmd == "baselines":
            for name, policy in BASELINES.items():
                print(name)
                print(table(run_policy(policy, positions, log=lambda *a: None)))
            return
        if args.cmd == "chance":
            control, ids = chance(args.spec, positions), {p["id"] for p in positions}
            run = [r for r in read(path_of(args.spec, args.split)) if r["id"] in ids]
            if len(run) == len(control):
                print(compare_text("a random choice among its moves", args.spec, compare(control, run)))
            else:
                print({k: round(statistics.mean(r["value"] for r in rs), 4)
                       for k, rs in {"all": control, **by_kind(control)}.items()})
            return
        from .llm import LocalLLM
        agent = make_agent(args.spec, llm=LocalLLM(FINAL_MODEL, low_memory=args.low_memory))
        rows = run_policy(agent, positions, path_of(args.spec, args.split))
        print(table([r for r in rows if r["kind"] in args.kinds]))


if __name__ == "__main__":
    main()
