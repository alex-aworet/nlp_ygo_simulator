"""A whole turn played by the agent, valued by simulated games: what value_bench.py does not see.

    python -m src.agent.turn_bench build                                      # writes data/agent_bench/turn_positions.json
    python -m src.agent.turn_bench run llm:outcomes,verdict,mask --low-memory  # agent v2; restartable
    python -m src.agent.turn_bench table llm:outcomes,verdict,mask            # with the references
    python -m src.agent.turn_bench compare llm:outcomes,verdict,mask llm:...  # paired
    python -m src.agent.turn_bench show 4012-0 llm:outcomes,verdict,mask      # the moves of one turn

value_bench.py values one move, and the scripted bot makes the next ones, those of the same turn included.
A player that goes to the next phase with a monster in the hand loses almost nothing there: the bot plays
the monster a moment later. In a game nobody does it for the player. Here the player makes every decision
of its turn, and what is valued is the position it leaves:

1. *Positions.* The first decision of a turn, in games between the scripted bot and the random one, on the
   seeds of value_bench.py; one per game at most, drawn at random, with a monster to play or to turn, or a
   spell to activate. Games already decided are left out, as in value_bench.py.
2. *The turn.* The player decides until its turn ends. The scripted bot answers for the opponent (its
   traps). The cards are those of the game, hidden ones included, and the same for every player.
3. *Its value.* From the position at the end of the turn, the share of 200 simulated games that the player
   wins (move_values.py): the cards it cannot see are drawn again, the scripted bot plays both sides.

Two references: the scripted bot's own turn, and a turn where nothing is played. "Left in hand" counts the
turns that end with a monster that could still be played.
"""
import argparse
import json
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.engine.bots import ScriptedBot
from src.engine.engine import Engine
from src.engine.state import Phase

from .battle_bench import decisions, fingerprint, mcnemar_exact, replay
from .benchmark import FixedPolicy, bootstrap_ci, paired_diff_ci
from .move_values import play_out, redraw
from .players import FINAL_MODEL, condition_part, make_agent
from .value_bench import AT_STAKE, SPLIT_SEEDS, is_open, read

BENCH = Path("data/agent_bench/turn_positions.json")
OUT = Path("results/turn_bench")
PER_SPLIT = {"dev": 60, "test": 60}
DRAWS = 200                                                     # simulated games per turn
PLAYS = {"normal_summon", "tribute_summon", "set_monster"}      # they use the Normal Summon of the turn
STOPS = {"next_phase", "end_turn"}


# --------------------------------------------------------------------------- positions
def turn_starts(seed: int) -> list[int]:
    """Numbers of the decisions that open a turn where something is at stake."""
    out, last = [], 0
    for k, eng, seat in decisions(seed):
        if eng.s.turn != last and eng.s.phase == Phase.MAIN1 and eng.s.window is None:
            last = eng.s.turn
            if {m["type"] for m in eng.moves_for(seat)} & AT_STAKE:
                out.append(k)
    return out


def play_turn(player, eng: Engine, seat: int) -> list[dict]:
    """The player decides until the end of its turn, the scripted bot answers for the opponent. The engine
    is played on. Returns the player's moves: {"phase", "type", "move", "could_play"}."""
    turn, bot, played = eng.s.turn, ScriptedBot(), []
    while eng.s.winner is None and eng.s.turn == turn:
        p = eng.decider()
        view, moves = eng.view(p), eng.moves_for(p)
        i = (player if p == seat else bot).choose(view, moves)
        if p == seat:
            played.append({"phase": view["phase"], "type": moves[i]["type"], "move": moves[i]["description"],
                           "could_play": bool({m["type"] for m in moves} & PLAYS)})
        eng.step_index(i)
    return played


def left_in_hand(played: list[dict]) -> bool:
    """True if the last Main Phase decision was to stop while a monster of the hand could be played."""
    mains = [m for m in played if m["phase"] in ("main1", "main2")]
    return bool(mains) and mains[-1]["type"] in STOPS and mains[-1]["could_play"]


def value(eng: Engine, seat: int, draws: int = DRAWS, seed: int = 0) -> float:
    """Share of the games that `seat` wins from here, when the scripted bot plays both sides."""
    if eng.s.winner is not None:
        return float(eng.s.winner == seat)
    return sum(play_out(redraw(eng.s, seat, random.Random(seed * 1_000_003 + j)), eng.effects) == seat
               for j in range(draws)) / draws


def turn_value(player, pos: dict, draws: int = DRAWS) -> tuple[float, list[dict]]:
    """The value of the turn that `player` plays from a stored position, and its moves."""
    eng, seat = rebuild(pos)
    played = play_turn(player, eng, seat)
    return value(eng, seat, draws), played


def position(job: tuple) -> dict | None:
    """One turn with the value of its references, or None if the game is already decided."""
    split, seed, k, draws = job
    eng, seat = replay(seed, k)
    if not is_open(eng, seat):
        return None
    pos = {"id": f"{seed}-{k}", "split": split, "seed": seed, "k": k, "seat": seat, "turn": eng.s.turn,
           "offered": len(eng.legal_moves()), "draws": draws, "fingerprint": fingerprint(eng.moves_for(seat))}
    return {**pos, "bot": turn_value(ScriptedBot(), pos, draws)[0],
            "nothing": turn_value(FixedPolicy("pass"), pos, draws)[0]}


def build(seeds=SPLIT_SEEDS, per_split=PER_SPLIT, draws: int = DRAWS, workers: int = 5, log=print) -> dict:
    """The positions: per_split turns in each split, from games taken in a random order."""
    out = []
    meta = {"seeds": {s: [r.start, r.stop - 1] for s, r in seeds.items()}, "draws": draws, "decided": {}}
    with ProcessPoolExecutor(workers) as pool:
        for split, games in seeds.items():
            rng, found = random.Random(f"turns {split}"), dict(zip(games, pool.map(turn_starts, games)))
            order = [g for g in games if found[g]]
            rng.shuffle(order)
            jobs, kept, closed = [(split, g, rng.choice(found[g]), draws) for g in order], [], 0
            while len(kept) < per_split[split] and jobs:
                n = max(workers, per_split[split] - len(kept))
                for p in pool.map(position, jobs[:n]):
                    if len(kept) < per_split[split]:
                        closed += p is None
                        kept += [p] if p else []
                jobs = jobs[n:]
            assert len(kept) == per_split[split], f"{split}: only {len(kept)} turns"
            meta["decided"][split] = closed
            out += sorted(kept, key=lambda p: (p["seed"], p["k"]))
            log(f"{split}: {len(kept)} turns, {closed} games already decided left out")
    return {"meta": meta, "positions": out}


def load(split: str) -> list[dict]:
    return [p for p in json.loads(BENCH.read_text(encoding="utf-8"))["positions"] if p["split"] == split]


def rebuild(pos: dict) -> tuple[Engine, int]:
    """Engine and seat of a stored position, checked against its fingerprint."""
    eng, seat = replay(pos["seed"], pos["k"])
    if seat != pos["seat"] or fingerprint(eng.moves_for(seat)) != pos["fingerprint"]:
        raise RuntimeError(f"{pos['id']}: the replay gives another position (engine or bots changed)")
    return eng, seat


# --------------------------------------------------------------------------- runs
def path_of(spec: str, split: str) -> Path:
    return OUT / f"{condition_part(spec)}_{split}.jsonl"


def run(player, positions: list[dict], out: Path | None = None, log=print) -> list[dict]:
    """The player's turn from every position, one line each; a stopped run goes on where it stopped."""
    rows = read(out) if out else []
    done = {r["id"] for r in rows}
    f = out.open("a", encoding="utf-8") if out else None
    for pos in positions:
        if pos["id"] in done:
            continue
        before = len(getattr(player, "records", []))
        eng, seat = rebuild(pos)
        t0 = time.perf_counter()
        played = play_turn(player, eng, seat)
        seconds = time.perf_counter() - t0
        asked = [r for r in getattr(player, "records", [])[before:] if r["mode"] == "llm"]
        rows.append({"id": pos["id"], "split": pos["split"], "turn": pos["turn"],
                     "value": value(eng, seat, pos["draws"]), "bot": pos["bot"], "nothing": pos["nothing"],
                     "left_in_hand": left_in_hand(played), "decisions": len(played), "asked": len(asked),
                     "seconds": round(seconds, 1), "moves": played})
        if f:
            f.write(json.dumps(rows[-1]) + "\n")
            f.flush()
        r = rows[-1]
        log(f"{r['id']:>9} turn {r['turn']:>2}  {r['value']:.2f} (bot {r['bot']:.2f}, nothing {r['nothing']:.2f}) "
            f"{'left in hand ' if r['left_in_hand'] else ''}{r['asked']} questions, {r['seconds']} s")
    if f:
        f.close()
    return rows


def table(runs: dict[str, list[dict]]) -> str:
    """Games won out of 100 after the turn of each player, the references first."""
    lines = ["turns  value   minus the bot, in points   left in hand  asked  s / turn"]
    first = next(iter(runs.values()))
    refs = {"the scripted bot's turn": [{**r, "value": r["bot"]} for r in first],
            "nothing played": [{**r, "value": r["nothing"]} for r in first]}
    for name, rs in {**refs, **runs}.items():
        mean = lambda key: statistics.mean(r[key] for r in rs)
        lo, hi = bootstrap_ci([r["value"] - r["bot"] for r in rs])
        more = "" if name in refs else (f"      {sum(r['left_in_hand'] for r in rs):>3} of {len(rs)}"
                                        f"    {mean('asked'):.1f}    {mean('seconds'):.0f}")
        lines.append(f"{len(rs):>5}  {100 * mean('value'):.1f}   {100 * (mean('value') - mean('bot')):+5.1f} "
                     f"[{100 * lo:+5.1f}, {100 * hi:+5.1f}]{more}   {name}")
    return "\n".join(lines)


def compare(a: list[dict], b: list[dict]) -> dict:
    """The turns of b against those of a, position by position (paired bootstrap, exact sign test)."""
    a, b = ({r["id"]: r["value"] for r in rows} for rows in (a, b))
    if sorted(a) != sorted(b):
        raise ValueError("the two runs are not on the same turns")
    va, vb = [a[i] for i in sorted(a)], [b[i] for i in sorted(a)]
    diff, (lo, hi) = paired_diff_ci(va, vb)
    more, less = (sum(s * (y - x) > 0 for x, y in zip(va, vb)) for s in (1, -1))
    return {"n": len(va), "a": statistics.mean(va), "b": statistics.mean(vb), "diff": (diff, lo, hi),
            "more": more, "less": less, "p": mcnemar_exact(more, less)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Whole turns valued by simulated games (agent v3).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="choose the turns and value the references (no model)").add_argument(
        "--workers", type=int, default=5)
    r = sub.add_parser("run", help="a version of the agent plays every turn; restartable")
    r.add_argument("spec")
    r.add_argument("--low-memory", action="store_true", help="3.6 GB instead of 6 (src/agent/llm.py)")
    t = sub.add_parser("table", help="the results of finished runs")
    t.add_argument("specs", nargs="+")
    c = sub.add_parser("compare", help="the turns of the second run against those of the first")
    s = sub.add_parser("show", help="the moves of one turn")
    s.add_argument("id")
    for p in (c, s):
        p.add_argument("a")
    c.add_argument("b")
    for p in (r, t, c, s):
        p.add_argument("--split", choices=list(SPLIT_SEEDS), default="dev")
    args = ap.parse_args(argv)

    if args.cmd == "build":
        data = build(workers=args.workers)
        BENCH.write_text(json.dumps(data, indent=1), encoding="utf-8")
        for split in SPLIT_SEEDS:
            ps = [p for p in data["positions"] if p["split"] == split]
            mean = lambda key: 100 * statistics.mean(p[key] for p in ps)
            print(f"{split}: {len(ps)} turns; games won after the scripted bot's turn {mean('bot'):.1f} %, "
                  f"after a turn where nothing is played {mean('nothing'):.1f} %")
    elif args.cmd == "table":
        print(table({x: read(path_of(x, args.split)) for x in args.specs}))
    elif args.cmd == "compare":
        res = compare(*(read(path_of(x, args.split)) for x in (args.a, args.b)))
        d, lo, hi = (100 * x for x in res["diff"])
        print(f"{args.b} against {args.a}, {res['n']} turns: {res['a']:.3f} -> {res['b']:.3f}, {d:+.1f} points "
              f"[{lo:+.1f}, {hi:+.1f}]; worth more in {res['more']}, less in {res['less']} (p = {res['p']:.2g})")
    elif args.cmd == "show":
        row = next(r for r in read(path_of(args.a, args.split)) if r["id"] == args.id)
        print(f"turn {row['turn']}: {row['value']:.2f} (bot {row['bot']:.2f}, nothing {row['nothing']:.2f})")
        print("\n".join(f"  {m['phase']:<7} {m['move']}" for m in row["moves"]))
    else:
        from .llm import LocalLLM
        OUT.mkdir(parents=True, exist_ok=True)
        agent = make_agent(args.spec, llm=LocalLLM(FINAL_MODEL, low_memory=args.low_memory))
        print(table({args.spec: run(agent, load(args.split), path_of(args.spec, args.split))}))


if __name__ == "__main__":
    main()
