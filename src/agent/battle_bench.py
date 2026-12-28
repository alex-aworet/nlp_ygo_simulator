"""Battle positions from real games, labelled by the engine: the benchmark of agent v2.

    python -m src.agent.battle_bench build                  # writes data/agent_bench/battle_positions.json
    python -m src.agent.battle_bench stats                  # what the positions are made of
    python -m src.agent.battle_bench show 1004-57           # one position, as the agent reads it
    python -m src.agent.battle_bench baselines --split dev  # first move, pass, scripted bot
    python -m src.agent.battle_bench run --split dev        # the agent of the first benchmark (v1)
    python -m src.agent.battle_bench run --split dev --outcomes            # agent v2
    python -m src.agent.battle_bench run --split dev --outcomes --verdict  # results start with a verdict
    python -m src.agent.battle_bench run --split dev --outcomes --mask     # losing attacks not offered
    python -m src.agent.battle_bench compare <run a> <run b>               # paired, McNemar

Why new positions. The first benchmark (benchmark.py, docs/agent.md 5-6) has 24 test positions
built by hand, and its errors were read to design v2: measuring v2 on them would reward a change
made for them. These positions are new, many more, and nobody chose them one by one.

Positions. Games between the team's scripted and random bots (src/engine/bots.py), on seeds of
their own (SPLIT_SEEDS), Yugi in seat 0 and Kaiba in seat 1, the scripted bot in seat 0 on even
seeds and in seat 1 on odd ones, the first player changing every 2 seeds. A position is the first
decision of a Battle Phase where
- the player to decide can attack (at least one attack or direct attack is legal);
- every monster of the opponent is face-up, so the result of every attack follows from what the
  player sees (a face-down monster hides its DEF);
- no Waboku is active (it changes the results of the battles until the end of the turn).
Dev and test come from different games, so no game gives positions to both.
A position is stored as (seed, decision number) and rebuilt by replaying its game: the bots and
the engine are deterministic. A fingerprint of its moves checks that the replay gives the same
position (it would not if the engine or the bots changed).

Labels, by the engine. For every legal move, the engine plays the rest of the Battle Phase in
every possible way (each remaining attack, in any order, or stop), the opponent never answering:
its Set cards are hidden from the player, so a move is judged by what the player can see, as in
the first benchmark. A final outcome counts the duel won or lost, the ATK destroyed on each side
and the LP lost by each player. One outcome is better than another if it is as good on every count
and better on one; a won duel is better than anything else, and between two won duels only what
the win cost the player counts (its ATK destroyed, its LP lost), not the damage beyond the
opponent's last LP; two lost duels are equal. A move is good if one of its
continuations ends in an outcome that no other continuation beats. "Go to Main Phase 2" and "End
your turn" both stop the battle.

Kinds of position (the balance asked for in docs/agent.md 6.4):
- pass:   only the phase moves are good: every attack loses something for nothing;
- attack: every attack is good and passing is not;
- choose: some attacks are good and others not, and passing is not good: the attacker or the
          target must be chosen.
When an attack and passing are both good (two outcomes that cannot be compared, such as both
monsters destroyed), the position has no clear answer and is left out, as in the first benchmark.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import astuple, dataclass
from functools import lru_cache
from pathlib import Path

from src.engine.bots import RandomBot, ScriptedBot
from src.engine.engine import Engine
from src.engine.moves import MT, Move
from src.engine.state import Phase, Pos

from .agent import PHASE_MOVES
from .benchmark import FixedPolicy, bootstrap_ci, paired_diff_ci, shuffled, summarize

BENCH = Path("data/agent_bench/battle_positions.json")
OUT = Path("results/battle_bench")
SPLIT_SEEDS = {"dev": range(1000, 1200), "test": range(2000, 2400)}
PER_KIND = {"dev": 20, "test": 40}       # positions of each kind kept in each split
KINDS = ("pass", "attack", "choose")
NODE_BUDGET = 5000                       # engine steps to label one position; bigger ones are left out
ATTACKS = (MT.ATTACK, MT.DIRECT_ATTACK)


class TooBig(Exception):
    """The position has too many ways to play the battle to search them all."""


# ------------------------------------------------------------------ games and positions
@lru_cache(maxsize=1)
def _decks():
    from src.eval.games import load_decks
    return load_decks()


def game_setup(seed: int) -> tuple[Engine, list]:
    decks = _decks()
    eng = Engine(decks["yugi"], decks["kaiba"], seed=seed, first=(seed // 2) % 2)
    bots = ([ScriptedBot(), RandomBot(seed * 2 + 1)] if seed % 2 == 0
            else [RandomBot(seed * 2), ScriptedBot()])
    return eng, bots


def decisions(seed: int):
    """Yield (k, engine, seat) before decision k of the game, then let the bot of that seat play.
    The engine is the live one: copy its state to keep a position."""
    eng, bots = game_setup(seed)
    k = 0
    while eng.s.winner is None:
        p = eng.decider()
        yield k, eng, p
        eng.step_index(bots[p].choose(eng.view(p), eng.moves_for(p)))
        k += 1
        if k > 5000:                                     # never reached by real games
            raise RuntimeError(f"game {seed} did not end")


def replay(seed: int, k: int) -> tuple[Engine, int]:
    """The engine at decision k of the game of `seed`, and the seat that decides."""
    for j, eng, p in decisions(seed):
        if j == k:
            return eng, p
    raise ValueError(f"game {seed} has no decision {k}")


def eligible(eng: Engine, seat: int) -> bool:
    s = eng.s
    if s.winner is not None or s.phase != Phase.BATTLE or s.window is not None or s.active != seat:
        return False
    if not any(m.type in ATTACKS for m in eng.legal_moves()):
        return False
    if any(m.pos == Pos.SET for m in s.players[1 - seat].field_monsters()):
        return False                                     # a hidden DEF: the result is unknown
    return not any(p.no_battle_damage or p.no_battle_destroy for p in s.players)   # Waboku


def fingerprint(moves: list[dict]) -> str:
    return hashlib.sha1("\n".join(m["description"] for m in moves).encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ labels
@dataclass(frozen=True, order=True)
class Outcome:
    result: int          # 1 the duel is won, -1 it is lost, 0 it goes on
    opp_atk: int         # ATK of the opponent's monsters destroyed
    own_atk: int         # ATK of the player's monsters destroyed
    dealt: int           # LP the opponent lost
    taken: int           # LP the player lost


def better(x: Outcome, y: Outcome) -> bool:
    """x is as good as y on every count and better on one; a won duel beats anything else."""
    if x.result != y.result:
        return x.result > y.result
    return (x != y and x.opp_atk >= y.opp_atk and x.own_atk <= y.own_atk
            and x.dealt >= y.dealt and x.taken <= y.taken)


class Search:
    """Every way to play the rest of a Battle Phase, with the real engine."""

    def __init__(self, eng: Engine, seat: int, budget: int = NODE_BUDGET):
        s = eng.s
        self.seat, self.budget, self.nodes = seat, budget, 0
        self.lp = (s.players[seat].lp, s.players[1 - seat].lp)
        self.atk = {m.uid: m.atk for p in s.players for m in p.field_monsters()}
        self.own = {m.uid for m in s.players[seat].field_monsters()}
        self.opp = {m.uid for m in s.players[1 - seat].field_monsters()}

    def outcome(self, e: Engine) -> Outcome:
        s = e.s
        on_field = {m.uid for p in s.players for m in p.field_monsters()}
        own_atk = sum(self.atk[u] for u in self.own - on_field)
        taken = self.lp[0] - s.players[self.seat].lp
        if s.winner == self.seat:             # won: only what it cost counts, not the margin
            return Outcome(1, 0, own_atk, 0, taken)
        if s.winner is not None:              # lost: nothing else counts
            return Outcome(-1, 0, 0, 0, 0)
        return Outcome(0, sum(self.atk[u] for u in self.opp - on_field), own_atk,
                       self.lp[1] - s.players[1 - self.seat].lp, taken)

    def after(self, e: Engine, move: Move) -> Engine:
        """A copy of the game where `move` is played and the opponent answers nothing."""
        self.nodes += 1
        if self.nodes > self.budget:
            raise TooBig
        e2 = Engine.from_state(copy.deepcopy(e.s), e.effects)
        e2.step(move)
        while e2.s.winner is None and e2.s.window is not None:
            e2.step(Move(MT.PASS))
        return e2

    def reachable(self, e: Engine) -> set[Outcome]:
        """The final outcomes from here: stop now, or make one more attack and go on."""
        out = {self.outcome(e)}
        s = e.s
        if s.winner is None and s.phase == Phase.BATTLE and s.window is None and e.decider() == self.seat:
            for m in e.legal_moves():
                if m.type in ATTACKS:
                    out |= self.reachable(self.after(e, m))
        return out


def label(eng: Engine, seat: int, budget: int = NODE_BUDGET) -> dict:
    """Good moves (indices in the engine's order), kind of position and best outcomes."""
    search = Search(eng, seat, budget)
    moves = eng.legal_moves()
    reach = [search.reachable(search.after(eng, m)) if m.type in ATTACKS else {search.outcome(eng)}
             for m in moves]
    every = set().union(*reach)
    front = {o for o in every if not any(better(x, o) for x in every)}
    good = [i for i, r in enumerate(reach) if r & front]
    attacks = [i for i, m in enumerate(moves) if m.type in ATTACKS]
    good_attacks = [i for i in good if i in attacks]
    stop_good = len(good_attacks) < len(good)
    if stop_good:
        kind = None if good_attacks else "pass"           # None: no clear answer, left out
    else:
        kind = "attack" if len(good_attacks) == len(attacks) else "choose"
    return {"good": good, "kind": kind, "front": [list(astuple(o)) for o in sorted(front)],
            "nodes": search.nodes}


def candidates(seed: int, stats: Counter | None = None) -> list[dict]:
    """The labelled positions of one game: the first eligible decision of each Battle Phase."""
    out, turns = [], set()
    for k, eng, p in decisions(seed):
        if eng.s.turn in turns or not eligible(eng, p):
            continue
        turns.add(eng.s.turn)
        try:
            lab = label(eng, p)
        except TooBig:
            if stats is not None:
                stats["too_big"] += 1
            continue
        if stats is not None:
            stats[lab["kind"] or "no_clear_answer"] += 1
        if lab["kind"] is None:
            continue
        moves = eng.moves_for(p)
        out.append({"id": f"{seed}-{k}", "seed": seed, "k": k, "seat": p, "turn": eng.s.turn,
                    "kind": lab["kind"], "n_moves": len(moves), "good": lab["good"],
                    "moves": [m["description"] for m in moves], "front": lab["front"],
                    "fingerprint": fingerprint(moves)})
    return out


def build(seeds=SPLIT_SEEDS, per_kind=PER_KIND, sample_seed: int = 0) -> dict:
    """Label every candidate of every game, then draw per_kind positions of each kind per split,
    at most one per game and kind, with a fixed seed."""
    positions, meta = [], {"seeds": {s: [r.start, r.stop - 1] for s, r in seeds.items()},
                           "per_kind": per_kind, "sample_seed": sample_seed, "candidates": {}}
    for split, rng_seeds in seeds.items():
        stats, pool = Counter(), {k: [] for k in KINDS}
        for seed in rng_seeds:
            for c in candidates(seed, stats):
                pool[c["kind"]].append(c)
        meta["candidates"][split] = dict(stats)
        rng = random.Random(sample_seed)
        for kind in KINDS:
            items = pool[kind][:]
            rng.shuffle(items)
            taken, games = [], set()
            for it in items:
                if it["seed"] in games:
                    continue
                games.add(it["seed"])
                taken.append({**it, "split": split})
                if len(taken) == per_kind[split]:
                    break
            assert len(taken) == per_kind[split], f"{split}: only {len(taken)} '{kind}' positions"
            positions += sorted(taken, key=lambda x: (x["seed"], x["k"]))
    return {"meta": meta, "positions": positions}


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


# ------------------------------------------------------------------ runs
def run_policy(agent, positions: list[dict], shuffle_seed: int | None = None) -> list[dict]:
    rows = []
    for j, pos in enumerate(positions):
        _eng, view, moves = rebuild(pos)
        if shuffle_seed is not None:
            moves = shuffled(moves, shuffle_seed * 1000 + j)
        good_engine = set(pos["good"])
        good = {m["index"] for m in moves if m.get("engine_index", m["index"]) in good_engine}
        if hasattr(agent, "game_id"):
            agent.game_id = pos["id"]
        t0 = time.perf_counter()
        ans = agent.choose(view, moves)
        records = getattr(agent, "records", None)
        rec = records[-1] if records else {}
        probs = rec.get("all_probs")
        ok = 0 <= ans < len(moves)
        rows.append({
            "id": pos["id"], "split": pos["split"], "category": pos["kind"],
            "n_moves": len(moves), "n_good": len(good), "answer": ans, "correct": ans in good,
            "chosen_type": moves[ans]["type"] if ok else "invalid",
            "chosen": moves[ans]["description"] if ok else None,
            "good_is_active": all(moves[i]["type"] not in PHASE_MOVES for i in good),
            "p_good": round(sum(probs[i] for i in good), 4) if probs else None,
            "mode": rec.get("mode", "policy"), "masked": rec.get("masked", []),
            "prompt_tokens": rec.get("prompt_tokens"),
            "latency_s": round(time.perf_counter() - t0, 3)})
        print(f"{pos['id']:>9} {pos['kind']:<6} {'OK ' if rows[-1]['correct'] else 'BAD'} "
              f"{rows[-1]['chosen_type']:<13} p_good={rows[-1]['p_good']} {rows[-1]['latency_s']} s",
              flush=True)
    return rows


def first_shown(r: dict) -> int:
    """Index of the first move shown to the model (the moves removed by the mask are not shown)."""
    return min(set(range(r["n_moves"])) - set(r.get("masked") or []))


def summary_of(rows: list[dict]) -> dict:
    """The metrics of benchmark.summarize, plus the error v2 is made for (attacking on a position
    where no attack is good) and a measure of position bias: the share of the model's answers
    that are the first move it was shown. Rows without a mode come from runs of the agent made
    before the mode was recorded, where the model made every decision."""
    out = summarize(rows)
    passes = [r for r in rows if r["category"] == "pass"]
    out["attacks_when_pass_is_right"] = round(
        sum(r["chosen_type"] in ("attack", "direct_attack") for r in passes) / max(len(passes), 1), 3)
    if all(r.get("mode", "llm") in ("llm", "fast", "pruned") for r in rows):   # an agent
        model = [r for r in rows if r.get("mode", "llm") == "llm"]
        out["decided_by_the_model"] = len(model)
        out["positions_with_masked_moves"] = sum(bool(r.get("masked")) for r in rows)
        out["first_shown_move_chosen"] = round(
            sum(r["answer"] == first_shown(r) for r in model) / max(len(model), 1), 3)
    return out


def save(run: str, config: dict, rows: list[dict]) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"run": run, "config": config, **summary_of(rows)}
    with open(OUT / f"{run}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (OUT / f"{run}.summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=1))
    return summary


def load_rows(run: str) -> list[dict]:
    return [json.loads(l) for l in (OUT / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test: P(a split as uneven as b / c) among b + c changed outcomes."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(run_a: str, run_b: str) -> str:
    """Run b against run a on the same positions: accuracy, paired difference, McNemar, by kind."""
    a = {r["id"]: r for r in load_rows(run_a)}
    b = {r["id"]: r for r in load_rows(run_b)}
    assert sorted(a) == sorted(b), "the two runs are not on the same positions"
    ids = sorted(a)
    xa, xb = [float(a[i]["correct"]) for i in ids], [float(b[i]["correct"]) for i in ids]
    d, (lo, hi) = paired_diff_ci(xa, xb)
    only_b = sum(1 for i in ids if b[i]["correct"] and not a[i]["correct"])
    only_a = sum(1 for i in ids if a[i]["correct"] and not b[i]["correct"])
    lines = [f"{run_b} against {run_a}, {len(ids)} positions",
             f"- accuracy {sum(xa) / len(ids):.3f} -> {sum(xb) / len(ids):.3f}, "
             f"difference {d:+.3f} [95 % CI {lo:+.3f}, {hi:+.3f}] (paired bootstrap)",
             f"- right only with {run_b}: {only_b}; right only with {run_a}: {only_a}; "
             f"exact McNemar p = {mcnemar_exact(only_b, only_a):.4g}"]
    acc = {}
    for kind in KINDS:
        k_ids = [i for i in ids if a[i]["category"] == kind]
        if k_ids:
            ka = sum(a[i]["correct"] for i in k_ids)
            kb = sum(b[i]["correct"] for i in k_ids)
            acc[kind] = (ka / len(k_ids), kb / len(k_ids))
            lines.append(f"- {kind}: {ka}/{len(k_ids)} -> {kb}/{len(k_ids)}")
    freq = natural_frequencies(a[ids[0]].get("split"))
    if freq and set(acc) == set(KINDS):
        ra, rb = (sum(freq[k] * acc[k][j] for k in KINDS) for j in (0, 1))
        shares = ", ".join(f"{k} {freq[k]:.0%}" for k in KINDS)
        lines.append(f"- reweighted to the kinds' share of the candidates ({shares}): "
                     f"{ra:.3f} -> {rb:.3f}")
    return "\n".join(lines)


def natural_frequencies(split: str | None) -> dict | None:
    """Share of each kind among the labelled candidates of a split (before the balanced draw)."""
    if split is None or not BENCH.exists():
        return None
    counts = json.loads(BENCH.read_text(encoding="utf-8"))["meta"]["candidates"].get(split)
    if not counts:
        return None
    total = sum(counts.get(k, 0) for k in KINDS)
    return {k: counts.get(k, 0) / total for k in KINDS}


def stats_text(data: dict) -> str:
    ps = data["positions"]
    lines = [f"candidates per split (first eligible decision of each Battle Phase): "
             f"{json.dumps(data['meta']['candidates'])}"]
    for split in ("dev", "test"):
        sp = [p for p in ps if p["split"] == split]
        for kind in KINDS:
            kp = [p for p in sp if p["kind"] == kind]
            if not kp:
                continue
            moves = sorted(p["n_moves"] for p in kp)
            rnd = sum(len(p["good"]) / p["n_moves"] for p in kp) / len(kp)
            first = sum(0 in p["good"] for p in kp) / len(kp)
            seats = Counter(p["seat"] for p in kp)
            lines.append(f"{split} {kind:<6} n={len(kp)} moves median {moves[len(moves) // 2]} "
                         f"(max {moves[-1]}), random choice {rnd:.2f}, first move good {first:.2f}, "
                         f"Yugi/Kaiba {seats[0]}/{seats[1]}, turn median "
                         f"{sorted(p['turn'] for p in kp)[len(kp) // 2]}")
    return "\n".join(lines)


def show(pid: str, outcomes: bool, verdict: bool = False) -> str:
    from .render import render_turn
    pos = next(p for p in load() if p["id"] == pid)
    _eng, view, moves = rebuild(pos)
    good = ", ".join(str(i) for i in pos["good"])
    return (render_turn(view, moves, outcomes=outcomes, verdict=verdict)
            + f"\n\n[{pos['split']}, {pos['kind']}] good: {good}; best outcomes "
              f"(result, ATK destroyed opp/own, LP lost opp/own): {pos['front']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Battle benchmark of agent v2 (positions from bot games).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="generate and label the positions (no model)")
    sub.add_parser("stats", help="what the positions are made of")
    sh = sub.add_parser("show", help="one position as the agent reads it")
    sh.add_argument("id")
    sh.add_argument("--outcomes", action="store_true")
    sh.add_argument("--verdict", action="store_true")
    for name in ("baselines", "run"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=["dev", "test"], default="dev")
        p.add_argument("--shuffle", type=int, default=None, metavar="SEED")
        if name == "run":
            p.add_argument("--model", default=None)
            p.add_argument("--outcomes", action="store_true", help="agent v2: attack results in the moves")
            p.add_argument("--verdict", action="store_true", help="each result starts with its verdict")
            p.add_argument("--mask", action="store_true", help="attacks that can only lose are not offered")
            p.add_argument("--spec", help="any version of the agent by its spec (players.py), e.g. agent v3")
            p.add_argument("--low-memory", action="store_true", help="3.6 GB instead of 6 (src/agent/llm.py)")
            p.add_argument("--tag", default="")
    cp = sub.add_parser("compare")
    cp.add_argument("run_a")
    cp.add_argument("run_b")
    a = ap.parse_args(argv)

    if a.cmd == "build":
        data = build()
        BENCH.write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(stats_text(data))
    elif a.cmd == "stats":
        print(stats_text(json.loads(BENCH.read_text(encoding="utf-8"))))
    elif a.cmd == "show":
        print(show(a.id, a.outcomes or a.verdict, a.verdict))
    elif a.cmd == "compare":
        print(compare(a.run_a, a.run_b))
    else:
        positions = load(a.split)
        shuf = f"_shuf{a.shuffle}" if a.shuffle is not None else ""
        if a.cmd == "baselines":
            for name, policy in (("first", FixedPolicy("first")), ("pass", FixedPolicy("pass")),
                                 ("scripted", ScriptedBot())):
                save(f"baseline-{name}{shuf}_{a.split}", {"policy": name},
                     run_policy(policy, positions, a.shuffle))
            return
        from .agent import AgentConfig, LLMAgent
        from .llm import LocalLLM
        from .players import FINAL_MODEL, condition_part, make_agent
        model = a.model or FINAL_MODEL
        if a.spec:
            agent = make_agent(a.spec, llm=LocalLLM(model, low_memory=a.low_memory))
            run = f"{condition_part(a.spec, model)}{shuf}{a.tag}_{a.split}"
            save(run, agent.describe(), run_policy(agent, positions, a.shuffle))
            return
        if a.verdict and not a.outcomes:
            ap.error("--verdict is a wording of the results: it needs --outcomes")
        agent = LLMAgent(LocalLLM(model, low_memory=a.low_memory),
                         AgentConfig(outcomes=a.outcomes, verdict=a.verdict, mask=a.mask))
        variant = ("_outcomes" if a.outcomes else "") + ("_verdict" if a.verdict else "") \
            + ("_mask" if a.mask else "")
        run = f"{model.split('/')[-1]}_fs{variant}{shuf}{a.tag}_{a.split}"
        save(run, agent.describe(), run_policy(agent, positions, a.shuffle))


if __name__ == "__main__":
    main()
