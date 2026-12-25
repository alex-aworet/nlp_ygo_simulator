"""The habits of the agent: what the model does in its games where the scripted bot does something
else, and how many games each of these habits loses.

    python -m src.agent.habits                               # no model, a few minutes
    python -m src.agent.habits ask llm:mask --low-memory     # about an hour; restartable
    python -m src.agent.habits ask llm:mask --read           # its result again

The direct test (docs/agent.md 9.9) measures how many games each half of the agent's decisions
loses. It does not say which decisions. Its games are played again here without the model
(game_analysis.replay_game), and every decision of the model is set against the scripted bot's in
the same position. The bot then plays other games with one of these habits at a time, as often as
the model shows it: the games it loses that way are what the habit costs. The bot is a reference,
not a label, and its opponent is the bot too: against another player, a habit may cost more or less.

ask: the model's decisions whose best attack is on a face-down monster, put again to another
version of the agent. `llm:mask` is offered the same moves as v2, but the results of the attacks are
written nowhere (moves, examples, system prompt), so a different answer comes from these words. The
result is split by the number of moves offered: with more than ten, the labels have two digits.

Written after the results of the test were read: it explains them, it does not test anything.
"""
import argparse
import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.engine.bots import ScriptedBot
from src.engine.cards import Kind
from src.eval import games, winrate

from .benchmark import paired_diff_ci
from .game_analysis import (ATTACKS, HALVES_DIR, OPPONENTS, ReplayError, best_attack, halves,
                            replay_game)
from .players import FINAL_MODEL, condition_part, make_agent

# habit: (types of the bot's move it replaces, what the model plays instead: types of moves,
# ANOTHER card with the same type of move, or any OTHER type of move)
STOPS, ANOTHER, OTHER = ("next_phase", "end_turn"), "another", "other"
FREE = ("normal_summon", "set_monster", "next_phase", "end_turn")   # those no "leaves out" covers
BATTLE_HABITS = {
    "stops before a face-down monster": (("attack",), STOPS),
    "activates a trap the bot keeps": (("pass",), ("respond",)),
}
MAIN_HABITS = {
    "Sets a monster the bot summons": (("normal_summon",), ("set_monster",)),
    "summons a monster the bot Sets": (("set_monster",), ("normal_summon",)),
    "takes another monster than the bot": (("normal_summon", "set_monster"), ANOTHER),
    "leaves out a Tribute Summon": (("tribute_summon",), OTHER),
    "leaves out a spell": (("activate",), OTHER),
    "leaves out a trap to Set": (("set_spell_trap",), OTHER),
    "activates a spell the bot keeps": (FREE, ("activate",)),
    "changes a position the bot keeps": (FREE, ("change_position", "flip_summon")),
}
HABITS = {**BATTLE_HABITS, **MAIN_HABITS}
SERIES = ("main", "alone", "battle")          # the series of the direct test where the model plays
BASE_SEED = 3000                              # games used nowhere else (the test: 42 to 101)


# --------------------------------------------------------------------------- the recorded games
def _decisions_of(row: dict) -> list[dict]:
    out = []
    keep = {k: row[k] for k in ("condition", "game", "opponent_deck")}
    r = replay_game(row, each=lambda d: out.append({**keep, **d}))
    if not r["same"]:
        raise ReplayError(f"{row['condition']}, game {row['game']}: the replay ends differently")
    return out


def model_decisions(rows: list[dict], workers: int = 4) -> list[dict]:
    """Every decision of the model in recorded games: what it saw, its answer and the bot's."""
    if workers < 2:
        return [d for row in rows for d in _decisions_of(row)]
    with ProcessPoolExecutor(workers) as pool:
        return [d for ds in pool.map(_decisions_of, rows, chunksize=5) for d in ds]


def options(habit: str, view: dict, moves: list[dict], bot: dict) -> list[dict]:
    """The moves `habit` may play in place of `bot`, the scripted bot's move; none if the habit does
    not apply here."""
    was, instead = HABITS[habit]
    if bot["type"] not in was or (bot["type"] == "attack" and bot["target_value"] is not None):
        return []
    if instead == OTHER:                                    # the bot's choice without this type
        return [moves[ScriptedBot().choose(view, [m for m in moves if m["type"] not in was])]]
    if instead == ANOTHER:
        return [m for m in moves if m["type"] == bot["type"] and m["card"] != bot["card"]
                and not m["tributes"]]
    found = [m for m in moves if m["type"] in instead]
    if instead == STOPS:
        return found[:1]                                    # the next phase, if it is legal
    if instead[0] in ("set_monster", "normal_summon"):
        return [m for m in found if m["card"] == bot["card"]]
    return found


def shows(habit: str, mine: dict, bot: dict) -> bool:
    """True if the model's move `mine` is this habit, where the habit applies."""
    was, instead = HABITS[habit]
    if instead == OTHER:
        return mine["type"] not in was
    if instead == ANOTHER:
        return mine["type"] == bot["type"] and mine["card"] != bot["card"]
    return mine["type"] in instead


def frequencies(decisions: list[dict]) -> dict:
    """{habit: [times the model showed it, times it could have]}."""
    out = {h: [0, 0] for h in HABITS}
    for d in decisions:
        bot, mine = d["moves"][d["bot"]], d["moves"][d["answer"]]
        for h, count in out.items():
            if options(h, d["view"], d["moves"], bot):
                count[0] += shows(h, mine, bot)
                count[1] += 1
    return out


def chances(decisions: list[dict], decks: dict | None = None) -> dict:
    """The decisions whose best attack is on a face-down monster, by what the model did. For each:
    the share of the monsters the opponent's deck can Set without a Tribute (level 4 or less) that
    the strongest attacker would destroy. The agent could know it: it is told which deck it faces."""
    decks, out = decks or games.load_decks(), {"stops": [], "attacks": []}
    for d in decisions:
        if best_attack(d["view"], d["moves"]) == "face-down":
            atk = max(m["atk"] for m in d["moves"]
                      if m["type"] == "attack" and m["target_value"] is None)
            hidden = [c.defense for c in decks[d["opponent_deck"]]
                      if c.kind == Kind.MONSTER and c.level <= 4]
            stops = d["moves"][d["answer"]]["type"] in STOPS
            out["stops" if stops else "attacks"].append(sum(x < atk for x in hidden) / len(hidden))
    return out


# --------------------------------------------------------------------------- what a habit costs
class WithHabits:
    """The scripted bot with habits of the model: {habit: how often it is followed}. The model plays
    one move at a time, so at most one habit is followed at each decision."""
    name = "scripted+habits"

    def __init__(self, rates: dict, seed: int):
        self.bot, self.rates, self.rng = ScriptedBot(), rates, random.Random(seed)

    def choose(self, view, moves):
        index = self.bot.choose(view, moves)
        draw = self.rng.random()
        for habit, rate in self.rates.items():
            found = options(habit, view, moves, moves[index])
            if found:
                if draw < rate:
                    return self.rng.choice(found)["index"]
                draw -= rate
        return index


def _won(job: tuple) -> list[int]:
    rates, numbers = job
    decks = games.load_decks()
    return [int(games.play_one(i, BASE_SEED, lambda seed: WithHabits(rates, seed),
                               OPPONENTS["scripted"], decks, "habits")["agent_won"])
            for i in numbers]


def costs(freq: dict, n: int, workers: int = 5, log=print) -> dict:
    """Games won against the scripted bot by the bot itself, by the bot with each habit, and with
    several: n games, the same for every line."""
    rates = {h: shown / possible for h, (shown, possible) in freq.items() if possible}
    pick = lambda names: {h: rates[h] for h in names if h in rates}
    players = {"none: the scripted bot": {}, **{h: {h: r} for h, r in rates.items()},
               "all those outside the Main Phases": pick(BATTLE_HABITS),
               "all those in the Main Phases": pick(MAIN_HABITS), "all of them": rates}
    blocks = [range(a, min(a + 100, n)) for a in range(0, n, 100)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_won, [(r, b) for r in players.values() for b in blocks]))
        won = [[w for part in parts[i:i + len(blocks)] for w in part]
               for i in range(0, len(parts), len(blocks))]
        diffs = list(pool.map(paired_diff_ci, [won[0]] * len(won), won))
    out = {}
    log(f"{'the bot with a habit of the model':<36}{'how often':>17}{f'won of {n}':>14}"
        "  difference with the bot, in points")
    for i, (name, mine, (diff, (lo, hi))) in enumerate(zip(players, won, diffs)):
        out[name] = {"often": freq.get(name), "won": sum(mine), "diff": (diff, lo, hi)}
        often = "{} of {} ({:.0%})".format(*freq[name], rates[name]) if name in rates else ""
        log(f"{name:<36}{often:>17}{f'{sum(mine)} ({statistics.mean(mine):.0%})':>14}"
            + (f"  {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]" if i else ""))
    return out


# --------------------------------------------------------------------------- another version asked
def ask(decisions: list[dict], spec: str, llm, out: Path, log=print) -> None:
    """Put decisions of the model to another version of the agent, one line each in `out`; the
    ones already there are skipped."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["condition"], r["game"], r["call"]) for r in read(out)}
    agent = make_agent(spec, llm=llm)
    with out.open("a", encoding="utf-8") as f:
        for i, d in enumerate(decisions, start=1):
            key = {k: d[k] for k in ("condition", "game", "call")}
            if tuple(key.values()) in done:
                continue
            answer = agent.choose(d["view"], d["moves"])
            rec = agent.records[-1]
            probs = rec.get("all_probs")
            line = {**key, "recorded": d["moves"][d["answer"]]["type"], "answer": answer,
                    "type": d["moves"][answer]["type"],
                    "offered": rec["n_moves"] - len(rec.get("masked", [])),
                    "p_attack": probs and round(sum(p for p, m in zip(probs, d["moves"])
                                                    if m["type"] in ATTACKS), 4)}
            f.write(json.dumps(line) + "\n")
            f.flush()
            log(f"{i}/{len(decisions)} game {d['game']}: {line['recorded']} -> {line['type']}")


def read(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def ask_report(rows: list[dict], spec: str, log=print) -> dict:
    """{moves offered: [decisions, games, attacks of the agent of the games, attacks of `spec`]}"""
    groups = {"all": rows, "up to 10 moves offered": [r for r in rows if r["offered"] <= 10],
              "more than 10 moves offered": [r for r in rows if r["offered"] > 10]}
    out = {name: [len(rs), len({(r["condition"], r["game"]) for r in rs}),
                  *(sum(r[k] in ATTACKS for r in rs) for k in ("recorded", "type"))]
           for name, rs in groups.items()}
    log("decisions whose best attack is on a face-down monster:")
    for name, (n, played, before, after) in out.items():
        log(f"{name}: {n} in {played} games, the agent of the games attacks in {before}, "
            f"{spec} in {after}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="What the agent's habits cost in its games.")
    ap.add_argument("--dir", type=Path, default=HALVES_DIR, help="the games of the direct test")
    ap.add_argument("--n", type=int, default=1000, help="games played with each habit")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("ask", help="put the face-down positions to another version of the agent")
    a.add_argument("spec", help="llm:mask: v2 without the results written after the attacks")
    a.add_argument("--low-memory", action="store_true", help="3.6 GB instead of 6 (src/agent/llm.py)")
    a.add_argument("--read", action="store_true", help="only print the result of the decisions asked")
    args = ap.parse_args(argv)

    out = args.dir / f"face_down_{condition_part(args.spec)}.jsonl" if args.cmd else None
    if args.cmd and args.read:
        ask_report(read(out), args.spec)
        return
    names = {k: condition for k, (condition, _) in halves().items()}
    rows = [r for k in SERIES for r in winrate.load(args.dir / f"{names[k]}.jsonl")]
    decisions = model_decisions(rows)
    if args.cmd:
        from .llm import LocalLLM
        asked = [d for d in decisions if best_attack(d["view"], d["moves"]) == "face-down"]
        ask(asked, args.spec, LocalLLM(FINAL_MODEL, low_memory=args.low_memory), out)
        ask_report(read(out), args.spec)
    else:
        print(f"{len(decisions)} decisions of the model in {len(rows)} games")
        for did, shares in chances(decisions).items():
            print(f"face-down monster as the best target, the model {did}: {len(shares)} times; its "
                  f"strongest attacker beats {statistics.mean(shares):.0%} of the monsters that may "
                  f"hide there, and all of them in {sum(s == 1 for s in shares)}")
        costs(frequencies(decisions), args.n)


if __name__ == "__main__":
    main()
