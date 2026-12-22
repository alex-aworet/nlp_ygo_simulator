"""Where the agent's games are won and lost: recorded games played again, and the scripted bot
with one phase played differently.

    python -m src.agent.game_analysis replay llm_tools-off_vs_scripted llm_tools-off_outcomes-on_verdict-on_mask-on_vs_scripted
    python -m src.agent.game_analysis phases --n 30

replay: the engine and the bots are deterministic, and the runner records the answer of every
decision of the model (trace "answer" at decision number "call", src/eval/games.py). A recorded
game is therefore played again without the model: the agent runs with a stand-in model, so its
fast, pruned and masked decisions follow from the position as in the real game, and the answer of
each decision of the model is the recorded one. A replay counts only if it ends like the recorded
game (winner, turns, both LPs, both numbers of decisions). At each decision of the agent, the
scripted bot is also asked what it would play in the same position, as a reference: it is not a
label, the bot is one greedy player among others.

phases: the scripted bot in the agent's seat, with its Main Phases or its Battle Phases played by
a simpler policy (a random choice, or the first legal move, which in a Battle Phase is always an
attack when one is legal: the error of agent v1), on the same seeded games as the agent, against
both bots. It measures, without any model, how much each phase is worth in these games.
"""
import argparse
import copy
import json
import statistics
from collections import Counter
from pathlib import Path

from src.engine.bots import RandomBot, ScriptedBot
from src.eval import games

from .outcomes import losing
from .players import make_agent

RESULTS_DIR = games.RESULTS_DIR
PHASES_DIR = Path("results/phase_mix")
AGENT = games.AGENT_SEAT
SUMMONS = ("normal_summon", "tribute_summon", "set_monster", "flip_summon")
KEYS = ("winner", "turns", "agent_lp", "opponent_lp", "agent_decisions", "opponent_decisions")


class ReplayError(RuntimeError):
    """The replay does not take the recorded path (a model decision where none was recorded...)."""


# --------------------------------------------------------------------------- replay
class _NoSession:
    prefill_tokens = 0

    def append(self, text):
        pass

    def score(self, options, end=False):
        return [0.0] * len(options)

    def generate(self, max_new_tokens=16, stop=("\n",)):
        return ""


class _NoModel:
    """Stands in for the model: its answers are replaced by the recorded ones."""
    model_id = "replay"

    def session(self, prefix):
        return _NoSession()

    def count_tokens(self, text):
        return 0


def _move(m: dict) -> dict:
    return {"type": m["type"], "desc": m["description"], "atk": m.get("atk")}


def _monsters(side: dict) -> list[dict]:
    return [{"atk": c.get("atk"), "face_down": bool(c.get("face_down"))}
            for c in side["monsters"] if c is not None]


class _Logged:
    """A player whose decisions are logged. For the agent: recorded answers, and the scripted
    bot's choice in the same position."""

    def __init__(self, player, who: str, log: list, traces=()):
        self.player, self.who, self.log = player, who, log
        self.name = getattr(player, "name", who)
        self.traces = {t["call"]: t["answer"] for t in traces}
        self.calls = 0
        self.ghost = ScriptedBot() if who == "agent" else None

    def choose(self, view, moves):
        self.calls += 1
        e = {"who": self.who, "turn": view["turn"], "phase": view["phase"],
             "window": (view.get("window") or {}).get("event"),
             "mons": _monsters(view["you"]), "opp_mons": _monsters(view["opponent"])}
        index = self.player.choose(view, moves)
        if self.who == "agent":
            rec = self.player.records[-1]
            e.update(mode=rec["mode"], masked=len(rec.get("masked", [])))
            if rec["mode"] == "llm":
                if self.calls not in self.traces:
                    raise ReplayError(f"decision {self.calls}: asked the model, but no answer was recorded")
                index = self.traces.pop(self.calls)
            elif self.calls in self.traces:
                raise ReplayError(f"decision {self.calls}: an answer of the model was recorded, "
                                  f"but the replay decides it as '{rec['mode']}'")
            e["bot"] = _move(moves[self.ghost.choose(copy.deepcopy(view), copy.deepcopy(moves))])
            e["losing_offered"] = any(losing(view, m) for m in moves)
            e["losing_chosen"] = losing(view, moves[index])
        e["move"] = _move(moves[index])
        self.log.append(e)
        return index


class _KeepEngine(games.Engine):
    """The runner's engine, kept so that its event log can be read after the game."""
    last = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _KeepEngine.last = self


def replay_game(row: dict, decks=None) -> dict:
    """Play a recorded game again (one line of results/games/<condition>.jsonl)."""
    decks = decks or games.load_decks()
    log: list[dict] = []
    spec, traces = row["agent_config"]["spec"], row.get("agent_traces", [])
    opponent = {"scripted": lambda seed: ScriptedBot(), "random": lambda seed: RandomBot(seed)}
    if row["opponent"] not in opponent:
        raise ValueError(f"replay of games against {row['opponent']!r} is not supported")
    make_opp = opponent[row["opponent"]]
    engine = games.Engine
    games.Engine = _KeepEngine
    try:
        line = games.play_one(row["game"], row["base_seed"],
                              lambda seed: _Logged(make_agent(spec, llm=_NoModel()), "agent", log, traces),
                              lambda seed: _Logged(make_opp(seed), "opponent", log),
                              decks, row["condition"])
    finally:
        games.Engine = engine
    return {"game": row["game"], "agent_won": row["agent_won"], "turns": row["turns"],
            "opponent_lp": row["opponent_lp"], "same": all(line[k] == row[k] for k in KEYS),
            "decisions": log, "events": _KeepEngine.last.s.log}


def replay_series(condition: str, results_dir: Path = RESULTS_DIR) -> list[dict]:
    rows = games.read_results(Path(results_dir) / f"{condition}.jsonl")
    rows = sorted((r for r in rows if "error" not in r), key=lambda r: r["game"])
    decks = games.load_decks()
    return [replay_game(r, decks) for r in rows]


# --------------------------------------------------------------------------- breakdown
def damage_by_source(events: list[dict], seat: int) -> Counter:
    """LP lost by `seat`: the opponent's direct attacks, battles the opponent started against its
    monsters ("attacked"), battles it started itself ("own attack"), card effects."""
    out, attack = Counter(), None
    for ev in events:
        if ev["kind"] in ("attack", "direct_attack"):
            attack = ev
        elif ev["kind"] == "phase":
            attack = None
        elif ev["kind"] == "damage" and ev["target"] == seat:
            if not ev.get("battle") or attack is None:
                source = "effect"
            elif attack["kind"] == "direct_attack":
                source = "direct"
            else:
                source = "own attack" if attack["player"] == seat else "attacked"
            out[source] += ev["amount"]
    return out


def _threat(mons: list[dict]) -> int:
    """Highest ATK of the face-up monsters of a side (the scripted bot's `_threat`)."""
    return max((m["atk"] for m in mons if not m["face_down"] and m["atk"] is not None), default=0)


def _group(e: dict) -> str:
    return "window" if e["window"] else ("battle" if e["phase"] == "battle" else "main")


def breakdown(replays: list[dict]) -> dict:
    """Numbers per series (all from the agent's side): see the module docstring and
    docs/agent.md §9.7."""
    n = len(replays)
    c = Counter()
    lp_lost = Counter()
    for g in replays:
        lp_lost.update(damage_by_source(g["events"], AGENT))
        c["lp_dealt"] += sum(damage_by_source(g["events"], 1 - AGENT).values())
        battles = set()
        for e in g["decisions"]:
            if e["who"] != "agent":
                if e["phase"] == "battle" and not e["window"] and e["turn"] not in battles:
                    battles.add(e["turn"])
                    c["opp_battle_phases"] += 1
                    c["opp_battle_phases_agent_no_monster"] += not e["opp_mons"]
                continue
            group, move = _group(e), e["move"]
            if e["mode"] == "llm":
                c[f"model_{group}"] += 1
                c[f"model_{group}_as_scripted"] += move["desc"] == e["bot"]["desc"]
            if group == "battle":
                c["losing_offered"] += e["losing_offered"]
                c["losing_chosen"] += e["losing_chosen"]
                c["masked"] += e["masked"] > 0
                c["masked_pruned"] += e["masked"] > 0 and e["mode"] == "pruned"
            if group == "main" and move["type"] == "normal_summon":
                c["normal_summons"] += 1
                c["normal_summons_weaker"] += (move["atk"] or 0) < _threat(e["opp_mons"])
            if group == "main" and move["type"] == "tribute_summon":
                c["tribute_summons"] += 1
            if group == "main" and e["bot"]["type"] == "tribute_summon":
                c["scripted_would_tribute"] += 1
    lost = [g for g in replays if not g["agent_won"]]
    ratio = lambda a, b: round(c[a] / c[b], 3) if c[b] else None
    return {
        "games": n, "wins": sum(g["agent_won"] for g in replays),
        "replays_identical": sum(g["same"] for g in replays),
        "mean_turns": round(statistics.mean(g["turns"] for g in replays), 1) if n else None,
        "lp_lost_per_game": {k: round(v / n) for k, v in sorted(lp_lost.items())},
        "lp_dealt_per_game": round(c["lp_dealt"] / n) if n else None,
        "lost_games_opponent_at_8000_or_more": sum(g["opponent_lp"] >= 8000 for g in lost),
        "lost_games": len(lost),
        "opponent_battle_phases": c["opp_battle_phases"],
        "share_with_no_agent_monster": ratio("opp_battle_phases_agent_no_monster", "opp_battle_phases"),
        "battle_decisions_with_a_losing_attack": c["losing_offered"],
        "losing_attacks_chosen": c["losing_chosen"],
        "battle_decisions_masked": c["masked"], "of_which_pruned": c["masked_pruned"],
        "normal_summons": c["normal_summons"],
        "share_weaker_than_threat": ratio("normal_summons_weaker", "normal_summons"),
        "tribute_summons": c["tribute_summons"],
        "decisions_where_scripted_would_tribute": c["scripted_would_tribute"],
        "model_decisions": {g: c[f"model_{g}"] for g in ("main", "battle", "window")},
        "same_as_scripted": {g: ratio(f"model_{g}_as_scripted", f"model_{g}")
                             for g in ("main", "battle", "window")},
    }


# --------------------------------------------------------------------------- phases
class FirstMove:
    """The first legal move: in a Battle Phase, an attack whenever one is legal."""
    name = "first"

    def choose(self, view, moves):
        return moves[0]["index"]


class PhaseMix:
    """Main Phases by `main`, Battle Phases by `battle`, response windows by the scripted bot."""

    def __init__(self, main, battle, name: str):
        self.main, self.battle, self.window, self.name = main, battle, ScriptedBot(), name

    def choose(self, view, moves):
        if view.get("window") is not None:
            return self.window.choose(view, moves)
        return (self.battle if view["phase"] == "battle" else self.main).choose(view, moves)


MIXES = {
    "scripted": lambda seed: ScriptedBot(),
    "main-scripted_battle-first": lambda seed: PhaseMix(ScriptedBot(), FirstMove(), "main-scripted_battle-first"),
    "main-scripted_battle-random": lambda seed: PhaseMix(ScriptedBot(), RandomBot(seed), "main-scripted_battle-random"),
    "main-random_battle-scripted": lambda seed: PhaseMix(RandomBot(seed), ScriptedBot(), "main-random_battle-scripted"),
    "random": lambda seed: RandomBot(seed),
}
OPPONENTS = {"scripted": lambda seed: ScriptedBot(), "random": lambda seed: RandomBot(seed)}


def phase_series(n: int = 30, base_seed: int = 42, out_dir: Path = PHASES_DIR, log=print) -> list[dict]:
    rows = []
    for opp, make_opp in OPPONENTS.items():
        for name, make in MIXES.items():
            res = games.run(f"{name}_vs_{opp}", make, make_opp, n, base_seed,
                            Path(out_dir) / f"{name}_vs_{opp}.jsonl", log=lambda *a: None)
            wins = sum(r["agent_won"] for r in res)
            rows.append({"player": name, "opponent": opp, "wins": wins, "games": len(res),
                         "mean_turns": round(statistics.mean(r["turns"] for r in res), 1)})
            log(f"{name:<30} vs {opp:<9} {wins:>2}/{len(res)}  turns {rows[-1]['mean_turns']}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Where the agent's games are won and lost.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="play recorded series again and break them down")
    r.add_argument("conditions", nargs="+", help="names of files in results/games/, without .jsonl")
    r.add_argument("--results", type=Path, default=RESULTS_DIR)
    p = sub.add_parser("phases", help="the scripted bot with one phase played by a simpler policy")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=PHASES_DIR)
    a = ap.parse_args(argv)
    if a.cmd == "replay":
        for cond in a.conditions:
            print(cond)
            print(json.dumps(breakdown(replay_series(cond, a.results)), indent=1))
    else:
        phase_series(a.n, a.seed, a.out)


if __name__ == "__main__":
    main()
