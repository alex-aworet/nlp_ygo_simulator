"""Two versions of the agent on the same games, and what changes on the table between them.

    python -m src.agent.game_analysis versions <v2's spec> <v3's spec> --n 90 --low-memory    # hours; restartable
    python -m src.agent.game_analysis versions <v2's spec> <v3's spec> --read                 # its results again
    python -m src.agent.game_analysis replay <condition> --results results/versions           # minutes, no model

versions: two versions of the agent, each against the scripted bot on the same games. A third player is a
control: the new version with a random choice in place of its model (ChanceModel), so its games show what
the rules of the agent are worth alone. The model is the local one. Protocol and results: docs/agent.md 10.

replay: the engine and the bots are deterministic, and the runner records the answer of every
decision of the model (trace "answer" at decision number "call", src/eval/games.py). A recorded
game is therefore played again without the model: the agent runs with a stand-in model, so its
fast, pruned and masked decisions follow from the position as in the real game, and the answer of
each decision of the model is the recorded one. A replay counts only if it ends like the recorded
game (winner, turns, both LPs, both numbers of decisions). At each decision of the agent, the
scripted bot is also asked what it would play in the same position, as a reference: it is not a
label, the bot is one greedy player among others.
"""
import argparse
import copy
import json
import random
import shutil
import statistics
from collections import Counter
from pathlib import Path

from src.engine.bots import RandomBot, ScriptedBot
from src.eval import games, winrate

from .benchmark import paired_diff_ci
from .outcomes import battle_result, losing, verdict_of
from .players import FINAL_MODEL, condition_part, factory, make_agent

RESULTS_DIR = games.RESULTS_DIR
VERSIONS_DIR = Path("results/versions")
AGENT = games.AGENT_SEAT
ATTACKS = ("attack", "direct_attack")
BEST = ("direct", "winning", "face-down", "other")      # best_attack, in the scripted bot's order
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

    def score_each(self, texts, options):
        return [[0.0] * len(options) for _ in texts]

    def generate(self, max_new_tokens=16, stop=("\n",)):
        return ""


class _NoModel:
    """Stands in for the model: its answers are replaced by the recorded ones."""
    model_id = "replay"

    def session(self, prefix):
        return _NoSession()

    def count_tokens(self, text):
        return 0


class _ChanceSession(_NoSession):
    def __init__(self, rng):
        self.rng = rng

    def score(self, options, end=False):
        return [self.rng.random() for _ in options]

    def score_each(self, texts, options):
        return [self.score(options) for _ in texts]


class ChanceModel(_NoModel):
    """Stands in for the model with a random choice among the moves that the agent is offered: a control
    for what comes from the rules of the agent (mask, stay, useful) and what comes from the model."""
    model_id = "chance"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def session(self, prefix):
        return _ChanceSession(self.rng)


def _move(m: dict) -> dict:
    return {"type": m["type"], "desc": m["description"], "atk": m.get("atk")}


def _monsters(side: dict) -> list[dict]:
    return [{"atk": c.get("atk"), "face_down": bool(c.get("face_down"))}
            for c in side["monsters"] if c is not None]


def best_attack(view: dict, moves: list[dict]) -> str | None:
    """The best kind of attack on offer, in the scripted bot's order: a direct attack, an attack
    the agent knows it wins, an attack on a face-down monster (result unknown), or another one (it
    draws, loses or does nothing). None if no attack is legal."""
    kinds = set()
    for m in moves:
        r = battle_result(view, m)
        if r is not None:
            kinds.add("direct" if m["type"] == "direct_attack" else "face-down" if not r["known"]
                      else "winning" if verdict_of(r, False, False) == "you win this battle"
                      else "other")
    return next((k for k in BEST if k in kinds), None)


class _Logged:
    """A player whose decisions are logged. For the agent: recorded answers, and the scripted
    bot's choice in the same position. The scripted bot in the agent's seat leaves no record: its
    mode is "bot". `each`, if given, is called with every decision of the model: what it saw, its
    answer and the bot's."""

    def __init__(self, player, who: str, log: list, traces=(), each=None):
        self.player, self.who, self.log, self.each = player, who, log, each
        self.name = getattr(player, "name", who)
        self.traces = {t["call"]: t["answer"] for t in traces}
        self.calls = 0
        self.ghost = ScriptedBot() if who == "agent" else None

    def choose(self, view, moves):
        self.calls += 1
        e = {"who": self.who, "turn": view["turn"], "phase": view["phase"],
             "window": (view.get("window") or {}).get("event"),
             "mons": _monsters(view["you"]), "opp_mons": _monsters(view["opponent"])}
        records = getattr(self.player, "records", [])
        n = len(records)
        index = self.player.choose(view, moves)
        if self.who == "agent":
            rec = records[-1] if len(records) > n else {"mode": "bot"}
            e.update(mode=rec["mode"], masked=len(rec.get("masked", [])))
            if rec["mode"] == "llm":
                if self.calls not in self.traces:
                    raise ReplayError(f"decision {self.calls}: asked the model, but no answer was recorded")
                index = self.traces.pop(self.calls)
            elif self.calls in self.traces:
                raise ReplayError(f"decision {self.calls}: an answer of the model was recorded, "
                                  f"but the replay decides it as '{rec['mode']}'")
            bot = self.ghost.choose(copy.deepcopy(view), copy.deepcopy(moves))
            e["bot"] = _move(moves[bot])
            e["losing_offered"] = any(losing(view, m) for m in moves)
            e["losing_chosen"] = losing(view, moves[index])
            e["best_attack"] = best_attack(view, moves)
            if self.each and rec["mode"] == "llm":
                self.each({"call": self.calls, "view": view, "moves": moves, "answer": index,
                           "bot": bot})
        e["move"] = _move(moves[index])
        self.log.append(e)
        return index


class _KeepEngine(games.Engine):
    """The runner's engine, kept so that its event log can be read after the game."""
    last = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _KeepEngine.last = self


def _agent_of(row: dict):
    """The agent's seat of a recorded game, with no model: the agent, or the scripted bot itself (its
    lines hold no settings)."""
    cfg = row.get("agent_config")
    if cfg is None:
        if row["agent"] != ScriptedBot.name:
            raise ValueError(f"replay of {row['agent']!r} is not supported")
        return ScriptedBot()
    return make_agent(cfg["spec"], llm=_NoModel())


def replay_game(row: dict, decks=None, each=None) -> dict:
    """Play a recorded game again (one line of results/games/<condition>.jsonl). `each` is called
    with every decision of the model (see _Logged)."""
    decks = decks or games.load_decks()
    log: list[dict] = []
    traces = row.get("agent_traces", [])
    opponent = {"scripted": lambda seed: ScriptedBot(), "random": lambda seed: RandomBot(seed)}
    if row["opponent"] not in opponent:
        raise ValueError(f"replay of games against {row['opponent']!r} is not supported")
    make_opp = opponent[row["opponent"]]
    engine = games.Engine
    games.Engine = _KeepEngine
    try:
        line = games.play_one(row["game"], row["base_seed"],
                              lambda seed: _Logged(_agent_of(row), "agent", log, traces, each),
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
    """Numbers per series, all from the agent's side (table "What changes on the table" of docs/agent.md 10)."""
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
                if e["mode"] == "llm":
                    c[f"best_{e['best_attack']}"] += 1
                    c[f"best_{e['best_attack']}_attacked"] += move["type"] in ATTACKS
            if group == "window" and e["mode"] == "llm" and move["type"] == "respond":
                c["traps"] += 1
                c["traps_scripted_passes"] += e["bot"]["type"] == "pass"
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
        "model_attacks_by_best_on_offer": {k: [c[f"best_{k}_attacked"], c[f"best_{k}"]]
                                           for k in BEST},
        "model_traps_activated": c["traps"],
        "of_which_scripted_passes": c["traps_scripted_passes"],
        "normal_summons": c["normal_summons"],
        "share_weaker_than_threat": ratio("normal_summons_weaker", "normal_summons"),
        "tribute_summons": c["tribute_summons"],
        "decisions_where_scripted_would_tribute": c["scripted_would_tribute"],
        "model_decisions": {g: c[f"model_{g}"] for g in ("main", "battle", "window")},
        "same_as_scripted": {g: ratio(f"model_{g}_as_scripted", f"model_{g}")
                             for g in ("main", "battle", "window")},
    }


# --------------------------------------------------------------------------- versions
def lp_margin(row: dict) -> int:
    """LP of the agent minus LP of its opponent at the end (an LP below 0 counts as 0): -8000 is a
    game lost without touching the opponent."""
    return max(row["agent_lp"], 0) - max(row["opponent_lp"], 0)


def _series(name: str, series: list[dict], new_from: int, log) -> dict:
    """Wins, final LP margin and length of the games of one player."""
    wins = sum(r["agent_won"] for r in series)
    _, lo, hi = winrate.wilson(wins, len(series))
    out = {"wins": wins, "games": len(series), "ci": (lo, hi),
           "wins_new": sum(r["agent_won"] for r in series if r["game"] >= new_from),
           "margin": statistics.mean(map(lp_margin, series)),
           "turns": statistics.mean(r["turns"] for r in series)}
    log(f"{name:<6} {wins:>2}/{len(series)} [{lo:.0%}, {hi:.0%}], of which {out['wins_new']} "
        f"in the new games; LP margin {out['margin']:.0f}, turns {out['turns']:.1f}")
    return out


def _against(name: str, series: list[dict], ref: str, ref_series: list[dict], new_from: int, log) -> dict:
    """What separates a player from the reference on the same games: all, the first ones, the new ones."""
    out = {}
    for part, keep in (("all", lambda g: True), ("first", lambda g: g < new_from),
                       ("new", lambda g: g >= new_from)):
        a, b = ([r for r in s if keep(r["game"])] for s in (series, ref_series))
        if a:
            t = winrate.paired_test(a, b, name, ref)                     # checks that the games match
            diff, (lo, hi) = paired_diff_ci([*map(lp_margin, b)], [*map(lp_margin, a)])   # a - b
            out[part] = {"only": t["a_only"], f"only_{ref}": t["b_only"], "margin_diff": (diff, lo, hi)}
            log(f"{name} against {ref}, {part} {len(a)} games: won only by {name} {t['a_only']}, "
                f"only by {ref} {t['b_only']}; LP margin {diff:+.0f} [{lo:+.0f}, {hi:+.0f}]")
    return out


CONTROL = "_chance"                   # the new version with a random choice in place of the model


def versions_series(old: str, new: str, n: int = 90, base_seed: int = 42, out_dir: Path = VERSIONS_DIR,
                    llm=None, recorded: Path = RESULTS_DIR, log=print) -> None:
    """Games 0 to n - 1 of two versions of the agent against the scripted bot, the new one first. The games
    that src.agent.matches has already played (`recorded`) are copied, not played again. Before them, the
    control (seconds, no model)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    control, bot = f"{condition_part(new)}{CONTROL}_vs_scripted", factory("scripted")
    games.run(control, lambda seed: factory(new, llm=ChanceModel(seed))(seed), bot, n, base_seed,
              out_dir / f"{control}.jsonl", log=lambda *a: None)
    for spec in (new, old):
        condition = f"{condition_part(spec)}_vs_scripted"
        out, played = out_dir / f"{condition}.jsonl", Path(recorded) / f"{condition}.jsonl"
        if played.exists() and not out.exists():
            shutil.copyfile(played, out)
        games.run(condition, factory(spec, llm=llm), bot, n, base_seed, out, log=log)


def versions_report(old: str, new: str, out_dir: Path = VERSIONS_DIR, new_from: int = 60, log=print) -> dict:
    """Wins and final LP margin of the two versions, and the test between them (exact McNemar). It is
    read once: the report stops while one of the two has games left to play. The control comes last, with
    the test of the new version against it."""
    rows = {}
    for name, spec in (("old", old), ("new", new)):
        path = Path(out_dir) / f"{condition_part(spec)}_vs_scripted.jsonl"
        rows[name] = winrate.load(path) if path.exists() else []
    played = {name: [r["game"] for r in series] for name, series in rows.items()}
    if not played["new"] or played["new"] != played["old"]:
        raise SystemExit(f"the new version has played {len(played['new'])} games and the old one "
                         f"{len(played['old'])}: run the same command without --read to finish them")
    log(f"old: {old}\nnew: {new}")
    out = {name: _series(name, series, new_from, log) for name, series in rows.items()}
    out["new"].update(_against("new", rows["new"], "old", rows["old"], new_from, log))
    out["p"] = winrate.paired_test(rows["new"], rows["old"], "new", "old")["mcnemar_p"]
    log(f"test, the new version against the old one: exact McNemar p = {out['p']:.2g}")
    path = Path(out_dir) / f"{condition_part(new)}{CONTROL}_vs_scripted.jsonl"
    control = winrate.load(path) if path.exists() else []
    if [r["game"] for r in control] == played["new"]:
        out["chance"] = _series("chance", control, new_from, log)
        out["p_chance"] = winrate.paired_test(rows["new"], control, "new", "chance")["mcnemar_p"]
        log(f"control, the new version against its rules with a random choice: exact McNemar p = {out['p_chance']:.2g}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Two versions of the agent on the same games.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="play recorded series again and break them down")
    r.add_argument("conditions", nargs="+", help="names of files in --results, without .jsonl")
    r.add_argument("--results", type=Path, default=RESULTS_DIR)
    v = sub.add_parser("versions", help="two versions of the agent on the same games against the scripted bot")
    v.add_argument("old")
    v.add_argument("new")
    v.add_argument("--n", type=int, default=90)
    v.add_argument("--seed", type=int, default=42)
    v.add_argument("--out", type=Path, default=VERSIONS_DIR)
    v.add_argument("--low-memory", action="store_true", help="3.6 GB instead of 6 (src/agent/llm.py)")
    v.add_argument("--read", action="store_true", help="only print the results of the games played")
    a = ap.parse_args(argv)
    if a.cmd == "replay":
        for cond in a.conditions:
            print(cond)
            print(json.dumps(breakdown(replay_series(cond, a.results)), indent=1))
    else:
        if not a.read:
            from .llm import LocalLLM
            versions_series(a.old, a.new, a.n, a.seed, a.out, LocalLLM(FINAL_MODEL, low_memory=a.low_memory))
        versions_report(a.old, a.new, a.out)


if __name__ == "__main__":
    main()
