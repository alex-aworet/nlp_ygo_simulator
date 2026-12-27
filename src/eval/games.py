"""Seeded game runner (F10): play N games for one condition, one JSON line per game.

    python -m src.eval.games --agent scripted --opponent random --n 30
    python -m src.agent.matches --agent llm:tools --opponent scripted --n 30     # the agent, same runner

Paired design: game i is set up the same way in every condition (same deck shuffles, same
opponent seed, same deck and same first player for the agent), so two conditions differ only by
the agent. This is what lets F11 compare them game by game (McNemar test).

Balance: over every 4 games the agent plays Yugi then Kaiba, going first then second, because
the Kaiba deck is stronger and going first matters.

Results are written from the agent's point of view (agent_won, agent_deck...). A run that stops
(crash, Ctrl+C, rate limit) can be restarted with the same command: finished games are kept and
only the missing ones are played.

A player may expose two optional attributes, read by the runner and stored in the results:
- `trace`: a dict about its last decision (tool calls, tokens...), read after each `choose()`
  and then reset to None;
- `config`: a dict describing the player (model, temperature, tools on/off), stored once per game.
"""
import argparse
import json
import time
from pathlib import Path

from src.engine.bots import RandomBot, ScriptedBot
from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.player import play_game

DECK_PATHS = {"yugi": "data/decks/yugi_playable.json", "kaiba": "data/decks/kaiba_playable.json"}
RESULTS_DIR = Path("results/games")
AGENT_SEAT = 0          # the agent always sits in seat 0; deck and first player vary (schedule)


def schedule(i: int) -> dict:
    """Deck and first player of the agent in game i, cycling over the 4 combinations."""
    return {"agent_deck": "yugi" if (i // 2) % 2 == 0 else "kaiba", "agent_first": i % 2 == 0}


def game_seed(base_seed: int, i: int) -> int:
    return base_seed + i


def bot_seed(seed: int, role: str) -> int:
    """Different, fixed seeds for the two players of a game."""
    return seed * 2 + (1 if role == "opponent" else 0)


class Timed:
    """Wraps a player: measures its thinking time and collects its optional traces."""

    def __init__(self, player):
        self.player = player
        self.name = getattr(player, "name", type(player).__name__)
        self.time_s = 0.0
        self.calls = 0
        self.traces: list[dict] = []

    def choose(self, view, moves):
        start = time.perf_counter()
        answer = self.player.choose(view, moves)
        self.time_s += time.perf_counter() - start
        self.calls += 1
        trace = getattr(self.player, "trace", None)
        if trace is not None:
            self.traces.append({"call": self.calls, "turn": view.get("turn"), **trace})
            self.player.trace = None
        return answer


def load_decks() -> dict[str, list]:
    return {name: load_deck(path) for name, path in DECK_PATHS.items()}


def play_one(i: int, base_seed: int, make_agent, make_opponent, decks, condition: str) -> dict:
    """Play game i of a condition and return its result line."""
    seed = game_seed(base_seed, i)
    plan = schedule(i)
    opp_deck = "kaiba" if plan["agent_deck"] == "yugi" else "yugi"
    seats = [None, None]
    seats[AGENT_SEAT] = decks[plan["agent_deck"]]
    seats[1 - AGENT_SEAT] = decks[opp_deck]
    first = AGENT_SEAT if plan["agent_first"] else 1 - AGENT_SEAT

    agent = Timed(make_agent(bot_seed(seed, "agent")))
    opponent = Timed(make_opponent(bot_seed(seed, "opponent")))
    players = [None, None]
    players[AGENT_SEAT], players[1 - AGENT_SEAT] = agent, opponent

    line = {"game": i, "condition": condition, "base_seed": base_seed, "seed": seed,
            "agent": agent.name, "opponent": opponent.name, **plan, "opponent_deck": opp_deck}
    eng = Engine(seats[0], seats[1], seed=seed, first=first)
    r = play_game(eng, players)
    a, o = AGENT_SEAT, 1 - AGENT_SEAT
    line.update({
        "winner": "agent" if r["winner"] == a else "opponent",
        "agent_won": r["winner"] == a,
        "reason": r["reason"],
        "turns": r["turns"],
        "agent_lp": eng.s.players[a].lp, "opponent_lp": eng.s.players[o].lp,
        "agent_decisions": r["decisions"][a], "opponent_decisions": r["decisions"][o],
        "agent_invalid": r["invalid"][a], "opponent_invalid": r["invalid"][o],
        "agent_defaults": r["defaults"][a], "opponent_defaults": r["defaults"][o],
        "agent_time_s": round(agent.time_s, 3), "opponent_time_s": round(opponent.time_s, 3),
    })
    config = getattr(agent.player, "config", None)
    if config is not None:
        line["agent_config"] = config
    if agent.traces:
        line["agent_traces"] = agent.traces
    return line


def read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run(condition: str, make_agent, make_opponent, n: int, base_seed: int, out: Path,
        decks=None, log=print) -> list[dict]:
    """Play games 0..n-1 of a condition, skipping the ones already finished in `out`."""
    out = Path(out)
    done = [r for r in read_results(out) if "error" not in r]
    for r in done:
        if r["base_seed"] != base_seed or r["condition"] != condition:
            raise SystemExit(f"{out} holds results for condition={r['condition']!r} "
                             f"base_seed={r['base_seed']}: use another --out or delete the file")
    finished = {r["game"] for r in done}
    out.parent.mkdir(parents=True, exist_ok=True)
    # rewrite without the failed games: they are played again below
    out.write_text("".join(json.dumps(r) + "\n" for r in done), encoding="utf-8")
    if finished:
        log(f"[{condition}] resuming: {len(finished)} game(s) already done")

    decks = decks or load_decks()
    with out.open("a", encoding="utf-8") as f:
        for i in range(n):
            if i in finished:
                continue
            try:
                line = play_one(i, base_seed, make_agent, make_opponent, decks, condition)
                msg = (f"{line['winner']} wins ({line['reason']}, {line['turns']} turns), "
                       f"agent plays {line['agent_deck']}{' first' if line['agent_first'] else ''}")
            except Exception as e:                      # one broken game must not stop the run
                line = {"game": i, "condition": condition, "base_seed": base_seed,
                        "seed": game_seed(base_seed, i), **schedule(i), "error": repr(e)}
                msg = f"ERROR {e!r}"
            f.write(json.dumps(line) + "\n")
            f.flush()
            log(f"[{condition}] game {i}: {msg}")

    results = sorted(read_results(out), key=lambda r: r["game"])
    ok = [r for r in results if "error" not in r and r["game"] < n]
    wins = sum(r["agent_won"] for r in ok)
    errors = sum("error" in r for r in results)
    log(f"[{condition}] agent won {wins}/{len(ok)} games"
        + (f", {errors} error(s): rerun the same command to retry them" if errors else "")
        + f" -> {out}")
    return results


# --------------------------------------------------------------------------- players
def make_player(kind: str, tools: str = "on"):
    """Factory: seed -> player."""
    if kind == "random":
        return lambda seed: RandomBot(seed)
    if kind == "scripted":
        return lambda seed: ScriptedBot()
    if kind == "llm":
        raise SystemExit("The LLM agent plays through src.agent.matches: "
                         "python -m src.agent.matches --agent llm:tools --opponent scripted")
    raise ValueError(kind)


def condition_name(agent: str, tools: str, opponent: str) -> str:
    return f"{agent}{'_tools-' + tools if agent == 'llm' else ''}_vs_{opponent}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Play N seeded games for one condition (F10).")
    ap.add_argument("--agent", choices=["llm", "random", "scripted"], required=True)
    ap.add_argument("--tools", choices=["on", "off"], default="on", help="LLM agent only")
    ap.add_argument("--opponent", choices=["random", "scripted"], required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42, help="base seed: game i uses seed + i")
    ap.add_argument("--out", type=Path, help="default: results/games/<condition>.jsonl")
    a = ap.parse_args(argv)

    condition = condition_name(a.agent, a.tools, a.opponent)
    out = a.out or RESULTS_DIR / f"{condition}.jsonl"
    run(condition, make_player(a.agent, a.tools), make_player(a.opponent), a.n, a.seed, out)


if __name__ == "__main__":
    main()
