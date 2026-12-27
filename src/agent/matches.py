"""Series of games between two players, played by the team's game runner (src/eval/games.py).

    python -m src.agent.matches --agent llm --opponent scripted --n 30
    python -m src.agent.matches --agent llm:tools --opponent scripted --n 30
    python -m src.agent.matches --agent llm:outcomes --opponent scripted --n 30   # agent v2
    python -m src.agent.matches --agent llm:tools --opponent llm --n 8          # agent vs agent
    python -m src.agent.matches --agent llm:no-rules --opponent llm --n 8
    python -m src.eval.winrate report                                           # win rates, McNemar

Players: see src/agent/players.py (llm, llm:tools, llm:no-rules, llm:tools,no-rules, the
options of agent v2, scripted, random). The runner plays game i with seed 42 + i in every
condition and rotates the agent's deck and turn order over each block of 4 games (Yugi first,
Yugi second, Kaiba first, Kaiba second), so every condition plays the same games and two
conditions can be compared game by game.

Results: results/games/<condition>.jsonl, one line per game, from the point of view of the first
player (--agent); the condition name is built by players.condition_part, e.g.
llm-mistral-medium-latest_tools-on_vs_scripted (no model name for Qwen2.5-1.5B). A stopped run restarts where it stopped with the same command.
"""
import argparse
from pathlib import Path

from src.eval.games import RESULTS_DIR, run

from .llm import DEFAULT_MODEL
from .players import FINAL_MODEL, condition_part, factory, parse


def condition_name(agent: str, opponent: str, model_id: str = FINAL_MODEL) -> str:
    return f"{condition_part(agent, model_id)}_vs_{condition_part(opponent, model_id)}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Play N seeded games between two players.")
    ap.add_argument("--agent", default="llm", help="first player (default: llm, the final agent)")
    ap.add_argument("--opponent", required=True, help="second player: scripted, random, llm, ...")
    ap.add_argument("--n", type=int, default=30, help="number of games (a multiple of 4 is balanced)")
    ap.add_argument("--seed", type=int, default=42, help="base seed: game i uses seed + i")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model of every agent in the match")
    ap.add_argument("--out", type=Path, help="default: results/games/<condition>.jsonl")
    a = ap.parse_args(argv)

    for spec in (a.agent, a.opponent):
        try:
            human = parse(spec).kind == "human"
        except ValueError as e:
            ap.error(str(e))
        if human:
            ap.error("a human plays one game at a time: python -m src.agent.duel")
    condition = condition_name(a.agent, a.opponent, a.model)
    out = a.out or RESULTS_DIR / f"{condition}.jsonl"
    run(condition, factory(a.agent, model_id=a.model), factory(a.opponent, model_id=a.model),
        a.n, a.seed, out)


if __name__ == "__main__":
    main()
