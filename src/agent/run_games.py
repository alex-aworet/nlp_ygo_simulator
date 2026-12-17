"""Play full games: the LLM agent against the random bot, with a decision log.

    python -m src.agent.run_games --games 2 --seed 0
    python -m src.agent.run_games --games 2 --zero-shot --tools --model Qwen/Qwen2.5-1.5B-Instruct

The agent's seat and the first player alternate from one game to the next (game g: agent seat
g % 2, first player (g // 2) % 2), so both decks and both turn orders are covered.
Outputs, in results/agent_logs/<run>/: decisions.jsonl (one line per agent decision) and
games.jsonl (one line per game).
"""
import argparse
import json
import time
from pathlib import Path

from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.player import play_game

from .agent import AgentConfig, LLMAgent
from .bots import RandomBot
from .llm import DEFAULT_MODEL, LocalLLM

DECKS = ("data/decks/yugi_playable.json", "data/decks/kaiba_playable.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="seed of game 0; game g uses seed + g")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--zero-shot", action="store_true", help="no few-shot examples")
    ap.add_argument("--tools", action="store_true", help="allow check_card / check_rules")
    ap.add_argument("--choice", choices=["score", "generate"], default="score")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="results/agent_logs")
    a = ap.parse_args()

    cfg = AgentConfig(few_shot=not a.zero_shot, tools=a.tools, choice=a.choice)
    run = (f"{a.model.split('/')[-1]}_{'zs' if a.zero_shot else 'fs'}"
           f"{'_tools' if a.tools else ''}_{a.choice}_s{a.seed}")
    out = Path(a.out) / run
    out.mkdir(parents=True, exist_ok=True)
    llm = LocalLLM(a.model, threads=a.threads)
    agent = LLMAgent(llm, cfg, log_path=out / "decisions.jsonl")
    print(f"model {a.model} loaded in {llm.load_s:.1f} s; run {run}")
    decks = [load_deck(d) for d in DECKS]

    for g in range(a.games):
        seed, seat, first = a.seed + g, g % 2, (g // 2) % 2
        agent.game_id = f"{run}_g{g}"
        bot = RandomBot(seed=seed)
        players = [agent, bot] if seat == 0 else [bot, agent]
        eng = Engine(*decks, seed=seed, first=first)
        t0 = time.perf_counter()
        res = play_game(eng, players)
        mine = [r for r in agent.records if r["game"] == agent.game_id]
        llm_calls = [r for r in mine if r["mode"] == "llm"]
        row = {"game": agent.game_id, "seed": seed, "agent_seat": seat, "first": first,
               "agent_won": res["winner"] == seat, **res,
               "agent_decisions": len(mine), "llm_decisions": len(llm_calls),
               "tool_calls": sum(1 for r in mine for c in r["tool_calls"] if c["tool"]),
               "mean_llm_latency_s": round(sum(r["latency_s"] for r in llm_calls)
                                           / max(len(llm_calls), 1), 2),
               "wall_s": round(time.perf_counter() - t0, 1), "config": agent.describe()}
        with open(out / "games.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"game {g}: agent seat {seat}, first {first} -> "
              f"{'WIN' if row['agent_won'] else 'loss'} ({res['reason']}, turn {res['turns']}), "
              f"{row['llm_decisions']} LLM decisions, {row['mean_llm_latency_s']} s each, "
              f"{row['wall_s']} s")


if __name__ == "__main__":
    main()
