"""Player protocol and the game loop shared by bots and the LLM agent (F7).

Contract (docs/engine_contract.md): a player receives view(player) and the list of
move dicts, and returns the `index` of one move. An answer that is not a valid
index (wrong number, None, -1 for "could not parse") gets MAX_RETRIES more tries,
with view["error"] explaining the problem; after that the engine plays a default
move (pass in a window, otherwise next phase, otherwise end turn). Invalid answers
and default moves are counted for the evaluation.
"""
from typing import Protocol

from .engine import Engine

MAX_RETRIES = 2
DEFAULT_ORDER = ("pass", "next_phase", "end_turn")


class Player(Protocol):
    name: str

    def choose(self, view: dict, moves: list[dict]) -> int:
        """Return the "index" of one of `moves`. Return -1 if no valid answer was produced."""
        ...


def default_move(moves: list[dict]) -> int:
    for t in DEFAULT_ORDER:
        for m in moves:
            if m["type"] == t:
                return m["index"]
    return moves[0]["index"]


def _valid(answer, moves) -> bool:
    return isinstance(answer, int) and not isinstance(answer, bool) and 0 <= answer < len(moves)


def play_decision(eng: Engine, player: Player, p: int, stats: dict) -> None:
    """Ask player `p` for one move, with retries, and apply it."""
    moves = eng.moves_for(p)
    view = eng.view(p)
    for attempt in range(MAX_RETRIES + 1):
        answer = player.choose(view, moves)
        if _valid(answer, moves):
            eng.step_index(answer)
            stats["decisions"][p] += 1
            return
        stats["invalid"][p] += 1
        view = {**view, "error": f"Your answer {answer!r} is not a valid move index. "
                                 f"Answer with one index between 0 and {len(moves) - 1}."}
    stats["defaults"][p] += 1
    stats["decisions"][p] += 1
    eng.step_index(default_move(moves))


def play_game(eng: Engine, players: list[Player], max_decisions: int = 5000) -> dict:
    """Play until the game ends. players[0] plays seat 0, players[1] seat 1."""
    stats = {"decisions": [0, 0], "invalid": [0, 0], "defaults": [0, 0]}
    while eng.s.winner is None:
        if sum(stats["decisions"]) >= max_decisions:      # safety net, never reached by real games
            raise RuntimeError("game did not end")
        p = eng.decider()
        play_decision(eng, players[p], p, stats)
    over = eng.s.log[-1]
    return {"winner": eng.s.winner, "reason": over["reason"], "turns": eng.s.turn, **stats}
