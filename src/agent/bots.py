"""Simple opponents for testing the agent.

RandomBot uses the same policy as the random player of src/engine/play.py: with probability 0.8
it picks uniformly among the moves that do not end the turn, otherwise among all moves. Ending the
turn less often makes the bot play cards instead of passing, which makes games end sooner.
"""
import random
from dataclasses import dataclass, field


@dataclass
class RandomBot:
    seed: int = 0
    keep_playing: float = 0.8
    name: str = "random"
    rng: random.Random = field(init=False)

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    def choose(self, view: dict, moves: list[dict]) -> int:
        non_end = [m for m in moves if m["type"] != "end_turn"]
        pool = non_end if non_end and self.rng.random() < self.keep_playing else moves
        return self.rng.choice(pool)["index"]
