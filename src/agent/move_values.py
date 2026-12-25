"""What a move is worth: the games won after it, when the scripted bot plays the rest on both sides.

The benchmark of agent v2 (battle_bench.py) judges an attack by what the battle does. That needs
every monster to be face-up, and it says nothing of the Main Phases. Here a move is judged by the
games it wins, whatever the decision:

1. what the player cannot see is drawn again at random (`redraw`): the opponent's hand, deck and
   face-down cards, and the order of the player's own deck. The cards drawn are those the player
   knows to be out of sight: the opponent's decklist, less the cards on the field or in a graveyard;
2. the move is played, then the scripted bot (src/engine/bots.py) plays both seats to the end;
3. the value of the move is the share of these games that the player wins.

All the moves of a position are tried on the same draws, so two moves differ by what they do and not
by luck. Game programs call this a flat Monte Carlo evaluation. It is a measure, not the solution of
the game: it says how good a move is for a player who goes on like the scripted bot, against an
opponent who plays like it, when every hidden card is equally likely.
"""
import copy
import random
from dataclasses import replace

from src.engine.bots import ScriptedBot
from src.engine.cards import CardData, Kind
from src.engine.effects import EFFECTS
from src.engine.engine import Engine
from src.engine.moves import tributes_needed
from src.engine.state import GameState, Pos

ZONES = ("deck", "hand", "monsters", "spells", "graveyard")


def clone(s: GameState) -> GameState:
    """A copy of the state to play on. The log is left out: the bots do not read it, and writing it
    in every view would take most of the time of a game."""
    card = lambda c: copy.copy(c)                       # the card data is shared: it never changes
    players = [replace(p, **{z: [card(c) for c in getattr(p, z)] for z in ZONES}) for p in s.players]
    return replace(s, players=players, window=copy.copy(s.window), log=[],
                   cards_owned=list(s.cards_owned))


def _fits(new: CardData, old: CardData) -> bool:
    """True if `new` may lie face-down where `old` does, for a player who sees the zone and saw the
    card being Set: a monster Set with as many Tributes, or a Spell/Trap."""
    if old.kind != Kind.MONSTER:
        return new.kind != Kind.MONSTER
    return new.kind == Kind.MONSTER and tributes_needed(new.level) == tributes_needed(old.level)


def _shuffled(cards: list, rng: random.Random) -> list[CardData]:
    """What these cards are, in a random order that does not depend on the order they are in."""
    out = sorted((c.data for c in cards), key=lambda d: d.name)
    rng.shuffle(out)
    return out


def redraw(s: GameState, seat: int, rng: random.Random) -> GameState:
    """The same position for `seat`, with everything it cannot see drawn again."""
    new = clone(s)
    me, opp = new.players[seat], new.players[1 - seat]
    for c, data in zip(me.deck, _shuffled(me.deck, rng)):
        c.data = data
    down = [c for c in opp.field_monsters() + opp.field_spells() if c.pos == Pos.SET]
    left = _shuffled(down + opp.hand + opp.deck, rng)
    for c in down:
        c.data = left.pop(next(i for i, d in enumerate(left) if _fits(d, c.data)))
    for c, data in zip(opp.hand + opp.deck, left):
        c.data = data
    return new


def play_out(s: GameState, effects=EFFECTS) -> int:
    """The winner when the scripted bot plays both seats from here (the state is played on)."""
    eng, bot = Engine.from_state(s, effects), ScriptedBot()
    while s.winner is None:
        p = eng.decider()
        eng.step_index(bot.choose(eng.view(p, 0), eng.moves_for(p)))
        s.log.clear()
    return s.winner


def values(eng: Engine, seat: int, n: int, seed: int = 0) -> list[int]:
    """Games won by `seat` out of n after each of its legal moves, in the engine's order."""
    won = [0] * len(eng.legal_moves())
    for j in range(n):
        drawn = redraw(eng.s, seat, random.Random(seed * 1_000_003 + j))
        for i in range(len(won)):
            e = Engine.from_state(clone(drawn), eng.effects)
            e.step_index(i)
            won[i] += play_out(e.s, eng.effects) == seat
    return won
