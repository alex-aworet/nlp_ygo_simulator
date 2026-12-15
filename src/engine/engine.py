"""Game engine (F3): turn loop and phases.

Rules references (R-...) point to data/rules/RULES.md.
F4 adds legal_moves() and F5 adds step(); until then next_phase() and
end_turn() are the public way to advance the game.
"""
from .cards import CardData
from .state import GameState, Phase, new_game

HAND_LIMIT = 6

# Order of the phases a player moves through after the Draw Phase (R-TRN-01).
PHASE_ORDER = [Phase.MAIN1, Phase.BATTLE, Phase.MAIN2, Phase.END]


class IllegalMove(Exception):
    """Raised when an action is not allowed in the current state."""


class Engine:
    def __init__(self, deck0: list[CardData], deck1: list[CardData], seed: int, first: int = 0):
        self.seed = seed
        self.s: GameState = new_game(deck0, deck1, seed, first)
        self._log("game_start", first=first)
        self._start_turn()

    # ------------------------------------------------------------------ helpers
    def find(self, uid: int):
        return self.s.find(uid)

    def decider(self) -> int:
        """Player who must choose the next action (the responder during a window)."""
        return self.s.window.responder if self.s.window else self.s.active

    def _log(self, kind: str, **kw):
        s = self.s
        s.log.append({"turn": s.turn, "player": s.active, "phase": s.phase.value,
                      "kind": kind, **kw})

    def _check_can_act(self):
        if self.s.winner is not None:
            raise IllegalMove("the game is over")
        if self.s.window is not None:
            raise IllegalMove("a response window is open")

    # ------------------------------------------------------------ public actions
    def next_phase(self):
        """Move to the next phase: Main 1 -> Battle -> Main 2 -> End (R-TRN-01)."""
        self._check_can_act()
        s = self.s
        nxt = PHASE_ORDER[PHASE_ORDER.index(s.phase) + 1]
        if nxt == Phase.BATTLE and s.turn == 1:
            nxt = Phase.MAIN2                      # no Battle Phase on turn 1 (R-TRN-04)
        s.phase = nxt
        if nxt == Phase.END:
            self._end_phase()
        else:
            self._log("phase")

    def end_turn(self):
        """End the turn from any phase: play the End Phase, then the opponent's turn (R-TRN-06)."""
        self._check_can_act()
        self.s.phase = Phase.END
        self._end_phase()

    # ---------------------------------------------------------------- internals
    def _start_turn(self):
        """Draw Phase (R-TRN-02), then Main Phase 1. No Standby Phase (R-TRN-01)."""
        s = self.s
        s.phase = Phase.DRAW
        if s.turn > 1:                             # the first player does not draw on turn 1
            if not s.me.deck:
                return self._end_game(winner=1 - s.active, reason="deck_out")
            s.me.hand.append(s.me.deck.pop())
            self._log("draw")                      # no card name: the draw is hidden information
        s.phase = Phase.MAIN1
        self._log("phase")

    def _end_phase(self):
        """End Phase (R-END-01, R-END-02), then hand the turn to the opponent."""
        s = self.s
        self._log("phase")
        for p in s.players:
            p.normal_summon_used = False
            p.no_battle_damage = False
            p.no_battle_destroy = False
            for m in p.field_monsters():
                m.attacked = m.pos_changed = False
                m.atk_mod = m.def_mod = 0
        # Hand limit: automatic discard, lowest ATK first (Spells/Traps count as 0).
        while len(s.me.hand) > HAND_LIMIT:
            worst = min(s.me.hand, key=lambda c: c.atk)
            s.me.hand.remove(worst)
            s.players[worst.owner].graveyard.append(worst)
            self._log("discard", card=worst.data.name, uid=worst.uid)   # graveyard is public
        s.turn += 1
        s.active = 1 - s.active
        self._start_turn()

    def _end_game(self, winner: int, reason: str):
        self.s.winner = winner
        self._log("game_over", winner=winner, reason=reason)
