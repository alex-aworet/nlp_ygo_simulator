"""Game engine: turn loop (F3) and move resolution (F5).

Rules references (R-...) point to data/rules/RULES.md.
Players act only through step(move) with a move from legal_moves().
"""
from . import battle
from . import view as view_mod
from .cards import CardData, Kind
from .effects import EFFECTS
from .moves import MT, Move, card_label, legal_moves
from .state import GameState, Phase, Pos, Window, new_game

HAND_LIMIT = 6

# Order of the phases a player moves through after the Draw Phase (R-TRN-01).
PHASE_ORDER = [Phase.MAIN1, Phase.BATTLE, Phase.MAIN2, Phase.END]


class IllegalMove(Exception):
    """Raised when an action is not allowed in the current state."""


class Engine:
    def __init__(self, deck0: list[CardData], deck1: list[CardData], seed: int,
                 first: int = 0, effects=EFFECTS):
        self.seed = seed
        self.effects = effects
        self.s: GameState = new_game(deck0, deck1, seed, first)
        self._log("game_start", first=first)
        self._start_turn()

    @classmethod
    def from_state(cls, s: GameState, effects=EFFECTS) -> "Engine":
        """Resume from a saved position (scenarios, tests)."""
        eng = cls.__new__(cls)
        eng.seed, eng.effects, eng.s = None, effects, s
        return eng

    # ------------------------------------------------------------------ helpers
    def find(self, uid: int):
        return self.s.find(uid)

    def decider(self) -> int:
        """Player who must choose the next move (the responder during a window)."""
        return self.s.window.responder if self.s.window else self.s.active

    def legal_moves(self) -> list[Move]:
        return legal_moves(self.s, self.effects)

    def view(self, player: int, log_size: int = view_mod.LOG_SIZE) -> dict:
        """What `player` sees, as a JSON-serialisable dict (F7, docs/engine_contract.md)."""
        return view_mod.view(self, player, log_size)

    def moves_for(self, player: int) -> list[dict]:
        """Legal moves as dicts with index and description; [] if `player` is not the decider."""
        return view_mod.move_dicts(self, player)

    def _pub(self, uid: int) -> str:
        """Public label of a card for the shared log: never names a face-down card."""
        return card_label(self.s, uid, None)

    def _log(self, kind: str, **kw):
        s = self.s
        s.log.append({"turn": s.turn, "player": s.active, "phase": s.phase.value,
                      "kind": kind, **kw})

    def _check_can_act(self):
        if self.s.winner is not None:
            raise IllegalMove("the game is over")
        if self.s.window is not None:
            raise IllegalMove("a response window is open")

    # ------------------------------------------------------------------- moves
    def step(self, move: Move):
        """Apply a legal move. Raises IllegalMove (and changes nothing) otherwise."""
        if move not in self.legal_moves():
            raise IllegalMove(f"not a legal move: {move}")
        match move.type:
            case MT.NORMAL_SUMMON | MT.TRIBUTE_SUMMON:
                self._summon(move)
            case MT.SET_MONSTER:
                self._set_monster(move)
            case MT.SET_ST:
                self._set_spell_trap(move)
            case MT.ACTIVATE:
                self._activate(move)
            case MT.FLIP_SUMMON:
                self._flip_summon(move)
            case MT.CHANGE_POS:
                self._change_position(move)
            case MT.ATTACK | MT.DIRECT_ATTACK:
                self._declare_attack(move)
            case MT.RESPOND:
                self._respond(move)
            case MT.PASS:
                self._close_window()
            case MT.NEXT_PHASE:
                self.next_phase()
            case MT.END_TURN:
                self.end_turn()

    def step_index(self, index: int):
        moves = self.legal_moves()
        if not isinstance(index, int) or not 0 <= index < len(moves):
            raise IllegalMove(f"no move with index {index!r}")
        self.step(moves[index])

    def _take_from_hand(self, uid: int):
        hand = self.s.me.hand
        c = next(c for c in hand if c.uid == uid)
        hand.remove(c)
        return c

    def _place_monster(self, uid: int, pos: Pos, tributes=()):
        s = self.s
        for t in tributes:                                             # R-SUM-02
            self.send_to_graveyard(s.find(t), reason="tribute")
        c = self._take_from_hand(uid)
        s.me.monsters[s.me.free_monster_zone()] = c
        c.pos, c.turn_placed, c.controller = pos, s.turn, s.active
        s.me.normal_summon_used = True                                 # R-SUM-01/03
        return c

    def _summon(self, m: Move):
        tribute_names = [self._pub(t) for t in m.tributes]
        c = self._place_monster(m.card, Pos.ATK, m.tributes)
        how = "Tribute Summoned" if m.tributes else "Normal Summoned"
        text = f"Player {c.controller} {how} {c.data.name} (ATK {c.atk})"
        if tribute_names:
            text += " by tributing " + " and ".join(tribute_names)
        self._log(m.type.value, card=c.data.name, uid=c.uid, text=text)
        self._open_window("summon", c.uid)                             # R-TRP-02

    def _set_monster(self, m: Move):
        tribute_names = [self._pub(t) for t in m.tributes]
        c = self._place_monster(m.card, Pos.SET, m.tributes)
        text = f"Player {c.controller} Set a monster face-down"        # name hidden (R-INF-02)
        if tribute_names:
            text += " by tributing " + " and ".join(tribute_names)
        self._log("set_monster", uid=c.uid, text=text)                 # no window: not a summon

    def _set_spell_trap(self, m: Move):
        s = self.s
        c = self._take_from_hand(m.card)
        s.me.spells[s.me.free_spell_zone()] = c
        c.pos, c.turn_placed, c.controller = Pos.SET, s.turn, s.active
        self._log("set_spell_trap", uid=c.uid,
                  text=f"Player {s.active} Set a Spell/Trap card face-down")

    def _activate(self, m: Move):
        """R-SPL-02: place face-up in a zone, resolve, then send to the graveyard."""
        s = self.s
        c = s.find(m.card)
        if any(h is c for h in s.me.hand):
            self._take_from_hand(c.uid)
            s.me.spells[s.me.free_spell_zone()] = c
            c.controller = s.active
        c.pos = None                       # face-up while resolving
        text = f"Player {s.active} activated {c.data.name}"
        if m.targets:
            text += " targeting " + " and ".join(self._pub(t) for t in m.targets)
        self._log("activate", card=c.data.name, uid=c.uid, targets=list(m.targets), text=text)
        self.effects[c.data.effect].resolve(self, c, m.targets)
        if s.find_on_field(c.uid):
            self.send_to_graveyard(c, reason="resolved")

    def _flip_summon(self, m: Move):
        c = self.s.find(m.card)
        c.pos_changed = True                                           # R-SUM-04
        self._log("flip_summon", card=c.data.name, uid=c.uid,
                  text=f"Player {c.controller} Flip Summoned {c.data.name} (ATK {c.atk})")
        self.flip_face_up(c, Pos.ATK)
        if self.s.winner is None and self.s.find_on_field(c.uid):
            self._open_window("summon", c.uid)

    def _change_position(self, m: Move):
        c = self.s.find(m.card)
        c.pos = Pos.DEF if c.pos == Pos.ATK else Pos.ATK               # R-POS-01
        c.pos_changed = True
        word = "attack" if c.pos == Pos.ATK else "defense"
        self._log("change_position", card=c.data.name, uid=c.uid,
                  text=f"Player {c.controller} changed {c.data.name} to {word} position")

    def _declare_attack(self, m: Move):
        a = self.s.find(m.card)
        a.attacked = True
        target = m.targets[0] if m.targets else None
        if target is None:
            text = f"Player {a.controller} attacked directly with {a.data.name} (ATK {a.atk})"
        else:
            text = f"Player {a.controller} attacked {self._pub(target)} with {a.data.name} (ATK {a.atk})"
        self._log(m.type.value, card=a.data.name, uid=a.uid, target=target, text=text)
        if not self._open_window("attack", a.uid, target):             # R-TRP-02
            battle.resolve_attack(self, a.uid, target)

    # ------------------------------------------------------------------ windows
    def _open_window(self, event: str, source_uid: int, target_uid: int | None = None) -> bool:
        """Open a window for the non-turn player if they have an eligible Set trap.
        Not logged: the turn player must not learn that the opponent could respond."""
        s = self.s
        if s.winner is not None:
            return False
        s.window = Window(event=event, responder=1 - s.active,
                          source_uid=source_uid, target_uid=target_uid)
        if any(m.type == MT.RESPOND for m in self.legal_moves()):
            return True
        s.window = None
        return False

    def _respond(self, m: Move):
        s = self.s
        t = s.find(m.card)
        t.pos = None                       # face-up while resolving
        text = f"Player {t.controller} activated the trap {t.data.name}"
        if m.targets:
            text += " targeting " + " and ".join(self._pub(x) for x in m.targets)
        self._log("activate_trap", player_responding=t.controller, card=t.data.name,
                  uid=t.uid, targets=list(m.targets), text=text)
        self.effects[t.data.effect].resolve(self, t, m.targets)     # window still open here
        if s.find_on_field(t.uid):
            self.send_to_graveyard(t, reason="resolved")
        self._close_window()

    def _close_window(self):
        """Close the window; a declared attack then resolves (R-TRP-03)."""
        w, self.s.window = self.s.window, None
        if w.event == "attack" and self.s.winner is None:
            battle.resolve_attack(self, w.source_uid, w.target_uid)

    # ------------------------------------------- primitives used by effects (F6)
    def _remove_from_field(self, card):
        for p in self.s.players:
            for zones in (p.monsters, p.spells):
                for i, z in enumerate(zones):
                    if z is card:
                        zones[i] = None
        card.pos, card.controller = None, card.owner
        card.atk_mod = card.def_mod = 0
        card.attacked = card.pos_changed = False
        card.turn_placed = -1

    def destroy(self, card, by_battle: bool = False) -> bool:
        """Destroy a card on the field (R-GY-01). Returns False if Waboku protected it."""
        if by_battle and self.s.players[card.controller].no_battle_destroy:   # R-EFF-13
            self._log("battle_protected", card=card.data.name, uid=card.uid,
                      text=f"Player {card.controller}'s {card.data.name} is not destroyed by battle (Waboku)")
            return False
        name = card.data.name                       # going to the public graveyard
        who = card.controller
        self._remove_from_field(card)
        self.s.players[card.owner].graveyard.append(card)
        self._log("destroy", card=name, uid=card.uid, by_battle=by_battle,
                  text=f"Player {who}'s {name} was destroyed" + (" by battle" if by_battle else ""))
        return True

    def send_to_graveyard(self, card, reason: str):
        """Send a field card to its owner's graveyard without destroying it (tribute, resolved card)."""
        who = card.controller
        self._remove_from_field(card)
        self.s.players[card.owner].graveyard.append(card)
        if reason == "tribute":
            self._log("tribute", card=card.data.name, uid=card.uid,
                      text=f"Player {who}'s {card.data.name} was tributed")

    def damage(self, player: int, amount: int, battle: bool):
        s = self.s
        if s.winner is not None or amount <= 0:
            return
        if battle and s.players[player].no_battle_damage:                    # R-EFF-13
            self._log("damage_prevented", target=player, amount=amount,
                      text=f"Waboku prevents the battle damage to Player {player}")
            return
        s.players[player].lp -= amount
        kind = "battle" if battle else "effect"
        self._log("damage", target=player, amount=amount, battle=battle,
                  text=f"Player {player} took {amount} {kind} damage "
                       f"({s.players[player].lp} LP left)")
        if s.players[player].lp <= 0:                                        # R-GEN-04
            self._end_game(winner=1 - player, reason="lp")

    def heal(self, player: int, amount: int):
        self.s.players[player].lp += amount
        self._log("heal", target=player, amount=amount,
                  text=f"Player {player} gained {amount} LP ({self.s.players[player].lp} LP)")

    def boost(self, card, atk: int = 0, defense: int = 0):
        """Temporary ATK/DEF change until the end of the turn (R-END-01)."""
        card.atk_mod += atk
        card.def_mod += defense
        what = " and ".join(f"{v:+d} {k}" for k, v in (("ATK", atk), ("DEF", defense)) if v)
        self._log("boost", card=card.data.name, uid=card.uid,
                  text=f"Player {card.controller}'s {card.data.name} gains {what} until the end of the turn "
                       f"(now ATK {card.atk} / DEF {card.defense})")

    def special_summon(self, uid: int, controller: int):
        """Special Summon a monster from a graveyard in face-up attack position, no window (R-SUM-05)."""
        s = self.s
        c = s.find(uid)
        s.players[c.owner].graveyard.remove(c)
        pl = s.players[controller]
        pl.monsters[pl.free_monster_zone()] = c
        c.pos, c.turn_placed, c.controller = Pos.ATK, s.turn, controller
        self._log("special_summon", card=c.data.name, uid=c.uid,
                  text=f"Player {controller} Special Summoned {c.data.name} (ATK {c.atk})")

    def return_to_hand(self, card):
        """Return a field card to its owner's hand (R-GY-02)."""
        label = self._pub(card.uid)                 # face-down cards stay unnamed
        self._remove_from_field(card)
        self.s.players[card.owner].hand.append(card)
        self._log("return_to_hand", uid=card.uid, text=f"{label} was returned to the hand")

    def flip_face_up(self, card, pos: Pos):
        """Turn a face-down monster face-up; its FLIP effect resolves at once (R-BAT-04)."""
        card.pos = pos
        self._log("flip", card=card.data.name, uid=card.uid,
                  text=f"Player {card.controller}'s {card.data.name} (ATK {card.atk} / DEF {card.defense}) "
                       "was flipped face-up")
        eff = self.effects.get(card.data.effect) if card.data.effect else None
        if eff is not None and card.data.kind == Kind.MONSTER:     # only flip monsters are scripted
            eff.resolve(self, card, ())

    # ------------------------------------------------------- phases (F3)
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
