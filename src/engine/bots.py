"""Reference opponents (F8): RandomBot and ScriptedBot.

Both follow the Player protocol (player.py): choose(view, moves) -> index. They only read
the view and the move dicts, like the LLM agent, so they never see hidden cards.

ScriptedBot is greedy: it looks at the current decision only, with a fixed priority order.

  Response window: activate the first useful trap in TRAP_ORDER (see _trap_ok), otherwise pass.
  Main Phase:      1. activate a useful spell, in SPELL_ORDER (see _spell_ok)
                   2. Flip Summon a flip-effect monster whose effect has something to hit
                   3. summon the monster with the highest ATK (Set it instead if it is a
                      flip-effect monster or if the opponent has a stronger monster)
                   4. Main Phase 1: Flip Summon / switch to attack position a monster that
                      beats every face-up opposing monster
                      Main Phase 2: switch to defense position a monster that would lose
                   5. Set traps (spells stay in hand: they can be activated from there later)
                   6. go to the Battle Phase (Main Phase 1) or end the turn (Main Phase 2)
  Battle Phase:    1. direct attack with the highest ATK
                   2. the winning attack on the strongest monster it can destroy, using the
                      weakest attacker that wins
                   3. attack a face-down monster if ATK > FACE_DOWN_GUESS
                   4. go to Main Phase 2

Run `python -m src.engine.bots --games 200` for the ScriptedBot vs RandomBot sanity check.
"""
import argparse
import random

# Value assumed for an opposing face-down monster (its DEF and ATK are hidden).
FACE_DOWN_GUESS = 1200
FLIP_EFFECTS = ("Man-Eater Bug", "Trap Master")
SPELL_ORDER = ("Dark Hole", "Fissure", "Mystical Space Typhoon", "Remove Trap", "De-Spell",
               "Giant Trunade", "Monster Reborn", "Dian Keto the Cure Master")
TRAP_ORDER = ("Trap Hole", "Waboku", "Reinforcements", "Castle Walls",
              "Two-Pronged Attack", "Just Desserts")


class RandomBot:
    """Uniform over legal moves, but avoids ending the turn 80% of the time (else too weak)."""
    name = "random"

    def __init__(self, seed: int, p_avoid_end: float = 0.8):
        self.rng = random.Random(seed)
        self.p_avoid_end = p_avoid_end

    def choose(self, view: dict, moves: list[dict]) -> int:
        non_end = [m for m in moves if m["type"] != "end_turn"]
        pool = non_end if non_end and self.rng.random() < self.p_avoid_end else moves
        return self.rng.choice(pool)["index"]


# ------------------------------------------------------------------ board helpers
def _cards(zones) -> list[dict]:
    return [c for c in zones if c is not None]


def _value(c: dict) -> int:
    """Rough strength of a monster on the field: ATK, or a guess if face-down and hidden."""
    return FACE_DOWN_GUESS if c.get("face_down") else c["atk"]


def _threat(view: dict) -> int:
    """Highest ATK among the opponent's face-up monsters (0 if none)."""
    return max((c["atk"] for c in _cards(view["opponent"]["monsters"]) if not c.get("face_down")),
               default=0)


def _by_uid(view: dict) -> dict[int, dict]:
    """Every visible card on the field and in my hand, by uid."""
    out = {}
    for side in ("you", "opponent"):
        for zone in ("monsters", "spells_traps"):
            out.update((c["uid"], c) for c in _cards(view[side][zone]))
    out.update((c["uid"], c) for c in view["you"]["hand"])
    return out


def _mine(view: dict) -> set[int]:
    return {c["uid"] for z in ("monsters", "spells_traps") for c in _cards(view["you"][z])}


class ScriptedBot:
    """Greedy heuristics with a fixed, documented priority order (see the module docstring)."""
    name = "scripted"

    def choose(self, view: dict, moves: list[dict]) -> int:
        self._moves = moves
        if view["window"] is not None:
            m = self._respond(view, moves)
        elif view["phase"] == "battle":
            m = self._battle(view, moves)
        else:
            m = self._main(view, moves)
        return (m or self._fallback(moves))["index"]

    @staticmethod
    def _fallback(moves):
        for t in ("pass", "next_phase", "end_turn"):
            for m in moves:
                if m["type"] == t:
                    return m
        return moves[0]

    # -------------------------------------------------------------- response window
    def _respond(self, view, moves):
        ok = [m for m in moves if m["type"] == "respond" and self._trap_ok(view, m)]
        return _first_in_order(ok, TRAP_ORDER, view)

    def _trap_ok(self, view, m) -> bool:
        w, cards = view["window"], _by_uid(view)
        src = cards.get(w["source"])
        tgt = cards.get(w["target"]) if w["target"] is not None else None
        name = m["card_name"]
        if name == "Trap Hole":
            return True
        if name == "Waboku":
            return w["event"] == "attack" and src is not None and _attack_hurts(src, tgt)
        if name == "Reinforcements":       # my monster in attack position loses or ties, +500 wins
            mon = cards.get(m["targets"][0])
            return (w["event"] == "attack" and tgt is not None and mon is tgt
                    and tgt.get("position") == "attack" and tgt["atk"] <= src["atk"] < tgt["atk"] + 500)
        if name == "Castle Walls":         # my monster in defense position dies, +500 DEF saves it
            mon = cards.get(m["targets"][0])
            return (w["event"] == "attack" and tgt is not None and mon is tgt
                    and tgt.get("position") == "defense"
                    and tgt["defense"] < src["atk"] <= tgt["defense"] + 500)
        if name == "Two-Pronged Attack":
            return _two_pronged_ok(view, m)
        if name == "Just Desserts":
            n = len(_cards(view["opponent"]["monsters"]))
            return n >= 2 or 500 * n >= view["opponent"]["lp"]
        return True                        # unknown trap: use it

    # ------------------------------------------------------------------ main phase
    def _main(self, view, moves):
        by = _group(moves)
        main1 = view["phase"] == "main1"
        threat = _threat(view)

        spells = [m for m in by.get("activate", []) if self._spell_ok(view, m)]
        if spells:
            return _first_in_order(spells, SPELL_ORDER, view)

        cards = _by_uid(view)
        for m in by.get("flip_summon", []):
            if m["card_name"] in FLIP_EFFECTS and _flip_effect_useful(view, m["card_name"]):
                return m

        summon = self._summon(view, by, cards, threat)
        if summon:
            return summon

        for m in by.get("flip_summon", []):
            if main1 and m["card_name"] not in FLIP_EFFECTS and m["atk"] > threat:
                return m
        for m in by.get("change_position", []):
            pos = cards[m["card"]].get("position")
            if main1 and pos == "defense" and m["atk"] > threat:
                return m
            if not main1 and pos == "attack" and m["atk"] < threat:
                return m

        for m in by.get("set_spell_trap", []):
            if cards[m["card"]]["kind"] == "trap":
                return m
        return None                        # fallback: next phase, or end turn in Main 2

    def _summon(self, view, by, cards, threat):
        """Best summon by ATK; Set it instead when attack position would be a bad idea."""
        options = list(by.get("normal_summon", []))
        for m in by.get("tribute_summon", []):
            if m["atk"] > max(cards[t]["atk"] for t in m["tributes"]):
                options.append(m)
        sets = [m for m in by.get("set_monster", []) if not m["tributes"]]
        if options:
            best = max(options, key=lambda m: m["atk"])
            if best["card_name"] in FLIP_EFFECTS or (threat > best["atk"] and not best["tributes"]):
                for s in sets:
                    if s["card"] == best["card"]:
                        return s
            return best
        if sets:                           # only Set-able monsters: Set the best defender
            return max(sets, key=lambda m: cards[m["card"]]["defense"])
        return None

    def _spell_ok(self, view, m) -> bool:
        name, tc = m["card_name"], m["target_cards"]
        mine_uids = _mine(view)
        my_mon = _cards(view["you"]["monsters"])
        opp_mon = _cards(view["opponent"]["monsters"])
        if name == "Dark Hole":
            return sum(map(_value, opp_mon)) > sum(c["atk"] for c in my_mon)
        if name in ("Mystical Space Typhoon", "De-Spell"):
            return m["targets"][0] not in mine_uids       # never hit my own cards
        if name == "Giant Trunade":
            mine = len([c for c in _cards(view["you"]["spells_traps"]) if c["uid"] != m["card"]])
            return len(_cards(view["opponent"]["spells_traps"])) > mine
        if name == "Monster Reborn":
            best = max(x["target_cards"][0]["atk"] for x in self._moves
                       if x["type"] == "activate" and x["card"] == m["card"])
            return tc[0]["atk"] == best                   # only the strongest target
        if name == "Dian Keto the Cure Master":
            return view["you"]["lp"] <= 7000
        return True                        # Fissure, Remove Trap, unknown spells

    # ---------------------------------------------------------------- battle phase
    def _battle(self, view, moves):
        by = _group(moves)
        if by.get("direct_attack"):
            return max(by["direct_attack"], key=lambda m: m["atk"])
        attacks = by.get("attack", [])
        wins = [m for m in attacks if m["target_value"] is not None and m["atk"] > m["target_value"]]
        if wins:                           # strongest target first, weakest attacker that wins it
            return max(wins, key=lambda m: (m["target_value"], -m["atk"]))
        blind = [m for m in attacks if m["target_value"] is None and m["atk"] > FACE_DOWN_GUESS]
        if blind:
            return max(blind, key=lambda m: m["atk"])
        return None


# ----------------------------------------------------------------------- helpers
def _group(moves) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for m in moves:
        out.setdefault(m["type"], []).append(m)
    return out


def _first_in_order(moves, order, view):
    """The move whose card comes first in `order`; unknown cards after; best variant per card."""
    if not moves:
        return None
    rank = {n: i for i, n in enumerate(order)}
    first = min(moves, key=lambda m: rank.get(m["card_name"], len(order)))
    same = [m for m in moves if m["card_name"] == first["card_name"]]
    if first["card_name"] == "Two-Pronged Attack":
        return max(same, key=lambda m: _two_pronged_gain(view, m))
    return same[0]


def _attack_hurts(src, tgt) -> bool:
    """Would this attack destroy my monster or cost me at least 1000 LP?"""
    if tgt is None:                                    # direct attack
        return src["atk"] >= 1000
    if tgt.get("position") == "attack":
        return src["atk"] >= tgt["atk"]
    defense = tgt["defense"]                           # my face-down monsters are visible to me
    return src["atk"] > defense


def _two_pronged_gain(view, m) -> int:
    """ATK destroyed on the opponent's side minus ATK destroyed on mine."""
    mine, theirs = m["target_cards"][:2], m["target_cards"][2]
    return _value(theirs) - sum(c["atk"] for c in mine)


def _two_pronged_ok(view, m) -> bool:
    return _two_pronged_gain(view, m) > 0


def _flip_effect_useful(view, name) -> bool:
    if name == "Man-Eater Bug":
        return bool(_cards(view["opponent"]["monsters"]))
    return bool(_cards(view["opponent"]["spells_traps"]))   # Trap Master


# --------------------------------------------------------------------------- CLI
def main():
    from .cards import load_deck
    from .engine import Engine
    from .player import play_game

    ap = argparse.ArgumentParser(description="ScriptedBot vs RandomBot sanity check (F8).")
    ap.add_argument("--games", type=int, default=200)
    args = ap.parse_args()
    decks = (load_deck("data/decks/yugi_playable.json"), load_deck("data/decks/kaiba_playable.json"))

    wins = draws = 0
    for i in range(args.games):
        scripted_seat = i % 2                          # alternate seats and decks
        players = [None, None]
        players[scripted_seat], players[1 - scripted_seat] = ScriptedBot(), RandomBot(seed=i)
        r = play_game(Engine(*decks, seed=i, first=(i // 2) % 2), players)
        wins += r["winner"] == scripted_seat
        draws += r["winner"] is None
    print(f"ScriptedBot won {wins}/{args.games} ({wins / args.games:.1%}), draws: {draws}")


if __name__ == "__main__":
    main()
