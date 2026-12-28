"""Agent v3's facts (src/agent/facts.py): the right words on chosen boards, and in agreement with the
engine on every Main Phase move and every answer in a response window of real games."""
import re

import pytest

from src.agent.battle_bench import decisions
from src.agent.facts import BONUS, PLAYS, fact, is_useless, with_facts
from src.agent.lookup import SEAT_DECK
from src.agent.move_values import clone
from src.agent.outcomes import battle_result
from src.agent.positions import build
from src.engine.battle import resolve_attack
from src.engine.engine import Engine
from src.engine.state import Phase, Pos


def board(hand=(), mine=(), theirs=(), my_st=(), opp_st=(), turn=3, phase="main1", grave=(), before=None,
          opp_hand=(), seat=0):
    """The agent plays Yugi's deck (seat 0) in a Main Phase; the opponent plays Kaiba's. With `before`, it
    is the opponent's turn and this move opens a response window."""
    eng = build({"id": "t", "seat": seat, "turn": turn, "phase": phase,
                 "me": {"hand": list(hand), "monsters": list(mine), "st": list(my_st), "gy": list(grave)},
                 "opp": {"monsters": list(theirs), "st": list(opp_st), "hand": list(opp_hand)},
                 **({"before": before} if before else {})})
    return eng.view(seat), eng.moves_for(seat)


def said(view, moves, kind, name=None, deck="kaiba"):
    return fact(view, next(m for m in moves if m["type"] == kind and name in (None, m["card_name"])), deck)


@pytest.mark.parametrize("theirs, summon, set_", [
    ([], "it is safe for now: the opponent has no face-up monster; it can attack directly this turn, for 1400 LP",
     "it is safe for now: the opponent has no face-up monster; it cannot attack this turn"),
    ([["Ryu-Kishin", "atk"]],                                                    # ATK 1000
     "it is safe for now: no face-up monster of the opponent can destroy it; "
     "it can destroy the opponent's Ryu-Kishin this turn",
     "it is safe for now: no face-up monster of the opponent can destroy it; it cannot attack this turn"),
    ([["Rude Kaiser", "atk"]],                                                   # ATK 1800
     "it is in danger: the opponent's Rude Kaiser (ATK 1800) can destroy it; "
     "it can destroy no monster of the opponent this turn",
     "it is in danger: the opponent's Rude Kaiser (ATK 1800) can destroy it; it cannot attack this turn"),
])
def test_a_monster_from_the_hand(theirs, summon, set_):
    view, moves = board(hand=["Celtic Guardian"], theirs=theirs)                 # ATK 1400, DEF 1200
    assert said(view, moves, "normal_summon") == summon
    assert said(view, moves, "set_monster") == set_


def test_a_face_down_monster_is_counted_in_the_opponents_deck():
    view, moves = board(hand=["Celtic Guardian"], theirs=[["Rude Kaiser", "set"]])
    text = said(view, moves, "normal_summon")
    k, n = map(int, re.search(r"destroys (\d+) of the (\d+) that may be hidden there", text).groups())
    assert 0 < k < n
    assert said(view, moves, "normal_summon", deck=None).endswith("; it can attack a face-down monster this turn")


def test_no_battle_on_the_first_turn_nor_in_main_phase_2():
    for turn, phase in ((1, "main1"), (3, "main2")):
        view, moves = board(hand=["Celtic Guardian"], turn=turn, phase=phase)
        assert said(view, moves, "normal_summon").endswith("; it cannot attack this turn")


def test_the_phase_moves_say_what_the_player_gives_up():
    def stops(**where):
        view, moves = board(**where)
        return [m["description"].split(". Result: ")[1] for m in with_facts(view, moves, "kaiba")
                if m["type"] in ("next_phase", "end_turn")]

    dragon = [["Rude Kaiser", "atk"], ["Ryu-Kishin", "atk"]]                                    # ATK 1800, 1000
    assert stops(hand=["Celtic Guardian"], mine=[["Dark Magician", "atk"], ["Celtic Guardian", "def"]]) == [
        "1 of your monsters can attack; a monster you play after that cannot attack this turn.",
        "you give up your Normal Summon of this turn; 1 of your monsters could attack and will not."]
    assert stops(hand=["Dark Magician"], theirs=dragon) == [                                     # no Tribute for it
        "you have no monster that can attack.",
        "you are in danger: you have no monster and the opponent's Rude Kaiser (ATK 1800) can attack you directly."]
    assert stops(hand=["Celtic Guardian"], theirs=dragon, phase="main2") == [
        "you are in danger: you have no monster and the opponent's Rude Kaiser (ATK 1800) can attack you directly; "
        "you give up your Normal Summon of this turn."]
    assert stops(hand=["Celtic Guardian"], turn=1)[0] == (
        "nothing happens, there is no Battle Phase on the first turn.")
    assert stops(mine=[["Celtic Guardian", "atk"]], phase="main2") == ["the opponent plays."]


def test_the_spells():
    view, moves = board(hand=["Dark Hole", "Fissure"], mine=[["Celtic Guardian", "atk"]],
                        theirs=[["Rude Kaiser", "atk"], ["Ryu-Kishin", "def"]])
    assert said(view, moves, "activate", "Dark Hole") == "it destroys 2 of the opponent's monsters and 1 of yours"
    assert said(view, moves, "activate", "Fissure") == "it destroys the opponent's Ryu-Kishin (ATK 1000)"
    assert said(view, moves, "set_spell_trap", "Dark Hole") == "a Spell does nothing while it is face-down"


def test_the_answers_to_an_attack():
    """The result of the battle after each answer, seen by the player who is attacked."""
    on = lambda trap: {m["target_cards"][0]["name"]: fact(view, m) for m in moves if m["card_name"] == trap}
    view, moves = board(mine=[["Celtic Guardian", "atk"], ["Feral Imp", "def"]],        # ATK 1400, DEF 1400
                        my_st=["Waboku", "Castle Walls", "Two-Pronged Attack"],
                        theirs=[["Rude Kaiser", "atk"]],                                # ATK 1800
                        phase="battle", before={"type": "attack", "target": "Feral Imp"})
    lost = "you lose this battle: your Feral Imp is destroyed"
    assert said(view, moves, "pass") == lost
    assert said(view, moves, "respond", "Waboku") == (
        "your monsters are not destroyed by battle and you lose no LP in battle this turn")
    assert said(view, moves, "respond", "Two-Pronged Attack") == (
        "it destroys 2 of your monsters and 1 of the opponent's; the attack stops")
    assert on("Castle Walls") == {
        "Feral Imp": "you win this battle: the opponent loses 100 LP",                  # DEF 1900
        "Celtic Guardian": f"it does not change this battle: {lost}",
        "Rude Kaiser": f"it does not change this battle: {lost}"}

    view, moves = board(mine=[["Uraby", "atk"]], my_st=["Reinforcements", "Just Desserts"], theirs=[["Great White", "atk"]],
                        phase="battle", before={"type": "attack", "target": "Uraby"}, seat=1)      # 1500, 1600
    lost = "you lose this battle: your Uraby is destroyed and you lose 100 LP"
    assert said(view, moves, "pass") == lost
    assert said(view, moves, "respond", "Just Desserts") == (
        f"the opponent loses 500 LP; it does not change this battle: {lost}")
    assert on("Reinforcements") == {
        "Uraby": "you win this battle: the opponent's Great White is destroyed and the opponent loses 400 LP",
        "Great White": "you lose this battle: your Uraby is destroyed and you lose 600 LP"}


def test_a_set_man_eater_bug_is_flipped_before_the_battle():
    view, moves = board(mine=[["Man-Eater Bug", "set"]], my_st=["Waboku"], theirs=[["Rude Kaiser", "atk"]],
                        phase="battle", before={"type": "attack", "target": "Man-Eater Bug"})
    assert said(view, moves, "pass") == (
        "your Man-Eater Bug is flipped face-up and its effect destroys the opponent's strongest monster")


@pytest.mark.parametrize("mine, hand, best", [
    ([["Celtic Guardian", "atk"]], ["Winged Dragon, Guardian of the Fortress #1"], "none of your monsters"),
    ([["Celtic Guardian", "atk"]], ["Great White"], "your Great White (ATK 1600)"),      # Summoned next turn
    ([["Celtic Guardian", "atk"]], ["Curse of Dragon"], "none of your monsters"),        # needs a Tribute
    ([["Curse of Dragon", "def"]], [], "your Curse of Dragon (ATK 2000)"),
])
def test_the_answers_to_a_summon(mine, hand, best):
    view, moves = board(mine=mine, hand=hand, my_st=["Trap Hole", "Castle Walls"], opp_hand=["Uraby"],
                        before={"type": "normal_summon", "card": "Uraby"})                        # ATK 1500
    assert said(view, moves, "pass") == (
        f"the opponent's Uraby (ATK 1500) stays on the field; {best} can destroy it in battle")
    assert said(view, moves, "respond", "Trap Hole") == (
        f"it destroys the opponent's Uraby (ATK 1500), which {best} can destroy in battle")
    boosts = {m["target_cards"][0]["name"]: fact(view, m) for m in moves if m["card_name"] == "Castle Walls"}
    assert boosts.pop("Uraby") == "the opponent's monster has 500 more DEF until the end of the turn"
    assert set(boosts.values()) == {"there is no battle now, and the 500 more DEF end with this turn"}


def test_after_waboku_the_player_loses_nothing():
    view, moves = board(mine=[["Celtic Guardian", "atk"]], my_st=["Waboku", "Castle Walls"],
                        theirs=[["Rude Kaiser", "atk"]], phase="battle", before={"type": "attack", "target": "Celtic Guardian"})
    view = {**view, "log": ["--- Turn 3: the opponent's turn ---", "You activated the trap Waboku"]}
    assert said(view, moves, "pass") == "nothing happens: no monster is destroyed and no LP are lost"


def test_only_the_moves_of_a_battle_phase_get_no_fact_and_the_moves_are_not_changed():
    view, moves = board(hand=["Celtic Guardian"])
    before = [dict(m) for m in moves]
    shown = with_facts(view, moves, "kaiba")
    assert moves == before
    assert all(b["description"].startswith(a["description"] + ". Result: ") for a, b in zip(moves, shown))
    view, moves = board(mine=[["Celtic Guardian", "atk"]], phase="battle")
    assert with_facts(view, moves, "kaiba") == moves


def useless(view, moves):
    """What is left out: (card, target or Tributes)."""
    names = {c["uid"]: c["name"] for c in view["you"]["monsters"] if c}
    return [(m["card_name"], *(c.get("name", "face-down") for c in m["target_cards"]), *(names[u] for u in m["tributes"]))
            for m in moves if is_useless(view, m, moves)]


def test_a_trap_that_does_not_change_the_battle_for_the_better_is_useless():
    walls = lambda attacked: useless(*board(
        mine=[["Celtic Guardian", "atk"], ["Feral Imp", "def"]], theirs=[["Ryu-Kishin Powered", "atk"]],
        my_st=["Castle Walls", "Waboku"], phase="battle", before={"type": "attack", "target": attacked}))
    everywhere = {("Castle Walls", name) for name in ("Celtic Guardian", "Feral Imp", "Ryu-Kishin Powered")}
    assert set(walls("Celtic Guardian")) == everywhere                            # more DEF, in attack position
    assert set(walls("Feral Imp")) == everywhere - {("Castle Walls", "Feral Imp")}     # DEF 1400, ATK 1600

    view, moves = board(seat=1, mine=[["Battle Ox", "atk"], ["Uraby", "atk"]], theirs=[["X-Saber Anu Piranha", "atk"]],
                        my_st=["Reinforcements", "Just Desserts"], phase="battle",
                        before={"type": "attack", "target": "Battle Ox"})                        # 1800 against 1700
    assert set(useless(view, moves)) == {("Reinforcements", "Uraby"), ("Reinforcements", "X-Saber Anu Piranha")}

    view, moves = board(mine=[["Feral Imp", "def"]], my_st=["Castle Walls", "Trap Hole"],
                        opp_hand=["Ryu-Kishin Powered"], before={"type": "normal_summon"})           # no battle yet
    assert {m["card_name"] for m in moves if not is_useless(view, m, moves)} == {"Trap Hole", None}


def test_a_spell_that_takes_nothing_from_the_opponent_is_useless():
    hand = ["De-Spell", "Mystical Space Typhoon", "Remove Trap", "Dark Hole", "Giant Trunade"]
    own = [("De-Spell", "Trap Hole"), ("Mystical Space Typhoon", "Trap Hole")]
    view, moves = board(seat=1, hand=hand, mine=[["Battle Ox", "atk"]], my_st=["Trap Hole"])
    assert useless(view, moves) == own + [("Dark Hole",), ("Giant Trunade",)]
    view, moves = board(seat=1, hand=hand, theirs=[["Feral Imp", "set"]], my_st=["Trap Hole"], opp_st=["Waboku"])
    assert useless(view, moves) == own


@pytest.mark.parametrize("mine, given_up", [
    ([["Curse of Dragon", "atk"], ["Feral Imp", "atk"]], ["Curse of Dragon"]),         # 2000/1500, 1300/1400
    ([["Curse of Dragon", "def"], ["Feral Imp", "def"]], ["Curse of Dragon"]),
    ([["Curse of Dragon", "def"], ["Feral Imp", "atk"]], []),                          # only the weaker attacks
    ([["Curse of Dragon", "atk"], ["Mystical Elf", "atk"]], []),                       # its DEF is higher
    ([["Curse of Dragon", "atk"], ["Man-Eater Bug", "set"]], []),                      # its effect is to come
    ([["Curse of Dragon", "atk"]], []),
])
def test_a_tribute_is_useless_when_a_weaker_monster_would_do(mine, given_up):
    view, moves = board(hand=["Doma The Angel of Silence"], mine=mine)                         # Level 5
    kinds = [m["type"] for m in moves if is_useless(view, m, moves)]
    assert kinds == ["tribute_summon", "set_monster"] * len(given_up)
    assert [t for _, t in useless(view, moves)] == [g for g in given_up for _ in range(2)]


# ------------------------------------------------------------------- against the engine
def destroyed_by(eng, seat, uid, foe_uid):
    """True if the opponent's monster, in attack position, destroys this card in battle."""
    s = clone(eng.s)
    s.active, s.phase, s.window = 1 - seat, Phase.BATTLE, None
    s.find(foe_uid).pos = Pos.ATK
    e = Engine.from_state(s)
    resolve_attack(e, foe_uid, uid)
    return not any(m.uid == uid for m in s.players[seat].field_monsters())


def check(eng, seat, move, text):
    """Play the move on a copy without the opponent's traps and compare with what the text says."""
    s = clone(eng.s)
    foe = s.players[1 - seat]
    count = lambda p: len(p.field_monsters())
    before = {"opp": count(foe), "own": count(s.players[seat]), "lp": s.players[seat].lp,
              "cards": [[c.uid for c in p.field_spells()] for p in s.players]}
    after = Engine.from_state(s, effects={**eng.effects})
    for t in foe.field_spells():
        t.turn_placed = s.turn                       # a trap Set this turn cannot answer (R-TRP-01)
    after.step(after.legal_moves()[move["index"]])
    uid, kind = move["card"], move["type"]
    if kind == "activate" and move["card_name"] == "Monster Reborn":
        uid = move["targets"][0]

    if m := re.search(r"it destroys (\d+) of the opponent's monsters and (\d+) of yours", text):
        assert (before["opp"] - count(foe), before["own"] - count(s.players[seat])) == tuple(map(int, m.groups()))
        return "dark hole"
    if m := re.match(r"it destroys the opponent's (.+) \(ATK (\d+)\)", text):
        assert foe.graveyard[-1].data.name == m[1] and count(foe) == before["opp"] - 1
        return "fissure"
    if text == "you gain 1000 LP":
        assert s.players[seat].lp == before["lp"] + 1000
        return "heal"
    if kind == "activate" and "graveyard" not in move["description"]:
        gone = [len(b) - len([u for u in b if s.find_on_field(u)]) for b in before["cards"]]
        gone[seat] -= any(c.uid == move["card"] for c in eng.s.players[seat].field_spells())
        if m := re.match(r"(\d+) face-down cards of the opponent and (\d+) of yours", text):
            assert (gone[1 - seat], gone[seat]) == tuple(map(int, m.groups()))
        elif text.startswith("it destroys your own") or text.startswith("nothing, your own"):
            assert gone[seat] == text.startswith("it destroys")
        elif text == "the opponent's face-down card is destroyed":
            assert gone[1 - seat] == 1
        else:
            wanted = "trap" if "is a Trap" in text else "spell"
            hit = eng.s.find(move["targets"][0]).data.kind.value == wanted
            assert gone[1 - seat] == hit
        return "spell on cards"
    if text.startswith("its effect destroys the opponent's strongest"):
        assert count(foe) == before["opp"] - 1
        return "bug"
    if kind in ("next_phase", "end_turn", "set_spell_trap"):
        if m := re.match(r"(\d+) of your monsters can attack", text):
            attackers = {x.card for x in after.legal_moves() if x.type.value in ("attack", "direct_attack")}
            assert len(attackers) == int(m[1])
        elif "no monster that can attack" in text:
            assert not any(x.type.value in ("attack", "direct_attack") for x in after.legal_moves())
        elif "nothing happens" in text:
            assert (s.turn, s.phase) == (1, Phase.MAIN2)
        if "a monster you play after that cannot attack" in text:         # it can be played, after the battle
            after.next_phase()
            assert s.phase == Phase.MAIN2 and any(x.type.value in PLAYS for x in after.legal_moves())
        if m := re.search(r"you have no monster and the opponent's (.+) \(ATK (\d+)\) can attack you directly", text):
            f = next(f for f in foe.field_monsters() if f.data.name == m[1] and f.atk == int(m[2]) and f.face_up)
            f.pos = Pos.ATK                                                # it may have to turn first
            after.next_phase()
            assert any(x.type.value == "direct_attack" and x.card == f.uid for x in after.legal_moves())
            return "end_turn, empty field"
        return kind

    if "if it is attacked, its effect destroys the opponent's strongest monster" in text:
        best = max(foe.field_monsters(), key=lambda f: f.atk, default=None)
        assert best is None or not destroyed_by(after, seat, uid, best.uid)
        return "set bug"

    # a monster: who can destroy it, then what it can attack this turn
    foes = [f for f in foe.field_monsters() if f.face_up]
    killers = [f.data.name for f in foes if destroyed_by(after, seat, uid, f.uid)]
    if m := re.search(r"it is in danger: the opponent's ([^;]+) \(ATK \d+\) can destroy it", text):
        assert m[1] in killers
    else:
        assert "it is safe for now" in text and not killers
        assert ("the opponent has no face-up monster" in text) == (not foes)
    attacks = []
    if s.phase == Phase.MAIN1 and s.turn > 1:
        after.next_phase()
        attacks = [m for m in after.moves_for(seat) if m["card"] == uid and "attack" in m["type"]]
    view = after.view(seat)
    results = {m["target_cards"][0].get("name", "?"): battle_result(view, m) for m in attacks if m["target_cards"]}
    if "cannot attack this turn" in text:
        assert not attacks
    elif "attack directly" in text:
        assert attacks[0]["type"] == "direct_attack" and f"for {attacks[0]['atk']} LP" in text
    elif m := re.search(r"it can destroy the opponent's ([^;]+) this turn", text):
        assert results[m[1]]["opp_destroyed"] and not results[m[1]]["own_destroyed"]
    elif m := re.search(r"it can only destroy the opponent's ([^;]+) together with itself", text):
        assert results[m[1]]["opp_destroyed"] and results[m[1]]["own_destroyed"]
    elif "attack a face-down monster" in text:
        assert {"known": False} in results.values()
    else:
        assert "it can destroy no monster of the opponent this turn" in text
        assert results and not any(r["opp_destroyed"] for r in results.values() if r["known"])
    return kind


def check_answer(eng, seat, move, text):
    """Play the answer on a copy: the window closes, and a declared attack is resolved at once. Compare the
    monsters destroyed and the LP lost with the text."""
    s, w = clone(eng.s), eng.s.window
    me, foe = s.players[seat], s.players[1 - seat]
    count = lambda: [len(p.field_monsters()) for p in (me, foe)] + [p.lp for p in (me, foe)]
    before = count()
    after = Engine.from_state(s, effects={**eng.effects})
    after.step(after.legal_moves()[move["index"]])
    lost = [a - b for a, b in zip(before, count())]

    if "is flipped face-up and its effect" in text:                   # Man-Eater Bug: then the battle goes on
        assert lost[1] >= 1
        return "bug attacked"
    two = "it destroys 2 of your monsters and 1 of the opponent's" in text
    hole = text.startswith("it destroys the opponent's")
    both = "both monsters are destroyed" in text
    told = [2 * two + both + bool(re.search(r"your [^:;]+ is destroyed", text)),
            two + hole + both + bool(re.search(r"the opponent's [^:;]+ is destroyed", text)),
            sum(map(int, re.findall(r"you lose (\d+) LP", text))),
            sum(map(int, re.findall(r"the opponent loses (\d+) LP", text)))]
    assert lost == told, text
    if m := re.search(r"(your (.+) \(ATK (\d+)\)|none of your monsters) can destroy(?: it)? in battle", text):
        source = eng.s.find(w.source_uid)
        assert source.pos == Pos.ATK
        mine = eng.s.players[seat]
        ready = [(c.data.name, c.atk) for c in mine.field_monsters()] + [
            (c.data.name, c.data.atk) for c in mine.hand if c.data.kind.value == "monster" and c.data.level <= 4]
        strong = [c for c in ready if c[1] > source.atk]
        assert ((m[2], int(m[3])) in strong) if m[2] else not strong
    return f"{w.event}: {move['card_name'] or 'no answer'}"


def test_the_answers_agree_with_the_engine_in_every_window_of_real_games():
    checked = {}
    for seed in range(4900, 4936):
        for _k, eng, seat in decisions(seed):
            if eng.s.window is None:
                continue
            view = eng.view(seat)
            for move in eng.moves_for(seat):
                text = fact(view, move)
                assert text, move["description"]
                what = check_answer(eng, seat, move, text)
                checked[what] = checked.get(what, 0) + 1
    print(checked)
    traps = ("Just Desserts", "Reinforcements", "Castle Walls", "Two-Pronged Attack", "no answer")
    assert set(checked) >= {f"{e}: {t}" for e in ("attack", "summon") for t in traps} | {
        "attack: Waboku", "summon: Trap Hole"}, checked


def test_the_useless_moves_bring_nothing_in_the_engine_in_real_games():
    """Played on a copy: a trap leaves the player no better than no answer, a spell takes nothing from the
    opponent, a Tribute leaves a weaker field than another one. And the other way round for the traps: the
    ones that are offered end the battle better than no answer."""
    def play(eng, seat, index):
        s = clone(eng.s)
        after = Engine.from_state(s, effects={**eng.effects})
        after.step(after.legal_moves()[index])
        me, foe = s.players[seat], s.players[1 - seat]
        up = lambda p: sorted(c.uid for c in p.field_monsters())
        return {"lp": me.lp, "mine": up(me), "opp_lp": -foe.lp, "opp": [-u for u in up(foe)],
                "atk": sum(c.atk for c in me.field_monsters()),
                "foe": (foe.lp, up(foe), len(foe.hand), sorted(c.uid for c in foe.field_spells()))}

    seen = {}
    for seed in range(4900, 4936):
        for _k, eng, seat in decisions(seed):
            view, moves = eng.view(seat), eng.moves_for(seat)
            for m in moves:
                left_out = is_useless(view, m, moves)
                if eng.s.window is not None and m["card_name"] in BONUS and eng.s.window.event == "attack":
                    a, b = play(eng, seat, m["index"]), play(eng, seat, moves[-1]["index"])      # the last: no answer
                    better = a["lp"] > b["lp"] or a["opp_lp"] > b["opp_lp"] or len(a["mine"]) > len(b["mine"]) \
                        or len(a["opp"]) < len(b["opp"])
                    assert better != left_out, (seed, m["description"])
                elif left_out and m["type"] == "activate":
                    s = eng.s.players[1 - seat]
                    assert play(eng, seat, m["index"])["foe"] == (
                        s.lp, sorted(c.uid for c in s.field_monsters()), len(s.hand), sorted(c.uid for c in s.field_spells()))
                elif left_out and m["tributes"]:
                    same = [x for x in moves if (x["type"], x["card"]) == (m["type"], m["card"])]
                    mine = play(eng, seat, m["index"])["atk"]
                    assert mine <= max(play(eng, seat, x["index"])["atk"] for x in same if x is not m)
                key = (m["type"], left_out)
                seen[key] = seen.get(key, 0) + 1
    assert all(seen.get((kind, True), 0) >= 5 for kind in ("respond", "activate", "tribute_summon", "set_monster")), seen
    assert not any(left_out for (kind, left_out) in seen if kind in (
        "attack", "direct_attack", "pass", "next_phase", "end_turn", "normal_summon", "flip_summon",
        "change_position", "set_spell_trap")), seen


def test_the_facts_agree_with_the_engine_on_every_main_phase_move_of_real_games():
    checked = {}
    for seed in range(4910, 4918):
        for _k, eng, seat in decisions(seed):
            if eng.s.window is not None or eng.s.phase == Phase.BATTLE:
                continue
            view, deck, moves = eng.view(seat), SEAT_DECK[1 - seat], eng.moves_for(seat)
            for move in moves:
                text = fact(view, move, deck, any(m["type"] in PLAYS for m in moves))
                assert text, move["description"]
                what = check(eng, seat, move, text)
                checked[what] = checked.get(what, 0) + 1
    assert set(checked) >= {"normal_summon", "set_monster", "flip_summon", "change_position", "next_phase",
                            "end_turn", "end_turn, empty field", "set_spell_trap", "dark hole", "fissure", "heal",
                            "spell on cards"}, checked
    assert sum(checked.values()) > 1000, checked
