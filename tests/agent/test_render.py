"""The text the LLM reads: complete, compact, and never more than the view."""
from src.engine.cards import CardData, Kind
from src.engine.state import Phase, Pos
from src.agent.positions import Position
from src.agent.render import LETTERS, move_labels, option_labels, render_turn

OX = CardData(1, "Battle Ox", Kind.MONSTER, level=4, atk=1700, defense=1000)
SECRET = CardData(2, "Secret Monster", Kind.MONSTER, level=4, atk=1234, defense=999)
TRAP = CardData(3, "Secret Trap", Kind.TRAP, effect="Trap Hole")


def board():
    b = Position(turn=5, phase=Phase.MAIN1)
    b.hand(OX)
    b.monster(OX, p=0)
    b.monster(SECRET, p=1, pos=Pos.SET)
    b.spell_trap(TRAP, p=1)
    b.hand(SECRET, p=1)
    b.deck(OX, p=0, n=10); b.deck(SECRET, p=1, n=10)
    return b.engine()


def test_hidden_cards_never_rendered():
    eng = board()
    text = render_turn(eng.view(0), eng.moves_for(0))
    assert "Secret" not in text and "1234" not in text
    assert "face-down monster" in text and "face-down card" in text
    assert "1 cards in hand" in text


def test_board_facts_are_rendered():
    eng = board()
    text = render_turn(eng.view(0), eng.moves_for(0))
    assert "Turn 5, Main Phase 1, your turn. You play Yugi. Normal Summon: available." in text
    assert "Battle Ox (L4, ATK 1700/DEF 1000, attack position)" in text
    assert "Legal moves:\n0: " in text


def test_labels_are_padded_and_prefix_free():
    moves = [{"index": i} for i in range(12)]
    labels = move_labels(moves)
    assert labels[0] == "00" and labels[11] == "11"
    assert len({len(x) for x in labels}) == 1
    assert move_labels([{"index": i} for i in range(3)]) == ["0", "1", "2"]


def test_letters_give_one_character_whatever_the_length_of_the_list():
    moves = [{"index": i} for i in range(30)]
    labels = move_labels(moves, letters=True)
    assert labels[0] == "A" and labels[25:28] == ["Z", "a", "b"] and len(set(labels)) == 30
    assert option_labels(len(LETTERS) + 1, letters=True)[0] == "00"        # beyond 52 options: numbers
    eng = board()
    assert "Legal moves:\nA: " in render_turn(eng.view(0), eng.moves_for(0), letters=True)


def test_retry_error_is_shown():
    eng = board()
    view = {**eng.view(0), "error": "Your answer -1 is not a valid move index."}
    assert render_turn(view, eng.moves_for(0)).endswith(
        "Your previous answer was refused: Your answer -1 is not a valid move index.")
