"""The live demo: both parts through its real server, with a fake model."""
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from app import demo as app
from app.demo import AGENTS, FILES, FIRST, OPPONENTS, POSITION, SPARE, Brain, Demo, playlist, serve, told
from src.agent import value_bench
from src.agent.outcomes import battle_result, losing
from src.agent.players import make_agent
from src.engine.bots import ScriptedBot
from src.engine.state import Pos
from src.eval import games

from .fake_llm import FakeLLM

pytestmark = pytest.mark.skipif(
    not all(Path(p).exists() for p in games.DECK_PATHS.values()),
    reason="playable decks not built (data/decks/*.json are not in git)")


def first_option(texts, options):
    return [2.0 if i == 0 else 0.0 for i in range(len(options))]


def sets_when_possible(texts, options):
    """Sets a card face-down whenever a legal move allows it, else plays the first option."""
    if options == ["yes", "no"]:                    # v3 is asked of each move alone
        return [float(texts[-1].startswith("Move: Set ")), 0.0]
    found = re.findall(r"^(\d+): Set ", texts[-1], re.M)
    return [1.0 if o == (found[0] if found else options[0]) else 0.0 for o in options]


class Page:
    """What the page does: requests to the server."""

    def __init__(self, llm=None):
        self.demo = Demo(lambda: llm or FakeLLM(policy=first_option), "fake", warm_up=False)
        self.server = serve(self.demo, 0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def ask(self, path, body=None, **headers):
        if body is not None:
            headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(self.url + path, headers=headers,
                                         data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(request, timeout=10) as answer:
            text = answer.read().decode("utf-8")
        return json.loads(text) if path.startswith("/api/") else text

    def until(self, path, ready):
        for _ in range(500):
            answer = self.ask(path)
            if ready(answer):
                return answer
            time.sleep(0.01)
        raise AssertionError(f"{path} never became ready: {answer}")


@pytest.fixture
def page():
    p = Page()
    yield p
    p.server.shutdown()


def refused(call) -> int:
    with pytest.raises(urllib.error.HTTPError) as e:
        call()
    return e.value.code


def test_only_the_page_of_this_computer_is_answered(page):
    assert "<!DOCTYPE html>" in page.ask("/")
    assert all(page.ask(path) for path in FILES)
    assert page.server.server_address[0] == "127.0.0.1"
    assert page.until("/api/status", lambda s: s["state"] == "ready")["model"] == "fake"
    assert refused(lambda: page.ask("/api/status", Host="example.com")) == 403
    assert refused(lambda: page.ask("/api/duel/new", {}, **{"Content-Type": "text/plain"})) == 415
    assert refused(lambda: page.ask("/api/other")) == 404


@pytest.mark.parametrize("name", [name for name, _ in FILES.values()])
def test_the_page_loads_nothing_from_the_web(name):
    text = Path("app", name).read_text(encoding="utf-8")
    assert "http://" not in text and "https://" not in text and "innerHTML" not in text


def test_every_dev_position_is_shown_once():
    ids = [p["id"] for p in playlist()]
    assert len(set(ids)) == len(ids) == 60 and ids[:len(FIRST)] == FIRST


def test_no_answer_is_sent_while_people_choose(page):
    page.ask("/api/position?i=0")
    done = page.until("/api/progress?i=0", lambda p: all(a["state"] == "done"
                                                         for a in p["agents"].values()))
    assert all(set(a) <= {"state", "for_s"} for a in done["agents"].values())
    # the text of v1 can be shown: it says nothing that is not on the table, v2's gives the results
    assert "Result:" not in done["text"]["read"]
    assert "".join(done["text"]["pieces"]) == done["text"]["read"]


def test_a_position_and_its_answers(page):
    shown = page.ask("/api/position?i=0")
    assert shown["id"] == FIRST[0] and "good" not in shown        # the answer is not sent before
    assert all(m["fr"] and m["en"] for m in shown["moves"])
    done = page.until("/api/reveal?i=0", lambda r: all(a["state"] == "done"
                                                       for a in r["agents"].values()))
    _, view, moves = page.demo.positions.board(0)
    v1, v2 = done["agents"]["v1"], done["agents"]["v2"]
    losers = [m["index"] for m in moves if losing(view, m)]
    assert losers and v2["masked"] == losers and v1["masked"] == []
    assert v1["answer"] == 0 and v2["answer"] == next(m["index"] for m in moves
                                                      if m["index"] not in losers)
    assert "Result:" in v2["read"] and "Result:" not in v1["read"]
    # v2 reads the moves that the rule left, numbered again: `kept` gives their number on the page
    assert v2["kept"] == [m["index"] for m in moves if m["index"] not in losers]
    assert "".join(v2["pieces"]) == v2["read"]
    for j, k in enumerate(v2["kept"]):
        assert f"\n{j}: {moves[k]['description']}" in v2["read"]
    # what the page plays on the table is what the engine's rules say
    assert [r["facts"] for r in done["results"]] == [battle_result(view, m) for m in moves]
    assert sum(v1["probs"]) == pytest.approx(1, abs=0.01)
    # the next position is prepared while people talk about this one
    page.until("/api/reveal?i=0", lambda r: page.demo.positions.answers.get((1, "v2"), {})
               .get("state") == "done")


def test_two_pages_on_different_positions_both_get_their_answers():
    slow = threading.Event()
    page = Page(FakeLLM(policy=lambda texts, options: slow.wait(5) and first_option(texts, options)))
    for i in (0, 4, 9):                             # 0 and 4 are left before the model gets to them
        page.ask(f"/api/position?i={i}")
    slow.set()
    for i in (4, 9, 0):
        page.until(f"/api/reveal?i={i}", lambda r: all(a["state"] == "done"
                                                       for a in r["agents"].values()))


def hidden_names(duel) -> set[str]:
    """The agent's cards that the person must not know: its hand, its face-down cards, its deck."""
    s, seat = duel.engine.s, 1 - duel.human
    me, it = s.players[duel.human], s.players[seat]
    down = [c for c in it.field_monsters() + it.field_spells() if c.pos is Pos.SET]
    known = {c.data.name for c in me.all_cards() + it.graveyard}
    known |= {c.data.name for c in it.field_monsters() + it.field_spells() if c.face_up}
    return {c.data.name for c in it.hand + it.deck + down} - known


@pytest.mark.parametrize("kind, asked", [("main", True), ("hidden", False), ("window", True)])
@pytest.mark.parametrize("version", list(OPPONENTS))
def test_the_page_shows_what_the_model_was_given(version, kind, asked):
    """In a Main Phase, in a battle and when a trap can answer: v3 has a list in the battle only."""
    for position in [p for p in value_bench.load("dev") if p["kind"] == kind][:12]:
        _, view, moves = value_bench.rebuild(position)
        llm = FakeLLM(policy=sets_when_possible)
        agent = make_agent(OPPONENTS[version], llm=llm)
        agent.choose(view, moves)
        shown = told(agent, view, moves)
        if shown["mode"] != "llm":
            continue
        given = llm.sessions[-1].texts
        assert shown["kept"] == [m["index"] for m in agent.offered(view, moves)] and shown["answer"] in shown["kept"]
        if version == "v3" and asked:
            board, asks = "".join(shown["pieces"]), ["".join(q) for q in shown["asks"]]
            assert shown["read"] == "\n\n".join([board, *asks]) and "labels" not in shown
            assert board in given[0] and len(asks) == len(shown["kept"]) == len(given) - 1
            assert all(ask in text and moves[k]["description"].rstrip(".") in ask
                       for ask, text, k in zip(asks, given[1:], shown["kept"]))
            assert shown["yes"][shown["answer"]] == max(shown["yes"]) > 0
        else:
            assert "".join(shown["pieces"]) == shown["read"] and any(shown["read"] in text for text in given)
            assert all(f"\n{label}: {moves[k]['description'].rstrip('.')}" in shown["read"]
                       for label, k in zip(shown["labels"], shown["kept"], strict=True))
            assert shown["labels"][0] == ("A" if version == "v3" else "0" * len(shown["labels"][0]))
            assert shown["yes"] is None and "asks" not in shown


def test_the_texts_of_v3_are_read_when_nobody_waits():
    read, started, done = [], threading.Event(), threading.Event()

    class Reader(FakeLLM):
        def session(self, prefix):
            read.append(prefix)
            return super().session(prefix)

    brain = Brain(lambda: started.wait(5) and Reader())
    brain.ask(POSITION, lambda llm: read.append("a position"))
    brain.ask(SPARE + 1, lambda llm: done.set())
    started.set()
    assert done.wait(10)
    v1, v2, v3 = (make_agent(spec, llm=FakeLLM()).prefixes for spec in OPPONENTS.values())
    assert read == [*v1, *v2, "a position", *v3] and [len(v1), len(v2), len(v3)] == [1, 1, 2]


@pytest.mark.parametrize("version", list(OPPONENTS))
def test_a_whole_duel_never_shows_a_hidden_card(version):
    """The scripted bot plays in the person's place, until the end."""
    page = Page(FakeLLM(policy=sets_when_possible))
    page.ask("/api/duel/new", {"human": "Kaiba", "version": version, "human_first": False, "seed": 5})
    bot, seen_before, sets, mine = ScriptedBot(), set(), 0, None
    for _ in range(600):
        state = page.until("/api/duel", lambda d: d["winner"] or d["thinking_s"] is None)
        duel = page.demo.duel
        # a card seen earlier in the duel may be named by the log, so it is not a secret any more
        secret = hidden_names(duel) - seen_before
        text = json.dumps([state, mine])            # `mine` is the table right after the last move
        assert not [n for n in secret if json.dumps(n)[1:-1] in text]
        s, it = duel.engine.s, duel.engine.s.players[1 - duel.human]
        seen_before |= {c.data.name for c in it.graveyard + it.field_monsters() + it.field_spells()
                        if c in it.graveyard or c.face_up}
        steps = [p["n"] for p in state["played"]]
        assert steps == sorted(set(steps)) and all(n <= state["step"] for n in steps)
        for p in state["played"]:
            if p["en"].startswith("Set "):
                sets += 1
                assert p["en"] in ("Set a monster face-down in defense position",
                                   "Set a card face-down in the Spell & Trap Zone")
                assert p["fr"].startswith(("Poser un monstre face", "Poser une carte face"))
        if state["winner"]:
            break
        choice = bot.choose(state["view"], duel.engine.moves_for(duel.human))
        mine = page.ask("/api/duel/move", {"id": state["id"], "step": state["step"], "index": choice})["mine"]
        assert mine["n"] == state["step"] + 1 and mine["type"] == state["moves"][choice]["type"]
    assert state["winner"] in ("human", "agent", "draw") and sets
    assert state["thought"] is None and page.ask("/api/duel?thoughts=1")["thought"]["probs"]


def test_a_move_is_refused_when_it_is_not_for_the_current_decision(page):
    state = page.ask("/api/duel/new", {"human": "Yugi", "version": "v1", "human_first": True, "seed": 1})
    move = {"id": state["id"], "step": state["step"], "index": 0}
    assert refused(lambda: page.ask("/api/duel/move", {**move, "step": 7})) == 400
    assert refused(lambda: page.ask("/api/duel/move", {**move, "index": 99})) == 400
    page.ask("/api/duel/new", {"human": "Yugi", "version": "v2", "human_first": True, "seed": 1})
    assert refused(lambda: page.ask("/api/duel/move", move)) == 400                  # the old duel


def test_a_model_that_fails_is_tried_again_then_reported():
    def failing(times):
        left = [times]

        def policy(texts, options):
            if left[0]:
                left[0] -= 1
                raise RuntimeError("not enough memory")
            return first_option(texts, options)
        return Page(FakeLLM(policy=policy))

    once = failing(1)
    once.ask("/api/position?i=0")
    once.until("/api/reveal?i=0", lambda r: r["agents"]["v1"]["state"] == "done")
    for_good = failing(10_000)
    for_good.ask("/api/position?i=0")
    for_good.until("/api/reveal?i=0", lambda r: r["agents"]["v2"]["state"] == "error")
    assert "not enough memory" in for_good.ask("/api/status")["detail"]
    for_good.ask("/api/duel/new", {"human": "Yugi", "version": "v1", "human_first": False, "seed": 1})
    for_good.until("/api/duel", lambda d: d["stopped"])


def test_a_model_that_cannot_load_is_reported():
    def load():
        raise MemoryError("not enough memory")
    brain = Brain(load, warm_up=False)
    for _ in range(500):
        if brain.state == "error":
            break
        time.sleep(0.01)
    assert brain.state == "error" and "MemoryError" in brain.detail


def test_the_first_start_gets_the_model_and_says_how_far_it_is():
    done, arrived = [], threading.Event()

    def fetch(received):
        received(1.234, 3.1)
        done.append("fetch")
        arrived.wait(5)

    def load():
        done.append("load")
        return FakeLLM(policy=first_option)

    first = Demo(load, "fake", warm_up=False, fetch=fetch)

    def until(state):
        for _ in range(500):
            if (answer := first.get("/api/status", {}))["state"] == state:
                return answer
            time.sleep(0.01)
        raise AssertionError(answer)

    assert until("downloading")["detail"] == "1.2 / 3.1"
    arrived.set()
    assert until("ready")["detail"] == "" and done == ["fetch", "load"]
    # the page has a sentence for this, and for a download that fails, in both languages
    texts = Path(app.__file__).with_name("demo.js").read_text(encoding="utf-8")
    assert texts.count("downloading: d =>") == texts.count("notDownloaded: ") == 2


def test_only_a_complete_model_is_on_this_computer(tmp_path, monkeypatch):
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    model, revision = next(iter(app.REVISIONS.items()))
    folder = tmp_path / f"models--{model.replace('/', '--')}"
    assert not app.on_this_computer(model)
    (folder / "blobs").mkdir(parents=True)
    (folder / "blobs" / "abc.incomplete").write_bytes(b"0" * 2000)
    (folder / "snapshots" / revision).mkdir(parents=True)
    (folder / "snapshots" / revision / "config.json").write_text("{}")
    assert not app.on_this_computer(model)                  # the download was cut
    for name in app.NEEDED:
        (folder / "snapshots" / revision / name).write_text("{}")
    assert app.on_this_computer(model)
    assert app.on_this_computer(str(tmp_path))              # --model also takes a folder


def test_the_progress_counts_only_this_download(tmp_path, monkeypatch):
    """Hugging Face never uses again what a download that was cut has left, so it is not counted."""
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    blobs = tmp_path / "models--team--model" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc.1.incomplete").write_bytes(b"0" * 5000)
    monkeypatch.setattr(app, "GET", f"import pathlib, time; pathlib.Path({str(blobs / 'abc.2')!r})"
                                    ".write_bytes(b'0' * 300); time.sleep(1.5)")
    sizes = []
    app.download("team/model", lambda here, whole: sizes.append((round(here * 1e9), whole)))
    assert sizes[-1] == (300, None) and {here for here, _ in sizes} <= {0, 300}


def test_a_download_that_fails_is_reported(tmp_path, monkeypatch):
    """The real download process, sent to an address where nobody answers."""
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    with pytest.raises(ConnectionError, match="could not be downloaded"):
        app.download("team/no-such-model", lambda here, whole: None)


def test_missing_decks_are_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "DECKS", {"Yugi": tmp_path / "a.json", "Kaiba": tmp_path / "b.json"})
    with pytest.raises(SystemExit, match="src.engine.adapt_decks --seed 42"):
        app.main(["--no-browser", "--port=0"])
