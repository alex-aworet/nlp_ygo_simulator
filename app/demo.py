"""The live demo: a page on this computer where people try the agent during a call.

    python -m app.demo                                       # http://127.0.0.1:8765
    python -m app.demo --players Ana,Ben                     # who votes in the first part
    python -m app.demo --model Qwen/Qwen2.5-0.5B-Instruct    # a smaller model, if memory is short

Two parts, both with the model running live:
1. "Who chooses best?": a battle position is shown, everybody picks a move, then agent v1 and
   agent v2 give theirs, with the probability of each move. The positions are the 60 dev positions
   of src/agent/battle_bench.py, and the engine's labels say which moves were good.
2. "A game against the agent": a whole duel on the team's engine, against v1, v2 or v3. The page shows
   what the player is allowed to see; what the agent thinks is hidden unless asked, because it names its hand.

The duel is played on a table in 3D. Turned over, the table shows the same position as the model gets
it: a text, cut into the model's tokens, and the probability of each number it can answer. For v3, which
is asked of each move alone whether it is the best one, it shows the questions and the probability of each yes.

The page is served by Python's standard library, on this computer only: demo.html (structure),
demo.css (look), scene.js (the table) and demo.js (what happens). It loads nothing from the web.
The first start on a computer downloads the model; after that, the demo needs no network.
"""
import argparse
import itertools
import json
import os
import queue
import random
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from src.agent import battle_bench, lookup
from src.agent.duel import seen_by
from src.agent.llm import REVISIONS
from src.agent.outcomes import battle_result, result_text, verdict_of
from src.agent.players import FINAL_MODEL, V2, V3, make_agent
from src.agent.prompts import judge_question
from src.agent.render import described, move_labels, render_board, render_turn
from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.play import DECKS, NAMES

FILES = {"/": ("demo.html", "text/html"), "/demo.css": ("demo.css", "text/css"),
         "/scene.js": ("scene.js", "text/javascript"), "/demo.js": ("demo.js", "text/javascript")}
LOG_DIR = Path("results/agent_logs/demo")
PREFIX_DIR = Path("results/prefixes")           # what the model has read of its instructions
AGENTS = {"v1": "llm", "v2": V2}                # compared on the positions
OPPONENTS = {**AGENTS, "v3": V3}                # to play against

# The first positions are chosen to show every kind of decision, also the two dev positions that v2
# gets wrong (1053-33 and 1100-68). The other ones follow in a fixed random order.
FIRST = ["1092-80", "1038-75", "1093-14", "1179-41", "1053-33", "1147-65", "1130-104", "1033-47",
         "1100-68", "1059-19", "1166-38", "1195-20"]

WARM_UP, DUEL, POSITION, SPARE = 0, 1, 2, 3        # who gets the model first


# --------------------------------------------------------------------------- texts in French
def card_fr(c: dict, hidden: str = "la carte cachée") -> str:
    if c.get("face_down"):
        return hidden
    if c["kind"] != "monster":
        return c["name"]
    if c.get("position") == "attack":
        return f"{c['name']} (ATK {c['atk']})"
    if c.get("position"):
        return f"{c['name']} (DEF {c['defense']}, en défense)"
    return f"{c['name']} (cimetière)"


def names_fr(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " et " + names[-1]


def move_fr(view: dict, m: dict, hidden: bool = False) -> str:
    """A move in French. With hidden=True it is told to the other player: a card Set face-down is
    not named."""
    # Hidden cards are told apart by their zone, which the engine writes in the English description.
    zones = iter(re.findall(r"face-down (monster|Spell/Trap) in zone (\d)", m["description"]))
    name, targets = m["card_name"], []
    for c in m["target_cards"]:
        kind, zone = next(zones, ("", "?")) if c.get("face_down") else ("", "")
        targets.append(card_fr(c, f"{'le monstre caché' if kind == 'monster' else 'la carte cachée'}"
                                  f" (zone {zone})"))
    on = f" sur {names_fr(targets)}" if targets else ""
    mine = {c["uid"]: c["name"] for c in view["you"]["monsters"] if c}
    tributes = [mine.get(u, "un monstre") for u in m["tributes"]]
    by = f" en sacrifiant {names_fr(tributes)}" if tributes else ""
    match m["type"]:
        case "normal_summon" | "tribute_summon":
            return f"Invoquer {name} (ATK {m['atk']}) en attaque{by}"
        case "set_monster":
            return (f"Poser {'un monstre' if hidden else name} face cachée, en défense"
                    + (f",{by}" if by else ""))
        case "set_spell_trap":
            return f"Poser {'une carte' if hidden else name} face cachée"
        case "flip_summon":
            return f"Retourner {name} (ATK {m['atk']}) en attaque"
        case "change_position":
            return f"Passer {name} en {'défense' if 'to defense' in m['description'] else 'attaque'}"
        case "activate":
            return f"Activer {name}{on}"
        case "attack":
            return f"Attaquer {targets[0]} avec {name} (ATK {m['atk']})"
        case "direct_attack":
            return f"Attaquer directement avec {name} (ATK {m['atk']})"
        case "respond":
            return f"Activer le piège {name}{on}"
        case "pass":
            return "Ne pas répondre"
        case "next_phase":
            to = m["description"].removeprefix("Go to ")
            return "Passer à la " + {"the Battle Phase": "phase de combat", "Main Phase 2":
                                     "phase principale 2"}.get(to, "phase suivante")
        case "end_turn":
            return "Finir le tour"
    return m["description"]


def result_fr(view: dict, m: dict) -> str | None:
    """The result of an attack in French, from the same facts as outcomes.result_text."""
    r = battle_result(view, m)
    if r is None:
        return None
    if not r["known"]:
        return "inconnu : sa défense est cachée"
    parts = []
    if r["opp_destroyed"] and r["own_destroyed"]:
        parts.append("les deux monstres sont détruits")
    elif r["opp_destroyed"]:
        parts.append(f"{m['target_cards'][0]['name']} est détruit")
    elif r["own_destroyed"]:
        parts.append(f"{m['card_name']} est détruit")
    if r["dealt"]:
        parts.append(f"{r['dealt']} LP perdus en face")
    if r["taken"]:
        parts.append(f"{r['taken']} LP perdus par l’attaquant")
    won = r["dealt"] > 0 and r["dealt"] >= view["opponent"]["lp"]
    lost = r["taken"] > 0 and r["taken"] >= view["you"]["lp"]
    verdict = {"you win the duel": "duel gagné", "you lose the duel": "duel perdu",
               "it is a draw": "égalité", "you win this battle": "gagné",
               "you lose this battle": "perdu"}.get(verdict_of(r, won, lost), "rien ne se passe")
    return f"{verdict} : {', '.join(parts)}" if parts else verdict


def for_page(view: dict, moves: list[dict]) -> list[dict]:
    """The moves as the page shows them: both languages, and the cards they concern."""
    return [{"index": m["index"], "type": m["type"], "fr": move_fr(view, m), "en": m["description"],
             "card": m["card"], "targets": m["targets"]} for m in moves]


# --------------------------------------------------------------------------- the model
class Brain:
    """The model and the only thread that uses it.

    A decision reuses the text already read by the model (llm.py, prefix caching), so two decisions
    cannot run at the same time. Requests wait in a queue: the instructions of v1 and v2 are read
    first, then the duel goes before the positions. Those of v3, only used in the duel, are read when
    nobody waits for the model. The first launch keeps them all in PREFIX_DIR, and the next ones load them.
    """

    def __init__(self, load, warm_up: bool = True, fetch=None):
        self.load, self.fetch, self.llm = load, fetch, None
        self.state, self.detail = "loading", ""
        self._tasks, self._order = queue.PriorityQueue(), itertools.count()
        if warm_up:
            for version in OPPONENTS:
                self.ask(WARM_UP if version in AGENTS else SPARE, lambda llm, v=version: self._read_prompt(llm, v))
        threading.Thread(target=self._run, daemon=True).start()

    def ask(self, priority: int, task) -> None:
        self._tasks.put((priority, next(self._order), task))

    def _read_prompt(self, llm, version: str, k: int = 0) -> None:
        """The system prompt and the examples are read once per version, then reused. v3 has two of these
        texts, one for the lists and one for the questions: the second one waits for its turn too."""
        self.state, self.detail = "reading", version
        prefixes = make_agent(OPPONENTS[version], llm=llm).prefixes
        llm.session(prefixes[k])
        if k + 1 < len(prefixes):
            self.ask(SPARE, lambda llm: self._read_prompt(llm, version, k + 1))

    def _received(self, here: float, whole: float | None) -> None:
        """GB of the model that have arrived, and in all when it is known."""
        self.state, self.detail = "downloading", f"{here:.1f}" + (f" / {whole}" if whole else "")

    def _run(self) -> None:
        try:
            if self.fetch:                          # the model is not on this computer yet
                self.fetch(self._received)
                self.state, self.detail = "loading", ""
            self.llm = self.load()
        except Exception as e:                      # shown on the page: most often, not enough memory
            self.state, self.detail = "error", f"{type(e).__name__}: {e}"
            return
        self.state = "ready"
        while True:
            _, _, task = self._tasks.get()
            try:
                try:
                    task(self.llm)
                except (MemoryError, RuntimeError):     # memory can be short for a moment: again
                    task(self.llm)
                self.state, self.detail = "ready", ""
            except Exception as e:
                self.state, self.detail = "error", f"{type(e).__name__}: {e}"


def text_read(agent, view: dict, moves: list[dict]) -> dict:
    """What an agent reads at this decision, whole and cut into the model's tokens.

    v2 and v3 are not offered every move, and the moves that stay are labelled again: `kept` gives, for
    each label of the text, the move of the page. Where v3 has no list, the text is the board, and `asks`
    holds the question on each of these moves.
    """
    c, deck, pieces = agent.config, agent.faced(view), agent.llm.pieces
    kept = agent.offered(view, moves)
    shown = [{**m, "index": j} for j, m in enumerate(kept)]
    if agent.asks_alone(view):
        board = render_board(view, c.log_lines)
        asks = [judge_question(m["description"])
                for m in described(shown, view, c.outcomes, c.verdict, deck, c.facts)]
        read = {"read": "\n\n".join([board, *asks]), "pieces": pieces(board), "asks": [pieces(q) for q in asks]}
    else:
        text = render_turn(view, shown, c.log_lines, c.outcomes, c.verdict, deck, c.facts, c.letters)
        read = {"read": text, "pieces": pieces(text), "labels": move_labels(shown, c.letters)}
    return {**read, "kept": [m["index"] for m in kept]}


def told(agent, view: dict, moves: list[dict]) -> dict:
    """The last decision of an agent, for the page: its answer, how it was made and what it read. `yes` is
    the probability of a yes to each question, when v3 is asked of each move alone."""
    rec = agent.records[-1]
    read = text_read(agent, view, moves) if rec["mode"] == "llm" else {"read": None}
    return {"state": "done", "answer": rec["answer"], "mode": rec["mode"],
            "probs": rec.get("all_probs"), "yes": rec.get("yes"), "masked": rec.get("masked", []),
            "latency_s": rec["latency_s"], **read}


# --------------------------------------------------------------------------- 1. positions
def playlist(seed: int = 0) -> list[dict]:
    positions = {p["id"]: p for p in battle_bench.load("dev")}
    first = [positions.pop(i) for i in FIRST]
    rest = list(positions.values())
    random.Random(seed).shuffle(rest)
    return first + rest


class Positions:
    """The agents start thinking as soon as a position is shown, while people are choosing, and they
    go on with the next one once both answers are in."""

    def __init__(self, brain: Brain):
        self.brain, self.list = brain, playlist()
        self.shown, self.boards, self.answers = None, {}, {}
        self.texts: dict[int, dict] = {}            # what v1 reads: nothing that is not on the table
        self.lock = threading.Lock()

    def board(self, i: int) -> tuple[dict, dict, list[dict]]:
        with self.lock:
            if i not in self.boards:
                _, view, moves = battle_bench.rebuild(self.list[i])
                self.boards[i] = (self.list[i], view, moves)
            return self.boards[i]

    def _think(self, llm, i: int, version: str) -> None:
        if i not in (self.shown, self.shown + 1):   # the page moved on before the model got to it
            self.answers.pop((i, version), None)
            return
        _, view, moves = self.board(i)
        self.answers[i, version] = {"state": "thinking", "since": time.time()}
        if i not in self.texts:
            self.texts[i] = text_read(make_agent(AGENTS["v1"], llm=llm), view, moves)
        try:
            agent = make_agent(AGENTS[version], llm=llm, log_path=LOG_DIR / "positions.jsonl")
            agent.choose(view, moves)
            self.answers[i, version] = told(agent, view, moves)
        except Exception:
            self.answers[i, version] = {"state": "error"}
            raise

    def _start(self, i: int, retry: bool = False) -> None:
        for version in AGENTS:
            job = self.answers.get((i, version))
            if job is None or (retry and job["state"] == "error"):
                self.answers[i, version] = {"state": "waiting"}
                self.brain.ask(POSITION, lambda llm, v=version: self._think(llm, i, v))

    def show(self, i: int) -> dict:
        _, view, moves = self.board(i)
        self.shown = i
        self._start(i, retry=True)
        return {"i": i, "n": len(self.list), "id": self.list[i]["id"], "view": view,
                "moves": for_page(view, moves)}

    def _jobs(self, i: int) -> dict[str, dict]:
        self.shown = i
        self._start(i)                              # dropped if another page showed something else
        jobs = {}
        for version in AGENTS:
            job = dict(self.answers.get((i, version), {"state": "waiting"}))
            if "since" in job:
                job["for_s"] = round(time.time() - job.pop("since"), 1)
            jobs[version] = job
        return jobs

    def progress(self, i: int) -> dict:
        """Where the agents are while people choose. Their answers are not in it, nor the text of v2,
        which tells the result of each attack."""
        jobs = {v: {k: job[k] for k in ("state", "for_s") if k in job}
                for v, job in self._jobs(i).items()}
        return {"i": i, "agents": jobs, "text": self.texts.get(i)}

    def reveal(self, i: int) -> dict:
        pos, view, moves = self.board(i)
        agents = self._jobs(i)
        if all(job["state"] == "done" for job in agents.values()) and i + 1 < len(self.list):
            self._start(i + 1)
        return {"i": i, "good": pos["good"], "kind": pos["kind"], "agents": agents,
                "results": [{"fr": result_fr(view, m), "en": result_text(view, m, verdict=True),
                             "facts": battle_result(view, m)} for m in moves]}


# --------------------------------------------------------------------------- 2. a duel
class Duel:
    """One game: a person against an agent. Seat 0 plays Yugi's deck, seat 1 Kaiba's (play.py)."""
    ids = itertools.count(1)

    def __init__(self, brain: Brain, version: str, human: int, first: int, seed: int):
        self.brain, self.version, self.human, self.seed = brain, version, human, seed
        self.id, self.step, self.closed = next(self.ids), 0, False
        self.engine = Engine(load_deck(DECKS["Yugi"]), load_deck(DECKS["Kaiba"]), seed=seed,
                             first=first)
        self.agent, self.since = None, None
        self.played: list[dict] = []                # the agent's last moves, as the person sees them
        self.thought = None                         # its last use of the model: it names its cards
        self.stopped = False                        # the model failed twice on the same decision
        self.log_path = LOG_DIR / f"duel_{datetime.now():%Y%m%d-%H%M%S}_{version}.jsonl"
        self.lock = threading.Lock()                # the page reads while the agent plays
        self._next()

    def _next(self) -> None:
        if self.engine.s.winner is None and self.engine.decider() != self.human:
            self.since = time.time()
            self.brain.ask(DUEL, self._think)
        else:
            self.since = None

    def _think(self, llm) -> None:
        if self.closed:
            return
        self.stopped = True                         # until this decision is made
        seat = 1 - self.human
        if self.agent is None:
            me, opponent = NAMES[seat].lower(), NAMES[self.human].lower()
            self.agent = make_agent(OPPONENTS[self.version], llm=llm, log_path=self.log_path,
                                    decks={"me": me, "opponent": opponent})
        with self.lock:
            view, moves = self.engine.view(seat), self.engine.moves_for(seat)
        i = self.agent.choose(view, moves)
        rec = told(self.agent, view, moves)
        with self.lock:
            en = seen_by(self.human, self.engine.legal_moves()[i], self.engine.s)
            if rec["mode"] == "llm":
                self.thought = {**rec, "moves": for_page(view, moves)}
            seen = self._step(moves[i], i)
            if moves[i]["type"] != "pass":          # a pass would tell the person of a trap
                sure = rec["yes"] or rec["probs"]
                self.played.append({**seen, "fr": move_fr(view, moves[i], hidden=True), "en": en,
                                    "sure": sure[i] if sure else None, "said_yes": bool(rec["yes"]),
                                    "latency_s": rec["latency_s"]})
            self.stopped = False
            self._next()

    def _step(self, move: dict, index: int) -> dict:
        """Play a move. Returns the cards it concerns and the table after it, as the person sees it;
        `open` tells that an attack still waits for an answer."""
        self.engine.step_index(index)
        self.step += 1
        return {"n": self.step, "type": move["type"], "card": move["card"], "targets": move["targets"],
                "view": self.engine.view(self.human), "open": self.engine.s.window is not None}

    def play(self, step: int, index: int) -> dict:
        with self.lock:
            if step != self.step or self.engine.decider() != self.human:
                raise ValueError("this move is not for the current decision")
            moves = self.engine.moves_for(self.human)
            if not 0 <= index < len(moves):
                raise ValueError(f"no move {index}")
            mine = self._step(moves[index], index)
            if self.engine.s.winner is None and self.engine.decider() != self.human:
                self.played = []                    # the agent's turn to act: a new list
            self._next()
            return mine

    def state(self, thoughts: bool = False) -> dict:
        with self.lock:
            s = self.engine.s
            view = self.engine.view(self.human)
            moves = self.engine.moves_for(self.human)
            return {"id": self.id, "step": self.step, "version": self.version, "seed": self.seed,
                    "human": NAMES[self.human], "agent": NAMES[1 - self.human], "view": view,
                    "moves": for_page(view, moves),
                    "thinking_s": round(time.time() - self.since, 1) if self.since else None,
                    "stopped": self.stopped and self.brain.state == "error",
                    "played": self.played, "thought": self.thought if thoughts else None,
                    "winner": {None: None, -1: "draw", self.human: "human"}.get(s.winner, "agent")}


# --------------------------------------------------------------------------- the page
class Demo:
    """What the page asks for, as plain functions (the HTTP part is below)."""

    def __init__(self, load, model: str, warm_up: bool = True, fetch=None):
        self.brain, self.model = Brain(load, warm_up, fetch), model
        self.positions, self.duel = Positions(self.brain), None

    def get(self, path: str, q: dict) -> dict:
        match path:
            case "/api/status":
                return {"model": self.model, "state": self.brain.state, "detail": self.brain.detail}
            case "/api/cards":
                return lookup.card_catalogue()
            case "/api/position":
                return self.positions.show(int(q.get("i", 0)) % len(self.positions.list))
            case "/api/progress":
                return self.positions.progress(int(q["i"]))
            case "/api/reveal":
                return self.positions.reveal(int(q["i"]))
            case "/api/duel":
                return self.duel.state(q.get("thoughts") == "1") if self.duel else {}
        raise KeyError(path)

    def post(self, path: str, body: dict) -> dict:
        match path:
            case "/api/duel/new":
                if self.duel:
                    self.duel.closed = True
                human = NAMES.index(body["human"])
                first = human if body.get("human_first", True) else 1 - human
                self.duel = Duel(self.brain, body["version"], human, first,
                                 int(body.get("seed") or random.randrange(1, 10_000)))
                return self.duel.state()
            case "/api/duel/move":
                if not self.duel or self.duel.id != body["id"]:
                    raise ValueError("this duel is over")
                mine = self.duel.play(int(body["step"]), int(body["index"]))
                return {**self.duel.state(), "mine": mine}
        raise KeyError(path)


def handler(demo: Demo, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, data, kind: str = "application/json") -> None:
            raw = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _answer(self, make) -> None:
            if self.headers.get("Host") not in hosts:          # only this computer's own page
                return self._send(403, {"error": "open the page from this computer"})
            try:
                self._send(200, make())
            except KeyError as e:
                self._send(404, {"error": f"not found: {e}"})
            except (ValueError, IndexError) as e:
                self._send(400, {"error": str(e)})

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path in FILES:
                name, kind = FILES[url.path]
                return self._send(200, Path(__file__).with_name(name).read_bytes(), kind)
            self._answer(lambda: demo.get(url.path, {k: v[0] for k, v in parse_qs(url.query).items()}))

        def do_POST(self) -> None:
            if self.headers.get("Content-Type") != "application/json":   # another site cannot send it
                return self._send(415, {"error": "JSON only"})
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._answer(lambda: demo.post(urlparse(self.path).path, json.loads(body)))

        def log_message(self, *args) -> None:
            pass

    return Handler


# --------------------------------------------------------------------------- the first start
NO_DECKS = """The playable decks are not built yet (they are not in git). Run once:
  python data/export_cards.py
  python src/engine/build_decks.py
  python -m src.engine.adapt_decks --seed 42
Then start the demo again."""
DOWNLOAD_GB = {"Qwen/Qwen2.5-1.5B-Instruct": 3.1, "Qwen/Qwen2.5-0.5B-Instruct": 1.0}
NEEDED = ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")
GET = ("import sys; from huggingface_hub import snapshot_download; "
       "snapshot_download(sys.argv[1], revision=sys.argv[2] or None)")


def on_this_computer(model: str) -> bool:
    """Is the model in a folder, or in the Hugging Face cache? A file gets its name there only when
    it is complete, so a download that was cut does not count."""
    from huggingface_hub import try_to_load_from_cache
    return Path(model).is_dir() or all(
        isinstance(try_to_load_from_cache(model, name, revision=REVISIONS.get(model)), str)
        for name in NEEDED)


def gigabytes(folder: Path, but: set[Path]) -> float:
    """Size of the files of a folder while they arrive, without the ones in `but`. A folder has a size
    of its own on macOS and Linux: it is not counted."""
    total = 0
    for f in folder.rglob("*"):
        try:
            total += 0 if f in but or f.is_symlink() or f.is_dir() else f.stat().st_size
        except OSError:                             # a temporary file that has just got its name
            pass
    return total / 1e9


def download(model: str, received) -> None:
    """Get the model from Hugging Face. Another process does it, because this one stays offline: once
    the model is here, a slow or missing network cannot stop the demo."""
    from huggingface_hub import constants
    folder = Path(constants.HF_HUB_CACHE) / f"models--{model.replace('/', '--')}"
    left = set(folder.rglob("*.incomplete"))        # by a download that was cut: never used again
    with subprocess.Popen([sys.executable, "-c", GET, model, REVISIONS.get(model) or ""],
                          env={**os.environ, "HF_HUB_OFFLINE": "0"}) as process:
        while process.poll() is None:
            received(gigabytes(folder, left), DOWNLOAD_GB.get(model))
            time.sleep(1)
    if process.returncode:
        raise ConnectionError("the model could not be downloaded, the terminal says why")


def serve(demo: Demo, port: int) -> ThreadingHTTPServer:
    """The server, on 127.0.0.1 only: nobody else on the network can open the page."""
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.RequestHandlerClass = handler(demo, server.server_address[1])
    return server


def in_use(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="The live demo of the agent, on this computer.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default=FINAL_MODEL)
    ap.add_argument("--players", default="", help="names of the people who vote, separated by commas")
    ap.add_argument("--lang", choices=["fr", "en"], default="en", help="language of the page")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    a = ap.parse_args(argv)

    url = f"http://127.0.0.1:{a.port}/?" + urlencode({"lang": a.lang, "players": a.players})
    if in_use(a.port):                  # a second demo would load the model twice
        print(f"Port {a.port} is already used, most likely by the demo: opening {url}\n"
              "For another application on this port, choose another one with --port.")
        if not a.no_browser:
            webbrowser.open(url)
        return
    if not all(Path(path).exists() for path in DECKS.values()):
        raise SystemExit(NO_DECKS)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    first = not on_this_computer(a.model)

    def load():
        from src.agent.llm import LocalLLM
        return LocalLLM(a.model, low_memory=True, prefix_dir=PREFIX_DIR)

    fetch = partial(download, a.model) if first else None
    server = serve(Demo(load, a.model.split("/")[-1], fetch=fetch), a.port)
    print(f"The demo is on {url}\n"
          + ("First start on this computer: the model is downloaded once, the page shows the progress.\n"
             if first else "")
          + "The model takes about a minute to be ready, and a few minutes the first time: it reads its "
            "instructions. Ctrl+C to stop.")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
