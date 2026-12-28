"""The players of a match: the versions of the agent, the two bots, and a human.

A player is named by a short spec, the same in src.agent.matches (many games, for the
evaluation) and src.agent.duel (one game in the terminal, for the demo):

    llm                  the final configuration of the benchmark (docs/agent.md, 6.1):
                         key rules in the system prompt, no lookups
    llm:tools            the same agent, allowed to look up cards and rules
    llm:no-rules         not told the rules, no lookups
    llm:tools,no-rules   not told the rules, but allowed to look them up
    llm:outcomes         agent v2: each attack move shows its result (src/agent/outcomes.py); the
                         option goes with the others (llm:tools,outcomes, ...)
    llm:outcomes,verdict the result starts with its verdict ("you lose this battle: ...")
    llm:outcomes,mask    attacks that can only lose are not offered to the model (docs/agent.md 9.4)
    llm:outcomes,facts   agent v3: Main Phase moves and traps end with what they do (src/agent/facts.py)
    llm:examples         three more solved examples, taken from real games (docs/agent.md 10.2)
    llm:letters          the options are labelled A, B, C... instead of 0, 1, 2...
    llm:judge            no list: each move is judged alone, the most probable "yes" is played
    llm:letters,judge    a list with letters in the Battle Phases, each move judged alone elsewhere
    llm:stay             what can wait for Main Phase 2 is not offered before it: the end of the turn, and
                         the change to defense of a monster that can still attack (docs/agent.md 10.5)
    llm:useful           a move that brings nothing is not offered: a trap that helps the opponent, a spell
                         on one's own card, a stronger Tribute than needed (src/agent/facts.py)
    llm:outcomes,odds    tried for v3 and left out: the monsters that may lie face-down are counted
    llm:orders           tried for v3 and left out: the list is read in two orders (docs/agent.md 10.2)
    scripted, random     Alex's bots (src/engine/bots.py)
    human                you, in the terminal (src.agent.duel only)

The first four agents differ in two things only: what they are told (the rules in the system prompt)
and what they may do (the lookups). The model, the three solved examples and the way a move is
chosen (scoring the legal labels) stay the same, so a difference between two agents comes from
that one change. The others add the options of agents v2 and v3 to them.

Every agent uses Mistral Medium through the API (mistral.py) unless --model says otherwise
(Qwen2.5-1.5B-Instruct is the local model, 6.1). `judge` and `orders` compare probabilities, which the
API does not give: agent v3 plays with the local model. One copy of the model is loaded and shared by
all the agents of a process, so an agent-vs-agent match needs the memory of one model.

The agent knows which deck it plays and which deck it faces (its "hat"): check_card searches the
deck of the card's owner (LLMAgent.decks). It reads its own deck from its own cards, so the same
agent can play Yugi in one game and Kaiba in the next, as the game runner asks.
"""
import re
from dataclasses import dataclass

from .agent import AgentConfig, LLMAgent
from .llm import DEFAULT_MODEL

# The local model of docs/agent.md 6.1. Its results have no model name in their condition, so games
# already played with it are never mixed with those of the default model.
FINAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
V2 = "llm:outcomes,verdict,mask"        # agent v2 as it plays the games (docs/agent.md 9.4)
V3 = V2 + ",facts,examples,letters,judge,stay,useful"                             # agent v3 (10.5)
V3_OPTIONS = ("odds", "facts", "examples", "letters", "orders", "judge", "stay", "useful")
SWITCHES = ("outcomes", "verdict", "mask") + V3_OPTIONS      # the options that AgentConfig has by name
MODIFIERS = {"tools", "no-rules", *SWITCHES}
NEED_OUTCOMES = {"verdict": "a wording of the results", "odds": "the results of the attacks on face-down monsters",
                 "facts": "the results of the other moves"}
BOTS = {"random", "scripted"}


@dataclass(frozen=True)
class Spec:
    kind: str                  # "llm", "random", "scripted" or "human"
    tools: bool = False
    rules: bool = True
    outcomes: bool = False     # agent v2
    verdict: bool = False
    mask: bool = False
    odds: bool = False         # agent v3
    facts: bool = False
    examples: bool = False
    letters: bool = False
    orders: bool = False
    judge: bool = False
    stay: bool = False
    useful: bool = False


def parse(spec: str) -> Spec:
    """'llm:tools,no-rules' -> Spec('llm', tools=True, rules=False)."""
    kind, _, mods = spec.strip().partition(":")
    flags = {m.strip() for m in mods.split(",") if m.strip()}
    if kind not in BOTS | {"llm", "human"}:
        raise ValueError(f"unknown player {spec!r}: use llm, llm:tools, llm:no-rules, "
                         "llm:tools,no-rules, llm:outcomes, scripted, random or human")
    if flags and kind != "llm":
        raise ValueError(f"{spec!r}: only the llm player takes options")
    if flags - MODIFIERS:
        raise ValueError(f"{spec!r}: unknown option(s) {sorted(flags - MODIFIERS)}; "
                         f"options are {sorted(MODIFIERS)}")
    for flag, what in NEED_OUTCOMES.items():
        if flag in flags and "outcomes" not in flags:
            raise ValueError(f"{spec!r}: {flag} is {what}, it needs outcomes")
    for way, no in (("orders", {"tools"}), ("judge", {"tools", "orders"})):
        if way in flags and flags & no:
            raise ValueError(f"{spec!r}: {way} does not go with {' or '.join(sorted(flags & no))}")
    return Spec(kind, tools="tools" in flags, rules="no-rules" not in flags,
                **{f: f in flags for f in SWITCHES})


def model_tag(model_id: str) -> str:
    """'' for the final model, else its size: 'Qwen/Qwen2.5-0.5B-Instruct' -> '0.5b'."""
    if model_id == FINAL_MODEL:
        return ""
    m = re.search(r"(\d+(?:\.\d+)?)[bB]", model_id.split("/")[-1])
    return m.group(1) + "b" if m else model_id.split("/")[-1].lower()


def condition_part(spec: str, model_id: str = FINAL_MODEL) -> str:
    """The player's part of a condition name, as src.eval.winrate reads it.

    llm -> llm_tools-off and llm:tools -> llm_tools-on, the names src/eval/games.py gives the agent,
    so `winrate report` pairs them on its own (McNemar). Not telling the rules adds _rules-off,
    agent v2 adds _outcomes-on (and _verdict-on, _mask-on), agent v3 _odds-on, _facts-on, _examples-on,
    _letters-on, _orders-on, _judge-on, _stay-on and _useful-on; another model than the final one adds its
    size (llm-0.5b_tools-off): results of two models never share a file.
    """
    s = parse(spec)
    if s.kind != "llm":
        return s.kind
    tag = model_tag(model_id)
    return (f"llm{'-' + tag if tag else ''}_tools-{'on' if s.tools else 'off'}"
            + ("" if s.rules else "_rules-off")
            + "".join(f"_{f}-on" for f in SWITCHES if getattr(s, f)))


def label(spec: str) -> str:
    """Short name for the screen: 'llm:tools' -> 'agent with tools'."""
    s = parse(spec)
    if s.kind != "llm":
        return {"random": "random bot", "scripted": "scripted bot", "human": "you"}[s.kind]
    told = "" if s.rules else ", not told the rules"
    name = "agent v3" if any(getattr(s, f) for f in V3_OPTIONS) \
        else "agent v2" if s.outcomes or s.mask else "agent"
    masked = ", no losing attacks" if s.mask else ""
    return f"{name} {'with' if s.tools else 'without'} tools{told}{masked}"


# --------------------------------------------------------------------------- the agent
_MODELS: dict = {}


def shared_llm(model_id: str = DEFAULT_MODEL, threads: int = 6):
    """One loaded copy per model and per process (an agent-vs-agent match loads it once)."""
    if model_id not in _MODELS:
        from .llm import load_llm
        _MODELS[model_id] = load_llm(model_id, threads=threads)
    return _MODELS[model_id]


def trace_of(rec: dict) -> dict:
    """What the game runner stores about one decision of the model (src/eval/games.py, `trace`).

    tool_calls: the lookups made (a "no lookup" answer is not a call); input_tokens: the tokens
    the model read for this decision, the cached system prompt and examples excluded; output_tokens:
    the tokens it wrote (the rules questions; scoring a move label writes nothing).
    """
    calls = [c for c in rec["tool_calls"] if c.get("tool")]
    return {"answer": rec["answer"], "type": rec.get("type"),
            "p": (rec.get("probs") or {}).get(rec["answer"]),
            "tool_calls": calls,
            "input_tokens": rec.get("prompt_tokens") or 0,
            "output_tokens": sum(c.get("generated_tokens", 0) for c in calls)
            + rec.get("generated_tokens", 0),
            "latency_s": rec["latency_s"]}


class MatchAgent:
    """An LLMAgent as the game runner expects a player (src/eval/games.py):
    `name`; `trace`, a dict about the last decision, set only when the model was asked (fast and
    pruned decisions leave it None, so the runner's per-decision means are per model decision);
    `config`, a dict describing the agent, read once at the end of the game."""

    def __init__(self, agent: LLMAgent, spec: str):
        self.agent, self.name, self.trace = agent, spec, None
        self.decks = None

    def choose(self, view: dict, moves: list[dict]) -> int:
        index = self.agent.choose(view, moves)
        rec = self.agent.records[-1]
        self.trace = trace_of(rec) if rec["mode"] == "llm" else None
        self.decks = self.agent.pools(view)
        return index

    @property
    def records(self) -> list:
        return self.agent.records

    @property
    def config(self) -> dict:
        return {"spec": self.name, **self.agent.describe(), "decks": self.decks}


def make_agent(spec: str, llm=None, model_id: str = DEFAULT_MODEL, log_path=None,
               decks: dict | None = None) -> LLMAgent:
    """A fresh LLMAgent for `spec` ('llm', 'llm:tools', ...). `llm` lets a test pass a fake model."""
    s = parse(spec)
    if s.kind != "llm":
        raise ValueError(f"{spec!r} is not an agent")
    return LLMAgent(llm if llm is not None else shared_llm(model_id),
                    AgentConfig(tools=s.tools, rules=s.rules, **{f: getattr(s, f) for f in SWITCHES}),
                    log_path=log_path, name=spec, decks=decks)


def factory(spec: str, llm=None, model_id: str = DEFAULT_MODEL):
    """seed -> player, the form src/eval/games.py asks for (one new player per game)."""
    s = parse(spec)
    if s.kind == "human":
        raise ValueError("a human plays in src.agent.duel, not in a series of games")
    if s.kind in BOTS:
        from src.engine.bots import RandomBot, ScriptedBot
        return (lambda seed: RandomBot(seed)) if s.kind == "random" else (lambda seed: ScriptedBot())
    return lambda seed: MatchAgent(make_agent(spec, llm, model_id), spec)
