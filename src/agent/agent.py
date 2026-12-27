"""The LLM duel agent: a Player (docs/engine_contract.md) backed by a local LLM.

One decision:
1. one legal move only -> play it without calling the model (fast path); only "Go to the next
   phase" and "End your turn" -> go to the next phase (pruning: ending the turn can never be
   better, since the next phase still allows it, so the model is not asked);
2. optional lookups (`tools=True`, tools.py): the model picks from a menu, at most
   max_tool_calls times, and the results are added to the conversation in full:
   - check_card in the opponent's deck, when the opponent has a face-down card: what could it be?
   - check_card in its own deck, when the opponent has a monster: what can answer it?
   - check_rules: a question about the rules;
   - with max_card_options > 0, the text of a card it can name (dictionary lookup, not
     retrieval; off by default, so that "tools" means the two retrieval tools).
   For the three searches the model writes the query itself, in one sentence. check_card searches
   a deck: the agent knows which deck it plays and which deck it faces (its "hat", LLMAgent.decks);
3. the model picks a move: scoring over the legal indices (default) or free generation.
Agent v2 (`outcomes=True`) is the same agent, but each attack move ends with its result, computed
from what the agent sees (outcomes.py): a calculator for the comparison the model fails to make.
`verdict=True` starts each result with its verdict; `mask=True` removes the attacks that can only
lose before anything else (outcomes.losing): the model is offered the other moves, numbered again
from 0, and its answer is turned back into the engine's index.
Every decision is written as one JSON line (results/agent_logs/), for the evaluation and the demo.
"""
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import lookup, tools
from .llm import END, assistant_start, chat_block
from .outcomes import losing
from .prompts import (ASK_MOVE, ASK_MY_CARD_QUERY, ASK_OPP_CARD_QUERY, ASK_RULE_QUESTION,
                      build_prefix, tool_menu_text)
from .render import LOG_LINES, move_labels, render_content_free, render_turn

PHASE_MOVES = {"next_phase", "end_turn", "pass"}
PRUNABLE = {"next_phase", "end_turn"}
NO_LOOKUP = "No lookup: choose a move now"
RULES_OPTION = "check_rules: ask a question about the rules"
OPP_CARD_OPTION = "check_card: search the opponent's deck for what its face-down card could be"
MY_CARD_OPTION = "check_card: search your deck for a card that can answer the opponent's monsters"


@dataclass
class AgentConfig:
    few_shot: bool = True          # 3 solved examples in the prefix
    rules: bool = True             # the key rules in the system prompt (prompts.system_prompt)
    tools: bool = False            # allow check_card / check_rules before the move
    choice: str = "score"          # "score" (constrained) or "generate" (free answer, parsed)
    max_tool_calls: int = 2        # per decision (docs/tools_contract.md)
    max_card_options: int = 0      # card texts (dictionary lookups) offered in the menu; 0: none
    log_lines: int = LOG_LINES     # recent events shown
    card_k: int = 3                # cards returned by a check_card search (tools contract)
    rules_k: int = 2               # rule sections returned by check_rules (tools contract)
    query_tokens: int = 30         # most tokens of a query written by the model
    calibrate: bool = False        # contextual calibration of the move labels (see _decide)
    prune: bool = True             # next_phase without the model when only phase moves are legal
    outcomes: bool = False         # agent v2: each attack shows its result (outcomes.py)
    verdict: bool = False          # agent v2: the result starts with its verdict
    mask: bool = False             # agent v2: attacks that can only lose are not offered


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    z = sum(e)
    return [v / z for v in e]


def parse_index(text: str) -> int:
    """First integer in a generated answer, -1 if there is none (engine contract)."""
    m = re.search(r"\d+", text)
    return int(m.group()) if m else -1


def lookup_candidates(view: dict, moves: list[dict], limit: int) -> list[tuple[str, str]]:
    """Cards whose text is worth reading, as (name, owner): cards in the legal moves (always the
    agent's own), then visible cards in play. Only cards whose effect the engine plays (scripted):
    a monster without effect has nothing to read beyond the stats already shown. owner is "me" or
    "opponent"."""
    catalogue = lookup.card_catalogue()
    names: list[tuple[str, str]] = []

    def add(n, owner):
        if (n and n not in [x for x, _ in names]
                and catalogue.get(n, {}).get("engine") == "scripted"):
            names.append((n, owner))

    for m in moves:
        add(m["card_name"], "me")
    opp = view["opponent"]
    if view.get("window"):
        src = view["window"]["source"]
        for c in opp["monsters"]:
            if c and c.get("uid") == src and not c.get("face_down"):
                add(c["name"], "opponent")
    for c in opp["monsters"] + opp["spells_traps"]:
        if c and not c.get("face_down"):
            add(c["name"], "opponent")
    for c in view["you"]["spells_traps"]:
        if c and not c.get("face_down"):
            add(c["name"], "me")
    return names[:limit]


def own_card_names(view: dict) -> list[str]:
    """Names of the agent's own cards it can see: hand, field and graveyard."""
    you = view["you"]
    return ([c["name"] for c in you["hand"] + you["monsters"] + you["spells_traps"] if c]
            + list(you["graveyard"]))


def card_line(c: dict) -> str:
    """One card as the agent reads it: what the engine does with it, in full. A scripted card is
    given by its R-EFF section (the version of the effect this game plays), the others by a note."""
    if c.get("engine") == "scripted" and c.get("rules_id"):
        sec = next(s for s in lookup.rule_sections() if s["id"] == c["rules_id"])
        return f"[{c['rules_id']}] {c['name']} ({c['kind']}): {sec['text']}"
    if c.get("engine") == "vanilla":
        return f"[R-EFF-20] {c['name']}: its effect is not used in this game, only its stats count."
    if c.get("engine") == "normal":
        return f"{c['name']} ({c['kind']}): no effect, only its stats count."
    return f"{c['name']} ({c['kind']}): {c['text']}"


def card_note(res: dict) -> str:
    if not res["results"]:
        return f"{res['tool']}({res['query']!r}): no card found."
    return "\n".join(card_line(c) for c in res["results"])


def rules_note(res: dict) -> str:
    if not res["results"]:
        return f"check_rules({res['question']!r}): no rule found."
    return "\n".join(f"[{r['id']}] {r['title']}: {r['text']}" for r in res["results"])


def face_down_kind(view: dict):
    """The kind filter for "what could the opponent's face-down card be": "monster" if only
    monsters are face-down, spells and traps if only those, no filter if both; None: no such card."""
    opp = view["opponent"]
    mon = any(c and c.get("face_down") for c in opp["monsters"])
    st = any(c and c.get("face_down") for c in opp["spells_traps"])
    if not (mon or st):
        return None
    return "monster" if not st else (["spell", "trap"] if not mon else "any")


@dataclass
class LLMAgent:
    llm: object
    config: AgentConfig = field(default_factory=AgentConfig)
    log_path: Path | None = None
    name: str = "llm-agent"
    game_id: str = ""
    # The agent's "hat": {"me": "kaiba", "opponent": "yugi"}. check_card searches the deck of the
    # card's owner. None: read from the agent's own cards at each decision (lookup.deck_of), so
    # one agent can change decks between games.
    decks: dict | None = None
    records: list = field(default_factory=list)
    _priors: dict = field(default_factory=dict, repr=False)   # calibration, per label list

    def __post_init__(self):
        if self.config.calibrate and not getattr(self.llm, "gives_probabilities", True):
            raise ValueError("calibration needs a model that gives probabilities")
        self.prefix = build_prefix(self.config.few_shot, self.config.rules, self.config.outcomes,
                                   self.config.verdict)
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)

    def pools(self, view: dict) -> dict:
        """check_card pool for each owner: the two decks, or "all" while the deck is unknown."""
        me = (self.decks or {}).get("me") or lookup.deck_of(own_card_names(view))
        if me is None:
            return {"me": "all", "opponent": "all"}
        return {"me": me, "opponent": lookup.other_deck(me)}

    # ------------------------------------------------------------------ Player
    def choose(self, view: dict, moves: list[dict]) -> int:
        t0 = time.perf_counter()
        rec = {"game": self.game_id, "turn": view["turn"], "phase": view["phase"],
               "seat": view["you_are"], "window": (view.get("window") or {}).get("event"),
               "n_moves": len(moves), "retry": bool(view.get("error")), "tool_calls": []}
        kept = [m for m in moves if not losing(view, m)] if self.config.mask else moves
        if len(kept) < len(moves):
            rec["masked"] = [m["index"] for m in moves if m not in kept]
            offered = [{**m, "index": j} for j, m in enumerate(kept)]
        else:
            offered = moves
        if len(offered) == 1:
            rec.update(mode="fast", answer=offered[0]["index"])
        elif self.config.prune and {m["type"] for m in offered} <= PRUNABLE:
            rec.update(mode="pruned",
                       answer=next(m["index"] for m in offered if m["type"] == "next_phase"))
        else:
            rec.update(mode="llm", **self._decide(view, offered, rec["tool_calls"]))
        if offered is not moves:
            self._unmask(rec, kept, len(moves))
        ans = rec["answer"]
        if 0 <= ans < len(moves):
            rec.update(type=moves[ans]["type"], move=moves[ans]["description"])
        rec["latency_s"] = round(time.perf_counter() - t0, 3)
        self._log(rec)
        return ans

    @staticmethod
    def _unmask(rec: dict, kept: list[dict], n_moves: int) -> None:
        """Answer and probabilities of a masked decision, back to the indices of all the moves
        (a move that was not offered has probability 0)."""
        if 0 <= rec["answer"] < len(kept):
            rec["answer"] = kept[rec["answer"]]["index"]
        if rec.get("probs") is not None:
            rec["probs"] = {kept[j]["index"]: p for j, p in rec["probs"].items()}
        if rec.get("all_probs") is not None:
            full = [0.0] * n_moves
            for j, p in enumerate(rec["all_probs"]):
                full[kept[j]["index"]] = p
            rec["all_probs"] = full

    # ------------------------------------------------------------------ steps
    def _decide(self, view, moves, tool_calls) -> dict:
        cfg = self.config
        sess = self.llm.session(self.prefix)
        board = render_turn(view, moves, cfg.log_lines, cfg.outcomes, cfg.verdict)
        key = any(m["type"] not in PHASE_MOVES for m in moves)
        if cfg.tools and key:
            pending = self._lookups(sess, view, moves, board, tool_calls)
            sess.append(chat_block("user", (pending + "\n" if pending else "") + ASK_MOVE)
                        + assistant_start())
        else:
            sess.append(chat_block("user", board + "\n" + ASK_MOVE) + assistant_start())

        out = {"prompt_tokens": None}
        if cfg.choice == "generate":
            raw = sess.generate(max_new_tokens=6)
            out.update(raw=raw, answer=parse_index(raw), generated_tokens=self.llm.count_tokens(raw))
        else:
            labels = move_labels(moves)
            logp = sess.score(labels)
            if cfg.calibrate:
                logp = [a - b for a, b in zip(logp, self._label_prior(labels))]
            probs = softmax(logp)
            best = max(range(len(moves)), key=lambda i: probs[i])
            top = sorted(range(len(moves)), key=lambda i: -probs[i])[:3]
            out.update(answer=moves[best]["index"])
            if getattr(self.llm, "gives_probabilities", True):       # not through the API (mistral.py)
                out.update(probs={moves[i]["index"]: round(probs[i], 4) for i in top},
                           all_probs=[round(p, 4) for p in probs])
        out["prompt_tokens"] = sess.prefill_tokens
        return out

    def _label_prior(self, labels: list[str]) -> list[float]:
        """log P(label) for a message with no content (contextual calibration).

        Zhao et al. (2021, "Calibrate Before Use") ask the same question with the input replaced by
        "N/A": what the model still prefers then is a bias for a label, not a reading of the input,
        and it is subtracted. Here the board AND the move texts are replaced, because the move texts
        carry the ATK and DEF the decision depends on: only the labels stay. The prior depends on
        the labels only, so it is computed once per label list and reused.
        Call it after scoring: it opens a new session, which ends the current one.
        """
        key = tuple(labels)
        if key not in self._priors:
            cf = self.llm.session(self.prefix)
            cf.append(chat_block("user", render_content_free(labels) + "\n" + ASK_MOVE)
                      + assistant_start())
            self._priors[key] = cf.score(labels)
        return self._priors[key]

    def _menu(self, view: dict, used: set, cards: list) -> list[tuple[str, object]]:
        """The options offered now, as (text, action). Each search is offered once per decision."""
        opts: list[tuple[str, object]] = [(NO_LOOKUP, None)]
        kind = face_down_kind(view)
        if kind is not None and "opp_card" not in used:
            opts.append((OPP_CARD_OPTION, ("opp_card", None if kind == "any" else kind)))
        if any(view["opponent"]["monsters"]) and "my_card" not in used:
            opts.append((MY_CARD_OPTION, ("my_card", None)))
        if "rules" not in used:
            opts.append((RULES_OPTION, ("rules", None)))
        opts += [(f'Read the text of "{n}"', ("text", (n, owner))) for n, owner in cards]
        return opts

    def _ask_query(self, sess, pick: int, ask: str) -> str:
        sess.append(f"{pick}{END}\n" + chat_block("user", ask) + assistant_start())
        query = (sess.generate(max_new_tokens=self.config.query_tokens) or "").strip()
        sess.append(f"{query}{END}\n")
        return query

    def _lookups(self, sess, view, moves, board, tool_calls) -> str:
        """Let the model pick lookups; return the text still to send (last result, if any)."""
        cfg = self.config
        cards = lookup_candidates(view, moves, cfg.max_card_options)
        pools = self.pools(view)
        used: set = set()
        pending = board
        for _ in range(cfg.max_tool_calls):
            options = self._menu(view, used, cards)
            sess.append(chat_block("user", pending + "\n" + tool_menu_text([o for o, _ in options]))
                        + assistant_start())
            scores = sess.score([str(i) for i in range(len(options))], end=len(options) > 10)
            pick = max(range(len(options)), key=lambda i: scores[i])
            action = options[pick][1]
            if action is None:
                sess.append(f"{pick}{END}\n")
                tool_calls.append({"tool": None})
                return ""
            what, arg = action
            t0 = time.perf_counter()
            if what == "rules":
                used.add("rules")
                question = self._ask_query(sess, pick, ASK_RULE_QUESTION)
                res = tools.backend().check_rules(question or "rules", k=cfg.rules_k)
                pending = "Result:\n" + rules_note(res)
                call = {"tool": "check_rules", "option": "rules", "question": question,
                        "empty_query": not question,
                        "results": [r["id"] for r in res["results"]],
                        "scores": [r.get("score") for r in res["results"]],
                        "retriever": res.get("retriever"),
                        "generated_tokens": self.llm.count_tokens(question)}
            elif what in ("opp_card", "my_card"):
                used.add(what)
                owner = "opponent" if what == "opp_card" else "me"
                ask = ASK_OPP_CARD_QUERY if what == "opp_card" else ASK_MY_CARD_QUERY
                query = self._ask_query(sess, pick, ask)
                res = tools.backend().check_card(query or "card", pool=pools[owner], kind=arg,
                                                 k=cfg.card_k)
                pending = "Result:\n" + card_note(res)
                call = {"tool": "check_card", "option": what, "query": query,
                        "empty_query": not query, "pool": res["pool"], "kind": arg,
                        "results": [r["name"] for r in res["results"]],
                        "scores": [r.get("score") for r in res["results"]],
                        "retriever": res.get("retriever"),
                        "generated_tokens": self.llm.count_tokens(query)}
            else:
                name, owner = arg
                cards.remove(arg)
                sess.append(f"{pick}{END}\n")
                res = tools.card_text(name)
                pending = "Result:\n" + card_note(res)
                call = {"tool": "card_text", "option": "text", "query": name, "owner": owner,
                        "results": [r["name"] for r in res["results"]]}
            call["latency_s"] = round(time.perf_counter() - t0, 3)
            tool_calls.append(call)
        return pending

    def _log(self, rec: dict) -> None:
        self.records.append(rec)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def describe(self) -> dict:
        return {"name": self.name, "model": getattr(self.llm, "model_id", "fake"),
                "revision": getattr(self.llm, "revision", None), **asdict(self.config),
                "decks": self.decks}
