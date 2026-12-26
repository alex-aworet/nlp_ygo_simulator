"""The LLM duel agent: a Player (docs/engine_contract.md) backed by a local LLM.

One decision:
1. one legal move only -> play it without calling the model (fast path); only "Go to the next
   phase" and "End your turn" -> go to the next phase (pruning: ending the turn can never be
   better, since the next phase still allows it, so the model is not asked);
2. optional lookups (`tools=True`): the model picks from a menu "no lookup / check_card(X) /
   check_rules", at most MAX_TOOL_CALLS times; results are added to the conversation.
   check_card searches the deck of the card's owner: the agent knows which deck it plays and
   which deck it faces (its "hat", LLMAgent.decks);
3. the model picks a move: scoring over the legal indices (default) or free generation.
Agent v2 (`outcomes=True`) is the same agent, but each attack move ends with its result, computed
from what the agent sees (outcomes.py): a calculator for the comparison the model fails to make.
`verdict=True` starts each result with its verdict; `mask=True` removes the attacks that can only
lose before anything else (outcomes.losing): the model is offered the other moves, numbered again
from 0, and its answer is turned back into the engine's index.
Agent v3 adds options to v2: `odds` counts what may lie face-down instead of "unknown", `facts` ends the
Main Phase moves and the traps with what they do (facts.py), `examples` adds three solved decisions of
real games to the prompt, `letters` labels the options A, B, C..., `orders` has the list read in two
orders, and `judge` asks of each move alone, without a list, whether it is the best one. `letters` and
`judge` together: a list in the Battle Phases, a question for each move everywhere else. `stay` offers in
Main Phase 2 only the two moves that can wait for it and cost something before it: the end of the turn, and
the change to defense of a monster that can still attack (can_wait). `useful` does not offer the moves that
bring nothing, such as a trap that gives 500 ATK to a monster of the opponent (facts.is_useless).
Every decision is written as one JSON line (results/agent_logs/), for the evaluation and the demo.
"""
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import lookup
from .facts import is_useless
from .llm import END, assistant_start, chat_block
from .outcomes import losing
from .prompts import (ASK_RULE_QUESTION, ask_move, build_prefix, judge_prefix, judge_question,
                      tool_menu_text)
from .render import (LIST_TITLE, LOG_LINES, described, move_labels, option_labels, render_board,
                     render_content_free, render_turn)

PHASE_MOVES = {"next_phase", "end_turn", "pass"}
PRUNABLE = {"next_phase", "end_turn"}
EARLY = ("main1", "battle")          # the phases after which another one follows in the same turn
NO_LOOKUP = "No lookup: choose a move now"
RULES_OPTION = "check_rules: ask a question about the rules"


@dataclass
class AgentConfig:
    few_shot: bool = True          # 3 solved examples in the prefix
    rules: bool = True             # the key rules in the system prompt (prompts.system_prompt)
    tools: bool = False            # allow check_card / check_rules before the move
    choice: str = "score"          # "score" (constrained) or "generate" (free answer, parsed)
    max_tool_calls: int = 2        # per decision (docs/tools_contract.md)
    max_card_options: int = 5      # check_card entries in the menu
    log_lines: int = LOG_LINES     # recent events shown
    rule_words: int = 70           # words kept from each returned rule / card text
    calibrate: bool = False        # contextual calibration of the move labels (see _decide)
    prune: bool = True             # next_phase without the model when only phase moves are legal
    outcomes: bool = False         # agent v2: each attack shows its result (outcomes.py)
    verdict: bool = False          # agent v2: the result starts with its verdict
    mask: bool = False             # agent v2: attacks that can only lose are not offered
    odds: bool = False             # agent v3: what may lie face-down is counted (outcomes.py)
    facts: bool = False            # agent v3: Main Phase moves and traps end with what they do (facts.py)
    examples: bool = False         # agent v3: three more solved examples, from real games (prompts.py)
    letters: bool = False          # agent v3: the options are labelled A, B, C..., not 0, 1, 2...
    orders: bool = False           # agent v3: the list is read in two orders (see _in_two_orders)
    judge: bool = False            # agent v3: each move is judged alone (see _judge); with letters too,
                                   # the Battle Phases keep their list
    stay: bool = False             # agent v3: what can wait for Main Phase 2 is not offered before it (can_wait)
    useful: bool = False           # agent v3: a move that brings nothing is not offered (facts.is_useless)


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    z = sum(e)
    return [v / z for v in e]


def parse_index(text: str) -> int:
    """First integer in a generated answer, -1 if there is none (engine contract)."""
    m = re.search(r"\d+", text)
    return int(m.group()) if m else -1


def parse_label(text: str, labels: list[str]) -> int:
    """Place of the first label found in a generated answer (letters), -1 if there is none."""
    found = next((c for c in text if c in labels), None)
    return labels.index(found) if found else -1


def clip_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def can_wait(view: dict, move: dict) -> bool:
    """True for a move that Main Phase 2 will still allow and that gives something up if it is made now:
    - the end of the turn, before Main Phase 2: it gives up all the moves of the next phases;
    - the change of a monster to defense, in Main Phase 1: it gives up its attack. If the monster does not
      attack, Main Phase 2 allows the same change (R-POS-01)."""
    if move["type"] == "end_turn":
        return view["phase"] in EARLY
    return move["type"] == "change_position" and view["phase"] == "main1" and any(
        c and c["uid"] == move["card"] and c["position"] == "attack" for c in view["you"]["monsters"])


def lookup_candidates(view: dict, moves: list[dict], limit: int) -> list[tuple[str, str]]:
    """Cards worth a check_card, as (name, owner): cards in the legal moves (always the agent's
    own), then visible cards in play. owner is "me" or "opponent"."""
    names: list[tuple[str, str]] = []

    def add(n, owner):
        if n and n not in [x for x, _ in names]:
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


def card_note(res: dict, n_words: int) -> str:
    if not res["results"]:
        return f"check_card({res['query']!r}): no card found."
    c = res["results"][0]
    if c["engine"] == "scripted" and c["rules_id"]:
        sec = next(s for s in lookup.rule_sections() if s["id"] == c["rules_id"])
        return f"[{c['rules_id']}] {c['name']} ({c['kind']}): {clip_words(sec['text'], n_words)}"
    if c["engine"] == "vanilla":
        return f"[R-EFF-20] {c['name']}: its effect is not used in this game, only its stats count."
    return f"{c['name']} ({c['kind']}): no effect, only its stats count."


def rules_note(res: dict, n_words: int) -> str:
    if not res["results"]:
        return f"check_rules({res['question']!r}): no rule found."
    return "\n".join(f"[{r['id']}] {r['title']}: {clip_words(r['text'], n_words)}"
                     for r in res["results"])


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
        c = self.config
        if (c.orders or c.judge) and (c.tools or c.choice != "score" or c.orders == c.judge):
            raise ValueError("orders and judge work on scores, one or the other: no lookups, no generation")
        # What the model reads before every decision: once for the lists, once for the questions.
        self.prefix = build_prefix(c.few_shot, c.rules, c.outcomes, c.verdict, c.odds, c.facts, c.letters,
                                   c.examples) if c.letters or not c.judge else None
        self.judge_prefix = judge_prefix(c.rules, c.outcomes, c.verdict, c.odds, c.facts, c.examples) \
            if c.judge else None
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)

    @property
    def prefixes(self) -> list[str]:
        """The texts read once and kept in memory (one, or two when both ways of asking are used)."""
        return [p for p in (self.prefix, self.judge_prefix) if p]

    def asks_alone(self, view: dict) -> bool:
        """True if each move is judged alone in this decision, False if the model reads a list."""
        battle = view["phase"] == "battle" and not view.get("window")
        return self.config.judge and not (self.config.letters and battle)

    def pools(self, view: dict) -> dict:
        """check_card pool for each owner: the two decks, or "all" while the deck is unknown."""
        me = (self.decks or {}).get("me") or lookup.deck_of(own_card_names(view))
        if me is None:
            return {"me": "all", "opponent": "all"}
        return {"me": me, "opponent": lookup.other_deck(me)}

    def faced(self, view: dict) -> str | None:
        """The opponent's deck, for the results of agent v3; None for v1 and v2, or if not known yet."""
        deck = self.pools(view)["opponent"] if self.config.odds else "all"
        return None if deck == "all" else deck

    def offered(self, view: dict, moves: list[dict]) -> list[dict]:
        """The moves that the model may choose: the legal ones, without those that `mask`, `stay` and `useful`
        leave out. A phase move, or no answer in a response window, always remains."""
        c, deck = self.config, self.faced(view)
        return [m for m in moves if not (c.mask and losing(view, m, deck) or c.stay and can_wait(view, m)
                                         or c.useful and is_useless(view, m, moves))]

    # ------------------------------------------------------------------ Player
    def choose(self, view: dict, moves: list[dict]) -> int:
        t0 = time.perf_counter()
        rec = {"game": self.game_id, "turn": view["turn"], "phase": view["phase"],
               "seat": view["you_are"], "window": (view.get("window") or {}).get("event"),
               "n_moves": len(moves), "retry": bool(view.get("error")), "tool_calls": []}
        kept, shown = self.offered(view, moves), moves
        if len(kept) < len(moves):
            rec["masked"] = [m["index"] for m in moves if m not in kept]
            shown = [{**m, "index": j} for j, m in enumerate(kept)]
        if len(shown) == 1:
            rec.update(mode="fast", answer=shown[0]["index"])
        elif self.config.prune and {m["type"] for m in shown} <= PRUNABLE:
            rec.update(mode="pruned",
                       answer=next(m["index"] for m in shown if m["type"] == "next_phase"))
        elif self.config.orders:
            rec.update(mode="llm", **self._in_two_orders(view, shown))
        elif self.asks_alone(view):
            rec.update(mode="llm", **self._judge(view, shown))
        else:
            rec.update(mode="llm", **self._decide(view, shown, rec["tool_calls"]))
        if shown is not moves:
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
        if rec.get("yes"):
            given = dict(zip((m["index"] for m in kept), rec["yes"]))
            rec["yes"] = [given.get(i, 0.0) for i in range(n_moves)]
        if rec.get("answers"):
            rec["answers"] = [kept[j]["index"] for j in rec["answers"]]
        if rec.get("probs") is not None:
            rec["probs"] = {kept[j]["index"]: p for j, p in rec["probs"].items()}
        if rec.get("all_probs") is not None:
            full = [0.0] * n_moves
            for j, p in enumerate(rec["all_probs"]):
                full[kept[j]["index"]] = p
            rec["all_probs"] = full

    # ------------------------------------------------------------------ steps
    def _render(self, view, moves) -> str:
        cfg = self.config
        return render_turn(view, moves, cfg.log_lines, cfg.outcomes, cfg.verdict, self.faced(view),
                           cfg.facts, cfg.letters)

    def _in_two_orders(self, view, moves) -> dict:
        """The decision without a preference for a place in the list: the model reads the moves in the
        engine's order, then backwards (the phase moves stay last), and the two probabilities of each
        move are averaged. The board is the same text both times, so it is read once. With a single move
        besides the phase moves, the two orders are the same: one reading is enough."""
        cfg = self.config
        ask, labels = ask_move(cfg.letters), option_labels(len(moves), cfg.letters)
        place = {i: i for i in range(len(moves))}
        acts = [i for i, m in enumerate(moves) if m["type"] not in PHASE_MOVES]
        place.update(zip(acts, reversed(acts)))                  # its own inverse
        sess, start, read = self.llm.session(self.prefix), None, []
        there, back = list(range(len(moves))), [place[i] for i in range(len(moves))]
        for order in [there] if there == back else [there, back]:
            shown = [{**moves[i], "index": j} for j, i in enumerate(order)]
            text = chat_block("user", self._render(view, shown) + "\n" + ask) + assistant_start()
            cut = text.index(LIST_TITLE) + len(LIST_TITLE)
            if start is None:
                sess.append(text[:cut])
                start = sess.length
            sess.rewind(start)
            sess.append(text[cut:])
            read.append(softmax(sess.score(labels)))
        read = [read[0], read[-1]]
        probs = [(read[0][i] + read[1][place[i]]) / 2 for i in range(len(moves))]
        top = sorted(range(len(moves)), key=lambda i: -probs[i])[:3]
        best = [max(range(len(moves)), key=lambda i: p[i]) for p in read]
        return {"answer": moves[top[0]]["index"], "all_probs": [round(p, 4) for p in probs],
                "probs": {moves[i]["index"]: round(probs[i], 4) for i in top},
                "answers": [moves[best[0]]["index"], moves[place[best[1]]]["index"]],
                "prompt_tokens": sess.prefill_tokens}

    def _judge(self, view, moves) -> dict:
        """The decision without a list: after the board, the model is asked of each move alone whether it
        is the best one. The move whose "yes" is the most probable against "no" is played, so no move has
        a place before the others. The probabilities are a softmax of the differences."""
        cfg = self.config
        sess = self.llm.session(self.judge_prefix)
        board = render_board(view, cfg.log_lines) + (
            f"\nYour previous answer was refused: {view['error']}" if view.get("error") else "")
        opening = chat_block("user", board + "\n")
        sess.append(opening[:-len(END) - 1])                         # the message goes on with the question
        said = described(moves, view, cfg.outcomes, cfg.verdict, self.faced(view), cfg.facts)
        asked = [judge_question(m["description"]) + f"{END}\n" + assistant_start() for m in said]
        scores = [yes - no for yes, no in sess.score_each(asked, ["yes", "no"])]
        probs = softmax(scores)
        top = sorted(range(len(moves)), key=lambda i: -probs[i])[:3]
        return {"answer": moves[top[0]]["index"], "all_probs": [round(p, 4) for p in probs],
                "probs": {moves[i]["index"]: round(probs[i], 4) for i in top},
                "yes": [round(1 / (1 + math.exp(-s)), 4) for s in scores],
                "prompt_tokens": sess.prefill_tokens}

    def _decide(self, view, moves, tool_calls) -> dict:
        cfg = self.config
        sess = self.llm.session(self.prefix)
        board = self._render(view, moves)
        ask, labels = ask_move(cfg.letters), move_labels(moves, cfg.letters)
        key = any(m["type"] not in PHASE_MOVES for m in moves)
        if cfg.tools and key:
            pending = self._lookups(sess, view, moves, board, tool_calls)
            sess.append(chat_block("user", (pending + "\n" if pending else "") + ask)
                        + assistant_start())
        else:
            sess.append(chat_block("user", board + "\n" + ask) + assistant_start())

        out = {"prompt_tokens": None}
        if cfg.choice == "generate":
            raw = sess.generate(max_new_tokens=6)
            out.update(raw=raw, answer=parse_label(raw, labels) if cfg.letters else parse_index(raw),
                       generated_tokens=self.llm.count_tokens(raw))
        else:
            logp = sess.score(labels)
            if cfg.calibrate:
                logp = [a - b for a, b in zip(logp, self._label_prior(labels))]
            probs = softmax(logp)
            best = max(range(len(moves)), key=lambda i: probs[i])
            top = sorted(range(len(moves)), key=lambda i: -probs[i])[:3]
            out.update(answer=moves[best]["index"],
                       probs={moves[i]["index"]: round(probs[i], 4) for i in top},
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
            cf.append(chat_block("user", render_content_free(labels) + "\n" + ask_move(self.config.letters))
                      + assistant_start())
            self._priors[key] = cf.score(labels)
        return self._priors[key]

    def _lookups(self, sess, view, moves, board, tool_calls) -> str:
        """Let the model pick lookups; return the text still to send (last result, if any)."""
        cfg = self.config
        cards = lookup_candidates(view, moves, cfg.max_card_options)
        pools = self.pools(view)
        pending = board
        for _ in range(cfg.max_tool_calls):
            options = [NO_LOOKUP] + [f'check_card("{n}")' for n, _ in cards] + [RULES_OPTION]
            sess.append(chat_block("user", pending + "\n" + tool_menu_text(options, cfg.letters))
                        + assistant_start())
            labels = option_labels(len(options), cfg.letters)
            scores = sess.score(labels)
            pick = max(range(len(options)), key=lambda i: scores[i])
            t0 = time.perf_counter()
            if pick == 0:
                sess.append(f"{labels[0]}{END}\n")
                tool_calls.append({"tool": None})
                return ""
            if options[pick] == RULES_OPTION:
                sess.append(f"{labels[pick]}{END}\n" + chat_block("user", ASK_RULE_QUESTION)
                            + assistant_start())
                question = sess.generate(max_new_tokens=30) or "rules"
                res = lookup.check_rules(question)
                sess.append(f"{question}{END}\n")
                pending = "Result:\n" + rules_note(res, cfg.rule_words)
                call = {"tool": "check_rules", "question": question,
                        "results": [r["id"] for r in res["results"]],
                        "generated_tokens": self.llm.count_tokens(question)}
            else:
                name, owner = cards.pop(pick - 1)
                res = lookup.check_card(name, pool=pools[owner])
                if res["match"] != "exact":   # a card outside its owner's decklist (a test
                    res = lookup.check_card(name)  # position can mix decks): its name is public
                sess.append(f"{labels[pick]}{END}\n")
                pending = "Result:\n" + card_note(res, cfg.rule_words)
                call = {"tool": "check_card", "query": name, "pool": res["pool"],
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
