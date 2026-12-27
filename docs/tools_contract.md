# Agent ↔ tools contract: `check_card` and `check_rules`

The agent (Dylan) calls two lookup tools during a duel. The retrieval systems behind them are built
by Prudhomme (`check_card`, card retrieval) and Gabrielle (`check_rules`, RAG over
`data/rules/RULES.md`). This page fixes **what the agent sends and what it expects back**, so the
three parts can be built in parallel and plugged together without changes.

The agent calls the real backends through `src/agent/tools.py` (`RetrievalBackend`): Prudhomme's
`CheckCardTool` (re-ranker, on the index of the deck cards, `decks_only=True`) and Gabrielle's
`check_rules` (re-ranker). `src/agent/lookup.py`, the first temporary backend (plain BM25), stays as
`LexicalBackend` for the tests, which load no model.

What changed when the real tools were plugged in:
- the agent's `check_card` queries are **descriptions written by the model** ("a trap that destroys
  an attacking monster"), not card names; reading the text of a named card is a separate dictionary
  lookup (`card_text`, not offered by default), not a call to `check_card`;
- `check_card` also takes `kind` (`"monster"`, `"spell"`, `"trap"` or a list), passed to the
  retriever's metadata filter;
- the agent passes `pool="yugi"` or `"kaiba"`, mapped to the playable decks (`yugi_playable`,
  `kaiba_playable`); `"all"` means the two decks played;
- results are added to the prompt in full (no truncation): 3 cards, 2 rule sections.

## 1. `check_card`

```python
def check_card(query: str, pool: str = "all", k: int = 3, seat: int | None = None) -> dict
```

| Argument | Meaning |
|---|---|
| `query` | A card name (`"Trap Hole"`) or a description of what is wanted (`"destroy a monster that was just summoned"`) |
| `pool` | `"all"` (both decklists), `"yugi"`, `"kaiba"`, `"my_decklist"`, `"opp_decklist"` (the last two need `seat`) |
| `k` | Maximum number of cards returned |
| `seat` | Seat of the player asking (0 Yugi, 1 Kaiba); only used for `my_decklist` / `opp_decklist` |

The agent passes the deck by its name: `pool="yugi"` or `"kaiba"`, the deck of the card's owner.
`my_decklist` / `opp_decklist` assume that seat 0 plays Yugi, which is true in the terminal duel
but not in the game runner (`src/eval/games.py`), where the agent always sits in seat 0 and plays
either deck. So a backend may support them, but the agent does not use them.

Returns:

```json
{
  "tool": "check_card", "query": "Trap Hole", "pool": "all", "match": "exact",
  "results": [
    {"name": "Trap Hole", "kind": "trap", "level": null, "atk": null, "defense": null,
     "decks": ["yugi"], "text": "When your opponent Normal or Flip Summons 1 monster with 1000 or more ATK: ...",
     "engine": "scripted", "rules_id": "R-EFF-09", "score": 1.0}
  ]
}
```

- `match` is `"exact"` when the query is a card name (case-insensitive), else `"search"`.
- `text` is the official card text. `engine` says how the engine plays the card: `scripted` (effect
  coded, simplified version in `rules_id`), `vanilla` (effect ignored, `R-EFF-20`) or `normal`
  (no effect).
- `results` is sorted by decreasing `score`, and empty when nothing matches.

## 2. `check_rules`

```python
def check_rules(question: str, k: int = 2) -> dict
```

Returns the `k` most relevant `###` sections of `RULES.md`, cited by their stable ID:

```json
{
  "tool": "check_rules", "question": "Can Trap Hole respond to a Special Summon?",
  "results": [
    {"id": "R-EFF-09", "title": "Trap Hole (Trap)", "text": "**Effect:** ...", "score": 7.42},
    {"id": "R-SUM-05", "title": "Special Summon", "text": "...", "score": 5.10}
  ]
}
```

An optional `"answer"` field (a generated answer that cites the IDs) can be added by the RAG
backend. The agent reads `results` and ignores fields it does not know.

## 3. Rules the agent follows

- At most **2 tool calls per decision**, and none when the decision has a single legal move or
  only phase moves (`next_phase`, `end_turn`, `pass`).
- The tools only see what the agent passes in; they never receive the hidden part of the game.
- Every call is written to the decision log (`results/agent_logs/*.jsonl`): tool, arguments,
  returned names or IDs, and latency.
- Both tools must answer in under 1 s on a laptop CPU, so that the LLM stays the main cost of a
  decision.
