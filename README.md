# Yu-Gi-Oh! Duel Agent

A language model plays simplified Yu-Gi-Oh! duels and writes its own searches in two tools:
`check_card` (what is this kind of card?) and `check_rules` (is this allowed?). The project measures
these tools: which retrieval method works best, whether reading the rules makes the answers right, and
whether searching helps the agent to play.

## Results in short

| Question | Answer | Details |
|---|---|---|
| Which method finds the right rule? | Hybrid + re-ranker: MAP@10 **0.835**, against 0.711 for BM25 | [rules](reports/rules_error_analysis.md) |
| Which method finds the right card? | Hybrid + re-ranker: MRR **0.697**, against 0.584 for BM25 | [cards](reports/card_error_analysis.md) |
| Does reading the rules give right answers? | **86 %** of correct answers with RAG, 45 % without | [RAG](reports/rag_evaluation.md) |
| Do the tools help the agent to win? | **No effect seen**: 7 games won out of 30 with tools, 8 without | [ablation](reports/tools_ablation.md) |

The first three are measured on test questions that were not used to choose the settings. The figures are
in [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb), already executed (to run it again:
`pip install notebook`, no key needed).

**Contents:** [Install](#install) · [Retrieval](#retrieval-results) · [RAG](#rag-against-closed-book) ·
[Tools ablation](#the-agent-with-and-without-tools) · [Test sets](#test-sets-and-annotation) ·
[How the agent works](#how-the-agent-works) · [Where things are](#where-things-are)

**Other pages:** [design and measurements of the agent](docs/agent.md) ·
[games, demo page and local agent](docs/games_and_demo.md) · [game engine](docs/engine.md) ·
[contract of the tools](docs/tools_contract.md) · [contract of the engine](docs/engine_contract.md)

## Install

Python 3.12 or 3.13, about 1.5 GB of disk for the packages. No GPU is needed.

```bash
python -m venv .venv
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/export_cards.py                  # card database -> data/cards.json (not in git)
python src/engine/build_decks.py             # original decklists
python -m src.engine.adapt_decks --seed 42   # the two playable decks
python -m pytest -q                          # about 1 min
```

**The language model.** The agent uses `mistral-medium-latest` through the API by default. Copy
`.env.example` to `.env`, write the key in it (it is never committed) and check it with
`python -m src.agent.mistral`. Requests are billed, and error 402 means that the key has no credits: the
free plan does not include the API. Mistral deprecated this model in October 2026 and plans to retire it
on April 30, 2027.

**Without a key**, retrieval, tests and the demo page still work: `--model Qwen/Qwen2.5-1.5B-Instruct` runs
a small model on this computer ([details](docs/games_and_demo.md#the-local-models)).

```bash
python -m src.retrieval.check_rules "how many tributes for a level 7 monster?"   # try a tool
python -m src.agent.duel --yugi human --kaiba llm:tools                          # play against the agent
python -m app.demo                                                               # the demo page
```

## Retrieval results

The two tools are evaluated on their test questions, with settings chosen on dev. Each table goes
from the baseline to the method used by the agent.

**`check_rules`**, 49 questions, 73 rule sections
([results and errors](reports/rules_error_analysis.md)):

| Method | MAP@10 [95 % CI] | nDCG@10 | MRR | Recall@1 | Recall@3 | Recall@5 | ms / question |
|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.711 [0.610, 0.811] | 0.775 | 0.763 | 0.503 | 0.714 | 0.823 | 0.2 |
| Dense (all-MiniLM-L6-v2) | 0.722 [0.638, 0.808] | 0.794 | 0.778 | 0.463 | 0.854 | 0.881 | 4.9 |
| Hybrid (BM25 + dense, RRF) | 0.805 [0.717, 0.887] | 0.853 | 0.836 | 0.565 | 0.854 | 0.908 | 5.1 |
| **Hybrid + re-ranker** (10 candidates) | 0.835 [0.754, 0.911] | 0.877 | 0.872 | 0.636 | 0.833 | 0.898 | 111.8 |

**`check_card`**, 101 queries, index of the two decks
([results and errors](reports/card_error_analysis.md)):

| Method | MRR [95 % CI] | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|---|
| BM25 (baseline) | 0.584 [0.510, 0.664] | 0.360 | 0.633 | 0.780 |
| Dense (bge-small-en-v1.5) | 0.585 [0.507, 0.665] | 0.361 | 0.597 | 0.729 |
| Hybrid (BM25 + dense, RRF) | 0.618 [0.536, 0.698] | 0.360 | 0.639 | 0.827 |
| **Hybrid + re-ranker** (50 candidates) | 0.697 [0.620, 0.771] | 0.422 | 0.738 | 0.864 |

For both tools, the re-ranker is better than BM25 beyond the choice of the queries (paired bootstrap).
Against the hybrid, this is shown for the cards (MRR) but not for the rules.

```bash
python -m src.eval.retrieval --retriever rerank --split dev                       # rules
python -m src.eval.card_retrieval --retriever rerank --split dev --use-pool --decks-only   # cards
python -m src.eval.compare_retrievers                                             # paired differences
```

Every comparison with its interval, and the errors, are in the two reports.

## RAG against closed book

The same 49 rules questions, answered by Mistral Medium with and without `check_rules`, graded by
Mistral Large 4 ([protocol, errors and limits](reports/rag_evaluation.md)):

| Mistral Medium answers | Correct [95 % CI] | Partial | Wrong | Supported by the sections read |
|---|---|---|---|---|
| Without RAG (closed book) | 22/49, 45% [31%, 59%] | 10 | 17 | reads nothing |
| **With RAG** (2 sections found by `check_rules`) | 42/49, 86% [76%, 94%] | 4 | 3 | 48/49 |
| With the labelled sections (upper bound) | 46/49, 94% [86%, 100%] | 3 | 0 | 48/49 |

A human graded 30 of these answers without the grades of the judge: same grade for 26 (Cohen's kappa
0.67), and for all 20 answers written with sections.

```bash
python -m src.eval.rag_faithfulness run --split dev      # needs a Mistral key, requests are billed
python -m src.eval.rag_faithfulness agreement            # judge against human, once the file is graded
```

## The agent with and without tools

**Result for Mistral Medium against the scripted bot** (30 paired games,
[details and analysis of the searches](reports/tools_ablation.md)): 8 games won without tools, 7 with
(McNemar p = 1.0), so no effect is seen. The tools answer most of the agent's queries (the 2 rule sections
contain the answer for 61 questions out of 73), but it mostly asks whether a move of its list of
legal moves is allowed.

```bash
python -m src.eval.agent_queries report     # what the agent searched in its games
```

## Test sets and annotation

Our headline results are retrieval metrics, so we built two labelled test sets ourselves. Both are
frozen in `data/testsets/` (git tag `testsets-v2`); how they are written and labelled is in
[`data/annotation/guidelines.md`](data/annotation/guidelines.md).

| | Card queries (`check_card`) | Rules questions (`check_rules`) |
|---|---|---|
| File | `data/testsets/cards.jsonl` | `data/testsets/rules.jsonl` |
| A query is | What the agent would search mid-duel: "trap that kills a monster as soon as it is summoned" | A rules question a player could ask: "Does Waboku protect me from Just Desserts?" |
| Searched in | The **opponent's whole deck** (`pool`: `kaiba` or `yugi`, the playable 40-card decks) | The sections of [`data/rules/RULES.md`](data/rules/RULES.md), one section = one chunk |
| Label | `relevant_ids`: every card of the pool that answers | `relevant_chunk_ids`: every section that answers, plus a `reference_answer` |
| Written by | Drafted with an LLM (`llm_drafted: true`), reviewed by the team | Gabrielle (`author` field) |
| Size | 150: 49 dev / 101 test; 79 on Kaiba's deck, 71 on Yugi's | 70: 21 dev / 49 test |
| Types | name 15, descriptive 37, attribute 52, functional 46 | 12 topics, from `card_effect` (17) to `graveyard` (2) |
| Relevant items per query | 2.3 cards on average | 1 to 3 sections |

**Design choices.**

- **Complete labels.** A deck has 31 (Yugi) or 37 (Kaiba) different cards, and RULES.md has
  73 sections, so every candidate is judged for every query. No relevant item is missing because
  a retriever did not find it, and the labels do not depend on our retrievers.
- **Labels that survive re-chunking.** Rules labels use the RULES.md section ids (`R-SUM-02`), not
  the ids of one chunking, so the same test set compares every chunking strategy.
- **Judged on the printed card.** A card is relevant if the card document that `check_card`
  returns (stats and card text) answers the query, even where the engine simplifies the effect.
- **BM25 bias control.** Queries must not reuse the wording of their answer. `check` flags
  descriptive card queries that share more than half their words with a relevant card's text, and
  rules questions that copy a 5-word phrase from a relevant section (2 rules questions are
  flagged as warnings and kept as written).
- **Dev and test.** Settings (k, fusion weights, re-ranker depth, chunk size, prompts) are chosen
  on the dev part only; the test part is run once per final setup. The rules split was set before
  any retriever was built; the card split is stratified by query type (`split --seed 42`).

**Commands** (`src/eval/annotation.py`; the card commands need the playable decks, see [Install](#install)):

```bash
python -m src.eval.annotation pool kaiba     # every card of a deck, with id, stats and text
python -m src.eval.annotation check          # validate the card queries and the rules set
python -m src.eval.annotation split --seed 42  # freeze the card queries into data/testsets/cards.jsonl
```

**Limits.** The card queries and their labels were drafted by an LLM: the team reviewed every
entry, attribute and stat-based queries were checked against the card stats by script, and `check`
rejects copied wording, but the same model wrote queries and labels. Alex labelled 30 card
queries again without seeing the labels: Cohen's kappa 0.90 (95 % CI [0.75, 1.00], 1,014 query-card
pairs), same set of cards for 27 queries out of 30. The 3 others are `attribute` (1) and
`functional` (2) queries. This second annotation is not fully independent: Alex took part in the
review of the test set. The rules questions were not labelled twice. Informal check: 16 of
Gabrielle's rules questions had a near-identical twin in an earlier LLM-drafted rules set, and the
relevant sections matched in 15 of 16. (`testsets-v1` held that LLM-drafted rules set of 100
questions; `testsets-v2` replaced it with Gabrielle's.)

## How the agent works

At each decision, the agent reads what its player sees and the numbered legal moves, and returns one
number. The view hides the opponent's hand and face-down cards, and contains **no card effect text**:
this is what the tools are for.

1. **No model when the choice cannot matter.** With one legal move, it is played. With only "go to
   the next phase" and "end your turn", the next phase is played: ending the turn can never be
   better, since the next phase still allows it.
2. **The board as compact text** (`src/agent/render.py`). The view and the moves become plain
   English, about 600 tokens on average in a game, 58 % fewer than the raw JSON. Each move gets a
   label: `0`, `1`, … or `00`, `01`, … from 10 moves on, so that no label is the start of another.
3. **Optional lookups** (`--tools`). The model chooses from a short menu: no lookup,
   `check_card` in one of the two decks, or `check_rules`, with a query it writes, at most 2 times per
   decision. The answer is added to the conversation with its rule ID (for example `[R-EFF-09]`).
4. **Constrained choice.** The answer is always a legal move. Mistral Medium answers through a JSON
   schema that only accepts the legal labels. The local model scores every legal label
   (log P(label | prompt), then a softmax over the legal moves), which also gives probabilities.
5. **Decision log.** One JSON line per decision: the move, the lookups, the
   number of tokens read and the time.

### The tools

The agent calls the team's retrieval systems through `src/agent/tools.py`: `check_card` (hybrid +
cross-encoder re-ranker, on the index of the deck cards) and `check_rules` (re-ranker). The model
writes its own queries: what the opponent's face-down card could be, what in its own deck answers a
threat, a rules question. Reading the text of a named card is a dictionary lookup (`card_text`), not
offered by default (`max_card_options`). Details and measurements: `docs/agent.md` §2, `docs/tools_contract.md`. The tests use
the first temporary backend (`src/agent/lookup.py`, BM25) and load no model; `tests/agent/test_tools.py`
checks the real tools when `data/cards.json` is downloaded.

What the agent reads in the answers:
- `check_card`: for each of the 3 results, `name`, `kind`, `engine` (`scripted`, `vanilla` or
  `normal`) and `rules_id`. For a scripted card, the effect shown to the model is the `RULES.md`
  section of that ID, in full.
- `check_rules`: the `id`, `title` and full `text` of each of the 2 results.

## Where things are

```
src/retrieval/        check_card and check_rules: BM25, dense, hybrid, re-ranker
src/preprocessing/    card documents and rule sections (one section = one chunk)
src/eval/
  retrieval.py              evaluation of check_rules
  card_retrieval.py         evaluation of check_card
  compare_retrievers.py     paired differences between the methods
  rag_faithfulness.py       RAG against closed book, judge, agreement with a human
  agent_queries.py          what the agent searches in its games
  annotation.py             checks, split and kappa of the test sets
  human_review.py           page to annotate by hand
  games.py, winrate.py      series of games, win rates, McNemar test
src/agent/            the agent (details in docs/games_and_demo.md and docs/agent.md)
src/engine/           the game engine and the bots
app/                  the demo page
data/rules/RULES.md   the rules of the game, corpus of check_rules
data/testsets/        the frozen test sets
data/annotation/      guidelines, queries, second annotation, human grades
reports/              results and error analyses
notebooks/            01: exploration of the cards; 02: figures of the results
```

### Files of the agent

```
src/agent/
  agent.py        the player: fast paths, lookups, scoring, decision log
  llm.py          local model: pinned revision, prefix cache, scoring of the labels
  mistral.py      default model: Mistral Medium through the API, same interface
  render.py       view and moves as compact text, move labels
  outcomes.py     agent v2: the result of each attack, written in its move text
  prompts.py      system prompt and few-shot examples (built from the train positions)
  tools.py        the agent's tools: the team's check_card and check_rules, and card texts
  lookup.py       first temporary check_card / check_rules (BM25), used by the tests
  players.py      the agents (v1 and v2), the bots and a human, named by a short spec
  matches.py      series of games between two players, through src/eval/games.py
  duel.py         one duel in the terminal: you against an agent, or two players to watch
  bots.py         random bot
  run_games.py    full games against the random bot (first runs; matches.py replaces it)
  positions.py    builds a benchmark position card by card with the engine
  benchmark.py    decision benchmark: baselines, shuffled orders, bootstrap intervals
  battle_bench.py battle positions from bot games, labelled by the engine (benchmark of v2)
app/demo.py       the demo page's server: the positions, the duel and the model's queue
app/demo.html     the demo page, with app/demo.css (its look), app/scene.js (the table in 3D) and
                  app/demo.js (what happens on it, in both languages)
data/agent_bench/positions.json          51 hand-labelled positions (3 train, 24 dev, 24 test)
data/agent_bench/battle_positions.json   180 battle positions from 600 bot games (60 dev, 120 test)
docs/agent.md                            design, settings, measurements, protocol, results
docs/tools_contract.md                   agent <-> tools contract
tests/agent/                             tests with a fake model (tests/agent/fake_llm.py)
```
