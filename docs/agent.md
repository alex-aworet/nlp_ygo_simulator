# The LLM duel agent

Code: `src/agent/`. Tests: `tests/agent/` (a fake LLM, no download needed). Contract with the
engine: `docs/engine_contract.md`; with the lookup tools: `docs/tools_contract.md`.

## 1. What one decision looks like

```
view + legal moves (engine)
   │
   ├─ 1 legal move ─────────────► play it, no model call (fast path)
   │
   ▼
render as compact text (render.py)          ~590 tokens on average, see §4
   │
   ├─ tools on and a card move is possible:
   │     the model picks from a menu: no lookup / check_card("X") / check_rules
   │     result added to the conversation, at most 2 lookups (lookup.py)
   ▼
the model picks a move (llm.py)
   scoring: log P(label | conversation) for every legal label, softmax over the legal moves only
   generation (baseline): greedy answer, first integer parsed, -1 if none
   ▼
index returned to the engine, one JSON line written to results/agent_logs/<run>/decisions.jsonl
```

## 2. Why these choices

**A local model, no API.** The weights run on the laptop CPU with Hugging Face `transformers`
(PyTorch). Nothing leaves the machine and the results do not depend on a provider changing its
model.

**Qwen2.5-Instruct, 0.5B and 1.5B.** These are the instruction-tuned models used in the course
labs (TP9 with the 0.5B, TP10 RAG with the 1.5B), small enough for a CPU, and they follow the
ChatML format. The project brief prefers a small model that is well evaluated over a large one
that is barely tested. Both sizes are compared on the same positions; the default is the one that
gives the best accuracy for an affordable latency (§5).

**Constrained choice by scoring.** A free answer from a small model can be a number that is not a
legal move, or no number at all. Scoring the legal labels with the model's own probabilities
always gives a legal move, and gives a probability for each move (the confidence shown in the
demo). It is the same computation as perplexity (a sum of token log-probabilities), restricted to
a closed list. Free generation is kept as the baseline, so the gain can be measured (invalid
answers are counted by the engine).

**Labels of equal width.** With 10 moves or more, labels are `00`..`15`, not `0`..`15`. Qwen
splits numbers digit by digit, so `1` is the start of `12`; with equal widths no label is the
start of another and each label's probability is complete after its last digit.

**Prefix caching.** The system prompt and the few-shot examples are the same at every decision.
Their key/value cache is computed once per game and reused, so the 3 examples cost about 1,000
tokens once, not at every decision.

**Lookups chosen by the model (agentic RAG).** The view never contains card effects
(engine contract §3). With tools on, the model decides whether to look something up and what,
from a menu built from the cards involved in the legal moves and the visible cards. A card is
found by its exact name (a list of the 61 card names of the 2 decks, like a gazetteer), and a rule
by BM25 over the `###` sections of `RULES.md`. The result is cited by its section ID
(`[R-EFF-09]`).

**Few-shot examples built by the engine.** The 3 examples are real engine positions rendered by
the same renderer as live decisions, so their format cannot drift. Their answers are 1, 2 and 0:
always answering the same index would teach a position bias.

## 3. Settings

Every setting is in `AgentConfig` (`src/agent/agent.py`) or at the top of its module.

| Setting | Value | Why | How it is checked |
|---|---|---|---|
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Fastest of the two course models on CPU | Compared with 1.5B on the dev positions (§5) |
| `dtype` | float32 | bfloat16 is much slower on this CPU: the 1.5B benchmark did not finish in 10 min in bf16, about 3 min in fp32 | Measured, §4 |
| `threads` | 6 | Number of physical cores of the test laptop (i7-10810U) | — |
| `few_shot` | True | 3 solved examples in the prefix | Ablation: zero-shot vs few-shot on dev |
| `tools` | False by default | Lookups cost one more model read each | Ablation: with vs without tools |
| `choice` | `score` | Always legal, gives probabilities | Ablation: score vs generate |
| `max_tool_calls` | 2 | Fixed in the tools contract; bounds the latency | — |
| `max_card_options` | 5 | Keeps the menu under 10 options (one-digit labels) | — |
| `LOG_LINES` | 8 | Last events of the view (which holds 30) shown to the model | Token count, §4 |
| `rule_words` | 70 | Words kept from a returned rule or card text | — |
| Decoding | greedy | Reproducible: same position, same answer | — |
| BM25 `k1`, `b` | 1.5, 0.75 | Usual defaults, not tuned | `tests/agent/test_lookup.py` |
| Random bot `keep_playing` | 0.8 | Same policy as the random player of `src/engine/play.py` | — |

Nothing is tuned on the test positions: settings are chosen on the dev positions only, then the
test positions are run once.

## 4. Measurements

Laptop CPU: Intel i7-10810U (6 cores), 16 GB RAM, no GPU. Python 3.12, torch 2.15.0,
transformers 5.26.0.

**Prompt size** (Qwen tokenizer, 1,914 decisions with at least 2 legal moves, 10 random games):

| Text sent per decision | Mean | Median | 95th percentile | Max |
|---|---|---|---|---|
| Raw JSON view + moves | 1,397 | 1,343 | 2,061 | 4,562 |
| Compact rendering (`render.py`) | 588 | 574 | 860 | 2,218 |

The compact rendering sends 58 % fewer tokens for the same facts. A decision has 5 legal moves on
average (median 4, max 41); 10.8 % have 10 moves or more. The fixed prefix is 184 tokens
(zero-shot) or 1,012 tokens (few-shot), read once per game.

**Model speed** (prompt of 1,227 tokens, greedy):

| Model | Load | Read 1,227 tokens | Generate 32 tokens |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct, fp32 | 12.6 s | 14.1 s | 11.8 s |
| Qwen2.5-1.5B-Instruct, fp32 | 28.2 s | 51.8 s | 45.4 s |

**Inside the agent** (0.5B, fp32, 6 threads; one position of 282 tokens):

| Step | Time |
|---|---|
| Few-shot prefix, 1,012 tokens, read once per game | 7.8 s |
| Read one decision (282 tokens) | 2.5 s (4.6 s before `logits_to_keep=1`) |
| Score 12 labels of equal width (`00`..`11`) | 0.32 s |
| Score the same 12 labels as `0`..`11` + end token | 2.0 s |

**Check of the scoring code.** The prefix-tree scores equal the scores of a full forward pass
without cache to 4 decimals (labels `1`, `10`, `2` with the end token; `01`, `11` padded).

**First full games** (0.5B, few-shot, scoring, no tools, against the random bot; seeds 0 and 1;
command `python -m src.agent.run_games --games 2 --seed 0`):

| Game | Agent | Result | Turns | Model decisions | Mean time per decision | Game time |
|---|---|---|---|---|---|---|
| 0 | Yugi, plays first | loss (LP) | 30 | 62 | 6.8 s | 7.0 min |
| 1 | Kaiba, plays second | loss (LP) | 43 | 82 | 8.7 s | 12.0 min |

Over the 149 agent decisions:
- 0 invalid answers and 0 default moves;
- 5 decisions took the fast path;
- a decision took 7.9 s on average (median 7.4 s, 95th percentile 16.4 s) and read 817 tokens on
  average;
- the chosen move had a mean probability of 0.36.

**What this shows.** The agent plays legal moves but is passive. 103 of its 149 moves (69 %) were
`next_phase` or `end_turn`, and it made no Normal Summon at all (9 Sets). Two games are not an
evaluation. This passivity is the first thing the decision benchmark has to measure and explain
(model size, few-shot examples, label bias). At about 7 to 12 min per game on this CPU, 30 games
per condition take about 5 hours.

## 5. Evaluation plan

| Question | Metric | Data |
|---|---|---|
| Does the agent beat a random player? | Win rate with a 95 % bootstrap interval | Full games, seeds fixed, seat and first player alternated |
| Does it pick good moves? | Accuracy against hand-labelled good moves, 95 % bootstrap interval | Saved positions, split dev / test |
| Which setting helps? | Same metrics for zero-shot / few-shot / tools / free generation | Same positions and seeds for every setting |
| Is it usable? | Seconds and tokens per decision; invalid answers and default moves | Decision log |
| Are the lookups useful? | Share of decisions with a lookup; share of lookups that return the right card or rule | Decision log |
