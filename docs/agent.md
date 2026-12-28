# The LLM duel agent

Code: `src/agent/`. Tests: `tests/agent/` (a fake LLM, no download needed). Contract with the
engine: `docs/engine_contract.md`; with the lookup tools: `docs/tools_contract.md`. Install and
commands: `docs/games_and_demo.md`.

**Reading guide.** For an overview, §1 (one decision) and §6.5 (what the agent can and cannot do).
For the reasons and the evidence, §2 (why each choice), §3 (every setting), §5 (benchmark protocol)
and §6 (results, with the errors). §4 holds the measurements of size and speed. §8 is about full
games: the four versions of the agent, the matches against the bots, another agent or a human,
and the plan of the runs. §9 is agent v2: the result of each attack written in the move text, its
benchmark of 180 battle positions generated from bot games and labelled by the engine, and its
protocol and results; §9.7 holds the games of v1 and v2, and §9.8 sums up what the test showed
and which agent is used for the tools ablation. §10 is agent v3: what loses the games of v2, what
changes, a benchmark where a move is worth the games won after it, its test and its 90 games. It wins
46 % of them against the scripted bot, where v2 wins 2 %.

## 1. What one decision looks like

```
view + legal moves (engine)
   │
   ├─ 1 legal move ─────────────► play it, no model call (fast path)
   ├─ only next phase / end turn ► next phase, no model call (pruning)
   │
   ▼
render as compact text (render.py)          ~590 tokens on average, see §4
   │
   ├─ tools on and a card move is possible (tools.py):
   │     the model picks from a menu: no lookup / search the opponent's deck / search its own
   │     deck / check_rules / read the text of a card; for a search it writes the query itself
   │     results added in full to the conversation, at most 2 lookups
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
model. Mistral Medium through the API (`src/agent/mistral.py`) was added later for
machines without enough memory, and is now the default of the commands (`--model
Qwen/Qwen2.5-1.5B-Instruct` gives the agent described here). No number in this document comes from it,
except in one comparison, at the end of §10.7.

**Qwen2.5-Instruct, 0.5B and 1.5B.** These are the instruction-tuned models used in the course
labs (TP9 with the 0.5B, TP10 RAG with the 1.5B), small enough for a CPU, and they follow the
ChatML format. The project brief prefers a small model that is well evaluated over a large one
that is barely tested. Both sizes are compared on the same positions, with a selection rule
written before the results (§5): the 1.5B is chosen (§6.1). It takes about 10 s per decision on
this CPU, 3 times as long as the 0.5B.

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
Their key/value cache is computed once per loaded agent (a whole run of games or positions) and
reused, so the 3 examples cost about 1,000 tokens once, not at every decision. The demo page also
keeps it in files from one launch to the next (§4).

**Pinned weights.** The models are loaded at a fixed Hugging Face commit (`REVISIONS` in
`llm.py`), written in every run's configuration: a model repository can change, a commit cannot.

**Pruning of phase-only decisions.** When the only legal moves are "go to the next phase" and "end
your turn", ending the turn can never be better: the next phase still allows it. The agent plays
the next phase without asking the model. This removes model calls that cannot change the game;
it does not touch any decision with an action in it (`prune` turns it off).

**Contextual calibration (option, measured).** A small model can prefer a label whatever the
board, for example `0`. Following Zhao et al. (2021, "Calibrate Before Use"), the same question is
asked with no content, board and moves replaced by "N/A" with only the labels kept, and the
log-probabilities of this content-free answer are subtracted. The first version kept the move
texts in the content-free prompt; these texts hold the ATK and DEF the decision depends on, so it
removed real signal, not only the label bias. The prior depends on the labels only, so it is
computed once per label list.

**Lookups chosen by the model (agentic RAG).** The view never contains card effects
(engine contract §3). With tools on, the model decides whether to look something up and what, from
a menu that only offers what is missing from the board (`src/agent/tools.py`):
- *search the opponent's deck for what its face-down card could be*, when the opponent has one:
  `check_card` in the opponent's deck, with a kind filter from where the card lies (`monster`, or
  spells and traps);
- *search its own deck for a card that can answer the opponent's monsters*, when the opponent has
  one: `check_card` in its own deck;
- `check_rules`: a question about the rules;
- only with `max_card_options` > 0, *read the text of a card* it can name (its cards in the legal
  moves, the opponent's face-up cards). Off by default: in 2 trial games of Mistral Medium with this
  option, 23 lookups out of 24 were card texts, so games with tools did not test the retrieval.

For the three searches the model **writes the query itself**, in one sentence (at most 30 tokens,
greedy). `check_card` is the team's retriever (hybrid BM25 + dense + cross-encoder re-ranker,
`src/retrieval/check_card.py`) on the index of the 71 cards of the deck files: the pool filter is
applied before ranking, so on the card test set this index gives the same MRR as the whole database
for the re-ranker (0.697 both; BM25 alone moves from 0.618 to 0.584, its IDF being computed on a
smaller corpus), and it loads in about 8 s instead of 6 min. `check_rules` is the team's re-ranker
over the `###` sections of `RULES.md`. Reading a card's text is a dictionary lookup, not retrieval
(a card name is an entity: project plan, "name lookups go through a dictionary"); it is logged as
`card_text` and kept apart from the searches. A scripted card is given by its R-EFF section, the
version of the effect this game plays. Results are added in full, cited by their IDs
(`[R-EFF-09]`): 3 cards per search and 2 rule sections, the defaults of the tools contract.
Earlier versions offered `check_card("<name>")` for any visible card, on a temporary BM25 backend
(`lookup.py`); §6.2 measures that version.

**Few-shot examples built by the engine.** The 3 examples are the `train` positions of the
benchmark: real engine positions with the real deck cards, labelled by the same rule as the
benchmark, rendered by the same renderer as live decisions, so their format cannot drift. Their
answers are 1, 2 and 0: always answering the same index would teach a position bias. They cover 3
of the 12 benchmark categories (attack_best, no_bad_attack, trap_hole); results are reported per
category so that their effect can be seen (§6.2).

## 3. Settings

Every setting is in `AgentConfig` (`src/agent/agent.py`) or at the top of its module.

| Setting | Value | Why | How it is checked |
|---|---|---|---|
| `model` | `Qwen/Qwen2.5-1.5B-Instruct` in the final configuration; the scripts default to the 0.5B | Best dev accuracy over 3 move orders; the 0.5B is 3 times faster for long runs of games | §6.1 |
| `dtype` | float32 | bfloat16 is much slower on this CPU: the 1.5B benchmark did not finish in 10 min in bf16, about 3 min in fp32 | Measured, §4 |
| `low_memory` | False; True in the demo page | The weights stay in bfloat16 in memory and are converted to float32 layer by layer: 3.6 GB instead of about 6 GB for the 1.5B, with the same answers | Measured, §4 |
| `prefix_dir` | None; `results/prefixes` in the demo page | What the model has read of its instructions is kept in files | Measured, §4 |
| `threads` | 6 | Number of physical cores of the test laptop (i7-10810U) | — |
| `few_shot` | True | 3 solved examples in the prefix | +21 points (0.5B) and +13 (1.5B) on dev, §6.2 |
| `rules` | True | The key rules in the system prompt. False keeps only the goal and the answer format: the agent that is not told the rules (§8.1) | `tests/agent/test_players.py` |
| `tools` | False by default | Each lookup costs one more model read; with the temporary backend they cost the 1.5B 25 points on dev | §6.2 |
| `decks` (the "hat") | Read from the agent's own cards, or given | check_card searches the deck of the card's owner (§8.2) | `tests/agent/test_players.py` |
| `choice` | `score` | Always legal, gives probabilities | Same accuracy as free generation on dev, §6.2 |
| `calibrate` | False | Its effect on dev goes from +25 to −25 points depending on the configuration | §6.2 |
| `prune` | True | A phase-only decision cannot change the game | `tests/agent/test_agent.py` |
| Model revisions | `7ae5576` (0.5B), `989aa79` (1.5B) | Same weights for every result | Logged in each run's config |
| `max_tool_calls` | 2 | Fixed in the tools contract; bounds the latency | — |
| `max_card_options` | 0 | Card texts offered in the menu; 0 keeps only the two retrieval tools. At most 5: the menu stays under 10 (one-digit labels) | — |
| `card_k`, `rules_k` | 3, 2 | Cards returned by a search, rule sections by check_rules: the defaults of the tools contract; nothing is cut | `tests/agent/test_agent.py` |
| `query_tokens` | 30 | Most tokens of a query written by the model | — |
| `LOG_LINES` | 8 | Last events of the view (which holds 30) shown to the model | Token count, §4 |
| Decoding | greedy | Reproducible: same position, same answer | — |
| BM25 `k1`, `b` | 1.5, 0.75 | Usual defaults, not tuned | `tests/agent/test_lookup.py` |
| Random bot `keep_playing` | 0.8 | Same policy as the random player of `src/engine/play.py` | — |

The options of agent v2 and agent v3 are described in §9.1, §9.4 and §10.2. Nothing is tuned on the test
positions: settings are chosen on the dev positions only, then the test positions are run once (§5).

## 4. Measurements

Laptop CPU: Intel i7-10810U (6 cores), 16 GB RAM, no GPU. Python 3.12, torch 2.15.0,
transformers 5.26.0.

**Prompt size** (Qwen tokenizer, 1,914 decisions with at least 2 legal moves, 10 random games):

| Text sent per decision | Mean | Median | 95th percentile | Max |
|---|---|---|---|---|
| Raw JSON view + moves | 1,397 | 1,343 | 2,061 | 4,562 |
| Compact rendering (`render.py`) | 588 | 574 | 860 | 2,218 |

The compact rendering sends 58 % fewer tokens for the same facts. A decision has 5 legal moves on
average (median 4, max 41); 10.8 % have 10 moves or more. The fixed prefix was 184 tokens
(zero-shot) or 1,012 tokens (few-shot) when this was measured, read once per run.

**Model speed** (prompt of 1,227 tokens, greedy):

| Model | Load | Read 1,227 tokens | Generate 32 tokens |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct, fp32 | 12.6 s | 14.1 s | 11.8 s |
| Qwen2.5-1.5B-Instruct, fp32 | 28.2 s | 51.8 s | 45.4 s |

**Inside the agent** (0.5B, fp32, 6 threads; one position of 282 tokens):

| Step | Time |
|---|---|
| Few-shot prefix, 1,012 tokens, read once per run | 7.8 s |
| Read one decision (282 tokens) | 2.5 s (4.6 s before `logits_to_keep=1`) |
| Score 12 labels of equal width (`00`..`11`) | 0.32 s |
| Score the same 12 labels as `0`..`11` + end token | 2.0 s |

**Low memory** (`low_memory=True`, 1.5B). The published weights are in bfloat16 (2 bytes per number).
Float32 (4 bytes) is needed for the speed of the matrix products, not for the values: every
bfloat16 number is also a float32 number. So the weights can stay in bfloat16 and each layer can
be converted just before its product, a block of rows at a time for the large ones.

- Memory of the process: 3.6 GB at most, instead of about 6 GB.
- Answers: on the first 6 positions of the demo page (dev, `app/demo.py`), v1 and v2 both choose
  the move recorded in float32 (§9.4), and the probability of the good moves is equal to 4 decimals.
- Time: 10 to 14 s per decision, depending on what else the laptop is doing. The float32 runs on
  dev had a median of 14.5 s (v1) and 12.5 s (v2), so the conversion costs little next to the products.

**Instructions kept in files** (`prefix_dir`, for the demo page). The instructions of v1, v2 and v3
are 8,447 tokens in all, and those of v3 are the longest: 3,345 tokens for its lists and 2,740 for its
questions. The first launch of the page reads them and saves the key/value cache in `results/prefixes/`
(487 MB); the next ones load it.

- Reading them took about 6 minutes on Dec 28, on the laptop slowed down by its charging battery.
  Loading them takes about a second per version.
- The first decision of v3 in a duel, which had to read its instructions first, went from 172 s to 45 s.
- The probabilities are the same to 4 decimals on the position tried with both, for v1 and v2.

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
per condition take about 5 hours. (These games were played before the pruning of phase-only
decisions.)

## 5. Decision benchmark: protocol

Written before the dev results of the current positions were read; the results follow in §6.

**Positions.** `data/agent_bench/positions.json`: 12 categories, 4 positions each (2 dev, 2 test),
built card by card with the real engine and the real decks (`src/agent/positions.py`). The 3
few-shot examples are 3 more positions (split `train`); they never appear in dev or test.

| Category | What the agent must see | Dev | Test |
|---|---|---|---|
| attack_best | which attacker wins the battle | A1, A3 | A2, A4 |
| no_bad_attack | an attack that would lose: do not attack | N1, N3 | N2, N4 |
| direct_attack | no opposing monster: attack directly | D1, D3 | D2, D4 |
| attack_defense | ATK against DEF: attack only if ATK is higher | F1, F3 | F2, F4 |
| summon_attacker | Normal Summon the monster that wins its battle | S1, S3 | S2, S4 |
| tribute_summon | tribute weak monsters for a strong one | T1, T3 | T2, T4 |
| trap_hole | Trap Hole on a strong monster just summoned | H1, H3 | H2, H4 |
| attack_response | the right trap, on the right target, against an attack | W1, W3 | W2, W4 |
| removal_spell | Dark Hole or Fissure first, then attack | R1, R3 | R2, R4 |
| monster_reborn | revive the strongest monster of either graveyard | M1, M3 | M2, M4 |
| lethal | the attack that wins the duel | L1, L3 | L2, L4 |
| many_moves | the summon choice of summon_attacker, among 12 to 14 moves (two-digit labels) | B1, B3 | B2, B4 |

**Labelling rule.** A move is good when it is at least as good as every other legal move, judged
by the battle arithmetic (R-BAT-06, R-BAT-07) and the card effects of `RULES.md`, without knowing
the opponent's hidden cards. When two moves are incomparable (one deals more damage, the other
destroys a stronger monster), both are good. A position is kept only if this rule gives a clear
answer, and it is built so that no unlabelled move is as good as a labelled one:
- the hand holds only the cards under test, so that no other card can be played before or after
  the tested move with the same result;
- a Spell that should be activated is already Set, because a Set Spell can still be activated the
  same turn (R-SPL-03): "Set Dark Hole" would otherwise lose nothing against "Activate Dark Hole";
- removal and Monster Reborn positions have an attack to make afterwards, so activating in Main
  Phase 1 beats waiting for Main Phase 2;
- where not attacking is right, the monsters are marked `changed` (already changed position this
  turn, R-POS-02) and the hand is empty: Main Phase 2 then offers nothing, so "Go to Main Phase 2"
  and "End your turn" are equivalent and both good.

A first version of these positions broke this rule in 20 of 44 positions. In 14, a move as good
as the labelled one was labelled bad (for example "Set Trap Hole" before the summon under test,
or "Set Dark Hole" against "Activate Dark Hole"). In 6, "End your turn" was labelled good although
Main Phase 2 still allowed a change of position. This was found by listing every legal move of
every position, and the results of that version are not reported. The good
move is not always at the same place in the list (hand and zone orders vary).

**Metrics** (`src/agent/benchmark.py`):
- accuracy: share of positions where the chosen move is good, with a 95 % bootstrap interval
  (10,000 resamples of the positions, percentile method, seed 0);
- paired difference between two runs on the same positions, with a 95 % paired bootstrap interval;
- passivity: among positions where every good move is an action (not a phase move), share of
  answers that are a phase move;
- p(good): probability the model gives to the good moves (scoring only), a softer accuracy;
- invalid answers (free generation only) and seconds per decision.

**Baselines and controls.** First legal move; a "pass" policy (a phase move whenever possible);
the expected accuracy of a uniform random choice (mean of good moves / legal moves). The engine
lists attacks and responses before phase moves, so "first move" is a strong baseline; to check
that a model reads the moves and does not just prefer a place in the list, the same positions are
also run with the moves in a random order (shuffle seeds 1 and 2).

**Choice of the final configuration, fixed before the dev results.**
1. Candidates: {0.5B, 1.5B} x {zero-shot, few-shot}, constrained choice by scoring.
2. Each is run on dev in the engine order and in the 2 shuffled orders (72 decisions). The final
   configuration is the one with the highest mean accuracy over these 3 runs, so a lucky move
   order cannot decide; an exact tie goes to the faster one.
3. Calibration, free generation and lookups are ablations: run on dev, compared with the same
   configuration without them by the paired difference.
4. The test positions are then run once: the 4 candidates, the baselines, and the final
   configuration in the 2 shuffled orders and with calibration and free generation. Lookups are
   not run on test: the tools are still the temporary backend (`lookup.py`), not the teammates'
   final retrieval.
5. Nothing is changed after the test run; a later change needs new positions.

With 24 positions per split, one position is 4.2 points and the 95 % intervals are about ±20
points wide: the benchmark can show large effects and position-level errors, not small ones.

## 6. Decision benchmark: results

Every run is saved in `results/agent_bench/` (one line per position, plus a summary). The tables
come from `python -m src.agent.benchmark --split dev --orders` (choice of the configuration) and
`--report <reference run>` (paired differences).

### 6.1 Choice of the final configuration (dev)

| Configuration | Engine order | Shuffle 1 | Shuffle 2 | 3 orders [95 % CI] | vs first move [95 % CI] | s / decision |
|---|---|---|---|---|---|---|
| Uniform random choice (expected) | 0.319 | 0.319 | 0.319 | 0.319 | | — |
| First legal move | 0.625 | 0.292 | 0.292 | 0.403 [0.292, 0.514] | | 0 |
| Pass whenever possible | 0.083 | 0.083 | 0.083 | 0.083 [0.000, 0.208] | −0.319 [−0.486, −0.139] | 0 |
| 0.5B zero-shot | 0.375 | 0.458 | 0.583 | 0.472 [0.306, 0.639] | +0.069 [−0.125, +0.250] | 2.6 |
| 0.5B few-shot | 0.583 | 0.417 | 0.417 | 0.472 [0.333, 0.611] | +0.069 [−0.028, +0.167] | 3.5 |
| 1.5B zero-shot | 0.500 | 0.542 | 0.542 | 0.528 [0.361, 0.694] | +0.125 [−0.056, +0.292] | 8.5 |
| **1.5B few-shot** | 0.625 | 0.583 | 0.583 | **0.597 [0.431, 0.764]** | **+0.194 [+0.083, +0.319]** | 10.0 |

The 3 answers to one position are not independent, so the "3 orders" interval resamples the
positions with their 3 answers together (cluster bootstrap), and the difference with the
first-move baseline is paired by position.

**Decision.** By the rule of §5, the final configuration is **Qwen2.5-1.5B-Instruct (revision
`989aa79`), few-shot, constrained choice by scoring, no calibration, no lookups, pruning on**:
43 good moves out of 72 dev decisions. It is also the only candidate whose difference with the
first-move baseline stays above 0 over the whole interval. Being the best of 4 estimates, its dev
accuracy is probably a little optimistic; the test positions give a value that played no part in
the choice (§6.4).

**Why 3 orders.** In the engine order, the first legal move is a good move in 15 of the 24 dev
positions: the engine lists attacks before phase moves, and the hand holds only the cards under
test. "First move" then scores 0.625, as much as the best model; once the moves are shuffled it
falls to 0.292. The 1.5B few-shot keeps 14 of 24 in both shuffled orders, so it follows the moves,
not their place in the list. The 0.5B few-shot falls from 14 to 10: part of its engine-order score
came from where the good move was. On the engine order alone, the two few-shot models would have
looked close (0.583 and 0.625).

### 6.2 Ablations (dev, engine order)

Each line runs one configuration with and without one change on the same 24 positions.
"Outcomes changed" counts the positions where one of the two runs is right and the other wrong.

| Change | Configuration | Accuracy | Difference [95 % CI] | Outcomes changed | Passivity | s / decision |
|---|---|---|---|---|---|---|
| Few-shot examples | 0.5B | 0.375 → 0.583 | +0.208 [+0.042, +0.375] | 5 | 0.32 → 0.27 | 2.4 → 3.5 |
| | 1.5B | 0.500 → 0.625 | +0.125 [−0.042, +0.292] | 5 | 0.14 → 0.09 | 8.6 → 10.0 |
| Calibration | 0.5B zero-shot | 0.375 → 0.625 | +0.250 [+0.083, +0.417] | 6 | 0.32 → 0.04 | 2.4 → 3.1 |
| | 0.5B few-shot | 0.583 → 0.333 | −0.250 [−0.542, +0.042] | 14 | 0.27 → 0.55 | 3.5 → 3.8 |
| | 1.5B zero-shot | 0.500 → 0.542 | +0.042 [0.000, +0.125] | 1 | 0.14 → 0.09 | 8.6 → 9.3 |
| | 1.5B few-shot | 0.625 → 0.625 | 0.000 [−0.167, +0.167] | 4 | 0.09 → 0.04 | 10.0 → 10.9 |
| Free generation | each of the 4 | unchanged | 0.000 | 0 | | +0.0 to +0.5 |
| Lookups | 0.5B few-shot | 0.583 → 0.625 | +0.042 [0.000, +0.125] | 1 | 0.27 → 0.00 | 3.5 → 7.5 |
| | 1.5B few-shot | 0.625 → 0.375 | −0.250 [−0.458, −0.042] | 8 | 0.09 → 0.41 | 10.0 → 22.6 |

- **Few-shot.** It helps both sizes. Over the 3 orders, the 1.5B gains 5 good moves out of 72, and
  more than all of them come from two categories: trap_hole goes from 1 to 6 out of 6 (example E3
  is a Trap Hole) and attack_response from 4 to 6; the other categories lose 2 in total.
  no_bad_attack stays at 0 out of 6 although example E2 shows this very case. The examples teach the
  case they show more than a general skill.
- **Calibration.** Its effect is not stable. It removes most of the passivity of the 0.5B
  zero-shot (0.32 → 0.04, +25 points), makes the 0.5B few-shot more passive (0.27 → 0.55, −25
  points), and changes almost nothing for the 1.5B. The correction is measured on a content-free
  prompt and subtracted as it is, and whether it helps depends on the prompt around the labels. It
  stays off.
- **Free generation.** It gives the same accuracy as scoring in all 4 configurations: the same
  move in 22 to 24 positions out of 24, and 0 invalid answers. With this prompt, greedy decoding
  almost always starts with the label that scoring ranks first. Scoring stays the default: it also
  gives the probability of every move (p(good), the confidence shown in the demo, the decision
  log) and cannot produce an illegal answer.
- **Lookups** (temporary backend, `lookup.py`). The 0.5B looks something up in 6 decisions out of
  24 and its result barely moves. The 1.5B looks something up in 20 out of 24 (35 lookups); this
  doubles its time and costs it 25 points, mostly by making it pass (passivity 0.09 → 0.41). In the
  decision log, 25 of the 35 lookups fetch a card, usually a monster whose ATK and DEF are already
  in the move text (`check_card("Curse of Dragon")` in F1); others fetch a rule unrelated to the
  decision (Tribute Summon rules in A3, an attack decision). With 75 to 645 more tokens of
  retrieved text (median 236), the model picks a phase move more often, even where an attack wins
  the duel (L1). Lookups stay off in the final configuration and must be measured again once the
  teammates' retrieval replaces `lookup.py`.

### 6.3 Where the final configuration is wrong (dev, 3 orders)

| Category | 1.5B few-shot | 1.5B zero-shot | First move |
|---|---|---|---|
| direct_attack, attack_defense, trap_hole, attack_response, lethal | 30 / 30 | 23 / 30 | 17 / 30 |
| monster_reborn | 4 / 6 | 4 / 6 | 2 / 6 |
| attack_best | 3 / 6 | 2 / 6 | 2 / 6 |
| tribute_summon | 3 / 6 | 4 / 6 | 2 / 6 |
| removal_spell | 2 / 6 | 2 / 6 | 3 / 6 |
| summon_attacker | 1 / 6 | 2 / 6 | 1 / 6 |
| no_bad_attack | 0 / 6 | 0 / 6 | 1 / 6 |
| many_moves | 0 / 6 | 1 / 6 | 1 / 6 |

The errors, read in the logged answers:
1. **It attacks whenever it can.** In the 21 dev decisions where a monster attack is legal, the
   1.5B few-shot attacks 21 times, including the 6 where no attack is good. In N1 and N3 it sends
   a 1400 ATK monster into an 1800 ATK one (Witty Phantom into La Jinn, Celtic Guardian into Rude
   Kaiser) in every order, and gives the good moves less than 2 % probability. In A3 it attacks
   Rogue Doll (1600) with Feral Imp (1300). Both ATK values are written in the move text. The 6 out
   of 6 in attack_defense does not show that it compares ATK and DEF: in both dev positions of
   that category, attacking is the good move.
2. **Set instead of an attacking summon.** In S1 and S3 it Sets the monster face-down when a Normal
   Summon in attack position wins a battle. With 12 to 14 moves (B1, B3) it goes to the Battle
   Phase without summoning. The summon choice already fails with 6 to 8 moves, so many_moves cannot
   show whether a long list adds errors of its own.
3. **Order of actions.** In R1 it Normal Summons Celtic Guardian before activating Dark Hole, which
   would then destroy its own monster too.

So the model is right where the good move is the obvious action (attack an empty field, activate
the trap that the window offers), and wrong where it must compare two numbers, choose how to
summon, or plan two steps. This is the limit of a 1.5B model reading the board once, and it is
where a later version would need help, for example the battle result written in each attack's
text by the engine.

### 6.4 Test positions (run once)

Run once, after §6.1 to §6.3 were committed, with the runs listed in §5. Nothing was changed
after it.

| Configuration | Engine order | Shuffle 1 | Shuffle 2 | 3 orders [95 % CI] | vs first move [95 % CI] |
|---|---|---|---|---|---|
| Uniform random choice (expected) | 0.344 | 0.344 | 0.344 | 0.344 | |
| First legal move | 0.375 | 0.500 | 0.417 | 0.431 [0.306, 0.556] | |
| Pass whenever possible | 0.167 | 0.167 | 0.167 | 0.167 [0.042, 0.333] | −0.264 [−0.458, −0.069] |
| 0.5B zero-shot | 0.167 | | | | |
| 0.5B few-shot | 0.333 | | | | |
| 1.5B zero-shot | 0.250 | | | | |
| **1.5B few-shot (final)** | 0.458 | 0.417 | 0.333 | **0.403 [0.264, 0.556]** | **−0.028 [−0.153, +0.097]** |

Ablations of the final configuration on test (engine order): calibration 0.458 → 0.542, +0.083
[−0.125, +0.292], passivity 0.20 → 0.05; free generation 0.458 → 0.458, the same move in 23
positions out of 24, 0 invalid answers.

**The ranking holds, the level does not.** In the engine order, the 4 candidates come in the same
order as on dev (1.5B few-shot 0.458, 0.5B few-shot 0.333, 1.5B zero-shot 0.250, 0.5B zero-shot
0.167), and few-shot beats zero-shot again (1.5B: +0.208 [+0.083, +0.375]). But every
configuration loses 17 to 25 points from dev to test, and over the 3 orders the final
configuration does no better than playing the first legal move: −0.028 [−0.153, +0.097], against
+0.194 [+0.083, +0.319] on dev. The dev advantage does not replicate. On these 24 positions, the
agent cannot be told apart from the first-move baseline.

**Why.** The model behaves the same way on both splits; the positions differ.
- The final configuration attacks in all 24 test decisions where a monster attack is legal,
  including the 12 where no attack is good (on dev: 21 of 21, and 6 of 6). Attacking was right in
  5 of the 7 dev positions with a legal attack, but in 4 of the 8 test ones.
- attack_defense shows it best. Both dev positions are ones where the attack wins (F1, F3), and
  both test positions are ones where the DEF is higher than the ATK (F2, F4). With the same
  behaviour, the model goes from 6 out of 6 to 0 out of 6.
- attack_response: both test positions need the trap's target to be chosen (Reinforcements on
  one's own Battle Ox, Castle Walls on one's own Giant Soldier of Stone), and the model targets
  the opponent's attacker in 4 decisions out of 6. On dev, one of the two traps (Waboku) has no
  target.
- The other test errors are those of §6.3: a Set instead of a summon (T2, Blue-Eyes White Dragon
  Set face-down), a summon before Dark Hole (R4), a weak Monster Reborn target (M4, Ryu-Kishin
  rather than Blue-Eyes), and no good move among 12 to 14 (0 out of 6).

**A flaw of the benchmark.** Dev and test were split by position number (1 and 3 for dev, 2 and 4
for test), without balancing, inside a category, the kind of good move. With 2 positions per
category and split, one category can reward on dev a behaviour that test punishes. This happened
with attack_defense, which accounts for 6 of the 14 good decisions lost between dev and test. The
test results stay as they are (§5, rule 5). The next set of positions must balance dev and test on
"an attack is good / no attack is good / a target must be chosen".

**Times.** The last two test runs (calibration, generation) took about 4 s per decision instead
of 8 s (medians), with the same model and the same prompts: the load of the laptop changes the
time by up to 2 times. Times compare configurations run in the same conditions, and only roughly.

### 6.5 What the benchmark says about the agent

- It always plays a legal move: 0 invalid answers in every run, free generation included.
- It is reliable when the good move is the obvious action. On test, direct attacks, Trap Hole and
  the lethal attack are right in 17 decisions out of 18.
- It does not compare an ATK with another ATK or a DEF, does not choose a target, and does not plan
  two steps. On unseen positions, its accuracy is that of "play the first legal move" (0.403
  against 0.431).
- The test supports the choice of setting as a ranking (1.5B over 0.5B, few-shot over zero-shot).
  Scoring is kept over free generation for the probabilities it gives, not for accuracy, where the
  two tie.
- The main error could be addressed by giving the model the result of each attack, computed by
  the engine and written in the move text (a calculator rather than a lookup). That is a change of
  the agent, so it has to be measured on new positions, not on these.

## 7. Evaluation plan

| Question | Metric | Data |
|---|---|---|
| Does the agent beat the bots? | Win rate with a 95 % Wilson interval; paired McNemar test between versions (`src/eval/winrate.py`) | 30 full games per condition, seeds fixed, deck and first player rotated (§8) |
| Does it pick good moves? | Accuracy against hand-labelled good moves, 95 % bootstrap interval | Saved positions, split dev / test |
| Which setting helps? | Same metrics for zero-shot / few-shot / tools / free generation / rules told or not | Same positions and seeds for every setting |
| Is it usable? | Seconds and tokens per decision; invalid answers and default moves | Decision log |
| Are the lookups useful? | Share of decisions with a lookup; share of lookups that return the right card or rule | Decision log |

Status. The decision benchmark is done (§5, §6) and its test positions are used: a new version of
the agent needs new positions. For agent v2 they are generated from the engine (§9.2): 180 battle
positions from 600 bot games, balanced between dev and test on the kind of good move. On their test
part, v2 beats v1 (0.600 against 0.492, exact McNemar p = 0.0002), and the version that also
removes the attacks that can only lose reaches 0.967 (§9.5). The full games planned in §8.6 are
played for the agents without tools (§9.7), and the tools ablation was then played by Mistral Medium
(`reports/tools_ablation.md`). Agent v3 has a benchmark of its own, where a move is worth the games won
after it (§10.3): on its test positions, the moves of v3 are worth 63.1 games out of 100 against 56.0 for
v2, and it wins 41 of its 90 games against the scripted bot, where v2 wins 2 (§10.7).

## 8. Matches: the agent against the bots, another agent or a human

The plan measures the agent's play by its win rate in 30 seeded games per condition, against the
random and the scripted bot, with and without its tools. Alex's runner (`src/eval/games.py`) plays
the games and `src/eval/winrate.py` computes the win rates, their intervals and the paired tests.
This section is the agent's side of it, and the two other kinds of match the demo needs: an agent
against another agent, and a human against an agent.

### 8.1 Four versions of the agent

| Spec | Rules in the system prompt | Lookups | Condition name in `results/games/` |
|---|---|---|---|
| `llm` | yes | no | `llm_tools-off` |
| `llm:tools` | yes | yes | `llm_tools-on` |
| `llm:no-rules` | no | no | `llm_tools-off_rules-off` |
| `llm:tools,no-rules` | no | yes | `llm_tools-on_rules-off` |

- Two factors with two levels each: what the agent is told, and what it may do. Everything else is
  the final configuration of §6.1 (same model and revision, same 3 solved examples, scoring,
  pruning). Two versions that differ in one factor play the same games, so their difference
  measures that factor alone.
- "Not told the rules" removes the 4 rule lines of the system prompt (summons and tributes, battle,
  direct attacks, traps). The goal, the remark that the view shows no card effect, the answer
  format and the 3 solved examples stay: the agent still sees 3 good decisions, but no rule. The
  model may know some of the game from its pre-training, so what is measured is the effect of the
  rules we give it, not of all knowledge of the game.
- `llm` is exactly the agent of §6: a test pins the SHA-256 of its system prompt.
- `llm` and `llm:tools` get the condition names the runner uses for the tools ablation, so
  `python -m src.eval.winrate report` pairs them on its own. A model other than the 1.5B adds its
  size to the name (`llm-0.5b_tools-off`), so the results of two models never share a file.

### 8.2 The hat: the deck the agent plays and the deck it faces

- The plan's scenarios search the opponent's decklist, and the card queries of the test set are
  searched in the opponent's whole deck (`pool` of `check_card`). The agent therefore has to know
  which deck it plays and which deck it faces.
- In the terminal duel it is told. In the runner it sits in seat 0, plays Yugi in one game and
  Kaiba in the next, and is created before the decks are dealt; so it reads its deck from its own
  visible cards (hand, field, graveyard): the deck that holds the cards found in only one decklist.
  7 of the 61 card names are in both decks (8 copies out of 40 in Yugi's deck, 7 in Kaiba's). An
  opening hand of 5 shared cards has a probability of C(8,5)/C(40,5), under 0.01 %, and any later
  card decides it.
- check_card searches the deck of the card's owner: the agent's cards in its deck, the opponent's
  visible cards in the opponent's deck. If the name is not in that deck, which can only happen in
  a hand-built position that mixes decks, it searches both, and the log records `"all"`.
- Checked with a fake model in 4 games of the runner: the deck read by the agent was the deck dealt
  in all 4, and its lookups used the two pools only (`tests/agent/test_players.py`).
- With exact card names, the pool does not change what the temporary backend returns. It matters
  for descriptive queries, such as the plan's scenario 1 ("what could this face-down card be?",
  searched in the opponent's deck), which the agent does not make yet.

### 8.3 What a series of games records

- The runner sets the games, not the agent: game *i* uses seed 42 + *i*, and the agent's deck and
  turn order rotate (Yugi first, Yugi second, Kaiba first, Kaiba second). Two conditions thus play
  the same games and are compared game by game (exact McNemar test in `src/eval/winrate.py`).
- A new agent is made for each game, but the model is loaded once per process.
- Each game is one line of `results/games/<condition>.jsonl`. Besides the runner's fields (winner,
  reason, turns, LP, decisions, invalid answers, thinking time), the agent adds:
  - `agent_config`: its spec, model and revision, every `AgentConfig` setting, and the decks it
    read;
  - `agent_traces`: one entry per decision of the model (fast and pruned decisions have none):
    the answer, the move type, the probability of the move, the lookups (tool, query or question,
    pool, results), `input_tokens` (tokens read for this decision, the cached system prompt and
    examples excluded), `output_tokens` (tokens written: the rules questions, since scoring a move
    writes nothing) and the latency.
- The runner's means per decision (tool calls, tokens) are therefore means per decision of the
  model.

### 8.4 Agent against agent, human against agent

- Agent against agent: `python -m src.agent.matches --agent llm:tools --opponent llm:no-rules`. Both
  agents share the loaded model. The runner keeps the first player's traces only; the condition
  name says who the second player was.
- Human against agent: `python -m src.agent.duel` (`docs/games_and_demo.md`). Seat 0 holds Yugi's deck and
  seat 1 Kaiba's, as in Alex's terminal duel, whose board, log and replays it reuses. A spectator
  sees, after each decision of an agent, its lookups with their results and its probabilities for
  its best moves. A human player only sees how sure the agent was and how many lookups it made: a
  lookup or a probability could name a card the agent holds or has set. The full decisions are
  saved in `results/agent_logs/duels/`, next to the replay.
- The demo page: `python -m app.demo` (`docs/games_and_demo.md`). It has the same rule for hidden
  information: a card that the agent Sets is not named, a trap that it chooses not to activate is not
  mentioned, and the text it reads, with its probabilities, is only sent when the person turns the
  table over. A test plays whole duels through the page's server and checks, at every step, that no
  hidden card is named in what the page receives.
- What the page shows is not written for the page: the tokens come from the model's own tokenizer
  (`LocalLLM.pieces`; the pieces joined together give the prompt back), the probabilities from the
  recorded decision, and the battles played on the table from `battle_result`, the function that
  gives v2 its results. While people choose, the page receives neither the answers nor the text of v2,
  which would give the result of each attack.

### 8.5 First games

4 games of `llm` against the scripted bot on Dec 21: seeds 42 to 45, one block of the rotation
(Yugi first, Yugi second, Kaiba first, Kaiba second), Qwen2.5-1.5B-Instruct on the laptop CPU
(i7-10810U, 6 threads).

| Game | Agent's deck | Agent plays | Result | Turns | Decisions (by the model) | Agent's LP at the end | Bot's LP at the end |
|---|---|---|---|---|---|---|---|
| 0 | Yugi | first | lost | 6 | 15 (8) | −800 | 8000 |
| 1 | Yugi | second | lost | 5 | 13 (11) | −900 | 8000 |
| 2 | Kaiba | first | lost | 8 | 23 (15) | 0 | 8000 |
| 3 | Kaiba | second | lost | 11 | 25 (11) | −2000 | 8000 |

- **Time.** 45 decisions of the model: median 11.8 s, mean 13.0 s. The first decision of the
  process took 47.9 s, because it also reads the system prompt and the examples, once. A decision
  reads 420 tokens (median; at most 671). The agent thinks 2 to 3 min per game, so a series of 30
  games takes about 1.5 h.
- **Play.** The agent acts: in 45 decisions of the model, 12 Normal Summons, 9 attacks and 9 Sets
  of a spell or a trap. But the scripted bot ends every game with its 8000 LP. This is consistent
  with the main error of the benchmark (§6.4): the agent attacks whenever an attack is legal, also
  into a stronger monster.
- **Consequence for the plan.** Against the scripted bot, every version may win 0 % of its games,
  and a McNemar test then has no changed game to count. The damage dealt to the opponent (8000 minus
  its LP at the end) and the number of turns are therefore kept as secondary measures, described
  but not tested.

### 8.6 Plan of the runs

Written on Dec 21, before the series below are read.

| Run | First player | Opponent | Games | Question | Status (Dec 21) |
|---|---|---|---|---|---|
| A | `llm` | scripted | 30 | Win rate of the final agent (plan) | running |
| B | `llm` | random | 30 | The same against the weaker bot (plan) | queued after A |
| C | `llm:no-rules` | random, then scripted | 30 each | What the rules in the prompt add (paired with B and A) | queued after B |
| D | `llm:tools` | scripted, random | 30 each | The tools ablation of the plan (paired with A and B) | waits for the real tools |
| E | `llm:tools,no-rules` | scripted, random | 30 each | Do lookups make up for the missing rules? (paired with C) | after D |
| F | `llm:tools` | `llm:no-rules` | 8 | Agent against agent, for the demo | after D |

- **Main comparisons**, fixed now: tools on against tools off (D against A and B, the plan's
  ablation), and told against not told the rules (A against C, B against C), each against each bot.
  Exact McNemar test on the paired games, two-sided, α = 0.05, with a Holm correction over these
  four tests (the smallest p-value must be under 0.0125). With 30 games, only a large effect can
  show: if 10 games change result between two versions, 9 of the 10 must go the same way for
  p < 0.05.
- Everything else is descriptive: win rates by deck and by turn order, damage dealt, turns,
  tokens and time per decision.
- D and E measure the team's tools, so they wait until `check_card` and `check_rules` replace
  `lookup.py`. If the tools are not ready in time, D and E run with `lookup.py` and are reported
  as such.
- The same seeds (42 to 71) and the same model (Qwen2.5-1.5B-Instruct @ `989aa79`) for every run.
  The agent does not change between runs; a new version of the agent gets runs of its own.

### 8.7 Results of runs A to C

Runs A, B and C were played on Dec 21 and 22, together with the games of agent v2, which uses the
same seeds. Their win rates and the comparisons planned above (told against not told the rules)
are in §9.7: v1 wins 1 game of 30 against the scripted bot and 24 against the random bot, and
telling it the rules changes no result that 30 games can show. Runs D to F were not played with this
model: the tools ablation uses Mistral Medium (`reports/tools_ablation.md`).

## 9. Agent v2: the result of each attack in the move text

### 9.1 The change

The benchmark found one main error (§6.3, §6.4): the agent attacks whenever an attack is legal,
also a 1800 ATK monster with a 1400 ATK one, although both values are in the move text. A 1.5B
model that reads the board once does not compare two numbers reliably; a program does. Agent v2
gets this comparison done for it, as a calculator:
- each attack move ends with its result, computed from the view by `src/agent/outcomes.py`
  (R-BAT-05 to R-BAT-07): which monster is destroyed, who loses how many LP, and whether that ends
  the duel;
- one line of the system prompt says what this result is: "Each attack move ends with its result
  if the opponent does not answer it with a trap, computed by the rules from the ATK and DEF you
  see.";
- the 3 solved examples show the results too, since they are rendered by the same code as live
  decisions.

Nothing else changes: same model and revision, same examples, scoring, pruning. v2 is the option
`outcomes` of `AgentConfig` (`llm:outcomes` in matches and duels). Without it, the prompts are
those of v1 byte for byte: a test pins their SHA-256, so every v1 result stays reproducible.

The same move, as v1 and v2 read it:

```
1: Attack the opponent's Rude Kaiser (ATK 1800, attack position) with your Celtic Guardian (ATK 1400, attack position)
1: Attack the opponent's Rude Kaiser (ATK 1800, attack position) with your Celtic Guardian (ATK 1400, attack position). Result: your Celtic Guardian is destroyed and you lose 400 LP.
```

What the calculator uses is what the agent sees, nothing more:
- a face-down monster hides its DEF, so attacking it gives "Result: unknown, the face-down
  monster's DEF is hidden";
- the opponent may answer an attack with a Set trap; the result is the one without an answer, and
  the system prompt says so;
- a Waboku activated by the opponent during the turn is in the log the agent sees, and is applied
  (no monster of the opponent destroyed by battle, no battle damage to it).

**Check.** On the 76 attacks of the 47 eligible Battle Phase decisions of 6 bot games (55 direct
attacks, 11 won battles, 9 lost, 1 attack on a higher DEF), the result written by the calculator
is what the engine does: the same monsters destroyed, the same LP lost, the same end of the duel
(`tests/agent/test_outcomes.py`, which also covers every case of R-BAT-06 and R-BAT-07 one by one).

**Is it still the language model that plays?** Yes. The calculator states facts about one attack;
the model still chooses among all the moves, decides whether to attack at all, in which order, and
makes every decision that is not a battle (summons, spells, traps, targets). This is the classic
use of a tool by a language model: a calculator does the arithmetic, the model decides what to do
with it. What §9.3 measures is whether a 1.5B model uses these facts.

### 9.2 New positions: battle decisions of real games, labelled by the engine

The 24 test positions of §6.4 were read to find the error that v2 corrects: measuring v2 on them
would reward a change made for them (§5, rule 5). §6.4 and §7 asked for new positions generated
from the engine, more numerous, and balanced between dev and test on the kind of good move. They
are built by `src/agent/battle_bench.py` and stored in `data/agent_bench/battle_positions.json`.

**Where they come from.** Games between the team's scripted and random bots
(`src/engine/bots.py`), on seeds used nowhere else (dev: 1000 to 1199, test: 2000 to 2399; dev and
test never share a game), Yugi in seat 0 and Kaiba in seat 1, the scripted bot in seat 0 on even
seeds and in seat 1 on odd ones, the first player changing every 2 seeds. A position is the first
decision of a Battle Phase where
- the player to decide can attack (at least one attack or direct attack is legal);
- every monster of the opponent is face-up, so the result of every attack follows from what the
  player sees;
- no Waboku is active.

A position is stored as its seed and decision number, and rebuilt by replaying the game (the bots
and the engine are deterministic); a fingerprint of its moves checks that the replay gives the same
position.

**Labels, by the engine.** For every legal move, the engine plays the rest of the Battle Phase in
every possible way (each remaining attack, in any order, or stop), the opponent never answering: its
Set cards are hidden from the player, so a move is judged by what the player can see, as in the
first benchmark. A final outcome counts the duel won or lost, the ATK destroyed on each side and the
LP lost by each player. One outcome is better than another if it is as good on every count and
better on one. A won duel is better than anything else; between two won duels only what the win
cost the player counts (its ATK destroyed, its LP lost), not the damage beyond the opponent's last
LP. A move is good if one of its continuations ends in an outcome that no other continuation beats.
"Go to Main Phase 2" and "End your turn" both stop the battle. This is the rule of §5 (a move is
good if it is at least as good as every other, incomparable moves are both good), applied by the
engine to whole battles instead of by hand.

**Kinds of position**, the balance asked for in §6.4:
- `pass`: only the phase moves are good: every attack loses something for nothing;
- `attack`: every attack is good and passing is not;
- `choose`: some attacks are good and others not, and passing is not: the attacker or the target
  must be chosen.

When an attack and passing are both good (for example both monsters destroyed, which gains and
loses at once), the position has no clear answer and is left out, as in the first benchmark.

**Checks of the labels.** Hand-built cases in `tests/agent/test_battle_bench.py`: a won battle, a
lost one, both monsters destroyed (left out), a target to choose, two attacks whose order matters,
a won duel against a bigger material gain, three direct attacks that all win. A sample of the
stored positions is replayed and labelled again in the tests. Reading the first build found one
error, before any model was run: when several direct attacks won the duel, only the one with the
most damage was labelled good. Damage beyond the opponent's last LP no longer counts, and the
positions were built again.

**Baselines.** The expected accuracy of a uniform random choice; the first legal move, which is
always an attack here (the engine lists attacks before phase moves), so it is the "always attack"
policy of v1's error; passing whenever possible; and the team's scripted bot, which attacks only
when its ATK is higher than the target's ATK or DEF: the same comparison as the calculator, made by
a hand-written rule. The scripted bot is therefore close to what reading the numbers right can give
with one-step rules. The agent's interest is elsewhere (every kind of decision, card texts, the
same code for any deck), so the question is how close v2 comes to it, not whether it beats it.

**What the positions are made of.** The first eligible decision of each Battle Phase was labelled
in every game (none was too big to search):

| Split | Games | Decisions labelled | `attack` | `pass` | `choose` | No clear answer | Kept |
|---|---|---|---|---|---|---|---|
| dev | 200 | 1,170 | 795 (68 %) | 235 (20 %) | 107 (9 %) | 33 (3 %) | 20 of each kind |
| test | 400 | 2,260 | 1,580 (70 %) | 412 (18 %) | 180 (8 %) | 88 (4 %) | 40 of each kind |

- The positions kept are drawn at random (seed 0), at most one per game and kind, so the 60 dev
  and 120 test positions come from 60 and 120 different (game, kind) pairs.
- Battle decisions where the opponent has a face-down monster are left out before labelling: in
  the first 30 dev games, 97 of the 220 first Battle Phase decisions with a legal attack (44 %).
  v2 writes "unknown" for these attacks, so this benchmark does not measure them.
- A position has 3 to 10 legal moves (median 4). In the balanced sample, a uniform random choice
  would be right 45 % of the time (on test: pass 0.61, attack 0.44, choose 0.30).

**Baselines** (no model, run on both splits):

| Policy | Dev accuracy [95 % CI] | Test accuracy [95 % CI] | pass / attack / choose (test) |
|---|---|---|---|
| Uniform random choice (expected) | 0.452 | 0.448 | 0.61 / 0.44 / 0.30 |
| First legal move ("always attack") | 0.467 [0.350, 0.600] | 0.483 [0.392, 0.575] | 0/40, 40/40, 18/40 |
| Pass whenever possible | 0.333 [0.217, 0.450] | 0.333 [0.250, 0.417] | 40/40, 0/40, 0/40 |
| Scripted bot | 1.000 [1.000, 1.000] | 0.992 [0.975, 1.000] | 40/40, 40/40, 39/40 |

The scripted bot's greedy rule (a direct attack first, then the strongest monster it can destroy,
with its weakest attacker that wins) plays a good move in 179 of the 180 positions: one-step
comparisons are enough for most battles of these decks. A player that always attacks scores 0.483,
no better than chance.

### 9.3 Protocol, fixed before the dev results

Written on Dec 21, after the positions were built and read, before any model was run on them.

1. **Dev** (60 positions): v1 and v2, moves in the engine order. Dev checks that v2 runs as
   intended (prompt, time per decision). If v2 is not better than v1 on dev, one other wording of
   the result may be tried on dev (the verdict first, "you win this battle" / "you lose this
   battle", then the details), and the better of the two goes to test. Nothing else is tuned.
2. **Test** (120 positions), run once: v1 and v2 in the engine order; v2 in one shuffled order
   (shuffle seed 1), to check that it follows the results and not a place in the list; the
   baselines.
3. **Main result**: the difference in accuracy v2 − v1 on test, with a 95 % paired bootstrap
   interval (10,000 resamples of the positions, seed 0) and an exact McNemar test on the positions
   where only one of the two is right, two-sided, α = 0.05. Accuracy is over the balanced sample,
   so it is the mean of the accuracies of the 3 kinds.
4. **Secondary**, described but not tested: accuracy per kind; share of attacks on `pass`
   positions (the error v2 is made for); p(good); the accuracy reweighted to the share of each kind
   among the candidates (closer to what games ask); tokens and seconds per decision.
5. **Regression check**: v2 on the 24 dev positions of the first benchmark (all 12 categories,
   battles or not), against v1 on the same positions (§6.2); descriptive, since these positions
   were used to design v1.
6. **Games**: v2 against the scripted and the random bot, 30 games each, on the seeds of runs A and
   B of §8.6, compared game by game with v1 (exact McNemar). Damage dealt and turns are described.
7. Nothing is changed after the test run.

With 120 test positions and paired answers, an interval on the difference is about ±10 points
wide if a third of the positions change result between v1 and v2: large effects show, small ones
do not.

### 9.4 Dev results, and a change of plan

**First dev runs** (60 positions, engine order):

| Run | Accuracy [95 % CI] | pass | attack | choose | Attacks when passing is right | p(good) | s / decision |
|---|---|---|---|---|---|---|---|
| v1 | 0.500 [0.383, 0.633] | 0/20 | 20/20 | 10/20 | 20/20 | 0.481 | 15.1 |
| v2, result after each attack | 0.517 [0.383, 0.650] | 0/20 | 20/20 | 11/20 | 20/20 | 0.514 | 16.6 |

v2 is right on 1 more position than v1 (exact McNemar p = 1): no effect. In all 20 `pass`
positions it still attacks, and gives the phase moves 0.3 % to 5 % of probability, although the
line of the attack ends with "Result: your Feral Imp is destroyed and you lose 250 LP". It answers
the first label in 56 of the 60 positions (v1: 58), and the first label is an attack in every
position (the engine lists attacks first). The result written next to the move does not stop the
model from attacking: the error of §6.3 is not only a failure to compare two numbers.

**What is run next** (written after the runs above, before the runs below). §9.3 allowed one
other wording if v2 was "not better" than v1. One position out of 60 is not better in any useful
sense, so the rule is applied as it was meant:
1. v2 with the verdict first in the result ("Result: you lose this battle: your Feral Imp is
   destroyed and you lose 250 LP."), on dev, engine order;
2. a check that §9.3 did not plan: v2 with the moves shuffled (seed 1), on dev, to see whether the
   model follows the first place in the list or the word "Attack";
3. a change that §9.3 did not plan either: the attacks that can only lose are removed from the
   moves offered to the model (option `mask`), that is, the attacks whose result destroys no
   monster of the opponent and deals no damage, but destroys the attacker or costs LP. By the
   rule of the labels, such an attack is never better than not attacking, and a test checks on
   the 180 positions that it is never a good move. An answer of
   the opponent does not change this: it is the opponent's choice, and the traps of these decks
   make the result worse (Waboku, Castle Walls, Reinforcements, Just Desserts) or cost the
   opponent two monsters of its own (Two-Pronged Attack). It is the same reasoning as the pruning
   of phase-only decisions (§2): a move that can never be better is not offered (in reinforcement
   learning, action masking). When every attack is removed, the decision has only phase moves left
   and is pruned without the model. The prompt does not change: the examples keep their losing
   attacks, so the mask is the only difference with v2.

The version that goes to test: the better wording on dev (a tie keeps the first one), with the
removal of losing attacks if it raises the dev accuracy (on these positions it cannot lower it,
since it never hides a good move). Since this choice is made after reading dev, both v2 as planned
(the chosen wording alone) and the chosen version are run on test, and the test run stays the only
measure that played no part in the choice. The main result stays v2 − v1 (§9.3, point 3); the
chosen version is compared with v1 in the same way, and Holm's correction is applied to these two
p-values. The games of §9.3, point 6, are played by the chosen version.

**The runs decided above** (60 dev positions; the first two rows are the runs above):

| Run | Accuracy [95 % CI] | pass | attack | choose | Attacks when passing is right | p(good) | First move shown chosen | Model decisions | s / decision |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.500 [0.383, 0.633] | 0/20 | 20/20 | 10/20 | 20/20 | 0.481 | 0.97 | 60 | 15.1 |
| v2, result after each attack | 0.517 [0.383, 0.650] | 0/20 | 20/20 | 11/20 | 20/20 | 0.514 | 0.93 | 60 | 16.6 |
| v2, moves shuffled (seed 1) | 0.533 [0.400, 0.650] | 0/20 | 20/20 | 12/20 | 20/20 | 0.515 | 0.43 | 60 | 16.9 |
| v2, verdict first | 0.583 [0.450, 0.700] | 1/20 | 20/20 | 14/20 | 19/20 | 0.575 | 0.88 | 60 | 16.1 |
| v2, verdict first, losing attacks removed | 0.967 [0.917, 1.000] | 20/20 | 20/20 | 18/20 | 0/20 | 0.939 | 0.98 | 40 | 13.1 |

p(good), the first move shown and the seconds are over the decisions of the model (all 60, or 40
with the mask, whose 20 `pass` positions are decided without it).

- **The results are read, but only to rank attacks.** On the 20 `choose` positions, the
  probability of the good moves is higher with v2 than with v1 on 15 (median 0.39 → 0.85); on the
  20 `pass` positions, the probability of passing is higher on 9 only (mean 0.013 → 0.011).
- **It is not a bias for the first place.** With the moves shuffled, v2 chooses the first move it
  is shown in 43 % of the positions instead of 93 %, and its accuracy does not drop. In 10 of the
  20 `pass` positions a phase move came first in the list, and v2 still chose an attack in all 10.
  The error is a preference for attacking in the Battle Phase, which a written result does not
  overcome, even when it says that the attack loses.
- **The verdict helps a little.** Starting each result with "you win this battle" or "you lose
  this battle" makes v2 right on 4 more positions than the first wording and on none less (exact
  McNemar p = 0.125): 1 `pass` and 3 `choose` positions. On `pass` positions the probability of
  passing rises on 17 of 20 (mean 0.011 → 0.046) but stays far below that of attacking: the
  preference is weakened, not overcome.
- **The mask removes the error, by construction.** On the 20 `pass` positions every attack can
  only lose, so the decision is pruned without the model: right by the rule, not by the model. On
  `attack` positions the mask removes nothing. On the 20 `choose` positions it removes the losing
  attacks; in 10 of them every attack left is good, so attacking is enough, and in the 10 others an
  attack that loses nothing is still bad (a smaller gain than another attack, or an order that gives
  up damage). On these 10 real choices the agent is right on 8 with the mask, 8 with v2 and its
  verdict, 8 with v2, and 7 with v1: what the model adds over the rule is measured there.

**Chosen for test**, by the rule written above: the verdict wording (0.583 against 0.517), with
the mask (0.967 against 0.583). On the test positions, run once: v1; v2 with the verdict, for the
main comparison of §9.3; the same with the moves shuffled (seed 1); the same with the mask. The
games of §9.3, point 6, are played by `llm:outcomes,verdict,mask`.

### 9.5 Test results (run once)

The 4 runs listed above were run on Dec 21, after §9.4 was committed and pushed (`6978ba1`).
Nothing was changed after them. 120 positions, 40 of each kind.

| Run | Accuracy [95 % CI] | pass | attack | choose | Attacks when passing is right | p(good) | First move shown chosen | Model decisions | s / decision |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.492 [0.400, 0.583] | 0/40 | 40/40 | 19/40 | 40/40 | 0.471 | 0.98 | 120 | 11.0 |
| v2, verdict first | 0.600 [0.508, 0.683] | 0/40 | 40/40 | 32/40 | 40/40 | 0.584 | 0.86 | 120 | 12.9 |
| v2, verdict first, moves shuffled (seed 1) | 0.592 [0.500, 0.683] | 0/40 | 40/40 | 31/40 | 40/40 | 0.583 | 0.38 | 120 | 9.9 |
| v2, verdict first, losing attacks removed (chosen) | 0.967 [0.933, 0.992] | 40/40 | 40/40 | 36/40 | 0/40 | 0.930 | 0.95 | 80 | 8.1 |
| First legal move (no model) | 0.483 [0.392, 0.575] | 0/40 | 40/40 | 18/40 | 40/40 | | | | |
| Scripted bot (no model) | 0.992 [0.975, 1.000] | 40/40 | 40/40 | 39/40 | 0/40 | | | | |

As on dev, p(good), the first move shown and the seconds are over the decisions of the model.

**Main result (§9.3, point 3).** v2 is right on 0.600 of the test positions and v1 on 0.492:
+0.108 [+0.058, +0.167] (paired bootstrap). v2 is right on 13 positions where v1 is wrong, and
never the other way round: exact McNemar p = 0.0002. With Holm's correction over the two tests
planned in §9.4 (this one, and the chosen version against v1 below), the adjusted p-value is still
0.0002. v2 is better than v1 on positions that played no part in its design, by about as much as
on dev (+0.083).

**Where the gain comes from.** The 13 positions are all `choose` positions (19 → 32 of 40). In 26
of the 40, every bad attack is one that can only lose: v2 is right on 22 of these, v1 on 9.
In the 14 others (the real choices of §9.4), an attack that loses nothing is still bad. There v1
and v2 are both right on 10, and so is the first legal move. On the `choose` positions, the
probability of the good moves rises on 33 of 40 (median 0.12 → 0.90). The model uses the written
result to avoid an attack marked "you lose this battle" when another attack wins. It does not use
it to choose between two attacks that both win something.

**What v2 does not change.** On the 40 `pass` positions, v2 attacks every time, as v1 does. The
probability of passing stays close to zero (mean 0.012 → 0.018, higher on 22 positions of 40);
on dev it had risen a little more (0.013 → 0.046). When the only alternative to a losing attack is
to stop attacking, a result that says "you lose this battle" does not stop the model.

Reweighted to the share of each kind among the candidates (pass 19 %, attack 73 %, choose 8 %),
the accuracy only goes from 0.767 to 0.794. Most first battle decisions of a game are `attack`
positions, where v1 and v2 are both right, so v2 alone should change few games.

**Shuffled order.** With the moves shuffled, v2 chooses the first move it is shown in 38 % of the
positions instead of 86 %, and its accuracy does not change: −0.008 [−0.058, +0.042], 4 positions
gained and 5 lost (exact McNemar p = 1). In 23 of the 40 `pass` positions a phase move came first
in the list, and v2 still attacked in all 23. As on dev, the error is a preference for attacking
in the Battle Phase, not a preference for the first place in the list.

**The chosen version** (verdict first, losing attacks removed) is right on 0.967 of the
positions: +0.475 [+0.392, +0.567] against v1, 57 positions gained and none lost, exact McNemar
p = 1.4 × 10⁻¹⁷ (2.8 × 10⁻¹⁷ after Holm's correction). Its 40 `pass` positions are decided without
the model: every attack there can only lose, so the mask removes them all and the decision is
pruned. That part of the gain belongs to the rule, not to the model, and it holds by construction
on positions labelled like these. The model makes the other 80 decisions. On the 26 `choose`
positions where every bad attack can only lose, the mask leaves only good attacks (and the phase
moves), and the model attacks in all 26. On the 14 real choices it is right on 10, like v1 and v2.

**Where it is wrong.** The 4 errors of the chosen version are real choices:
- 2072-80 and 2315-84: the agent destroys a weaker monster when a stronger one could be destroyed
  instead (Trap Master, ATK 500, rather than Winged Dragon, Guardian of the Fortress #1, ATK 1400;
  Dark Titan of Terror, ATK 1300, rather than The Wicked Worm Beast, ATK 1400). The result says
  which monster is destroyed, not what it is worth, and for a monster in defense position the move
  shows only its DEF: its ATK is in the description of the board.
- 2256-52: the opponent has 600 LP. If both of its monsters are destroyed, a third attack goes
  through for the win, and only Dragon Zombie can destroy Koumori Dragon. The agent sends Dragon
  Zombie at Master & Expert, the attack that deals the most damage now (400), and the duel goes on.
  Winning here needs a plan of three attacks, not the result of one.
- 2034-93 is a label error, explained below.

The scripted bot is right on 13 of the 14 real choices. Its one-step rule (the strongest monster it
can destroy, with its weakest attacker that wins) takes into account the value of the target,
which the results do not give.

**A label error, found after the test run.** Reading the errors above, position 2034-93 looked
wrong. Dark Magician attacking Ancient Elf is labelled bad, although by the rules it ends the
battle like the labelled moves: both monsters of the opponent destroyed, 2,850 damage. The cause is
in the engine. When a monster is destroyed by battle, `destroy()` gives it back to its owner
before the damage is dealt to its controller (`src/engine/battle.py`, R-BAT-06), so the damage
goes to the owner. Here Ancient Elf belongs to the player and was brought back by the opponent's
Monster Reborn, so the player loses the 1,050 LP that the opponent should lose. v2's calculator
follows the rule and writes "the opponent loses 1050 LP".
- 5 of the 180 positions have a monster controlled by a player who does not own it. They were
  labelled again with the damage sent to the controller (the fix patched into the labelling
  process only; the engine is not changed). 2 test labels change: 2034-93 and 2304-30 become
  positions where every attack is good.
- The engine is frozen and maintained by Alex, so the bug is reported to him rather than fixed
  here. The stored labels are kept, so that every run is scored on the same labels.
- With the 2 labels corrected: v1 0.500, v2 0.608, the chosen version 0.975, the first legal move
  0.492, the scripted bot 0.992. v2 against v1 is still 13 positions to 0. No conclusion changes.

**Time and tokens.** The results make the prompt 8 % longer (538 tokens per decision against 497,
medians; at most 1,036) and the decision about 2 s slower (median 12.5 s against 10.3 s; both runs
were made in the morning). Most of the shuffled run and all of the run with the mask were made in
the evening, when the laptop was faster, so their seconds do not compare with the first two. One
decision of the shuffled run lasted the 6 hours that the laptop slept, and it is left out of the
mean.

### 9.6 Regression check: the first benchmark's dev positions

v2 with the verdict on the 24 dev positions of the first benchmark (12 categories, battles or not),
engine order, against v1 on the same positions (§6.2): 0.667 against 0.625, +0.042 [0.000,
+0.125]. It gives the same answer as v1 in 23 positions. The other one becomes right: in A3
(attack_best), Rogue Doll (ATK 1600) is attacked by Curse of Dragon (ATK 2000), which destroys it,
instead of Feral Imp (ATK 1300), which loses. The new line of the system prompt and the results in
the examples change no decision outside the Battle Phase.

With the losing attacks removed as well, the accuracy is 0.750, +0.125 [0.000, +0.250] against v1.
The two no_bad_attack positions (N1, N3) are now right, because every attack there can only lose
and the agent goes to Main Phase 2. Nothing else changes, and no position that v1 got right is
lost. These positions were used to design v1, so this is a check, not a measure.

### 9.7 Games

The series of §9.3, point 6, and runs A to C of §8.6 were played on the laptop on Dec 21 and 22,
in this order: v1 against the scripted bot (run A; 26 of its 30 games were played before the test
runs of §9.5, the last 4 after), the chosen version (`llm:outcomes,verdict,mask`) against the
scripted bot, v1 against the random bot (run B), the chosen version against the random bot, then
`llm:no-rules` against both bots (run C). Same model and revision, same seeds (42 to 71), and no
change to the agent between the series. The agent gave 0 invalid answers in the 180 games.

| First player | Opponent | Won | Win rate [95 % Wilson CI] | Turns (mean) | Damage dealt per game | LP lost per game |
|---|---|---|---|---|---|---|
| v1 (`llm`) | scripted | 1/30 | 3 % [1 %, 17 %] | 9.4 | 622 | 8,759 |
| v2 (`llm:outcomes,verdict,mask`) | scripted | 1/30 | 3 % [1 %, 17 %] | 12.0 | 707 | 8,932 |
| v1 not told the rules (`llm:no-rules`) | scripted | 1/30 | 3 % [1 %, 17 %] | 9.5 | 675 | 8,737 |
| v1 | random | 24/30 | 80 % [63 %, 90 %] | 17.5 | 7,533 | 2,508 |
| v2 | random | 27/30 | 90 % [74 %, 97 %] | 23.4 | 8,168 | 2,497 |
| v1 not told the rules | random | 23/30 | 77 % [59 %, 88 %] | 20.7 | 7,477 | 3,418 |

Damage counts every hit in full, the last one included, and a player may gain LP (Dian Keto the
Cure Master), so the damage dealt can exceed 8000. Win rates, intervals and paired tests come from
`python -m src.eval.winrate report` with the pairs below given as `--pair`; damage, from
`python -m src.agent.game_analysis replay <condition>`, which plays the recorded games again without the
model.

**Paired comparisons** (exact McNemar test on the 30 games, which every condition plays with the
same seeds, decks and turn order):
- **v2 against v1** (§9.3, point 6). Against the scripted bot, both win the same game and lose the
  29 others: p = 1. Against the random bot, v2 wins 4 games that v1 loses and loses 1 that v1
  wins: p = 0.375. The gain of the benchmark does not show in the games.
- **Told against not told the rules** (§8.6, A against C and B against C). Against the scripted
  bot no game changes result (p = 1); against the random bot, 3 games go to the told agent and 2 to
  the other (p = 1). Holm's correction over the four tests of §8.6 cannot change this. The two
  other tests (the tools, runs D and E) were not played with this model (§8.7).
- §8.6 expected only large effects to show in 30 games, and none does. Against the scripted bot
  there is almost nothing to compare: the three versions win the same single game (game 20, Yugi
  going first), a game that the scripted bot itself loses from the same seat.

**What the games say.**
- v1 and v2 win 80 % and 90 % of their games against the random bot, so the agent plays a sensible
  game. Against the scripted bot, a strong heuristic in this simplified game (it wins 30/30 against
  the random bot), both win 1 game of 30.
- v2 does in the games what its benchmark measured: it no longer attacks into stronger monsters.
  This is not what loses the games against the scripted bot, so no difference can show.
- Telling the agent the rules makes no difference that 30 games can show, against either bot.
- A 1.5B model on a CPU, reading the board once, is weak at strategy. Agent v3 works on this gap (§10).
  For the project as a whole, the win rate is supporting evidence (project plan), and what it must show is
  the difference with and without the retrieval tools, on the same games.

### 9.8 What the test says about agent v2

- The calculator helps where the model can use it. Choosing between attacks when one of them loses
  goes from 9 to 22 positions of 26 on test, and v2 beats v1 overall (p = 0.0002).
- A written "you lose this battle" does not make the 1.5B model stop attacking. A rule does (the
  mask). In v2, this decision is therefore made by the program, not by the language model.
- Limits. Only the first battle decision of a turn is measured. Positions where the opponent has a
  face-down monster are left out (44 % of the battle decisions with a legal attack). In games, v2
  often stops in front of a face-down monster because its result reads "unknown", a fault v1 does
  not have, and the benchmark could not see it. One model, one prompt and one shuffled order were
  tried, and the test set was run once.
- **Agent used for the tools ablation: v1.** In v1 the language model makes every decision, so a
  difference with and without the tools measures the tools, not the calculator or the mask. v2 stays
  an option (`llm:outcomes`), used by the demo to show the battles.

## 10. Agent v3: the same model, asked in another way

v3 keeps the model of v1 and v2: Qwen2.5-1.5B, same revision, on the laptop, without any training. It is
v2 with six more options, chosen one by one on dev data:
`llm:outcomes,verdict,mask,facts,examples,letters,judge,stay,useful`.

| 90 games against the scripted bot | Won [95 % Wilson interval] |
|---|---|
| v2 | 2 (2 %) [1 %, 8 %] |
| **v3** | **41 (46 %) [36 %, 56 %]** |
| The rules of v3 with a random choice, no model | 5 (6 %) [2 %, 12 %] |
| The scripted bot itself, in the same seat | 44 (49 %) [39 %, 59 %] |

This chapter sums up the work of Dec 24 to 28. The full record, with each rule written before the runs
that it judges and every intermediate result, is in the history of this file, §9.9 and §9.10 at commit
`1400301` (`git show 1400301:docs/agent.md`).

### 10.1 What loses the games of v2

**Both halves of its decisions.** In a direct test (Dec 24, protocol written before the games), v2 and the
scripted bot shared the decisions of the same player, on 60 games against this bot:

| Games won, of 60 | Battles and traps by v2 | Battles and traps by the bot |
|---|---|---|
| **Main Phases by v2** | 2 | 11 |
| **Main Phases by the bot** | 13 | 25 |

With the bot's Main Phases, v2 wins 13 games instead of 2 (exact McNemar p = 0.003). With the bot's battles
and traps, it wins about as many (11). So there are two faults to correct, not one.

**In the battles, it stops in front of a face-down monster** (§9.8). It attacks in 67 of the 137 decisions
where this is the best target; v1 did in 97 of 98. This habit is expensive: the scripted bot, given this
one alone, falls from 49.6 % to 29.1 % of games won against itself (1,000 games). It has two causes:

- *The result says "unknown".* Then the model often goes to the next phase. Without the results, on the same
  lists of ten moves at most, it attacks every time.
- *The long lists.* With more than ten moves, it stops whatever is written. 11 of these lists (11 to 27
  moves) were put to the model again, with one thing changed each time:

  | What the model reads | It stops | Probability of stopping (mean) |
  |---|---|---|
  | The list numbered 00, 01, 02..., as in the games | 11 of 11 | 0.62 |
  | The same list, labelled A, B, C... | 0 of 11 | 0.02 |
  | The same numbers, with the phase moves first in the list | 0 of 11 | 0.02 |
  | The list cut to ten moves, numbered 0 to 9 | 0 of 11 | 0.07 |

  So the length of the list is not the cause, the two-digit numbers are. The model seems to lose the link
  between its answer and a move, and goes to the end of the list, where the phase moves are.

**In the Main Phases, it hardly compares.** When v2 can summon or Set several monsters, it takes the first
one of the list in 91 % of the decisions (507 of 558), the scripted bot in 43 %. This list only follows the
order of the hand.

### 10.2 What changes

| Option | What it changes |
|---|---|
| `letters` | In a Battle Phase, the moves are labelled A, B, C...: one token each, whatever the length of the list |
| `judge` | Everywhere else, there is no list. After the board, the model is asked of each move alone "Is it the best move now?", and the move with the most probable "yes" is played. No move has a place before the others |
| `facts` | The calculator of v2 now covers the Main Phases and the traps: each move ends with what it does by the rules, starting with its verdict (`src/agent/facts.py`) |
| `examples` | Three more solved decisions in the prompt, from real games: an attack on a face-down monster and two Main Phases |
| `stay` | Two moves wait for Main Phase 2, which still allows them: the end of the turn, and the change to defense of a monster that can still attack |
| `useful` | Six kinds of moves that bring nothing are not offered, such as a trap that gives 500 ATK to a monster of the opponent, or a spell on one's own card (`is_useless` in `src/agent/facts.py`) |

| Move | What `facts` writes after it |
|---|---|
| Normal Summon Giant Soldier of Stone in attack position | "it is in danger: the opponent's Ryu-Kishin Powered (ATK 1600) can destroy it; it can destroy no monster of the opponent this turn" |
| Set Mystical Elf | "it is safe for now: no face-up monster of the opponent can destroy it; it cannot attack this turn" |
| Activate Trap Hole | "it destroys the opponent's Terra the Terrible (ATK 1200), which your Celtic Guardian (ATK 1400) can destroy in battle" |
| Go to the Battle Phase, with a monster to play | "you have no monster that can attack; a monster you play after that cannot attack this turn" |

- These texts only use what the agent sees: the board, the log and the rules. They describe a move and
  never say which one is better.
- *Checked against the engine* (`tests/agent/test_facts.py`): on every Main Phase move of 8 bot games and
  every answer in the response windows of 36, playing the move gives what the text says. Other tests check
  that the moves put off by `stay` are still legal in Main Phase 2, and that no move left out by `useful`
  leaves the player better off.
- *The three examples* are chosen by a rule (`choose_examples` in `src/agent/value_bench.py`) among 140
  decisions of games used for nothing else: those whose best move wins the most games above the second best.
- *Cost of the questions.* The board is read once, and all the questions of a decision in a single pass
  (`score_each` in `src/agent/llm.py`).
- The prompts of v1 and v2 do not change by a byte (`test_the_prompts_of_v1_are_unchanged_by_v2`).
- `judge` compares probabilities, so v3 plays with the local model. Mistral Medium, through the API, gives an
  answer without its probability: the five other options work with it, `judge` is refused.

**Tried and left out.** `odds` replaces "unknown" by a count: how many of the monsters that may lie face-down
are destroyed by the attack. The count is good (80 % announced, 76 % in fact, on 453 attacks), but it brings
nothing: with the letters and one solved example, the model already attacks. `orders` has the list read
twice, in the engine's order and backwards, to cancel the preference for a place in the list: 55 % more time
and no gain. Both are still options of the code.

### 10.3 A benchmark where a move is worth the games it wins

The benchmark of §9.2 has no face-down monster and no Main Phase, and its labels come from the battle alone.
The new one measures every kind of decision in the same unit (`src/agent/value_bench.py`).

1. *Value of a move* (`src/agent/move_values.py`). The cards that the player does not see are drawn again at
   random among those that are possible, the move is played, then the scripted bot finishes the game on both
   sides. The value is the share of 100 such games that the player wins. All the moves of a position get the
   same draws.
2. *Positions* (`data/agent_bench/value_positions.json`). 400 decisions of games between the two bots, on seeds
   used nowhere else, at most one per game and kind, drawn at random. Games already decided are left out: a
   first simulation, with other draws, must give the player between 10 % and 90 % of the games. No model
   plays any part in the choice.

   | Kind | Decision | dev | test |
   |---|---|---|---|
   | `hidden` | Battle Phase, ten moves at most, the best target is face-down | 40 | 60 |
   | `main` | Main Phase with a monster to play or to turn, or a spell to activate, ten moves at most | 40 | 60 |
   | `long` | More than ten moves | 40 | 60 |
   | `window` | Response window: activate a trap or not | 40 | 60 |

   The Main Phases where the only question is to Set a trap or not are left out, since this choice costs
   nothing: the scripted bot that forgets these traps as often as v2 wins as many games (−0.4 points,
   95 % interval −1.2 to +0.3, on 1,000 games).
3. *Whole turns* (`src/agent/turn_bench.py`, `data/agent_bench/turn_positions.json`: 60 for dev, 60 for test).
   They were added during dev, when the first runs showed what a single move does not see. A player that goes
   to the next phase with a monster in its hand loses nothing there, since the bot plays the monster a moment
   later. Here the agent makes every decision of its turn, and the position that it leaves is valued in the
   same way, on 200 games.

*What it cannot say.* A move is worth what it brings when the scripted bot plays the rest of the game, and this
bot is not perfect.

### 10.4 Protocol

Written on Dec 25, after the positions were built and before any model was run on them. The points marked
"added" were written later, during dev, but before the test.

1. **Everything is chosen on dev**, by rules written before the runs that they judge, with one exception
   (§10.5).
2. **Test on the positions**, run once: v2 and v3 on the 240 test positions. *Main result:* the mean value of
   the moves chosen by v3 minus that of v2, with a 95 % paired bootstrap interval (10,000 resamples of the
   positions, seed 0). v3 is better if the interval is above 0.
3. **Games:** v2 and v3 against the scripted bot, on 90 games (seeds 42 to 131): the 60 of §10.1, already played
   by v2, and 30 new ones. The test is the exact McNemar on the 90 games, two-sided, α = 0.05. The faults that
   v3 corrects were found in the first 60, so the new ones are also described apart. If v3 won as often as
   the player with the bot's battles (11 of 60), this test would find the difference 9 times out of 10.
4. **Described, not tested:** each kind of decision; the 120 test positions of §9.2, to see whether something is
   lost in the simple battles; the 60 test turns (added); the 30 games of §9.7 against the random bot (added);
   tokens and seconds.
5. **A control** (added). v3 is offered fewer moves than v2, so a player without any idea does better too. The
   rules of v3 with a random choice in place of the model (`ChanceModel` in `src/agent/game_analysis.py`) show
   what comes from the rules. What v3 does beyond comes from the model.
6. Nothing is changed after the test run.

### 10.5 Dev: from the first version to the final one

The numbers are games won out of 100 after the chosen moves (or after the whole turn).

| Question | Result on dev | What is kept |
|---|---|---|
| Which way of asking? | A list with letters 58.4, the list in two orders 57.9, each move alone 58.7 (v2: 56.4). The list is better in front of a face-down monster (72.5 against 66.5), the questions are better in the response windows (55.5 against 49.2) | A list in the Battle Phases, a question for each move elsewhere |
| Which wording of the facts? | With the verdict first, and a text for the traps too: 56.7 on `main`, `long` and `window`, against 56.0 | The second wording |
| Does each option help? | Without `facts`: −3.1 on `main` and `window`. Without `examples`: −1.0 on `hidden` and `main`. Without `odds`: +0.1 on `hidden` | `facts` and `examples`, not `odds` |
| Does it finish its turn? | 11 turns of 60 end with a monster left to play. The end of the turn now waits for Main Phase 2, the phase moves say what the player gives up, and the examples show when not to go to the next phase: 0 turns of 60, and 55.9 instead of 54.0 | These three corrections |
| Why does it turn monsters to defense before the battle? | 14 times in 60 turns, the bot never. Another text changed nothing. This move now waits for Main Phase 2 too: 56.8 instead of 55.9 | The rule in `stay` |
| What still looks absurd in 8 trial games? | It could give 500 ATK or DEF to a monster of the *opponent* 3 times, and did it 3 times. The moves that bring nothing are no longer offered: 57.3 instead of 56.8 | `useful` |

The plan of Dec 25 kept a single way of asking, and allowed one other wording of the facts. The mix of two ways
was chosen after the first runs had been read. `stay` and `useful` were added when later runs showed a fault, each
with a rule written before its own runs. So dev was used more than planned, and only the test counts.

| Dev, games won out of 100 | v2 | v3, final | Scripted bot | v3 minus v2 (95 % interval) |
|---|---|---|---|---|
| One move, 160 positions | 56.4 | **61.0** | 61.0 | +4.6 [+2.9, +6.4] |
| A whole turn, 60 turns | 46.3 | **57.3** | 57.5 | +11.1 [+7.3, +15.2] |

These are the data on which v3 was chosen, so these numbers are optimistic. The test says what is left.

### 10.6 Test on the positions and on the turns (run once)

Dec 26 and 27, code of commit `c8ee180`.

| Test, games won out of 100 | v2 | v3 | Scripted bot | v3 minus v2 (95 % interval) | v3 worth more, less |
|---|---|---|---|---|---|
| **One move, 240 positions** | 56.0 | **63.1** | 63.2 | **+7.1 [+5.3, +9.2]** | 105, 22 (sign test p = 4e-14) |
| `hidden`, 60 | 67.8 | 74.8 | 76.1 | +7.0 [+4.4, +9.9] | 29, 3 |
| `main`, 60 | 52.6 | 59.4 | 60.0 | +6.8 [+2.0, +12.2] | 16, 7 |
| `long`, 60 | 50.5 | 58.3 | 57.2 | +7.8 [+4.6, +11.2] | 38, 8 |
| `window`, 60 | 52.9 | 59.9 | 59.5 | +6.9 [+3.2, +11.2] | 22, 4 |
| **A whole turn, 60 turns** | 45.2 | **53.1** | 53.3 | +7.9 [+4.3, +11.9] | 35, 13 (p = 0.002) |

- *Main result: v3 is better than v2.* The gain is about the same in the four kinds of decisions, and it is not
  smaller than on dev.
- *v3 decides as well as the scripted bot*: −0.1 [−0.9, +0.7] on the positions, −0.2 [−2.1, +2.1] on the turns. A
  turn where nothing is played is worth 39.1.
- *What comes from the model.* The control separates it from the rules:

  | Test, 240 positions | A random choice among its moves | The choice of the model | Difference (95 % interval) |
  |---|---|---|---|
  | v2 | 57.5 | 56.0 | −1.5 [−3.2, +0.0] |
  | v3 | 59.5 | 63.1 | +3.6 [+2.7, +4.6] |

  In these decisions, the model of v2 chose no better than chance. Of the 7 points gained, 2 come from the moves
  that v3 no longer offers and 5 from the choices of the model. The model is the same in both versions: what
  changes is what it reads and how it is asked.
- *The faults of §10.1.* In front of a face-down monster, v2 stops 32 times out of 60, v3 4 times, the bot never.
- *The simple battles of §9.2.* v3 is right 115 times out of 120, v2 116 times: nothing is lost there.
- *Cost.* 693 tokens read per decision on average, all its questions together, against 537 for v2. On dev, v2
  took 11 s per decision and v3 22 s.

### 10.7 Games

Dec 27 and 28, code of commit `c8ee180`, read once, when the last game was played.

| Against the scripted bot | Won, of 90 [95 % interval] | Of the 60 of §10.1 | Of the 30 new ones | LP margin at the end (mean) |
|---|---|---|---|---|
| v2 | 2 (2 %) [1 %, 8 %] | 2 | 0 | −7,071 |
| **v3** | **41 (46 %) [36 %, 56 %]** | 26 | 15 | −911 |
| The rules of v3 with a random choice | 5 (6 %) [2 %, 12 %] | 2 | 3 | −7,019 |
| Scripted bot | 44 (49 %) [39 %, 59 %] | 25 | 19 | −173 |

- *Main result: v3 wins more games than v2.* It wins 39 games that v2 loses, and loses none that v2 wins (exact
  McNemar p = 4e-12). The gain is as large on the 30 new games: 15 wins against 0, and 7,022 LP more at the end
  of a game [+4,533, +9,528].
- *The choices of the model win these games.* With the same rules and a random choice, 5 games are won. Between
  this player and v3, 38 games go to v3 and 2 to chance (p = 1e-9).
- *v3 plays at the level of the scripted bot.* 34 games are won by both, 7 by v3 only and 10 by the bot only: −3
  points, with a 95 % interval of [−12, +6]. It is the same with each deck: v3 wins 14 games of 46 with Yugi's and
  the bot 15, 27 of 44 with Kaiba's and the bot 29.

**What changes on the table.** The games were played again without the model, from its recorded answers
(`python -m src.agent.game_analysis replay`). They all end the same way as the first time.

| 90 games against the scripted bot | v2 | v3 | Scripted bot |
|---|---|---|---|
| LP dealt per game | 948 | 4,533 | 4,871 |
| LP lost per game | 8,824 | 5,618 | 5,118 |
| Decisions with a direct attack on offer (the model attacks every time) | 36 | 276 | |
| Attacks, when the best target is face-down | 61 of 175 | 226 of 235 | |
| Normal Summons of a monster weaker than the opponent's strongest face-up one | 62 % | 29 % | 0 % |
| Same move as the bot: Main Phases | 35 % | 44 % | |
| ... Battle Phases | 45 % | 72 % | |

v3 attacks the face-down monsters, so it gets a direct attack on offer 276 times instead of 36, and deals nearly
five times as much damage. It does not copy the bot: in the Main Phases, it plays the bot's move in less than half
of its decisions, and wins about as many games.

**Next to Mistral Medium.** The first 30 of these games are also those of the tools ablation
(`reports/tools_ablation.md`), played by Mistral Medium with the prompt of v1. It wins 8 of them without the tools
and 7 with the tools; v2 wins 1, v3 11. Between v3 and Mistral Medium without the tools, 4 games are won by v3 only
and 1 by Mistral Medium only (exact McNemar p = 0.38), so these games do not separate them. The comparison was not
planned, and it mixes two things, the model and the way it is asked.

**Against the random bot**, on the 30 games of §9.7: v3 wins 29 games, v2 27, v1 24, the scripted bot 30.

**Cost.** 22 decisions of the model per game, with 634 tokens and 23 s each on average: 8 to 9 minutes of thinking
per game. No invalid answer in the 120 games.

### 10.8 What v3 shows, and its limits

With the same model of 1.5 billion parameters, without any training, the agent goes from 2 % to 46 % of games won
against the scripted bot. What changed is the text, which says what each move does; the question, which is about one
move at a time instead of a long list; and the moves on offer, without those that bring nothing. Each change answers
a fault that had been measured first.

**Limits.** The scripted bot looks one move ahead: to play at its level is not to play well. It is also the player
that finishes the games of the benchmark, so v3 was chosen in games played its way, and nothing here says how it
does against a person. One model and two decks. v3 does not use the tools: `judge` was built without them, and in
the ablation they did not help to win.

**Leads for a next version**, from the errors of the test:
1. *Moves that do the same thing share the answer.* In position 5088-36, three attacks on the same monster get 0.20,
   0.18 and 0.24, and the end of the phase wins with 0.37. A first question (attack or not), then the choice of the
   attacker, would avoid this.
2. *Clear errors remain in the Main Phases.* In 5304-114, v3 has no monster in front of two of the opponent's, and
   Dark Hole in its hand would destroy both. It ends its turn: 10 games won out of 100 instead of 55.
3. *The even trade.* In 5256-42, its only monster attacks a monster of the same ATK. Both are destroyed, and its
   field is empty in front of another monster: 24 games instead of 56. The text says that both are destroyed, not
   what is left on the field.
4. *The other options with Mistral Medium.* All but `judge` work with it, and none has been tried.
