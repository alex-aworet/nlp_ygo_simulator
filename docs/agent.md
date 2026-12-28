# The LLM duel agent

Code: `src/agent/`. Tests: `tests/agent/` (a fake LLM, no download needed). Contract with the
engine: `docs/engine_contract.md`; with the lookup tools: `docs/tools_contract.md`. Install and
commands: the "LLM agent" section of the README.

**Reading guide.** For an overview, §1 (one decision) and §6.5 (what the agent can and cannot do).
For the reasons and the evidence, §2 (why each choice), §3 (every setting), §5 (benchmark protocol)
and §6 (results, with the errors). §4 holds the measurements of size and speed. §8 is about full
games: the four versions of the agent, the matches against the bots, another agent or a human,
and the plan of the runs. §9 is agent v2: the result of each attack written in the move text, its
benchmark of 180 battle positions generated from bot games and labelled by the engine, and its
protocol and results; §9.7 holds the games of v1 and v2 and where they are lost, §9.8 sums up
what the test showed, and §9.9 tests directly which half of the decisions loses the games: both
do, and it measures which habits of the agent cost the most. §9.10 is agent v3, built on these
findings: its benchmark, where each move is worth the games won after it, its protocol, its test and
its 90 games. It wins 46 % of them against the scripted bot, where v2 wins 2 %.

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
(engine contract §3). With tools on, the model decides whether to look something up and what,
from a menu built from the cards involved in the legal moves and the visible cards. A card is
found by its exact name (a list of the 61 card names of the 2 decks, like a gazetteer), and a rule
by BM25 over the `###` sections of `RULES.md`. The result is cited by its section ID
(`[R-EFF-09]`).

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
| `max_card_options` | 5 | Keeps the menu under 10 options (one-digit labels) | — |
| `LOG_LINES` | 8 | Last events of the view (which holds 30) shown to the model | Token count, §4 |
| `rule_words` | 70 | Words kept from a returned rule or card text | — |
| Decoding | greedy | Reproducible: same position, same answer | — |
| BM25 `k1`, `b` | 1.5, 0.75 | Usual defaults, not tuned | `tests/agent/test_lookup.py` |
| Random bot `keep_playing` | 0.8 | Same policy as the random player of `src/engine/play.py` | — |

Nothing is tuned on the test positions: settings are chosen on the dev positions only, then the
test positions are run once (§5).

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
played for the agents without tools (§9.7), and a direct test looks for the decisions that lose
them (§9.9). Agent v3 answers it: on new positions, its moves are worth 63.1 games won out of 100
against 56.0 for v2, and it wins 41 of its 90 games against the scripted bot, where v2 wins 2
(§9.10). The games with the tools wait for the team's tools.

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
- Human against agent: `python -m src.agent.duel` (README, "Matches"). Seat 0 holds Yugi's deck and
  seat 1 Kaiba's, as in Alex's terminal duel, whose board, log and replays it reuses. A spectator
  sees, after each decision of an agent, its lookups with their results and its probabilities for
  its best moves. A human player only sees how sure the agent was and how many lookups it made: a
  lookup or a probability could name a card the agent holds or has set. The full decisions are
  saved in `results/agent_logs/duels/`, next to the replay.
- The demo page: `python -m app.demo` (README, "Matches"). It has the same rule for hidden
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
telling it the rules changes no result that 30 games can show. Runs D to F wait for the team's
tools.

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
`python -m src.agent.game_analysis replay <condition>` (below).

**Paired comparisons** (exact McNemar test on the 30 games, which every condition plays with the
same seeds, decks and turn order):
- **v2 against v1** (§9.3, point 6). Against the scripted bot, both win the same game and lose the
  29 others: p = 1. Against the random bot, v2 wins 4 games that v1 loses and loses 1 that v1
  wins: p = 0.375. The gain of the benchmark does not show in the games.
- **Told against not told the rules** (§8.6, A against C and B against C). Against the scripted
  bot no game changes result (p = 1); against the random bot, 3 games go to the told agent and 2 to
  the other (p = 1). Holm's correction over the four tests of §8.6 cannot change this. The two
  other tests (the tools, runs D and E) wait for the team's tools.
- §8.6 expected only large effects to show in 30 games, and none does. Against the scripted bot
  there is almost nothing to compare: the three versions win the same single game (game 20, Yugi
  going first), a game that the scripted bot itself loses from the same seat in the check without
  the model below.

**Where the games against the scripted bot are lost.** Written after the series were read:
descriptive, with no test. The engine and the bots are deterministic, and the runner stores the
answer of every decision of the model, so each game can be played again without the model
(`src/agent/game_analysis.py`; a test replays games played with a fake model). The 180 replays end
exactly like the recorded games: same winner, turns, LPs and numbers of decisions. At each decision
of the agent, the scripted bot was also asked what it would play in the same position. Its choice
is a reference, not a label. **The conclusion drawn here was then tested: §9.9 finds it half right.**

| Against the scripted bot, 30 games | v1 | v2 |
|---|---|---|
| LP lost per game | 8,759 | 8,932 |
| ... to direct attacks | 7,097 | 7,038 |
| ... in battles the agent started | 1,363 | 110 |
| ... in battles the bot started | 232 | 1,717 |
| ... to card effects | 67 | 67 |
| Battle Phases of the bot where the agent had no monster | 64 of 132 (48 %) | 40 of 172 (23 %) |
| Battle decisions where an attack could only lose | 54; such an attack chosen 51 times | 77; never offered (46 decided without the model) |
| Normal Summons of a monster weaker than the bot's strongest face-up monster | 55 of 84 (65 %) | 78 of 112 (70 %) |
| Main Phase decisions where the bot would Tribute Summon; the agent did in | 14; 6 | 16; 7 |
| Decisions of the model where the bot would play the same move: Main Phases | 30 % of 342 | 28 % of 388 |
| ... Battle Phase | 30 % of 89 | 56 % of 72 |

- **The correction works in the games.** v1 chose an attack that could only lose in 51 of the 54
  Battle Phase decisions where one was legal, and lost 1,363 LP per game in battles it started. v2
  never chose one. The 110 LP per game it still lost in battles it started come from 5 attacks on
  face-down monsters, whose DEF is hidden, so the result is unknown and the attack is not removed
  (2,700 LP in all), and from 2 attacks turned by a trap of the bot (Reinforcements, Castle Walls:
  600 LP). In the Battle Phase, the model now plays the bot's move in 56 % of its decisions instead
  of 30 %.
- **The LP saved are lost on the bot's turn.** The monsters that v1 sent into stronger ones, v2
  keeps, but they stay weaker than the bot's: the bot destroys them on its own turn, and the LP lost
  in battles the bot started go from 232 to 1,717 per game. The total does not move (8,759 against
  8,932), the games last 2.6 turns longer, and the bot still wins 29 games of 30, 15 of them (v1:
  20) with its 8000 LP or more.
- **The games are lost in the Main Phases.** About 80 % of the LP lost go to direct attacks: the
  agent often has no monster left when the bot attacks. 65 to 70 % of its Normal Summons put in
  attack position a monster weaker than the bot's strongest face-up monster, which the bot can then
  destroy; in that case the bot Sets its own monster (`src/engine/bots.py`). The agent Tribute
  Summons in fewer than half of the decisions where the bot would. In the Main Phases the model
  plays the bot's move in 28 to 30 % of its decisions, with or without the results: v2 changes
  nothing there, and was not made to. (§9.9: the Main Phases are only half of the answer, and these
  summons in attack position cost next to nothing.)

**A check without the model.** If the Main Phases decide these games, playing them badly should
cost a player much more than playing the Battle Phase badly. The scripted bot was put in the
agent's seat, on the same 30 games, with one phase played by a simpler policy
(`python -m src.agent.game_analysis phases`; the response windows stay the bot's):

| In the agent's seat | Against the scripted bot | Against the random bot |
|---|---|---|
| Scripted bot | 11/30 | 30/30 |
| Scripted Main Phases, first legal move in the Battle Phase (an attack whenever one is legal: v1's error) | 8/30 | 30/30 |
| Scripted Main Phases, random Battle Phase | 6/30 | 30/30 |
| Random Main Phases, scripted Battle Phase | 1/30 | 29/30 |
| Random bot | 0/30 | 18/30 |

Against the scripted bot, attacking whenever possible costs the bot 3 of its 11 wins (exact McNemar
p = 0.25), a random Battle Phase 5 (p = 0.06), and random Main Phases 10 (p = 0.002), which brings
it down to the agent's single win. In these games the Main Phases weigh more than the Battle Phase,
where v2 acts. The benchmark of §9.2 measured the decision v2 was made for, and v2 gets it right in
the games too, but that decision is not the one that loses them. Against the random bot, even
random Main Phases win 29 games of 30, so these games tell little about either phase. (This check
tried v1's error in the Battle Phase. §9.9 finds that v2 has another one, which costs far more.)

**Against the random bot**, v2 wins 3 more games than v1 (27 against 24, p = 0.375, above). It
loses 392 LP per game in battles it starts instead of 975, all of them in 23 attacks on face-down
monsters, whose result is unknown. Its games are longer, as against the scripted bot (23.4 turns
against 17.5).

**What the games say.**
- In the games, v2 does what the benchmark measured: it no longer attacks into stronger monsters.
  Against the scripted bot this is not what loses the games, so v1 and v2 both win 1 game of 30
  and no difference can show.
- The games are lost in the Main Phases: summons in attack position of monsters the opponent can
  destroy, few Tribute Summons, and a field that is often empty. No benchmark of the project
  measures these decisions yet. The method of §9.2 would carry over: Main Phase positions taken
  from bot games, and facts computed by a program and written in the move text, for example which
  face-up monster of the opponent could destroy the monster summoned. This reading came after the
  results, so it was tested on new games (§9.9). It is half right: the other decisions lose about as
  many games as the Main Phases, because v2 often stops in front of a face-down monster.
- Telling the agent the rules makes no difference that 30 games can show, against either bot.

### 9.8 What the test says about agent v2

- The calculator helps where the model can use it. Choosing between attacks when one of them loses
  goes from 9 to 22 positions of 26 on test, and v2 beats v1 overall (p = 0.0002).
- A written "you lose this battle" does not make the 1.5B model stop attacking. A rule does (the
  mask), and a test checks that it never hides a good move. In the agent that plays the games,
  this decision is therefore made by the program, not by the language model.
- What is left is the value of the target and the order of the attacks. A one-step rule (the
  scripted bot) covers it; the model does no better there than the first legal move, with or
  without the results.
- Limits. Only the first battle decision of a turn is measured. Positions where the opponent has a
  face-down monster are left out (44 % of the battle decisions with a legal attack; §9.9 shows that
  v2 has a fault there), and so are the opponent's answers to an attack. One model, one prompt and
  one shuffled order were tried, and the test set was run once. The 14 real choices are too few to
  tell the model from the first legal move.
- In the games (§9.7), v2 no longer attacks into stronger monsters, but this is not what loses the
  games against the scripted bot: v1 and v2 both win 1 game of 30. §9.9 looks for what loses them:
  the Main Phases, which this benchmark does not measure, and, for about as many games, a fault that
  v2 has and v1 had not.

### 9.9 Direct test: which half of the decisions loses the games

§9.7 reads the games against the scripted bot as lost in the Main Phases. That reading was written
after the results, so it is only a hypothesis. This section tests it: the agent plays again, with
half of its decisions made by the scripted bot.

**Protocol.** Written on Dec 24, before any of the new games was played.

1. **Players.** Each decision of a player is either in a Main Phase (summon, Set, activate a spell,
   change a position, go to the next phase) or outside: to attack or not in the Battle Phase, and
   to activate a trap or not in the response windows. Crossing the two halves with who decides
   gives four players (`HalfAgent` in `src/agent/game_analysis.py`):

   | Player | Main Phases | Battle Phases and response windows |
   |---|---|---|
   | `alone`: v2, as in §9.7 | agent | agent |
   | `main` | scripted bot | agent |
   | `battle` | agent | scripted bot |
   | `bot` | scripted bot | scripted bot |

   The agent is `llm:outcomes,verdict,mask` in the three cases: same model and revision, same
   prompts, nothing tuned again.
2. **Games.** Each player plays the same 60 games against the scripted bot, with the team's runner:
   the 30 of §9.7 (seeds 42 to 71) and 30 new ones (72 to 101). The hypothesis comes from the first
   30, so it should also hold on games it does not come from. The 30 games that v2 has already
   played are kept.
3. **Main result**, the only test: the wins of `main` against those of `alone` on the 60 games,
   exact McNemar, two-sided, α = 0.05.
4. **Secondary**, described but not tested: `battle` against `alone`; the LP margin at the end of
   the game (LP of the agent minus LP of its opponent, an LP below 0 counted as 0), with a 95 %
   paired bootstrap interval on each difference (10,000 resamples of the games, seed 0); the first
   30 games and the 30 new ones apart; where the LP are lost, from the replays of §9.7.
5. **What is expected.** The check without the model of §9.7, extended to the 60 games
   (`phases --n 60`), gives the references. With the scripted bot's Main Phases, the bot wins 25 of
   the 60 games and a player that attacks whenever it can wins 24. With random Main Phases and the
   bot's Battle Phases, 4. v2 attacks almost always and never at a known loss, so `main` should
   come close to the first two. It may win a little less often because of its traps: in its 17
   response windows against the scripted bot (§9.7), v2 activated a trap 17 times, where the bot
   waits for a useful moment.
6. **How the result will be read**, fixed now:
   - `main` wins more games than `alone`, and `battle` stays near `alone` (a few wins, like the 4
     of the last reference): the reading of §9.7 holds, and the next version of the agent must work
     on the Main Phases.
   - Both win clearly more: each half loses games on its own.
   - `main` does not win more: the reading of §9.7 is wrong, whatever the replays suggest.
7. **Why 60 games and not 30.** If `main` won as often as the two references do on the first 30
   games (11 and 8 wins), a test on 30 games would miss the difference 8 % and 39 % of the time.
   With 60 games, this falls to 2 % or less (games won independently of each other, `alone` winning
   1 in 30 as in §9.7).
8. **Same agent as in §9.7.** The new games use the low-memory mode of the model
   (`src/agent/llm.py`), which computes the same numbers with less memory. This was checked before
   the series: games 2 and 20 of §9.7, played again with the real model, give the same 66 answers
   and the same ends, and no probability moves by more than 0.0001.
9. The main test is computed once, when its two series are complete (`halves --read` refuses
   before that), and nothing is changed after the first game.

**Results.** The 210 new games were played on Dec 24: two in the first night, before the laptop
stopped, and the others in the evening, in one go (6 h 18 min). No game failed and the agent gave no
invalid answer. Played again without the model, the 240 games end exactly like the recorded ones.

| Games won, of 60 | Other decisions by the agent | Other decisions by the bot |
|---|---|---|
| **Main Phases by the agent** | 2 (`alone`) | 11 (`battle`) |
| **Main Phases by the bot** | 13 (`main`) | 25 (`bot`) |

| | `alone` | `main` | `battle` | `bot` |
|---|---|---|---|---|
| Win rate [95 % Wilson CI] | 3 % [1 %, 11 %] | 22 % [13 %, 34 %] | 18 % [11 %, 30 %] | 42 % [30 %, 54 %] |
| Won in the first 30 games, in the 30 new ones | 1, 1 | 3, 10 | 4, 7 | 11, 14 |
| Games won only by this player, only by `alone` | | 12, 1 | 9, 0 | 24, 1 |
| LP margin at the end (mean) | −7,079 | −3,889 | −5,299 | −1,326 |
| ... difference with `alone` [95 % CI] | | +3,190 [+1,820, +4,608] | +1,780 [+792, +2,865] | +5,753 [+4,011, +7,463] |
| Turns (mean) | 13.4 | 18.4 | 14.2 | 14.6 |
| Damage dealt per game | 854 | 3,041 | 2,058 | 4,234 |
| LP lost per game | 8,802 | 7,375 | 7,959 | 5,797 |
| ... to direct attacks | 6,918 | 6,792 | 6,259 | 5,477 |
| ... in battles the bot started | 1,720 | 416 | 1,587 | 199 |

- **The test: the Main Phases lose games.** With the bot's Main Phases, the agent wins 13 games
  instead of 2: 12 games are won only by `main`, 1 only by `alone` (exact McNemar p = 0.0034). The
  30 new games, which played no part in the hypothesis, show it more clearly (10 wins against 1,
  margin +5,013 [+3,055, +7,092]) than the first 30 (3 against 1, +1,367 [−188, +3,103]).
- **The other half loses about as many.** `battle` does not stay near `alone`: it wins the same 2 games
  and 9 more. This is the second case of point 6: each half loses games on its own. Seen from the
  bot's 25 wins, the agent's Main Phases cost 14 and its other decisions 12.
- **The reading of §9.7 was half right**, and the expectation of point 5 was wrong: `main` stays far
  from the 24 and 25 wins of the players without the model that it was compared with.

**Why the other half loses games.** This part was written after the results were read: it explains
them, and it is not a test fixed beforehand. In the replays, the decisions of the model in the Battle
Phase are sorted by the best attack on offer, in the bot's order of preference. How often the model
attacks (§9.7: the 60 games of each version against the two bots):

| Best attack on offer | v1 in §9.7 | v2 in §9.7 | v2 in `main` |
|---|---|---|---|
| A direct attack | 140 of 140 | 118 of 118 | 99 of 99 |
| An attack that wins if no trap answers it | 89 of 89 | 152 of 152 | 88 of 90 |
| An attack on a face-down monster | 97 of 98 | **67 of 137** | **63 of 170** |
| Another one (it draws, loses or changes nothing) | 60 of 60 | 21 of 21 | 9 of 9 |

v2 often stops in front of a face-down monster, and v1 did not. To find the cause, the 240 decisions
of `main` and `alone` whose best attack is on a face-down monster were put to the model again, with
the same moves but without the results, which are then written nowhere in the prompt
(`python -m src.agent.habits ask llm:mask`). The model attacks in 188 of them, where v2 attacked in
95. The number of moves on offer separates two causes:

| Moves on offer | Decisions | v2 stops | The model stops without the results |
|---|---|---|---|
| Up to 10 | 184, in 53 games | 94 (51 %) | 0 |
| More than 10 | 56, in 8 games | 51 (91 %) | 52 (93 %) |

- **The results that say "unknown".** In the 94 short lists where v2 stops, every attack ends with
  the same result: "unknown, the face-down monster's DEF is hidden". Without the results, the model
  attacks every time. In game 0 of `main`, Curse of Dragon (2000 ATK) faces one hidden monster, and
  no monster that the opponent's deck can Set without a Tribute has more than 1500 DEF. v2 goes to
  Main Phase 2; without the results, the model attacks with a probability of 0.99. (The results were
  removed from the examples of the prompt too, so the control does not say which words matter.)
- **The long lists.** With nine attacks or more on offer, on crowded fields, the model stops whatever
  is written. The only stop of v1 (97 of 98) comes from such a list too. From the 11th move on, the
  labels have two digits. Whether the cause is these labels, the length of the list or the crowded
  field was not separated.
- **The chances do not guide it.** The agent knows which deck it faces. In the 145 decisions where v2
  stops, its strongest attacker beats on average 89 % of the monsters that this deck can Set without
  a Tribute, and all of them in 82. Where it attacks, 87 %.
- **Attacking pays.** The 61 attacks on a face-down monster that took place in `main` destroyed it
  48 times. They cost 61 LP each on average and, in all, one monster and two Set traps (the flip
  effects of Man-Eater Bug and Trap Master). The turns left without an attack give the opponent
  time: `main` deals 3,041 damage per game against 4,234 for `bot`, in games about 4 turns longer.
- **The benchmark could not see it.** §9.2 left out the positions with a face-down monster, since
  the result of the attack is hidden there. On the others v2 scores 0.97 against 0.49 for v1 (§9.5);
  on these it has a fault that v1 had not, and only the games could show it.

**What each habit costs.** The 2,405 decisions of the model in the three series were set against
the bot's in the same position, and the differences that come back sorted into ten habits. The bot
then played 1,000 other games against itself with one habit at a time, as often as the model shows
it (`python -m src.agent.habits`, no model needed):

| The bot with a habit of the model | How often, when it can | Games won | Difference, in points [95 % CI] |
|---|---|---|---|
| None: the bot itself | | 49.6 % | |
| *Outside the Main Phases* | | | |
| Stops in front of a face-down monster | 134 of 220 (61 %) | 29.1 % | **−20.5 [−23.1, −18.0]** |
| Activates a trap that the bot keeps | 52 of 53 (98 %) | 47.3 % | −2.3 [−3.4, −1.3] |
| *In the Main Phases* | | | |
| Sets a monster that the bot summons in attack position | 79 of 286 (28 %) | 41.8 % | −7.8 [−9.7, −6.0] |
| Activates a spell that the bot keeps | 46 of 145 (32 %) | 45.9 % | −3.7 [−4.9, −2.5] |
| Changes a position that the bot keeps | 48 of 365 (13 %) | 46.0 % | −3.6 [−4.8, −2.4] |
| Leaves out a spell that the bot activates | 186 of 277 (67 %) | 47.1 % | −2.5 [−4.1, −0.9] |
| Leaves out a Tribute Summon | 33 of 61 (54 %) | 48.5 % | −1.1 [−2.6, +0.4] |
| Leaves out a trap that the bot Sets | 148 of 301 (49 %) | 49.2 % | −0.4 [−1.2, +0.3] |
| Takes another monster than the bot | 119 of 495 (24 %) | 49.4 % | −0.2 [−1.8, +1.4] |
| Summons in attack position a monster that the bot Sets | 254 of 368 (69 %) | 49.7 % | +0.1 [−1.3, +1.5] |
| *Together* | | | |
| The two outside the Main Phases | | 26.5 % | −23.1 [−25.8, −20.4] |
| The eight in the Main Phases | | 31.9 % | −17.7 [−20.7, −14.8] |
| All ten | | 11.8 % | −37.8 [−41.0, −34.7] |

- **The list accounts for the test.** In the 60 games, the agent's second half costs the bot 20
  points of win rate, its Main Phases 23, and the two together 38.
- **Outside the Main Phases, one habit does nearly all of it.** The traps, which point 5 suspected,
  cost little.
- **In the Main Phases, the losses add up.** The largest comes from monsters Set although they could
  attack. The habit that §9.7 blamed, summoning in attack position a monster that the opponent can
  destroy, is the most frequent and costs nothing.
- The two most costly habits have the same effect: the agent does not attack when it could.

**What this changes.**
- *For agent v3* (built in §9.10). First, the face-down monsters, with two changes. The calculator
  can write what is known instead of "unknown": how many of the monsters that the opponent's deck may
  hide there the attack beats. And the model should choose among ten moves at most, for example the
  attacker first, then its target. Then come the monsters Set although they could attack, and the
  spells. Each change will be measured on positions that contain these decisions, then in games.
- *For the evaluation.* A benchmark only measures the positions it holds: those left out here, with
  a face-down monster, hid a new fault. A likely explanation read in the results, like that of §9.7,
  must be tested before the next version is built on it: working on the summons in attack position
  would have gained nothing.

**Limits.** The bot is at the same time the reference, the partner and the opponent: what is
measured is the cost of playing otherwise than this bot against this bot. It Sets the monsters too
weak to attack, so attacking a face-down monster pays more often here than against a player who
hides strong defenders. The costs suppose that a habit comes at random, while the model may show it
in particular positions. One model, two decks, 60 games per player: the intervals stay wide.

### 9.10 Agent v3: what changes, the protocol, the test and the games

**What v3 starts from.** §9.9 leaves two faults of v2 (the stops in front of a face-down monster and
the Main Phases) and one question: why does the model stop on long lists of moves?

*The long lists.* In the control of §9.9 (`llm:mask`, no result written), the model stopped on 52 of the
56 lists of more than ten moves. 11 of the long lists of attacks met by v2 (11 to 27 moves, in
9 games, drawn at random) were put to it again in the same way, with one thing changed each time:

| What the model reads | It stops | Probability of stopping (mean) |
|---|---|---|
| The list numbered 00, 01, 02..., as in the games | 11 of 11 | 0.62 |
| The same list, labelled A, B, C... | 0 of 11 | 0.02 |
| The same numbers, with the phase moves first in the list | 0 of 11 | 0.02 |
| The list cut to ten moves, numbered 0 to 9 | 0 of 11 | 0.07 |

So the cause is neither the length of the list nor the crowded field: the same moves on the same board
get an attack as soon as each label is one letter. The two-digit numbers are enough to bring the fault on
short lists too: on 20 positions with a face-down monster and 3 to 10 moves, where the model never
stopped with one digit (§9.9), it stops 4 times when the same moves are numbered 00, 01, 02..., and
never with letters. The phase moves are the last ones of the list. With two digits, the model seems to lose
the link between its answer and a move, and goes to the end of the list.

*The first move.* With the letters, the model answers A on 10 of the 11 long lists and on the 20 short
ones. The first move is always an attack, so it no longer stops, but it does not choose either.

The Main Phases show the same thing: in the series of §9.9, v2 summoned or Set a monster in 558 decisions
where it had several to choose from, and took the first of the list 507 times (91 %). The scripted bot takes
the first one in 43 % of the same decisions. The list follows the order of the hand: the model hardly
compares.

**What changes.** Each change is an option of its own, added to v2 (`llm:outcomes,verdict,mask`). The first
three tell the model more, the three others change the way it is asked:

| Option | What it changes | Example |
|---|---|---|
| `odds` | The result of an attack on a face-down monster counts what may lie there: the monsters of the opponent's deck that can be Set without a Tribute, less the copies already seen | "you probably win this battle: 15 of the 17 monsters that may be hidden there are destroyed, the others cost you at most 600 LP" |
| `facts` | Each Main Phase move ends with what it does by the rules (`src/agent/facts.py`) | "it can destroy the opponent's Ryu-Kishin this turn; no face-up monster of the opponent can destroy it" |
| `examples` | Three more solved examples in the prompt. Those of v1 are two Battle Phases and a trap; these are an attack on a face-down monster and two Main Phases, taken from real games | On the first turn, Set Man-Eater Bug; on the second, summon the monster that is just strong enough to destroy the opponent's |
| `letters` | The options are labelled A to Z, then a to z: one token each, whatever the length of the list | "A: Attack the opponent directly with..." |
| `orders` | The model reads the list twice, in the engine's order and backwards (the phase moves stay last), and the two probabilities of each move are averaged: a preference for a place in the list no longer favours one move | |
| `judge` | No list: after the board, the model is asked of each move alone whether it is the best one, and the move with the most probable "yes" is played. No move has a place before the others, but the model does not see them side by side | "Move: Activate Fissure. Result: it destroys the opponent's Rogue Doll (ATK 1600). Is it the best move now? Answer yes or no." |

- They use only what the agent sees: the board, the log, the rules and the two decklists, which both
  players know (§8.2). They describe a move and never say which one is better.
- *Checked against the engine* (`tests/agent/test_facts.py`, `test_outcomes.py`): on every Main Phase move
  of 8 bot games, playing the move gives what the text says; in 16 games, the hidden monster is always
  one of those counted.
- *Are the odds right?* In 80 other bot games, 453 attacks on a face-down monster were on offer. They
  destroy the monster in 80 % of the cases according to the text, and in 76 % in fact. The opponent Sets
  its weaker monsters, and those with a high DEF: the count, which treats them all alike, is a little
  optimistic.
- What the count leaves out: the flip effects (Man-Eater Bug, Trap Master), and the traps.
- *The three examples* are chosen by a rule (`choose_examples`) among 140 decisions of games used for
  nothing else (seeds 4200 to 4399), valued like the positions below. An example needs one good answer:
  they are the positions whose best move wins the most games above the second best. On 480 other draws it
  still does: 49 % of the games against 22 %, 84 against 66, and 79 against 70.
- The prompts of v1 and v2 do not change by a byte (`test_the_prompts_of_v1_are_unchanged_by_v2`).

**A benchmark for these decisions** (`src/agent/value_bench.py`, positions in
`data/agent_bench/value_positions.json`). The one of §9.2 has no face-down monster and no Main Phase, and
its labels come from the battle alone. Here, a move is worth the games it wins
(`src/agent/move_values.py`):

1. *Value of a move.* The cards that the player does not see (the opponent's hand and face-down cards, the
   order of the two decks) are drawn again at random among those that are possible; the move is played;
   then the scripted bot finishes the game on both sides. This is done 100 times, with the same draws
   for all the moves of a position. The value is the share of these games that the player wins.
2. *Positions.* Decisions of games between the scripted bot and the random one, on seeds used nowhere
   else, at most one per game and kind, drawn at random. Games already decided are left out: a first
   simulation, with other draws, must give the player between 10 % and 90 % of the games. No model plays
   any part in the choice.

   | Kind | Decision | dev | test |
   |---|---|---|---|
   | `hidden` | Battle Phase, ten moves at most, the best attack is on a face-down monster | 40 | 60 |
   | `main` | Main Phase with a monster to play or to turn, or a spell to activate, ten moves at most | 40 | 60 |
   | `long` | More than ten moves (in these games, nearly always a Main Phase) | 40 | 60 |
   | `window` | Response window: activate a trap or not. Nothing in v3 is about the traps, but another way of asking changes these decisions too | 40 | 60 |

   The Main Phases where the only question is to Set a trap or not are left out: §9.9 found that it costs
   nothing either way.
3. *What is at stake.* The points (games won out of 100) that each way of choosing loses against the best
   move, on average (dev, then test):

   | Kind | Moves on offer (median) | Games won after the bot's move | Lost by the bot | by a random move | by stopping | by the worst move |
   |---|---|---|---|---|---|---|
   | `hidden` | 4 | 72 %, 76 % | 0.5, 0.3 | 7.9, 7.8 | 14.7, 14.2 | 14.7, 14.8 |
   | `main` | 5 | 55 %, 60 % | 1.6, 2.8 | 6.7, 7.7 | 2.6, 5.5 | 19.4, 21.9 |
   | `long` | 12 | 58 %, 57 % | 5.9, 6.0 | 9.5, 11.5 | 8.9, 9.5 | 26.4, 30.0 |
   | `window` | 2 | 59 %, 60 % | 2.3, 2.9 | 7.0, 7.6 | 5.7, 4.4 | 13.7, 15.0 |

   "Stopping" is to go to the next phase, or not to activate the trap. The best move is the highest of
   several measured values, so it is a little overestimated, above all on the long lists: a part of what
   the bot "loses" there is chance.
4. *What it cannot say.* A move is worth what it brings when the scripted bot plays the rest of the game,
   the end of the same turn included. A move put off costs nothing, since the bot plays it next: only what
   cannot be taken back counts, a Normal Summon used, a card spent, a phase ended. And this bot is not
   perfect.

**Protocol.** Written on Dec 25, after the positions were built and before any model was run on them.

1. **Dev** (160 positions): v2, then v2 with `odds`, `facts` and `examples`, asked in three ways: a list
   with letters (`letters`), the same list in two orders (`letters,orders`), each move alone (`judge`).
2. **Choice of v3.** The way of asking with the highest mean value of the chosen moves; `orders`, which
   takes longer, must beat the single list by at least one point. Then `odds`,
   `facts` and `examples` are taken away in turn, on the positions that they are about (`hidden`, `main`,
   both): an option that does not raise the mean value is left out. One other wording of the facts may be
   tried on dev. Nothing else is tuned.
3. **Test** (240 positions), run once: v2 and v3, with the scripted bot, the first move of the list, a
   random move and stopping as references.
4. **Main result**: the mean value of the moves chosen by v3 minus that of v2 on the 240 test positions,
   with a 95 % paired bootstrap interval (10,000 resamples of the positions, seed 0). v3 is better if the
   interval is above 0.
5. **Secondary**, described but not tested: the same by kind; the positions where one of the two chooses a
   move that is worth more (exact sign test); how often each one stops; tokens and seconds per decision.
6. **Regression check**: v3 on the 120 test positions of §9.2 (battles without a face-down monster), where
   v2 scored 0.967. They played no part in the design of v3.
7. **Games**: v2 and v3 against the scripted bot on 90 games (seeds 42 to 131): the 60 of §9.9, already
   played by v2 (2 wins), and 30 new ones. The test is the exact McNemar on the 90 games, two-sided,
   α = 0.05. The faults that v3 corrects were found in the first 60, so the new ones are also described
   apart, with the LP margin at the end of the games. If v3 wins as often as the player who had the bot's
   battles and traps (11 of 60), this test finds the difference 9 times out of 10; if it wins 8 of 60, 6
   times out of 10.
8. Nothing is changed after the test run.

**First dev runs** (Dec 25, after `7eae75f`). Games won, out of 100, after the chosen move:

| Dev, 160 positions | All | `hidden` | `main` | `long` | `window` | Stops on `hidden` | s / decision |
|---|---|---|---|---|---|---|---|
| v2 | 56.4 | 64.2 | 52.1 | 55.7 | 53.6 | 24 of 40 | 11.4 |
| `odds`, `facts`, `examples`, a list with letters | 58.4 | 72.5 | 54.6 | 57.4 | 49.2 | 0 | 13.9 |
| the same, the list read in two orders | 57.9 | 72.6 | 50.1 | 58.2 | 50.6 | 0 | 21.6 |
| the same, each move alone | **58.7** | 66.5 | 54.8 | 57.8 | 55.5 | 23 of 40 | 16.8 |
| A random move | 55.8 | 64.8 | 50.3 | 54.0 | 54.0 | | |
| The scripted bot's move | 61.0 | 72.2 | 55.4 | 57.6 | 58.7 | 3 of 40 | |
| The best move | 63.5 | 72.7 | 57.0 | 63.5 | 61.0 | | |

- On these decisions v2 hardly does better than a random move.
- The three ways of asking do better than v2, but not on the same decisions. With a list, the model
  attacks the face-down monsters as well as the bot. With a question for each move, it still stops in
  front of them, but it answers better in the response windows. Two readings of the list cost 55 % more
  time and bring nothing: the condition set above for `orders` is not met.
- By the rule above, v3 would ask of each move alone (58.7 against 58.4), and would keep the worst fault of v2.

**What is run next** (written after the runs above, before the runs below). Two changes to the plan:

1. *Each way of asking where it is the best* (options `letters` and `judge` together): a list with letters
   in the Battle Phases, a question for each move in the Main Phases and the response windows. No
   decision is asked in both ways, so the result of this mix can be read in the table: 60.2. It is
   chosen on dev, among more combinations than planned; the test will say whether it holds.
2. *The other wording of the facts.* The errors left on dev have two causes. In the Main Phases, the
   model reads that a monster can be destroyed and summons it in attack position all the same. The
   results of the attacks had the same fault until they started with a verdict (§9.4), so the facts now
   do the same. And in the response windows, nothing was written: the model gave 500 ATK to a monster
   of the opponent, or destroyed two of its own monsters with Two-Pronged Attack. Now each answer ends
   with what follows it.

   | Move | First wording | Second wording |
   |---|---|---|
   | Normal Summon Giant Soldier of Stone in attack position | "it can destroy no monster of the opponent this turn; the opponent's Ryu-Kishin Powered (ATK 1600) can destroy it" | "**it is in danger:** the opponent's Ryu-Kishin Powered (ATK 1600) can destroy it; it can destroy no monster of the opponent this turn" |
   | Set Mystical Elf | "it cannot attack this turn; no face-up monster of the opponent can destroy it" | "**it is safe for now:** no face-up monster of the opponent can destroy it; it cannot attack this turn" |
   | Activate Trap Hole | nothing | "it destroys the opponent's Terra the Terrible (ATK 1200), which your Celtic Guardian (ATK 1400) can destroy in battle" |
   | Activate Reinforcements on the monster that is attacked | nothing | "you win this battle: the opponent's Baron of the Fiend Sword is destroyed and the opponent loses 450 LP" |
   | Do not activate a trap | nothing | "you lose this battle: your Mystical Elf is destroyed and you lose 800 LP" |

   What is said of Trap Hole was chosen on the 14 dev windows where it can be used. When the player has
   a monster that can beat the new one in battle (on the field, or in the hand and without a Tribute),
   using the trap costs 13 points on average (5 windows, from 2 to 22). When it has none, the trap brings
   15 points (9 windows, from -13 to +64). `test_facts.py` checks the texts against the engine on every
   answer in the windows of 36 games.

Then, as planned: v3 without `odds`, without `facts` and without `examples`, each on the kinds it is about
(`facts` is now about `main` and `window`). The second wording is kept if the moves of `main`, `long` and
`window` win more games on average than with the first (56.0). A control is added: the 60 dev positions of
§9.2, to see whether the list with letters loses something in the simple battles.

**Second dev runs** (Dec 25, after `e524714`). Games won, out of 100, after the chosen move:

| Dev, 160 positions | All | `hidden` | `main` | `long` | `window` | s / decision |
|---|---|---|---|---|---|---|
| v2 | 56.4 | 64.2 | 52.1 | 55.7 | 53.6 | 11.4 |
| v3: `odds`, `facts`, `examples`, `letters`, `judge`, second wording | **60.7** | 72.5 | 54.9 | 57.5 | 57.8 | 17.7 |
| the same without `odds` | | 72.6 | | | | |
| the same without `facts` | | | 51.7 | | 54.9 | |
| the same without `examples` | | 72.5 | 53.0 | | | |
| The scripted bot's move | 61.0 | 72.2 | 55.4 | 57.6 | 58.7 | |

- v3 wins 4.3 games more than v2 (95 % interval: 2.7 to 6.1), and as many as the scripted bot (-0.3, from
  -0.7 to +0.2).
- *The second wording is kept*: 56.7 against 56.0 on `main`, `long` and `window`. All the gain is in the
  response windows, where nothing was written before (57.8 against 55.5). The Main Phases do not move.
- *`facts` and `examples` are kept.* Without the first, the moves win 3.1 games less on `main` and `window`
  (0.9 to 5.9); without the second, 1.0 less on `hidden` and `main` (-0.2 to 2.3).
- *`odds` is left out*, as the rule asks. With it or without it, the model attacks the face-down monster in the
  40 positions. The letters and one solved example are enough; the count of what may be hidden there, the
  most elaborate of the changes, brings nothing more.
- *Control*: on the 60 dev positions of §9.2, the list with letters gives 58 right answers, as v2, with the same two
  errors. Nothing is lost in the simple battles.

**What these runs do not see.** In 56 of these positions, a monster of the hand can be played in Main Phase 1. v3
goes to the next phase or ends its turn in 23 of them, v2 in 11, the bot never. In position 4157-9, the agent has no
monster on the field and five in its hand, and it ends its turn. The benchmark hardly counts this fault: it is
its limit no. 4, the bot plays the monster a moment later. In a game, nobody does.

The prompt explains it. In the solved decisions shown as questions, the only answer about going to the next phase is
a "yes" (a battle where the only attack loses). And the text of these moves does not say what the player gives up.

**A measure of whole turns** (`src/agent/turn_bench.py`, positions in `data/agent_bench/turn_positions.json`). From the
first decision of a turn, the player makes all the decisions of this turn. The value is the share of 200 simulated
games won from the position that it leaves, as in `value_bench.py`. There are 60 turns for dev and 60 for the test,
from the same games. On dev, the turn of the scripted bot is worth 57.5 and a turn where nothing is played 39.5.

**Three corrections**, to be judged on these turns:

1. In the questions of the two solved Main Phases, a third one: go to the next phase, "no".
2. The phase moves say what the player gives up:

   | Move | Before | After |
   |---|---|---|
   | Go to the Battle Phase, with a monster to play | "you have no monster that can attack" | "you have no monster that can attack; a monster you play after that cannot attack this turn" |
   | Go to Main Phase 2, on the first turn | "there is no Battle Phase on the first turn" | "nothing happens, there is no Battle Phase on the first turn" |
   | End your turn | "the opponent plays" | "you are in danger: you have no monster and the opponent's Judge Man (ATK 2200) can attack you directly; you give up your Normal Summon of this turn" |

3. Option `stay`: "End your turn" is offered in Main Phase 2 only. Before it, going to the next phase leaves this
   choice open, and all the others. v1 already skips the question for this reason when only the phase moves are left.

*Rule, written before the runs.* Four players play the 60 dev turns: v2; v3 as the runs above left it (without
`odds`); v3 with the three corrections; and the same with a list in the Main Phases too, since this way of asking
stopped less often (13 of the 56 positions). v3 is the one whose turns win the most games. It then goes through the
160 positions again, for the record: its texts are no longer those measured above. The protocol of the test does not
change; the 60 test turns are added to it as a secondary result.

**Dev turns** (Dec 25, after `095675c`). Games won, out of 100, after the whole turn:

| Dev, 60 turns | Value | Against the bot (95 % interval) | Turns that end with a monster left to play |
|---|---|---|---|
| The scripted bot's turn | 57.5 | | |
| v3 with the three corrections, questions in the Main Phases | **55.9** | -1.5 [-4.0, +1.1] | 0 of 60 |
| v3 before the corrections | 54.0 | -3.5 [-6.1, -0.8] | 11 of 60 |
| v3 with the corrections, a list in the Main Phases | 50.6 | -6.9 [-11.8, -2.3] | 0 of 60 |
| v2 | 46.3 | -11.2 [-16.1, -6.5] | 3 of 60 |
| Nothing played | 39.5 | -17.9 [-22.3, -13.7] | |

- By the rule, v3 is `llm:outcomes,verdict,mask,facts,examples,letters,judge,stay`. Its turns win 9.7 games more
  than those of v2 (5.8 to 13.8): 39 are worth more, 13 less.
- *One fault is left.* In Main Phase 1, v3 turned a monster to defense 14 times, the bot never in the same
  decisions. Each time costs 4.9 points against the bot's move, 1.1 point per turn: the largest loss of all its types
  of moves. Another text was tried on these decisions ("it gives up its attack of this turn", said first). The model
  still turned a monster to defense every time, so this text is not kept.

**The fourth correction** (Dec 26). Before the three corrections, v3 never turned a monster to defense in these
turns. The fault comes from the third question added to the Main Phase examples: there, going to the next phase
is always the wrong answer. When everything useful has been played, the model takes what is left. In 11 of the
14 decisions, only changes to defense and the phase moves were left. In 4 of them the opponent had no monster
at all: once, Judge Man (ATK 2200) went to defense instead of attacking directly.

A text did not correct it, so a rule does. A change to defense can wait: a monster that does not attack can still
be turned to defense in Main Phase 2 (R-POS-01), when the battle is over. Before the battle, the change only gives
up an attack. The option `stay` already kept the end of the turn for Main Phase 2, for the same reason; it now
keeps the change to defense of a monster that can still attack too (`can_wait` in `src/agent/agent.py`). The change
to attack position is offered as before. A test checks on real games that each move that waits is still allowed in
Main Phase 2.

*Rule, written before the runs.* The 60 dev turns are played again, and the correction is kept if they win at least
as many games as without it (55.9). Then v3 plays 8 full games against the scripted bot, on dev seeds (4000 to
4007). Each new measure so far has shown a fault that the one before could not see, and neither benchmark shows
several turns of v3 in a row. These games are not a result: 8 are too few to say which player is better. They are
read decision by decision, as the dev turns were. The test comes after them, and nothing changes once it has
started.

*Results* (Dec 26, commit `98d077a`). In the questions, each move is judged alone. So a move that is no longer
offered changes nothing where the model had not chosen it, and only the 11 turns where it had are played again. 6
others, where the change was offered but not chosen, are a check: v3 plays the same moves in all 6.

- The 11 turns go from 78.3 to 82.8 games won (the bot's turns: 83.6). Over the 60 turns, v3 goes from 55.9 to
  56.8. The correction is kept. In 4183-38, for example, Blue-Eyes White Dragon no longer goes to defense: it
  destroys a face-down monster, and two others attack directly.
- v3 wins 6 of the 8 games; the scripted bot in the same seat, on the same games, wins 5. In all, the model
  decides 205 times. By 100 simulated games per move, its moves are worth 4.4 points *more* per game than the
  bot's in the same positions. The gain comes from its Normal Summons: it summons in attack position where the bot
  Sets a monster, or it chooses another monster. No monster stays in defense.

**The fifth correction, and the last one.** The games also show moves that look absurd to a person who watches.
Three times v3 could give 500 ATK or DEF to a monster of the *opponent* with a trap, and three times it did. In
game 2, it tributes Judge Man (ATK 2200) for Gyakutenno Megami (ATK 1800), with two weaker monsters on its field:
20 points less than with the bot's Tribute. The text of the move says it all, and the model does not use it. These
moves have one point in common: they bring nothing to the player who makes them. On all the dev data (160
positions, 60 turns, 8 games):

| A move that brings nothing | Decisions where it was offered | Played by v3 |
|---|---|---|
| Reinforcements or Castle Walls on a monster of the opponent | 18 | 8 |
| The same traps on one's own monster, when the battle does not change | 12 | 5 |
| De-Spell or Mystical Space Typhoon on one's own card | 30 | 2 |
| A Tribute, when a monster weaker in ATK and in DEF would do | 15 | 2 |
| Giant Trunade, when the opponent has no Spell or Trap | 8 | 2 |
| Dark Hole, when the opponent has no monster | 32 | 0 |

The option `useful` does not offer them (`is_useless` in `src/agent/facts.py`), as `mask` does since v2 for the
attacks that can only lose. The traps are not lost: they wait for a battle that they change. A test plays each of
these moves with the engine in 36 real games: none leaves the player better off than doing without it. It also
checks the other way round: each trap of this kind that is still offered during an attack ends the battle better
than no answer.

The probabilities recorded in the runs above are enough to know what the rule changes on the dev positions: 10
answers of 160, all in the response windows. None is worth less, and the best one gains 16 points. The windows go
from 57.8 to 58.8, the 160 positions from 60.7 to 60.9.

*Is it still the model that plays?* With more moves left out, a player without any idea does better too. On the
dev positions, a random choice among the moves offered to v2 is worth 55.8, and among those offered to v3 57.9. v2
is at 56.4 and v3 at 60.9: the choices of the model were worth 0.6 more than chance in v2, and they are worth 3.0
more in v3.

*Rule, written before the runs.* v3 is now `llm:outcomes,verdict,mask,facts,examples,letters,judge,stay,useful`.
It plays the 60 dev turns and the 160 dev positions again from the start. The correction is kept if the turns win
at least as many games as without it (56.8). Then comes the test, whatever these games have left to improve.

*Results* (Dec 26, commit `c8ee180`). The turns win 57.3 games, against 56.8 without the correction: it is kept.
5 turns of 60 change, and none is worth less. The largest change is 4189-100, from 72.5 to 97.5: v3 now tributes a
face-down monster, so Judge Man stays on the field and attacks too.

| Dev, games won out of 100 | v2 | v3, final | Scripted bot | v3 minus v2 (95 % interval) |
|---|---|---|---|---|
| One move, 160 positions | 56.4 | **61.0** | 61.0 | +4.6 [+2.9, +6.4] |
| A whole turn, 60 turns | 46.3 | **57.3** | 57.5 | +11.1 [+7.3, +15.2] |

On these data v3 is as good as the bot. But they are the data on which its options were chosen and its faults
corrected, so these numbers are optimistic. The test says what is left of them on new positions and new games.

**A control, added before the test.** With its rules, v3 is offered fewer moves than v2. So the test gets one more
reference: a random choice among the moves that a version is offered. On the positions, it is the mean value of
these moves (`python -m src.agent.value_bench chance`). In the games, it is a player of its own: v3 with a random
number in place of the model (`ChanceModel` in `src/agent/game_analysis.py`), on the same 90 games. What this player
wins comes from the rules of the agent; what v3 wins beyond it comes from the model. It is a secondary result, like
the 60 test turns: the main ones, on the 240 positions and the 90 games, do not change.

Last, v3 plays the 30 games of §9.7 against the random bot, where v1 won 24 and v2 27. This is described too, not
tested.

**Test on the positions and on the turns** (Dec 26 and 27, code of commit `c8ee180`). Run once.

| Test, games won out of 100 | v2 | v3 | Scripted bot | v3 minus v2 (95 % interval) | v3 worth more, less |
|---|---|---|---|---|---|
| **One move, 240 positions** | 56.0 | **63.1** | 63.2 | **+7.1 [+5.3, +9.2]** | 105, 22 (sign test p = 4e-14) |
| `hidden`, 60 | 67.8 | 74.8 | 76.1 | +7.0 [+4.4, +9.9] | 29, 3 |
| `main`, 60 | 52.6 | 59.4 | 60.0 | +6.8 [+2.0, +12.2] | 16, 7 |
| `long`, 60 | 50.5 | 58.3 | 57.2 | +7.8 [+4.6, +11.2] | 38, 8 |
| `window`, 60 | 52.9 | 59.9 | 59.5 | +6.9 [+3.2, +11.2] | 22, 4 |
| **A whole turn, 60 turns** | 45.2 | **53.1** | 53.3 | +7.9 [+4.3, +11.9] | 35, 13 (p = 0.002) |

- *Main result: v3 is better than v2.* The interval is above 0. The gain is about the same in the four kinds of
  decisions, and it is not smaller than on dev (+4.6): what was chosen on dev holds on new positions.
- *v3 decides as well as the scripted bot*: -0.1 [-0.9, +0.7] on the positions and -0.2 [-2.1, +2.1] on the turns.
  Against the bot's move, its own is worth the same in 174 positions, more in 30 and less in 36. A turn where nothing
  is played is worth 39.1.
- *What comes from the model.* The control separates it from the rules:

  | Test, 240 positions | A random choice among its moves | The choice of the model | Difference (95 % interval) |
  |---|---|---|---|
  | v2 | 57.5 | 56.0 | -1.5 [-3.2, +0.0] |
  | v3 | 59.5 | 63.1 | +3.6 [+2.7, +4.6] |

  In these decisions, the model of v2 chose no better than chance. Of the 7 points gained, 2 come from the moves
  that v3 no longer offers and 5 from the choices of the model. It is the same model in both versions: what changes is
  what it reads and how it is asked.
- *Stops.* In front of a face-down monster, v2 stops 32 times out of 60, v3 4 times, the bot never. In the response
  windows, v2 activates its trap 58 times out of 60, v3 34 times and the bot 25.
- *Regression check.* On the simple battles of §9.2, v3 is right 115 times out of 120, v2 was right 116 times: one
  position changes. v3 never attacks where no attack is good, and always attacks where all of them are.
- *Cost.* 693 tokens read per decision on average, all its questions together, against 537 for v2. The seconds of this
  test do not compare: the PC was slower that night, up to five times in the simple battles for the same number of
  tokens. On dev, v2 took 11 s per decision and v3 22 s.

**What the test still shows.** Nothing is corrected here (point 8); these are the leads for a next version.

1. *Moves that do the same thing share the answer.* In 3 of the 4 stops in front of a face-down monster, the attacks
   together are more probable than the stop. In 5088-36, three attacks on the same monster get 0.20, 0.18 and 0.24,
   and the end of the phase wins with 0.37. A first question (attack or not), then the choice of the attacker, would
   avoid this.
2. *Clear errors remain in the Main Phases.* In 5304-114, v3 has no monster left in front of two of the opponent's,
   and Dark Hole in its hand would destroy both. It ends its turn: 10 games won out of 100 instead of 55.
3. *The even trade.* In 5256-42, its only monster attacks a monster of the same ATK. Both are destroyed, and its field is
   empty in front of another monster: 24 games instead of 56. The text says that both are destroyed, not what is left
   on the field.

**Games** (Dec 27 and 28, code of commit `c8ee180`). The 90 games of point 7, read once, when the last one was
played. The scripted bot in the same seat is the reference; its games need no model
(`python -m src.agent.matches --agent scripted --opponent scripted --n 90`).

| Against the scripted bot | Won, of 90 [95 % Wilson interval] | Of the 60 of §9.9 | Of the 30 new ones | LP margin at the end (mean) |
|---|---|---|---|---|
| v2 | 2 (2 %) [1 %, 8 %] | 2 | 0 | -7,071 |
| **v3** | **41 (46 %) [36 %, 56 %]** | 26 | 15 | -911 |
| The rules of v3 with a random choice | 5 (6 %) [2 %, 12 %] | 2 | 3 | -7,019 |
| Scripted bot | 44 (49 %) [39 %, 59 %] | 25 | 19 | -173 |

- *Main result: v3 wins more games than v2.* It wins 39 games that v2 loses, and loses none that v2 wins (exact
  McNemar p = 4e-12). The faults of v2 were found in the first 60 games, but the gain is as large on the 30 new
  ones: 15 wins against 0, and 7,022 LP more at the end of a game [+4,533, +9,528].
- *The choices of the model win these games.* With the rules of v3 and a random choice, 5 games are won, hardly more
  than v2. Between them and v3, 38 games go to v3 and 2 to chance (p = 1e-9).
- *v3 plays at the level of the scripted bot.* 34 games are won by both, 7 by v3 only and 10 by the bot only: -3 points,
  with a 95 % interval of [-12, +6]. It is the same with each deck: v3 wins 14 games of 46 with Yugi's and the bot
  15, 27 of 44 with Kaiba's and the bot 29.
- *The benchmark had announced it.* On the positions and on the turns, v3 was already level with the bot. The
  benchmark of v2 (§9.2) had not seen what loses the games, because it measured one kind of decision only.

What changes on the table: the games were played again without the model, from its recorded answers (§9.7). They all
end the same way as the first time.

| 90 games against the scripted bot | v2 | v3 | Scripted bot |
|---|---|---|---|
| LP dealt per game | 948 | 4,533 | 4,871 |
| LP lost per game | 8,824 | 5,618 | 5,118 |
| Decisions with a direct attack on offer (the model attacks every time) | 36 | 276 | |
| Decisions where the best target is face-down: attacks | 61 of 175 | 226 of 235 | |
| Normal Summons of a monster weaker than the opponent's strongest face-up one | 62 % | 29 % | 0 % |
| Tribute Summons | 41 | 67 | 80 |
| Traps activated by the model; of these, the bot would have kept | 65; 35 | 41; 13 | |
| Decisions of the model where the bot would play the same move: Main Phases | 35 % | 44 % | |
| ... Battle Phases | 45 % | 72 % | |

- v2 deals almost no damage. v3 deals nearly five times as much: it attacks the face-down monsters, and it gets a
  direct attack on offer 276 times instead of 36.
- v3 does not copy the bot. In the Main Phases it plays the bot's move in less than half of its decisions, and it wins
  about as many games.
- *Against the random bot*, on the 30 games of §9.7, v3 wins 29 games, v2 27, v1 24 and the scripted bot 30.
- *Cost.* 22 decisions of the model per game, with 634 tokens and 23 s each on average: 8 to 9 minutes of thinking
  per game. No invalid answer in the 120 games.

**Conclusion.** With the same model of 1.5 billion parameters, without any training, the agent goes from 2 % to 46 % of
games won against the scripted bot. What changed is the text, which says what each move does; the question, which is
about one move at a time instead of a long list; and the moves on offer, without those that bring nothing. Each change
answers a fault that had been measured first.

**Limits.** The scripted bot looks one move ahead: to play at its level is not to play well. It is also the player that
finishes the games of the benchmark, so v3 was chosen in games played its way, and nothing here says how it does against
a person. One model and two decks, and the lookup tools are not used yet.
