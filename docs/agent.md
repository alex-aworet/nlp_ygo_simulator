# The LLM duel agent

Code: `src/agent/`. Tests: `tests/agent/` (a fake LLM, no download needed). Contract with the
engine: `docs/engine_contract.md`; with the lookup tools: `docs/tools_contract.md`.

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
Their key/value cache is computed once per loaded agent (a whole run of games or positions) and
reused, so the 3 examples cost about 1,000 tokens once, not at every decision.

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
category so that their effect can be seen.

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
| `calibrate` | False | Option; kept only if it helps on dev | Ablation on dev (§6) |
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

To be filled in from the runs.

## 7. Evaluation plan

| Question | Metric | Data |
|---|---|---|
| Does the agent beat a random player? | Win rate with a 95 % bootstrap interval | Full games, seeds fixed, seat and first player alternated |
| Does it pick good moves? | Accuracy against hand-labelled good moves, 95 % bootstrap interval | Saved positions, split dev / test |
| Which setting helps? | Same metrics for zero-shot / few-shot / tools / free generation | Same positions and seeds for every setting |
| Is it usable? | Seconds and tokens per decision; invalid answers and default moves | Decision log |
| Are the lookups useful? | Share of decisions with a lookup; share of lookups that return the right card or rule | Decision log |
