# Yu-Gi-Oh! Duel Agent

## Game engine: decks and effects

The engine plays two early starter decks, Yugi and Kaiba, with simplified rules: Normal, Tribute
and Flip Summons, Set cards, position changes, battle and direct attacks, life points, 16 scripted
card effects, and one response window instead of chains. Each player only ever sees what their
side of the table would see: the move list and the game log never name a face-down card.

**Building the decks**

```bash
python src/engine/build_decks.py            # original decklists from the card database
python -m src.engine.adapt_decks --seed 42  # playable 40-card decks used by the engine
```

**Which effects are implemented, and why.** The brief targets 15 to 25 scripted effects so the
engine stays small and the time goes to the NLP work. The two decks contain 32 different effect
cards, so we sorted them (full list and reasons in [`data/decks/effects.md`](data/decks/effects.md)):

- **16 scripted effects**: the cards used in the example scenarios (Dark Hole, Monster Reborn,
  Trap Hole) and the effects that reduce to simple engine actions (destroy, damage, heal,
  temporary ATK/DEF change, return to hand).
  Each one is a small class in `src/engine/effects.py` that only calls the engine's actions, so
  an effect cannot break a rule; a test checks that the registered effects match the list in
  `src/engine/cards.py` exactly.
- **6 effect monsters played as vanilla**: an unscripted monster keeps its stats, so it stays useful.
- **10 spells and traps removed**: an unscripted spell or trap would do nothing. Equip spells and
  field spells are among them: they need modifiers that last while the card stays on the field,
  which the MVP engine does not have. They are the first cards we will add back if time allows.

**Replacements.** Each removed card is replaced by a copy of a monster already in the same deck,
drawn at random with a fixed seed (`--seed 42`), with at most 3 copies of any card. This keeps
both decks at 40 cards without adding cards from outside the original lists, and the draw is
reproducible.

## Game engine: simplified rules

The engine follows the official Yu-Gi-Oh! TCG Rulebook v9.0, with the simplifications below. The
full rules of the game, written as the corpus for the `check_rules` tool, are in
[`data/rules/RULES.md`](data/rules/RULES.md) (one section per rule, with a stable ID and the
rulebook page).

| Official rule | In our engine | Why |
|---|---|---|
| Draw, Standby, Main 1, Battle, Main 2, End phases | No Standby Phase | No card in the two decks uses it |
| Chains: both players respond to each other with Traps and Quick-Play Spells | No chains. The non-turn player gets one **response window** after a summon and after an attack declaration, and may activate one Set Trap | Chains are the most complex part of the rules and out of the MVP scope |
| Traps can be activated in almost any phase | Traps only in those two windows, during the opponent's turn | Follows from the response-window design |
| Quick-Play Spells can be used in any phase, and on the opponent's turn once Set | Played like Normal Spells, in your own Main Phase | No chains, so no need for fast spells |
| A Special Summon can be in face-up Attack or Defense Position | Always face-up Attack Position | One move per target instead of two |
| If the attack target leaves the field before damage, the attacker may choose a new target ("replay") | The attack is lost; the attacker counts as having attacked | Avoids a second declaration step |
| A FLIP effect triggered by an attack resolves after damage calculation | It resolves as soon as the monster is turned face-up, before damage | Simpler battle sequence; only 2 Flip monsters are affected |
| At the End Phase, the player chooses which cards to discard above 6 | Automatic discard, lowest ATK first (Spells/Traps count as 0) | Avoids a discard move type for a rare situation |
| Both players at 0 LP at once is a draw | Not handled | Damage always hits one player at a time with our cards; every game ends by LP or deck-out |
| A 0 ATK monster cannot destroy by battle | Not handled | No monster in the two decks has 0 ATK and no effect lowers ATK |

The engine also distinguishes **destroying** a card (battle or a "destroy" effect) from
**tributing** it (a cost), as the rulebook does, so the move log records each correctly.

## Engine ↔ agent contract

The agent plays through `Engine.view(player)` (what its player sees, as JSON) and
`Engine.moves_for(player)` (the legal moves, each with an index and an English description), and
answers with an index. The view hides the opponent's hand and face-down cards, and contains **no
card effect text**, so the agent must use `check_card` and `check_rules` to learn what a card does.
Format, examples and the invalid-answer rule: [`docs/engine_contract.md`](docs/engine_contract.md).

## Test sets and annotation

Our headline results are retrieval metrics, so we built two labelled test sets ourselves. How to
write and label them: [`data/annotation/guidelines.md`](data/annotation/guidelines.md).

| | Card queries (`check_card`) | Rules questions (`check_rules`) |
|---|---|---|
| A query is | What the agent would search mid-duel: "trap that kills a monster as soon as it is summoned" | A rules question a player could ask: "Does Waboku protect me from Just Desserts?" |
| Searched in | The **opponent's whole deck** (`pool`: `kaiba` or `yugi`, the playable 40-card decks) | The sections of [`data/rules/RULES.md`](data/rules/RULES.md), one section = one chunk |
| Label | `relevant_ids`: every card of the pool that answers (binary) | `relevant_chunk_ids`: section id → grade 2 (answers alone) or 1 (helps), plus a reference `answer` |
| Query types | `name`, `descriptive`, `attribute`, `functional` | `summoning`, `battle`, `spell_trap`, `phases`, `damage_lp`, `other` |
| Metrics | MRR, Recall@1/5/10 | MAP, nDCG@10, Recall@k |
| Target size | about 150 (dev about 50 / test about 100) | about 100 (dev about 30 / test about 70) |

**Design choices.**

- **Complete labels.** A deck has 31 (Yugi) or 37 (Kaiba) different cards, and RULES.md has
  73 sections, so the annotator judges every candidate for every query. No relevant item is
  missing because a retriever did not find it, and the labels do not depend on our retrievers.
- **Labels that survive re-chunking.** Rules labels use the RULES.md section ids (`R-SUM-02`), not
  the ids of one chunking, so the same test set compares every chunking strategy.
- **Judged on the printed card.** A card is relevant if the card document that `check_card`
  returns (stats and card text) answers the query, even where the engine simplifies the effect.
- **BM25 bias control.** Queries must not reuse the wording of their answer. `check` flags
  descriptive card queries that share more than half their words with a relevant card's text, and
  rules questions that copy a 5-word phrase from a relevant section. LLM-drafted queries are
  marked `llm_drafted: true` and counted in the report.

**Files.** The queries are in `data/annotation/queries/cards.jsonl` (ids `c-001` to `c-150`) and
`data/annotation/queries/rules.jsonl` (`r-001` to `r-100`). The frozen test sets with their
`split` field go to `data/testsets/cards.jsonl` and `data/testsets/rules.jsonl` (git tag
`testsets-v1`).

**Commands** (`src/eval/annotation.py`; the card commands need the playable decks, see below):

```bash
python -m src.eval.annotation pool kaiba     # every card of a deck, with id, stats and text
python -m src.eval.annotation check          # validate all query files, print counts per type
python -m src.eval.annotation blind --kind cards --n 30 --out shared/cards_blind.jsonl
python -m src.eval.annotation kappa --kind cards --a data/annotation/queries/cards.jsonl --b shared/cards_second.jsonl
python -m src.eval.annotation split --seed 42  # stratified dev/test split, write data/testsets/
```

**Agreement.** About 30 card queries and 20 rules questions are labelled again, blind, by a member
who did not review them (`blind` exports them without labels). `kappa` compares both labelings on every (query, card) and
(question, section) pair: Cohen's kappa for cards, quadratic-weighted kappa for rules grades, and
kappa on the query type. Because most pairs are obvious zeros, it also reports the agreement on
the pairs that at least one annotator marked relevant.

**How they were made, and status (20 Dec).** All entries were drafted with an LLM following the
guidelines and are marked `llm_drafted: true`; we report this as a limit, since the same model
wrote the queries and their labels. Quality checks already applied: every attribute query and
every stat-based functional query (for example "which monsters could survive an attack from
Battle Ox") is verified against the card stats by script, and `check` passes with no copied
wording.

| | Card queries | Rules questions |
|---|---|---|
| Entries | 150: 79 on Kaiba's deck, 71 on Yugi's | 100 |
| Types | name 15, descriptive 37, attribute 52, functional 46 | summoning 18, battle 18, spell_trap 22, phases 14, damage_lp 12, other 16 |
| Relevant items per query | 2.3 cards on average | 1 to 5 sections |
| Next | Review by the team (a quarter each), then blind re-annotation for kappa | Same |

The dev/test split and the `testsets-v1` tag come after the review and the kappa.

## Game runner (evaluation)

`src/eval/games.py` plays N seeded games for one **condition** (an agent against an opponent) and
writes one JSON line per game to `results/games/<condition>.jsonl` (not in git):

```bash
python -m src.eval.games --agent scripted --opponent random --n 30 --seed 42
python -m src.eval.games --agent llm --tools on  --opponent scripted --n 30   # once the agent exists
python -m src.eval.games --agent llm --tools off --opponent scripted --n 30
```

- **Paired games.** Game *i* uses seed `42 + i` in every condition: same deck shuffles, same
  opponent, same deck and first player for the agent. Two conditions therefore differ only by the
  agent, and can be compared game by game (McNemar test).
- **Balanced.** Over every 4 games the agent plays Yugi then Kaiba, going first then second (the
  Kaiba deck is stronger: it wins about 65% of scripted-vs-scripted games).
- **Agent's point of view.** Each line gives `agent_won`, `agent_deck`, `agent_first`, the reason
  and number of turns, LP, decisions, invalid answers, default moves and thinking time for both
  sides. A player can also expose `config` (model, temperature, tools) and a `trace` per decision
  (tool calls, tokens), which are stored in the line.
- **Restartable.** If a run stops (crash, Ctrl+C, rate limit), the same command plays only the
  missing games. A game that raised an error is recorded with an `error` field and retried on the
  next run.

Sanity check: the scripted bot beats the random bot in 30 games out of 30.

## Win rates and the tools ablation

`src/eval/winrate.py` turns the runner's files into the numbers and the figure of the report:

```bash
python -m src.eval.winrate report        # reads results/games/*.jsonl
python -m src.eval.winrate report --pair scripted_vs_scripted random_vs_scripted   # any extra pair
python -m src.eval.winrate cost --in-tokens 4000 --out-tokens 300 --in-price 3 --out-price 15 --calls-per-decision 1.5
```

- **Win rate with a 95% Wilson interval** per condition, in `reports/winrate_table.csv`, with
  secondary numbers: win rate by deck and by who goes first, turns, LP left, decisions, invalid
  answers and default moves per game, seconds per decision, and, from the agent's `trace`, tool
  calls and tokens per decision. With 30 games the interval is wide (about +-17 points), so win
  rate supports the retrieval metrics rather than replacing them.
- **Tools on vs tools off: exact McNemar test** on the paired games, in `reports/ablation.csv`.
  Only the games whose result changed between the two conditions count: if tools made no
  difference, each of those games would go either way with probability 1/2. Fisher's exact test
  on the totals is given as a complement (it ignores the pairing). The pairs
  `llm_tools-on_vs_X` / `llm_tools-off_vs_X` are compared automatically.
- **Figure** `reports/figures/winrate.png`: one row per condition, dot = win rate, line = interval.
- **Cost estimate before launching** the LLM runs: games x decisions per game (measured on the
  scripted bot until the agent has played) x API calls per decision x tokens x price.
- Every game has a winner (by LP or deck-out), so there are no draws to handle.

Bot baselines (30 games each, seed 42): scripted vs random 100% [89%, 100%], scripted vs scripted
37% [22%, 54%], random vs scripted 0% [0%, 11%], random vs random 60% [42%, 75%].

## Trying the engine (development only)

> Temporary section for the team, until the LLM agent is connected. It will be replaced by the
> demo app instructions.

**1. Generate the decks** (they are not in git):

```bash
python data/export_cards.py                 # downloads data/cards.json (run from the repo root)
python src/engine/build_decks.py            # original decklists
python -m src.engine.adapt_decks --seed 42  # playable 40-card decks
```

**2. Run the tests:**

```bash
pytest -q                              # everyday suite (about 30 s), includes 50 random games
pytest tests/engine/test_step.py -v    # one file, one line per test
pytest -m fuzz -q                      # full fuzz run: 950 more random games (about 4 min)
```

**3. Play a duel in the terminal:**

```bash
python -m src.engine.play                 # you play both sides (hot seat)
python -m src.engine.play --you 0         # you are Yugi, Kaiba plays random moves
python -m src.engine.play --you 1         # you are Kaiba
python -m src.engine.play --you 0 --bot scripted   # you are Yugi, against the scripted bot
python -m src.engine.play --you none --bot scripted  # watch two scripted bots, turn by turn
python -m src.engine.play --seed 7 --first 1
```

Every game is saved as a replay in `results/replays/` (not in git); watch one again with
`python -m src.engine.play --replay results/replays/<file>.json`.

At each prompt, type the number of a move, `l` to print the whole log, or `q` to quit. The board
is shown from the side of the player who must choose: the opponent's hand and face-down cards
stay hidden, exactly as the agent will see them. During a response window, a
`>>> RESPONSE WINDOW` line shows what the opponent just did.
