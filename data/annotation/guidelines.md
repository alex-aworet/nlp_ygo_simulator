# Annotation guidelines: card queries and rules questions

These guidelines are for the 4 team members. They define how the two test sets that measure our
retrieval tools are written and labelled, and how we check them:

| Test set | Evaluates | Size | Metrics |
|---|---|---|---|
| Card queries | `check_card` | 150 | MRR, Recall@1/5/10 |
| Rules questions | `check_rules` | 100 | MAP, nDCG@10, Recall@k |

**How the test sets were made.** All 250 entries were drafted with an LLM following these
guidelines, and are marked `"llm_drafted": true` (section 5). The team's job is to **review** them
(each member takes a quarter, section 6), fix or replace what is wrong, and re-annotate a shared
subset blind to measure agreement. The test sets are then split into a dev part (tuning allowed)
and a test part (never tuned on), and frozen.

Read the whole document once before reviewing or adding a query. When a case is not covered, write
it down in [Edge cases](#7-edge-cases) and tell the team, so everybody decides it the same way.

---

## 1. Where files go

```
data/annotation/queries/cards.jsonl     # the 150 card queries
data/annotation/queries/rules.jsonl     # the 100 rules questions
```

One JSON object per line, UTF-8. A new query gets the next free number (`c-151`, `r-101`); a
removed query's number is not reused. Check the files before committing:

```bash
python -m src.eval.annotation check
```

The check reports wrong ids, duplicates, missing fields and queries that copy the card text
(section 5). Fix every error; read every warning.

---

## 2. What the tools search (this decides what "relevant" means)

**`check_card` searches the opponent's whole deck.** During a duel the agent asks about cards
its opponent may have. So a card query is always asked against one deck, written in the `pool`
field:

- `"pool": "kaiba"`: the agent plays Yugi and searches Kaiba's deck;
- `"pool": "yugi"`: the agent plays Kaiba and searches Yugi's deck.

The decks are the playable 40-card decks used by the engine (`data/decks/kaiba_playable.json` and
`data/decks/yugi_playable.json`): Kaiba's deck has 37 different cards, Yugi's 31. A relevant card
must be in the pool. Because the pool is small, **you judge every card of the pool for every
query**: the labels are complete, there is no "relevant card we forgot". To see every card of a
deck with its id, stats and text:

```bash
python -m src.eval.annotation pool kaiba     # or: pool yugi
```

**`check_rules` searches `data/rules/RULES.md`**, the rules of our simplified game. Every `###`
section is one chunk with a stable id such as `R-SUM-02`. Rules labels use these ids, so they stay
valid whatever chunking `check_rules` ends up using (a chunk that contains section `R-SUM-02` is
relevant when `R-SUM-02` is).

---

## 3. Card queries

### 3.1 Format

```json
{"qid": "c-003", "query": "trap that kills a monster as soon as it is summoned", "type": "descriptive", "pool": "kaiba", "relevant_ids": [4206964], "llm_drafted": true}
```

| Field | Meaning |
|---|---|
| `qid` | `c-` and 3 digits, unique |
| `query` | What the agent would type, in English, as a short phrase or question |
| `type` | `name`, `descriptive`, `attribute` or `functional` (3.2) |
| `pool` | `kaiba` or `yugi`: the deck searched (section 2) |
| `relevant_ids` | Card ids (the YGOPRODeck `id`, an integer) of **every** relevant card in the pool, at least one |
| `llm_drafted` | `true` if an LLM wrote or rephrased the query, even partly (section 5) |
| `notes` | Optional: why a borderline card is or is not relevant |

Copies do not matter: Kaiba's deck has 2 Blue-Eyes White Dragon, the id is listed once.

### 3.2 Query types

The set has 15 `name` (10%), 37 `descriptive` (25%), 52 `attribute` (35%) and 46 `functional`
(31%) queries. Name lookups are the least interesting case (the agent can use a dictionary for
them), so they are few. Descriptive queries are limited by the decks: only 16 cards in Kaiba's
deck and 12 in Yugi's have an effect to describe (the other monsters only have flavour text), and
two near-identical descriptions of the same card add little.

**`name`**: the query names the card, fully or partly, possibly misspelled.

| Positive examples | Why |
|---|---|
| `dark magician` | Exact name |
| `the genie of the lamp` | Part of "La Jinn the Mystical Genie of the Lamp" |
| `blue eyes dragon` | Partial name without the hyphen |

| Counter-examples | Correct type |
|---|---|
| `dragon with 3000 attack` | `attribute`: describes stats, does not name the card |
| `the trap hole card` | Fine as `name`, but avoid "card that destroys like Trap Hole": that is `descriptive` |
| `Kaiba's strongest dragon` | `attribute` (strongest = highest ATK) |

**`descriptive`**: the query describes what the card *does*, in your own words.

| Positive examples | Why |
|---|---|
| `spell that brings back a dead monster from either graveyard` | Describes Monster Reborn's effect |
| `trap that shields a player from combat for one turn` | Describes Waboku without its wording |
| `creature that keeps returning to the hand by itself every turn` | The Wicked Worm Beast |

| Counter-examples | Problem |
|---|---|
| `Target 1 monster in either GY; Special Summon it.` | Copied card text (forbidden, section 5) |
| `light monster of level 8` | That is `attribute` |
| `what could stop my attack?` | A game need with several possible answers: `functional` |

**`attribute`**: the query filters on printed properties only: card type (monster, spell, trap),
monster type (Dragon, Warrior...), attribute (LIGHT, DARK...), Level, ATK, DEF.

| Positive examples | Why |
|---|---|
| `dragon type monsters` | Monster type |
| `level 4 or lower monster with 1800 or more ATK` | Level and ATK thresholds |
| `light attribute monsters` | Attribute |

| Counter-examples | Problem |
|---|---|
| `strong monster` | Vague: give a threshold ("2000 ATK or more") |
| `monster that is good in defense` | Judgment, not a property: write `monster with 2000 or more DEF` |
| `flip monster that destroys a monster` | Describes an effect: `descriptive` |

**`functional`**: the query states a *game need*; the relevant cards are those that meet it,
whatever their wording. This is the type closest to how the agent searches mid-duel.

| Positive examples | Why |
|---|---|
| `what could make me lose life points without attacking` | Effect damage: Just Desserts |
| `which cards could destroy my monsters with an effect instead of a battle` | Several answers: a good Recall@k case |
| `which monster could survive an attack from Battle Ox in defense position` | Needs reasoning on DEF |

| Counter-examples | Problem |
|---|---|
| `Monster Reborn` | `name` |
| `trap that destroys a summoned monster` | Describes one effect: `descriptive` |
| `what is the best card in the deck` | No objective answer: do not write it |

### 3.3 When is a card relevant? (binary: relevant or not)

A card is relevant if **its card document** satisfies the query. The card document is what
`check_card` returns: name, type line, attribute, monster type, Level, ATK/DEF and the card text
as printed in the card database.

1. **Judge on the printed card, not on the engine.** Some effects are simplified or ignored by
   the engine (`data/decks/effects.md`, RULES.md section 14). Example: Remove Trap's text says it
   destroys a *face-up* Trap, so it is **not** relevant to "destroy my face-down trap", even though
   the engine lets it target Set cards. Kaibaman's text Special Summons Blue-Eyes, so it is
   relevant to "bring out Blue-Eyes without two tributes", even though the engine plays it as a
   vanilla monster.
2. **Possible, not certain.** For functional queries, a card is relevant if it *can* meet the need
   in some normal game situation. Two-Pronged Attack can destroy the attacking monster, so it is
   relevant to "what could stop my monster from winning a fight when I attack".
3. **Fixed targets.** A card that picks its own target by a fixed criterion is relevant only if
   that criterion can select what the query asks for. Fissure destroys the opponent's face-up
   monster *with the lowest ATK*: it is not relevant to "destroy my strongest monster" (the
   strongest of several is never the lowest), but it is relevant to "destroy my Blue-Eyes on the
   field" (a Blue-Eyes alone on the field is the lowest).
4. **Thresholds are inclusive** unless the query says "more than". "1800 or more ATK" includes 1800.
5. **Every query has at least one relevant card in its pool.** If none fits, drop the query or
   change the pool.

---

## 4. Rules questions

### 4.1 Format

```json
{"qid": "r-001", "question": "How many monsters do I need to tribute to summon a level 7 monster?", "type": "summoning", "relevant_chunk_ids": {"R-SUM-02": 2, "R-GLO-01": 2}, "answer": "Two monsters.", "llm_drafted": true}
```

| Field | Meaning |
|---|---|
| `qid` | `r-` and 3 digits, unique |
| `question` | A question a player could ask during a duel, in English |
| `type` | `summoning`, `battle`, `spell_trap`, `phases`, `damage_lp` or `other` (4.2) |
| `relevant_chunk_ids` | Section id of RULES.md → grade 1 or 2 (4.3). Sections not listed are 0 |
| `answer` | The correct answer in one or two sentences, **according to RULES.md** |
| `llm_drafted`, `notes` | As for cards |

### 4.2 Question types

| Type | Covers | Example |
|---|---|---|
| `summoning` | Normal, Tribute, Flip and Special Summons, Set monsters | "Can I flip summon a monster on the same turn I set it?" |
| `battle` | Attacks, damage calculation, positions in battle | "What happens if both monsters have the same ATK?" |
| `spell_trap` | When and how Spells and Traps work, card effects | "Can I activate a trap on the turn I set it?" |
| `phases` | Turn order, Draw/Main/Battle/End Phase, per-turn limits | "Can the first player attack on turn one?" |
| `damage_lp` | Life Points, battle vs effect damage | "Can my life points go above 8000?" |
| `other` | Deck, zones, graveyard, hidden information, winning | "Can I look at my opponent's graveyard?" |

Pick the type of the **main** point of the question. "Does Trap Hole work against Monster Reborn?"
is `spell_trap` (it is about what a Trap can respond to), not `summoning`.

Counter-examples, do not write them:

| Question | Problem |
|---|---|
| "How do chains work?" | Not in our game: RULES.md has no answer (only "no chains") |
| "Is Dark Magician a good card?" | Opinion, not a rule |
| "What does R-SUM-02 say?" | Uses the section id: no player would ask that |

### 4.3 Graded relevance

Judge **every** section of RULES.md (73 of them; search it with Ctrl+F on the key terms):

| Grade | Meaning |
|---|---|
| **2** | The section alone answers the question |
| **1** | The section helps (it contains part of the answer or a needed definition) but does not answer alone |
| 0 | Not listed: not useful for this question |

Several sections can have grade 2: the glossary (`R-GLO-01`) often restates a rule; section 14
(`R-EFF-xx`) often restates a general rule for one card. Give grade 2 to each section that answers
on its own. At least one section must have grade 2; if none does, the question is not answerable
from RULES.md and must be dropped.

---

## 5. Avoiding bias (read this twice)

**Never copy the card text or the rules text into a query.** BM25 matches words: a query that
reuses the wording of its answer makes BM25 look much better than it is, and the comparison with
the dense retriever becomes unfair. Write as a player would talk ("kills", "brings back",
"burn damage") and describe the situation, not the sentence on the card.

The `check` command flags descriptive card queries where more than half of the words (stop words
removed) appear in the text of a relevant card. A flagged query must be rewritten, or kept with a
`notes` field explaining why it cannot be said differently.

**Disclose LLM help.** If an LLM wrote, completed or rephrased a query, set `"llm_drafted": true`.
The report states how many queries were LLM-drafted: today, all of them. A query rewritten from
scratch by a team member can be set to `false`; a query only reviewed keeps `true`. An LLM writing
both the queries and their labels is a bias in itself (its wording may suit some retrievers better),
which is why the blind re-annotation in section 6 is done by people.

**Mix the pools and the types.** About half the card queries on each pool; every type covered in
both test sets.

**Base queries on real situations when you can.** Watch a game
(`python -m src.engine.play --you none --bot scripted`) and ask: what would the agent need to know
here? That is exactly what the evaluation should measure.

---

## 6. Review, agreement (Cohen's kappa) and freezing

1. **Review.** Each member reviews a quarter of the entries:

   | Share | Card queries | Rules questions |
   |---|---|---|
   | 1 | `c-001` to `c-038` | `r-001` to `r-025` |
   | 2 | `c-039` to `c-076` | `r-026` to `r-050` |
   | 3 | `c-077` to `c-114` | `r-051` to `r-075` |
   | 4 | `c-115` to `c-150` | `r-076` to `r-100` |

   For each entry: is it something a player would really ask, in natural words? Is the type
   right? For cards, list the deck (`pool` command, section 2) and check that **every** relevant
   card is listed and no other. For rules, search RULES.md for the key terms and check the grades
   and the answer. Fix the entry in place, or delete it and add a better one.
2. **Shared subset.** About 30 card queries and 20 rules questions are labelled again, blind, by a
   member who did not review them. Export them without their labels:
   ```bash
   python -m src.eval.annotation blind --kind cards --n 30 --out shared/cards_blind.jsonl
   python -m src.eval.annotation blind --kind rules --n 20 --out shared/rules_blind.jsonl
   ```
   The second annotator fills `relevant_ids` (or `relevant_chunk_ids`) and `type` for each line,
   without looking at the original labels.
3. **Kappa.** Both labelings are compared on every (query, card) pair of the pool, and every
   (question, section) pair of RULES.md:
   ```bash
   python -m src.eval.annotation kappa --kind cards --a data/annotation/queries/cards.jsonl --b shared/cards_second.jsonl
   ```
   Binary kappa for cards, quadratic-weighted kappa for rules grades, plain kappa for the type
   labels. Reading (Landis and Koch): below 0.40 weak, 0.41 to 0.60 moderate, 0.61 to 0.80
   substantial, above 0.80 almost perfect. Most pairs are obvious zeros, which pushes kappa up, so
   the report also gives the agreement on relevant items only. Because the original labels were
   drafted by an LLM and reviewed by one member, report this kappa as "reviewed LLM labels vs a
   blind human annotator".
4. **Disagreements** are discussed; the final label goes into the query file, and any new rule
   goes into section 7 below.
5. **Freeze.** When the files pass `check` and every share is reviewed, one person runs:
   ```bash
   python -m src.eval.annotation split --seed 42
   ```
   This writes `data/testsets/cards.jsonl` and `data/testsets/rules.jsonl` with a `split` field
   (stratified by type: about 1/3 dev for cards, 30% dev for rules). Commit, then tag
   `testsets-v1`. After the tag, **nobody tunes anything on the test split**, and changes to the
   test sets are bug fixes only, announced to the team.

---

## 7. Edge cases

Decisions taken so far. Add new ones here.

| Case | Decision |
|---|---|
| Engine and card text disagree (Remove Trap, the 6 vanilla Effect Monsters) | Judge on the printed card text (3.3 rule 1) |
| Card that destroys "all monsters" for a query about destroying one monster | Relevant: destroying all includes that one |
| De-Spell for "destroy my face-down Spell or Trap" | Relevant: it destroys the card if it is a Spell |
| Fissure for a query about the strongest monster | Not relevant: it only hits the lowest ATK (3.3 rule 3) |
| Fissure for a query about one named monster | Relevant: that monster can be the lowest, for example when it is alone (3.3 rule 3) |
| Two-Pronged Attack for "could a trap destroy my monster right after I summon it" | Relevant: it can be activated then (3.3 rule 2) |
| A word of the card's name in a descriptive query ("bug" for Man-Eater Bug) | Avoid it: it turns the query into a name lookup |
| Giant Trunade for "destroy" queries | Not relevant: it returns cards to the hand, it does not destroy |
| A monster type in the name ("Dragon Zombie" is a Zombie) | Use the printed monster type, not the name |
| Rules question whose answer is "this does not exist in our game" | Allowed if a section says so explicitly (for example R-DIF-01) |
