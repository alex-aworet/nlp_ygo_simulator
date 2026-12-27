# RAG against closed book on the rules questions

Does the model answer rules questions better when it reads the sections found by `check_rules`?

## 1. Protocol

- **Questions:** the 49 test questions written by Gabrielle, with their reference answers.
- **Answers:** Mistral Medium (`mistral-medium-2604`), same instructions in the three conditions. With
  sections, it must use only them and cite their IDs. It is told that the game is simplified.
- **Judge:** Mistral Large 4 (`mistral-large-4-0`). For correctness it sees the reference and the
  labelled sections, not the condition, and the citations are removed. For faithfulness, in a
  separate request, it sees only the sections that the model has read.
- **Order:** prompts fixed on the 21 dev questions, then one run on the test questions. One change
  was made on dev: the judge was told that a detail absent from the sections is not a contradiction.
- **Check of the judge on dev:** it accepts 21 reference answers out of 21, and gives "wrong" to 17
  references of another question out of 21. The other four are three answers with the same "yes" or
  "no" as the right one, and one ("*Both* monsters are destroyed...") that suggests the right number.

Code: `src/eval/rag_faithfulness.py`. Every answer and grade: `reports/rag_eval_test.json`.

## 2. Results

| Mistral Medium answers | Correct [95 % CI] | Partial | Wrong | Supported by the sections read |
|---|---|---|---|---|
| Without RAG (closed book) | 22/49, 45% [31%, 59%] | 10 | 17 | reads nothing |
| **With RAG** (2 sections found by `check_rules`) | 42/49, 86% [76%, 94%] | 4 | 3 | 48/49 |
| With the labelled sections (upper bound) | 46/49, 94% [86%, 100%] | 3 | 0 | 48/49 |

- With RAG against without: **+41 points [+24, +57]** of correct answers (paired bootstrap).
- Labelled sections against RAG: +8 points [+0, +18]. The interval touches 0: what a perfect search
  would add is not established with 49 questions.
- Every citation is a section that the model has read. With RAG, 43 answers out of 49 cite a labelled
  section.

**Where the model knows the wrong game.** For 13 questions, the answer depends on a section that
simplifies the official rules, so closed-book knowledge can be right about the official game and
wrong here:

| | Without RAG | With RAG | Labelled sections |
|---|---|---|---|
| Rules simplified in this game (13 questions) | 15% | 85% | 92% |
| Same rule as the official game (36 questions) | 56% | 86% | 94% |

RAG also helps a lot on the rules that are the same as in the official game: the gain does not come
only from our simplifications.

## 3. Errors

- **Without RAG, the model states false rules with confidence:** 17 wrong answers. Examples: players
  start with 4000 life points (`rq-066`, 8000), Just Desserts deals 300 damage per monster (`rq-048`,
  500), a revived monster cannot attack because of "Summoning Sickness" (`rq-013`), a rule that
  belongs to another card game.
- **With RAG, the search decides.** When a labelled section is among the 2 read, 40 answers out of 43
  are correct. When none is, 2 out of 6.
- **Three wrong answers with RAG**, all after a failed search. Two say that the sections do not contain
  the answer (`rq-002`, `rq-044`): nothing false is stated. One draws a false rule from sections that
  do not say it (`rq-015`: "you can hide a Level 7 monster face-down without paying tributes").
- **Partial answers** mostly leave out a condition of the reference (`rq-056`, `rq-058`, `rq-060`).

## 4. Check of the judge by a human

Alex graded 30 test answers (10 per condition, on 30 different questions) without the grades of the judge:
`data/annotation/rag_human_review.jsonl`, compared by `python -m src.eval.rag_faithfulness agreement`.

| | Same grade | Cohen's kappa |
|---|---|---|
| Correctness | 26/30 | 0.67, 95 % CI [0.37, 0.92] |
| Faithfulness | 19/20 | not informative (see below) |

- **With sections (RAG or labelled), all 20 correctness grades are the same.** The 4 disagreements are
  on closed-book answers, and the judge is the stricter each time (`rq-010`, `rq-028`, `rq-052`,
  `rq-060`). For `rq-010` and `rq-060` the answer contradicts the reference, which supports the judge;
  `rq-028` and `rq-052` depend on how much a missing detail counts.
- **The gain of RAG stays large with the human grades:** 5 correct answers out of 10 without
  sections (2 for the judge), 9 out of 10 with RAG (same for the judge). The closed-book score may be a little too low
  in section 2, not enough to change the conclusion.
- **Faithfulness:** the judge answered "supported" for the 20 answers, so its kappa is 0 by
  construction, whatever the agreement. The disagreement (`rq-044`) is on "the sections do not
  contain the answer".

## 5. Limits

- **The judge makes errors on faithfulness.** It finds `rq-015` (with RAG) supported, although the
  sections do not say it, and `rq-028` (labelled sections) unsupported, although the section says it.
  The grades above are left as given. The 98 % should be read with this in mind.
- The judge and the model come from the same company. One person checked the judge, on 30 answers.
- 49 questions, one answer per question and per condition. This is measured on written questions,
  not on those that the agent asks during a duel, and for Mistral Medium only.
