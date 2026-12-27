# Rules retrieval (`check_rules`): results and error analysis

## 1. Results on the test questions

49 test questions written by Gabrielle, 73 sections of `RULES.md`, run once with the settings chosen
on the 21 dev questions (re-ranker depth 10). Files: `reports/rules_eval_<method>.json`.

| Method | MAP@10 [95 % CI] | nDCG@10 | MRR | Recall@1 | Recall@3 | Recall@5 | ms / question |
|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.711 [0.610, 0.811] | 0.775 | 0.763 | 0.503 | 0.714 | 0.823 | 0.2 |
| Dense (all-MiniLM-L6-v2) | 0.722 [0.638, 0.808] | 0.794 | 0.778 | 0.463 | 0.854 | 0.881 | 7.8 |
| Hybrid (BM25 + dense, RRF) | 0.805 [0.717, 0.887] | 0.853 | 0.836 | 0.565 | 0.854 | 0.908 | 8.3 |
| **Hybrid + re-ranker** (10 candidates) | 0.835 [0.754, 0.911] | 0.877 | 0.872 | 0.636 | 0.833 | 0.898 | 188.5 |

Times are those of the dev run, one method at a time, on an Apple laptop.

**Are the differences solid?** Difference between two methods on the same questions, with its 95 %
interval (`python -m src.eval.compare_retrievers`):

| Comparison | MAP@10 | nDCG@10 | MRR |
|---|---|---|---|
| dense - bm25 | +0.011 [-0.086, +0.107] | +0.019 [-0.056, +0.096] | +0.016 [-0.086, +0.123] |
| hybrid - bm25 | +0.094 [+0.042, +0.152] * | +0.078 [+0.036, +0.123] * | +0.073 [+0.021, +0.131] * |
| rerank - bm25 | +0.124 [+0.049, +0.206] * | +0.102 [+0.038, +0.173] * | +0.110 [+0.016, +0.209] * |
| rerank - hybrid | +0.030 [-0.037, +0.101] | +0.024 [-0.028, +0.079] | +0.037 [-0.043, +0.121] |

\* the interval does not contain 0

- The hybrid and the re-ranker are better than BM25 on every metric.
- Dense alone is not better than BM25: they fail on different questions, and joining them helps.
- The re-ranker has the best means, but 49 questions do not show that it beats the hybrid.
- The agent reads 2 sections: a right one is among them for 43 questions out of 49.

## 2. Where the re-ranker helps

BM25 needs shared words. The re-ranker puts these first, where BM25 has no right section in its first 5
results, or none at all:

- `rq-003` "My opponent has no monsters left. How many life points do they lose when I hit them?":
  R-BAT-05 *Direct attack*. The question never says "direct attack".
- `rq-004` "I'm holding 8 cards when my turn finishes. What happens to the extra ones?":
  R-END-02 *Hand size limit*.
- `rq-052` "How can I get rid of my opponent's face-down trap before I summon?": the cards that
  destroy a trap (R-EFF-06, R-EFF-07).

MAP@10 by type of question. Most types have 1 to 4 questions, too few to be read alone:

| Type | Questions | BM25 | Dense | Hybrid | Re-ranker |
|---|---|---|---|---|---|
| card_effect | 12 | 0.839 | 0.868 | 0.878 | 0.856 |
| battle | 8 | 0.771 | 0.708 | 0.810 | 0.963 |
| summon | 6 | 0.568 | 0.601 | 0.757 | 0.694 |
| the 9 other types | 23 | 0.661 | 0.682 | 0.778 | 0.816 |

## 3. Errors of the re-ranker

The first section is wrong for 9 questions out of 49.

- **The right section never reaches the re-ranker.** `rq-044` "Which of my traps can I use when the
  opponent declares an attack?" expects R-TRP-04, which says "attack window" and lists names of
  cards. It is not in the 10 candidates of the hybrid, so the re-ranker cannot find it.
- **The rule is a prohibition or an absence.** `rq-035` "Can I play a spell in the middle of the
  Battle Phase to save my monster?" expects R-SPL-01, which says *never during the Battle Phase*
  (rank 6). `rq-032` "What can I still do after my Battle Phase is over?" expects R-TRN-05 *Main
  Phase 2*, the phase that the question does not name (rank 6).
- **The re-ranker loses a good first result.** `rq-002` "If I place my monster face-down, can my
  opponent's Trap Hole destroy it?": R-EFF-09 *Trap Hole* is first for BM25 and the hybrid, and
  fourth after the re-ranker, behind other effects that destroy cards. Same thing for `rq-015`
  (rank 1 to 3) and `rq-065` (rank 2 to 4).

Two ideas, not tried because the test has now been read: rewriting the question with the words of the
rules before the search, and adding the hybrid rank to the score of the re-ranker.

## 4. A bug found during this evaluation

On an Apple CPU, every score of the re-ranker was `NaN`. The sort then kept the order of the hybrid,
without any error: the dev MAP@10 was 0.677, the hybrid's, instead of 0.798. The weights were read in
place at a misaligned address. They are now copied when the model is loaded, `NaN` scores raise an
error (`src/retrieval/rerank.py`), and the dev result is 0.798 again. All the numbers above come
after this fix. The re-ranker of `check_card` was not affected.
