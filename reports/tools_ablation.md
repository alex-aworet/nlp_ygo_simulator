# The agent with and without its tools

Do `check_card` and `check_rules` make the agent win more, and what does it search?

## 1. Protocol

- **Agent:** Mistral Medium (`mistral-medium-2604`), v1: the key rules are in its prompt in both
  conditions. With tools, it may make at most 2 searches before a move and writes the queries itself.
- **Games:** 30 without tools and 30 with, against the scripted bot, on the same seeds, decks and
  turn orders. The secondary measure, the life points left to the opponent, was chosen before the
  series.
- **One change after 4 trial games:** the agent could also read the text of a card by its name.
  That was 23 of its 24 lookups in the 2 trial games with tools, so the option was removed before the
  series and these 2 games were left out.
- **Queries:** each different search was graded once by Mistral Large 4
  (`python -m src.eval.agent_queries judge`, grades in `reports/agent_queries.json`).
- **Result of each game:** `reports/tools_ablation_games.json`. Life points below 0 count as 0.

## 2. Games

| 30 games against the scripted bot | Without tools | With tools |
|---|---|---|
| Games won | 8 (27 %) [14 %, 44 %] | 7 (23 %) [12 %, 41 %] |
| Mean life points left to the opponent | 5295 | 5348 |
| Invalid answers | 0 | 0 |
| Seconds per model decision | 0.6 | 1.9 |
| Tokens read per model decision | 1,700 | 4,700 |

- **No effect of the tools is seen.** 5 games are won in both conditions, 2 only with tools, 3 only
  without (exact McNemar p = 1.0). Life points of the opponent: +53 with tools, 95 % interval
  [-977, +993].
- This does not prove that the tools have no effect: with 30 games, only a large one would show.
- On the 24 dev positions, the agent plays a good move on 24 without tools and on 23 with them.

## 3. What the agent searches

205 searches, on 161 decisions out of 630: 102 rules questions, 74 searches in its own deck, 29 in the
opponent's deck.

| Different searches | Result |
|---|---|
| `check_rules`: the 2 sections contain the answer | 61/73 (84 %), partly 4, no 8 |
| `check_card`, own deck: a relevant card in the 3 returned | 37/47 (79 %) |
| `check_card`, opponent's deck: a relevant card in the 3 returned | 21/27 (78 %) |

**The search answers most queries, and the answers do not help to win.** Two reasons are visible:

- **It asks what it already knows.** All 102 rules questions start with "Can I": "Can I Normal Summon
  Curse of Dragon without a tribute?". The agent chooses from a list of legal moves, so a move that is
  in the list is allowed and the others are not: the answer cannot change its choice much.
- **It searches cards that it does not hold.** "A card that can destroy the opponent's Blue-Eyes White
  Dragon" finds the right cards of its deck, but it can only play those of its hand.

It also has no memory from one decision to the next: 22 searches repeat one made in the same game.

**Failed searches:**

- **Rules that say nothing about the question.** "Can I Set a Spell/Trap card in the same turn I Normal
  Summoned?" finds the limit on monsters. No section says that this limit does not apply to Spells
  and Traps.
- **Conditions of a card.** For "destroy the opponent's face-down monster", Fissure is often first,
  but it only destroys face-up monsters.
- **Numbers.** "A monster with DEF higher than 2000" returns no such monster, as on the test queries
  (`reports/card_error_analysis.md`).
- **Vague queries.** "A face-down Spell/Trap card that could disrupt my play" describes half of the deck.

## 4. Limits

- The grades of the searches come from a model and were not checked by a human. The judge is not
  consistent on vague card queries: for the same need, it accepts De-Spell once and refuses it later.
- One opponent, one model, one run of each condition. The key rules are in the prompt, which leaves
  less to find.
- Win rate is only supporting evidence here. The value of the retrieval is measured on the test
  questions: `reports/rules_error_analysis.md`, `reports/card_error_analysis.md` and
  `reports/rag_evaluation.md` (45 % to 86 % of correct answers).
