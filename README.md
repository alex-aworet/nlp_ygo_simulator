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
pytest -q                              # all engine tests
pytest tests/engine/test_step.py -v    # one file, one line per test
```

**3. Play a duel in the terminal:**

```bash
python -m src.engine.play                 # you play both sides (hot seat)
python -m src.engine.play --you 0         # you are Yugi, Kaiba plays random moves
python -m src.engine.play --you 1         # you are Kaiba
python -m src.engine.play --you none      # watch two random players
python -m src.engine.play --seed 7 --first 1
```

At each prompt, type the number of a move, `l` to print the whole log, or `q` to quit. The board
is shown from the side of the player who must choose: the opponent's hand and face-down cards
stay hidden, exactly as the agent will see them. During a response window, a
`>>> RESPONSE WINDOW` line shows what the opponent just did.
