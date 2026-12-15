# Effect catalogue (F1)

The source of truth for this list is `src/engine/cards.py` (`SCRIPTED`, `VANILLA`, `REMOVED`).
The playable decks are generated with:

```bash
python src/engine/build_decks.py           # original decklists -> data/decks/{yugi,kaiba}.json
python -m src.engine.adapt_decks --seed 42 # playable decks    -> data/decks/{yugi,kaiba}_playable.json
```

## Sorting rule

From the project brief (*Risks and mitigations*): an effect monster whose effect is not
scripted plays as **vanilla**; a spell or trap whose effect is not scripted is **removed**
(it would do nothing). Each removed card is replaced by a copy of a monster already in the
same deck, picked at random with a fixed seed, with at most 3 copies of any card. Decks stay
at 40 cards.

Engine constraints the simplifications follow: no chains, and traps can only be activated
in a **response window**, which the engine opens for the opponent after a Normal, Tribute or
Flip Summon (`summon`) and after an attack declaration (`attack`). A trap cannot be activated on
the turn it was Set. Quick-Play spells are played as normal spells, during your own Main Phase.

## Scripted effects (16)

| # | Card | Deck | Kind | When | Simplified resolution |
|---|---|---|---|---|---|
| 1 | Dark Hole | Yugi, Kaiba | Spell | Your Main Phase, if any monster is on the field | Destroy all monsters on the field |
| 2 | Monster Reborn | Kaiba | Spell | Your Main Phase, a monster in either GY and a free zone | Special Summon 1 monster from either GY in attack position (opens no `summon` window, so Trap Hole cannot respond) |
| 3 | Fissure | Yugi, Kaiba | Spell | Your Main Phase, the opponent has a face-up monster | Destroy the opponent's face-up monster with the lowest ATK (first one if tied) |
| 4 | Dian Keto the Cure Master | Yugi | Spell | Your Main Phase | Gain 1000 LP |
| 5 | De-Spell | Yugi, Kaiba | Spell | Your Main Phase, a target exists | Target 1 Set Spell/Trap on either side (not itself); destroy it if it is a Spell (a Set Trap stays face-down, unrevealed) |
| 6 | Remove Trap | Yugi, Kaiba | Spell | Your Main Phase, a target exists | **Simplified:** target 1 Set card in the opponent's Spell/Trap zone; destroy it if it is a Trap (a Spell stays face-down, unrevealed). The real card targets face-up Traps, which never stay on the field once continuous traps are removed |
| 7 | Mystical Space Typhoon | Kaiba | Spell (Quick-Play, played as normal) | Your Main Phase, a target exists | Destroy 1 Set Spell/Trap on the field (not itself) |
| 8 | Giant Trunade | Kaiba | Spell | Your Main Phase (even with nothing to return) | Return all other Spells/Traps on the field to their owners' hands, unrevealed |
| 9 | Trap Hole | Yugi, Kaiba | Trap | `summon` window: the opponent Normal, Tribute or Flip Summoned a monster with ATK ≥ 1000 | Destroy that monster |
| 10 | Just Desserts | Kaiba | Trap | Any response window | Inflict 500 damage per monster the opponent controls |
| 11 | Reinforcements | Kaiba | Trap | Any response window, a face-up monster exists | 1 face-up monster gains 500 ATK until the end of the turn |
| 12 | Castle Walls | Yugi | Trap | Any response window, a face-up monster exists | 1 face-up monster gains 500 DEF until the end of the turn |
| 13 | Waboku | Yugi | Trap | `attack` window | This turn: you take no battle damage and your monsters cannot be destroyed by battle |
| 14 | Two-Pronged Attack | Yugi, Kaiba | Trap | Any response window, you control ≥ 2 monsters and the opponent ≥ 1 | Destroy 2 of your monsters and 1 of the opponent's monsters |
| 15 | Man-Eater Bug | Yugi | Flip monster | When flipped face-up (Flip Summon or attacked while Set) | **Simplified:** destroy the opponent's monster with the highest ATK, instead of a chosen target |
| 16 | Trap Master | Yugi | Flip monster | When flipped face-up | **Simplified:** destroy 1 Set Trap the opponent controls (the first one); nothing if there is none |

Implementation: one class per card in `src/engine/effects.py` (F6), registered under the card's
exact name. Effects only use the engine's primitives (`destroy`, `damage`, `heal`, `boost`,
`special_summon`, `return_to_hand`): `boost` gives the temporary ATK/DEF bonus (Reinforcements,
Castle Walls), the turn flags `no_battle_damage` / `no_battle_destroy` implement Waboku, and
`flip_face_up` triggers the two Flip effects. Monster Reborn offers one target per monster name
and graveyard (copies are equivalent).

## Effect monsters played as vanilla (6)

Stats are kept, the effect is ignored.

| Card | Deck | Reason |
|---|---|---|
| Wall of Illusion | Yugi | Bounces the attacker after damage calculation: an extra post-battle step |
| Mysterious Puppeteer | Kaiba | Continuous trigger on every summon: low impact |
| The Wicked Worm Beast | Kaiba | Returns to hand in the End Phase: a drawback only |
| Night Assailant | Kaiba | Its second effect triggers from the hand to the GY, which our engine never does |
| Lord of D. | Kaiba | Targeting protection for Dragons: only matters with The Flute of Summoning Dragon, which is removed |
| Kaibaman | Kaiba | Ignition Special Summon from the hand: a new move type for one card |

## Removed spells and traps (10) and their replacements

**Equip and field spells** (Book of Secret Arts, Sword of Dark Destruction, Dark Energy, Yami,
Sogen) are removed **for now**: they need modifiers that last while the card stays on the
field (tied to the equipped monster, or applied by monster type), which the MVP engine does not
have. They are the first candidates to add back if time allows after the engine freeze.

| Card | Deck | Reason |
|---|---|---|
| Book of Secret Arts | Yugi | Equip spell: lasting modifier tied to a monster |
| Sword of Dark Destruction | Yugi | Equip spell: lasting modifier tied to a monster |
| Dark Energy | Kaiba | Equip spell: lasting modifier tied to a monster |
| Yami | Yugi | Field spell: continuous modifier by monster type |
| Sogen | Kaiba | Field spell: continuous modifier by monster type |
| Card Destruction | Yugi | Discards and redraws whole hands: low value, hard for the agent to evaluate |
| Soul Exchange | Yugi | Tributes an opponent's monster and skips the Battle Phase: special-case rules |
| Reverse Trap | Yugi | Inverts every ATK/DEF change this turn: depends on modifier ordering |
| Dragon Capture Jar | Yugi | Continuous trap: forces and locks Dragons in defense |
| The Flute of Summoning Dragon | Kaiba | Needs Lord of D.'s effect, which is not scripted |

Replacements (`--seed 42`):

| Deck | Removed | Replaced by |
|---|---|---|
| Yugi | Sword of Dark Destruction | Claw Reacher |
| Yugi | Book of Secret Arts | Wall of Illusion |
| Yugi | Soul Exchange | Trap Master |
| Yugi | Card Destruction | Claw Reacher |
| Yugi | Dragon Capture Jar | Winged Dragon, Guardian of the Fortress #1 |
| Yugi | Yami | Trap Master |
| Yugi | Reverse Trap | Curse of Dragon |
| Kaiba | Dark Energy | Ryu-Kishin |
| Kaiba | The Flute of Summoning Dragon | Blue-Eyes White Dragon |
| Kaiba | Sogen | Judge Man |
