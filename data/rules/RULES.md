# Yu-Gi-Oh! Duel Agent: rules of the simplified game

This document describes every rule enforced by the project's game engine. It is the reference
corpus for the `check_rules` tool: the agent asks rules questions in plain English during a duel,
and the answers must come from here.

The rules follow the **official Yu-Gi-Oh! TRADING CARD GAME Rulebook, version 9.0** (Konami),
cited as *Rulebook p.N*. Where the engine simplifies the official rules, the section says so
explicitly under **Simplification**.

**How this document is organised (for indexing).** Each `###` section is one self-contained rule
with a stable ID (for example `R-SUM-02`). A section can be read without the others: key terms
are repeated instead of referring to "the rule above". Use one section per chunk and cite the ID
in answers and in test-set labels (`relevant_chunk_ids`).

| Prefix | Topic |
|---|---|
| R-GEN | The game, decks, winning |
| R-FLD | The field and card locations |
| R-CRD | Card types and battle positions |
| R-TRN | Turn structure and phases |
| R-SUM | Summoning and setting monsters |
| R-POS | Changing battle positions |
| R-SPL | Spell cards |
| R-TRP | Trap cards and response windows |
| R-BAT | Battle |
| R-DMG | Damage and Life Points |
| R-GY | Destroy, tribute, graveyard, control |
| R-END | End Phase |
| R-INF | Public and hidden information |
| R-EFF | Card effects in the two decks |
| R-DIF | Differences from the official rules |
| R-GLO | Glossary |

---

## 1. The game, decks and winning

### R-GEN-01 What the game is
A duel is played by two players. Each player uses a deck of Monster, Spell and Trap cards to
defeat the opponent's monsters and reduce the opponent's Life Points (LP) to 0. In this project
the two decks are fixed: one player uses Yugi's deck and the other uses Kaiba's deck. Only these
two decks are played; there is no Extra Deck and no Side Deck.
*Rulebook p.iii, p.2, p.28.*

### R-GEN-02 Deck size and copies
Each deck has exactly 40 cards. A deck may contain at most 3 copies of a card with the same name;
cards with the same name are considered the same card, even if they have a different artwork.
*Rulebook p.2, p.23, p.45.*

### R-GEN-03 Starting the duel
Each player starts with 8000 LP. Both decks are shuffled, then each player draws 5 cards from the
top of their deck; this is the starting hand. One player goes first; the engine chooses who goes
first (the evaluation alternates the first player from one game to the next).
*Rulebook p.28–29.*

### R-GEN-04 How to win
A player wins the duel when:
- the opponent's LP are reduced to 0 or less, or
- the opponent must draw a card at the start of their turn but has no cards left in their deck
  (deck-out).

The duel ends immediately when one of these happens, even in the middle of a phase.
*Rulebook p.28, p.31.*

### R-GEN-05 No draws
In this game a duel always ends with a winner. Damage always applies to one player at a time, so
both players cannot reach 0 LP at the same moment, and every duel ends by LP or deck-out. There is
no turn limit.
**Simplification:** in the official rules, both players reaching 0 LP at the same time is a draw
(*Rulebook p.28*); this situation cannot happen with the cards in the two decks.

---

## 2. The field and card locations

### R-FLD-01 Locations of a card
A card is always in exactly one location: the deck, the hand, a Monster Zone, a Spell & Trap Zone,
or the graveyard. "Cards on the field" means the cards in the Monster Zones and Spell & Trap Zones
of both players; the deck, hand and graveyard are not on the field.
*Rulebook p.4–5, p.48.*

### R-FLD-02 Monster Zones
Each player has 5 Monster Zones. A player cannot have more than 5 monsters on the field. If all 5
Monster Zones are full, that player cannot Normal Summon, Set, Tribute Summon or Special Summon
another monster (a Tribute Summon frees zones first, because the tributes leave the field).
*Rulebook p.4.*

### R-FLD-03 Spell & Trap Zones
Each player has 5 Spell & Trap Zones. Spell and Trap cards are placed there face-down when Set,
and face-up while they are being activated. A Spell card activated from the hand is first placed
in a Spell & Trap Zone, so it cannot be activated if all 5 zones are full. There is no Field Zone
and no Pendulum Zone in this game.
*Rulebook p.4–5.*

### R-FLD-04 Graveyard
Destroyed monsters, tributed monsters, discarded cards and Spell and Trap cards that have finished
resolving are sent face-up to their owner's graveyard. Both graveyards are public: both players
can see all cards in them at any time. The order of the cards in the graveyard does not change.
*Rulebook p.4, p.46.*

### R-FLD-05 Deck
The deck is kept face-down; players draw from the top. Nobody can look at the order of the cards
in a deck. The number of cards left in each deck is public.
*Rulebook p.5, p.46.*

---

## 3. Card types and battle positions

### R-CRD-01 Monster cards
A Monster card has a Level (number of stars), ATK (Attack Points) and DEF (Defense Points).
Monsters are used to attack and to defend. **Normal Monsters** have no effect. **Effect Monsters**
have a special ability written on the card. **Flip monsters** are Effect Monsters whose effect,
starting with "FLIP:", activates when the monster is turned face-up.
*Rulebook p.6–11.*

### R-CRD-02 Monster battle positions
A monster on the field is in one of three positions:
- **face-up Attack Position**: the monster can attack; when attacked, its ATK is used;
- **face-up Defense Position**: the monster cannot attack; when attacked, its DEF is used;
- **face-down Defense Position** (a *Set* monster): the opponent cannot see the card; it cannot
  attack; when attacked, it is turned face-up and its DEF is used.

*Rulebook p.4, p.20.*

### R-CRD-03 Spell cards
Spell cards are played during your own Main Phase and have single-use effects in this game (all
Spells in the decks are Normal Spells, or a Quick-Play Spell played like a Normal Spell, see
R-SPL-04). After the effect resolves, the Spell card is sent to the graveyard.
*Rulebook p.24–25.*

### R-CRD-04 Trap cards
Trap cards must be Set face-down first and can be activated later, on a following turn, in
response to something the opponent does. In this game all Traps are Normal Traps: they resolve
once and are then sent to the graveyard.
*Rulebook p.26.*

### R-CRD-05 Card effects take precedence
If a card's text and a basic rule disagree, the card's effect wins (for example, Waboku prevents
battle damage that the basic battle rules would inflict).
*Rulebook p.46.*

---

## 4. Turn structure and phases

### R-TRN-01 Order of the phases
Players take turns. Each turn is divided into phases, played in this order:
1. Draw Phase
2. Main Phase 1
3. Battle Phase
4. Main Phase 2
5. End Phase

Then the other player starts their turn. The player whose turn it is is called the **turn
player**.
**Simplification:** the official Standby Phase (between the Draw Phase and Main Phase 1,
*Rulebook p.30–31*) is skipped, because no card in the two decks uses it.

### R-TRN-02 Draw Phase
At the start of their turn, the turn player draws 1 card from the top of their deck. This happens
automatically. **The player who goes first does not draw on the very first turn of the duel.** If
the turn player must draw but their deck is empty, they lose the duel (deck-out).
*Rulebook p.31.*

### R-TRN-03 Main Phase 1
In Main Phase 1 the turn player can, in any order and as many times as allowed: Normal Summon or
Set one monster (once per turn), Flip Summon, change battle positions, activate Spell cards, and
Set Spell and Trap cards. When finished, the player moves to the Battle Phase or ends the turn.
*Rulebook p.32.*

### R-TRN-04 Battle Phase
In the Battle Phase the turn player can attack with their face-up Attack Position monsters (see
section 9). The Battle Phase is optional: the player can skip it and go straight to Main Phase 2
or end the turn. **The player who goes first cannot conduct a Battle Phase on the first turn of
the duel**; on that turn, Main Phase 1 is followed directly by Main Phase 2.
*Rulebook p.33–34.*

### R-TRN-05 Main Phase 2
Main Phase 2 allows the same actions as Main Phase 1. Actions limited to once per turn cannot be
repeated: if a monster was Normal Summoned or Set in Main Phase 1, no other monster can be Normal
Summoned or Set in Main Phase 2. A monster that attacked in the Battle Phase cannot change its
battle position in Main Phase 2.
*Rulebook p.36.*

### R-TRN-06 Ending the turn
The turn player can end their turn at any time outside a response window: the engine then plays
the End Phase (see section 12) and the opponent's turn begins with their Draw Phase.
*Rulebook p.36.*

---

## 5. Summoning and setting monsters

### R-SUM-01 Normal Summon
A Normal Summon plays a monster from the hand onto the field in face-up Attack Position. Monsters
of Level 4 or lower can be Normal Summoned without tributes. A player can Normal Summon or Set
only **once per turn** in total (a Tribute Summon counts as that one Normal Summon). A free
Monster Zone is required.
*Rulebook p.20, p.32.*

### R-SUM-02 Tribute Summon
Monsters of Level 5 or higher need tributes to be Normal Summoned. This is called a Tribute
Summon:
- **Level 5 or 6: 1 tribute**;
- **Level 7 or higher: 2 tributes**.

To tribute, the player sends monsters they control on the field to the graveyard (face-up or
face-down monsters can be tributed). The tributes are a cost paid before the monster is placed.
A Tribute Summon uses the player's one Normal Summon for the turn.
Example: to summon Blue-Eyes White Dragon (Level 8) a player needs to control 2 monsters to
tribute; with only 1 monster on the field it cannot be summoned this turn.
*Rulebook p.20, p.50–51.*

### R-SUM-03 Setting a monster
Setting a monster places it from the hand face-down in Defense Position. Setting uses the same
once-per-turn limit as the Normal Summon: a player can Normal Summon **or** Set, not both, in the
same turn. Setting a Level 5 or higher monster needs the same tributes as a Tribute Summon. A Set
monster is **not considered Summoned**, so cards that react to a summon (such as Trap Hole) do not
react to a Set. A monster can never be played from the hand in face-up Defense Position.
*Rulebook p.20.*

### R-SUM-04 Flip Summon
A Flip Summon turns one of your face-down Defense Position monsters into face-up Attack Position
during your Main Phase. It does not use the once-per-turn Normal Summon, so a player can Flip
Summon in the same turn as a Normal Summon. Restrictions:
- a monster cannot be Flip Summoned on the same turn it was Set;
- a Flip Summon always goes to face-up Attack Position, never face-up Defense Position;
- a Flip Summon counts as changing that monster's battle position for the turn.

If the monster has a FLIP effect, the effect activates when it is Flip Summoned. A Flip Summon is
a summon: the opponent's Trap Hole can respond to it.
*Rulebook p.21, p.32.*

### R-SUM-05 Special Summon
A Special Summon puts a monster on the field through a card effect, without using the Normal
Summon of the turn. In this game the only Special Summon is made by Monster Reborn, which can be
used any number of times per turn if the player has copies. A Special Summon does not open a
summon response window, so **Trap Hole cannot respond to a Special Summon**. Monster Reborn is a
Spell, so it is only used in the Main Phase; a monster Special Summoned in Main Phase 1 **can
attack in the same turn's Battle Phase**.
**Simplification:** a Special Summoned monster is always placed in face-up Attack Position. The
official rules let the player choose face-up Attack or face-up Defense Position (*Rulebook p.21*).

### R-SUM-06 Monsters can attack the turn they are summoned
A monster that was Normal Summoned, Tribute Summoned, Flip Summoned or Special Summoned this turn
can attack in this turn's Battle Phase if it is in face-up Attack Position (except on the very
first turn of the duel, when the first player has no Battle Phase).
*Rulebook p.33–34.*

---

## 6. Changing battle positions

### R-POS-01 Manual position change
During their Main Phase, the turn player can change a face-up monster from Attack Position to
Defense Position, or from face-up Defense Position to Attack Position. This is not a card effect
and does not use the Normal Summon. A face-down monster cannot be changed this way; it can only be
turned face-up by a Flip Summon (R-SUM-04), by being attacked, or by a card effect.
*Rulebook p.32.*

### R-POS-02 When a position cannot be changed
A monster's battle position cannot be changed:
1. on the turn the monster was placed on the field (summoned, Set or Special Summoned);
2. if the monster attacked this turn;
3. if its battle position was already changed this turn (a Flip Summon counts as a change).

Each monster can therefore change position at most once per turn.
*Rulebook p.32.*

---

## 7. Spell cards

### R-SPL-01 When Spells can be activated
A Spell card can only be activated during its controller's own Main Phase 1 or Main Phase 2,
never during the Battle Phase, never during the opponent's turn and never in response to the
opponent's actions. A Spell can be activated directly from the hand (it needs a free Spell & Trap
Zone) or after being Set.
*Rulebook p.24, p.27.*

### R-SPL-02 How a Spell resolves
To activate a Spell, the player places it face-up in a Spell & Trap Zone and chooses its targets if
the card has any. The effect is applied, then the Spell card is sent to its owner's graveyard. A
Spell whose effect has no legal target cannot be activated (for example, Dark Hole cannot be
activated if there are no monsters on the field).
*Rulebook p.24.*

### R-SPL-03 Setting a Spell
A player can Set a Spell card face-down in a free Spell & Trap Zone during their Main Phase, for
example to bluff. A Set Spell can be activated during the Main Phase **on the same turn it was
Set**. Setting a Spell does not allow activating it on the opponent's turn.
*Rulebook p.27, p.32.*

### R-SPL-04 Quick-Play Spells
Mystical Space Typhoon is a Quick-Play Spell.
**Simplification:** in this game Quick-Play Spells are played exactly like Normal Spells: only
during your own Main Phase, from the hand or from the field, including on the turn they are Set.
In the official rules they can also be activated in other phases and, once Set, on the opponent's
turn (*Rulebook p.25*).

---

## 8. Trap cards and response windows

### R-TRP-01 Traps must be Set first
A Trap card cannot be activated from the hand. It must first be Set face-down in a Spell & Trap
Zone during its controller's Main Phase. **A Trap cannot be activated on the same turn it was
Set**; it can be activated from the next turn onward.
*Rulebook p.26.*

### R-TRP-02 Response windows
**Simplification:** the official game uses chains, where both players can respond to each other's
cards repeatedly (*Rulebook p.40–44*). This game has **no chains**. Instead, the engine opens a
**response window** for the non-turn player at two moments:
- a **summon window**, right after the turn player Normal Summons, Tribute Summons or Flip
  Summons a monster;
- an **attack window**, right after the turn player declares an attack.

A window opens only if the non-turn player has at least one Set Trap that can legally be activated
at that moment. Setting a monster, Special Summoning, activating a Spell and changing positions do
not open a window.

### R-TRP-03 Responding in a window
In a response window, the responding player chooses **one** eligible Set Trap to activate, or
passes. Only one card can be activated per window, and the turn player cannot respond to it. The
Trap resolves immediately and is sent to the graveyard, then play continues: after a summon window
the turn player keeps playing their Main Phase; after an attack window the battle continues if the
attacking monster is still on the field in Attack Position and the target is still on the field
(R-BAT-03). If the window is passed, nothing is revealed: the turn player does not learn that a
window was open.
**Simplification:** a player can only activate Traps during the opponent's turn, in these windows.
The official rules allow Traps in almost any phase of either player's turn (*Rulebook p.26,
p.31–36*).

### R-TRP-04 Which Trap fits which window
- **Trap Hole**: summon window only, and only if the summoned monster has 1000 or more ATK.
- **Waboku**: attack window only.
- **Just Desserts, Reinforcements, Castle Walls, Two-Pronged Attack**: either window, if their
  conditions are met (see section 14).

---

## 9. Battle

### R-BAT-01 Who can attack
During the Battle Phase, each monster the turn player controls in **face-up Attack Position** can
attack **once per turn**. Monsters in face-up Defense Position or face-down Defense Position cannot
attack. Attacking is never mandatory.
*Rulebook p.34.*

### R-BAT-02 Declaring an attack
To attack, the turn player chooses one of their monsters that has not attacked yet and one of the
opponent's monsters as the target, face-up or face-down. If the opponent controls no monsters, the
monster can **attack directly** instead (R-BAT-05). A player cannot attack directly while the
opponent controls a monster. After the declaration, the opponent may get an attack window
(R-TRP-02), then damage is calculated.
*Rulebook p.34.*

### R-BAT-03 Attack target removed before damage
**Simplification:** if the attack target leaves the field before damage is calculated (for
example, destroyed by a Trap during the attack window), the attack ends with no damage and the
attacking monster **counts as having attacked** this turn. In the official rules this causes a
"replay", where the attacker may choose a new target or not attack (*Rulebook p.35*).
If the **attacking** monster leaves the field during the attack window (for example, destroyed by
Two-Pronged Attack), the attack stops and no damage is calculated.

### R-BAT-04 Attacking a face-down monster
When a face-down Defense Position monster is attacked, it is turned face-up in Defense Position and
its DEF is used for the damage calculation. If it has a FLIP effect, the effect activates.
**Simplification:** the FLIP effect resolves **immediately when the monster is turned face-up,
before damage is calculated**. If the FLIP effect destroys the attacking monster, no damage is
calculated. In the official rules the FLIP effect resolves after damage calculation (*Rulebook
p.37*).

### R-BAT-05 Direct attack
If the opponent controls no monsters, an attacking monster can attack the opponent directly. The
opponent loses LP equal to the attacking monster's full ATK.
*Rulebook p.39, p.48.*

### R-BAT-06 Attacking an Attack Position monster (ATK against ATK)
When the target is in face-up Attack Position, compare the attacker's ATK with the target's ATK:
- **attacker's ATK higher**: the target is destroyed, and its controller loses LP equal to the
  difference;
- **equal ATK**: both monsters are destroyed, and nobody takes damage;
- **attacker's ATK lower**: the attacker is destroyed, and the attacker's controller loses LP equal
  to the difference.

Example: Battle Ox (1700 ATK) attacks Celtic Guardian (1400 ATK) in Attack Position: Celtic
Guardian is destroyed and its controller loses 300 LP.
*Rulebook p.38.*

### R-BAT-07 Attacking a Defense Position monster (ATK against DEF)
When the target is in Defense Position (face-up, or face-down and then turned face-up), compare the
attacker's ATK with the target's DEF:
- **attacker's ATK higher than DEF**: the target is destroyed, and **nobody takes damage**;
- **ATK equal to DEF**: nothing is destroyed, and nobody takes damage;
- **attacker's ATK lower than DEF**: nothing is destroyed, and the attacker's controller loses LP
  equal to the difference.

Example: Dark Magician (2500 ATK) attacks Mystical Elf (2000 DEF) in Defense Position: Mystical
Elf is destroyed and no LP are lost.
*Rulebook p.39.*

### R-BAT-08 Monsters with 0 ATK
In this game no monster in either deck has 0 ATK (the lowest is 200), and no effect lowers ATK, so
the official rule that a 0 ATK monster cannot destroy anything by battle (*Rulebook p.46*) never
applies.

---

## 10. Damage and Life Points

### R-DMG-01 Battle damage and effect damage
**Battle damage** is LP lost because of an attack (R-BAT-05 to R-BAT-07). **Effect damage** is LP
lost because of a card effect, such as Just Desserts. The difference matters for Waboku, which
only prevents battle damage.
*Rulebook p.48.*

### R-DMG-02 Life Points
Both players start with 8000 LP. LP go down with damage and up with effects such as Dian Keto the
Cure Master; there is no maximum, so LP can go above 8000. When a player's LP reach 0 or less, that
player loses immediately.
*Rulebook p.28.*

---

## 11. Destroy, tribute, graveyard and control

### R-GY-01 Destroyed versus sent to the graveyard
A card is **destroyed** when it is sent to the graveyard by battle or by an effect that says
"destroy". A monster sent to the graveyard as a **tribute** is not destroyed, and a card returned
to the hand is not destroyed either.
*Rulebook p.49, p.51.*

### R-GY-02 Owner and controller
The **owner** of a card is the player whose deck it started in. The **controller** is the player
on whose side of the field it currently is. A monster Special Summoned from the opponent's
graveyard with Monster Reborn is controlled by the player who activated Monster Reborn, but it is
still owned by the opponent. When a card leaves the field (destroyed, tributed or returned to the
hand), it always goes to its **owner's** graveyard or hand.
*Rulebook p.48.*

---

## 12. End Phase

### R-END-01 Effects that last until the end of the turn
At the End Phase, every effect that lasts "until the end of this turn" ends: ATK and DEF bonuses
from Reinforcements and Castle Walls are removed, and Waboku's protection stops. The per-turn
limits are reset for the next turn: the Normal Summon, each monster's attack and each monster's
position change.
*Rulebook p.36.*

### R-END-02 Hand size limit
If the turn player has more than 6 cards in hand at the end of their turn, they discard cards to
the graveyard until they have 6. Only the turn player checks the limit; the opponent can keep more
than 6 cards during the turn player's turn.
**Simplification:** the engine discards automatically, choosing the card with the lowest ATK
first; Spell and Trap cards count as 0 ATK, so they are discarded before monsters. In the official
rules the player chooses which cards to discard (*Rulebook p.36*).

---

## 13. Public and hidden information

### R-INF-01 What both players know
Public information: both players' LP, the number of cards in each hand, the number of cards left
in each deck, all cards in both graveyards, and every face-up card on the field.
*Rulebook p.46.*

### R-INF-02 What is hidden
Hidden from the opponent: the cards in a player's hand, the order of the cards in each deck, and
face-down cards on the field (Set monsters and Set Spell or Trap cards). The agent sees only what
its player would see: it never sees the opponent's hand or face-down cards.
In this game, a card's name is revealed only when it is face-up or in a graveyard. These events stay
anonymous: setting a card ("Set a monster", "Set a Spell/Trap card"), drawing, a face-down card
targeted by an effect or returned to the hand (it is named "the face-down Spell/Trap in zone 2"),
and a response window that was passed. De-Spell and Remove Trap give away one fact: when nothing is
destroyed, the player learns that the target was not a Spell (or not a Trap).
*Rulebook p.20, p.46.*

---

## 14. Card effects in the two decks

Only the cards below have an effect in this game. Every other monster plays as a vanilla monster
(R-EFF-20), and some Spell and Trap cards were removed from the decks (R-EFF-21).

### R-EFF-01 Dark Hole (Spell)
**Effect:** destroy all monsters on the field, on both sides.
**When:** during your Main Phase, only if at least one monster is on the field.
Dark Hole also destroys the activating player's own monsters.

### R-EFF-02 Monster Reborn (Spell)
**Effect:** target 1 monster in either player's graveyard and Special Summon it to your side of the
field in face-up Attack Position.
**When:** during your Main Phase, only if a graveyard contains a monster and you have a free
Monster Zone.
Because it is a Special Summon, it does not open a summon window: Trap Hole cannot respond. The
monster can attack this turn. If it was taken from the opponent's graveyard, it goes back to the
opponent's graveyard when it leaves the field (R-GY-02).

### R-EFF-03 Fissure (Spell)
**Effect:** destroy the face-up monster your opponent controls that has the lowest ATK. If several
monsters are tied, the first one in zone order is destroyed.
**When:** during your Main Phase, only if the opponent controls at least one face-up monster.
Face-down monsters are ignored.

### R-EFF-04 Dian Keto the Cure Master (Spell)
**Effect:** you gain 1000 LP. LP can go above 8000.
**When:** during your Main Phase.

### R-EFF-05 De-Spell (Spell)
**Effect:** target 1 Set Spell or Trap card on the field, on either side (not De-Spell itself);
destroy it if it is a Spell. If the target is a Set Trap, it is not destroyed and stays face-down
where it is, without being revealed.
**When:** during your Main Phase, only if there is a possible target.
In this game Spells are never face-up on the field outside their own resolution, so only Set cards
can be targeted.

### R-EFF-06 Remove Trap (Spell)
**Effect:** target 1 Set card in your opponent's Spell & Trap Zones; destroy it if it is a Trap.
If it is a Spell, it is not destroyed and stays face-down where it is, without being revealed.
**When:** during your Main Phase, only if the opponent has a Set Spell or Trap card.
**Simplification:** the real card destroys a face-up Trap. In this game Traps never stay face-up
on the field (they resolve and go to the graveyard at once), so the card targets Set cards instead.

### R-EFF-07 Mystical Space Typhoon (Quick-Play Spell)
**Effect:** target 1 Set Spell or Trap card on the field, on either side (not Mystical Space Typhoon
itself); destroy it. Spells and Traps are never face-up on the field outside their own resolution,
so the targets are always Set cards.
**When:** during your Main Phase only (see R-SPL-04), only if there is a possible target.
It is the main way to remove a Set Trap such as Trap Hole before summoning.

### R-EFF-08 Giant Trunade (Spell)
**Effect:** return all other Spell and Trap cards on the field, on both sides, to their owners'
hands. Giant Trunade itself then goes to the graveyard.
**When:** during your Main Phase. It can be activated even if there is no other Spell or Trap on
the field; it then does nothing.
Returned cards are not revealed to the other player. Returned Traps must be Set again and wait a turn before they can be activated.

### R-EFF-09 Trap Hole (Trap)
**Effect:** destroy the monster that was just summoned.
**When:** in a summon window, when your opponent Normal Summons, Tribute Summons or Flip Summons a
monster with **1000 or more ATK**.
Trap Hole cannot respond to a Set monster (a Set is not a summon) or to a Special Summon such as
Monster Reborn.

### R-EFF-10 Just Desserts (Trap)
**Effect:** inflict 500 damage to your opponent for each monster they control.
**When:** in any response window (summon or attack).
This is effect damage, not battle damage, so Waboku does not prevent it.

### R-EFF-11 Reinforcements (Trap)
**Effect:** target 1 face-up monster on the field; it gains 500 ATK until the end of this turn.
**When:** in any response window, if there is a face-up monster.
Used in an attack window, it can change the result of the battle that follows.

### R-EFF-12 Castle Walls (Trap)
**Effect:** target 1 face-up monster on the field; it gains 500 DEF until the end of this turn.
**When:** in any response window, if there is a face-up monster.
It only helps a monster that is attacked in face-up Defense Position, because a face-down monster
cannot be targeted.

### R-EFF-13 Waboku (Trap)
**Effect:** for the rest of this turn, you take no battle damage from your opponent's monsters and
your monsters cannot be destroyed by battle.
**When:** in an attack window.
Waboku does not stop effect damage or destruction by card effects.

### R-EFF-14 Two-Pronged Attack (Trap)
**Effect:** choose 2 monsters you control and 1 monster your opponent controls; destroy all three.
**When:** in any response window, only if you control at least 2 monsters and your opponent
controls at least 1.

### R-EFF-15 Man-Eater Bug (Flip monster, Level 2, 450 ATK / 600 DEF)
**Effect (FLIP):** destroy the monster your opponent controls with the highest ATK.
**When:** when Man-Eater Bug is turned face-up: by a Flip Summon, or when it is attacked while
face-down. When it is attacked face-down, the effect resolves before damage (R-BAT-04), so it
usually destroys the attacker.
**Simplification:** the real card lets its controller choose any monster on the field; the engine
picks the opponent's monster with the highest ATK.

### R-EFF-16 Trap Master (Flip monster, Level 3, 500 ATK / 1100 DEF)
**Effect (FLIP):** destroy 1 Set Trap card your opponent controls (the first one in zone order). If
the opponent has no Set Trap, nothing happens.
**When:** when Trap Master is turned face-up: by a Flip Summon, or when it is attacked while
face-down.
**Simplification:** the real card lets its controller pick any Trap on the field and look at a Set
card; the engine destroys the opponent's first Set Trap.

### R-EFF-20 Effect monsters played as vanilla
These Effect Monsters keep their Level, ATK and DEF but their effect is ignored in this game:
Wall of Illusion, Mysterious Puppeteer, The Wicked Worm Beast, Night Assailant, Lord of D. and
Kaibaman. For example, Kaibaman cannot Special Summon Blue-Eyes White Dragon, and The Wicked Worm
Beast does not return to the hand.

### R-EFF-21 Cards removed from the decks
These Spell and Trap cards are not in the playable decks, because their effects are not
implemented: Book of Secret Arts, Sword of Dark Destruction, Dark Energy (Equip Spells), Yami and
Sogen (Field Spells), Card Destruction, Soul Exchange, Reverse Trap, Dragon Capture Jar and The
Flute of Summoning Dragon. Each one was replaced by a copy of a monster already in the same deck.

---

## 15. Differences from the official rules (summary)

### R-DIF-01 List of simplifications
The game follows the official rulebook except for these simplifications:
1. No Standby Phase (R-TRN-01).
2. No chains: Traps are only activated in a summon window or an attack window, one card per window,
   during the opponent's turn (R-TRP-02, R-TRP-03).
3. Quick-Play Spells are played like Normal Spells, in your own Main Phase only (R-SPL-04).
4. Special Summons are always in face-up Attack Position (R-SUM-05).
5. If an attack target disappears before damage, the attack is lost; there is no replay (R-BAT-03).
6. A FLIP effect triggered by an attack resolves before damage calculation (R-BAT-04).
7. Discarding down to 6 cards at the End Phase is automatic, lowest ATK first (R-END-02).
8. Some card effects are simplified, six Effect Monsters play as vanilla, and ten Spell and Trap
   cards were removed (section 14).
9. Not in the game at all: Extra Deck, Fusion, Ritual, Synchro, Xyz and Pendulum monsters,
   Monster Tokens, counters, Equip, Field and Continuous cards, Counter Traps.

---

## 16. Glossary

### R-GLO-01 Terms
- **Turn player**: the player whose turn it is.
- **Normal Summon**: playing a monster from the hand in face-up Attack Position; once per turn.
- **Tribute Summon**: a Normal Summon of a Level 5+ monster, paid for by sending monsters you
  control to the graveyard (1 tribute for Level 5–6, 2 for Level 7+).
- **Set**: placing a card face-down. A Set monster is in face-down Defense Position and is not
  considered summoned.
- **Flip Summon**: turning your own face-down monster to face-up Attack Position during your Main
  Phase.
- **Special Summon**: putting a monster on the field through a card effect (Monster Reborn).
- **FLIP effect**: a monster effect that activates when the monster is turned face-up.
- **Response window**: the single moment where the non-turn player may activate one Set Trap,
  after a summon or after an attack declaration.
- **Destroy**: send a card to the graveyard by battle or by a "destroy" effect.
- **Tribute**: send a monster you control to the graveyard as a cost; not a destruction.
- **Battle damage**: LP lost from an attack. **Effect damage**: LP lost from a card effect.
- **Direct attack**: an attack on the player, possible only when they control no monsters.
- **Owner / controller**: the player whose deck the card came from / the player who has it on
  their side of the field.
- **Deck-out**: losing because you must draw from an empty deck.
- **Vanilla monster**: a monster with no effect in this game.
