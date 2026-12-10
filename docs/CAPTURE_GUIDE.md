# Taking screenshots WARP can read

This guide shows, screen by screen, what a screenshot has to contain for WARP
to read it, with an example of each and the result WARP produced from it. It
is for anyone preparing screenshots of a build. What goes into a folder, and
why one folder is one build, is explained in the
[user guide, section 1](WARP_GUIDE.md#1-preparing-screenshots).

## The idea

WARP reads a screenshot in two passes. First it decides **which kind of
screen** it is looking at — space equipment, traits, bridge officers and so
on. Then it finds the **panel** on that screen, cuts out every slot, and
recognises the icon in each one. Both passes rely on what the game draws
around the icons: the row names next to the equipment slots, the section
titles above the traits, the ship's class and tier at the top. A screenshot
that keeps all of that on the picture is one WARP can read. A screenshot
that cuts it off, or covers it with a tooltip, leaves WARP guessing.

## Rules for every screen

| Rule | Why |
|---|---|
| Use the **PC** version of the game | Console screens are laid out differently and are not read. |
| Take the **whole game window** | It keeps every panel and its labels. A cropped picture works too, as long as the whole panel and its row names are on it — the examples below are crops, to keep them readable. |
| Keep the **mouse pointer and tooltips off** the panel | A tooltip over a row hides icons and can be read as part of the panel. |
| Do not **resize** the picture | WARP measures the panel in pixels; scaling blurs small icons. |
| Show the **whole panel** | A slot that is scrolled out of view or cut off is a slot WARP cannot find. |

Warning: names are part of the picture. Your captain, ship and bridge
officer names are visible on most of these screens. Recognition in WARP
sends nothing anywhere, but a screenshot whose type is confirmed in WARP
CORE is uploaded whole to the community dataset — see
[Your contribution](WARP_GUIDE.md#your-contribution). In the examples below
the names are pixelated.

## Screen by screen

Each example shows the screenshot on top and, below it, WARP after
**Auto-Detect Slots**: the screenshot in the middle with a box over every
slot it found, and the recognised items on the right.

### Space equipment

What must be on it:

- The **ship header** at the top left: the ship's class and its tier in
  brackets, for example `Battlecruiser [T6-X2]`. WARP reads the class and
  tier from it, and they decide how many slots of each kind the ship has —
  how many consoles, how many devices.
- **Every equipment row**, from Fore Weapons down to the last console row,
  with the row names on the left of the icons. The names tell WARP which row
  is which; without them it has to work that out from the icons alone.

![A space equipment screen](images/capture/space-equipment-game.png)

![WARP's result: 33 items, ship identified as Legendary Avenger Miracle Worker Battlecruiser T6-X2](images/capture/space-equipment-warp.png)

Check first that the ship and tier above the result are right. A wrong tier
gives the wrong number of consoles and devices, and every row below follows
from it.

### Space traits

What must be on it: the **Personal Space Traits**, **Starship Traits** and
**Space Reputation** sections, each with its title. WARP places the sections
by their position on the screen, so the titles may be partly hidden, but
every icon of every section has to be visible.

![A space traits screen](images/capture/space-traits-game.png)

![WARP's result: 23 traits in three groups](images/capture/space-traits-warp.png)

### Bridge officers

What must be on it: **every seat**, with its rank and profession badge on
the left and all of its ability slots. The badge is how WARP knows which
profession a seat is, and so which abilities can sit there. An empty
ability slot is fine: WARP lists it as `[inactive slot]` and leaves it out
of the exported build.

![A space bridge officer screen](images/capture/space-boffs-game.png)

![WARP's result: five seats, 20 slots](images/capture/space-boffs-warp.png)

Ground bridge officers are read as well, and the same rules apply: every
seat, its badge and all its ability slots on the picture.

### Ground equipment

What must be on it: the character panel with **Kit Modules** along the top
and the **Kit, Body Armor, EV Suit, Shields, Weapons and Devices** slots down
the side of the character, with their labels.

![A ground equipment screen](images/capture/ground-equipment-game.png)

![WARP's result: 18 items](images/capture/ground-equipment-warp.png)

### Ground traits

What must be on it: the **Personal Ground Traits** section with all its
icons.

![A ground traits screen](images/capture/ground-traits-game.png)

![WARP's result: 10 traits](images/capture/ground-traits-warp.png)

### Skill trees, space and ground

What must be on it: the **whole tree**, top to bottom, without scrolling.
Skills are read by position — every captain's tree has the same layout, and
WARP only checks which skills are lit — so it has to see the tree's outer
edges to know where each skill is. A tree cut in half cannot be read.

![The space skill tree](images/capture/space-skills-game.png)

![WARP's result after the type was set to SPACE_SKILLS: each skill boxed green (trained) or red (not trained)](images/capture/space-skills-warp.png)

![The ground skill tree](images/capture/ground-skills-game.png)

![WARP's result after the type was set to GROUND_SKILLS](images/capture/ground-skills-warp.png)

WARP does not yet recognise a skill tree by itself: it shows it as another
type with nothing found. Select the file, set **Screen type** to
*SPACE_SKILLS* or *GROUND_SKILLS*, and click **Rerun Recognition** under the
file list. The line above the result then counts the trained skills, for
example `Space skills eng 10/sci 9/tac 27 ON`. Confirming a few skill
screens' type in WARP CORE is what will teach the program to recognise
them on its own.

Specialization screens are not read; there is no need to capture them.

## What can go wrong

| What you see | Likely cause | What to do |
|---|---|---|
| A file shows the wrong type next to its name | The screen was taken for another kind | Set **Screen type** and click **Rerun Recognition** ([how](WARP_GUIDE.md#per-file-screen-type-override--rerun-recognition)) |
| A skill tree shows nothing found | Skill trees are not recognised by themselves yet | Set the type by hand, as above |
| `(no ship info recognised)` on an equipment screen | The ship header is cut off or covered | Retake the screenshot with the header on it |
| Too many or too few consoles or devices | The tier was not read, or read wrong | Check the header shows the tier in brackets; correct the result in WARP CORE |
| A group called *Unknown* or marked *(guess)* | A row name could not be read | Settle it in WARP CORE ([how](WARP_GUIDE.md#equipment-rows-marked-guess-or-unknown)) |
| A skill tree's boxes are all shifted | Part of the tree is off the picture | Retake it with the whole tree visible |

## FAQ

**Q:** Do I need every screen?
**A:** No. Take the screens you want in the build; slots from screens you
did not take stay empty in the export.

**Q:** Can I put space and ground screens in the same folder?
**A:** Yes, if they are the same character and the same build. WARP writes
the space and ground parts to their own sections of the build file.

**Q:** Can I crop the screenshots?
**A:** Yes, as long as each crop keeps the whole panel with its row names
and, for space equipment, the ship header. A full window is still the safer
choice.

## More help

- [WARP & WARP CORE user guide](WARP_GUIDE.md) — the whole program, step by step.
- The project's issue tracker on GitHub, for a screen WARP cannot read.
