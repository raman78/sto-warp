# WARP & WARP CORE — User Guide

WARP reads your Star Trek Online screenshots, recognises every slot (weapons, traits, BOFF abilities, …) and exports the result as a SETS v3.0.0-compatible build JSON.
WARP CORE lets you review, correct, and confirm what WARP found — and feed those corrections back into the community model so future recognition improves.

---

## Table of contents

1. [Preparing screenshots](#1-preparing-screenshots)
2. [Launcher window — tabs and global controls](#2-launcher-window--tabs-and-global-controls)
   - [The two lines at the bottom](#the-two-lines-at-the-bottom)
   - [Preparing recognition at start](#preparing-recognition-at-start)
3. [Using WARP — recognise a build](#3-using-warp--recognise-a-build)
   - [Force build type vs AUTO mode](#force-build-type-vs-auto-mode)
   - [Step by step](#step-by-step)
   - [Run recognition](#run-recognition)
   - [The Results view](#the-results-view)
   - [Canvas — what WARP saw](#canvas--what-warp-saw)
   - [Export to SETS JSON](#export-to-sets-json)
4. [WARP CORE — interface overview](#4-warp-core--interface-overview)
5. [Reviewing and correcting recognition](#5-reviewing-and-correcting-recognition)
6. [Confirming items and accepting results](#6-confirming-items-and-accepting-results)
6½. [Fast Correction Mode](#65-fast-correction-mode)
7. [Detection logs / System logs tabs](#7-detection-logs--system-logs-tabs)
8. [Community model — how it works](#8-community-model--how-it-works)
9. [Community sync details](#9-community-sync-details)
10. [Keyboard shortcuts](#10-keyboard-shortcuts)
11. [Tips and troubleshooting](#11-tips-and-troubleshooting)

---

## 1. Preparing screenshots

### What to capture

WARP reads the standard STO build screens **from the PC version of the game**. Console screenshots (PlayStation, Xbox) are not supported — if any end up in your folder, mark them as *Discard* (see [Double-click — change screen type](#double-click--change-screen-type) in section 4).

Open your ship/character loadout in-game and take full-screen screenshots of
the screens below. [Taking screenshots WARP can read](CAPTURE_GUIDE.md) shows
each one with an example and the result WARP produced from it.


| Screen | Contains |
|--------|----------|
| Space Equipment | Weapons, shields, engines, deflector, devices, consoles |
| Ground Equipment | Ground weapons, armor, kit, kit modules, devices |
| Space Traits | Personal space traits, starship traits, reputation traits |
| Ground Traits | Personal ground traits, reputation traits |
| Bridge Officers | Boff seats and abilities (space or ground) |
| Skills | Captain skill tree, space or ground. WARP reads which skills are trained and adds them to the SETS export. The whole tree has to be on screen. WARP does not yet tell a skill tree from other screens by itself, so you set its type by hand — see [Step by step](#step-by-step), step 4. |

Specialization screens are not read: WARP exports nothing from them, so there is no need to capture them.

> **Screenshot tip:** Use the default STO screenshot key (default: **Print Screen**) to save full-resolution screenshots. Cropped or resized images may reduce recognition accuracy.

### Non-English game clients

Since 1.0.18: WARP recognises screenshots taken with a non-English STO
client. Equipment names, ship types and slot labels that appear in the
local language (German is supported now; more languages can be added)
are translated to English automatically during detection. No extra
configuration is needed — the translation happens behind the scenes.

### How many screenshots per folder

**One build per folder — and nothing else.** In WARP the folder you open *is*
the build. You are pointing WARP at the place where that single build's
screenshots live, and it treats **every** image it finds there as part of the
same build. Keep unrelated captures out of that folder — a second build, random
screenshots, or skill trees from another character will all be folded into the
one result.

As long as they all belong to that one build, you can mix screen types freely:

- **Separate screens** — one screenshot per game tab. WARP identifies each screen type automatically.
- **Mixed screen** — a single screenshot that combines multiple tabs (assembled view). WARP detects the layout automatically.
- **Partial** — only some screens (e.g. equipment only, or traits only). Slots for missing screens are left empty.

Tip: You can include a skill-tree screenshot too. WARP uses **one space tree and
one ground tree** per build — if the folder holds more than one of either, only
the first is used and the summary line shows a ⚠ warning so you know the extras
were skipped.

Warning: **WARP CORE is different — do not apply this rule there.** In WARP CORE
the folder is a review library: a pile of screenshots you page through to check
and correct recognition, and it may hold many unrelated captures from different
builds and characters at once. "One build per folder" is a WARP rule only.

### Recommended folder structure

```
my_build/
    space_equipment.jpg
    space_traits.jpg
    boffs.jpg
    ground_equipment.jpg
```

<!-- screenshot: example folder with 4 screenshots in file manager -->

---

## 2. Launcher window — tabs and global controls

### First-run setup splash

The very first time you start `sto-warp` on a machine it opens a small
**First-run setup** window before the main launcher. The recognizer
needs a few reference packs (item icon images, equipment data,
community-tuned matcher templates) that ship separately from the
program itself, and this window walks you through pulling them down:

```
┌─ sto-warp — first-run setup ───────────────────────────────┐
│ First run: downloading reference data needed by the        │
│ recognizer.                                                │
│ This takes several minutes once; subsequent launches       │
│ reuse the cache.                                           │
│                                                            │
│  CARGO data              ✓ done                            │
│  Item & ship icons       downloading…   [████████  68 %]   │
│  Community knowledge     — waiting                         │
│  Recognition model       — waiting                         │
│  Community icon library  — waiting                         │
│  Matcher template index  — waiting                         │
│  Icon equivalence        — waiting                         │
│                                                            │
│           [Cancel (start without full data)] [Close (exit)]│
└────────────────────────────────────────────────────────────┘
```

What each row is for:

| Phase | Plain-English purpose | How long |
|---|---|---|
| **CARGO data** | The item/trait/ship dictionary that lets sto-warp recognise the *name* under a slot icon. | a few seconds |
| **Item & ship icons** | The reference pictures used to identify slot icons in screenshots. | the long one — minutes |
| **Community knowledge** | A small file of community-curated icon hashes that improves match quality. | a few seconds |
| **Recognition model** | The current shared recognition model (and a check whether a newer one is available). | a few seconds |
| **Community icon library** | A tarball of ~8 000 reviewed-and-confirmed slot crops from the community. | one or two minutes on a typical connection |
| **Matcher template index** | A local index built from the icon library — sto-warp uses it to match crops fast. | a few seconds |
| **Icon equivalence** | The small admin-curated list of "icon A and icon B mean the same item" used by the recognizer. | a few seconds |

Two buttons sit at the bottom:

- **Close (exit)** — quit cleanly, no half-state on disk. Use this if
  you just realised it's a bad time to download a few hundred MB.
- **Cancel (start without full data)** — start sto-warp now with
  whatever was already downloaded. Recognition quality will be
  reduced this session (the icon matcher has fewer examples to
  compare against). The setup window will reappear on the next
  launch so the download can finish.

When all seven phases complete the launcher opens normally and a
small marker file (`~/.config/warp/startup_sync_done`) is written so
the setup window is not shown again. If the download is interrupted
(network drop, Cancel, force-quit) the marker is **not** written —
the setup window will return on the next launch until everything has
been pulled in at least once.

After that initial run, the same seven steps run quietly in the
background on every launch (and again every 60 minutes) so the data
stays fresh; they short-circuit when nothing has changed upstream, so
the cost is normally a couple of cheap HTTP "are you still the same
version?" checks per launch.

---

### Main launcher tabs

`sto-warp` opens a single launcher window with three tabs:

| Tab | Purpose |
|-----|---------|
| **WARP — Recognition** | Open one screenshot or a whole folder, run the recognition pipeline, review results, export to SETS JSON |
| **WARP CORE — Trainer** | Review and confirm detected items so they feed back into the community model |
| **System logs** | Background activity (asset sync, model updates, knowledge cache, desktop integration) — separate from detection noise |

Each of the two tools also has its own **Detection Logs** tab inside it,
showing only that tool's runs — see [section 7](#7-detection-logs--system-logs-tabs).

### The two lines at the bottom

The bottom of the launcher has two lines, and each does one job:

```
┌ WARP — Recognition ──────────────────────────────────────────────┐
│ ...                                                              │
│ [██████████░░░░░░  [1/3] image.png · OCR…  40%       ] [Cancel]  │  ← progress
└──────────────────────────────────────────────────────────────────┘
 Recognition done — 12 item(s).          12 not yet shared [Refresh]  ← messages
```

- **The upper line, inside the tab, shows only progress.** When something
  runs — recognition, screen-type classification, or the preparation
  described below — a bar spans the whole line with its description
  written inside it. **Cancel** sits at its right while the run can be
  stopped. Between runs the line is empty; it stays in place, so the
  window does not jump when a run starts or ends.
- **The lower line, the launcher's own, shows messages.** That covers the
  background sync ("Syncing icons and ship images…", "Sync complete.") and
  what both tools report ("Loaded …", "Recognition done — 12 item(s)."),
  with the newest message replacing the one before. It also holds the
  amber "not yet shared" count (see
  [section 9](#n-not-yet-shared-in-the-status-bar)) and the
  **🔄 Refresh** button in the bottom-right corner.

**🔄 Refresh** runs the community sync again by hand: it downloads the
latest community knowledge, checks for a newer model and sends your pending
confirmations. It is greyed out while a sync is already running.

If WARP or WARP CORE is opened on its own rather than from the launcher, it
has a single line: it shows the tool's messages, and a progress bar covers
it while something runs.

### Preparing recognition at start

Recognition needs a lot loaded before it can start: the text reader, the
library of item pictures, the recognition models, and the confirmed
pictures from you and from the community that it compares against. All of
that is loaded once and then kept for as long as the program is open.

WARP loads it in the background as soon as the program starts, so your
first **Auto-Detect Slots** only has to recognise. While it loads, each
tool's progress line shows a bar such as

```
[█████░░░░░░░░░░░  Preparing recognition — icon library (2/6)  16%  ]
```

and **Auto-Detect Slots is greyed out** (its tooltip reads "Available once
recognition is prepared."). The bar moves one step per part loaded, so
steps can take different amounts of time. When it finishes, the button
comes back. It comes back to what it would otherwise be: in WARP CORE a
screenshot marked Done keeps it greyed out, and in WARP it needs a
screenshot or folder to be open.

This happens at every start and usually takes a few seconds. Your
screenshots can be opened meanwhile, and their screen types are
classified straight away, because that part does not need any of this.
The hourly sync repeats the preparation only for what it changed, such as a
newer model or new pictures, so the bar may appear briefly then too. The
line shows one bar at a time: if that happens while a recognition runs,
you keep seeing the recognition's bar, and the preparation's appears
only after it, if it is still going.

**Rerun Recognition**, which appears in WARP after you change a file's
screen type, is greyed out during the preparation in the same way.

Window geometry and tab state are persisted across runs.

---

## 3. Using WARP — recognise a build

The **WARP — Recognition** tab has a single toolbar:

| Control | What it does |
|---------|--------------|
| **Open Screenshot…** | Single-file picker (split-pane dark dialog). The file is staged into a temporary directory so the folder pipeline picks it up unchanged. |
| **Open Folder…** | Folder picker for multi-image builds. Lists every screenshot in the folder and works out its screen type; recognition waits for the next button. |
| **Auto-Detect Slots** | Runs recognition on every listed screenshot, as one build. Greyed out until recognition has finished preparing at start (see [Preparing recognition at start](#preparing-recognition-at-start)) and while screen types are being worked out. |
| **Force build type** (checkbox + combo) | See below. |
| **Export to SETS JSON…** | Below the file list, on the left. Enabled after a successful run. Writes a SETS v3.0.0-compatible build file. |

Both pickers remember the last directory you used and reopen there on the
next click.

### Force build type vs AUTO mode

When the **Force build type** checkbox is **off** (the default), WARP runs in
**AUTO mode**: every screenshot in the folder is classified independently by
the screen classifier + OCR, and per-image build type is derived from that.
This is the right mode for mixed folders where some screenshots are equipment
and others are traits, BOFFs, or specialisations.

When the checkbox is **on**, the combo's value is forced on every image — useful
when the classifier mis-reads a deliberately cropped capture and you want to
short-circuit it. Available values: `SPACE_MIXED`, `GROUND_MIXED`, `SPACE`,
`GROUND`, `BOFFS`, `SPACE_BOFFS`, `GROUND_BOFFS`, `SPACE_TRAITS`,
`GROUND_TRAITS`, `SPEC`.

Both the checkbox state and the last selected build type are persisted.

**Cross-image merge (AUTO mode).** When multiple screenshots in the folder
classify to the same build type (e.g. two SPACE_EQ frames), WARP no longer
keeps the highest-confidence item per slot. Instead each slot's candidates
compete on a blended score:

```
0.3 · geometry  (X-pitch regularity across the block)
0.3 · sibling   (panel-group coverage from the same source image)
0.4 · recog     (mean confidence; low-confidence virtuals halved)
```

This prevents a confident `__empty__` from a mis-classified frame from
overwriting a real item from the correctly classified one.

### Step by step

The idea behind WARP is that one folder holds one build. You put the
screenshots of a single ship (and, if you like, its captain's ground
loadout and skill trees) in a folder, WARP reads every picture, works out
which kind of screen each one is, and combines what it finds into a single
build that you can export for SETS.

1. **Open the screenshots.** Click **Open Folder…** and pick the folder, or
   **Open Screenshot…** for a single picture. The files appear in the list
   on the left, and WARP works out which kind of screen each one is — the
   status line shows `Classifying [1/3] …` while it does. Nothing is
   recognised yet; the line above the panes says so.
2. **Run recognition.** Click **Auto-Detect Slots** on the toolbar and wait
   for the progress bar at the bottom to finish. A screenshot takes from a
   few seconds to about half a minute.
3. **Read the result.** The window now shows three panes: the files on the
   left, the selected screenshot in the middle with a box over every slot
   WARP found, and the items it recognised on the right, grouped by slot.
   Above them, the ship WARP identified and how many items it recognised.

   ![WARP after recognising a space equipment screenshot](images/guide/space-equipment-warp.png)

   Check that the ship name and tier are right first — they decide how many
   slots the build has, so a wrong ship means wrong rows below it.
4. **Check the screen type of each file.** It is shown next to the file
   name and in the **Screen type** box above the picture. If it is wrong,
   pick the right one in that box and click **Rerun Recognition** under the
   file list. Use that button rather than **Auto-Detect Slots**: Rerun runs
   with the types you set, while Auto-Detect Slots works the types out again
   by itself. Skill trees always need this for now: WARP
   does not yet recognise them by itself and shows them as some other type
   with nothing found. Set *SPACE_SKILLS* or *GROUND_SKILLS*, rerun, and
   every skill gets a box — green for trained, red for not trained.

   ![A space skill tree after its type was set by hand](images/guide/space-skills-warp.png)

5. **Fix what is wrong, if anything.** WARP itself does not edit items. For
   one screenshot, right-click a row and choose **Open in WARP CORE**
   ([section 5](#5-reviewing-and-correcting-recognition)); to fix a few
   items across the whole batch before exporting, choose **Open in WARP
   Fast Correction Mode** ([section 6½](#65-fast-correction-mode)).
6. **Export.** Click **Export to SETS JSON…** under the file list and save
   the file. Load it in SETS with *File → Load Build*.

### Run recognition

Opening screenshots only lists them and works out their screen types.
Recognition runs when you click **Auto-Detect Slots** (or **Rerun
Recognition** after changing a type). WARP processes each screenshot through
this pipeline:

```
   [screenshot.png]
        │
        ▼
  ┌─────────────────────┐
  │ 1. Screen classify  │  MobileNetV3-Small  →  SPACE_EQ / GROUND_EQ /
  └─────────────────────┘                        TRAITS / BOFFS / MIXED / …
        │
        ▼
  ┌─────────────────────┐
  │ 2. OCR              │  EasyOCR  →  ship_name / ship_type / ship_tier
  │    (space screens)  │              (anchored on T6-X2 / T6-X / Tx tokens)
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │ 3. ShipDB lookup    │  type-first match (783 ships)  →  ship profile
  │                     │  • exact type  • word-subset (boff-Jaccard tiebreak)
  │                     │  • fuzzy 0.68  • keyword fallback
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │ 4. Layout detection │  per build_type, in priority order:
  │                     │   • Strategy 0:  BOFF marker grid (BOFFS / MIXED)
  │                     │   • Strategy 1:  EQ geometry detector (OCR-anchored)
  │                     │     (no labels: found from its cells instead)
  │                     │   • Strategy 1G: Ground EQ geometry
  │                     │   • Strategy 2:  pixel analysis (legacy)
  │                     │   • Strategy 3:  learned anchors.json
  │                     │   • Strategy 4:  default calibration
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │ 5. Icon matching    │  per slot crop  →  RecognisedItem
  │                     │   template / histogram k-NN / ArcFace embed /
  │                     │   EfficientNet softmax / community pHash
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │ 6. Render to GUI    │  RecognisedItem stream → Results view
  │                     │  + ship banner. SETS write happens only on demand
  │                     │  via Export to SETS JSON…
  └─────────────────────┘
```

A progress bar in the status bar shows the current step. Per-image progress is
forwarded as `[done/total] file.png` text, and the sub-stage progress bar moves
smoothly within each image's OCR / classify / layout / per-slot matching window
so a single-image run does not just jump 0 → 100%.

Recognition typically takes 5–30 seconds per screenshot, depending on the
number of screens, image resolution, and whether your hardware is CPU- or
GPU-accelerated.

### The Results view

After a run finishes, the **Results** tab shows everything in one view, in
three panes: the list of files from the run on the left, the selected
screenshot in the middle (see [Canvas — what WARP saw](#canvas--what-warp-saw)),
and on the right a tree of the recognised items grouped by slot:

```
Slot              Idx   Item                           Conf   Source
─────────────────────────────────────────────────────────────────────
Ship Type         1     Fleet Heavy Cruiser            –      eq.jpg
Ship Tier         1     T6-X                           –      eq.jpg
Fore Weapon       4     ▸ (expanded)
                  1     Phaser Beam Array Mk XV          0.94   eq.jpg
                  2     Phaser Beam Array Mk XV          0.91   eq.jpg
                  …
```

Order: ship metadata first (the three OCR signals SETS needs), then the
canonical pipeline order (equipment → BOFFs → traits → spec), then anything
else sorted alphabetically. A bold ship banner appears above the tree with
the recognised name / type / tier so you can sanity-check OCR at a glance
before exporting.

#### Hover tooltip with reference icon

Hovering over a bounding box **on the canvas** pops up a card that shows the **reference icon** from the local icon library alongside the slot name, item name and confidence score. This lets you compare what the detector matched against what you actually see in the screenshot — a quick visual sanity check without leaving the window.

The card belongs to the canvas, where it can sit next to the box it describes. Rows in the item lists have no tooltips: select a row and the card appears on the canvas, on the matching box.

```
  ┌──────────────────────────────────┐
  │ ┌────┐  Fore Weapons             │
  │ │icon│  Phaser Beam Array         │
  │ └────┘  Confidence: 94%          │
  └──────────────────────────────────┘
```

If the reference icon does not match what is in the bounding box, the recognition is probably wrong — right-click and open the wiki link to double-check, or jump into WARP CORE to correct it.

#### Pin tooltip on selection

A hover tooltip disappears the moment you move the mouse away, which is awkward when you want to read it while doing something else — typing a correction, comparing two boxes, or scrolling the list. Tick **Pin tooltip on selection** at the end of the main toolbar, and the tooltip for the **selected** item stays on the canvas until you select something else.

The pinned card and the hover tooltip are the same card in the same place, down to the pixel. Both appear just below the bounding box, with a small gap so the slot itself stays visible — nothing jumps, resizes or gets covered when you switch between hovering and selecting. On a box near the bottom of the picture the card goes above it instead, again clear of the slot.

```
   ┌────┐
   │icon│  bbox stays visible
   └────┘
     ┌──────────────────────────┐
     │ ┌────┐  Fore Weapons     │   ← card stays put, no hover needed
     │ │icon│  Phaser Beam Array│
     │ └────┘  Confidence: 94%  │
     └──────────────────────────┘
```

Selecting an item **either way** pins it — clicking its bounding box on the canvas, or clicking its row in the list. The two are one and the same action: whichever side you click, the other follows. Selecting a group header (a slot row with several children) unpins, because there is no single item to show.

Hovering still works on the canvas at the same time, on every box except the pinned one — there it would only repeat the card you are already looking at.

Two things you may notice if you used earlier versions:

- A card is tied to its bounding box, not to the mouse pointer, so it no longer shifts by a few pixels depending on where inside the box you point.
- Rows in the item lists no longer show a tooltip of their own. Select a row and the card appears on the canvas, on the matching box.

The checkbox sits on the toolbar of both WARP and WARP CORE (including Fast Correction Mode); each window remembers its own setting between sessions.

#### Right-click — quick actions on a Results row

Right-clicking any row in the Results tree (slot row or individual item) opens a small popup menu that operates on the source screenshot of that row:

- **Copy filename** — copies just the screenshot's filename (e.g. *Screenshot_4.png*) to the clipboard.
- **Copy full path** — copies the absolute path to the screenshot, ready to paste into a file manager or another tool.
- **Open in WARP CORE** — only shown when WARP is running inside the launcher window (not in standalone `sto-warp gui`). Jumps straight to the WARP CORE tab with the screenshot pre-selected so a correction can be made without scrolling through the file list.
- **Open in WARP Fast Correction Mode** — hands the **entire current batch** (every screenshot in the run) to WARP CORE in a special temporary workspace that does not touch the local training set. Use this when a few items still need polishing before exporting the SETS JSON, but you do not want the fixes to permanently rewrite the standing training data. See [Fast Correction Mode](#65-fast-correction-mode).
- **Open on vger.stobuilds.com** — opens the matching category page on vger (e.g. *space-equipment* or *starship-traits*) in your browser, where you can search for the item. Only shown for equipment and trait slots — BOFF abilities do not have a vger page.
- **Open on STO Wiki** — opens the item's page on the STO Wiki in your browser.

  The wiki usually does not title a page with the plain item name. Traits and bridge officer abilities carry a note in brackets — *Harmonic Shield Linkage (space trait)*, *Heisenberg Amplifier (ability)* — and an item with no page of its own is described on the page of the set it belongs to, so a console can land on *31st Century Temporal Technologies Set*. WARP does not guess the address from the name: it uses the page each item was catalogued from, so the link opens the right article instead of a "page does not exist" screen.

  This is also why the slot the item sits in matters. *Adaptive Offense* is two different traits, one for space and one for ground, with a page each; whether you right-click it in a space trait row or a ground one is what picks between them. If an item was recognised into the wrong slot, the link still finds it — looking it up is usually what you want to do about a wrong name.

The clicked filename is shown as a disabled header at the top of the menu, so it is always clear which file the action will affect — useful when the same slot has children from several different screenshots.

> **Tip:** The two external-link actions also appear when you right-click a bounding box on the canvas, so you can look up any item straight from the visual overlay.

### Canvas — what WARP saw

The middle pane of the Results view shows *what WARP saw*: the screenshot
selected in the file list, with a box drawn over each detected slot. Each
box is stamped with the slot name and confidence.

Box colour is keyed to slot family — deterministic so the same slot always
gets the same hue across screenshots in a batch:

| Family | Colour |
|--------|--------|
| BOFF abilities | Orange |
| Traits | Green |
| Specializations | Magenta |
| Consoles | Violet |
| Deflector / engines / warp core / shields / devices | Blue |
| Weapons | Red |
| Ground armor / kit / kit modules / personal shield / ground devices | Cyan |
| Everything else | Stable hashed hue derived from the slot string |

Hovering over a bounding box shows a tooltip with the reference icon, item name, slot and confidence — the same tooltip described in [Hover tooltip with reference icon](#hover-tooltip-with-reference-icon) above. Right-clicking a box opens the item-link menu (vger / STO Wiki).

Use the canvas to spot mis-aligned bboxes (wrong row, off-by-one column) at a
glance, then jump into WARP CORE to correct them.

#### Per-file screen-type override + Rerun Recognition

Above the canvas a **Screen type:** dropdown lets the detected type of the currently-selected screenshot be overridden. The dropdown includes a **Discard** option — pick it for any screenshot that is not a PC build screenshot (console screenshots, irrelevant images, etc.). Discarded files produce no recognition results. When at least one file has been changed, a **Rerun Recognition** button appears at the bottom of the file list — clicking it re-processes the affected files with the corrected types, without touching the rest of the batch. Useful when WARP misclassified a single screenshot (e.g. mistook a *Boffs* screen for *Specialisations*) and only that one needs a second pass.

A small amber label next to the dropdown indicates when the current file is using an override rather than the auto-detected type.

### Export to SETS JSON

When a run finishes the **Export to SETS JSON…** button enables. It writes a
build file you can open in the SETS build planner with `File → Load Build`.

The status bar reports a one-line summary on success:

```
SETS build → /path/to/build.json  ·  ship=Fleet Heavy Cruiser
            eq=24  traits=11  boff_ab=12  ·  3 unmatched
```

If some equipment rows were only guessed or are Unknown (see
[Equipment rows marked (guess) or Unknown](#equipment-rows-marked-guess-or-unknown)),
their items are **not** written, and the summary says so — *"4 left out —
equipment rows whose type is a guess or Unknown"*. Open the screenshot in
Fast Correction Mode, settle those rows, and send the result back to export
them.

A bridge officer ability that has no free slot in its seat is not written
either, and the summary names it — *"1 BOFF abilities left out — no free slot
in their seat: Beams: Fire at Will"*. WARP gives each seat as many slots as
SETS shows for that ship. That includes the Science Destroyers, whose
Tactical seat has four slots in SETS and in the game even though the ship's
listing says three. So the message means the screenshot shows more abilities
in a seat than that ship's seat can hold. Check that the screenshot belongs
to the ship WARP recognised — a bridge officer screen from another ship
produces exactly this.

Space and ground bridge officers are written to their own halves of the
build. WARP tells them apart by the marker beside each seat — ground seats
have a brown one — so a ground away-team screen that ended up in a space
folder lands in the ground section instead of in the ship's seats. Keeping
one build per folder is still the better habit: the rest of that ground
build (kit, weapons, armour) is not in the folder.

#### The file is checked before it is written

SETS is quiet about builds it does not like: an item name it cannot place is
dropped without a word, and a bridge officer seat with no profession shows up
as "None / None". Both look like WARP missed something, when in fact the file
was written wrong.

So every export is checked against the format SETS expects. The file is always
written — a check that refuses to save would be worse than the problem — and
if anything is off you get a notice listing what:

```
┌─ SETS schema warnings ───────────────────────────────┐
│  The exported build breaks the SETS format contract  │
│  in 2 place(s), 2 of which SETS resolves by silently │
│  dropping the entry.                                 │
│                                                      │
│  The file was written — this is a WARP bug worth     │
│  reporting.                                          │
│                                                      │
│      [ Show Details… ]  [ Report on GitHub ]  [ Close ]
└──────────────────────────────────────────────────────┘
```

**Report on GitHub** opens your browser with a bug report already filled in —
the list of problems, your WARP version and the ship. Nothing is sent until you
press submit on that page, and the report contains item names and version
numbers only, never file paths or your user name.

Tip: the same list is also written to the detection log — the one shown on
the WARP tab's **Detection Logs**, saved as `warp_detection.log` (see the log
file table in section 7). You can send it later even if you closed the notice.
Attach that file to a report; the system log does not contain the list.

#### When SETS cannot take an item that was recognised correctly

There is a second, different notice, and it is not a fault report:

```
┌─ SETS schema warnings ───────────────────────────────┐
│  SETS will drop 2 item(s) from this build on import: │
│                                                      │
│  Elite Fleet Phaser Pulsewave, Hangar - Elite …      │
│                                                      │
│  WARP recognised them correctly and the exported     │
│  file is correct — SETS is unable to place them.     │
│  They are counted so the case for adding them can    │
│  be made upstream.                                   │
│                                                      │
│      [ Show Details… ]              [ Close ]        │
└──────────────────────────────────────────────────────┘
```

There is no **Report on GitHub** button here on purpose. Nothing is broken on
this side: the picture was read right and the file says the right thing. SETS
builds its item list from the same public wiki tables WARP does, and for a
handful of items those tables have no entry — or have one that the SETS
importer passes over. Either way the item is dropped when you load the build,
and no change to WARP can prevent that.

What you can do is nothing, and that is fine: the build imports, minus those
slots, and you can add them by hand in SETS. WARP keeps a private tally of
which items this happens to, so the case for fixing it can be put to the
people who maintain the wiki or SETS with real numbers behind it rather than
one player's screenshot. The tally holds item names only — no screenshots and
no build files — and is sent no more than once a day.

The same notice, again without a report button, can also say that a ground
ability *sits lower than the wiki says it unlocks*: *"1 ground ability slot(s)
sit lower than the wiki says the ability unlocks: Photon Grenade"*.

Every bridge officer ability unlocks at a certain officer rank, and SETS and
WARP both take those ranks from the STO wiki. For a few ground abilities the
wiki's rank is one step higher than the game's. Photon Grenade is the one
seen most often: the game lets you put it in an officer's first slot, the
wiki says it needs the second. WARP read the slot from your screenshot, so
the game is right and the file says what you have. The build loads in SETS
with the ability where you put it; only SETS' own list of abilities would
not offer it in that slot if you picked it by hand.

There is one visible side effect. The small Roman numeral on an ability icon
(I, II or III) is its level, and WARP does not read it from the picture — it
works it out from the slot and the wiki's ranks. When the wiki is a step off,
so is that level: a Photon Grenade III in the third slot is written as
Photon Grenade II. If the level matters to you, change it in SETS after
loading the build. This goes away once the wiki is corrected.

#### Checking a build file yourself

Any saved build file can be checked from a terminal, including one that SETS
itself wrote:

```
sto-warp validate-build "/path/to/build.json"
```

It prints nothing but a "clean" line when the file is fine, and one line per
problem when it is not. Add `--no-cargo` to skip the checks that need the item
database, if you are offline.

---

## 4. WARP CORE — interface overview

The **WARP CORE — Trainer** tab in the launcher has three panels.

```
+------------------+------------------------------+-----------------------------+
|   LEFT PANEL     |       CENTER PANEL           |        RIGHT PANEL          |
|                  |                              |                             |
|  Screenshots     |   [canvas / screenshot]      |  Recognition Review         |
|  ----------      |                              |  ----------                 |
|  screen1.png [ok]|  (zoom with Ctrl+wheel)      |  Slot           Item   Conf |
|  screen2.png [? ]|  (bboxes drawn on items)     |  ─────────────────────────  |
|  screen3.png [ ] |                              |  ▾ Fore Weapon            4 |
|                  |                              |     1  Phaser Array   94%   |
|  [progress bar]  |  +------------------------+  |     2  Phaser Array   91%   |
|  3/6 confirmed   |  |  Screen type [combo  ] |  |     3  ???            31%   |
|                  |  |  Slot:  [combo box   ] |  |  ▾ Tactical Console       3 |
|  [✓ Mark Done]   |  |  Item:  [name field  ] |  |     1  Vulnerability  82%   |
|                  |  |  [  Accept (Enter)   ] |  |     2  Vulnerability  77%   |
|                  |  +------------------------+  |                             |
|                  |                              |  ⟷ Item / Conf column edge   |
|                  |                              |    is draggable.            |
|                  |                              |                             |
|                  |                              |  [+ Add BBox] [- Remove]    |
|                  |                              |  [Clear All BBoxes]         |
|                  |                              |  [x] Auto >= [0.75]         |
|                  |                              |  [   Accept (Enter)    ]    |
+------------------+------------------------------+-----------------------------+
```

The Review tree is grouped by slot family — each top-level row is a
slot name with a child count, expandable to show the individual
items in pipeline order. Clicking either a group header or an item
child selects the matching bbox on the canvas and the corresponding
row in the Annotate panel. The Item ↔ Conf column edge is
draggable; the chosen width is remembered across sessions. The
currently selected row is rendered in bold across both columns to
keep it visually anchored as the tree scrolls.

### Toolbar

| Button | Action |
|--------|--------|
| **Detect Screen Types** | Classifies every screenshot in the folder using the MobileNetV3-Small screen classifier (Equipment / Traits / Boffs / Specializations / Mixed). Runs automatically when you open a folder — use the button to re-run it manually if you rename or replace files. Files you have already confirmed with a checkmark are skipped. |
| **Auto-Detect Slots** | Re-runs the full recognition pipeline on the **currently selected screenshot**. Items you have already confirmed are preserved and used as seeds for icon matching — only unconfirmed slots are re-processed. Use this after correcting a few items to let WARP retry the remaining ones with better context. |

While **Detect Screen Types** is running, the status bar shows a
determinate progress bar with a **Cancel** button (live count of
files done out of total), and the toolbar actions are temporarily
greyed out so a second pass cannot be started on top of the first.
Clicking **Cancel** stops the classifier at the next file boundary
— files already classified keep their detected type, the remaining
files stay on their previous value. The toolbar comes back as soon
as the run finishes or is cancelled. The same progress + Cancel
behaviour applies to the equivalent screen-type pass in the WARP
tab (run automatically when a folder is opened).

---

### Left panel — Screenshots list

Note: Unlike WARP, this folder is **not** tied to a single build. It is a review
library — it can hold as many screenshots as you like, from different builds and
characters, and you page through them to check and correct recognition. The
"one build per folder" rule from the WARP tab does not apply here.

Above the list, a **Filter by filename…** field narrows the list in real time. Typing a few letters of a filename hides everything that does not match — useful when an import folder holds dozens of screenshots and only one needs revisiting. The little ✕ inside the field clears the filter.

Lists every screenshot file in the folder. Each entry shows the detected screen type (e.g. *Space Equipment*, *Traits*, *Boffs*) and a **checkbox**:

- **Checked (✓)** — screen type confirmed by you; Detect Screen Types will not overwrite it
- **Unchecked** — screen type was auto-detected and is still tentative; may be updated on re-detect

**How to confirm a screen type:**
- **Tick the checkbox manually** next to the filename — confirms whatever type is currently shown.
- **Change the type via the Screen Type dropdown** (top of the center panel) — the correct type is set and the checkbox is ticked automatically.
- **Double-click the filename** — opens a menu of every screen type; pick one to set it and tick the checkbox in one step.

Auto-detected types start unchecked. If the classifier guesses wrong, change the type in the dropdown and it will be confirmed immediately. Un-ticking a checkbox removes the manual override so the classifier can re-classify that file next time.

Click a filename to load it into the canvas.

#### Double-click — change screen type

Double-clicking a filename in the list opens a popup menu with every supported screen type (*Space Equipment*, *Ground Equipment*, *Space Traits*, *Ground Traits*, *Bridge Officers*, *Specialisations*, *Skills*, *Space Skills*, *Ground Skills*, *Discard*, *Unknown*). The current type is shown as ticked. Picking a different one immediately reclassifies that screenshot, ticks the confirmation checkbox and clears the cached recognition so the next Auto-Detect runs against the corrected type. Faster than reaching for the Screen Type dropdown above the canvas when several files need re-typing in a row.

Tip: Changing the screen type used to be on the right-click menu. It is now on double-click — right-click copies the file name or path instead (see below).

Picking **Discard** marks the screenshot as "not a build screenshot" — for example, a console screenshot, a random image, or anything else that is not part of a PC build. Discarded screenshots are automatically marked as Done. No recognition is attempted on them, and they are not included in any export.

*Discard* and the three *Skills* types are also real training labels now, alongside Equipment, Traits and the rest — until recently they were offered in the menu but thrown away before they reached the model. Each of them needs a handful of examples from the community before the program can start recognising that kind of screen on its own, so marking a few is what gets it started. See [Your contribution](#your-contribution) in section 8 for what leaves your machine when you do.

#### Right-click — copy the file name or path

Right-clicking a filename opens a small menu with the file name at the top and two actions:

| Action | What it does |
|--------|--------------|
| **Copy filename** | Copies just the file name (e.g. `overview.png`) to the clipboard |
| **Copy full path** | Copies the complete location of the file on your disk |

This is the same menu you get when you right-click a file on the WARP recognition tabs, so copying a path works the same way throughout the app. Handy when you want to point someone at a specific screenshot or paste its location into another program.

#### Screenshot colour coding

| Colour | Meaning |
|--------|---------|
| White | No annotations yet |
| Light blue | Has annotations — in progress |
| Green | Marked Done — fully annotated and locked |

#### Marking a screenshot as Done

When you have finished annotating all items on a screenshot, click **✓ Mark Done** (below the progress bar) or press **Alt+D**. This:

- Locks the screenshot — no new bounding boxes can be added
- Saves the confirmed slot layout to the local layout database (used to improve auto-detection on similar screenshots)
- Colours the entry green in the list

If you need to make changes, click **↩ Back to Edit** (same button) or press **Alt+D** again to unlock it.

Skill-tree screens are marked Done for you as soon as you confirm their type,
either from the type menu or by ticking the checkbox. The skills themselves are
shown but cannot be edited (see [Skill-tree screens](#skill-tree-screens)
below), so the type is the only thing left to check. A type the program only
guessed is not marked Done: it stays open until you have looked at it, because
that confirmed type is what teaches the program to recognise skill screens.

### Center panel — Canvas

Displays the current screenshot with coloured bounding boxes drawn over each detected item slot:

| Box colour | State | Meaning |
|------------|-------|---------|
| Red          | `pending`         | Detected but not yet reviewed — needs your attention |
| Green        | `confirmed (user)`| Accepted by you (Enter / autocomplete pick / Accept button) |
| Light blue   | `confirmed (auto)`| Auto-accepted by the program because confidence ≥ Auto threshold (default 0.75). Persists across restarts so you can tell at a glance what *you* confirmed vs what the program did. Editing the name re-flags it as user-confirmed (green). |
| Orange       | `community conflict` | You previously confirmed this slot as one item, but the current community model now proposes a different name. The bbox waits for you to re-verify instead of being silently overwritten. See [Community conflicts](#community-conflicts) in section 6. |
| Cyan         | `text slot`       | Ship Type / Ship Tier — read from the text at the top of the screenshot, not by matching icons. These do carry a confidence, and it depends on where the value came from — see [Where the ship tier comes from](#where-the-ship-tier-comes-from) below |
| Grey (empty name) | `pending, no match` | The grid found this slot but the icon matcher had low confidence (< 0.35) or the match name had the wrong type for the slot. The bbox is kept so you can correct it manually — type the right name and Accept. |
| Gold crosshair | (drawing)       | While Alt+LMB drag is in progress — the bbox you're currently drawing |

Diagram:

```
   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
   │░░░░░░░░░░░░░░│   │██████████████│   │▓▓▓▓▓▓▓▓▓▓▓▓▓▓│
   │░░ pending  ░░│   │██  user OK ██│   │▓▓ auto OK  ▓▓│
   │░░░ (red)  ░░░│   │██ (green)  ██│   │▓ (light blue)│
   └──────────────┘   └──────────────┘   └──────────────┘

   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
   │░░░░░░░░░░░░░░│   │┄┄┄┄┄┄┄┄┄┄┄┄┄┄│   │▒▒▒▒▒▒▒▒▒▒▒▒▒▒│
   │░ text slot ░│   │  no match    │   │▒▒ conflict ▒▒│
   │░░░ (cyan) ░░│   │  (grey)      │   │▒▒ (orange) ▒▒│
   └──────────────┘   └┄┄┄┄┄┄┄┄┄┄┄┄┄┄┘   └──────────────┘
```

#### Ship Type / Ship Tier bboxes

Cyan bboxes are special — they are not matched against the item database. Instead, the text inside them is read by OCR and used to identify the ship and its tier. They behave differently from equipment bboxes:

- **No confidence score** — there is no "correct/incorrect" percentage; the OCR result is shown as the item name.
- **No autocomplete** — type the text as it appears in the screenshot if you need to correct it.
- **No duplicate warning** — Ship Type and Ship Tier bboxes are allowed to overlap each other (see below).

The ship name (e.g. *U.S.S. Enterprise*) is detected internally by WARP for layout positioning but is **not** shown as a slot in the results or review tree. You cannot draw or confirm a Ship Name bbox — only Ship Type and Ship Tier are user-facing.

#### Ship Type and Ship Tier overlap

In STO screenshots the ship type label (e.g. *"Fleet Temporal Science Vessel"*) and the tier label (e.g. *"T6-X"*) appear close together and sometimes on adjacent lines.

When drawing these bboxes manually:

- **Ship Type** — draw the bbox over the **full ship type text**, even if it spans two lines. A two-line Ship Type bbox will physically overlap with the Ship Tier bbox. This overlap is **intentional and expected** — the duplicate warning does not trigger for cyan text slots.
- **Ship Tier** — draw a **separate, smaller bbox** that covers **only the tier token** (e.g. just the `T6-X` fragment). Do not include the ship type text in this bbox.

Example:

```
┌─────────────────────────────────────┐  ← Ship Type bbox (full 2 lines)
│ Fleet Temporal Science Vessel       │
│ T6-X                   ┌───────┐   │  ← Ship Tier bbox (tier token only)
└────────────────────────┤  T6-X ├───┘
                         └───────┘
```

If both bboxes are confirmed correctly, WARP will extract the ship class from Ship Type and the upgrade tier from Ship Tier independently.

Tier OCR is tolerant of common misreads in the bracket. Variants such as `[T6-Xz]` (the `2` misread as `z`) or `[TB-X2]` (the `6` misread as `B`) are snapped to the closest real tier. When two tiers are equally plausible, the higher one is preferred — a single missing character in the OCR will not silently demote a `T6-X2` ship to plain `T6`. Clean readings are left untouched.

##### When the tier is not on the screenshot at all

Plenty of screenshots simply do not include the tier badge — it sits outside the captured area, or the header is cropped. WARP then works the tier out instead of leaving it blank.

An upgraded ship (`T6-X`, `T6-X2`) carries extra slots: one or two more Universal Consoles, Devices and Starship Traits than the same ship without the upgrade. WARP counts what is actually on the picture, compares it with what that ship normally has, and fills in the upgrade level from the difference. The ship's base tier comes from the ship database, so only the upgrade part is worked out from the image.

The result appears as a normal Ship Tier row marked **Inferred**, drawn over the ship-class line — the place the badge would occupy if it were in frame. From there it behaves like any tier WARP reads directly: it is used for slot counts and it goes into the build you export.

Tip: if the value is wrong, correct it like any other row. Your correction wins.

Two things worth knowing:

- The counting also runs when the badge *is* readable, and can raise a tier that was read too low. A `[T6-X2]` misread as `[T6-X]` leaves the build a slot short in every panel, with nothing to show you why; if the picture holds more slots than the badge allows, the badge loses.
- It can only ever add an upgrade, never rule one out. A build with empty slots looks the same as a ship without the upgrade, so when WARP sees no extra slots it claims nothing rather than guessing "no upgrade".

##### Where the ship tier comes from

The Ship Tier row can be filled from three places, and its confidence tells you which — so you know how hard to look at it.

| Confidence | Where the value came from |
|---|---|
| 100% | **You confirmed it** on this screenshot before. It is your own answer, handed back. |
| 90% | **Read off the badge** in the header. Measured against 80 screenshots whose tier a person had confirmed, the badge reading agreed on 74 of the 79 it managed to read — about nineteen times in twenty. |
| 45% | **Worked out from the slots on screen**, as described above. Deliberately below the lowest auto-accept setting, so this one always waits for you. |

The reason the badge is not treated as certain: nearly all of its mistakes are the same one — `[T6]` read as `T1`, on smaller screenshots. `T1` is a real tier, so nothing further down the line objects, and a build sized for a T1 is missing most of its slots. Nineteen times in twenty is good, and it is not good enough to write into your training data unseen.

Whatever the source, the row always shows the tier the build was actually sized from — the same value used for the slot counts and written into the export. If you correct it, your correction wins from then on.

| Action | How |
|--------|-----|
| Zoom in / out | **Ctrl + scroll wheel** (1× – 6×, anchored to cursor) |
| Select a box | **Left click** on the box — highlights it in the review list |
| Hover over a box | Shows a tooltip just below the box (above it near the bottom edge) with the reference icon, slot, item name and confidence — compare the icon with what you see in the bbox to spot mismatches. After you confirm or correct an item, the tooltip updates to the icon and name you confirmed and notes whether it was confirmed by you or auto-accepted by the program |
| Keep a tooltip on screen | Tick **Pin tooltip on selection** at the end of the toolbar — the selected box keeps its tooltip while you type the correction. See [Pin tooltip on selection](#pin-tooltip-on-selection) |
| Right-click a box | Opens the item menu: **Pick from similar icons…**, plus **Open on vger.stobuilds.com** and **Open on STO Wiki** when the box has a name — the same menu as right-clicking its row |
| Draw new box | **Alt + LMB drag** — hold Alt, click and drag over an item icon |
| Draw mode toggle | **Alt+A** button in the right panel — cursor stays as crosshair until toggled off |

Below the canvas is the **Annotate panel**:
- **Slot** — dropdown to select the slot type for the current box
- **Item** — text field with autocomplete; type the item name
- **Accept** — confirms the item (also triggered by Enter)

The **Item** input adapts to the slot:
- **Ship Tier** — the field becomes a dropdown limited to the canonical tier values (*T1, T2, … T6-X, T6-X2*). Picking one accepts the bbox in one click.
- **Ship Type** — the field becomes a searchable dropdown of every ship class in the in-game roster. Type any fragment of the name (case-insensitive, matches anywhere in the string — e.g. *"intel"* finds every Intelligence ship) and pick from the popup, or finish typing and press Enter to accept. Useful when the exact ship class is hard to recall.
- **All other slots** — plain text input with item-name autocomplete scoped to the slot type.

#### Skill-tree screens

A Space or Ground skill tree is shown with a box on every skill: **green** for
trained, **red** for not trained or locked. The line above the review list
gives the totals, for example `Space skills ON — Eng 10/30 · Sci 9/30 ·
Tac 27/30`, or for ground the count in each of the four trees. For a screen
marked just *Skills*, the line also says whether it was read as the space or
the ground tree.

This is the same reading WARP puts into its SETS export, shown here so you can
check it. It cannot be edited. Skills are read by a fixed rule, not by a model
that learns, so a correction here would have nowhere to go. If the boxes miss
the tree entirely, the line says so: set the type to *Space Skills* or
*Ground Skills*, or pick the right type if it is not a skill screen at all.

### Right panel — Recognition Review

Lists all items detected in the current screenshot, one row per slot. Each row shows:
- Slot name (e.g. "Fore Weapon 3")
- Recognised item name (or "???" if not matched)
- Confidence percentage (the **Conf** column), colour-coded:
  - **Green** ≥ 85% — confident match
  - **Yellow** 70–84% — uncertain, review recommended
  - **Red** < 70% — poor match, manual correction needed

**What Conf measures.** Despite the name, it is not a probability that
the answer is right. It says how closely the crop matches the reference
picture the recogniser picked, on that method's own scale:

| Where the answer came from | What the number is |
|---|---|
| a picture the community confirmed, or its wiki icon (most rows) | how similar the crop is to the closest such picture |
| a community fingerprint match | 100% — the crop's fingerprint equals one the community voted on (and the picture check passed) |
| a confirmed crop from your own session | how similar the crop is to that crop |

So 90% means "looks very much like the pictures WARP has of this item",
not "90% chance it is this item". Two items drawn almost alike can both
score high, an item WARP only knows from its wiki icon scores lower
than it deserves (a clean wiki picture and an in-game crop never match
closely), and an unrelated item with the same rarity frame and background
can still reach 40%. Treat Conf as an ordering and a hint; the icon in
the box decides.
- Status — how far along the row is.

The two columns answer different questions, and it is worth knowing which is
which. **What the slot holds** is the item name, plus the row's colour. **How
far the row has got** is the Status. An empty slot you have checked and an
empty slot nobody has looked at say the same thing in the name column —
`[empty slot]` — and differ only in Status. That split is why you can tell a
reviewed row from an unreviewed one at a glance, whatever is in it.

| Status | What it means |
|---|---|
| **Match** | Recognised at 70% or better, waiting for you to accept it. |
| **Low** | Recognised, but under 70% — check this one before accepting. |
| **Unmatched** | Nothing was recognised inside this box. |
| **Pending** | The program decided this slot holds nothing — empty or inactive — and is waiting for you to agree. |
| **Auto** | Accepted for you, because the confidence was above the auto-accept threshold. |
| **Confirmed** | You accepted this row yourself. |
| **Inferred** | Not read off the screenshot — worked out from what the rest of the picture shows. See [When the tier is not on the screenshot at all](#when-the-tier-is-not-on-the-screenshot-at-all). |
| **Type ✕** | The item was recognised, but it does not belong in this kind of slot. |
| **Conflict** | Your saved answer and the community's answer disagree. See [Community conflicts](#community-conflicts). |

"Empty" and "Inactive" are not statuses. They describe what is in the slot, so
they appear in the name column as `[empty slot]` and `[inactive slot]` — see
[Annotating empty and inactive Bridge Officer slots](#annotating-empty-and-inactive-bridge-officer-slots).
Accepting one moves its
Status to **Confirmed** like any other row; while it was listed as a status
instead, a confirmed empty slot went on reading "Empty" for ever and there was
no way to see you had already checked it.

Every status can be changed. Pick the row, correct the name, and accept it — an **Inferred** or **Auto** row is no more final than any other.

**An amber ⚠ line under the list** means the last recognition could not
do part of its job, and says what failed. The common case is text that
could not be read. Without it the program cannot see the slot labels, the
ship or the tier, so it guesses the layout, and items may be missing or in
the wrong slot. Do not accept such a screenshot as it stands. Run
Auto-Detect again, and if the line comes back, the log has the details. The
line clears when you open another screenshot or detect again.

The line also tells you when WARP could not be sure what a row of the
equipment panel is — usually on a screenshot cut so that the row labels are
missing: *"Equipment rows whose type could not be read for certain: 2 guessed
(Devices, Universal Consoles); 1 Unknown…"*. Those groups are marked in the
list; see [Equipment rows marked (guess) or Unknown](#equipment-rows-marked-guess-or-unknown).

**Starting Auto-Detect while one is running** stops the earlier run. Only
the newest one reports back: its progress bar keeps moving and its results
fill the list. The one you replaced no longer shows "Recognition cancelled"
over a run that is still working.

**Select** any item row to see its card on the canvas, next to the matching bounding box: matched reference icon, slot, item name and confidence. The reference icon is the picture from the icon library that the detector decided was the best match — if it does not look like the icon in the bounding box, the match is wrong and you should correct it. (Selecting a row and clicking the box on the canvas are the same action — either way both sides follow.)

**Move through the list with the Up and Down arrow keys.** They work wherever you are in the window — after clicking a box on the canvas you do not have to click back into the list first. Each press moves one slot and steps over the grey group headings. Typing fields, the drop-downs and the screenshot list on the left keep their own arrow keys, so nothing you are editing gets disturbed.

**Enter also moves you on once an item is green.** On an item that still needs an answer, Enter accepts it and jumps to the next one that does. On an item you have already confirmed and not changed since, there is nothing left to accept, so Enter simply steps to the next slot — the same as pressing Down. That holds whether you are on the canvas, in the item list or in the name field, so you can walk a finished screenshot with one key. Change the name or the slot first and Enter goes back to meaning "accept", saving your correction.

**Right-click** any item row, or its box on the canvas, to open the item menu:

- **Pick from similar icons…** opens the picker described below. It is there
  for every icon slot, recognised or not, because an unrecognised slot is
  where it helps most.
- **Open on vger.stobuilds.com** — opens the relevant vger category page in your browser (equipment or traits). Not shown for BOFF abilities.
- **Open on STO Wiki** — opens the item's wiki page directly so you can verify what the item looks like, what set it belongs to, etc. Same behaviour as in the Results tree, including how the slot decides between two traits of the same name — see [Right-click — quick actions on a Results row](#right-click--quick-actions-on-a-results-row).

#### Picking the item from similar icons

When a slot is recognised wrongly, you no longer have to open vger and
compare icons by eye. **Pick from similar icons…** opens a window with the
crop, enlarged four times, on the left, and the items this slot can hold on
the right, most similar first. Each tile shows the item's icon **at the same
size as the crop**, so the two can be compared directly, with the similarity
percentage in front of its name. The selected tile is framed, and stays
selected when you show more tiles, show all, or search, as long as it is
still in the list.

The window opens full-screen the first time. Resize or move it as you like;
it reopens the way you left it.

```
┌─ Pick the item — Aft Weapons ────────────────────────────────────────┐
│ This crop    [ Search by name — lists every item this slot can hold ]│
│ ┌────────┐   ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐              │
│ │ (4×)   │   │icon│ │icon│ │icon│ │icon│ │icon│ │icon│  …           │
│ └────────┘   └────┘ └────┘ └────┘ └────┘ └────┘ └────┘              │
│ Now: Trans-  71% Adv- 69% Sen- 48% Ba'ul  43% Cov- …                 │
│ phasic Mine  anced    sor-Lin… Antiproton ert                        │
│ Launcher                                                             │
│  Closest 30 of 386 [Show 30 more][Show all 386 for Aft Weapons]      │
│                                           [Use selected] [Cancel]    │
└──────────────────────────────────────────────────────────────────────┘
```

- It opens on the **30 closest** items; **Show 30 more** adds the next 30.
- **Show all … for <slot>** lists every item this slot can hold, still in
  similarity order, like the category page on vger. Use it when none of the
  closest is right and you do not know the name to search for.
- If none of them is right, type in the **search** box. It then lists
  every item of that slot whose name contains all the words you typed,
  however far down the similarity order it is. This is the same list vger
  would show for that category.
- Double-click a tile, or select it and press **Use selected**. That
  confirms the slot under that name, exactly as if you had typed it and
  pressed Accept, so it is shared as your answer.

The percentage is **similarity, not probability**: how much the crop looks
like the pictures WARP has of that item, exactly as described under
[What Conf measures](#right-panel--recognition-review). It orders the tiles;
it does not decide. The right item can sit well down the list, for two
common reasons:

- **WARP only has its wiki icon.** An in-game crop never matches a clean
  wiki picture closely, so such an item scores low even when it is right.
  Once you pick it, your crop becomes its first real picture and it scores
  properly after the next training.
- **Someone confirmed a look-alike under the wrong name.** Then the wrong
  name shows your exact picture at a high score. Picking the right one
  sends your correction.

At the bottom:
- **Add BBox** — enter draw mode to add a missing box (Alt+A)
- **Remove** — delete the selected box (Alt+R or Del)
- **Clear All BBoxes** — remove every bbox on the current screenshot at once. A confirmation dialog offers the option to spare boxes that are already marked confirmed, so the destructive action does not wipe accepted work by accident. Useful when Auto-Detect placed a row in the wrong family and the whole image needs to be re-detected from a clean slate.
- **Auto ≥ [threshold]** — automatically accept items above the threshold; adjust the spinner to change it (default 0.75)

<!-- screenshot: WARP CORE window with a loaded screenshot and mixed confirmed/pending items -->

---

## 5. Reviewing and correcting recognition

### Step-by-step user journey

The intended WARP CORE workflow, end to end. This is what WARP CORE looks
like with a screenshot opened from WARP (**Open in WARP CORE**): the files on
the left, the picture with a box over every slot in the middle, and the
review list on the right. Here every item was above the Auto threshold, so
all of them are auto-confirmed — light blue boxes, *Auto* in the Status
column — and the selected one is drawn in dashed yellow.

![WARP CORE with a space equipment screenshot opened from WARP](images/guide/space-equipment-core.png)

```
   START: open WARP CORE → pick a folder of screenshots
        │
        ▼
   ┌─────────────────────────────────────────────────┐
   │ A. SCREEN TYPES                                 │
   │    On folder open, every file is classified     │
   │    (SPACE_EQ / GROUND_EQ / TRAITS / BOFFS /     │
   │     SPECIALIZATIONS / SPACE_MIXED / …).         │
   │    For each file: check the type next to the    │
   │    filename. If correct → tick the checkbox.    │
   │    If wrong → change it via the Screen Type     │
   │    dropdown above the canvas (auto-ticks).      │
   └─────────────────────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────────────────────┐
   │ B. AUTO-DETECT SLOTS                            │
   │    Select a screenshot in the left panel.       │
   │    Click "Auto-Detect Slots" (toolbar) to run   │
   │    the recognition pipeline on it.              │
   │    Items appear in the right panel's review     │
   │    list, sorted by confidence (lowest first).   │
   │    Items above the Auto-accept threshold are    │
   │    auto-confirmed (light blue) immediately.     │
   └─────────────────────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────────────────────┐
   │ C. REVIEW & CORRECT                             │
   │    For each remaining pending (red) item:       │
   │      • Click it → canvas highlights the box.    │
   │      • Correct name? Press Enter / click Accept │
   │        → box turns green.                       │
   │      • Wrong name? Type the right one (autocom- │
   │        plete) and Accept.                       │
   │      • Box in wrong place? Del to remove, then  │
   │        Alt+drag a new one on the right icon.    │
   │    For grey (empty-name) bboxes: type the name. │
   │    For missing slots: Alt+drag directly on the  │
   │    canvas to add a new bbox.                    │
   └─────────────────────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────────────────────┐
   │ D. MARK DONE                                    │
   │    When the screenshot is fully reviewed, click │
   │    "✓ Mark Done" (or Alt+D).                    │
   │    Locks the screenshot, saves its layout to    │
   │    anchors.json (improves future detection on   │
   │    similar screens), colours the entry green    │
   │    in the file list.                            │
   └─────────────────────────────────────────────────┘
        │
        ▼
   Repeat B–D for the next screenshot in the folder.
        │
        ▼
   END: confirmed crops upload automatically in the
        background (at start, then every 60 min).
```

### Typical micro-loop (per item)

1. Pick the lowest-confidence red item in the review list (sorted automatically).
2. Select the row, or hover its bbox on the canvas — the card shows the reference icon the detector matched. Compare it against the actual icon in the bounding box. If they look different, the match is wrong.
3. **Correct** → **Enter**. **Wrong** → type the correct name, pick from autocomplete (instant accept, no Enter needed). Not sure what the item is? Right-click and pick **Open on STO Wiki** or **Open on vger** to look it up in your browser.
4. **Bbox in wrong position** → **Del** to remove, **Alt+drag** to redraw.
5. Move to the next item.

> **Tip:** Auto ≥ 0.75 already handles the easy cases. In practice, you usually only need to review red items (< 40%) and the occasional yellow-confidence item.

### Correcting item names

The Item field has **autocomplete** — start typing the item name and a dropdown shows matches from the STO item database. Select with arrow keys or mouse.

The name has to be one the list actually holds. If it isn't, WARP CORE shows **Invalid item name** and keeps the field open instead of saving. Typing the name exactly as it appears in the list works just as well as picking it — the check is on the finished text, not on how you entered it.

The reason is that a confirmed name is treated as fact everywhere afterwards: it trains the recognition model, it is shared with the community, and it is written into the build file for SETS. A name that exists only in your typing can do none of those things, so it would quietly become bad training data rather than a useful correction. A misspelling costs more than a blank — a slot left unnamed is simply unknown, while a wrong name teaches the program something false about that picture.

The list is per slot, so an item that is real but belongs elsewhere is refused too. That usually means the slot is wrong rather than the name — check the box is over what you think it is.

If the item genuinely isn't in the list, leave the field blank and confirm. That records the picture as unknown, which is honest and still useful; the item database is refreshed from the wiki, so the name may appear later.

> **Tip:** You don't have to correct every item. Focus on red (< 40%) and yellow items. Green items (≥ 75%) are usually correct — Auto-accept handles these automatically if enabled.

### Adding a missing bounding box

If WARP missed a slot entirely (no box drawn over an item):

1. Hold **Alt** and drag directly on the canvas — or click **Add BBox** / press **Alt+A** to lock draw mode on.
2. The cursor changes to a gold crosshair.
3. Drag over the item icon to draw a box.
4. The box is recognised immediately. Correct the name if needed, then Accept.

The slot of the new box is suggested from the rows around it. For an
equipment box it follows the order the game draws the rows in and skips any
the recognised ship does not have — no Secondary Deflector on a ship without
one — and it only looks at equipment rows above, never at a Bridge Officer
seat or trait level with the box in the next panel. If the ship was not
recognised, every row stays possible, so check the suggestion.

The crosshair follows the Alt key itself, not the moment you pressed it: if you
switch to another window while holding Alt and let it go there, the canvas
notices on its own and the cursor is back to normal when you return. Switching
away in the middle of a drag abandons that box — the drag has no end to it once
another window has the mouse — so hold Alt and drag again. WARP CORE says so in
its log rather than letting the box quietly vanish.

### Annotating empty and inactive Bridge Officer slots

Bridge officer seats sometimes contain slots that are visually empty (nothing assigned yet) or inactive (locked/unavailable at this rank).

**Both are detected automatically**, and the rule WARP follows is simple enough to predict: it asks how much is *drawn* in the cell, not how bright or how blue it is. A slot with nothing in it is flat — plain dark, or the navy panel showing through. A locked slot always has something painted on it, and the game paints it several ways: the navy square with an X, the word **LOCK**, a padlock, or a level requirement such as *lvl 65*. A slot with a real ability has a picture, which varies far more than any of those.

So all of these end up as *inactive* without any manual work, and a genuinely empty seat is told apart from a locked one rather than lumped in with it. They appear in the review list as greyed-out entries.

Where it still gets it wrong is worth knowing, because you can see it coming: if a box is drawn slightly off and catches part of the bright slot next door, the cell contains a picture as far as WARP is concerned, and it will treat it as occupied. Redrawing the box over just the one slot fixes it.

**Empty slots** and any slot that was not classified correctly can still be annotated manually:

1. Draw a bounding box over the empty or inactive slot icon as you would for a normal ability.
2. In the **Item** field, type `__empty__` (for an unoccupied slot) or `__inactive__` (for a locked/unavailable slot).
3. Press **Enter** to confirm.

The review list shows these as `[empty slot]` and `[inactive slot]`, each in its own soft colour — lilac for empty, sage for inactive — so the two states can be told apart at a glance rather than both reading as grey. A row you have not reviewed yet uses a paler shade of the same colour. The canvas tooltip names and colours them the same way. They write nothing to your SETS build but are uploaded to the community dataset so the model learns to recognise these slot states.

> **Why bother?** WARP uses the position of all detected icons — including empty and inactive ones — to determine which ability belongs in which seat slot. Annotating gaps makes the positioning more accurate, especially for Commander seats (4 slots) where only 1–2 abilities are present.

### Changing a Bridge Officer group type

WARP groups Bridge Officer abilities by seat — each seat gets its own
heading in the review list (e.g. *Boff Tactical*, *Boff Science #2*,
*Boff Engineering+Command*). Sometimes WARP guesses the wrong profession
for a seat, especially Universal seats. Instead of correcting every
ability one by one, you can change the entire group at once:

1. **Right-click** the group heading in the review list (e.g. *Boff Science #2*).
2. A **Change Group Type** submenu appears with every valid combination:
   - Base types: *Boff Tactical*, *Boff Engineering*, *Boff Science*
   - Base + specialization: *Boff Tactical+Command*, *Boff Engineering+Pilot*, *Boff Science+Temporal*, and so on
3. Pick the correct type.
4. All abilities in the group are **rematched** against the new profession's
   ability list. The group keeps its position in the tree (matching the
   physical seat position on screen).

If you rename a group to a type that already exists (e.g. changing a
Universal to Tactical when a Tactical seat is already present), the
renamed group gets a number suffix (*Boff Tactical #2*) so the two seats
stay separate — abilities from different seats are never merged together.

Groups of the same type are numbered by their position on the screenshot
(top to bottom). If one group is removed or reclassified and only one of
that type remains, the leftover number is dropped automatically — *Boff
Science #1* becomes just *Boff Science*.

> **Tip:** This is most useful for Universal seats, where WARP has to guess
> the profession from the abilities it recognises. If the guess was wrong,
> a single right-click fixes the whole seat.

### Equipment rows marked (guess) or Unknown

WARP names each row of the equipment panel from its label. When the labels
are missing — a screenshot cropped to the icons, say — it works the row out
from the panel's shape and from what is in it. Most rows come out certain.
When they do not, WARP does not quietly pick one:

- **"Devices (guess)"** — the items fit that row best, but not certainly.
- **"Unknown"** (and *Unknown #2*, …) — nothing fits.

On the canvas, the cells of these rows are outlined in faint blue, so you
can see which part of the panel WARP was unsure about.

Their items **cannot be accepted** yet — not with Enter, not by auto-accept,
not from the picker. An accepted item is stored, and shared, together with
its slot, and a guessed slot is only a guess. Settle the row first:

1. **Right-click** the group heading.
2. For a guess, pick **Confirm type: <slot>** if it is right, or open
   **Change Group Type** and choose the right row. For Unknown, pick from
   **Choose Group Type**. The menu lists only rows this panel does not
   already have.
3. When the type changes, the items are **recognised again** against that
   row's items. The heading turns into the plain slot name, and the items can
   be reviewed and accepted as usual.

**Mark Done** stays greyed out while any such group is open; its tooltip
names them. The same happens in Fast Correction Mode, and the SETS export
from WARP leaves these items out until they are settled (the export message
says how many).

If a whole row is not equipment at all, remove its boxes as described below.

### Removing a wrong bounding box

If a box covers the wrong area or a non-slot area:

1. Click the box on the canvas (or the item in the review list) to select it.
2. Press **Del** or **Backspace**, or click **Remove**.

<!-- screenshot: WARP CORE canvas with a red item selected and the Item field showing the correct name typed -->

---

## 6. Confirming items and accepting results

### Manual accept

With an item selected:
- Press **Enter**, or
- Click **Accept** in the right panel or bottom panel.

A confirmed item turns green in the review list and on the canvas.

Each confirmation also feeds the recognition pipeline **immediately**, before the crop has been uploaded to the community dataset. The next Auto-Detect run — even on a different screenshot in the same session — already benefits from the correction: a misrecognised icon that has just been fixed will match correctly the second time it appears. The Detection logs tag each match with its origin (**[USER]** for the just-confirmed correction, **[COMMUNITY]** for the shared model, **[WARP CORE]** for the local training set, **[SESSION]** for matches accumulated during the current run), so it is easy to see which sources carried a given result.

### Auto-accept

Enable the **Auto ≥** checkbox to automatically accept items above the confidence threshold without pressing Enter for each one. The threshold spinner sets the cutoff (default 0.75 = 75%).

Auto-accept applies:
- When a screenshot is loaded (immediately marks high-confidence items)
- After drawing a new bounding box
- After running Auto-Detect

The checkbox state and threshold value are saved across sessions (per user).

**Three things auto-accept always leaves for you**, however high the confidence:

- An **empty or inactive slot** whose name came from a previous confirmation of yours. Accepting those automatically would let one mistake copy itself: the accepted answer becomes an example, the example matches the next empty slot, and so on.
- A slot the program named after an **item**, when the picture in it looks like an empty or locked slot. This is the same trap the other way round, and it is the more damaging one — it teaches the program that "nothing" *is* that item, and from then on it offers that item for every empty slot it meets. One real item's name had been learned this way from twenty pictures of blank slots before it was found.
- A name the **slot's list does not hold**. Confidence answers "which picture is this most like"; it says nothing about whether the answer is a name anything else can use. The reference pictures come from the wiki, and the wiki sometimes files one item's artwork under a longer name than the item has — so the program can be entirely right about the picture and still offer a name the item database has never heard of. Left to you, exactly as if you had typed it.

All three show up as rows waiting for you. If you agree with the name, accept it by hand and it sticks.

### Selecting from the autocomplete dropdown

Choosing an item from the autocomplete dropdown confirms it immediately — no Enter needed. This is the fastest way to correct a wrong item: type a few letters, pick from the list, done.

### Duplicate warning

If you confirm an item into a slot that already has a confirmed item at the same position (>70% overlap), WARP CORE shows a warning. This prevents accidentally confirming the same physical slot twice.

### One row per slot

Some slots can only hold one thing, and the review list keeps them to a single row no matter how often you re-run Auto-Detect:

| Screenshot | Slots kept to one row |
|---|---|
| Any | Ship name, ship class, ship tier |
| Space equipment | Deflector, secondary deflector, engines, warp core, shield, experimental weapon |
| Ground equipment | Body armour, EV suit, personal shield, kit |

What you already confirmed wins. A fresh detection of the same slot updates that row instead of adding a second one, and it keeps the box exactly where you put it. If the newly read value disagrees with the one you saved, the row does not change quietly — it comes back for you to check, the same way a community conflict does.

The same applies to positions: a freshly detected box that lands on top of a box you already confirmed is dropped, so equipment, trait and Bridge Officer boxes never end up stacked on each other.

### Community conflicts

The community model occasionally disagrees with an item you have
already confirmed locally — usually because a hard-to-tell pair of
icons looks almost identical to the embedder, or because the community
vote count for that crop tilts the other way.

When this happens, the affected slot is **not** silently overwritten.
It appears in the review panel as:

```
⚠ Tactical Consoles  ->  [CONFLICT] disk: Covert Warhead Module | community: Crystalline Absorption Matrix  [100%]
```

with an **orange** bounding box on the canvas and an orange row label.
Auto-accept skips conflicted rows even at 100 % confidence, so the
program never decides this one on its own.

**What to do:**

1. Open the screenshot in WARP CORE and look at the icon.
2. If the community proposal is correct, pick that name and **Accept**
   — the slot turns green and the community gets one extra vote in
   that direction.
3. If your previous confirmation was correct, leave it as is and
   **Accept** — the slot turns green and WARP CORE remembers that you
   already rejected this specific community proposal for this bbox.

After step 3, the next Auto-Detect will silently keep your name and
*not* flag the conflict again, as long as the community keeps
proposing the same (rejected) name. If the community later changes
its mind to a *different* name, a fresh conflict appears so you can
re-verify against the new proposal.

---

## 6.5. Fast Correction Mode

### What it is for

Fast Correction Mode is a temporary workspace inside WARP CORE that
exists to **bridge the gap between "recognition almost right" and
"a clean SETS JSON in your hand"**.

The community model improves over time as users confirm crops, but
right now is right now: when a build needs to be exported today and
two or three slots came out wrong, a full WARP CORE training pass on
every screenshot is a heavy way to get there. Fast Correction Mode
makes the lightweight path explicit. The whole batch is staged into
a temporary, content-hashed folder, opened in WARP CORE as if it
were an ordinary import, and once every screenshot is marked Done
the corrected results are pushed back to WARP — ready to export to
SETS — in a single click.

Most importantly, the corrections made in Fast Correction Mode
**do not overwrite the permanent training data** for the original
screenshots. The session is ephemeral: a separate annotations file
under `~/.cache/warp/fast_correction/<hash>/` holds the corrections
just long enough to compute the corrected JSON and feed the
community sync queue, and is cleaned up by the launcher after a
couple of weeks. Standing training data on disk for those same
screenshots is left exactly as it was.

### When to use it

Use Fast Correction Mode when:

- A WARP run is mostly right, but a handful of items need fixing
  before the build can be exported.
- The build is a one-off and the correct labels are not material
  enough to belong in the long-term training set.
- The original screenshots are already used elsewhere in the trainer
  with confirmed labels, and you do not want the current quick edits
  to compete with the permanent ones.

Use the normal **Open in WARP CORE** path (a single right-click on a
Results row) instead when:

- Only one screenshot needs corrections.
- The corrections are good general training data and should
  permanently improve future recognition for that screenshot.

### How to enter it

After running recognition in the WARP tab, right-click any row in
the Results tree and pick **Open in WARP Fast Correction Mode**.
The launcher:

1. Snapshots the entire batch (every source screenshot in the run)
   into a temporary staging folder.
2. Switches to the WARP CORE tab.
3. Renames the tab from *WARP CORE — Trainer* to
   *WARP CORE — Fast Correction* and applies an accent colour to
   the toolbar so it is clearly distinguishable from a normal
   training session.
4. Pre-populates the corrections panel with whatever WARP already
   recognised, so only the wrong rows need attention.

![WARP CORE in Fast Correction Mode, with the batch from WARP](images/guide/space-equipment-fast.png)

The orange band under the toolbar says which mode you are in and holds
**Exit Fast Correction**; the tab is renamed *WARP CORE — Fast Correction*.
Every row WARP recognised arrives with the status *Match*, waiting for you
to confirm or correct it.

If a Fast Correction session is already open and a new batch is
sent over, a confirmation dialog asks whether to replace the
running batch — accepting starts the new batch fresh, declining
keeps the existing one.

### Correction loop

The day-to-day workflow inside Fast Correction Mode mirrors the
normal WARP CORE workflow described in
[section 5](#5-reviewing-and-correcting-recognition) — same
keyboard shortcuts, same Add BBox / Accept / Mark Done buttons,
same colour conventions, same canvas cards with reference icons
(including **Pin tooltip on selection**), and same right-click links
to STO Wiki / vger:

1. Click a screenshot in the left list. Its bboxes load on the
   canvas.
2. Walk down the pending (red) rows in the Review tree, accept the
   correct ones, retype the wrong ones, draw missing slots with
   **Alt + drag**.
3. When the screenshot is fully reviewed, press **Alt + D** (or
   click **✓ Mark Done**) to lock it.
4. Move to the next screenshot in the list and repeat.

The file list shows the **original screenshot names** throughout —
the staging hash is never surfaced in the UI, dialogs or status
messages, so it is easy to map what is on screen back to the source
files on disk.

### Sending the corrections back to WARP

Once every screenshot is marked Done (or as soon as you are
satisfied with what is corrected), click **↗ Send to WARP** in the
toolbar. The launcher:

1. Re-runs the SETS pipeline on the corrected batch, taking the
   user-confirmed items as ground truth.
2. Selects the strongest ship-name candidate across all screenshots
   the same way an ordinary WARP run does.
3. Installs the corrected result into the WARP tab as if recognition
   had just finished there.
4. Switches focus back to the WARP tab and exits Fast Correction
   Mode automatically. The trainer tab title is restored, the accent
   theming is removed, and the trainer view is rewound to whatever
   folder, selection and filter were active before the Fast
   Correction session was entered — so the standing training work is
   right where you left it instead of being replaced by the
   ephemeral batch.

From there, click **Export to SETS JSON…** as usual — the file you
get reflects the corrections.

### What gets saved, what does not

| Destination | Behaviour in Fast Correction Mode |
|---|---|
| The WARP Results view | Updated when you click **Send to WARP** (and only then). |
| The exported SETS JSON | Reflects the corrections from this session. |
| `annotations.json` for the staged batch (in `~/.cache/warp/fast_correction/<hash>/`) | Updated as you accept corrections, just like a normal session. |
| `annotations.json` for the **original** screenshots (in `~/.local/share/warp/training_data/`) | **Untouched.** Fast Correction never writes to the long-term training set under the original filename. |
| Community upload queue | Confirmed crops are still added to the upload queue, so the community model still benefits from the corrections. |
| Layout / anchors database | Each **Mark Done** still saves the confirmed layout for that screen type so future auto-detect on similar layouts improves. |

### Cleanup

Staging folders are kept for 14 days so a session can be reopened
in the same launcher window if needed. The launcher sweeps anything
older than that on startup, so abandoned sessions do not accumulate
on disk.

---

## 7. Detection logs / System logs tabs

Two kinds of log show what is happening under the hood: each tool's own
**Detection Logs** tab, and the launcher's **System logs** tab.

### Detection logs

Inside WARP and inside WARP CORE, each showing only that tool's runs. A live
tail of the current recognition run — OCR results, classifier picks,
layout-detector strategy choices, per-slot match scores. The view auto-scrolls
to the newest line (vertical), but **horizontal scroll position is preserved**
so a long line doesn't bounce the view sideways every time it appears.

A fresh **Open Screenshot / Open Folder** wipes the live view automatically
(but not the underlying log file) so each run starts on a clean slate. The
`Source:` combo at the top switches between the current session and the
previous session loaded from `warp_detection.log.bak`. **Open folder** opens
the log directory in the system file manager.

### System logs

Background activity: asset sync (cargo / ship DB downloads), model updates,
knowledge cache, desktop entry installation, sync coordinator. Kept on a
separate channel so detection noise stays focused.

Both views share the same controls — `Auto-scroll`, `Clear view`, `Reload`,
and `Open folder`. On-disk log files (rotated):

| File | Channel | Path |
|------|---------|------|
| `warp_detection.log` | Detection (WARP) | `~/.config/warp/` |
| `warp_detection_core.log` | Detection (WARP CORE) | `~/.config/warp/` |
| `warp_system.log` | System | `~/.config/warp/` |

---

## 8. Community model — how it works

### Architecture

WARP uses a central **EfficientNet-B0** icon classifier trained on crops contributed by all users.
There is no local training — the model is trained once per hour by the community pipeline and
automatically downloaded to your installation.

### Your contribution

Everything in this section happens in **WARP CORE only**. Running a recognition in WARP
uploads nothing.

Every time you confirm an item annotation in WARP CORE, the icon crop is queued for upload to
the community dataset. The upload happens automatically in the background: in the launcher
(`sto-warp`) as the first step of the refresh it runs **at start and then every 60 minutes**,
or at once when you click **Refresh**; in WARP CORE started on its own (`sto-warp warp-core`)
20 seconds after it opens and then **every 5 minutes**. No account or token is needed —
uploads go through the WARP backend.

**What is sent:**

| What | When | Contains |
|---|---|---|
| Icon crop | You confirm an item | Small PNG (~64×64 px) plus the item name and slot |
| Ship class / tier strip | You confirm the ship class or tier | A narrow strip of the screenshot with that text on it |
| Whole screenshot | A screenshot gets a screen type — whether you picked it or the program did | The full image, exactly as you captured it |

The last row is the one to be aware of: **classifying a screenshot in WARP CORE sends the whole
picture**, because that is what the screen-type model has to learn from. Whatever is visible on
it goes with it — your ship name, your captain name, chat, anything else on screen at capture
time.

Screenshots marked **Unknown** are never sent. Marking one *Discard* does **not** hold it back —
*Discard* is a training label like any other, so those images are uploaded too.

**Keeping a screenshot out of the upload:**

| Situation | What to do |
|---|---|
| Before opening it in WARP CORE | Keep it out of the folder. Nothing is copied or sent for a file the trainer never sees |
| Already opened, not uploaded yet | Untick its checkbox in the file list — that deletes the training copy from the computer. Uploads run at the next refresh (see above), so this only helps if done before it |
| Already uploaded | It cannot be recalled from the program — open an issue on the project's GitHub page |

Changing a screenshot's type does not undo an earlier copy: the picture was already filed under
whatever type it had before.

### Model update

A new model is trained every 6 hours on GitHub Actions using all community crops. Your installation
checks for updates **every 15 minutes** (rate-limit cache; uses `requests` with 5 s connect /
60 s read timeouts to survive Render free-tier cold-starts) and downloads the new
`icon_classifier.pt` automatically if a newer version is available.

| File | Source | Update interval |
|------|--------|----------------|
| `warp/models/icon_classifier.pt` (EfficientNet-B0 softmax) | `sets-sto/warp-knowledge` (HF) | 15 min check |
| `warp/models/icon_embedder.pt` (ArcFace embedder) | `sets-sto/warp-knowledge` (HF) | 15 min check |
| `warp/models/screen_classifier.pt` (MobileNetV3-Small) | `sets-sto/warp-knowledge` (HF) | 15 min check |
| `warp/models/community_anchors.json` (learned layouts) | `sets-sto/warp-knowledge` (HF) | 15 min check |
| `warp/models/ship_type_corrections.json` (OCR correction map) | `sets-sto/warp-knowledge` (HF) | 15 min check |

---

## 9. Community sync details

### "N not yet shared" in the status bar

A small amber note may appear in the bottom-right corner, just left of
**🔄 Refresh** in the launcher, or at the bottom right of WARP CORE when it is
opened on its own:

```
│  12 not yet shared  │  [ Refresh ]  │
```

It counts confirmations made on this machine that the community dataset has
not accepted yet. It is hidden whenever that number is zero.

Seeing it briefly is normal. Uploads go out in the background every few
minutes rather than the instant you press Enter, so a fresh batch of
confirmations shows here and then clears on its own.

The number is recounted when a sync cycle *finishes*, not while one runs —
the upload is the last thing a cycle does, so any reading taken earlier would
still be the old one. That is the only moment it is recomputed, which is why
it can lag a confirmation you have just made: confirming only ever pushes the
number up, and a reading that is briefly too low costs you nothing.

What matters is whether it falls across completed cycles. If the same number
survives several of them, the uploads are being refused rather than queued —
the **System logs** tab records the reason each time, and it is usually a
screenshot the server considers too large or a screen type it does not
accept. Nothing is lost while the number stands: anything not accepted is
retried on the next sync, which is why it is worth reporting rather than
ignoring.

Until 2026-09-11 that recount was wired only in the standalone WARP CORE
window. Inside the launcher the counter was worked out once, as the window
was built, and then never again — so it could sit at the same value for days
while uploads went out every hour, which read as a refusal and was not one.
If you are looking at an older build, that is the first thing to rule out.

The count compares this machine against its own record of what it sent, so it
cannot tell you whether something it believes it sent actually arrived.

### What is sent to HuggingFace

- The icon crop image (small PNG, ~64×64 px) — just the item icon, cropped from your screenshot
- The item name and slot type you confirmed
- An anonymous installation ID (random UUID, generated at first launch, stored locally)
- A list of item names SETS could not take on export, and the slots they were in — names only, no pictures and no build files. Sent at most once a day, and only after an export produced at least one. It exists to count how many separate installations meet the same missing item, which is the argument for getting it added upstream; see [When SETS cannot take an item that was recognised correctly](#when-sets-cannot-take-an-item-that-was-recognised-correctly).

No username, account information, full screenshots, or ship names are ever transmitted.

### Privacy note

Ship names (e.g. *U.S.S. Enterprise*) are used internally by WARP to locate
the ship type text on screen. The name itself is **never saved** as a crop,
**never uploaded**, and **not shown** in the review tree — it is discarded
after positioning. Ship names are treated as personal data.

---

## 10. Keyboard shortcuts

### WARP CORE

| Shortcut | Action |
|----------|--------|
| **Enter** | Accept current item — or, on an item you have already confirmed and not changed, move to the next slot (same as Down) |
| **Up** / **Down** | Previous / next slot in the review list, from anywhere in the window |
| **Del** / **Backspace** | Remove selected bounding box |
| **Alt + A** | Toggle Add BBox draw mode |
| **Alt + D** | Toggle Mark Done / Back to Edit |
| **Alt + R** | Remove selected bounding box |
| **Alt + Up** | Previous screenshot |
| **Alt + Down** | Next screenshot |
| **Alt + LMB drag** | Draw new bounding box directly |
| **Ctrl + Wheel** | Zoom canvas in/out (1× – 6×, anchored to cursor) |
| **Double-click a file** | Change that screenshot's screen type |
| **Right-click a file** | Copy its file name or full path |

### Bounding box colours (canonical)

| Colour | Meaning |
|--------|---------|
| Red | Pending — awaiting your review |
| Green | User-confirmed (Enter / autocomplete pick / Accept) |
| Light blue | Auto-confirmed by program (conf ≥ Auto threshold). Persists across restarts. |
| Yellow, dashed | The selected item — whatever its state, so you can find it on the picture |
| Orange | Community conflict — community model disagrees with your earlier confirmation. Re-verify and Accept. |
| Cyan | Text slot (Ship Type / Tier) — OCR, no icon matching |
| Grey (empty name) | Detected bbox without a usable match — type the name and Accept |
| Gold crosshair | Currently being drawn (Alt + LMB drag in progress) |

See section 4 for the full colour legend with diagram.

---

## 11. Tips and troubleshooting

### WARP didn't detect my ship

- Make sure at least one **Space Equipment** screenshot is included (ship name and type are read from the equipment screen).
- The ship name must be visible at the top of the screen in the screenshot.
- If OCR fails, WARP falls back to a keyword-based match using the slots it finds. Check the log for the detected ship name.

### Wrong ship was recognised

The ship banner above the Results tree shows what WARP picked up from OCR. If
it's wrong, the underlying OCR tokens are in the Detection logs tab — useful
when the name is a near-miss (e.g. *"Legondary Bortasqu'"* instead of
*"Legendary Bortasqu'"*). Open the screenshot in WARP CORE and confirm a
**Ship Type** or **Ship Tier** bbox manually; on the next recognition run
the confirmed text wins.

A ship class with noisy OCR (extra symbols, dropped letters, suffix garbage)
no longer has to match the class list character-for-character. The matcher
compares the significant words from the OCR text against every known class
name and picks the one with the strongest word overlap, so a partial read
like *"Flet Tempral Sci Vssel"* still resolves to *"Fleet Temporal Science
Vessel"*. If the result is still wrong, the Ship Type field in the Annotate
panel offers a searchable dropdown over the full roster (see section 4).

### Bridge Officer slots recognised as wrong abilities

Inactive BOFF slots (the navy-blue "X" icon in-game, indicating a
locked or unavailable ability at that rank) are detected automatically —
WARP recognises the dark-blue pattern and marks those slots as *inactive*.
They appear in the review list as greyed-out entries and require no
manual correction.

Universal seats with mostly inactive slots (e.g. an Ensign seat where
only one ability is filled) are now classified correctly. WARP ignores
empty and inactive slots when voting on the seat's profession, so a
single Tactical ability is enough to identify the seat as Tactical — it
is no longer outvoted by three inactive slots.

If you still see a real ability name on a slot that should be inactive,
draw a bbox over it and type `__inactive__` to correct it (see
[Annotating empty and inactive Bridge Officer slots](#annotating-empty-and-inactive-bridge-officer-slots)
in section 5). Your correction is uploaded to the community dataset and
helps the model improve.

### Recognition accuracy is low on first use

On a fresh install, WARP uses the community model. If you have unusual items, high-resolution screenshots, or a non-standard UI scale, accuracy may be lower initially. Run a few imports and confirm the results in WARP CORE — your confirmed crops are uploaded to the community dataset, and the model improves as more users contribute.

### "???" items after recognition

Items shown as "???" have a confidence below the minimum threshold (40%). They were not matched to any known item. To fix:
1. Switch to the **WARP CORE — Trainer** tab.
2. Find the ??? item in the review list (shown in red).
3. Type the correct item name in the Item field.
4. Accept.
5. Repeat for all ??? items — confirmed crops will be uploaded automatically and help improve future recognition.

### "Invalid item name" when confirming

The name typed into the Item field is not one the list holds for that slot, so
nothing was saved. Three things cause it, in rough order of how often:

| What happened | What to do |
|---|---|
| A typo, or a word missing from a long name | Retype using the dropdown rather than from memory — picking from it always passes |
| The name is real but belongs to another slot | The box is probably over the wrong thing; check what it covers before renaming |
| The item is genuinely not in the database | Leave the field blank and confirm — the slot is recorded as unknown, which is honest and still trains position |

The check is deliberate: a confirmed name is used as fact afterwards, so a
name that exists only in your typing would become bad training data rather
than a correction. See [Correcting item names](#correcting-item-names).

### Recognition is slow

Loading what recognition needs happens once per start, in the background,
while the progress line shows **Preparing recognition** (see
[Preparing recognition at start](#preparing-recognition-at-start)). If your
first run takes much longer than later ones, the preparation had probably
not finished yet. On the very first start after installing, the setup
window downloads the models and pictures first, so everything takes longer
that once.

On CPU-only hardware, the ML inference step adds 2–5 seconds per screenshot. This is normal.

### Auto-Detect Slots is greyed out

The button is greyed out on purpose whenever a run could not start
properly. Hovering over it usually says why.

| What you see | Why | What to do |
|---|---|---|
| A **Preparing recognition** bar in the progress line | Recognition is still loading at start | Wait for the bar to finish; the button comes back by itself |
| A **Classifying** or **Detecting screen types** bar | Screen types are being worked out; recognition needs them | Wait for the bar to finish |
| A recognition bar with **Cancel** | A recognition is already running | Wait, or press **Cancel** |
| WARP: nothing has been opened yet | There is nothing to recognise | **Open Screenshot…** or **Open Folder…** |
| WARP CORE: the screenshot is marked Done | Done screenshots are locked against changes | Press **↩ Back to Edit** first |

### "Duplicate bbox" warning

This appears when two confirmed items overlap by more than 70% in the same screenshot. Usually this means you accidentally drew a bbox over an area that already has a confirmed item. Remove the duplicate using **Del** and re-confirm if needed.

Since 1.0.18: near-overlapping boxes (a tiny 1–2 pixel shift between recognition runs) are now detected as the same position and merged automatically, so this warning is much less common than before.

### Training completes but accuracy doesn't improve

- Make sure you have confirmed items from multiple different screenshots, not just one.
- If you only have a handful of unique items, accuracy metrics may fluctuate — this is normal with small datasets.
- More data always helps. Confirm items from 5–10 screenshots before training for the best results.


