# Changelog

All notable changes to **sto-warp** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Entries describe the user-visible changes in each release. Implementation
details live in the git history.

## [1.0.45] — 2026-12-10

### Added

- **A screenshot guide with pictures.** A new guide shows, screen by screen,
  what a screenshot has to contain for WARP to read it, with an example of
  each and the result WARP produced from it. The user guide gained a
  step-by-step walkthrough with pictures of WARP, WARP CORE and Fast
  Correction Mode, and now matches the program where it had drifted (where
  the export button is, when uploads run, the colour of auto-confirmed
  boxes).

### Fixed

- **No phantom console row when a row label is read badly.** On some space
  screenshots WARP added an extra console row that does not exist in the game,
  showed the real Engineering consoles as an "Unknown" group, and put empty
  slots under it. The rows now match the ship.
- **Empty bridge officer slots read the same in WARP as in WARP CORE.** The
  results list showed an internal placeholder name for them; it now says
  `[inactive slot]` (or `[empty slot]`), in the same colour WARP CORE uses.

## [1.0.44] — 2026-12-06

### Fixed

- **Ground bridge officers no longer end up in the ship's seats.** When an
  away-team screenshot was in the same folder as a space build, its abilities
  were either missing from the exported file or written into free space seats.
  Space and ground bridge officers are now written to their own sections of
  the build.
- **Science Destroyers keep all four abilities in their Tactical seat.** The
  fourth ability was missing from the exported file and the one after it moved
  into its slot. The seat now has the four slots it has in the game and in
  SETS.
- **A bridge officer ability with no room in its seat is named in the export
  summary** instead of disappearing or replacing another ability.
- **The SETS schema report asks for the right log.** It asked for the system
  log, which does not contain the export details; it now asks for the
  detection log.

### Changed

- A ground ability placed lower than the STO Wiki says it unlocks — most often
  Photon Grenade — is now explained as an out-of-date wiki entry instead of
  being offered as a WARP bug report. Until the wiki is corrected, the level
  written for such an ability can be one lower than its icon shows (II instead
  of III).

## [1.0.43] — 2026-11-23

### Fixed

- **Starship traits are no longer mixed up with reputation traits.** On some
  screenshots the Space Reputation row was read as the Starship Traits
  section. The build then received reputation traits in place of starship
  traits, the real starship traits were not read at all, and the extra
  traits made a T6 ship appear as T6-X with slots it does not have.
- **Only one progress bar shows at a time.** When recognition was being
  prepared during an Auto-Detect run, a second bar briefly appeared beside
  the first and both shrank to half width. The Auto-Detect bar now keeps the
  full line, and the preparation bar shows once it finishes.

## [1.0.42] — 2026-09-29

### Changed

- **Recognition is much faster.** Each slot is compared against all the
  confirmed pictures at once instead of one picture at a time, so a
  screenshot is recognised in a fraction of the time it used to take. The
  results are the same as before.
- **Recognition is prepared in the background at start.** Everything
  recognition needs is loaded as soon as the program opens, alongside the
  sync, so the first Auto-Detect no longer has to load it first. A
  "Preparing recognition" progress bar shows how far it has got, and
  **Auto-Detect Slots** and **Rerun Recognition** are greyed out until it
  finishes. Before, a click at that moment seemed to do nothing for
  several seconds.
- **Clearer status lines in the launcher.** The line inside each tab now
  shows only progress: a full-width bar with its description inside. All
  messages, from the sync and from both tools, appear on the launcher's
  line below, together with the "not yet shared" count.

### Fixed

- **The Refresh button stays visible.** It disappeared behind the first
  status message and stayed hidden almost all the time.
- **Some item pictures are no longer downloaded at every sync.** The
  Temporal Operative kit module icons were published in two versions and
  were swapped back and forth on every sync; the version seen in-game is
  now kept.

## [1.0.41] — 2026-09-29

### Added

- **Equipment panels are found even without their row labels.** A
  screenshot cropped past the label column, or one where the labels could
  not be read, used to get no equipment boxes at all; the panel is now
  found from the icons themselves.
- **Rows are named by what they hold.** When a row's label cannot be read,
  the items in it decide which slot it is. If that is still uncertain, the
  row is shown as a guess or as Unknown, and WARP CORE asks for its type
  to be confirmed from the right-click menu before its items can be
  accepted. Such items are left out of the SETS export, which says how
  many were left out.
- **Rows that could not be named are listed under the review list,** with
  their position in the panel, instead of being silently skipped. Boxes
  drawn over them are kept and the notice disappears.

### Changed

- **Ready for icon models that train in half the time.** The community
  icon models are moving to smaller pictures, which lets each training run
  finish properly instead of being cut short, with the same accuracy. This
  version reads the picture size each model was trained on and downloads
  the new models from their own folder. Older versions keep the current
  models, which still work but no longer receive updates.

### Fixed

- **Equipment rows are counted and placed correctly on more screenshots.**
  A panel cropped at its left edge could gain a weapon slot that is not
  there, and rows could shift when some labels were not read.
- **A model update can no longer leave the icon matcher half-updated.**
  If one of its files failed to download while the others arrived, icons
  were matched against the wrong pictures without any warning. Its files
  are now installed together or not at all, and the next check tries
  again.
- **Fewer "one picture confirmed under different names" warnings for ship
  tiers.** A tier box that covers the whole ship class line is no longer
  saved as a picture of a tier; older ones are removed on start, and the
  log names each affected screenshot so the tier badge can be boxed
  instead. The tier itself stays in the build.
- **Bridge officer abilities are boxed on their icons again.** On some
  screenshots a seat's row of ability boxes was pushed down onto the
  officer's name and read as nonsense.

## [1.0.39] — 2026-09-26

### Added

- **Pick from similar icons.** Right-clicking a slot in WARP CORE offers
  **Pick from similar icons…**: a window shows the crop beside the items
  that slot can hold, most similar first, at the crop's own size. A search
  box and **Show all** list the whole group when none of the closest is
  right. The window opens full-screen and remembers its size and position,
  and picking an item confirms it — no trip to vger needed.
- **WARP CORE shows the skill tree it reads.** On a Space or Ground skill
  screenshot every skill gets a box, green if trained and red if not, with
  the totals above the review list. The display is for checking only:
  skills are read by a fixed rule, not a model, so there is nothing to
  correct.
- **Skill screens are marked Done once their type is confirmed.** The type
  is the only thing on them left to review. A type that was only guessed
  still waits, because that confirmation is what teaches the program to
  recognise skill screens.
- **The guide explains what the Conf percentage means**: how closely the
  icon matches WARP's reference pictures, not the chance that the answer
  is right.

### Fixed

- **Items are read from the boxes that are drawn.** On some space
  screenshots with a hard-to-read Deflector, every slot below it was read a
  few pixels off its box, partly from the next row — a Pahvan beam array in
  an aft slot could come out as a Phaser Turret. Each slot is now read
  exactly where its box is.
- **A community match no longer overrides a different-looking icon.** The
  shared community list recognises icons by a short fingerprint, and two
  different icons can share one, so a blue beam array could be named as an
  orange Phaser Turret at 100%. A match is now used only when the icon also
  looks like the item the community named; when several items share a
  fingerprint, the one the icon resembles is chosen.
- **A broken recognition model can no longer take over.** A model published
  on 26 September treated every icon as almost identical, which would have
  let WARP CORE auto-accept nearly any answer. Downloaded models are now
  checked before use; a broken one is set aside with a note in the log and
  recognition falls back to the previous method.
- **Starship traits show the starship icon.** Traits that share a name with
  a ground trait, such as Sniper and Engineered Soldier, showed the ground
  icon in rows, tooltips and the picker.
- **An empty slot under the yellow NEW banner is read as empty.** The game
  paints that banner over recently changed slots, empty ones included, and
  it was taken for an item. It is now ignored when deciding whether a slot
  is filled; occupied slots are unaffected.
- **Correct "empty" labels are no longer thrown out when learning from the
  shared collection.** The same banner made the check that guards the
  collection reject them, so those corrections were dropped at every start.
- **Each confirmed icon is saved as its own picture.** When two screenshots
  had an item in the same place, one screenshot's icon could be saved and
  shared under the other's name. Saved icons are cut again from their
  screenshots on first start, and the corrected names are shared at the next
  sync. Icons of items with long names, mostly consoles, were also deleted
  at every start; they are kept now, and the missing ones are cut again.
- **Only confirmed answers are shared.** With Auto-accept on, re-matching a
  slot could send the program's own answer to the community as a
  confirmation. Such answers now stay local until confirmed, and moving the
  box of an automatically accepted (yellow) row no longer turns it green or
  sends it.
- **The same icon is no longer re-sent on every sync.** An icon confirmed
  in two places, such as an inactive officer slot under two seats, was sent
  again at each sync under alternating slots. It is now sent once; if two
  copies of one icon carry different names, the log names them so one can
  be corrected.
- **Short tier badges are shared again.** A badge like `T6` is narrower
  than the minimum size for text pictures, so it was never sent.
- **Unreadable screenshot text is reported.** An amber line under WARP
  CORE's review list names the failure, instead of the screenshot quietly
  coming back without equipment.
- **Detecting again no longer shows "Recognition cancelled" for the new
  run.** Starting Auto-Detect during a run reported the old run's
  cancellation as the new one's and stopped the progress bar while the new
  run went on.
- **Detection no longer hangs while a game holds the graphics card.** With
  a GPU build of PyTorch and a game using most of the card's memory, text
  recognition read nothing and detection hung for minutes before returning
  no equipment. WARP does not need the card for recognition and now stays
  off it.
- **The drawing crosshair no longer sticks after Alt is released
  elsewhere.** Releasing Alt while another window had focus (after Alt+Tab,
  for instance) left the WARP CORE canvas in draw mode. The canvas now reads
  which keys are actually held, and the crosshair goes the moment Alt does.

## [1.0.38] — 2026-09-11

### Fixed

- **Corrections made in WARP CORE now reach the community dataset.**
  Opening the trainer on its own, rather than through the launcher,
  sent nothing at all — confirmations piled up locally with no way
  out, and no amount of waiting cleared them.
- **The "not yet shared" counter now falls as work is sent.** In the
  launcher it was worked out once, when the window opened, and never
  again, so it could stand at the same number for days while uploads
  ran normally in the background. That looked exactly like uploads
  being refused, and was not.
- **A screenshot now has exactly one screen type.** Correcting the
  type left the original guess behind as a second copy, so both were
  shared and the community vote became an arbitrary pick between the
  correction and the mistake it replaced. Copies already on disk are
  cleared as each screenshot is corrected.
- **Sharing stops cleanly when the daily server limit is reached, and
  resumes on its own.** The attempt used to repeat against a closed
  door for the rest of the day, and a limit the server had already
  lifted went unnoticed.
- **Screen type detection works again.** A newer community model could
  not be loaded at all, so every screenshot quietly fell back to a
  rougher guess.
- **Ship tier is read more reliably.** A tier printed tight against the
  line below it is now read rather than missed, and a badge that cannot
  be read is no longer reported as Tier 1 with high confidence — it is
  marked for review instead.
- **Equipment rows are named correctly far more often.** A label misread
  by a single character used to drop its whole row of slots; a label
  hidden behind a tooltip or cut off used to shift every row below it by
  one. Rows are also measured to the panel's real width now, instead of
  being sized from a ship that was never identified.
- **Trait sections land on their icons.** A section the detector measured
  correctly but counted short was replaced wholesale by a rough estimate,
  which put whole blocks on the wrong part of the screen and sized them
  wrongly. The measurement is now kept and only the missing slots are
  filled in.
- **Slots are no longer drawn on top of panel headings.** A row that
  overshoots its panel used to place its last slot over the heading of
  the section below.
- **Bare panel is no longer treated as an empty slot.** Where a row
  reaches past the last real slot, the result is flagged for review
  rather than accepted automatically, so it no longer teaches the models
  that panel background is an empty slot.

### Changed

- **Empty and inactive slots are easier to tell apart.** Each has its own
  colour in the review list and its own wording in the tooltip, and a
  slot that has been checked is now distinguishable from one nobody has
  looked at yet.
- **Unmarking a screenshot as done makes it fully reviewable again.** It
  is treated like any other unfinished screenshot and rescanned, keeping
  whatever was already confirmed.
- **Screen type detection declines rather than guesses.** When the names
  for a model's categories are unavailable, no screen type is reported at
  all, instead of reporting a confidently wrong one.
- **Screenshots are analysed noticeably faster.** The image used to be
  read for text several times over per screenshot, and the text reader
  itself was built more than once per session. Both now happen once and
  are shared.

## [1.0.37] — 2026-09-05

### Added
- **Every window title shows the version that is running**, in the same
  form STO-CLARE uses — so a bug report can quote what is on screen
  instead of guessing. A copy started from a source checkout also shows
  how far past the last release it is and whether it has local edits.

## [1.0.36] — 2026-09-05

### Fixed
- **Corrections to a screenshot's type now reach the community dataset.**
  Changing the type of a screenshot in WARP CORE does not change the
  file itself, and the check that decided what to send looked only at
  the file — so the correction stayed on the machine and the community
  kept the type the screenshot was first given. Corrections made before
  this release are sent on the next synchronisation, without any action
  needed.
- **A screenshot the server declines is retried instead of being
  forgotten.** When part of a batch was declined, the whole batch was
  recorded as sent and never looked at again. Declined items are now
  kept for the next attempt, and the reason the server gave is written
  to the system log.

### Added
- **A note in the status bar counts confirmations that have not been
  shared yet.** It appears only when something is waiting, and clears on
  its own once the uploads go through. A number that stays put means the
  uploads are being declined rather than queued, and the System logs tab
  records why.

## [1.0.35] — 2026-09-04

### Fixed
- **Recognition of inactive slots is more accurate.** Slots marked with a
  lock symbol or a level requirement, rather than the blue cross, are now
  recognised as inactive, and an empty bridge officer seat is no longer
  mistaken for a locked one.
- **Auto-accept no longer confirms a name the slot's list does not hold.**
  High confidence means the picture was matched, not that the answer is a
  name anything else can use. Such a result is left in the review list
  instead of being recorded as fact — previously it could be confirmed
  automatically, uploaded, and outvote the correct name.

### Changed
- **The notice about items SETS cannot import says what is actually true.**
  It reported them as missing from the item tables, which is wrong for
  items the tables do carry and the SETS importer simply passes over. It
  now states that recognition was correct and the exported file is
  correct, without implying a fault on either side.

### Added
- **Items SETS drops on import are counted.** Names only — no screenshots
  and no build files — sent at most once a day and only after an export
  produced at least one, so the count is collected across installations
  rather than sitting on one machine.

## [1.0.34] — 2026-09-03

### Fixed
- **The ship tier shown for review is the one the build was actually sized
  from.** The row used to repeat the tier read off the badge, even when a
  correction made earlier or the slots visible on screen had already
  overruled it — so a screenshot whose badge read `T1` under a confirmed
  `T6` offered `T1` as certain, and accepting it put `T1` back into the
  training data. The row now shows the value in use, and its confidence says
  where that value came from: a confirmation counts as certain, a badge
  reading is graded, and a tier worked out from the slots always waits for
  review.
- **Ship names survive a misread letter.** A dropped or swapped character
  used to hand the read to a looser match and could return a different ship
  entirely — a *Lexington* becoming a *Universe*. Recognition now prefers the
  ship whose name really matches and falls back to the class only when
  nothing does, and a guessed class is no longer reported as certain.
- **A tier badge split across two fragments is read again.** On smaller
  screenshots the badge could be cut in the middle — `[T6-` and `X2]` — and
  the tier came out blank.
- **A tier read too low is corrected from the picture.** `[T6-X2]` misread as
  `[T6-X]` left every panel a slot short with nothing to explain why. When
  the screenshot holds more slots than the badge allows, the picture wins.
- **Empty and locked slots are no longer learned as items.** Two faults, one
  in each direction. A blank picture confirmed as "empty" matched every icon
  it was compared against, so recognition had to argue itself out of calling
  every slot empty. And a picture of a blank slot filed under an item's name
  taught it that "nothing" *is* that item — which is why one bridge officer
  ability kept turning up on empty seats. Neither is accepted for learning
  now, and auto-accept leaves both cases for review.
- **Bridge officer abilities are read from the icon, not the slot border.**
- **Right-clicking an item opens the wiki page it was catalogued from.** Most
  items are not filed on the wiki under their plain name — traits and
  abilities carry a note in brackets, and an item without its own page lives
  on the page of its set — so the link used to land on "page does not exist"
  for most traits and abilities.
- **The review list no longer jumps to the top mid-scroll**, and **Mark Done
  reappears correctly after a row is deleted**.

### Added
- **Items nobody has confirmed yet can now be recognised.** The picture
  library on the wiki is larger than the set of items anyone has taught the
  program, and those pictures are now used directly, so an item can be named
  the first time it is seen.
- **Gear the game draws differently in the 23rd century is recognised as the
  same item**, and the review panel says which of the two pictures was
  actually matched.
- **A record of what recognition decided** is kept per screenshot, so a
  change in quality can be seen rather than guessed at.

### Changed
- **Community pictures are stored in subfolders.** The shared collection
  outgrew a single directory. The local copy reorganises itself the first
  time it syncs — nothing is downloaded again — and an older version keeps
  everything it already has.

## [1.0.33] — 2026-08-27

### Fixed
- **An eleventh personal trait now survives the export to SETS.** Only an
  Alien captain has eleven personal trait slots, and SETS shows the eleventh
  only when the build says which species the captain is. A recognised
  eleventh trait used to be written into the file and then hidden in the
  interface, with nothing to say it was there. The export now states the
  species, together with the faction it needs alongside it — the species
  cannot be set without one — so all eleven traits appear. The export check
  also reports a faction or species SETS would not recognise, instead of
  letting the build fail to load.

## [1.0.32] — 2026-08-27

### Fixed
- **A ship class or tier confirmed in WARP CORE is now what recognition
  works from.** Correcting the tier in the review panel used to change
  nothing: the correction stayed in the list, but the next Auto-Detect
  measured the screen with the tier it had read itself, so the same surplus
  slots came back every time. The confirmed value now drives the detection,
  and the log records both what was used and what had been read. Only a
  value confirmed by hand counts — a row the program accepted on its own is
  not treated as an answer.
- **A misread ship tier no longer invents empty slots.** When the tier badge
  came out garbled — `[T6-X]` read as `[TG-X]`, a six mistaken for a G — the
  app could round it up to *T6-X2*, which grants two extra universal
  consoles, devices and starship traits instead of one. The result was a row
  of empty boxes to review that the ship never had, returning after every
  re-run. Tier badges are now matched only against badges of the same
  length, so a mangled digit can no longer promote a ship an upgrade step. A
  genuinely misread *T6-X2* still recovers correctly.
- **Temporal bridge officer seats now arrive correctly in SETS.** On a ship
  with a Temporal specialist seat, the exported build named that seat
  *Temporal Operative* — the spelling the wiki uses — while SETS calls it
  *Temporal*. SETS did not complain: it quietly left the seat showing
  whatever it showed before, so a build that looked fine on export came up
  with the wrong seat type. The seat is now written the way SETS reads it,
  and the export check refuses any seat specialisation SETS would not
  recognise.
- **Items the game has but SETS cannot read are now named as such.** Some
  ground weapon families are listed on the wiki but missing from the item
  database SETS reads. A build containing one used to export as clean and
  then lose the weapon on import, with nothing to explain where it went. The
  export notice now lists which items SETS will drop and says the gap is in
  the wiki's data rather than in the app, and it no longer offers to file a
  bug report for them.
- **Kit modules for the Temporal Operative specialisation show their
  picture again.** *Causal Entanglement*, *Chronoplasty*, *Degeneration* and
  the rest of the family had no picture in the app's reference data, so
  their card and tooltip came up empty even though the item itself was
  recognised. The pictures are now published with the reference data and
  arrive with the normal download.
- **Gear on 23rd-century ships is recognised again.** Some equipment is
  drawn differently in 23rd-century content — a Kelvin or TOS-era ship
  shows a different picture for the same item — and the app only knew the
  modern picture. Those slots came back as the wrong item at low
  confidence: on a test screenshot the impulse engines read as *Advanced
  Fleet Impulse Engines*, and with no slot restriction as *Shield Array*.
  The app now knows both pictures for the same item, and reads that slot
  as *Impulse Engines*. Affects phaser, disruptor and plasma weapons,
  torpedo launchers, deflectors, shields, engines, a warp core and the
  ground kits. The extra pictures arrive with the normal reference-data
  download, so nothing needs to be reinstalled.

## [1.0.31] — 2026-08-22

### Changed
- **Enter now moves you on when an item is already confirmed.** Pressing
  Enter on a green item — from the picture, the item list or the name
  field — steps to the next slot, exactly like the Down arrow. Before, it
  re-saved the same answer and then looked for the next item still
  needing review, so on a screenshot you had finished the selection did
  not move at all. Enter on an item that still needs an answer accepts it
  as before, and so does Enter after you change a name or slot.
- **Items that used to come back empty are now recognised and show their
  card.** Some gear was missing from the reference data the app mirrors:
  names it had never heard of were discarded, and items with no picture
  showed a blank card with nothing for recognition to compare against.
  Both gaps are filled in — several ground weapon families are the
  largest group.

## [1.0.30] — 2026-08-22

### Added
- **Exported builds are now checked against the format SETS expects.** When
  something in a build would not survive the import — a bridge officer seat
  with no profession, an item name SETS cannot resolve — the file is still
  written, and a notice lists what is wrong with a **Report on GitHub**
  button that opens a pre-filled bug report. Nothing leaves the computer
  without that click.
- **A new `sto-warp validate-build` command** checks any saved build file
  against the same rules from the terminal.

### Fixed
- **Ship data downloaded from the mirror was read in the wrong shape**,
  leaving the app without the seat layout of any ship — it fell back to
  generic slot counts instead. Installations still running on the copy of
  the data bundled with the app were not affected. Measured on the
  project's test screenshots, what gets recognised comes out the same
  either way, so this restores correct ship data rather than changing
  today's results.
- Bridge officer seats in exported builds now carry their profession and
  specialisation. Without them SETS showed the seat as "None / None" and
  dropped the whole station from the build text it produces for forum posts.
- Exported builds now record the rank each bridge officer ability is
  actually available at in that slot, instead of the highest rank the slot
  could hold.
- Seven Temporal specialisation ground abilities — Causal Entanglement,
  Chronoplasty, Degeneration, Entropic Contagion, Spread Decay, Tachyonic
  Conversion and Temporal Narcosis — were missing from WARP CORE's ability
  list and can now be picked.
- Item cards pinned next to a bounding box no longer jump back inside the
  picture when the screenshot is smaller than the window. A card anchored at
  the right or bottom edge was pushed over the image with empty space left
  beside it.

## [1.0.29] — 2026-08-15

### Changed
- The **Up** and **Down** arrow keys now move through WARP CORE's review
  list from anywhere in the window. Clicking a bounding box on the canvas
  moved the keyboard focus there, which left the arrows doing nothing until
  the list was clicked again. Each press now moves one slot and steps over
  the grey group headings instead of stopping on them. Text fields,
  drop-downs and the screenshot list keep their own arrow keys.

### Fixed
- Slots that can hold only one thing — ship name, ship class, ship tier,
  deflector, secondary deflector, engines, warp core, shield, experimental
  weapon, and the ground body armour, EV suit, personal shield and kit —
  now keep a single row in the review list. Re-running Auto-Detect could
  add a second ship tier row next to the one already confirmed, because the
  box drawn around the tier text changes width between runs. A fresh
  reading now updates the confirmed row instead of doubling it, and a
  reading that disagrees still comes back for review rather than being
  applied silently.
- Equipment, trait and Bridge Officer boxes no longer stack on top of each
  other after a re-detection: a confirmed box keeps its position, and a
  freshly detected box landing on the same spot is dropped.

## [1.0.28] — 2026-08-14

### Added
- **Item cards can stay on screen.** A new **Pin tooltip on selection**
  checkbox on the main toolbar keeps the selected slot's card on the canvas,
  next to its bounding box, instead of letting it vanish as soon as the mouse
  moves. Selecting the slot in the list or clicking its box on the canvas both
  pin it. Available in WARP and in WARP CORE, including Fast Correction Mode,
  and each window remembers the setting.

### Changed
- Item cards on the canvas are anchored to the bounding box rather than to the
  mouse pointer, and sit just below it — above it near the bottom edge — so the
  slot itself stays visible. Both programs now draw the same card for the same
  item.
- Rows in the review lists no longer pop a card of their own. Selecting a row
  shows the card on the canvas, on the matching box.
- Screenshots left as *Unknown* are no longer sent to the community dataset.
- The user guide now states what actually leaves the computer when a screenshot
  is classified in WARP CORE — the whole image is uploaded to train screen-type
  recognition, not only small icon crops — and how to keep a screenshot out of
  that. *Discard* and the *Skills* types are real training labels now, so the
  program can learn to recognise those screens on its own.

### Fixed
- Recognition improvements arrive again even when the main model has not been
  retrained. The second, more accurate matching model was being held back
  whenever the first one stayed unchanged.
- Clicking a slot on the canvas after selecting a group header left both
  highlighted. One selection is shown at a time now, whichever side it was made
  from.
- The ship class box could stretch across the picture and over the equipment
  slots when the class line was read as a single long piece of text. A stray
  word from the far side of the screen was being pulled into the recognised
  ship class along with it.

## [1.0.27] — 2026-08-12

### Fixed
- **Equipment rows are no longer mislabelled or skipped.** A word from an
  item tooltip could be mistaken for a row label. The row whose name was
  taken then dropped out completely — a slot such as Warp Core had no box
  at all and had to be drawn by hand — while another slot sat on the wrong
  row. Row labels are now decided by their position in the equipment panel,
  and a guessed label can no longer displace one read from the screen.
- **Ships no longer show slots they do not have.** Almost every ship was
  given a Secondary Deflector and an Experimental Weapon it does not own,
  which also pushed the equipment rows below it out of step. Slot presence
  now comes from the ship database correctly.
- **Extra slots on an upgraded ship are no longer missed.** When the
  `[T6-X2]` badge is outside the captured area, the extra slots that
  upgrade grants were unknown: Universal Consoles were skipped entirely,
  and up to two Devices and two Starship Traits were left out. The upgrade
  is now worked out from the slots visible on the screenshot.
- **No more phantom trait slots on the ship-name line.** On a Traits
  screenshot, the ship name printed between the two Starship Traits rows
  was mistaken for a row of five extra traits, each given a guessed name.
  Text is now told apart from real trait icons by its size.
- **Traits are no longer counted twice on combined screenshots.** On a
  screenshot showing equipment and traits together, another block of icons
  — Bridge Officer abilities or gear — could be taken for a second copy of
  a trait section, and that section was listed twice. Only the block
  actually recognised as that section is kept.

### Added
- **The ship tier is filled in when the badge is not on the screenshot.**
  The ship's tier from the database is combined with the upgrade level
  measured from the slots, and the result appears on the ship-class line
  marked **Inferred**. It can be corrected like any other row, and is used
  everywhere a tier read from the screen is used — including the build
  exported to SETS, which previously said plain `T6` for an upgraded ship.

## [1.0.26] — 2026-08-11

### Fixed
- **A broken download can no longer leave WARP stuck.** If a reference-data
  file arrived damaged or incomplete, WARP used to save it anyway and then
  fail to read it — on that run and on every run afterwards, until the file
  was deleted by hand. Downloads are now checked before they are saved, and a
  damaged one is skipped in favour of the backup source.

## [1.0.25] — 2026-07-19

### Added
- **Skill-tree recognition (Space & Ground).** WARP now reads a Space or
  Ground **Skill** screenshot and marks every skill node on the preview —
  a **green** box for a trained node, **red** for an untrained or locked
  one. The recognised skills are folded into **Export to SETS JSON**
  (loadable in SETS via *File → Load Build*), so the skill tree carries
  over alongside the rest of the build. Set a screenshot's type to *Space
  Skills* / *Ground Skills* and press **Rerun Recognition** to see it.
  A folder is treated as one build, so only one Space and one Ground Skill
  screenshot are used; if a folder holds more than one of either, only the
  first is used and a gold warning in the summary line points out the
  skipped screenshots.

### Changed
- The **Auto-Detect Slots** and **Detect Screen Types** buttons now use the
  same gold highlight as **Export to SETS JSON** while they are available,
  so the main actions stand out.

### Fixed
- Tooltips for traits that share a name across space and ground (for
  example, **Adaptive Offense** or **Adaptive Defense**) now show the icon
  for the correct environment, instead of sometimes showing the other
  environment's icon.
- Sharing screenshots with the community no longer fails when a screenshot
  is unusually large — oversized images are skipped instead of aborting the
  upload.

## [1.0.24] — 2026-07-16

### Changed
- **The way a screenshot's type is set in WARP CORE has moved.** The
  screen-type menu now opens on a **double-click** of a file in the
  list. **Right-clicking** a file no longer changes its type — it now
  copies the file name or full path instead, matching the right-click
  menu on the WARP recognition tabs.

### Fixed
- The hover tooltip on a bounding box now shows the icon and name of the
  item that was confirmed, instead of keeping the originally detected
  icon after a correction. It also states whether the item was confirmed
  by the user or auto-accepted by the program.
- Trait tooltips now show the trait's reference icon instead of no icon
  (for example, Hive Defenses).

## [1.0.23] — 2026-07-10

### Added
- Hovering over a recognized item — on the canvas or in the review/results
  tree — now shows a tooltip with the reference icon thumbnail next to the
  item name, slot, and confidence. Comparing the reference icon with the
  screenshot bbox helps spot mismatches at a glance.
- Right-clicking a recognized item anywhere (canvas, review tree, results
  tree) offers two new actions: **Open on vger.stobuilds.com** opens the
  matching category page (equipment, traits) for quick search, and
  **Open on STO Wiki** opens the item's wiki page directly. Both features
  are available in WARP, WARP CORE, and Fast Correction Mode.

## [1.0.22] — 2026-06-29

### Fixed
- Equipment recognition is more accurate: items missing from the
  built-in gallery are now correctly identified using their wiki
  image instead of being labelled with the wrong nearest match,
  and icons in the top row are no longer cut off at the screenshot
  edge.

## [1.0.21] — 2026-06-19

### Fixed
- Universal Bridge Officer seats with mostly empty or inactive abilities
  are now identified by the correct profession instead of defaulting to
  Science.
- Changing a Bridge Officer group's type to a profession that already has
  a group no longer merges the two groups — each physical seat keeps its
  own group, and groups of the same type are numbered by their position
  on screen.
- The Kit slot on ground equipment screens is now detected even when OCR
  fails to read the short "Kit" label.

### Changed
- Ship Name is no longer shown as a separate slot in the results or on
  the preview canvas. The ship name is still used internally for layout
  detection.

## [1.0.20] — 2026-06-16

### Fixed
- Bridge Officer abilities on mixed screens (showing both equipment and
  officers) are no longer falsely detected when no profession colour
  markers are visible. Previously, unrelated UI elements could be
  misidentified as officer ability slots.
- Starship Trait icon positions on the second row are now correctly
  placed after the ship-name divider gap, instead of using a fixed
  spacing that could miss or misalign the trait boxes.

## [1.0.19] — 2026-06-16

### Added
- Right-clicking a Bridge Officer group header in the review tree shows
  a **Change Group Type** menu. Selecting a new type rematches all
  abilities in the group against the new profession at once, instead
  of requiring each ability to be corrected individually.
- Alt+Up / Alt+Down keyboard shortcuts navigate between screenshots in
  the trainer file list.
- Screenshots that are not build screens (menus, loading screens, etc.)
  are now classified as **Discard** and automatically marked Done — no
  manual review needed.
- Skills screens are now recognised as a separate screen type instead
  of being misclassified as equipment or traits.

### Fixed
- Empty and inactive slots — locked equipment positions, unequipped
  slots, locked Bridge Officer abilities — are now correctly recognised
  as empty or inactive instead of being mislabelled as random items.
- After changing a Bridge Officer group's type, the group stays in its
  original visual position instead of jumping to the wrong spot.
- When a numbered Bridge Officer group is removed or reassigned
  (e.g. "Boff Science #2" becomes Tactical), the remaining group drops
  its unnecessary "#1" suffix.

## [1.0.18] — 2026-06-11

### Added
- **Multi-language recognition.** Screenshots taken with a non-English
  STO client (German so far) are now recognised correctly. Equipment
  names, ship types and console categories that appear in the local
  language are translated to English automatically during detection, so
  WARP can match them against the reference database. The translation
  table is a plain CSV that can be extended by the community when new
  languages are needed.

### Fixed
- Items within the same slot group (e.g. several identical Isomag
  consoles in Engineering) now display in a stable top-to-bottom,
  left-to-right order instead of shuffling randomly between sessions.
- Removing a bounding box in Fast Correction Mode now correctly
  removes it from the saved data as well, so **Send to WARP** no
  longer re-emits an item that was already deleted.
- Near-overlapping bounding boxes (a 1–2 pixel shift between
  recognition runs) no longer create duplicate annotations for the
  same slot position.
- BOFF seat assignment is more accurate: abilities are better paired
  to the correct seat, and the seat tag is preserved through export.
- The screen-type confirmation checkbox in the file list now only
  reflects a manual confirmation by the user — automatic
  classification by the model no longer ticks it.
- The community upload filter blocks known-bad labels again after a
  brief gap where the check was inadvertently skipped.
- Ship tier and rank lookups use the live reference data instead of a
  stale snapshot that could drift as the upstream files were updated.

## [1.0.17] — 2026-06-10

### Fixed
- The bundled offline copy of the BOFF-ability table has been
  refreshed to the current upstream format. A clean install with no
  network would otherwise fall back to a stale copy left over from
  the previous data shape, which now silently breaks BOFF
  recognition on the first launch until reference data can be
  downloaded.

### Added
- Internal data caches (equipment, ships, traits, starship traits,
  BOFF abilities) are now checked against a shape contract whenever
  the reference data refreshes. Any future drift between the
  upstream files and what WARP expects is logged as a warning
  instead of silently degrading recognition — the same kind of
  drift that caused the BOFF regression fixed in v1.0.16.

## [1.0.16] — 2026-06-10

### Fixed
- BOFF abilities are recognised again. A reference-data loader bug
  introduced in v1.0.6 left the internal BOFF-ability lookup table
  as a flat list instead of the expected per-environment and
  per-profession buckets. Most recognition paths silently degraded:
  candidates were no longer filtered by profession (weaker matches),
  the slot-content check let any name through, and the SETS export
  dropped every BOFF ability from the written build. On screenshots
  containing a Universal BOFF seat the recognition worker also
  crashed outright with `'list' object has no attribute 'get'`.
  Re-importing any previously affected screenshot now writes BOFF
  abilities to the exported build correctly.

## [1.0.15] — 2026-06-08

### Added
- A setup splash now appears on the very first launch and blocks the
  main window until every piece of reference data is downloaded:
  cargo (equipment, traits, ships, BOFF abilities), item and ship
  icons, community knowledge, the recognition model, the community
  icon library, the icon-match template index, and the curated
  icon-equivalence list. Progress bars show what is happening for
  the slow steps. The splash only appears once — after every phase
  finishes successfully the launcher remembers it and starts
  silently on later runs. **Close** exits cleanly; **Cancel** lets
  the program start without the full library, at the cost of weaker
  recognition for that session. An interrupted splash will simply
  reappear on the next launch.

### Changed
- The community icon library is now downloaded as a single archive
  rebuilt weekly from the upstream dataset, instead of one HTTP
  request per crop. A clean install is now much faster and no
  longer stalls on shared-bandwidth limits. If the archive is
  unavailable the previous per-file download path is used as a
  fallback.
- **Export to SETS JSON** has been moved directly beneath the
  Results file list in WARP, so it stays reachable without
  scrolling on smaller windows. Behaviour is unchanged.

### Fixed
- Reference data now actually stays fresh between launches. Cargo
  data and the curated icon-equivalence list were configured to
  auto-refresh on a daily window, but nothing in the running
  program ever triggered that refresh — both files could sit
  frozen for weeks while the application was launched daily.
  They are now part of the regular startup-sync cycle, so each
  launch re-verifies them against the upstream source (with a
  one-per-day rate limit so the actual network call still happens
  at most once a day per file). The system log prints one line
  per file per cycle confirming the result, so verification is
  visible rather than implied.
- The Recognition Review panel no longer mixes up bounding boxes
  between two screenshots that happen to share the same file name
  (e.g. `overview.png` from two different builds). Screen-type
  labels follow the same rule.
- The trait review tree now lists **Personal Ground Traits** above
  **Personal Space Traits** in WARP CORE, matching the in-game
  order and the rest of the review panel's slot ordering.
- **Mark Done** is greyed out until every review row on the
  current screenshot is confirmed, so a half-corrected screenshot
  cannot be locked by accident.
- A corrected BOFF slot now stays inside its original seat group
  instead of jumping into a different rank's seat when the rank
  label changes.
- The Space Reputation extrapolation no longer fires when the
  predicted band is too dark to read, removing a class of
  phantom-trait suggestions on screenshots with the reputation
  panel partly off-screen.
- Moving a bbox row in the review list keeps the row at its
  original position, so the slot order on screen and the order in
  the tree stay in sync.
- The system log no longer fills with noise from harmless
  upstream-read warnings and per-batch upload rejections during
  normal community sync.

## [1.0.14] — 2026-06-02

### Added
- The WARP CORE Recognition Review panel now groups BOFF abilities by
  physical bridge officer seat instead of by profession. Each
  expandable header names the seat (e.g. **Boff Tactical #1**, **Boff
  Engineering+Temporal**) and lists its abilities in the same
  left-to-right order they appear on the in-game UI. Clicking a group
  header highlights every bbox inside that seat on the canvas preview
  at once, so the seat layout can be verified at a glance.

### Changed
- Adding a bbox or changing a row's slot now moves the row to its
  correct position in the review tree, matching the in-game reading
  order, instead of leaving it at the bottom of the group it ended
  up in.
- Pressing **Enter** on the review list now skips past rows already
  auto-accepted by recognition and lands on the next row still
  waiting for confirmation, so working through a batch is faster.
- When a build has multiple BOFF seats of the same profession at
  different ranks (e.g. two Tactical seats — Lieutenant Commander
  and Lieutenant), the larger detected cluster of abilities is now
  assigned to the higher-rank seat on SETS export. The first cluster
  by index used to always take the first seat, which often swapped
  the two on Avenger-class builds.
- The **↗ Send to WARP** button is now hidden when the trainer is
  not in Fast Correction Mode. It used to sit visible but inert on
  the standing trainer tab.

### Fixed
- BOFF review groups now sort in proper top-to-bottom,
  left-to-right reading order even on screenshots where equipment
  row pitch is close to the gap between BOFF seat rows. On affected
  builds the middle-row left seat could previously appear before
  the top-row left seat.
- Starship Traits are no longer miscounted when the visible top row
  of the trait panel has only 4 active icons instead of the
  expected 5 — the layout merge no longer drops or duplicates icons
  from the row underneath.
- Old confirmed annotations saved before per-seat grouping shipped
  now backfill their seat assignment automatically on the next
  Auto-Detect of the matching screenshot, so the review tree
  immediately reflects per-seat grouping without needing a manual
  re-confirm.

## [1.0.13] — 2026-06-01

### Added
- **Native macOS launcher** — on first launch sto-warp now drops a
  `sto-warp.app` bundle into `~/Applications/`, so the app surfaces in
  Launchpad, Spotlight, and the Dock alongside other Mac applications.
  Previously the app could only be started from a terminal. The bundle
  is a thin wrapper around the pipx-installed binary; no code signing
  or notarisation is involved, so it launches without the "damaged
  app" Gatekeeper warning that signed-but-unnotarised downloads would
  trigger. After a `pipx upgrade` any stale bundle pointing at the
  same install is pruned automatically, so no duplicates accumulate
  in Launchpad.

### Changed
- **Rounded-corner app icon across all platforms** — the application
  icon now has a soft squircle shape that matches the look of native
  applications on macOS (Big Sur+), KDE Plasma, and modern GNOME.
  The change applies consistently to the Linux `.desktop` icon, the
  macOS `.icns` bundle icon, the Windows Start Menu shortcut `.ico`,
  *and* the live window / taskbar / title-bar icon visible while
  sto-warp is running. Linux and Windows installs on 1.0.12 pick up
  the rounded icon automatically on the next `pipx upgrade` or after
  re-running `sto-warp install-desktop`.

### Fixed
- Clicking a slot on the canvas in WARP CORE (and in Fast Correction
  Mode) now reliably bolds the matching row in the review list. The
  bold previously stayed on whichever row was selected before the
  click.
- Switching between items on a Mark Done-locked screenshot no longer
  re-enables the locked Item name field — the lock now persists for
  every item in the screenshot, not just the one selected when the
  screenshot was marked done.
- Starship traits no longer get counted twice when a nearby noise
  area is misclassified as a second "Starship Traits" section. The
  structural detection wins and the duplicate is dropped.

## [1.0.12] — 2026-05-31

### Added
- **Windows .exe installer** — sto-warp can now be installed on
  Windows by downloading the installer attached to the GitHub
  Release, with no Python toolchain required. The installer is
  per-user (does not need administrator rights), drops the app
  under `%LOCALAPPDATA%\Programs\sto-warp`, registers a Start Menu
  entry and the optional desktop shortcut, and ships a CPU-only
  PyTorch build so the bundle stays compact. The existing `pipx
  install sto-warp` path continues to work and is still the
  recommended channel on Linux.

## [1.0.11] — 2026-05-31

### Added
- **Fast Correction Mode** — a new lightweight bridge between WARP
  recognition and a clean SETS JSON export. Right-clicking a row in
  the WARP Results tree exposes *Open in WARP Fast Correction Mode*,
  which hands the entire current batch to WARP CORE in a temporary
  workspace. Wrong items can be corrected with the usual trainer
  flow, and a single **↗ Send to WARP** button pushes the corrected
  result back to WARP for export. Corrections made in this mode are
  ephemeral by design: the original screenshots' permanent training
  data is never overwritten, but the confirmed crops still feed the
  community sync queue. The trainer tab is clearly relabelled and
  themed while a Fast Correction session is active, and the launcher
  automatically cleans up sessions older than 14 days.
- The screen-type detection pass — both the automatic one in WARP
  on folder open and the manual *Detect Screen Types* button in
  WARP CORE — now shows a determinate progress bar with a working
  **Cancel** button. Files already classified keep their detected
  type; the remaining files stay on their previous value.
- While screen-type detection is running, the surrounding toolbar
  actions are temporarily greyed out in both WARP and WARP CORE so
  a second pass cannot be started on top of the first.
- The WARP CORE Recognition Review panel is now organised as a
  grouped tree — each slot family is one expandable header with a
  child count, items are listed in pipeline order underneath, and
  the currently selected row is rendered in bold across both
  columns to stay visually anchored while scrolling.

### Changed
- Sending the corrected batch back to WARP from Fast Correction Mode
  now closes the loop end-to-end: the trainer automatically exits
  Fast Correction, the tab title and accent are restored, and the
  trainer view is rewound to the folder, selection and filter that
  were active before the Fast Correction session was entered. The
  standing training work is no longer replaced by the ephemeral
  batch when the loop completes.
- The Item ↔ Conf column edge in the WARP CORE Recognition Review
  panel is draggable. The chosen width is remembered across
  sessions.
- The selection accent is now consistent across the file list, the
  Review tree and the Annotate panel, so the currently active item
  is obvious at a glance.
- The original screenshot filenames are shown throughout Fast
  Correction Mode — in the file list, dialogs and status messages —
  even though the files are staged into a hashed temporary folder
  underneath. The staging hash never surfaces in the UI.

### Fixed
- After a `pipx upgrade`, the launcher no longer leaves a fresh
  duplicate menu entry behind. On Linux any sibling
  `~/.local/share/applications/sto-warp-*.desktop` that points at
  the same `sto-warp` shim as the current install is removed on
  startup; on Windows the same cleanup is applied to the Start Menu
  `.lnk` shortcuts. Genuinely parallel installs targeting a
  different binary path are left alone.
- *Send to WARP* in Fast Correction Mode sends the entire batch of
  screenshots, not just the one that happened to be selected when
  the button was clicked.
- The Done colour in the Fast Correction file list no longer
  persists across sessions. Files start in the editable state every
  time a new batch is loaded, regardless of whether the originals
  were marked Done in an earlier normal trainer session.
- The confirmation checkbox next to a filename no longer disappears
  after a correction is accepted in Fast Correction Mode — it now
  correctly reflects either a manual confirmation or a model
  auto-classification, with the appropriate icon for each.
- Accepting an item on a screenshot already marked Done is now
  correctly blocked, matching the rest of the locked-screenshot
  guards (Remove, Clear All BBoxes, Auto-Detect, Delete key). The
  canvas was already visually locked and the button already read
  *↩ Back to Edit*, but Enter, the Accept button, picking from the
  autocomplete dropdown and the Ship Type / Ship Tier combos still
  let an annotation through. The status bar now explains why the
  action was skipped when this is attempted.
- The Annotate Selection panel (Slot dropdown, Item field, Accept
  button and the Ship Tier / Ship Type combos) is now disabled
  whenever the current screenshot is marked Done. Selecting a slot
  no longer reactivates the Item field on a locked screenshot, and
  the placeholder text inside the field changes to explain why
  editing is blocked. Toggling *↩ Back to Edit* immediately
  restores the panel.
- The WARP CORE Recognition Review tree's Slot and Idx columns now
  always render in the chrome's neutral white, regardless of the
  row's confidence or status. Previously these structural grouping
  columns inherited the confidence colour, so the labels shifted
  between white, pink and red depending on the row underneath. The
  Item, Conf and Status columns still carry the colour as before,
  matching the long-standing Fast Correction Mode convention.
- Hovering with **Shift** to resize a bbox edge is now responsive
  along the full length of every edge in the WARP CORE canvas, not
  only within a narrow zone around the midpoint handle. The cursor
  switches to the appropriate resize shape as soon as it crosses
  the edge band, regardless of how far along the side it is.
- **Alt** (the icon-crop cursor) and the other canvas modifier keys
  no longer react when the cursor is hovering a side panel while
  the image is zoomed above fit. The trigger area is now strictly
  the visible canvas panel, not the (potentially much larger)
  zoomed image rectangle.

## [1.0.10] — 2026-05-30

### Added
- A Start Menu entry is now created on Windows on the first launch,
  matching the behaviour that already existed on Linux. The shortcut
  is placed under *Start ▸ Programs ▸ sto-warp*, where it can be
  pinned to the taskbar or searched for from Start.
- Confirmed corrections are fed back into the recognition pipeline
  immediately, in the same session. A misrecognised icon that was
  just fixed will match correctly the next time it appears, without
  waiting for the next community-model download.
- The Detection logs now tag each recognised item with its match
  origin — **[USER]**, **[COMMUNITY]**, **[WARP CORE]** (local
  training set) or **[SESSION]** (matches accumulated during the
  current run) — so it is easier to see which source carried a
  given result.
- The Screenshots list in WARP CORE has a new **Filter by filename**
  box above the list. Typing narrows the visible files in real time;
  the ✕ button clears the filter.
- The WARP Results tree has a right-click menu on every row:
  **Copy filename**, **Copy full path** and (in the launcher window)
  **Open in WARP CORE**, which jumps straight to the trainer tab
  with the chosen screenshot loaded.
- Ship-class matching tolerates OCR-garbled type names. A class name
  with extra symbols or missing letters still resolves to the right
  in-game class as long as enough significant words survive.

### Changed
- Ship Tier OCR is more forgiving with misread bracket contents.
  When the tier reads as something like `[T6-Xz]` (a `2` misread as
  `z`) or `[TB-X2]` (a `6` misread as `B`), the result is snapped
  to the closest real tier, preferring the higher tier when two
  canonical values are equally plausible. Clean tier readings are
  unaffected.
- Tier corrections that would silently demote a higher tier to a
  lower one (for example `T6-X2 → T1`) are now rejected both when
  the community model is downloaded and when it is loaded locally.
  A bad correction can no longer slip in and pollute the running
  session.
- Decisions made in the training-data cleanup tool are remembered.
  Pressing **N (keep)** on a flagged crop during a
  `python -m warp.tools.scrub_training_data --review` session
  persistently marks that crop as reviewed, so the matching startup
  warning will not appear again.
- The Windows installer script installs Python 3.14 (which sto-warp
  requires) instead of an older version, so a fresh winget-driven
  install completes without a Python-version error on a clean
  Windows box.

## [1.0.9] — 2026-05-28

### Added
- Icon equivalence classes. When two STO items share visually
  identical icon art (Mk variants, faction reskins, vanity
  duplicates), the trainer no longer raises a community-conflict
  prompt between them — there is nothing to disambiguate from the
  crop. The curated list is mirrored from the community dataset, so
  updates reach every install automatically.

### Changed
- Auto-Detect no longer clears the trainer's review list at the start
  of a run. Confirmed and pending rows survive, and re-running
  recognition only spends time on positions that aren't already
  tracked, so a second pass is much faster.
- Auto-detected items (yellow rows) are no longer treated as
  confirmed training data. They have to be explicitly accepted before
  they are added to the local training set or uploaded to the
  community dataset.

### Fixed
- Auto-detected items in the review panel now render in yellow as
  intended; some used to show green even though they had not been
  accepted.
- **Mark Done** / **Alt+D** no longer lets a session be finished
  while yellow auto-detected items are still pending; the status bar
  reports how many are blocking.
- Re-running Auto-Detect no longer creates duplicate side-by-side
  rows when a fresh detection drifts a pixel or two from an existing
  one.

## [1.0.8] — 2026-05-28

### Added
- Icons that were previously confirmed by the user but disagree
  with the current community recognition are now flagged as a
  "community conflict" (orange) in the trainer's review panel,
  instead of being silently overwritten on the next auto-detect.
  Re-confirming the icon records the rejection so the same
  community proposal stops nagging on later restarts — unless the
  community changes its pick to something new.

### Fixed
- Active equipment icons can no longer be auto-confirmed as empty
  or inactive slots based on earlier mistakes that had been saved
  as training examples. This stops the cycle where one wrong
  "empty" tag would re-poison itself across later sessions.

## [1.0.7] — 2026-05-26

### Changed
- Startup synchronisation of community-shared icon crops is now
  much faster. The mirror is checked against the upstream revision
  first, and only the crops that are actually missing locally get
  downloaded — instead of re-walking the whole file list every
  cycle.

### Fixed
- Crops that were removed from the shared dataset are now also
  removed from the local mirror, with a soft-delete safety net so
  nothing is lost permanently if something goes wrong.

## [1.0.6] — 2026-05-26

### Added
- Manual screen-type override in the **Preview** tab. A dropdown above
  the preview lets the detected screen type be changed per image, and
  a **Rerun Recognition** button re-processes the affected images
  with the new choices.

### Fixed
- Space equipment screenshots with a BOFF ability tooltip visible on
  top are no longer misread as a BOFF panel (which previously
  produced phantom BOFF seats out of the tooltip text).
- When two screenshots contribute to the same slot (e.g. a dedicated
  BOFFS screen and a mixed screen), the dedicated screen now wins
  ties, so a clean BOFFS capture isn't overridden by a noisier mixed
  one.

## [1.0.5] — 2026-05-25

Security release.

### Changed
- Uploads now go through a server-side endpoint, so an upload token
  no longer needs to be stored locally.

### Removed
- The shared upload token file is automatically deleted on first
  launch after upgrade.

## [1.0.4] — 2026-05-24

Ground BOFF recognition overhaul — earlier releases recognised only
a small fraction of ground abilities; this release brings full
coverage.

### Added
- Ground BOFF abilities are now fully recognised (earlier releases
  only handled a small fraction of them).
- Space BOFF coverage has been brought up to the full set of
  abilities as well.
- Ground BOFF seats are now detected separately from space seats —
  ground slots only receive ground-ability suggestions.

### Fixed
- Empty and greyed-out ability slots are now recognised as empty
  instead of being labelled as random abilities (the most visible
  symptom was every blank slot being identified as *Charged Particle
  Burst*).

## [1.0.3] — 2026-05-21

Trainer (WARP CORE) bug-fix round.

### Added
- New **Clear All BBoxes** button in the trainer with three options:
  clear everything, keep already-confirmed boxes, or cancel.

### Fixed
- The ship name and tier shown in the trainer's review panel now
  reliably reflect what was recognised: selecting a row updates the
  editor to match, re-running Auto-Detect applies the fresh
  recognition instead of being overridden by an older confirmation,
  and confirming an empty value no longer wipes the recognised one.

## [1.0.2] — 2026-05-21

Progress feedback and responsiveness improvements.

### Added
- Unified progress bar across WARP and WARP CORE with a working
  **Cancel** button for stopping a run in progress.
- Per-stage percentage during Auto-Detect in the trainer, showing
  which slot is currently being processed.

### Changed
- The blocking "Detecting Screen Types" / "Recognising Icons"
  dialogs are gone — progress now shows in the status bar instead,
  so the main window stays interactive while detection runs.

### Fixed
- Closing the app while a sync or detection is in progress is now
  immediate — the window no longer waits several seconds for the
  background work to finish before shutting down.

## [1.0.1] — 2026-05-21

User interface polish. No recognition-behaviour changes — drop-in
upgrade.

### Added
- Detection logs are now separate for WARP and WARP CORE — runs no
  longer overwrite each other.
- **Copy All** and **Save As…** buttons on the Detection Logs view.
  Saved files get a default name based on the active screenshot.
- Centralised theme — the whole app's appearance can be swapped via
  the `WARP_THEME` environment variable.

### Changed
- Toolbar and button styling unified between WARP and WARP CORE.
- The **Force build type** dropdown is now visibly greyed out when
  disabled (previously it looked active but wasn't).
- The active tab is now clearly highlighted.
- Results list: slot headings are bolder; single-value slots (Ship
  Name / Type / Tier) show their value on the heading row so it's
  visible without expanding.

### Fixed
- Alt+Tab while hovering the trainer canvas no longer leaves the
  cursor stuck in the drawing-cursor shape system-wide.
- Running Auto-Detect in WARP CORE no longer wipes WARP's Detection
  Logs view.

## [1.0.0] — 2026-05-20

First public release on PyPI. Install with `pipx install sto-warp`.

sto-warp is the standalone successor to the WARP / WARP CORE tools
that previously lived inside sets-warp.

### What's included
- **WARP** — screenshot recognition for Star Trek Online builds
  (equipment, traits, BOFF abilities, ship name & tier).
- **WARP CORE** — trainer for reviewing detection results and
  feeding corrections back into the model.
- **Community sync** — confirmed crops and the trained model are
  shared via Hugging Face, so corrections from every install
  improve the shared baseline.
- Three-pane file picker with image preview and a build-type badge
  for verifying the screen type before importing.
- One-command install / upgrade via `pipx`.

### Behaviour notes
- Background sync runs every 60 minutes (down from the 5-minute
  beta interval) to keep network use light.
- Recognition accuracy improvements for ship tier / type, traits,
  and edge cases such as T6-X2 detection, Personal Ground Traits
  vs Space Traits, and low-confidence trait grid rows.
