# Maintainer tools — what to reach for when something looks wrong

Addressed to whoever maintains the dataset and the models. Nothing here is
secret; both repos are public and the dataset is publicly readable. What makes
these maintainer tools is that they act on the shared dataset or interpret it,
which a user neither can nor should.

The user-facing half is one number: the **N not yet shared** counter in WARP
CORE's status bar, described in [`WARP_GUIDE.md`](WARP_GUIDE.md). It says that
something is pending, never why. Everything below answers *why*.

For cutting a release see [`RELEASE_HOWTO.md`](RELEASE_HOWTO.md); for how the
pipeline moves at all, [`DATA_LIFECYCLE.md`](DATA_LIFECYCLE.md).

---

## Start here: which question are you asking

| The question | Reach for |
|---|---|
| Did my machine's confirmations reach the dataset? | `warp.tools.reconcile_uploads` |
| Is the pipeline moving at all? | `admin_audit_pipeline_movement.py` |
| Is there junk in `data/`? | `admin_reject_crops.py`, `admin_console.py` |
| Is staging accumulating? | `admin_audit_staging.py` |
| Which items does SETS refuse on import? | `admin_sets_gaps_report.py` |
| Is my local training store poisoned? | `warp.tools.scrub_training_data` |
| Is the offline cargo snapshot stale? | `warp.tools.make_baseline --check` |
| Are the user guide's pictures out of date? | `tools/docshots.py` |

The first is in **sto-warp** and needs no token. The rest live in
**sets-warp-backend** and need `HF_TOKEN` (from its `.env`), because they
write to the dataset or read repository history.

---

## Diagnosis — read-only, safe to run any time

### Did my contributions arrive?

```
python -m warp.tools.reconcile_uploads              # both domains
python -m warp.tools.reconcile_uploads --domain screens
python -m warp.tools.reconcile_uploads --json
```

Compares this install's training store against the published dataset and
splits the difference **by cause**, which is the whole point:

| | Meaning |
|---|---|
| `unsent` | confirmed here, never submitted from here. A transport fault. |
| `outvoted` | submitted, and the tally settled on something else. Not a fault. |
| `absent` | in the dataset, not in this store. Usually a maintainer rejection. |

Exit status is 1 only for `unsent`. Being outvoted is the mechanism working,
and scoring it would make the exit status meaningless.

The split comes from the client's own upload cache, which records the label
each item was last *sent* under. Without it the two are indistinguishable —
and reporting them alike amounts to arguing the consensus should be corrected
to match one machine.

Reads only public files, so no token. Point it at another store with
`--store`.

The local side is what the uploader would send, built from the uploader's
own pieces: `confirmed_crops_in` for the selection, its validation, and
`pick_upload_label` for one label per picture. Auto-accepted rows stay
pending and are never sent, so they are not listed. Until 2026-09-26 the
tool read `annotations.json` directly and reported 230 of them as
`unsent`.

### Is the pipeline moving?

```
python admin_audit_pipeline_movement.py
```

Runs daily at 07:00 UTC and fails the workflow on a breach, so an unread
inbox is the normal way to learn about this one. It reports a breach when
staging holds files no run can settle, or when crops are waiting and nothing
has promoted them.

What it times is **the work, not the calendar**: the oldest upload the last
promotion did not cover. The age of the last promotion is a different
question and answering that one cried wolf on 2026-09-18 — nothing had been
uploaded for six days, so nothing had been promoted for six days, and a batch
that arrived that morning was reported as a stalled pipeline four hours
before the next run landed all of it. Where staging holds crops but no upload
is newer than the last promotion, the promotion ran over them and left them,
and its own age is then the right clock.

### Is staging accumulating, or is `data/` poisoned?

```
python admin_audit_staging.py           # staging vs data/, read-only
python admin_audit_virtual_poison.py    # mislabelled virtual crops
```

Both run monthly. `admin_audit_virtual_poison` looks for the damaging
direction specifically: a real icon filed as `__empty__` or `__inactive__`.
It asks sto-warp's own `_virtual_crop_looks_real` rather than a copy, so it
flags exactly what the client refuses to seed — including the rule that the
game's yellow NEW ribbon is chrome and not icon content. Where sto-warp
cannot be imported it falls back to a local bright/rich copy that does not
know the ribbon, and prints a `Heuristic:` line saying so; read that line
before believing a breach.

### What is SETS refusing to import?

```
python admin_sets_gaps_report.py                    # grouped by cause
python admin_sets_gaps_report.py --min-installs 3
```

Counts **installs**, not exports, so one enthusiastic user cannot look like
demand. Groups by which project the gap belongs to — the wiki (no cargo row)
or SETS (a row its loader passes over). Ledgers not refreshed in 90 days stop
counting, so an uninstalled copy cannot keep voting.

---

## Repair — these write

### Fix or drop a bad label

```
python admin_reject_crops.py                        # scan, writes a TSV
# edit the TSV: REJECT / KEEP / RELABEL <name>
python admin_reject_crops.py --apply
```

`--direction` chooses what to hunt: `virtual` (a colourful icon filed as
blank), `real` (a blank cell filed under an item's name), or `tail` (the
weakest verdicts, ranked). `admin_console.py` is the same review with
pictures, which for a judgement about what a crop shows is usually the
faster tool.

A `RELABEL` is recorded in `data/reviewed_virtual.jsonl` and **pinned**: the
merge will not let a later client vote overwrite it, and a past overwrite is
undone on the next run. That is the one place a maintainer's decision outranks
the tally, and it is deliberate — a human looked at the picture.

### Repair the local training store

```
python -m warp.tools.scrub_training_data
```

Local only. Removes crops whose label the local evidence contradicts, before
they are ever uploaded.

### Make the screen-type folders agree with the labels

```
python -m warp.tools.reconcile_screen_types            # report
python -m warp.tools.reconcile_screen_types --apply    # remove the stale copies
```

Local only, and a one-off: `set_screen_type` now moves rather than copies, so
the state this repairs cannot be created again.

A screenshot has exactly one screen type. `screen_types.json` says so and is
right; the `screen_types/<TYPE>/` folders beside it were only ever written to,
so every type a screenshot had ever been given kept a file — including the
classifier's own guess, which is written before anybody looks at it. Measured
on the maintainer's store 2026-09-11: 534 files against 287 labels, 110
screenshots filed under two or three mutually exclusive types at once.

That froze the trainer's "not yet shared" count, because the uploader walks
those folders and the upload cache is keyed on the content hash alone: two
copies overwrote each other's entry and were re-sent every cycle for ever.
Worse, the backend counts one vote per (install, sha) and takes whichever copy
its file walk reaches first, so the vote this install cast was an arbitrary
pick between the user's correction and the guess they had corrected.

It removes only a file whose content hash matches a screenshot the labels
place under a different type, and clears the upload-cache entries that name a
type the labels contradict so each one goes up again once, correctly. A file
with no hash-keyed label is reported and left alone — deleting on a guess is
how training data disappears. Those need their type set once in WARP CORE,
which now moves the file.

### Refresh the offline cargo snapshot

```
python -m warp.tools.make_baseline --check     # compare sizes, change nothing
python -m warp.tools.make_baseline             # write it
```

Decide per release, and read [`CARGO_DATA_PLAN.md`](CARGO_DATA_PLAN.md)
first. The tool refuses a file that came back more than 5% smaller and exits
3; treat that as a signal to find out what upstream lost, not as something to
override.

---

### Retake the user guide's pictures

```
QT_QPA_PLATFORM=offscreen python tools/docshots.py EXAMPLES_DIR OUT_DIR [shot,...] [--size WxH] [--compare docs/images]
```

The pictures in `docs/images/guide/` (WARP guide) and `docs/images/capture/`
(capture guide) are the real launcher window, drawn
offscreen at 2560x1440 around a real recognition of an example screenshot.
`tools/docshots_examples.json` lists the examples by file name: the shot name,
boxes to pixelate (captain, ship, registry and officer names — the pixelated
copy is the only one recognition sees), the screen type a reader has to set
by hand where WARP does not detect it, and whether to also take the WARP CORE
(`core`) and Fast Correction (`fast`) views. The examples folder is the
maintainer's and is not in the repo; only screenshots of the maintainer's own
characters go in it, since the pictures are published.

The run works in a throwaway sandbox holding copies of the training data,
models and knowledge, so it recognises exactly as this machine does and writes
nothing to the real folders; the launcher's sync, menu-entry install and
session clean-up are switched off. Write to a scratch folder, open every
picture, and only then copy into `docs/images/` — a wrong blur box or a
changed recognition saves without complaint.

`--compare docs/images` answers the question a program change raises: which
published pictures does it make stale. After the run it compares every
picture under that folder with the fresh one of the same name, pixel for
pixel, and prints `same`, `STALE` with how many pixels differ and the box
they fall in, or `NOT TAKEN` for a picture this run has no shot for. Exact
comparison works because a run is deterministic: two runs of an unchanged
program produced identical pictures (measured 2026-12-10, all 16). The two
things that varied between runs are pinned before each grab — the status
bar shows its idle text, and the "not yet shared" counter, which depends on
how far the background upload had got, is hidden. A `STALE` picture is a
picture to look at, not to copy blindly: recognition changes too when the
models or the training data on this machine change, so the difference may
be the program's improvement, or it may be a regression worth fixing first.

---

## What runs without being asked

| Workflow | When | Fails the job on |
|---|---|---|
| `merge_staging.yml` | every 2 h | any merger crashing |
| `train_central_model.yml` | every 6 h | training error, or a collapsed model |
| `train_metric_model.yml` | daily 00:45 UTC | as above |
| `audit_pipeline_movement.yml` | daily 07:00 UTC | a movement breach |
| `audit_staging_health.yml` | monthly | staging health breach |
| `audit_virtual_poison.yml` | monthly | poison found |

A red run mails the repository owner, and that is the only push notification
in the system. Two things follow, both learned the hard way:

- **Green is not proof.** A merge failed for seven weeks behind a green tick
  because `| tee` swallowed the exit code. Every workflow step now sets
  `set -o pipefail`, and a step that pipes without it is caught by
  `tests/test_workflow_exit_codes.py`.
- **Red is only useful if read.** After the HF token was rotated, deploy and
  merge both failed correctly for hours and nobody noticed. If the mail is
  not watched, the daily audit is the backstop, not the alert.

### The publication guard

Both trainers refuse to publish a model that collapsed: below 90% of the last
release's class count, or more than ten points of accuracy lost. The refusal
fails the workflow, so it arrives through the same mail.

The thresholds are loose deliberately. This is a collapse detector, not a
quality gate — a model that trains a little worse is still a model. It exists
because one carrying 1592 of roughly 3000 classes was once published and
served, and nothing compared it against what it replaced.
