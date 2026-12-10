"""Take the pictures for docs/CAPTURE_GUIDE.md.

For every example screenshot listed in tools/docshots_examples.json:

  1. write a copy with every name pixelated (captain, ship, registry,
     bridge officers) — the only version that ever leaves the machine;
  2. run the real recognition (WarpImporter) on that copy, alone, as its
     own one-screenshot build;
  3. show the result in the real program window — the launcher, WARP tab
     open, styled as `sto-warp` styles it at start — drawn offscreen, and
     save the window's own pixels.

The launcher is built with its three start-up side effects switched off:
the sync cycle (network), the menu-entry install and the Fast Correction
clean-up (both write to the maintainer's system). None of them draws
anything in the window except the status line, which is set to the text
it shows once the start-up sync has finished.

Each example produces <shot>-game.png (the screenshot as the reader should
take it) and <shot>-warp.png (what WARP makes of it). An example marked
"core": true in the manifest also produces <shot>-core.png (the same result
opened in WARP CORE, as "Open in WARP CORE" does), and "fast": true
<shot>-fast.png (the whole batch in Fast Correction Mode, as "Open in WARP
Fast Correction Mode" does).

Everything runs in a throwaway sandbox (XDG_DATA_HOME, XDG_CACHE_HOME and
WARP_LOG_DIR pointed into it), holding copies of the training data, models
and community knowledge. Recognition therefore reads exactly what this
machine has, while nothing it writes — recognition statistics, WARP CORE
annotations, Fast Correction staging, logs — reaches the real folders.

Usage:
    QT_QPA_PLATFORM=offscreen python tools/docshots.py EXAMPLES_DIR OUT_DIR [shot,...]
        [--size WxH] [--compare docs/images]

--compare lists, after the run, every picture under docs/images that the
fresh take differs from — pixel-exact, because two runs of an unchanged
program give identical files. That list is the set of stale pictures.

Write to a scratch OUT_DIR first and look at every picture before copying
any into docs/images/. The script cannot tell a right picture from a
wrong one: a blur box that misses a name, or a result that changed because
the community model did, both save without complaint.

Recognition uses the models and cargo data installed on this machine, which
change over time — a retake can list slightly different items. That is the
program's real behaviour, not a fault of the pictures.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
# Pinned so the pictures do not depend on the maintainer's chosen theme.
os.environ['WARP_THEME'] = os.environ.get('DOCSHOTS_THEME', 'sets_dark')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MANIFEST = Path(__file__).with_name('docshots_examples.json')
# Taken full-screen, at the maintainer's 2560x1440: at the launcher's first-
# start size (1320x800) the screenshot on the canvas is small and the Item
# column cuts long names. `--size WxH` overrides it.
WINDOW_SIZE = (2560, 1440)
# What the launcher's status line reads once the start-up sync has finished.
IDLE_STATUS = 'Sync complete.'
# Block size of the pixelation; large enough that no letter survives.
PIXEL_BLOCK = 8


def pixelate_names(src: Path, dst: Path, boxes: list[list[int]]) -> None:
    import cv2
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f'docshots: cannot read {src}')
    h, w = img.shape[:2]
    for x, y, bw, bh in boxes:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        if x1 <= x0 or y1 <= y0:
            raise SystemExit(f'docshots: blur box {[x, y, bw, bh]} lies outside {src.name} ({w}x{h})')
        roi = img[y0:y1, x0:x1]
        small = cv2.resize(roi, (max(1, (x1 - x0) // PIXEL_BLOCK), max(1, (y1 - y0) // PIXEL_BLOCK)),
                           interpolation=cv2.INTER_AREA)
        img[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(dst), img)


def _make_sandbox(root: Path) -> None:
    """Copy what recognition reads into `root` and point the XDG dirs at it.

    Must run before anything from `warp` is imported. Copies, not links:
    WARP CORE writes into the training data, and a link would let it write
    straight through to the real one.
    """
    from warp import userdata   # path helpers only; reads env per call
    real_data, real_cache = userdata.data_dir(), userdata.cache_dir()
    data, cache = root / 'data' / 'warp', root / 'cache' / 'warp'
    data.mkdir(parents=True)
    cache.mkdir(parents=True)
    # training_data is usually a symlink — copy what it points at.
    shutil.copytree(real_data / 'training_data', data / 'training_data',
                    symlinks=False)
    shutil.copytree(real_cache / 'models', cache / 'models')
    for name in ('knowledge_cache.json', 'icon_equivalence.json'):
        if (real_cache / name).is_file():
            shutil.copy2(real_cache / name, cache / name)
    os.environ['XDG_DATA_HOME'] = str(root / 'data')
    os.environ['XDG_CACHE_HOME'] = str(root / 'cache')
    os.environ.setdefault('WARP_LOG_DIR', str(root / 'logs'))


def _settle(app, seconds: float) -> None:
    """Let queued work (WARP CORE's screen-type pass, deferred selection)
    finish before the window is photographed."""
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.05)


def _photograph(app, win, path: Path) -> None:
    """Pin what is not the program's to show, then save the window's pixels.

    The status line gets the text it shows after the start-up sync. The
    "N not yet shared" count is hidden, as it is for a user with nothing
    pending: it reads the maintainer's own backlog (copied into the sandbox),
    and it is refreshed in the background, so whether it is drawn at all
    depended on timing — measured 2026-12-10, it was the one difference
    between two runs of an unchanged program.
    """
    win.statusBar().showMessage(IDLE_STATUS)
    win._core_win._backlog_label.hide()
    _settle(app, 0.3)
    win.grab().save(str(path))


def compare(fresh_dir: Path, docs_dir: Path) -> int:
    """Report, per picture the docs hold, whether a fresh take differs.

    Pixel-exact: two runs of an unchanged program produce identical files
    (measured 2026-12-10, 16 of 16 after pinning the backlog count), so any
    difference is the program — or its models and data — showing something
    else. Returns the number of pictures that differ or are missing.
    """
    import cv2
    import numpy as np
    stale = 0
    for doc_pic in sorted(docs_dir.rglob('*.png')):
        new = fresh_dir / doc_pic.name
        rel = doc_pic.relative_to(docs_dir.parent)
        if not new.is_file():
            print(f'NOT TAKEN {rel} — no shot of that name in this run')
            continue
        a, b = cv2.imread(str(doc_pic)), cv2.imread(str(new))
        if a is None or b is None or a.shape != b.shape:
            print(f'STALE     {rel} — size changed '
                  f'{None if a is None else a.shape[:2]} -> {None if b is None else b.shape[:2]}')
            stale += 1
            continue
        diff = np.any(a != b, axis=2)
        if not diff.any():
            print(f'same      {rel}')
            continue
        ys, xs = np.nonzero(diff)
        print(f'STALE     {rel} — {int(diff.sum())} px differ in '
              f'x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}')
        stale += 1
    return stale


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('examples', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('only', nargs='?', default='',
                    help='comma-separated shot names to take; default all')
    ap.add_argument('--size', default='x'.join(map(str, WINDOW_SIZE)),
                    help='window size WxH, default %(default)s')
    ap.add_argument('--compare', type=Path, metavar='DOCS_IMAGES',
                    help='after taking, compare every picture under this '
                         'folder (e.g. docs/images) with the fresh one of the '
                         'same name and list the ones that changed')
    args = ap.parse_args()

    manifest = {k: v for k, v in json.loads(MANIFEST.read_text()).items()
                if not k.startswith('_')}
    only = {s for s in args.only.split(',') if s}
    size = tuple(int(v) for v in args.size.lower().split('x'))
    args.out.mkdir(parents=True, exist_ok=True)

    sandbox = tempfile.TemporaryDirectory(prefix='docshots-sandbox-',
                                          dir=args.out)
    _make_sandbox(Path(sandbox.name))

    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication
    # A settings scope of its own: the window must not read the maintainer's
    # remembered choices (forced build type, pinned tooltip) or write to them.
    QCoreApplication.setOrganizationName('sto-warp-docshots')
    QCoreApplication.setApplicationName('sto-warp-docshots')
    app = QApplication.instance() or QApplication([])

    # As `warp.gui.launcher.main` does before building any window.
    from warp.style import apply_dark_style
    apply_dark_style(app)

    from warp.gui.launcher import LauncherWindow
    from warp.warp_importer import WarpImporter

    class _ShotLauncher(LauncherWindow):
        def _init_sync(self):
            pass

        def _install_desktop_entry(self):
            pass

        def _gc_fast_correction_sessions(self):
            pass

    taken = 0
    with tempfile.TemporaryDirectory(prefix='docshots-') as tmp:
        for fname, spec in manifest.items():
            shot = spec['shot']
            if only and shot not in only:
                continue
            src = args.examples / fname
            if not src.is_file():
                print(f'MISSING   {fname} — not in {args.examples}')
                continue
            build_dir = Path(tmp) / shot
            build_dir.mkdir()
            game = build_dir / fname
            pixelate_names(src, game, spec.get('blur', []))
            shutil.copyfile(game, args.out / f'{shot}-game.png')

            # 'stype' in the manifest: a type the reader has to set by hand
            # (Screen type dropdown, then Rerun Recognition) because WARP does
            # not detect that screen on its own. Applied the way that rerun
            # applies it — a per-file override, keyed by resolved path.
            overrides = ({str(game.resolve()): spec['stype']}
                         if spec.get('stype') else {})
            result = WarpImporter(build_type='',
                                  per_file_overrides=overrides or None
                                  ).process_folder(build_dir)

            def _window():
                win = _ShotLauncher()
                win.resize(*size)
                win._tabs.setCurrentIndex(win._warp_idx)
                win.show()
                # The folder WARP ran on, as an Open Folder… would leave it;
                # without it the window greys Auto-Detect Slots out.
                win._warp_win._last_folder = build_dir
                win._warp_win._results._overrides = dict(overrides)
                win._warp_win._on_finished(result)
                return win

            win = _window()
            _photograph(app, win, args.out / f'{shot}-warp.png')
            win.close()

            rv = None
            if spec.get('core'):
                win = _window()
                rv = win._warp_win._results
                # What "Open in WARP CORE" on a Results row emits.
                key = next(iter(rv._items_by_file))
                rv.open_in_warp_core.emit(key, list(rv._items_by_file[key]))
                _settle(app, 8)
                _photograph(app, win, args.out / f'{shot}-core.png')
                win.close()
            if spec.get('fast'):
                win = _window()
                rv = win._warp_win._results
                # What "Open in WARP Fast Correction Mode" emits
                # (ResultsView's context-menu handler): every file of the
                # result, with WARP's screen type for each.
                rv.open_in_warp_fast_corr.emit(
                    {k: list(v) for k, v in rv._items_by_file.items()},
                    dict(rv._stype_by_file))
                _settle(app, 8)
                _photograph(app, win, args.out / f'{shot}-fast.png')
                win.close()
            stype = next(iter(result.per_file_screen_type.values()), '')
            print(f'TAKEN     {shot}: {len(result.items)} items, screen type {stype!r}')
            taken += 1
    sandbox.cleanup()
    print(f'{taken} example(s) written to {args.out} — look at every picture before using it')
    if args.compare:
        stale = compare(args.out, args.compare)
        print(f'{stale} picture(s) in {args.compare} differ from this run')
    return 0


if __name__ == '__main__':
    sys.exit(main())
