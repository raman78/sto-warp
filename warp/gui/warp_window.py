"""Standalone WARP recognition window.

Lightweight QMainWindow used as the entry point for `sto-warp gui`.
Replaces the SETS-coupled `warp/warp_dialog.py` — does not write into a
SETS build; instead it surfaces the `ImportResult` for inspection and
SETS-compatible export.

Flow:
  1. User picks one or more screenshots (or a folder).
  2. `RecognitionWorker` runs `WarpImporter.process_folder` off the UI
     thread; progress is forwarded to the status bar.
  3. Result populates the slot tree (one top-level row per slot, child
     rows per slot_index).
  4. Export to SETS JSON writes a SETS v3.0.0-compatible build file.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QLabel,
    QMainWindow, QMessageBox, QPushButton, QTabWidget,
    QToolBar, QWidget, QVBoxLayout,
)

from warp.gui.log_view import LogViewWidget
from warp.gui.progress_bar import (
    ProgressStrip, RecognitionPrepBar, StatusProgressBar)
from warp.gui.results_view import ResultsView
from warp.style import ACCENT, primary_btn_style, secondary_btn_style

from warp.ui_helpers import window_title
from warp.debug import log
from warp.warp_importer import (
    SCREENSHOT_EXTENSIONS, ImportResult, WarpImporter,
)

_SETTINGS_LAST_FILES_DIR  = 'warp/last_files_dir'
_SETTINGS_LAST_FOLDER_DIR = 'warp/last_folder_dir'
_SETTINGS_FORCE_BT_ON     = 'warp/force_build_type_on'
_SETTINGS_FORCE_BT_VALUE  = 'warp/force_build_type_value'
_SETTINGS_PIN_TOOLTIP     = 'warp/pin_tooltip'


def _restore_dir(key: str) -> str:
    s = QSettings()
    v = s.value(key)
    if isinstance(v, str) and v and Path(v).is_dir():
        return v
    return str(Path.home())


def _remember_dir(key: str, path: Path):
    QSettings().setValue(key, str(path))


BUILD_TYPES = (
    'SPACE_MIXED',
    'GROUND_MIXED',
    'SPACE',
    'GROUND',
    'BOFFS',
    'SPACE_BOFFS',
    'GROUND_BOFFS',
    'TRAITS',
    'SPACE_TRAITS',
    'GROUND_TRAITS',
    'SPEC',
)


class RecognitionWorker(QObject):
    """Runs `WarpImporter.process_folder` on a worker thread.

    The importer's per-image callback is wired into `progress` for the
    status bar. Final `ImportResult` is delivered via `finished`; any
    fatal exception via `failed`.
    """

    progress = Signal(int, int, str)   # done, total, current file name
    stage    = Signal(int, str)        # sub-stage pct (0-100) + label
    finished = Signal(object)          # ImportResult
    failed   = Signal(str)

    def __init__(self, folder: Path, build_type: str,
                 overrides: dict[str, str] | None = None):
        super().__init__()
        self._folder     = folder
        self._build_type = build_type
        self._overrides  = dict(overrides or {})
        self._cancelled  = False

    def cancel(self):
        """Mark the worker for cooperative cancellation. The next progress
        callback the importer fires will raise InterruptedError which run()
        translates into a `failed('Cancelled')` signal."""
        self._cancelled = True

    def _stage_cb(self, pct: int, label: str) -> None:
        if self._cancelled:
            raise InterruptedError('cancelled')
        self.stage.emit(pct, label)

    def run(self):
        from warp.debug import use_detection_channel
        # Pin this worker's detection writes to the WARP-side channel so
        # WARP CORE's Detection Logs tab stays clean.
        with use_detection_channel('detection'):
            try:
                importer = WarpImporter(
                    build_type=self._build_type,
                    progress_callback=self._stage_cb,
                    per_file_overrides=self._overrides or None,
                )
                result = importer.process_folder(
                    self._folder,
                    progress_cb=lambda done, total, name: self.progress.emit(done, total, name),
                )
            except InterruptedError:
                log.info('RecognitionWorker: cancelled by user')
                self.failed.emit('Cancelled')
                return
            except Exception as e:
                log.exception('RecognitionWorker failed')
                self.failed.emit(f'{type(e).__name__}: {e}')
                return
            self.finished.emit(result)


class WarpWindow(QMainWindow):
    # Emitted when the user kicks off a fresh detection run (single
    # screenshot or folder). Launcher uses it to wipe the live Detection
    # logs tab so each run starts on a clean slate.
    detection_started = Signal()

    # Emitted when the user picks "Open in WARP CORE" from a Results-row
    # context menu. Payload: (absolute screenshot path, list[RecognisedItem]).
    # The trainer uses the second arg to skip its own Auto-Detect and load
    # WARP's pending results directly for review/correction. Empty list ⇒
    # fall back to the trainer's normal (annotations-only) load path.
    open_in_warp_core = Signal(str, object)

    # Emitted when the user picks "Open in WARP Fast Correction Mode" —
    # batch handoff of every screenshot in the current result. Payload:
    # (items_by_file: dict[abs_path, list[RecognisedItem]],
    #  stype_by_file: dict[abs_path, str]). The trainer enters Fast
    # Correction Mode and loads them all at once.
    open_in_warp_fast_correction = Signal(dict, dict)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(window_title(
            'sto-warp', 'Star Trek Online screenshot recognition'))
        self.resize(1100, 700)

        self._result: ImportResult | None = None
        self._worker: RecognitionWorker | None = None
        self._thread: QThread | None = None
        # Launcher flips these via set_warp_core_handler / set_fast_correction_handler
        # when it wires the respective signals to the trainer. Standalone
        # `sto-warp gui` runs leave them False and the Results context menu
        # hides the corresponding handoff entries.
        self._has_warp_core_handler = False
        self._has_fast_correction_handler = False
        # Temp dir holds copies of single-file selections so we can reuse
        # the folder-oriented `process_folder` entry point cleanly.
        self._tmp_dir: tempfile.TemporaryDirectory | None = None
        # Last folder processed — remembered so the Preview "Rerun
        # Recognition" action can re-run against the same input with
        # per-file overrides applied.
        self._last_folder: Path | None = None
        # Background screen-type classifier — fires on Open Files / Open
        # Folder so the file list shows detected types without paying for
        # full slot recognition. Replaced by the Auto-Detect Slots run.
        self._stype_worker = None
        # Auto-Detect Slots is greyed out while the recognition warm-up runs
        # (`set_recognition_prep`); `_rerun_wanted` is what the rest of the
        # window asked for meanwhile, applied once the warm-up ends.
        self._recognition_preparing = False
        self._rerun_wanted = False

        self._setup_ui()

    # ── UI scaffolding ──────────────────────────────────────────────

    def _setup_ui(self):
        tb = QToolBar('Main', self)
        tb.setMovable(False)
        self.addToolBar(tb)

        self._open_files_btn = QPushButton('Open Screenshot…', self)
        self._open_files_btn.setStyleSheet(secondary_btn_style())
        self._open_files_btn.clicked.connect(self._on_open_files)
        tb.addWidget(self._open_files_btn)

        self._open_folder_btn = QPushButton('Open Folder…', self)
        self._open_folder_btn.setStyleSheet(secondary_btn_style())
        self._open_folder_btn.clicked.connect(self._on_open_folder)
        tb.addWidget(self._open_folder_btn)

        # Re-runs the last detection without re-opening the file picker.
        # Disabled until the user opens at least one screenshot/folder.
        self._rerun_btn = QPushButton('Auto-Detect Slots', self)
        self._rerun_btn.setStyleSheet(primary_btn_style())
        self._set_rerun_enabled(False)
        self._rerun_btn.clicked.connect(self._on_rerun_detection)
        tb.addWidget(self._rerun_btn)

        tb.addSeparator()

        # Force build type: when unchecked, every image in the folder is
        # classified independently by ML+OCR (AUTO mode). When checked, the
        # combo's value is forced on every image — same behavior as before.
        s = QSettings()
        force_on    = s.value(_SETTINGS_FORCE_BT_ON, False, type=bool)
        force_value = s.value(_SETTINGS_FORCE_BT_VALUE, 'SPACE_MIXED', type=str)

        self._force_bt_check = QCheckBox(' Force build type: ', self)
        self._force_bt_check.setToolTip(
            'Unchecked (default): each screenshot in the folder is classified '
            'independently by ML+OCR.\n'
            'Checked: every screenshot is processed as the selected type.'
        )
        self._force_bt_check.setChecked(force_on)
        self._force_bt_check.toggled.connect(self._on_force_bt_toggled)
        tb.addWidget(self._force_bt_check)

        self._build_combo = QComboBox(self)
        self._build_combo.addItems(BUILD_TYPES)
        if force_value in BUILD_TYPES:
            self._build_combo.setCurrentText(force_value)
        self._build_combo.setEnabled(force_on)
        self._build_combo.currentTextChanged.connect(
            lambda v: QSettings().setValue(_SETTINGS_FORCE_BT_VALUE, v))
        tb.addWidget(self._build_combo)

        tb.addSeparator()

        # View preference: keep the selected item's tooltip on the Results
        # canvas instead of only while hovering. Applied to the Results view
        # once it exists (built further down).
        self._chk_pin_tooltip = QCheckBox(' Pin tooltip on selection', self)
        self._chk_pin_tooltip.setToolTip(
            'Keep the selected item\'s tooltip on the canvas beside its bbox, '
            'instead of only while hovering. Hover tooltips keep working '
            'everywhere else.')
        self._chk_pin_tooltip.setChecked(
            s.value(_SETTINGS_PIN_TOOLTIP, False, type=bool))
        self._chk_pin_tooltip.toggled.connect(self._on_pin_tooltip_toggled)
        tb.addWidget(self._chk_pin_tooltip)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        # Ship banner — surfaces the three signals SETS needs (name, type,
        # tier) above everything else so the user can sanity-check the OCR
        # result at a glance before exporting. Kept permanently visible
        # (text cleared between runs) so the panel above the tabs always
        # reserves two text rows; otherwise toggling visibility makes the
        # tabs jump up and down between detections.
        self._ship_banner = QLabel('', central)
        f = self._ship_banner.font()
        f.setPointSizeF(f.pointSizeF() + 2.0)
        f.setBold(True)
        self._ship_banner.setFont(f)
        from PySide6.QtGui import QFontMetrics
        self._ship_banner.setMinimumHeight(QFontMetrics(f).height())
        layout.addWidget(self._ship_banner)

        self._summary_lbl = QLabel('Open a screenshot to begin.', central)
        self._summary_lbl.setMinimumHeight(
            QFontMetrics(self._summary_lbl.font()).height())
        layout.addWidget(self._summary_lbl)

        self._tabs = QTabWidget(central)

        self._results = ResultsView(self._tabs)
        self._results.rerun_requested.connect(self._on_rerun_requested)
        self._results.open_in_warp_core.connect(self.open_in_warp_core.emit)
        self._results.open_in_warp_fast_corr.connect(
            self.open_in_warp_fast_correction.emit)
        self._results.export_sets_requested.connect(self._on_export_sets_json)
        self._results.set_pin_tooltip(self._chk_pin_tooltip.isChecked())
        self._tabs.addTab(self._results, 'Results')

        # Detection logs are scoped to WARP's own runs — live-tails the
        # 'detection' channel and gets wiped at the start of every new run
        # (`detection_started` → clear_live) so the buffer reflects just
        # the current detection rather than accumulating across runs.
        self._log_view = LogViewWidget(channel='detection', parent=self._tabs)
        self._log_view.set_default_save_name_cb(self._suggest_log_save_stem)
        self._tabs.addTab(self._log_view, 'Detection Logs')
        self.detection_started.connect(self._log_view.clear_live)

        layout.addWidget(self._tabs, stretch=1)

        self.setCentralWidget(central)

        self._progress = StatusProgressBar(self)
        self._progress.cancel_requested.connect(self._on_cancel_requested)
        self._progress.mirror_messages(self.statusBar())
        self._prep_bar = RecognitionPrepBar(self)
        self._progress_strip = ProgressStrip(self, self._progress, self._prep_bar)
        self.statusBar().addPermanentWidget(self._progress_strip, 1)
        self.statusBar().showMessage(self._READY_TEXT)

    # ── Recognition warm-up ─────────────────────────────────────────

    _READY_TEXT = 'Ready.'

    def _set_rerun_enabled(self, enabled: bool) -> None:
        """Every enable of Auto-Detect Slots goes through here, so none can
        re-enable it while the warm-up still runs."""
        self._rerun_wanted = bool(enabled)
        self._rerun_btn.setEnabled(
            self._rerun_wanted and not self._recognition_preparing)
        self._rerun_btn.setToolTip(
            'Available once recognition is prepared.'
            if self._recognition_preparing else
            'Re-run detection on the most recently opened screenshot(s).')

    def set_recognition_prep(self, done: int, total: int, part: str) -> None:
        """Show the warm-up's progress (`SETSIconMatcher.warm_up`).

        A run started now would only wait for the warm-up, silently, so
        Auto-Detect Slots stays greyed out until the report with
        `done == total`. "Ready." is withdrawn meanwhile, and put back only if
        nothing else has taken the status line since.
        """
        preparing = self._prep_bar.report(done, total, part)
        sb = self.statusBar()
        if preparing and sb.currentMessage() == self._READY_TEXT:
            sb.clearMessage()
        elif not preparing and self._recognition_preparing and not sb.currentMessage():
            sb.showMessage(self._READY_TEXT)
        self._recognition_preparing = preparing
        self._set_rerun_enabled(self._rerun_wanted)
        self._results.set_rerun_blocked(preparing)

    # ── File picking ────────────────────────────────────────────────

    def _on_open_files(self):
        from warp.folder_picker import pick_files
        filters = tuple(f'*{e}' for e in sorted(SCREENSHOT_EXTENSIONS))
        files = pick_files(
            self,
            title='Open screenshot',
            start_dir=_restore_dir(_SETTINGS_LAST_FILES_DIR),
            image_filters=filters,
            multi=False,
        )
        if not files:
            return
        _remember_dir(_SETTINGS_LAST_FILES_DIR, files[0].parent)
        # Stage selections into a temp dir so the importer's folder
        # pipeline picks them up unchanged. Retire any previous staged
        # dir first — _cleanup_thread no longer touches it so a Rerun
        # can find it alive.
        self._release_tmp_dir()
        self._tmp_dir = tempfile.TemporaryDirectory(prefix='warp-gui-')
        staged = Path(self._tmp_dir.name)
        for f in files:
            try:
                (staged / Path(f).name).symlink_to(Path(f).resolve())
            except OSError:
                # Symlinks not supported (e.g. Windows w/o privilege) →
                # fall back to copy.
                import shutil
                shutil.copy2(f, staged / Path(f).name)
        self._stage_folder(staged)

    def _on_open_folder(self):
        from warp.folder_picker import pick_folder
        folder = pick_folder(
            self,
            title='Open screenshot folder',
            start_dir=_restore_dir(_SETTINGS_LAST_FOLDER_DIR),
        )
        if folder is None:
            return
        _remember_dir(_SETTINGS_LAST_FOLDER_DIR, folder)
        # No staged tempdir for direct folder open — but if a previous
        # single-file run left one around, retire it now.
        self._release_tmp_dir()
        self._stage_folder(folder)

    def _stage_folder(self, folder: Path):
        """Remember the folder, list the screenshots and run a quick
        screen-type classification pass — but do NOT run full recognition.

        Mirrors WARP CORE's folder-open behavior: the user sees the
        loaded files immediately, each annotated with its detected screen
        type as the background classifier produces results. Full slot
        recognition stays behind the "Auto-Detect Slots" toolbar button.
        """
        self._cancel_stype_worker()
        self._last_folder = folder
        self._result = None
        self._ship_banner.clear()
        self._results.set_export_enabled(False)

        paths = sorted(
            (p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() in SCREENSHOT_EXTENSIONS),
            key=lambda p: p.name.lower()
        ) if folder.is_dir() else []

        self._results.preload_files(paths)

        n = len(paths)
        self._summary_lbl.setText(
            f'{n} screenshot{"" if n == 1 else "s"} loaded — '
            f'press "Auto-Detect Slots" to run recognition.')
        self.statusBar().showMessage(
            f'Loaded {folder} — classifying screen types…' if n else
            f'Loaded {folder}.')
        self._set_rerun_enabled(n > 0)

        if paths:
            self._start_screen_type_detection(paths)

    def _start_screen_type_detection(self, paths: list[Path]) -> None:
        from warp import userdata
        from warp.trainer.workers import ScreenTypeDetectorWorker
        # Show progress + Cancel and lock the toolbar so the user can't kick
        # off Auto-Detect Slots mid-classification (the recognition pipeline
        # depends on the screen type result for each image).
        self._progress.start(determinate=True, maximum=max(1, len(paths)))
        self._set_controls_enabled(False)
        self._stype_worker = ScreenTypeDetectorWorker(
            paths, models_dir=userdata.models_dir(), parent=self,
        )
        self._stype_worker.progress.connect(self._on_stype_progress)
        self._stype_worker.finished.connect(self._on_stype_finished)
        self._stype_worker.start()

    def _on_stype_progress(self, idx: int, total: int, filename: str,
                           stype: str, conf: float):
        # filename is just the basename — resolve against the folder.
        if self._last_folder is None:
            return
        src = self._last_folder / filename
        self._results.update_file_screen_type(src, stype)
        self._progress.set_progress(idx)
        self.statusBar().showMessage(
            f'Classifying [{idx}/{total}] {filename} → {stype}')

    def _on_stype_finished(self, results: dict):
        # Drop stale finished signals from a worker we've already replaced
        # (happens when the user opens a new folder mid-classification).
        if (self.sender() is not self._stype_worker
                and self._stype_worker is not None):
            return
        self._stype_worker = None
        self._progress.finish()
        self._set_controls_enabled(True)
        n = len(results)
        if self._last_folder is not None:
            self.statusBar().showMessage(
                f'{n} screenshot{"" if n == 1 else "s"} classified — '
                f'press Auto-Detect Slots to run recognition.')

    def _cancel_stype_worker(self) -> None:
        w = self._stype_worker
        if w is None:
            return
        try:
            w.requestInterruption()
            w.wait(2000)
        except Exception:
            pass
        self._stype_worker = None

    # ── Pipeline plumbing ───────────────────────────────────────────

    def _run_against(self, folder: Path,
                     overrides: dict[str, str] | None = None,
                     focus_preview: bool = True):
        if self._thread is not None:
            QMessageBox.information(self, 'Busy',
                                    'A recognition run is already in progress.')
            return

        self.detection_started.emit()
        # Keep the previous Results visible during the run — the tree is
        # cleared and rebuilt by `_populate_tree` only when the new result
        # arrives. Mirrors the WARP CORE review-panel fix (commit 513d87a)
        # so the user doesn't see an empty pane flash mid-detection.
        # Preserve Results' per-file overrides across re-runs so the user
        # doesn't have to re-pick them; the dropdown state is what drives
        # the next Rerun. Only clear on a fresh folder open.
        if overrides is None:
            self._results.clear()
        elif focus_preview:
            self._tabs.setCurrentWidget(self._results)
        self._result = None
        self._ship_banner.clear()
        self._results.set_export_enabled(False)
        self._summary_lbl.clear()
        self._progress.start(determinate=True, maximum=100)
        self._set_controls_enabled(False)
        self._last_folder = folder

        self._thread = QThread(self)
        # AUTO mode = empty string; importer derives per-image build_type
        # from ML+OCR. Forced mode = combo's current text.
        forced_bt = (self._build_combo.currentText()
                     if self._force_bt_check.isChecked() else '')
        self._worker = RecognitionWorker(folder, forced_bt, overrides)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.stage.connect(self._on_stage)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.start()

    def _on_progress(self, done: int, total: int, name: str):
        # Per-image notification — only refresh the status text. The actual
        # progress bar is driven by the sub-stage signal below, which moves
        # smoothly through OCR / classify / layout / per-slot matching
        # within the per-image window so single-image runs don't jump 0→100%.
        self.statusBar().showMessage(f'[{done + 1}/{total}] {name}')

    def _on_stage(self, pct: int, label: str):
        self._progress.set_progress(pct)
        self.statusBar().showMessage(label)

    def _on_cancel_requested(self):
        # Two workers share the same progress + Cancel chrome; the trainer
        # never runs both concurrently, so checking each in turn is enough.
        if self._stype_worker is not None and self._stype_worker.isRunning():
            self._stype_worker.requestInterruption()
            self._progress.set_cancel_enabled(False)
            self.statusBar().showMessage('Cancelling screen-type detection…')
            return
        if self._worker is not None:
            self._worker.cancel()
            self._progress.set_cancel_enabled(False)
            self.statusBar().showMessage('Cancelling…')

    def _on_finished(self, result: ImportResult):
        self._result = result
        self._results.set_result(result)
        self._progress.finish()
        self._set_ship_banner(result)
        msg = f'{len(result.items)} items recognised'
        skill_msg = self._skill_summary(result)
        if skill_msg:
            msg += '  ·  ' + skill_msg
        warn_msg = self._skill_dup_warning(result)
        err_msg = f'{len(result.errors)} error(s)' if result.errors else ''
        self._summary_lbl.setText(
            self._compose_summary(msg, warn_msg, err_msg))
        self.statusBar().showMessage('Done.')
        self._results.set_export_enabled(True)
        self._set_controls_enabled(True)

    def set_external_result(self, result: ImportResult) -> None:
        """Install an ImportResult produced outside WARP (e.g. WARP CORE
        "Send to WARP" handoff) into the WARP UI.

        Mirrors `_on_finished` minus the progress/worker bookkeeping:
        populates the Results view, ship banner, summary, and enables the
        SETS-build export so the user can hit "Export" without re-running
        detection.
        """
        self._result = result
        self._results.set_result(result)
        self._set_ship_banner(result)
        msg = f'{len(result.items)} items recognised (from WARP CORE)'
        if result.errors:
            msg += f'  ·  {len(result.errors)} error(s)'
        self._summary_lbl.setText(msg)
        self.statusBar().showMessage('Loaded from WARP CORE.')
        self._results.set_export_enabled(True)
        self._set_controls_enabled(True)

    def _set_ship_banner(self, result: ImportResult):
        bits = []
        if result.ship_name:
            bits.append(result.ship_name)
        if result.ship_type:
            bits.append(result.ship_type)
        if result.ship_tier:
            bits.append(result.ship_tier)
        if bits:
            self._ship_banner.setText('   ·   '.join(bits))
            self._ship_banner.setVisible(True)
        else:
            self._ship_banner.setText('(no ship info recognised)')
            self._ship_banner.setVisible(True)

    def _on_failed(self, err: str):
        self._progress.finish()
        self._ship_banner.clear()
        if err == 'Cancelled':
            self._summary_lbl.setText('Recognition cancelled.')
            self.statusBar().showMessage('Cancelled.')
        else:
            self._summary_lbl.setText(f'Recognition failed: {err}')
            self.statusBar().showMessage('Failed.')
        self._set_controls_enabled(True)
        if err != 'Cancelled':
            QMessageBox.critical(self, 'Recognition failed', err)

    def _cleanup_thread(self):
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = None
        self._worker = None
        # Note: we do NOT clean up self._tmp_dir here. The Preview tab can
        # request a Rerun against the same staged folder; the tempdir is
        # retired the next time the user opens a new screenshot/folder
        # (see _release_tmp_dir).

    def _release_tmp_dir(self):
        if self._tmp_dir is not None:
            try:
                self._tmp_dir.cleanup()
            except OSError:
                pass
            self._tmp_dir = None

    def _on_rerun_requested(self, overrides: dict):
        # Preview asked for a re-run with per-file build_type overrides.
        # We point the importer at the same folder we used last time. For
        # single-file selections that folder is the staged tempdir, which
        # is still alive because we delay its cleanup until the next open
        # action (see _on_open_files).
        if not self._last_folder or not self._last_folder.is_dir():
            QMessageBox.warning(
                self, 'Cannot rerun',
                'The original screenshot folder is no longer available. '
                'Re-open the screenshots and try again.')
            return
        self._run_against(self._last_folder, overrides=overrides)

    def _on_rerun_detection(self):
        # Toolbar "Auto-Detect Slots" — re-run the last detection without
        # opening the picker again and without jumping the user to a
        # different tab. No per-file overrides; the AUTO mode /
        # force-build-type toggle still applies.
        if not self._last_folder or not self._last_folder.is_dir():
            QMessageBox.warning(
                self, 'Cannot rerun',
                'The original screenshot folder is no longer available. '
                'Re-open the screenshots and try again.')
            return
        self._run_against(self._last_folder, overrides={},
                          focus_preview=False)

    def _on_force_bt_toggled(self, checked: bool):
        self._build_combo.setEnabled(checked)
        QSettings().setValue(_SETTINGS_FORCE_BT_ON, checked)

    def _on_pin_tooltip_toggled(self, checked: bool):
        QSettings().setValue(_SETTINGS_PIN_TOOLTIP, checked)
        self._results.set_pin_tooltip(checked)

    def _set_controls_enabled(self, enabled: bool):
        self._open_files_btn.setEnabled(enabled)
        self._open_folder_btn.setEnabled(enabled)
        # Rerun only makes sense once a folder has been opened at least
        # once — keep it gated on `_last_folder` even when controls are
        # re-enabled after a run completes.
        self._set_rerun_enabled(
            enabled and self._last_folder is not None
            and self._last_folder.is_dir())
        self._force_bt_check.setEnabled(enabled)
        # The combo only takes input when the checkbox is on AND we're idle.
        self._build_combo.setEnabled(enabled and self._force_bt_check.isChecked())

    # ── Handler advertisement (launcher wires these on init) ────────

    def set_warp_core_handler(self, has: bool) -> None:
        self._has_warp_core_handler = bool(has)
        self._results.set_warp_core_handler(has)

    def set_fast_correction_handler(self, has: bool) -> None:
        self._has_fast_correction_handler = bool(has)
        self._results.set_fast_correction_handler(has)

    # ── Detection Logs save-name suggestion ─────────────────────────

    def _suggest_log_save_stem(self) -> str:
        """Default 'Save As' name for the Detection Logs tab.

        Uses the currently-displayed file in the Results view plus its
        detected build family (SPACE / GROUND) when known, suffixed with
        the date — e.g. `Screenshot_2024-01-15_120000_12345_space_20260521`.
        Falls back to a plain timestamped stem when nothing is loaded.
        """
        import datetime
        date = datetime.datetime.now().strftime('%Y%m%d')
        try:
            src = self._results.current_file()
            if src:
                stem = Path(src).stem
                bt = (self._results.current_build_type() or '').upper()
                fam = ''
                if bt.startswith('SPACE'):
                    fam = '_space'
                elif bt.startswith('GROUND'):
                    fam = '_ground'
                return f'{stem}{fam}_{date}'
        except Exception:
            pass
        return f'detection_{date}'

    @staticmethod
    def _skill_summary(result: ImportResult) -> str:
        """One-line recap of recognised skill trees (skills carry no items, so
        the Results tree stays empty for skill screens — this is the only
        on-screen confirmation before export)."""
        from warp.recognition.skill_grid import skills_from_files
        sk = skills_from_files(getattr(result, 'per_file_screen_type', {}) or {})
        parts = []
        if 'space_skills' in sk:
            s = sk['space_skills']
            parts.append('Space skills eng %d/sci %d/tac %d ON'
                         % tuple(sum(s[c]) for c in ('eng', 'sci', 'tac')))
        if 'ground_skills' in sk:
            parts.append('Ground skills ON/tree %s'
                         % [sum(t) for t in sk['ground_skills']])
        return '  ·  '.join(parts)

    @staticmethod
    def _skill_dup_warning(result: ImportResult) -> str:
        """Warn when the folder holds more than one skill screen for the same
        environment. `skills_from_files` keeps only the first space and first
        ground tree (filename order) and silently drops the rest, so surface
        that the extra captures were ignored — otherwise the wrong tree can end
        up in the export with no on-screen hint."""
        from warp.recognition.skill_grid import skill_env_counts
        counts = skill_env_counts(getattr(result, 'per_file_screen_type', {}) or {})
        dupes = [f'{counts[env]} {env}' for env in ('space', 'ground')
                 if counts.get(env, 0) > 1]
        if not dupes:
            return ''
        return '⚠ ' + ', '.join(dupes) + ' skill screens — only the first used'

    @staticmethod
    def _compose_summary(base: str, warn: str, err: str) -> str:
        """Build the summary-line text. When there is a duplicate-skill warning
        it is rendered as a gold badge (rich text) so it stands out from the
        neutral recap — matching the heavy-action buttons. With no warning the
        line stays plain text."""
        if not warn:
            return base + (f'  ·  {err}' if err else '')
        import html
        badge = (
            f'<span style="background:{ACCENT};color:#1a1a1a;'
            f'padding:1px 6px;border-radius:3px;font-weight:bold;">'
            f'{html.escape(warn)}</span>'
        )
        parts = [html.escape(base), badge]
        if err:
            parts.append(html.escape(err))
        return '  ·  '.join(parts)

    # ── Export ──────────────────────────────────────────────────────

    def _on_export_sets_json(self):
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export SETS build JSON',
            str(Path.home() / 'warp_sets_build.json'),
            'JSON (*.json);;All files (*)',
        )
        if not path:
            return
        try:
            from warp.build_writer import build_from_result
            from warp.sets_export import write_sets_build
            from warp.data.cargo import cache_view
            from warp.recognition.skill_grid import skills_from_files
            cache = cache_view()
            build, report = build_from_result(self._result, cache=cache)
            # Skill screens carry no items, so the pipeline skips them — fold
            # any recognised skill trees into the build here (space_skills /
            # ground_skills), keyed off the classifier's per-file screen type.
            build.update(skills_from_files(
                getattr(self._result, 'per_file_screen_type', {}) or {}))
            violations = []
            write_sets_build(build, path, cache=cache, report_to=violations)
        except Exception as e:
            log.exception('SETS export failed')
            QMessageBox.critical(self, 'Export failed', f'{type(e).__name__}: {e}')
            return
        msg = (f'SETS build → {path}  ·  '
               f'ship={report.ship or "—"}  '
               f'eq={report.n_equipment}  traits={report.n_traits}  '
               f'boff_ab={report.n_boff_abilities}')
        if report.unmatched_items:
            msg += f'  ·  {report.unmatched_items} unmatched'
        if report.unsettled_items:
            msg += (f'  ·  {report.unsettled_items} left out — equipment rows whose type '
                    f'is a guess or Unknown; settle them in Fast Correction')
        if report.boff_left_out:
            msg += (f'  ·  {len(report.boff_left_out)} BOFF abilities left out — no free '
                    f'slot in their seat: {", ".join(report.boff_left_out)}')
        if violations:
            msg += f'  ·  ⚠ SETS schema: {len(violations)} warnings'
            self._offer_schema_issue(violations, report)
        self.statusBar().showMessage(msg)

    def _offer_schema_issue(self, violations: list, report) -> None:
        """Tell the user the file may not survive SETS, offer to report it.

        The file is already written — SETS will load it, just possibly
        without the offending entries. Nothing leaves the machine here:
        `issue_url` only builds a link, and GitHub shows the pre-filled
        form for the user to submit (or discard).

        Two different messages, because two different things are wrong.
        `not_in_sets` means the item exists in the game and WARP read it
        correctly, and SETS still cannot place it — either no cargo table
        stores it or SETS's loader passes the row over. Neither is closable
        by a bug report here, so that case gets an explanation and no report
        button; `upstream_gaps` keeps the tally that makes the case upstream.
        `rank_below_cargo` is the same kind: the game shows a ground ability
        in a slot below the rank cargo gives it, so the wiki's data is what
        needs correcting. Anything else is a build WARP wrote incorrectly,
        which is worth reporting.
        """
        from warp.sets_schema import UPSTREAM_RULES, errors, issue_url, summarise
        from warp import __version__

        upstream = [v for v in violations if v.rule in UPSTREAM_RULES]
        ours = [v for v in violations if v.rule not in UPSTREAM_RULES]
        dropped = [v for v in upstream if v.rule == 'not_in_sets']
        early = [v for v in upstream if v.rule == 'rank_below_cargo']

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle('SETS schema warnings')
        if ours:
            box.setText(
                f'The exported build breaks the SETS format contract in '
                f'{len(ours)} place(s), {len(errors(ours))} of which '
                f'SETS resolves by silently dropping the entry.\n\n'
                f'The file was written — this is a WARP bug worth reporting.')
        else:
            parts = []
            if dropped:
                names = ', '.join(sorted({v.got.split(" (")[0].strip("'")
                                          for v in dropped})[:3])
                parts.append(
                    f'SETS will drop {len(dropped)} item(s) from this build on '
                    f'import:\n\n'
                    f'{names}{"…" if len(dropped) > 3 else ""}\n\n'
                    f'WARP recognised them correctly and the exported file is '
                    f'correct — SETS is unable to place them. They are counted so '
                    f'the case for adding them can be made upstream.')
            if early:
                names = ', '.join(sorted({v.expected.split(' unlocks')[0].rsplit(' ', 1)[0]
                                          for v in early})[:3])
                parts.append(
                    f'{len(early)} ground ability slot(s) sit lower than the wiki '
                    f'says the ability unlocks:\n\n'
                    f'{names}{"…" if len(early) > 3 else ""}\n\n'
                    f'The game allows it — WARP read the slot from your '
                    f'screenshot, and the file is correct. SETS reads the same '
                    f'wiki data, so its picker will not offer the ability in that '
                    f'slot, but the build loads with it in place.')
            box.setText('\n\n'.join(parts))
        box.setDetailedText('\n'.join(str(v) for v in violations))
        report_btn = (box.addButton('Report on GitHub',
                                    QMessageBox.ButtonRole.ActionRole)
                      if ours else None)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()

        if report_btn is not None and box.clickedButton() is report_btn:
            url = issue_url(ours, {
                'sto-warp': __version__,
                'ship': report.ship or '—',
                'summary': summarise(ours, limit=3),
            })
            QDesktopServices.openUrl(QUrl(url))


def main(argv: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(argv or sys.argv)
    win = WarpWindow()
    win.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
