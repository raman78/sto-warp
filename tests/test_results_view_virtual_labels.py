"""WARP's results tree names an empty or inactive slot the way WARP CORE does.

The importer reports such a slot under an internal marker (`__inactive__`,
`__empty__`). WARP CORE has always shown `[inactive slot]` / `[empty slot]`;
WARP's tree printed the marker itself. Both now read the shared table in
`warp.gui`.
"""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from warp.gui import VIRTUAL_COLOURS


@pytest.fixture
def view():
    app = QApplication.instance() or QApplication([])
    from warp.gui.results_view import ResultsView
    v = ResultsView()
    yield v
    v.close()


def _tree_rows(view, result):
    view.set_result(result)
    rows = {}
    top = view._tree
    for i in range(top.topLevelItemCount()):
        parent = top.topLevelItem(i)
        for j in range(parent.childCount()):
            child = parent.child(j)
            rows[child.text(2)] = child.foreground(2).color().name()
    return rows


def _result(name, origin=''):
    from warp.warp_importer import ImportResult, RecognisedItem
    item = RecognisedItem(slot='Boff Tactical', slot_index=3, name=name,
                          confidence=1.0, bbox=(0, 0, 10, 10))
    if origin:
        item.match_origin = origin
    return ImportResult(build_type='BOFFS', items=[item])


@pytest.mark.parametrize('marker,label', [
    ('__inactive__', '[inactive slot]'),
    ('__empty__', '[empty slot]'),
])
def test_a_virtual_slot_shows_its_label_not_the_marker(view, marker, label):
    rows = _tree_rows(view, _result(marker))
    assert label in rows, f'tree rows: {list(rows)}'
    assert marker not in rows


def test_a_virtual_slot_takes_the_shared_pending_colour(view):
    rows = _tree_rows(view, _result('__inactive__'))
    assert rows['[inactive slot]'] == VIRTUAL_COLOURS['__inactive__']['pending']


def test_a_slot_from_the_users_correction_keeps_the_tick(view):
    rows = _tree_rows(view, _result('__inactive__', origin='user'))
    assert rows['✓ [inactive slot]'] == VIRTUAL_COLOURS['__inactive__']['confirmed']


def test_a_real_item_is_shown_by_its_name(view):
    rows = _tree_rows(view, _result('Tactical Team'))
    assert 'Tactical Team' in rows


# ── one function names an item for every view ──────────────────────────────


def test_item_label_names_the_virtual_slots():
    from warp.gui import item_label
    assert item_label('__inactive__', confirmed=False) == (
        '[inactive slot]', VIRTUAL_COLOURS['__inactive__']['pending'])
    assert item_label('__empty__') == (
        '[empty slot]', VIRTUAL_COLOURS['__empty__']['confirmed'])


def test_item_label_leaves_a_real_item_and_no_name_alone():
    from warp.gui import item_label
    assert item_label('Tactical Team') == ('Tactical Team', None)
    assert item_label('') == ('', None)


def test_no_view_reads_the_label_table_past_item_label():
    """The tables are data for `item_label`; a view that reads them itself
    is a second implementation, and that is how WARP's tree drifted."""
    from pathlib import Path
    import warp
    root = Path(warp.__file__).parent
    offenders = []
    for path in root.rglob('*.py'):
        if path == root / 'gui' / '__init__.py':
            continue
        text = path.read_text(encoding='utf-8')
        for token in ('from warp.gui import VIRTUAL_LABELS',
                      'warp.gui.VIRTUAL_LABELS', 'virtual_colour('):
            if token in text:
                offenders.append(f'{path.relative_to(root)}: {token}')
    assert not offenders, offenders
