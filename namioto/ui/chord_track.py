# SPDX-License-Identifier: AGPL-3.0-only
"""A chord lane sharing the piano roll's time axis and a preview for harmony analysis."""

from __future__ import annotations

import math
from dataclasses import replace

from PySide6.QtCore import QPointF, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from namioto.analysis.harmony import Result, analyse_notes, analyse_spectrum
from namioto.channels import audible
from namioto.harmony import KEYS, Chord
from namioto.i18n import tr
from namioto.ui import theme
from namioto.ui.roll import PianoRollView
from namioto.ui.text import format_time
from namioto.ui.viewport import ViewportStrip


def key_label(key: str) -> str:
    if not key:
        return tr("Unset")
    return tr("{root} minor", root=key[:-1]) if key.endswith("m") else tr("{root} major", root=key)


class HarmonyDialog(QDialog):
    """Review the proposed chords and key before applying either in one undo step."""

    def __init__(self, view: PianoRollView, selection: tuple[float, float] | None, parent=None):
        super().__init__(parent)
        self.view = view
        self.selection = selection
        self.setWindowTitle(tr("Analyse Chords and Key…"))
        self.resize(560, 490)
        self.source = QComboBox()
        audible_channels = set(audible(view.channels)) - {9}
        self.notes = [n for n in view.document.notes if n.channel in audible_channels]
        self.spectrum = view.spectrum.spectrum if view.spectrum is not None else None
        if self.notes:
            self.source.addItem(tr("Audible MIDI channels (excluding drums)"), "midi")
        if self.spectrum is not None:
            self.source.addItem(tr("Displayed audio spectrum"), "spectrum")
        self.scope = QComboBox()
        if selection is not None:
            a, b = selection
            self.scope.addItem(tr("Selection  {start} – {end}", start=format_time(a), end=format_time(b)), True)
        self.scope.addItem(tr("Whole song"), False)
        self.division = QComboBox()
        for label, value in (("One beat", "beat"), ("Half bar", "half_bar"), ("One bar", "bar")):
            self.division.addItem(tr(label), value)
        self.division.setCurrentIndex(1)
        self.inversions = QCheckBox(tr("Show bass notes for inversions"))
        options = QFormLayout()
        options.addRow(tr("Source"), self.source)
        options.addRow(tr("Range"), self.scope)
        options.addRow(tr("Chord interval"), self.division)
        options.addRow("", self.inversions)
        self.analyse_button = QPushButton(tr("Analyse"))
        self.analyse_button.setEnabled(bool(self.source.count()))
        self.analyse_button.clicked.connect(self.analyse)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.preview = QTableWidget(0, 3)
        self.preview.setHorizontalHeaderLabels([tr("Start time"), tr("End time"), tr("Chord")])
        self.preview.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.preview.setAlternatingRowColors(True)
        self.preview.verticalHeader().hide()
        self.preview.cellDoubleClicked.connect(self._seek)
        self.apply_chords = QCheckBox(tr("Replace chords in range"))
        self.apply_key = QCheckBox(tr("Set project key"))
        self.key_box = QComboBox()
        for key in KEYS:
            self.key_box.addItem(key_label(key), key)
        self.apply_key.toggled.connect(self.key_box.setEnabled)
        self.apply_chords.toggled.connect(self._sync_apply)
        self.apply_key.toggled.connect(self._sync_apply)
        choices = QHBoxLayout()
        choices.addWidget(self.apply_chords)
        choices.addStretch(1)
        choices.addWidget(self.apply_key)
        choices.addWidget(self.key_box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        self.apply_button = buttons.addButton(tr("Apply"), QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_button.clicked.connect(self._apply)
        buttons.addButton(self.analyse_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.analyse_button.setDefault(True)
        layout = QVBoxLayout(self)
        layout.addLayout(options)
        layout.addWidget(self.summary)
        layout.addWidget(self.preview, 1)
        layout.addLayout(choices)
        layout.addWidget(buttons)
        for box in (self.source, self.scope, self.division):
            box.currentIndexChanged.connect(self._invalidate)
        self.inversions.toggled.connect(self._invalidate)
        view.spectrum_changed.connect(self._spectrum_changed)
        view.tempo_changed.connect(self._invalidate)
        self._invalidate()

    def _spectrum_changed(self) -> None:
        """Audio analysis can finish while this dialog is open."""
        self.spectrum = self.view.spectrum.spectrum if self.view.spectrum is not None else None
        index = self.source.findData("spectrum")
        if self.spectrum is None and index >= 0:
            self.source.removeItem(index)
        elif self.spectrum is not None and index < 0:
            self.source.addItem(tr("Displayed audio spectrum"), "spectrum")
        self.analyse_button.setEnabled(bool(self.source.count()))
        if self.source.currentData() != "midi":
            self._invalidate()

    def _invalidate(self) -> None:
        self.result_data = Result()
        self.preview.setRowCount(0)
        self.summary.setText(
            tr("Analyse to preview chords and possible keys.")
            if self.source.count()
            else tr("Add pitched MIDI notes or wait for the audio spectrum.")
        )
        for check in (self.apply_chords, self.apply_key):
            check.setChecked(False)
            check.setEnabled(False)
        self.key_box.setEnabled(False)
        self.apply_button.setEnabled(False)

    def _sync_apply(self) -> None:
        self.apply_button.setEnabled(self.apply_chords.isChecked() or self.apply_key.isChecked())

    def _seek(self, row: int, column: int) -> None:
        self.view.seek_requested.emit(self.view.to_seconds(self.result_data.chords[row].start))

    def analyse(self) -> None:
        self._invalidate()
        if not self.source.count():
            return
        view = self.view
        span = self.selection if self.scope.currentData() else None
        self.bounds = (view.to_beats(span[0]), view.to_beats(span[1])) if span else None
        options = {
            "meter": view.meter_map,
            "division": self.division.currentData(),
            "offset": view.offset_beats,
            "span": self.bounds,
            "inversions": self.inversions.isChecked(),
        }
        try:
            if self.source.currentData() == "midi":
                result = analyse_notes(self.notes, **options)
            elif self.spectrum is not None:
                result = analyse_spectrum(self.spectrum, view.tempo, **options)
            else:
                return
        except ValueError:
            self.summary.setText(tr("Choose a shorter passage or a larger chord interval."))
            return
        self.result_data = result
        self.preview.setRowCount(len(result.chords))
        for row, chord in enumerate(result.chords):
            labels = (format_time(view.to_seconds(chord.start)), format_time(view.to_seconds(chord.end)), chord.symbol)
            for column, label in enumerate(labels):
                self.preview.setItem(row, column, QTableWidgetItem(label))
        if result.keys:
            names = "  ·  ".join(key_label(item.key) for item in result.keys)
            self.summary.setText(tr("Likely keys, best match first • {keys}", keys=names))
            self.key_box.setCurrentIndex(self.key_box.findData(result.keys[0].key))
        else:
            self.summary.setText(tr("No reliable key found."))
        self.apply_chords.setEnabled(bool(result.chords))
        self.apply_chords.setChecked(bool(result.chords))
        self.apply_key.setEnabled(bool(result.keys))
        self.apply_key.setChecked(bool(result.keys) and span is None)
        if not result.keys and not result.chords:
            self.summary.setText(
                tr("Too little tonal information in this range. Try another source or a longer range.")
            )

    def _apply(self) -> None:
        harmony = self.view.harmony
        if self.apply_chords.isChecked() and self.result_data.chords:
            if self.bounds is None:
                harmony = replace(harmony, chords=self.result_data.chords)
            else:
                harmony = harmony.replace_range(*self.bounds, self.result_data.chords)
        if self.apply_key.isChecked():
            harmony = replace(harmony, key=self.key_box.currentData())
        self.view.edit_harmony(harmony, "Analyse chords and key")
        self.accept()


class ChordDialog(QDialog):
    def __init__(self, chord: Chord, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Edit chord"))
        self.others = tuple(c for c in parent.view.harmony.chords if c != chord) if parent is not None else ()
        self.warning = QLabel(tr("Chords cannot overlap."))
        self.symbol = QLineEdit(chord.symbol)
        self.symbol.setPlaceholderText("Cmaj7, Dm, G7/B …")
        self.symbol.setMaxLength(64)
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for box, beat in ((self.start, chord.start), (self.end, chord.end)):
            box.setDecimals(6)
            box.setRange(0, max(1e7, chord.end))
            box.setSingleStep(0.25)
            box.setValue(beat)
        layout = QFormLayout(self)
        layout.addRow(tr("Chord"), self.symbol)
        layout.addRow(tr("Start beat"), self.start)
        layout.addRow(tr("End beat"), self.end)
        layout.addRow(self.warning)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.symbol.textChanged.connect(self._validate)
        self.start.valueChanged.connect(self._validate)
        self.end.valueChanged.connect(self._validate)
        self.symbol.selectAll()
        self._validate()

    def _validate(self) -> None:
        start, end = self.start.value(), self.end.value()
        overlaps = any(c.start < end - 5e-7 and c.end > start + 5e-7 for c in self.others)
        self.warning.setVisible(overlaps)
        self.ok.setEnabled(bool(self.symbol.text().strip()) and start < end and not overlaps)


class ChordTrack(ViewportStrip):
    """Time-aligned, draggable labels. Moving a chord cannot overwrite its neighbours."""

    view: PianoRollView
    analyse_requested = Signal()

    def __init__(self, view: PianoRollView):
        super().__init__(view)
        self.setFixedHeight(28)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.selected: Chord | None = None
        self._press: int | None = None
        self._edge = ""
        self._preview: Chord | None = None
        view.view_changed.connect(self.update)
        view.harmony_changed.connect(self._refresh)
        view.playhead_column_changed.connect(self._update_column)

    def _refresh(self) -> None:
        self._press = self._preview = self.selected = None
        self.update()

    def _update_column(self, x: int) -> None:
        if self.isVisible():
            self.update(self.origin().x() + x - 2, 0, 5, self.height())

    def _beat(self, x: int) -> float:
        return max(0.0, (x - self._x(0.0)) / self.view.pixels_per_beat())

    def _x(self, beat: float) -> int:
        return self.origin().x() + self.view.mapFromScene(QPointF(beat, 0)).x()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        colors = theme.canvas()
        painter.fillRect(self.rect(), colors.panel)
        left = self.origin().x()
        painter.setPen(colors.text)
        key = self.view.harmony.key
        label = key_label(key) if key else tr("Chords")
        if painter.fontMetrics().horizontalAdvance(label) > left - 5:
            label = key or tr("Chords")
        painter.drawText(QRect(0, 0, left, self.height()), Qt.AlignmentFlag.AlignCenter, label)
        right = left + self.view.viewport().width()
        painter.setClipRect(QRect(left, 0, right - left, self.height()))
        painter.fillRect(left, 0, right - left, self.height(), colors.background)
        if not self.view.harmony.chords:
            painter.drawText(left + 7, 18, tr("Double-click to add a chord. Right-click for analysis."))
        start = self._beat(event.rect().left() - 2)
        end = self._beat(event.rect().right() + 2)
        for chord in self.view.harmony.chords:
            block = self._preview if chord == self.selected and self._preview else chord
            if block.end < start or block.start > end:
                continue
            x = max(left, self._x(block.start))
            width = min(right, self._x(block.end)) - x
            rect = QRect(x, 2, max(1, width - 1), self.height() - 4)
            color = QColor(self.palette().highlight().color())
            color.setAlpha(105 if chord == self.selected else 42)
            painter.fillRect(rect, color)
            painter.setPen(QPen(colors.grid_bar, 1))
            painter.drawLine(x, rect.top(), x, rect.bottom())
            painter.setPen(colors.text)
            if width > 12:
                text = painter.fontMetrics().elidedText(block.symbol, Qt.TextElideMode.ElideRight, width - 9)
                painter.drawText(rect.adjusted(6, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter, text)
        if self.view.playhead is not None:
            x = self._x(self.view.to_beats(self.view.playhead))
            painter.setPen(colors.playhead)
            painter.drawLine(x, 0, x, self.height())
        painter.end()

    def set_key(self) -> None:
        keys = ("", *KEYS)
        labels = [key_label(key) for key in keys]
        label, ok = QInputDialog.getItem(
            self, tr("Project key"), tr("Key"), labels, keys.index(self.view.harmony.key), False
        )
        if ok:
            self.view.edit_harmony(replace(self.view.harmony, key=keys[labels.index(label)]), "Set project key")

    def _edit(self, beat: float, old: Chord | None) -> None:
        start = max(0.0, self.view._snap_beats(beat))
        harmony = self.view.harmony
        if old is None:
            next_start = next((c.start for c in harmony.chords if c.start > beat), math.inf)
            previous = max((c.end for c in harmony.chords if c.end <= beat), default=0.0)
            start = max(previous, start)
            if start >= next_start:
                start = max(previous, next_start - self.view.snap)
            end = min(next_start, start + self.view.meter_map.beats_per_bar_at(start - self.view.offset_beats))
            initial = Chord(start, end, "C")
        else:
            initial = old
        dialog = ChordDialog(initial, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        a, b = dialog.start.value(), dialog.end.value()
        if abs(a - initial.start) < 1e-6:
            a = initial.start
        if abs(b - initial.end) < 1e-6:
            b = initial.end
        if a < b and dialog.symbol.text().strip():
            self._commit(old, Chord(a, b, dialog.symbol.text()))

    def _commit(self, old: Chord | None, chord: Chord) -> None:
        others = tuple(item for item in self.view.harmony.chords if item != old)
        if any(c.start < chord.end and c.end > chord.start for c in others):
            self.setToolTip(tr("Chords cannot overlap."))
            return
        updated = replace(self.view.harmony, chords=tuple(sorted((*others, chord))))
        self.view.edit_harmony(updated, "Edit chord")
        self.selected = chord
        self.update()

    def split_at(self, beat: float) -> bool:
        track = self.view.harmony
        chord = track.at(beat)
        point = self.view._snap_beats(beat)
        if chord is None or not chord.start < beat < chord.end or not chord.start < point < chord.end:
            return False
        left, right = replace(chord, end=point), replace(chord, start=point)
        updated = track.replace_range(chord.start, chord.end, (left, right))
        if not self.view.edit_harmony(updated, "Split chord"):
            return False
        self.selected = right
        self.update()
        return True

    def delete_selected(self) -> None:
        if self.selected is not None:
            track = self.view.harmony
            self.view.edit_harmony(track.replace_range(self.selected.start, self.selected.end), "Delete chord")

    def contextMenuEvent(self, event) -> None:
        beat = self._beat(event.pos().x())
        item = self.view.harmony.at(beat) if event.pos().x() >= self.origin().x() else None
        menu = QMenu(self)
        edit = menu.addAction(tr("Edit chord") if item else tr("Add chord"))
        split = menu.addAction(tr("Split chord here"))
        split.setEnabled(
            item is not None and item.start < beat < item.end and item.start < self.view._snap_beats(beat) < item.end
        )
        delete = menu.addAction(tr("Delete"))
        delete.setEnabled(item is not None)
        menu.addSeparator()
        key = menu.addAction(tr("Project key"))
        analyse = menu.addAction(tr("Analyse Chords and Key…"))
        chosen = menu.exec(event.globalPos())
        if chosen is edit:
            self._edit(beat, item)
        elif chosen is split:
            self.split_at(beat)
        elif chosen is delete:
            self.selected = item
            self.delete_selected()
        elif chosen is key:
            self.set_key()
        elif chosen is analyse:
            self.analyse_requested.emit()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._press = None
        if event.position().x() < self.origin().x():
            self.set_key()
        else:
            beat = self._beat(round(event.position().x()))
            self._edit(beat, self.view.harmony.at(beat))

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        x = round(event.position().x())
        if x < self.origin().x():
            return
        self.selected = self.view.harmony.at(self._beat(x))
        if self.selected:
            self._press = x
            self._edge = self._handle(x, self.selected)
        self.update()

    def _handle(self, x: int, chord: Chord) -> str:
        if x - self._x(chord.start) < 5:
            return "start"
        if self._x(chord.end) - x < 5:
            return "end"
        return "move"

    def _drag(self, x: int) -> None:
        if self._press is None or self.selected is None:
            return
        c = self.selected
        self._preview = None
        if abs(x - self._press) < 3:
            self.update()
            return
        beat = max(0, self.view._snap_beats(self._beat(x)))
        step = self.view.snap
        previous = max((b.end for b in self.view.harmony.chords if b.end <= c.start), default=0.0)
        following = next((b.start for b in self.view.harmony.chords if b.start >= c.end), math.inf)
        if self._edge == "start":
            target = max(previous, min(c.end - min(step, c.end - c.start), beat))
            self._preview = replace(c, start=target)
        elif self._edge == "end":
            target = min(following, max(c.start + min(step, c.end - c.start), beat))
            self._preview = replace(c, end=target)
        else:
            delta = self.view.snap_movement_beats((x - self._press) / self.view.pixels_per_beat())
            delta = min(following - c.end, max(previous - c.start, delta))
            self._preview = replace(c, start=c.start + delta, end=c.end + delta)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        x = round(event.position().x())
        if self._press is not None:
            self._drag(x)
            return
        chord = self.view.harmony.at(self._beat(x)) if x >= self.origin().x() else None
        if chord:
            edge = self._handle(x, chord)
            self.setCursor(Qt.CursorShape.SizeHorCursor if edge != "move" else Qt.CursorShape.SizeAllCursor)
            self.setToolTip(chord.symbol)
        else:
            self.unsetCursor()
            self.setToolTip(
                tr("Double-click to set the key") if x < self.origin().x() else tr("Double-click to add a chord")
            )

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._press is not None:
            self._drag(round(event.position().x()))
            preview, self._preview = self._preview, None
            self._press = None
            if preview:
                self._commit(self.selected, preview)
            self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._press = self._preview = None
            self.update()
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
        else:
            super().keyPressEvent(event)
