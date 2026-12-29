# SPDX-License-Identifier: AGPL-3.0-only
"""The meter-change dialog, split out of `app.py` (re-exported there for existing callers/tests)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from namioto import i18n
from namioto.meter_map import MeterMap, MeterPoint


def _label(text: str) -> QLabel:
    return QLabel(i18n.tr(text))


class MeterDialog(QDialog):
    """The score's meter changes, edited as rows of `(beat, numerator, denominator, bar_offset)`.

    A `MeterMap` normalises itself - sorted, one point per beat, a point on beat 0 - so the dialog
    does not sort or dedupe: it hands its rows over and the map decides. Same division as the
    bookmark list, and it keeps those rules in the one place that owns them.

    This is song data, unlike the A-B loop: a meter decides where every bar line and number falls,
    it is written to the project file and to the MIDI export, so the caller marks the project dirty
    after a change.
    """

    DENOMINATORS = (1, 2, 4, 8, 16, 32, 64)

    def __init__(self, meter: MeterMap, parent=None):
        super().__init__(parent)
        self.setWindowTitle(i18n.tr("Meter"))
        self._rows: list[tuple[QWidget, QDoubleSpinBox, QSpinBox, QComboBox, QSpinBox]] = []
        self._rows_layout = QVBoxLayout()
        for point in meter.points:
            self._append(point.beat, point.numerator, point.denominator, point.bar_offset)

        add = QPushButton(i18n.tr("Add a meter change"))
        add.clicked.connect(lambda: self._append(0.0, 4, 4, 1))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(_label("Meter changes: the beat each takes effect on, numerator and denominator, and the bar"))
        layout.addLayout(self._rows_layout)
        layout.addWidget(add)
        layout.addWidget(buttons)

    def _append(self, beat: float, numerator: int = 4, denominator: int = 4, bar_offset: int = 1) -> None:
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        beat_box = QDoubleSpinBox(row)
        beat_box.setRange(0.0, 99999.0)
        beat_box.setDecimals(4)
        beat_box.setValue(beat)
        num_box = QSpinBox(row)
        num_box.setRange(1, 64)
        num_box.setValue(int(numerator))
        den_box = QComboBox(row)
        den_box.addItems([str(value) for value in self.DENOMINATORS])
        if int(denominator) not in self.DENOMINATORS:
            den_box.addItem(str(int(denominator)))
        den_box.setCurrentText(str(int(denominator)))
        offset_box = QSpinBox(row)
        offset_box.setRange(1, 9999)
        offset_box.setValue(bar_offset)
        remove = QPushButton(i18n.tr("Remove"), row)
        remove.clicked.connect(lambda: self._remove(row))
        for widget in (
            _label("Beat"),
            beat_box,
            _label("Numerator"),
            num_box,
            _label("/"),
            den_box,
            _label("Bar"),
            offset_box,
            remove,
        ):
            line.addWidget(widget)
        self._rows_layout.addWidget(row)
        self._rows.append((row, beat_box, num_box, den_box, offset_box))

    def _remove(self, row: QWidget) -> None:
        for index, entry in enumerate(self._rows):
            if entry[0] is not row:
                continue
            self._rows.pop(index)
            self._rows_layout.removeWidget(row)
            row.deleteLater()
            return

    def meter_map(self) -> MeterMap:
        """The rows as a map: one point on beat 0 is added or kept by `MeterMap` itself."""
        return MeterMap(
            tuple(
                MeterPoint(beat.value(), num.value(), int(den.currentText()), offset.value())
                for _row, beat, num, den, offset in self._rows
            )
        )
