# SPDX-License-Identifier: AGPL-3.0-only
"""Review a monophonic AstraF0 analysis before replacing the project's pitch curve."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from namioto.analysis import devices
from namioto.analysis.pitch import analyse_pitch
from namioto.i18n import tr
from namioto.pitch_curve import Sample
from namioto.ui import theme
from namioto.ui.loading import BackgroundThread
from namioto.ui.sources_panel import stem_display_name
from namioto.ui.text import format_time, note_name


class _PitchJob(BackgroundThread):
    progress = Signal(int)

    def __init__(self, source: Path, span, device: str, threshold: float, a4: float, parent):
        super().__init__(parent)
        self.source, self.span = source, span
        self.device, self.threshold, self.a4 = device, threshold, a4
        self.output: tuple[int, list[Sample]] | None = None

    def job(self) -> None:
        self.output = analyse_pitch(
            self.source,
            self.span,
            threshold=self.threshold,
            a4=self.a4,
            device=self.device,
            progress=self.progress.emit,
            cancelled=self.isInterruptionRequested,
        )


class _Preview(QWidget):
    """One overview of the chosen time range. Gaps stay visible before applying."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(112)
        self.trace = QPainterPath()

    def set_trace(self, values: list[Sample], low: float, high: float) -> None:
        self.trace = QPainterPath()
        previous = None
        for i, pitch in enumerate(values):
            x = i / len(values)
            if pitch is not None:
                y = (high - pitch + 1) / (high - low + 2)
                if previous is None:
                    self.trace.moveTo(x, y)
                else:
                    self.trace.lineTo(x, y)
                if i == len(values) - 1 or values[i + 1] is None:
                    self.trace.lineTo((i + 1) / len(values), y)
            previous = pitch
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        colors = theme.canvas()
        painter.fillRect(self.rect(), colors.background)
        painter.setPen(colors.grid_line)
        for i in range(1, 4):
            y = i * self.height() // 4
            painter.drawLine(0, y, self.width(), y)
        pen = QPen(self.palette().highlight().color(), 1.7)
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(self.width(), self.height())
        painter.drawPath(self.trace)
        painter.end()


class PitchDialog(QDialog):
    def __init__(
        self, sources: dict[str, Path], selected: str, selection: tuple[float, float] | None, a4: float, parent=None
    ):
        super().__init__(parent)
        self.setWindowTitle(tr("Analyse Pitch (AstraF0)…"))
        self.setMinimumWidth(440)
        self.sources, self.selection, self.a4 = sources, selection, a4
        self.worker: _PitchJob | None = None
        self.result_data: tuple[int, list[Sample]] | None = None
        self._closing = False
        self.source = QComboBox()
        for key in sources:
            self.source.addItem(stem_display_name(key), key)
        self.source.setCurrentIndex(max(0, self.source.findData(selected)))
        self.scope = QComboBox()
        if selection:
            start, end = map(format_time, selection)
            self.scope.addItem(tr("Selection  {start} – {end}", start=start, end=end), True)
        self.scope.addItem(tr("Whole song"), False)
        self.device = QComboBox()
        for device in devices.DEVICES:
            label = "MLX (MPS)" if device.key == "mlx" else device.label
            self.device.addItem(tr(label), device.torch)
        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(3)
        self.threshold.setRange(0, 1)
        self.threshold.setSingleStep(0.01)
        self.threshold.setValue(0.06)
        self.threshold.setToolTip(tr("Lower values keep more frames and may include noise."))
        options = QFormLayout()
        options.addRow(tr("Source"), self.source)
        options.addRow(tr("Range"), self.scope)
        options.addRow(tr("Device"), self.device)
        options.addRow(tr("Voicing threshold"), self.threshold)

        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        self.preview = _Preview()
        self.progress = QProgressBar()
        self.progress.hide()
        self.analyse_button = QPushButton(tr("Analyse"))
        self.analyse_button.clicked.connect(self.analyse)
        self.analyse_button.setDefault(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        buttons.addButton(self.analyse_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.apply_button = buttons.addButton(tr("Apply"), QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_button.clicked.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addLayout(options)
        layout.addWidget(self.progress)
        layout.addWidget(self.preview)
        layout.addWidget(self.summary)
        layout.addWidget(buttons)
        for box in (self.scope, self.source, self.device):
            box.currentIndexChanged.connect(self._invalidate)
        self.threshold.valueChanged.connect(self._invalidate)
        self._invalidate()

    def time_range(self) -> tuple[float, float] | None:
        return self.selection if self.scope.currentData() else None

    def _invalidate(self) -> None:
        self.result_data = None
        self.apply_button.setEnabled(False)
        self.preview.hide()
        self.summary.setText(tr("For best results, choose a vocal or solo instrument stem. Each frame spans 10 ms."))

    def _busy(self, busy: bool) -> None:
        for control in (self.scope, self.source, self.device, self.threshold, self.analyse_button):
            control.setEnabled(not busy)
        self.progress.setVisible(busy)

    def analyse(self) -> None:
        if self.worker is not None:
            return
        self._invalidate()
        self._busy(True)
        self.summary.setText(tr("Analysing pitch…"))
        self.progress.setValue(0)
        source = self.sources[self.source.currentData()]
        job = _PitchJob(source, self.time_range(), self.device.currentData(), self.threshold.value(), self.a4, self)
        self.worker = job
        job.progress.connect(self.progress.setValue)
        job.failed.connect(self._failed)
        job.finished.connect(self._finished)
        job.start()

    def _failed(self, reason: str) -> None:
        self.summary.setText(tr("Pitch analysis failed: {error}", error=reason))

    def _finished(self) -> None:
        job, self.worker = self.worker, None
        if job is None:
            return
        job.deleteLater()
        self._busy(False)
        if self._closing:
            super().reject()
            return
        if job.output is None:
            return
        _, values = job.output
        voiced = [p for p in values if p is not None]
        if not voiced:
            self.summary.setText(tr("No voiced frames. Try a different source or a lower threshold."))
            return
        low, high = min(voiced), max(voiced)
        self.preview.set_trace(values, low, high)
        self.preview.show()
        self.summary.setText(
            tr(
                "{low} – {high} · {percent}% voiced. Apply replaces the pitch curve and its edits in this range.",
                low=note_name(round(low)),
                high=note_name(round(high)),
                percent=round(100 * len(voiced) / len(values), 1),
            )
        )
        self.result_data = job.output
        self.apply_button.setEnabled(True)
        self.apply_button.setDefault(True)

    def reject(self) -> None:
        if self.worker is not None:
            self._closing = True
            self.worker.requestInterruption()
            self.summary.setText(tr("Cancelling…"))
            return
        super().reject()
