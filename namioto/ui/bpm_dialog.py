# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the tempo algorithms for the currently loaded audio."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget

from namioto.analysis import bpm
from namioto.analysis.choices import ALGORITHMS
from namioto.i18n import tr
from namioto.ui.loading import LoadingThread


class BpmComparisonLoader(LoadingThread):
    """Run each tempo algorithm off the GUI thread and report successes separately."""

    loaded = Signal(object, object)

    def load(self) -> None:
        results: dict[str, bpm.BpmEstimate] = {}
        errors: dict[str, str] = {}
        for algorithm in ALGORITHMS:
            try:
                results[algorithm] = bpm.estimate(self.path, algorithm)
            except Exception as error:  # noqa: BLE001 - one optional backend must not hide others
                errors[algorithm] = f"{type(error).__name__}: {error}"
        self.loaded.emit(results, errors)


class BpmDistribution(QWidget):
    """A small selectable score chart for the WaveTone candidates."""

    selected = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.candidates: tuple[float, ...] = ()
        self.values: tuple[float, ...] = ()
        self.setMinimumHeight(220)
        self.setMinimumWidth(520)

    def set_distribution(self, candidates, values) -> None:
        self.candidates = tuple(candidates)
        self.values = tuple(values)
        self.update()

    def mousePressEvent(self, event) -> None:
        if not self.candidates or not self.values or event.position().y() < 20:
            return
        plot_left, plot_right = 48, max(49, self.width() - 20)
        index = round((event.position().x() - plot_left) / (plot_right - plot_left) * (len(self.candidates) - 1))
        index = max(0, min(index, len(self.candidates) - 1))
        self.selected.emit(float(self.candidates[index]))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        if len(self.candidates) < 2 or len(self.values) != len(self.candidates):
            painter.drawText(12, 28, tr("No WaveTone distribution available"))
            return
        left, right, top, bottom = 48, self.width() - 20, 20, self.height() - 30
        low, high = min(self.candidates), max(self.candidates)
        peak = max(self.values) or 1.0
        pen = QPen(self.palette().highlight(), 2)
        painter.setPen(pen)
        previous = None
        for candidate, value in zip(self.candidates, self.values, strict=True):
            x = left + (candidate - low) / max(high - low, 1e-9) * (right - left)
            y = bottom - value / peak * (bottom - top)
            point = (x, y)
            if previous is not None:
                painter.drawLine(previous[0], previous[1], point[0], point[1])
            previous = point
        painter.setPen(self.palette().text().color())
        painter.drawText(left, self.height() - 8, f"{low:.2f}")
        painter.drawText(right - 44, self.height() - 8, f"{high:.2f}")


class BpmComparisonDialog(QDialog):
    """Show all requested tempo estimates without changing the document."""

    def __init__(self, path: str | Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Compare tempo estimates"))
        self.setMinimumWidth(560)
        self._workers: set[QThread] = set()
        self.summary = QLabel(tr("Analysing tempo…"))
        self.chart = BpmDistribution()
        self.chart.selected.connect(self._select)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(self.chart)
        layout.addWidget(buttons)
        self.loader = BpmComparisonLoader(path, self)
        self._workers.add(self.loader)
        self.loader.loaded.connect(self._loaded)
        self.loader.finished.connect(lambda: self._workers.discard(self.loader))
        self.loader.start()

    def _loaded(self, results: dict, errors: dict) -> None:
        rows = [f"{algorithm}: {result.bpm:.2f} BPM" for algorithm, result in results.items()]
        rows.extend(f"{algorithm}: {message}" for algorithm, message in errors.items())
        self.summary.setText("\n".join(rows) if rows else tr("No tempo estimate available"))
        result = results.get("wavetone")
        if result is not None:
            self.chart.set_distribution(result.candidates, result.distribution)

    def _select(self, value: float) -> None:
        self.summary.setText(self.summary.text() + tr("\nSelected {bpm:.2f} BPM", bpm=value))

    def closeEvent(self, event) -> None:
        for worker in tuple(self._workers):
            worker.wait()
        self._workers.clear()
        super().closeEvent(event)
