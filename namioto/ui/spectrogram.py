# SPDX-License-Identifier: AGPL-3.0-only
"""Spectrum rendering: a note-table frame range as a cached QImage, plus a background loader."""

from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtGui import QImage

from namioto.analysis import harmonic
from namioto.analysis.choices import BACKENDS
from namioto.analysis.spectrum import NoteSpectrum, analyse
from namioto.ui.loading import LoadingThread

LUT_SIZE = 384
IMAGE_BLOCK_FRAMES = 256
BLUE_STEP = 90
RED_STEP = 240


def _ramp(value: float) -> tuple[float, float, float]:
    """Dark blue, then blue through green to red, then flat red; noteDigger's colour map."""
    if value <= BLUE_STEP:
        hue, lightness = 240.0, value / BLUE_STEP * 50.0
    elif value <= RED_STEP:
        hue = 240.0 - (value - BLUE_STEP) / (RED_STEP - BLUE_STEP) * 240.0
        lightness = 50.0
    else:
        hue, lightness = 0.0, 50.0
    return colorsys.hls_to_rgb(hue / 360.0, lightness / 100.0, 1.0)


def color_table() -> np.ndarray:
    """The ramp as 384 ARGB words in Qt's `Format_RGB32` layout."""
    values = np.arange(LUT_SIZE) / (LUT_SIZE - 1) * 255.0
    rgb = np.rint(np.array([_ramp(value) for value in values]) * 255.0).astype(np.uint32)
    return (0xFF << 24) | (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]


class SpectrumImage:
    """A `NoteSpectrum` frame range as an image, cached per range and display parameter set.

    Row 0 is the highest note band, so it can be drawn straight down onto the pitch axis. An
    overtone estimate may be handed over beside the spectrum; `strength` is how much of it the
    drawing takes out, and a strength of 0 draws the spectrum as it came.
    """

    def __init__(self, spectrum: NoteSpectrum, harmonic: np.ndarray | None = None, strength: float = 0.0):
        self.spectrum = spectrum
        self.harmonic = harmonic
        self.strength = strength
        self._parameters: tuple[float, float, int, int, float] | None = None
        self._pixels: np.ndarray | None = None
        self._image: QImage | None = None

    def set_harmonic(self, harmonic: np.ndarray | None, strength: float) -> None:
        """Swap the overtone estimate or the amount taken out; the next draw bakes a new image."""
        if harmonic is self.harmonic and strength == self.strength:
            return
        self.harmonic = harmonic
        self.strength = strength
        self._parameters = None

    def image(self, gain: float, contrast: float, first: int = 0, last: int | None = None) -> QImage:
        last = self.spectrum.frames if last is None else last
        parameters = (round(gain, 3), round(contrast, 3), first, last, round(self.strength, 3))
        if parameters != self._parameters or self._image is None:
            self._render(gain, contrast, first, last)
            self._parameters = parameters
        return self._image

    def _render(self, gain: float, contrast: float, first: int, last: int) -> None:
        table = self.spectrum.table[first:last]
        if self.harmonic is not None and self.strength > 0.0:
            table = harmonic.subtract(table, self.harmonic[first:last], self.strength)
        amplitude = np.power(np.maximum(table, 0.0), contrast) * gain
        index = np.clip(np.rint(amplitude * (LUT_SIZE - 1) / 255.0), 0, LUT_SIZE - 1).astype(np.uint32)
        rows = np.ascontiguousarray(color_table()[index].T[::-1])
        height, width = rows.shape
        self._pixels = rows
        self._image = QImage(rows.data, width, height, width * 4, QImage.Format.Format_RGB32)


class _SpectrumCancelled(Exception):
    """Raised inside `analyse`'s progress callback to unwind a superseded analysis early."""


class SpectrumLoader(LoadingThread):
    """Analyses a file off the GUI thread; an optional cancel event stops it at the next block."""

    loaded = Signal(object)
    progress = Signal(int, int)

    def __init__(
        self,
        path: str | Path,
        channels: str = "mono",
        backend: str = BACKENDS[0],
        t_num: float = 40.0,
        fft_points: int = 8192,
        a4: float = 440.0,
        parent=None,
        cancel_event=None,
    ):
        super().__init__(path, parent)
        self.channels = channels
        self.backend = backend
        self.t_num = t_num
        self.fft_points = fft_points
        self.a4 = a4
        self.cancel_event = cancel_event

    def load(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            return
        try:
            result = analyse(
                self.path,
                channels=self.channels,
                backend=self.backend,
                t_num=self.t_num,
                fft_points=self.fft_points,
                a4=self.a4,
                progress=self._report_progress,
            )
        except _SpectrumCancelled:
            return  # superseded by a newer source: finish the thread quietly, emit nothing
        self.loaded.emit(result)

    def _report_progress(self, done: int, total: int) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise _SpectrumCancelled
        self.progress.emit(done, total)


class HarmonicLoader(LoadingThread):
    """Estimates a spectrum's overtone energy off the GUI thread.

    The spectrum is already in hand when this starts, so the editor draws the song first and takes
    the overtone estimate when it arrives; a failure leaves the plain spectrum on screen.
    """

    loaded = Signal(object)
    progress = Signal(int, int)

    def __init__(
        self,
        path: str | Path,
        spectrum: NoteSpectrum,
        harmonics: int = harmonic.HARMONICS,
        decay: float = harmonic.DECAY,
        parent=None,
    ):
        super().__init__(path, parent)
        self.spectrum = spectrum
        self.harmonics = harmonics
        self.decay = decay

    def load(self) -> None:
        self.loaded.emit(
            harmonic.analyse(
                self.path,
                self.spectrum,
                harmonics=self.harmonics,
                decay=self.decay,
                progress=lambda done, total: self.progress.emit(done, total),
            )
        )
