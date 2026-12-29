# SPDX-License-Identifier: AGPL-3.0-only
"""Pitch geometry and drawing in the roll's beat / semitone coordinate system."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

from namioto.document import PITCH_MAX, PITCH_MIN
from namioto.pitch_curve import FPS, Brush

if TYPE_CHECKING:
    from namioto.ui.roll import PianoRollView


def brush_for(button: Qt.MouseButton, modifiers: Qt.KeyboardModifier) -> Brush:
    if button == Qt.MouseButton.RightButton:
        return "erase"
    if modifiers & Qt.KeyboardModifier.AltModifier:
        return "restore"
    if modifiers & Qt.KeyboardModifier.ShiftModifier:
        return "smooth"
    return "draw"


def frame_at(view: PianoRollView, point: QPointF) -> int:
    return max(0, round(view.to_seconds(point.x()) * FPS))


def pitch_at(point: QPointF) -> float:
    return min(PITCH_MAX, max(PITCH_MIN, PITCH_MAX + 0.5 - point.y()))


def curve_path(view: PianoRollView, rect: QRectF) -> QPainterPath:
    """Include a frame beyond each edge so partial repaints join up across the playhead."""
    path = QPainterPath()
    curve = view.pitch_curve
    patch = view.pitch_stroke.patch if view.pitch_stroke else {}
    start = max(0, math.floor(view.to_seconds(rect.left()) * FPS) - 1)
    end = math.ceil(view.to_seconds(rect.right()) * FPS) + 2
    if not patch:
        end = min(end, curve.end_frame)
    previous = None
    for i in range(start, end):
        value = patch.get(i, curve.at(i))
        if value is not None:
            x, y = view.to_beats(i / FPS), PITCH_MAX + 0.5 - value
            if previous is None:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        if previous is not None and value is None:
            path.lineTo(view.to_beats(i / FPS), PITCH_MAX + 0.5 - previous)
        previous = value
    if previous is not None:
        path.lineTo(view.to_beats(end / FPS), PITCH_MAX + 0.5 - previous)
    return path


def draw_pitch(view: PianoRollView, painter: QPainter, rect: QRectF) -> None:
    if not view.pitch_visible or not (view.pitch_curve.end_frame or view.pitch_stroke):
        return
    path = curve_path(view, rect)
    if path.isEmpty():
        return
    dark = view.canvas().background.lightness() < 128
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    # A thin halo keeps the trace legible over both spectrum peaks and note fills.
    for color, width in (
        (QColor(8, 18, 27, 190) if dark else QColor(255, 255, 255, 200), 4.0),
        (QColor("#56ffde" if dark else "#00686d"), 2.0),
    ):
        pen = QPen(color, width)
        pen.setCosmetic(True)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawPath(path)
    painter.restore()
