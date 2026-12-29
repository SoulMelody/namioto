# SPDX-License-Identifier: AGPL-3.0-only
"""Velocity bars and MIDI automation on the piano roll's time axis."""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from namioto.automation import ControllerLane
from namioto.i18n import tr
from namioto.project import MidiEvent
from namioto.ui import theme
from namioto.ui.roll import NoteItem, PianoRollView
from namioto.ui.viewport import ViewportStrip

MODES = {
    "velocity": "Velocity",
    "release_velocity": "Release velocity",
    "cc": "Controller (CC)",
    "pitchwheel": "Pitch bend",
}
CC_NAMES = {
    0: "Bank select",
    1: "Modulation",
    2: "Breath",
    5: "Portamento time",
    7: "Channel volume",
    10: "Pan",
    11: "Expression",
    32: "Bank select LSB",
    64: "Sustain",
    65: "Portamento",
    66: "Sostenuto",
    67: "Soft pedal",
    71: "Resonance",
    74: "Brightness",
    91: "Reverb",
    93: "Chorus",
}
VELOCITY_HELP = "Drag across bars to shape velocity. Select notes in the roll to limit the stroke."
CONTROLLER_HELP = "Drag to draw, move a point by its handle, right-click to delete. Alt bypasses snap."


class VelocityEditor(QWidget):
    """The mode, MIDI target and exact value for the lane below the roll."""

    close_requested = Signal()

    def __init__(self, view: PianoRollView):
        super().__init__()
        self.view = view
        self.picked: int | None = None
        self.mode_box = QComboBox()
        for mode, label in MODES.items():
            self.mode_box.addItem(tr(label), mode)
        self.mode_box.setAccessibleName(tr("Velocity and Controllers"))
        self.controller = QComboBox()
        self._used_controls: set[int] = set()
        for number in range(128):
            self.controller.addItem(self._cc_label(number), number)
        self.controller.setCurrentIndex(11)
        self.controller.setAccessibleName(tr("Controller (CC)"))
        self.controller.setToolTip(tr("● marks a controller with events on this channel."))
        self.channel = QComboBox()
        self.channel.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.channel.setMinimumContentsLength(10)
        self.channel.setToolTip(tr("Active channel"))
        self.channel.setAccessibleName(self.channel.toolTip())
        self.value = QSpinBox()
        self.value.setAccessibleName(tr("Value"))
        self.value.setKeyboardTracking(False)
        self.value.lineEdit().setPlaceholderText("—")
        self.apply = QPushButton(tr("Apply"))
        self.hint = QLabel()
        self.hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        close = QToolButton()
        close.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton))
        close.setToolTip(tr("Hide velocity and controllers"))
        close.setAutoRaise(True)
        close.clicked.connect(self.close_requested)
        tools = QHBoxLayout()
        tools.setContentsMargins(6, 3, 4, 3)
        tools.setSpacing(6)
        for widget in (self.mode_box, self.controller, self.channel, self.value, self.apply):
            tools.addWidget(widget)
        tools.addWidget(self.hint, 1)
        tools.addWidget(close)
        self.canvas = DynamicsCanvas(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(tools)
        layout.addWidget(self.canvas)

        # Selecting thousands of notes can emit one signal per item. Read the final set once.
        self._selection_timer = QTimer(self)
        self._selection_timer.setSingleShot(True)
        self._selection_timer.timeout.connect(self._sync_value)
        view.scene().selectionChanged.connect(self._selection_changed)
        self.mode_box.currentIndexChanged.connect(self._reset_lane)
        self.controller.currentIndexChanged.connect(self._reset_lane)
        self.channel.currentIndexChanged.connect(self._choose_channel)
        self.apply.clicked.connect(self._apply_value)
        self.value.lineEdit().returnPressed.connect(self._apply_value)
        view.notes_changed.connect(self._notes_changed)
        view.midi_events_changed.connect(self._events_changed)
        view.channels_changed.connect(self._sync_channels)
        view.active_channel_changed.connect(self._sync_channels)
        view.view_changed.connect(self.canvas.update)
        view.playhead_column_changed.connect(self.canvas.update_column)
        self._sync_channels()

    @property
    def mode(self) -> str:
        return self.mode_box.currentData()

    @property
    def is_velocity(self) -> bool:
        return self.mode in ("velocity", "release_velocity")

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        self.mode_box.setCurrentIndex(self.mode_box.findData(mode))

    def set_controller(self, number: int) -> None:
        self.controller.setCurrentIndex(min(127, max(0, int(number))))

    def _cc_label(self, number: int) -> str:
        label = f"CC {number}"
        if number in CC_NAMES:
            label += " · " + tr(CC_NAMES[number])
        return label + "  ●" if number in self._used_controls else label

    def _choose_channel(self) -> None:
        self.view.set_active_channel(self.channel.currentData())

    def _sync_channels(self) -> None:
        with QSignalBlocker(self.channel):
            self.channel.clear()
            for channel in self.view.channels:
                label = f"{channel.channel} · {channel.name}" if channel.name else channel.label
                self.channel.addItem(label, channel.channel)
            self.channel.setCurrentIndex(self.channel.findData(self.view.active_channel))
        self._reset_lane()

    def _notes_changed(self) -> None:
        if self.is_velocity:
            self._reset_lane()

    def _events_changed(self) -> None:
        if not self.is_velocity:
            self._reset_lane()

    def _reset_lane(self) -> None:
        self.canvas.cancel()
        self.picked = None
        self.controller.setVisible(self.mode == "cc")
        self.canvas.setVisible(not self.is_velocity or bool(self.view.document.notes))
        self.value.setRange(*{"velocity": (1, 127), "pitchwheel": (-8192, 8191)}.get(self.mode, (0, 127)))
        self.lane = None
        if self.mode == "cc":
            used = {
                e.control
                for e in self.view.midi_events
                if e.channel == self.view.active_channel and e.type == "control_change"
            }
            changed = used ^ self._used_controls
            self._used_controls = used
            for number in changed:
                self.controller.setItemText(number, self._cc_label(number))
        if not self.is_velocity:
            control = self.controller.currentData() if self.mode == "cc" else None
            self.lane = ControllerLane(self.view.midi_events, self.view.active_channel, control)
        self._sync_value()

    def _selection_changed(self) -> None:
        if self.is_velocity:
            self._selection_timer.start(0)

    def _sync_value(self) -> None:
        self._selection_timer.stop()
        channel = self.view._channel(self.view.active_channel)
        self.can_draw = bool(channel and channel.visible and not channel.lock)
        hint = tr(VELOCITY_HELP if self.is_velocity else CONTROLLER_HELP)
        value = None
        if self.is_velocity:
            if not self.view.document.notes:
                hint = tr("Draw notes in the roll or choose a controller.")
            selected = self.view.scene().selectedItems()
            editable = [n for n in selected if isinstance(n, NoteItem) and not self.view._locked(n.channel)]
            if selected:
                self.can_draw = bool(editable)
            if editable:
                values = [getattr(n.note, self.mode) for n in editable]
                value = values[0]
                hint = tr("{count} notes selected", count=len(editable))
                if min(values) != max(values):
                    hint += f"  ·  {min(values)}–{max(values)}"
        elif self.picked is not None and self.can_draw:
            value = self.view.midi_events[self.picked].value
        if not self.can_draw:
            hint = tr("Channel locked or hidden")
        self.hint.setText(hint)
        self.canvas.setToolTip(tr(VELOCITY_HELP if self.is_velocity else CONTROLLER_HELP))
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if self.can_draw else Qt.CursorShape.ForbiddenCursor)
        self.apply.setEnabled(value is not None)
        self.value.setEnabled(value is not None)
        if value is not None:
            self.value.setValue(value)
        else:
            self.value.clear()
        self.canvas.update()

    def _apply_value(self) -> None:
        if self.is_velocity:
            self.set_selected_velocity(self.value.value())
        elif self.lane is not None and self.picked is not None:
            event = self.lane.events[self.picked]
            self.commit(self.lane.move(self.picked, event.time, self.value.value()), self.picked)

    def set_selected_velocity(self, value: int) -> bool:
        if not self.is_velocity:
            return False
        return self.view.set_velocities(
            dict.fromkeys(self.view.selected_notes(), value), release=self.mode == "release_velocity"
        )

    def commit(self, events: tuple[MidiEvent, ...], picked: int | None) -> bool:
        if not self.view.edit_mode or self.view.gesture_active or not self.can_draw or self.lane is None:
            return False
        changed = self.view.edit_midi_events(events)
        self.picked = picked
        self._sync_value()
        return changed

    def delete_picked(self) -> None:
        if self.canvas.stroke is None and self.lane is not None and self.picked is not None:
            self.commit(self.lane.delete(self.picked), None)

    def set_controller_point(self, beat: float, value: int) -> bool:
        if self.lane is None:
            return False
        seconds = self.view.to_seconds(max(0.0, beat))
        events = self.lane.draw({seconds: value})
        index = self.lane.at(seconds)
        return self.commit(events, len(events) - 1 if index is None else index)

    def delete_controller_point(self, beat: float) -> bool:
        if self.lane is None:
            return False
        index = self.lane.at(self.view.to_seconds(beat))
        return index is not None and self.commit(self.lane.delete(index), None)


@dataclass
class _Stroke:
    """The drawing stays local until release. Escape simply discards it."""

    start: QPoint
    last: QPoint
    moving: int | None = None
    velocities: dict[NoteItem, int] = field(default_factory=dict)
    points: dict[float, int] = field(default_factory=dict)
    preview: ControllerLane | None = None
    picked: int | None = None


class DynamicsCanvas(ViewportStrip):
    """Paint and hit-test against the same viewport transform, including the roll's frame."""

    view: PianoRollView
    MARGIN = 9
    HIT = 6

    def __init__(self, editor: VelocityEditor):
        super().__init__(editor.view)
        self.editor = editor
        self.stroke: _Stroke | None = None
        self.setFixedHeight(116)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    def update_column(self, x: int) -> None:
        if self.isVisible():
            self.update(self.origin().x() + x - 3, 0, 7, self.height())

    def _x(self, beat: float) -> int:
        return self.origin().x() + self.view.mapFromScene(QPointF(beat, 0)).x()

    def _beat(self, x: int) -> float:
        return self.view.mapToScene(QPoint(x - self.origin().x(), 0)).x()

    def y_for_value(self, value: int) -> int:
        box = self.editor.value
        fraction = (box.maximum() - value) / (box.maximum() - box.minimum())
        return self.MARGIN + round(fraction * (self.height() - 2 * self.MARGIN))

    def _value(self, y: int) -> int:
        box = self.editor.value
        fraction = (y - self.MARGIN) / (self.height() - 2 * self.MARGIN)
        if self.editor.mode == "pitchwheel" and abs(y - self.y_for_value(0)) <= 1:
            return 0
        value = round(box.maximum() - fraction * (box.maximum() - box.minimum()))
        return max(box.minimum(), min(box.maximum(), value))

    def _bars(self, left: int, right: int):
        # Query the scene's spatial index, not the entire song for every playback frame.
        low, high = self._beat(left - self.HIT), self._beat(right + self.HIT)
        rect = QRectF(low, 0, high - low, self.view.sceneRect().height())
        for item in self.view.scene().items(rect):
            if isinstance(item, NoteItem) and (item.channel == self.view.active_channel or item.isSelected()):
                x = self._x(item.start)
                if left - self.HIT <= x <= right + self.HIT:
                    yield x, item

    def _hit(self, pos: QPoint) -> int | None:
        lane = self.editor.lane
        if lane is None:
            return None
        closest, distance = None, self.HIT**2
        start = self.view.to_seconds(self._beat(pos.x() - self.HIT - 1))
        end = self.view.to_seconds(self._beat(pos.x() + self.HIT + 1))
        for index in lane.between(start, end):
            event = lane.events[index]
            dx = self._x(self.view.to_beats(event.time)) - pos.x()
            dy = self.y_for_value(event.value) - pos.y()
            if dx * dx + dy * dy <= distance:
                closest, distance = index, dx * dx + dy * dy
        return closest

    def paintEvent(self, event) -> None:
        colors = theme.canvas()
        painter = QPainter(self)
        painter.fillRect(self.rect(), colors.panel)
        left = self.origin().x()
        width = self.view.viewport().width()
        area = QRect(left, 0, width, self.height())
        painter.fillRect(area, colors.background)
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        box = self.editor.value
        for value in (box.maximum(), 0 if self.editor.mode == "pitchwheel" else 64, box.minimum()):
            y = self.y_for_value(value)
            painter.setPen(colors.text)
            painter.drawText(
                QRect(0, y - 9, left - 9, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(value)
            )
            painter.setPen(colors.grid_beat if value == 0 else colors.grid_line)
            painter.drawLine(left, y, area.right(), y)
        painter.setClipRect(area)
        area = area.intersected(event.rect())
        start = self._beat(area.left())
        visible = QRectF(start, 0, self._beat(area.right() + 1) - start, 1)
        grid = (colors.grid_line, colors.grid_beat, colors.grid_bar)
        for beat, level in self.view.division_lines(visible, 9, snap=True):
            x = self._x(beat)
            painter.setPen(grid[level])
            painter.drawLine(x, 0, x, self.height())
        if self.editor.is_velocity:
            self._paint_bars(painter, area)
        else:
            self._paint_curve(painter, area)
        if self.view.playhead is not None:
            x = self._x(self.view.to_beats(self.view.playhead))
            painter.setPen(colors.playhead)
            painter.drawLine(x, 0, x, self.height())
        painter.end()

    def _paint_bars(self, painter: QPainter, area: QRect) -> None:
        changes = self.stroke.velocities if self.stroke else {}
        selected = bool(self.view.scene().selectedItems())
        bottom = self.height() - self.MARGIN
        for x, item in self._bars(area.left(), area.right()):
            value = changes.get(item, getattr(item.note, self.editor.mode))
            y = self.y_for_value(value)
            color = self.view.channel_color(item.channel)
            if (selected and not item.isSelected()) or self.view._locked(item.channel):
                color.setAlpha(65)
            painter.fillRect(x - 2, y, 5, bottom - y + 1, color)
            painter.setBrush(color)
            painter.setPen(theme.canvas().text if item.isSelected() else color)
            painter.drawEllipse(QPoint(x, y), 3, 3)

    def _paint_curve(self, painter: QPainter, area: QRect) -> None:
        lane = self.stroke.preview if self.stroke else self.editor.lane
        if lane is None:
            return
        picked = self.stroke.picked if self.stroke else self.editor.picked
        color = self.view.channel_color(lane.channel)
        if not self.editor.can_draw:
            color.setAlpha(100)
        previous = None
        handles = []
        painter.setPen(QPen(color, 1.5))
        start = self.view.to_seconds(self._beat(area.left() - self.HIT - 1))
        end = self.view.to_seconds(self._beat(area.right() + self.HIT + 1))
        for index in lane.between(start, end, include_previous=True):
            event = lane.events[index]
            x = self._x(self.view.to_beats(event.time))
            y = self.y_for_value(event.value)
            if x >= area.left() - self.HIT:
                if previous is not None:
                    painter.drawLine(previous.x(), previous.y(), x, previous.y())
                    painter.drawLine(x, previous.y(), x, y)
                handles.append((index, QPoint(x, y)))
            previous = QPoint(max(area.left(), x), y)
        if previous is not None:
            painter.drawLine(previous.x(), previous.y(), area.right(), previous.y())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for index, pos in handles:
            painter.setBrush(color)
            painter.setPen(QPen(theme.canvas().text if index == picked else theme.canvas().background, 1.5))
            radius = 5 if index == picked else 3
            painter.drawEllipse(pos, radius, radius)

    def cancel(self) -> None:
        self.stroke = None
        self.update()

    def hideEvent(self, event) -> None:
        self.cancel()
        super().hideEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancel()
            self.editor._sync_value()
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.editor.delete_picked()
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        pos = event.position().toPoint()
        left = self.origin().x()
        if not left <= pos.x() < left + self.view.viewport().width():
            return
        if self.editor._selection_timer.isActive():
            self.editor._sync_value()
        if not self.editor.can_draw or not self.view.edit_mode or self.view.gesture_active:
            return
        self.setFocus()
        hit = self._hit(pos)
        if event.button() == Qt.MouseButton.RightButton:
            if hit is not None and self.editor.lane is not None:
                self.editor.commit(self.editor.lane.delete(hit), None)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.stroke = _Stroke(pos, pos, moving=hit)
            self._drag(event)

    def mouseMoveEvent(self, event) -> None:
        if self.stroke is not None:
            self._drag(event)
        elif self.editor.can_draw:
            self.editor.hint.setText(tr("Value {value}", value=self._value(event.position().toPoint().y())))

    def leaveEvent(self, event) -> None:
        if self.stroke is None:
            self.editor._sync_value()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.stroke is None:
            return
        self._drag(event)
        stroke, self.stroke = self.stroke, None
        if self.editor.is_velocity:
            self.view.set_velocities(stroke.velocities, release=self.editor.mode == "release_velocity")
            self.editor._sync_value()
        elif stroke.preview is not None:
            self.editor.commit(stroke.preview.events, stroke.picked)
        self.update()

    def _drag(self, event) -> None:
        stroke = self.stroke
        if stroke is None:
            return
        pos = event.position().toPoint()
        left = self.origin().x()
        pos.setX(max(left, min(left + self.view.viewport().width() - 1, pos.x())))
        value = self._value(pos.y())
        if self.editor.is_velocity:
            self._brush(stroke, pos)
        else:
            snap = not (event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._draw_points(stroke, pos, snap)
            if stroke.preview is not None and stroke.picked is not None:
                value = stroke.preview.events[stroke.picked].value
        stroke.last = pos
        self.editor.hint.setText(tr("Value {value}", value=value))
        self.update()

    def _brush(self, stroke: _Stroke, pos: QPoint) -> None:
        first, last = stroke.last, pos
        left, right = sorted((first.x(), last.x()))
        selected = bool(self.view.scene().selectedItems())
        bars = [
            (x, item)
            for x, item in self._bars(left, right)
            if (not selected or item.isSelected()) and not self.view._locked(item.channel)
        ]
        if not bars:
            return
        # A click targets one onset (including a chord). A sweep covers the crossed
        # onsets and the closest handle at its tip, never the next bar just beyond it.
        tip = min((x for x, _ in bars), key=lambda x: abs(x - last.x()))
        dx = last.x() - first.x()
        for x, item in bars:
            if x != tip and not left <= x <= right:
                continue
            fraction = min(1.0, max(0.0, (x - first.x()) / dx)) if dx else 1.0
            y = first.y() + (last.y() - first.y()) * fraction
            stroke.velocities[item] = self._value(round(y))

    def _draw_points(self, stroke: _Stroke, pos: QPoint, snap: bool) -> None:
        lane = self.editor.lane
        if lane is None:
            return

        def beat_at(point: QPoint) -> float:
            beat = self._beat(point.x())
            return max(0.0, self.view._snap_beats(beat) if snap else beat)

        beat = beat_at(pos)
        seconds = self.view.to_seconds(beat)
        value = self._value(pos.y())
        if stroke.moving is not None:
            source = lane.events[stroke.moving]
            if abs(pos.x() - stroke.start.x()) < 3:
                seconds = source.time
            if pos.y() == stroke.start.y():
                value = source.value
            events = lane.move(stroke.moving, seconds, value)
            stroke.picked = stroke.moving
        else:
            # Fill skipped grid cells even when the mouse travels faster than pointer events.
            start = beat_at(stroke.last)
            steps = round(abs(beat - start) / self.view.snap) if snap else 0
            initial = self._value(stroke.last.y())
            for step in range(1, steps):
                fraction = step / steps
                time = self.view.to_seconds(start + fraction * (beat - start))
                stroke.points[time] = round(initial + fraction * (value - initial))
            stroke.points[seconds] = value
            events = lane.draw(stroke.points)
        stroke.preview = ControllerLane(events, lane.channel, lane.control)
        if stroke.moving is None:
            stroke.picked = stroke.preview.at(seconds)
