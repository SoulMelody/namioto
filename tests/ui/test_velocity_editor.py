# SPDX-License-Identifier: AGPL-3.0-only
"""Piano-roll dynamics and controller editing, including the on-disk MIDI result."""

from __future__ import annotations

import mido
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from namioto import midi
from namioto.channels import Channel
from namioto.project import MidiEvent, MidiTrackInfo
from namioto.tempo_map import TempoMap


def test_velocity_editor_changes_selected_notes_and_is_undoable(midi_window) -> None:
    midi_window.edit.select.click()
    midi_window.view.set_notes([(60, 0.0, 1.0, 0, 0, "", 48), (64, 1.0, 1.0, 0, 0, "", 80)])
    midi_window.view.undo_stack.clear()
    for note in midi_window.view.notes():
        note.setSelected(True)

    assert midi_window.velocity_editor.set_selected_velocity(103)
    assert [note.note.velocity for note in midi_window.view.notes()] == [103, 103]
    assert midi_window.view.undo_stack.count() == 1
    midi_window.view.undo()
    assert [note.note.velocity for note in midi_window.view.notes()] == [48, 80]
    midi_window.view.redo()
    assert [note.note.velocity for note in midi_window.view.notes()] == [103, 103]


def test_controller_editor_draws_moves_and_deletes_cc_points(midi_window) -> None:
    midi_window.edit.select.click()
    midi_window.view.set_notes([(60, 0.0, 1.0, 0)])
    midi_window.view.undo_stack.clear()
    lane = midi_window.velocity_editor
    lane.set_mode("cc")
    lane.set_controller(11)
    assert lane.set_controller_point(1.0, 40)
    assert [(event.time, event.value, event.control) for event in midi_window.view.midi_events] == [(0.5, 40, 11)]
    assert midi_window.view.undo_stack.count() == 1
    midi_window.view.undo()
    assert midi_window.view.midi_events == ()
    midi_window.view.redo()
    assert midi_window.view.midi_events[0].value == 40

    assert lane.set_controller_point(1.0, 95)
    assert [(event.time, event.value) for event in midi_window.view.midi_events] == [(0.5, 95)]
    assert lane.delete_controller_point(1.0)
    assert midi_window.view.midi_events == ()
    midi_window.view.undo()
    assert [(event.time, event.value) for event in midi_window.view.midi_events] == [(0.5, 95)]


def test_velocity_editor_exports_edited_velocity(tmp_path, midi_window) -> None:
    midi_window.edit.select.click()
    midi_window.view.set_notes([(60, 0.0, 1.0, 0, 0, "", 48)])
    midi_window.view.notes()[0].setSelected(True)
    assert midi_window.velocity_editor.set_selected_velocity(111)
    target = tmp_path / "velocity.mid"
    assert midi_window.export_midi(target, preset="standard")
    imported = midi.read(target, wavetone=False)
    assert [note.velocity for note in imported.notes] == [111]


def test_release_and_velocity_respect_selection_lock_and_bounds(midi_window, qt_app) -> None:
    view = midi_window.view
    view.set_channels([Channel(channel=0), Channel(channel=1, lock=True)])
    view.set_notes([(60, 1, 1), (64, 1, 1, 1), (67, 3, 1)])
    midi_window.edit.select.click()
    editor = midi_window.velocity_editor
    for item in view.notes()[:2]:
        item.setSelected(True)
    view.undo_stack.clear()
    midi_window.project_dirty = False
    assert editor.set_selected_velocity(0)
    assert midi_window.project_dirty
    assert not editor.set_selected_velocity(1)
    assert [item.note.velocity for item in view.notes()] == [1, 100, 100]
    editor.set_mode("release_velocity")
    qt_app.processEvents()
    editor.value.setValue(200)
    editor.apply.click()
    assert [item.note.release_velocity for item in view.notes()] == [127, 0, 0]
    assert view.undo_stack.count() == 2
    view.undo()
    assert [item.note.release_velocity for item in view.notes()] == [0, 0, 0]
    view.set_active_channel(1)
    editor.set_mode("cc")
    assert not editor.set_controller_point(0, 64)
    assert not view.midi_events


def test_event_identity_tempo_bounds_and_dirty_state(midi_window) -> None:
    midi_window.edit.select.click()
    view = midi_window.view
    view.set_tempo(TempoMap.from_pairs([(0, 120), (2, 60)]))
    view.set_channels([Channel(channel=0), Channel(channel=3)])
    view.set_active_channel(3)
    original = (
        MidiEvent(2, "control_change", 3, 43, 1, track=2, seq=9),
        MidiEvent(2, "control_change", 0, 23, 11, track=3, seq=2),
        MidiEvent(2, "control_change", 3, 56, 11, track=3, seq=4),
        MidiEvent(2, "aftertouch", 3, 7, track=3, seq=5),
    )
    view.midi_events = original
    view.undo_stack.clear()
    midi_window.project_dirty = False
    editor = midi_window.velocity_editor
    editor.set_mode("cc")
    editor.set_controller(11)
    assert editor.set_controller_point(3, 240)
    assert midi_window.project_dirty
    assert view.midi_events == (*original[:2], original[2]._replace(value=127), original[3])
    assert not editor.set_controller_point(3, 127)
    assert not editor.delete_controller_point(4)
    assert view.undo_stack.count() == 1
    editor.set_mode("pitchwheel")
    assert editor.set_controller_point(3, -9000)
    assert editor.set_controller_point(4, 9000)
    assert [(e.time, e.channel, e.value) for e in view.midi_events if e.type == "pitchwheel"] == [
        (2.0, 3, -8192),
        (3.0, 3, 8191),
    ]
    view.undo()
    view.undo()
    view.undo()
    assert view.midi_events == original


def test_project_and_daw_keep_source_order_after_edit(midi_window, tmp_path) -> None:
    midi_window.edit.select.click()
    view = midi_window.view
    view.midi_tracks = (MidiTrackInfo(0, "Piano", 0, (0,)),)
    view.midi_ppq = 960
    view.midi_events = (MidiEvent(0, "control_change", 0, 42, 11, track=0, seq=1),)
    view.set_notes([(64, 0, 1, 0, 1, "la", 78, 31, 0, (0, 2))])
    view.notes()[0].setSelected(True)
    editor = midi_window.velocity_editor
    assert editor.set_selected_velocity(94)
    editor.set_mode("release_velocity")
    assert editor.set_selected_velocity(51)
    editor.set_mode("cc")
    editor.set_controller(11)
    assert editor.set_controller_point(0, 45)
    editor.set_mode("pitchwheel")
    assert editor.set_controller_point(0.5, -3600)
    path = tmp_path / "edited.nto"
    assert midi_window.save_project(path)
    assert midi_window.load_project(path)
    assert view.notes()[0].note.seq == (0, 2)
    assert view.notes()[0].note.lyric == "la"
    target = tmp_path / "edited.mid"
    assert midi_window.export_midi(target, preset="daw")
    output = mido.MidiFile(target, charset="utf-8")
    assert output.ticks_per_beat == 960
    events = [msg for msg in output.tracks[0] if not msg.is_meta]
    assert [msg.type for msg in events] == ["note_on", "control_change", "pitchwheel", "note_off"]
    assert (events[0].velocity, events[1].value, events[2].pitch, events[3].velocity) == (94, 45, -3600, 51)
    assert (events[2].time, events[3].time) == (480, 480)


@pytest.fixture
def opened(midi_window, qt_app):
    midi_window.edit.select.click()
    midi_window.show()
    view = midi_window.view
    view.set_zoom(96, 16)
    view.centerOn(10, 60)
    view.snap = 0.25
    qt_app.processEvents()
    return midi_window


def position(window, beat, value) -> QPoint:
    canvas = window.velocity_editor.canvas
    x = window.view.mapFromScene(QPointF(beat, 0)).x() + canvas.origin().x()
    return QPoint(x, canvas.y_for_value(value))


LEFT = Qt.MouseButton.LeftButton


def test_velocity_sweep_one_step_and_escape(opened) -> None:
    view = opened.view
    view.set_notes([(60, 9, 1), (64, 10, 1), (67, 11, 1)])
    view.undo_stack.clear()
    canvas = opened.velocity_editor.canvas
    QTest.mousePress(canvas, LEFT, pos=position(opened, 9, 20))
    QTest.keyClick(canvas, Qt.Key.Key_Escape)
    QTest.mouseRelease(canvas, LEFT, pos=position(opened, 11, 80))
    assert view.undo_stack.count() == 0
    assert [item.note.velocity for item in view.notes()] == [100, 100, 100]
    QTest.mousePress(canvas, LEFT, pos=position(opened, 9, 20))
    QTest.mouseRelease(canvas, LEFT, pos=position(opened, 11, 80))
    assert [item.note.velocity for item in view.notes()] == pytest.approx([20, 50, 80], abs=1)
    assert view.undo_stack.count() == 1
    view.undo()
    assert [item.note.velocity for item in view.notes()] == [100, 100, 100]


def test_controller_drag_snap_numeric_delete_and_escape(opened) -> None:
    view = opened.view
    view.set_offset(0.05)
    editor = opened.velocity_editor
    editor.set_mode("cc")
    editor.set_controller(64)
    canvas = editor.canvas
    view.undo_stack.clear()
    QTest.mouseClick(canvas, LEFT, pos=position(opened, 10.03, 127))
    (point,) = view.midi_events
    assert (point.time, point.control, point.value) == (5.05, 64, 127)
    QTest.mousePress(canvas, LEFT, pos=position(opened, 10.1, 127))
    QTest.keyClick(canvas, Qt.Key.Key_Escape)
    QTest.mouseRelease(canvas, LEFT, pos=position(opened, 11.1, 0))
    assert view.midi_events == (point,)
    QTest.mousePress(canvas, LEFT, pos=position(opened, 10.1, 127))
    QTest.mouseRelease(canvas, LEFT, pos=position(opened, 11.1, 0))
    assert view.midi_events == (point._replace(time=5.55, value=0),)
    assert view.undo_stack.count() == 2
    editor.value.setValue(70)
    editor.apply.click()
    assert view.midi_events[0].value == 70
    QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=position(opened, 11.1, 70))
    assert view.midi_events == ()
    view.undo()
    assert view.midi_events[0].value == 70


def test_visibility_tracks_edit_mode_and_menu(opened) -> None:
    action = opened._actions["velocity-editor"]
    editor = opened.velocity_editor
    assert editor.isVisible() and action.isChecked()
    action.trigger()
    assert not editor.isVisible()
    action.trigger()
    assert editor.isVisible()
    opened.edit.mode.click()
    assert not editor.isVisible() and not action.isChecked()
    action.trigger()
    assert opened.view.edit_mode and editor.isVisible()


def test_empty_roll_keeps_mode_picker_but_saves_space_for_the_first_note(opened) -> None:
    editor = opened.velocity_editor
    assert editor.mode_box.isVisible() and not editor.canvas.isVisible()
    editor.set_mode("cc")
    assert editor.canvas.isVisible()
    editor.set_mode("velocity")
    opened.view.add_note(60, 1, 1)
    assert editor.canvas.isVisible()


def test_click_at_dense_onset_ignores_adjacent_notes_and_other_channels(opened) -> None:
    view = opened.view
    view.set_channels([Channel(channel=0), Channel(channel=1)])
    view.set_notes([(60, 10, 1), (64, 10.05, 1), (67, 10, 1, 1)])
    QTest.mouseClick(opened.velocity_editor.canvas, LEFT, pos=position(opened, 10, 127))
    assert [n.note.velocity for n in view.notes()] == [127, 100, 100]
    view.notes()[2].setSelected(True)
    QTest.mouseClick(opened.velocity_editor.canvas, LEFT, pos=position(opened, 10, 1))
    assert [n.note.velocity for n in view.notes()] == [127, 100, 1]


def test_cc_sweep_and_reverse_are_one_undo_step(opened) -> None:
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QMouseEvent

    view = opened.view
    editor = opened.velocity_editor
    editor.set_mode("cc")
    editor.set_controller(1)
    canvas = editor.canvas
    view.snap = 1 / 3
    view.undo_stack.clear()
    QTest.mousePress(canvas, LEFT, pos=position(opened, 9, 0))
    pos = QPointF(position(opened, 11, 127))
    canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove,
            pos,
            canvas.mapToGlobal(pos),
            Qt.MouseButton.NoButton,
            LEFT,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert not view.midi_events
    QTest.mouseRelease(canvas, LEFT, pos=position(opened, 10, 64))
    points = sorted(view.midi_events)
    assert len(points) == 7
    assert [p.time for p in points] == pytest.approx([4.5 + i / 6 for i in range(7)])
    assert [p.value for p in points] == pytest.approx([0, 21, 42, 64, 85, 106, 127], abs=1)
    assert view.undo_stack.count() == 1
    view.undo()
    assert not view.midi_events


def test_click_can_pick_and_delete_one_of_two_same_time_bends(opened) -> None:
    view = opened.view
    first = MidiEvent(5.036, "pitchwheel", 0, 152, track=3, seq=9)
    last = MidiEvent(5.036, "pitchwheel", 0, -4302, track=4, seq=12)
    view.midi_events = (first, last)
    editor = opened.velocity_editor
    editor.set_mode("pitchwheel")
    canvas = editor.canvas
    view.undo_stack.clear()
    QTest.mouseClick(canvas, LEFT, pos=position(opened, 10.072, 152))
    assert editor.value.value() == 152 and not view.undo_stack.count()
    editor.value.setValue(253)
    editor.apply.click()
    assert view.midi_events == (first._replace(value=253), last)
    QTest.keyClick(canvas, Qt.Key.Key_Delete)
    assert view.midi_events == (last,)
    view.undo()
    assert view.midi_events == (first._replace(value=253), last)


def test_cc7_at_start_tracks_channel_card_without_touching_later_events(opened) -> None:
    view = opened.view
    editor = opened.velocity_editor
    editor.set_mode("cc")
    editor.set_controller(7)
    view.set_channel_field(0, volume=83)
    assert editor.set_controller_point(2, 46)
    assert view.channels[0].volume == 83
    assert editor.set_controller_point(0, 74)
    assert view.channels[0].volume == 74
    assert [(p.time, p.value) for p in view.midi_events] == [(0, 74), (1, 46)]
    view.undo()
    assert view.channels[0].volume == 83
    assert [(p.time, p.value) for p in view.midi_events] == [(0, 83), (1, 46)]


def test_alt_inserts_off_grid_bend_and_preserves_time_on_vertical_drag(opened) -> None:
    editor = opened.velocity_editor
    editor.set_mode("pitchwheel")
    canvas = editor.canvas
    QTest.mouseClick(canvas, LEFT, Qt.KeyboardModifier.AltModifier, position(opened, 10.125, 0))
    (point,) = opened.view.midi_events
    assert point == MidiEvent(5.0625, "pitchwheel", 0, 0)
    QTest.mousePress(canvas, LEFT, pos=position(opened, 10.125, 0))
    QTest.mouseRelease(canvas, LEFT, pos=position(opened, 10.125, -8192))
    assert opened.view.midi_events == (point._replace(value=-8192),)


def test_numeric_entry_accepts_enter_and_delete_menu_targets_point(opened, qt_app) -> None:
    view = opened.view
    view.set_notes([(60, 10, 1)])
    view.notes()[0].setSelected(True)
    qt_app.processEvents()
    editor = opened.velocity_editor
    editor.value.setFocus()
    editor.value.selectAll()
    QTest.keyClicks(editor.value, "53")
    QTest.keyClick(editor.value, Qt.Key.Key_Return)
    assert view.notes()[0].note.velocity == 53
    editor.set_mode("cc")
    QTest.mouseClick(editor.canvas, LEFT, pos=position(opened, 10, 127))
    assert len(view.midi_events) == 1
    opened._actions["delete"].trigger()
    assert view.midi_events == ()
    assert len(view.notes()) == 1


def test_replacing_events_invalidates_old_controller_selection(opened) -> None:
    editor = opened.velocity_editor
    editor.set_mode("cc")
    assert editor.set_controller_point(3, 50)
    opened.view.midi_events = ()
    assert not editor.apply.isEnabled()
    assert editor.set_controller_point(4, 100)
    assert opened.view.midi_events == (MidiEvent(2, "control_change", 0, 100, 11),)


def test_controller_cannot_write_outside_edit_mode(midi_window) -> None:
    editor = midi_window.velocity_editor
    editor.set_mode("cc")
    assert not editor.set_controller_point(0, 64)
    assert not midi_window.view.midi_events


def test_playhead_only_invalidates_narrow_visible_columns(opened, qt_app) -> None:
    from PySide6.QtCore import QEvent, QObject

    class Observer(QObject):
        def eventFilter(self, watched, event):
            if event.type() == QEvent.Type.Paint:
                areas.append(sum(r.width() for r in event.region()))
            return False

    editor = opened.velocity_editor
    editor.set_mode("pitchwheel")
    opened.view.set_playhead(4.5)
    qt_app.processEvents()
    areas = []
    observer = Observer(editor.canvas)
    editor.canvas.installEventFilter(observer)
    opened.view.set_playhead(5.25)
    qt_app.processEvents()
    assert areas and max(areas) <= 14


def test_pitchwheel_points_at_project_precision_form_one_value() -> None:
    from namioto.automation import ControllerLane

    lane = ControllerLane((), 1, None)
    events = lane.draw({0.1 + 0.2: 400, 0.3: 700})
    assert len(events) == 1
    assert events[0].value == 700


def test_new_automation_precedes_imported_note_at_same_tick_preserving_source_order(midi_window, tmp_path) -> None:
    midi_window.edit.select.click()
    view = midi_window.view
    view.midi_tracks = (MidiTrackInfo(0, "Piano", 0, (0,)),)
    view.midi_events = (
        MidiEvent(0, "program_change", 0, 32, track=0, seq=0),
        MidiEvent(0, "control_change", 0, 127, 64, track=0, seq=2),
    )
    view.set_notes([(64, 0, 1, 0, 1, "", 78, 31, 0, (1, 3))])
    editor = midi_window.velocity_editor
    editor.set_mode("cc")
    editor.set_controller(11)
    assert editor.set_controller_point(0, 55)
    editor.set_mode("pitchwheel")
    assert editor.set_controller_point(0, 300)
    target = tmp_path / "setup.mid"
    assert midi_window.export_midi(target, preset="daw")
    track = mido.MidiFile(target).tracks[0]
    assert [(e.type, getattr(e, "control", None)) for e in track if not e.is_meta] == [
        ("program_change", None),
        ("control_change", 11),
        ("pitchwheel", None),
        ("note_on", None),
        ("control_change", 64),
        ("note_off", None),
    ]


def test_later_cc7_does_not_remove_initial_channel_volume(midi_window, tmp_path) -> None:
    midi_window.edit.select.click()
    midi_window.view.set_channels([Channel(channel=0, volume=82)])
    midi_window.view.add_note(64, 0, 2)
    editor = midi_window.velocity_editor
    editor.set_mode("cc")
    editor.set_controller(7)
    assert editor.set_controller_point(1, 42)
    target = tmp_path / "automation.mid"
    assert midi_window.export_midi(target, preset="standard")
    data = midi.read(target, wavetone=False)
    assert [(e.time, e.value) for e in data.events if e.control == 7] == [(0, 82), (0.5, 42)]


def test_controller_list_marks_existing_curves_on_current_channel(opened) -> None:
    view = opened.view
    view.set_channels([Channel(channel=0), Channel(channel=2)])
    view.midi_events = (MidiEvent(2, "control_change", 2, 63, 74),)
    editor = opened.velocity_editor
    editor.set_mode("cc")
    assert editor.controller.count() == 128
    blank = editor.controller.itemText(74)
    editor.channel.setCurrentIndex(editor.channel.findData(2))
    assert view.active_channel == 2
    assert editor.controller.itemText(74) != blank
    editor.set_controller(74)
    assert editor.delete_controller_point(4)
    assert editor.controller.itemText(74) == blank
    view.undo()
    assert editor.controller.itemText(74) != blank


def test_hide_button_and_tool_switches_respect_menu_setting(opened) -> None:
    from PySide6.QtWidgets import QToolButton

    editor = opened.velocity_editor
    editor.findChild(QToolButton).click()
    assert not editor.isVisible() and not opened._actions["velocity-editor"].isChecked()
    opened.edit.pen.click()
    assert not editor.isVisible()
    opened._actions["velocity-editor"].trigger()
    assert editor.isVisible()
