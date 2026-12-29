# SPDX-License-Identifier: AGPL-3.0-only
"""The roll's pitch overlay, brush gestures, analysis and project lifecycle."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtTest import QTest

from namioto import project
from namioto.document import PITCH_MAX
from namioto.harmony import Harmony
from namioto.interaction import Tool
from namioto.pitch_curve import PitchCurve
from namioto.tempo_map import TempoMap

LEFT = Qt.MouseButton.LeftButton
RIGHT = Qt.MouseButton.RightButton


@pytest.fixture
def editor(own_window, qt_app):
    w = own_window
    w.show()
    w.view.set_tempo(TempoMap.single(120))
    w.view.set_zoom(200, 32)
    w.view.center_on(2, PITCH_MAX - 60)
    w.view.set_notes([(60, 0, 3, 0, 1, "", 92, 27)])
    w.view.notes()[0].setSelected(True)
    w.view.midi_events = (project.MidiEvent(0.25, "pitchwheel", 0, 1024),)
    w.view.set_harmony(Harmony(key="C"))
    w.view.undo_stack.clear()
    w.project_dirty = False
    qt_app.processEvents()
    return w


def point(view, frame, pitch):
    return view.mapFromScene(QPointF(view.to_beats(frame / 100), PITCH_MAX + 0.5 - pitch))


def test_draw_one_undo_step_without_touching_notes_or_midi(editor, tmp_path):
    w, v = editor, editor.view
    before = v._capture()
    assert "edit-pitch" in w._actions
    w._actions["edit-pitch"].trigger()
    assert v.tool is Tool.PITCH and w.edit.pitch.isChecked()
    start, end = point(v, 50, 60.25), point(v, 100, 61.75)
    QTest.mousePress(v.viewport(), LEFT, pos=start)
    QTest.mouseMove(v.viewport(), end)
    assert v.gesture_active and v._capture() == before and not w.project_dirty
    QTest.mouseRelease(v.viewport(), LEFT, pos=end)
    assert not v.gesture_active
    curve = v.pitch_curve
    assert curve.at(50) == pytest.approx(60.25)
    assert curve.at(75) == pytest.approx(61)
    assert curve.at(100) == pytest.approx(61.75)
    assert v._capture().notes == before.notes and v.midi_events == before.midi_events
    assert v.harmony == before.harmony and v._capture().selected == before.selected
    assert w.project_dirty and v.undo_stack.count() == 1
    v.undo()
    assert v._capture() == before
    v.redo()
    assert v.pitch_curve == curve
    path = tmp_path / "pitch.nto"
    assert w.save_project(path) and w.new_project()
    assert v.pitch_curve == PitchCurve()
    assert w.load_project(path) and v.pitch_curve == curve
    assert not w.project_dirty and v.undo_stack.count() == 0
    w.reset_document()
    assert v.pitch_curve == PitchCurve()


def test_cancel_toggle_and_erase_restore(editor):
    v = editor.view
    curve = PitchCurve().analyse(50, [60] * 60)
    v.set_pitch_curve(curve)
    editor.edit.pitch.click()
    editor.project_dirty = False
    a, b = point(v, 50, 60), point(v, 100, 60)
    QTest.mousePress(v.viewport(), LEFT, pos=a)
    QTest.mouseMove(v.viewport(), b)
    QTest.keyClick(v, Qt.Key.Key_Escape)
    QTest.mouseRelease(v.viewport(), LEFT, pos=b)
    assert v.pitch_curve == curve and not editor.project_dirty and not v.undo_stack.count()
    QTest.mousePress(v.viewport(), RIGHT, pos=b)
    QTest.mouseRelease(v.viewport(), RIGHT, pos=a)
    assert v.pitch_curve.at(75) is None and v.pitch_curve.at(101) == 60
    assert v.channel_menu(v.mapToScene(a)) is None
    QTest.mousePress(v.viewport(), LEFT, Qt.KeyboardModifier.AltModifier, pos=a)
    QTest.mouseRelease(v.viewport(), LEFT, Qt.KeyboardModifier.AltModifier, pos=b)
    assert v.pitch_curve == curve
    QTest.keyClick(v, Qt.Key.Key_Delete)
    assert len(v.notes()) == 1
    toggle = editor._actions["pitch-curve"]
    toggle.trigger()
    assert not v.pitch_visible and v.tool is not Tool.PITCH
    editor.edit.pitch.click()
    assert toggle.isChecked() and v.pitch_visible
    editor.edit.pen.click()
    assert not editor.edit.pitch.isChecked() and v.tool is Tool.PEN


def test_curve_path_breaks_at_silence_and_follows_tempo(editor):
    from namioto.ui.pitch_overlay import curve_path

    v = editor.view
    v.set_pitch_curve(PitchCurve().analyse(99, [60, 60.5, None, 62, 63]))
    v.set_tempo(TempoMap.from_pairs([(0, 120), (2, 60)]))
    path = curve_path(v, QRectF(0, 0, 4, 88))
    nodes = [path.elementAt(i) for i in range(path.elementCount())]
    assert len([n for n in nodes if n.isMoveTo()]) == 2
    assert nodes[0].x == pytest.approx(1.98)
    assert nodes[0].y == pytest.approx(PITCH_MAX - 60 + 0.5)
    assert any(n.x == pytest.approx(2.02) and n.y == pytest.approx(PITCH_MAX - 62 + 0.5) for n in nodes)
    assert curve_path(v, QRectF(8, 0, 4, 88)).isEmpty()
    v.set_pitch_curve(PitchCurve().edit({5500: 61.6}))
    assert v.content_beats() > v.to_beats(55)
    assert not curve_path(v, QRectF(50, 0, 10, 88)).isEmpty()


def test_brush_smooths_and_tool_switch_discards_preview(editor):
    w, v = editor, editor.view
    curve = PitchCurve().analyse(49, [60, 65, 60, None, 83])
    v.set_pitch_curve(curve)
    w.edit.pitch.click()
    a = point(v, 50, 60)
    QTest.mouseClick(v.viewport(), LEFT, Qt.KeyboardModifier.ShiftModifier, pos=a)
    assert v.pitch_curve.at(50) == pytest.approx((60 + 65 + 60) / 3)
    assert v.pitch_curve.at(53) == 83
    changed = v.pitch_curve
    QTest.mousePress(v.viewport(), LEFT, pos=a)
    w.edit.select.click()
    QTest.mouseRelease(v.viewport(), LEFT, pos=a)
    assert not v.gesture_active and v.pitch_curve == changed and v.undo_stack.count() == 1


def finish_job(dialog, pump):
    for _ in range(400):
        if dialog.worker is None:
            return
        pump(0.01)
    pytest.fail("Pitch worker did not finish")


def test_analysis_preview_uses_selected_stem_and_is_atomic(editor, monkeypatch, tmp_path, pump):
    from namioto.ui.pitch_dialog import PitchDialog

    w, v = editor, editor.view
    source = tmp_path / "vocals.wav"
    w.audio_path = str(tmp_path / "mix.wav")
    w._stems = {"vocals": source}
    w.sources_panel.set_sources(w._stems, selected="vocals", notify=False)
    w.ruler.selection_range = (1.0, 1.03)
    v.set_pitch_curve(PitchCurve().analyse(99, [66] * 6).edit({99: 68, 102: 69, 104: None}))
    before = v._capture()
    w.project_dirty = False
    runs = []

    def run(path, span, **options):
        runs.append((path, span, options["threshold"], options["a4"]))
        options["progress"](100)
        return 100, [64, None, 66.3]

    def confirm(d):
        assert d.time_range() == (1, 1.03)
        d.analyse_button.click()
        finish_job(d, pump)
        assert d.apply_button.isEnabled()
        assert v._capture() == before and not w.project_dirty
        d.threshold.setValue(0.14)
        assert not d.apply_button.isEnabled() and d.result_data is None
        d.analyse_button.click()
        finish_job(d, pump)
        d.apply_button.click()
        return d.result()

    monkeypatch.setattr("namioto.ui.pitch_dialog.analyse_pitch", run)
    monkeypatch.setattr(PitchDialog, "exec", confirm)
    w._actions["pitch-curve"].setChecked(False)
    w._actions["analyse-pitch"].trigger()
    assert runs == [(source, (1, 1.03), x, 440.0) for x in (0.06, 0.14)]
    assert v.pitch_visible and w._actions["pitch-curve"].isChecked()
    assert [v.pitch_curve.at(i) for i in range(99, 105)] == [68, 64, None, 66.3, 66, None]
    assert w.project_dirty and v.undo_stack.count() == 1
    v.undo()
    assert v._capture() == before


def test_whole_song_replaces_previously_drawn_tail_and_stale_results_are_dropped(editor, monkeypatch, pump):
    from namioto.ui.pitch_dialog import PitchDialog

    w, v = editor, editor.view
    w.audio_path = "mix.wav"
    v.set_pitch_curve(PitchCurve().edit({600: 60}))
    original = v.pitch_curve
    monkeypatch.setattr("namioto.ui.pitch_dialog.analyse_pitch", lambda *a, **kw: (0, [62, 63.5]))

    def confirm(d):
        d.scope.setCurrentIndex(d.scope.count() - 1)
        assert d.time_range() is None
        d.analyse_button.click()
        finish_job(d, pump)
        d.apply_button.click()
        return d.result()

    monkeypatch.setattr(PitchDialog, "exec", confirm)
    w._open_pitch()
    assert v.pitch_curve == PitchCurve().analyse(0, [62, 63.5])
    v.undo()
    assert v.pitch_curve == original

    def stale(d):
        w._audio_generation += 1
        return confirm(d)

    monkeypatch.setattr(PitchDialog, "exec", stale)
    w._open_pitch()
    assert v.pitch_curve == original


def test_pitch_worker_error_silence_and_cancel_never_commit(editor, monkeypatch, pump):
    import time

    from namioto.ui.pitch_dialog import PitchDialog

    w = editor
    assert w.audio_path is None
    w._open_pitch()
    assert w.statusBar().currentMessage()
    w.audio_path = "source.wav"
    before = w.view._capture()

    def fail(*args, **kwargs):
        raise ValueError("decoder error")

    def wait_cancel(*args, **kwargs):
        for _ in range(100):
            if kwargs["cancelled"]():
                break
            time.sleep(0.01)
        return 0, [50.0]

    def cancel(d):
        monkeypatch.setattr("namioto.ui.pitch_dialog.analyse_pitch", fail)
        d.analyse_button.click()
        finish_job(d, pump)
        assert not d.apply_button.isEnabled() and "decoder error" in d.summary.text()
        monkeypatch.setattr("namioto.ui.pitch_dialog.analyse_pitch", lambda *a, **kw: (0, [None]))
        d.analyse_button.click()
        finish_job(d, pump)
        assert not d.apply_button.isEnabled()
        monkeypatch.setattr("namioto.ui.pitch_dialog.analyse_pitch", wait_cancel)
        d.analyse_button.click()
        d.reject()
        finish_job(d, pump)
        assert d.result_data is None and not d.apply_button.isEnabled()
        return d.result()

    monkeypatch.setattr(PitchDialog, "exec", cancel)
    w._open_pitch()
    assert w.view._capture() == before and w.view.undo_stack.count() == 0


def test_pitch_history_does_not_rebuild_midi_and_interleaves_with_note_history(editor):
    v = editor.view
    note = v.notes()[0]
    changes = []
    v.notes_changed.connect(lambda: changes.append("note"))
    v.midi_events_changed.connect(lambda: changes.append("midi"))
    curve = PitchCurve().edit({100: 64.2})
    v.edit_pitch_curve(curve, "Draw")
    v.undo()
    v.redo()
    assert changes == [] and v.notes()[0] is note
    v.add_note(66, 4, 1)
    v.edit_pitch_curve(PitchCurve(), "Erase")
    v.undo()
    assert v.pitch_curve == curve and len(v.notes()) == 2
    v.undo()
    assert v.pitch_curve == curve and len(v.notes()) == 1
    v.undo()
    assert v.pitch_curve == PitchCurve() and len(v.notes()) == 1
    v.redo()
    v.redo()
    v.redo()
    assert v.pitch_curve == PitchCurve() and len(v.notes()) == 2


def test_pitch_action_stays_in_sync_with_exclusive_toolbar(editor):
    w, v = editor, editor.view
    edit = w._actions["edit-pitch"]
    edit.trigger()
    assert edit.isChecked() and w.edit.pitch.isChecked() and v.tool is Tool.PITCH
    edit.trigger()
    assert not edit.isChecked() and not w.edit.pitch.isChecked() and v.tool is not Tool.PITCH
    w._actions["pitch-curve"].setChecked(False)
    w.edit.pitch.click()
    assert edit.isChecked() and v.pitch_visible and w._actions["pitch-curve"].isChecked()
    w.edit.mode.click()
    assert not edit.isChecked() and not w.edit.pitch.isChecked()
