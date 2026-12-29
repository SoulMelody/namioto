# SPDX-License-Identifier: AGPL-3.0-only
"""Transcription of time selections in the ruler, roll and Audio Sources panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QMessageBox

from namioto.analysis import transcription
from namioto.channels import Channel
from namioto.document import note_to_row
from namioto.project import MidiEvent
from namioto.tempo_map import TempoMap
from namioto.ui.transcription_dialog import TranscriptionDialog

from .helpers import parameter_writer
from .test_transcription import fake_job


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "excerpt.wav"
    sf.write(path, np.zeros(64000, dtype=np.float32), 16000, subtype="FLOAT")
    return str(path)


@pytest.fixture
def jobs(monkeypatch):
    seen = []

    def run(path, parameters, time_range=None):
        seen.append((path, time_range))
        return fake_job([("done", [(2, 2.5, 64)], [])])(path, parameters)

    monkeypatch.setattr("namioto.ui.transcription_dialog.start_job", run)
    monkeypatch.setattr("namioto.ui.transcription_dialog.devices.validate", lambda: None)
    return seen


def test_time_ruler_shift_drag_sets_visible_selection(own_window, recording, qt_app, monkeypatch):
    w = own_window
    w.audio_path = recording
    w.show()
    w.view.set_zoom(96, 16)
    w.view.center_on(8, 48)
    qt_app.processEvents()
    ruler = w.ruler

    def at(beat):
        return QPointF(ruler.origin().x() + w.view.mapFromScene(QPointF(beat, 0)).x(), 10).toPoint()

    before = ruler.grab().toImage()
    old_scroll = w.view.horizontalScrollBar().value()
    QTest.mousePress(ruler, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, at(6))
    QTest.mouseRelease(ruler, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, at(2))
    assert ruler.selection_range == (1.0, 3.0)
    assert ruler.grab().toImage() != before
    assert w.view.horizontalScrollBar().value() == old_scroll
    assert w.state.loop is None and not w.project_dirty
    seen = []
    monkeypatch.setattr(
        TranscriptionDialog, "exec", lambda d: seen.append(d.time_range()) or QDialog.DialogCode.Rejected
    )
    w._actions["transcribe-selection"].trigger()
    assert seen == [(1, 3)]
    w._clear_audio()
    assert ruler.selection_range is None


def test_full_transcription_dialog_defaults_to_whole_file(own_window):
    dialog = TranscriptionDialog("/tmp/song.wav", 120, parent=own_window)
    assert dialog.time_range() is None
    dialog.close()


def test_partial_dialog_launches_with_edited_range_and_offers_matching_cache(recording, jobs, monkeypatch):
    dialog = TranscriptionDialog(recording, 120, time_range=(1, 3))
    dialog.range_start.setValue(2)
    dialog._start()
    dialog._poll()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.time_range() == (2, 3)
    assert jobs == [(recording, (2, 3))]
    assert dialog.notes() == [(2, 2.5, 64)]
    assert transcription.find_run(recording, dialog.parameters()) is None
    assert transcription.find_run(recording, dialog.parameters(), (1, 3)) is None
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    repeat = TranscriptionDialog(recording, 120, time_range=(2, 3))
    repeat._start()
    assert repeat.notes() == dialog.notes() and len(jobs) == 1
    assert repeat.result() == QDialog.DialogCode.Accepted


@pytest.mark.parametrize("start,end", [(2, 1), (2, 2), (2, 5)])
def test_invalid_times_do_not_start_the_worker(recording, jobs, start, end):
    dialog = TranscriptionDialog(recording, 120, time_range=(1, 3))
    dialog.range_start.setValue(start)
    dialog.range_end.setValue(end)
    dialog._start()
    assert not jobs
    assert dialog.result() != QDialog.DialogCode.Accepted and dialog.run_button.isEnabled()
    assert dialog.progress_label.text() != "Ready"
    dialog.close()


def test_selection_and_manual_entry_write_only_to_active_channel(own_window, recording, jobs, monkeypatch):
    w = own_window
    w.audio_path = recording
    w.edit.select.click()
    w.view.set_channels([Channel(channel=0), Channel(channel=3)])
    w.view.set_active_channel(3)
    w.view.set_notes([(60, 4, 1, 0, 14, "other"), (61, 2, 4, 3, 15, "old"), (62, 7, 1, 3, 16, "after")])
    w.view.notes()[1].setSelected(True)
    w.transport.grid_offset.setValue(75)
    w.view.undo_stack.clear()
    prompts = []

    def accept(dialog):
        assert dialog.time_range() == (1, 3)
        dialog.range_start.setValue(2.0)
        dialog._start()
        dialog._poll()
        dialog.offset = 0.3
        return dialog.result()

    monkeypatch.setattr(
        QMessageBox, "question", lambda _w, _t, text: prompts.append(text) or QMessageBox.StandardButton.Yes
    )
    monkeypatch.setattr(TranscriptionDialog, "exec", accept)
    w._actions["transcribe-selection"].trigger()
    assert len(prompts) == 1 and "3" in prompts[0]
    assert jobs == [(recording, (2, 3))]
    assert w.transport.grid_offset.value() == 75
    assert w.view.undo_stack.count() == 1
    assert sorted((n.id, n.channel, n.start, n.end) for n in w.view.notes() if n.id <= 16) == [
        (14, 0, 4, 5),
        (15, 3, 2, 4),
        (16, 3, 7, 8),
    ]
    assert [(n.start, n.end, n.channel) for n in w.view.notes() if n.pitch == 64] == [(4, 5, 3)]
    w.view.undo()
    assert [n.id for n in w.view.selected_notes()] == [15]
    assert w.view.notes()[1].end == 6


def test_manual_start_without_selection_and_unarmed_loop(own_window, recording, monkeypatch):
    w = own_window
    w.audio_path = recording
    seen = []
    monkeypatch.setattr(
        TranscriptionDialog, "exec", lambda d: seen.append(d.time_range()) or QDialog.DialogCode.Rejected
    )
    w._actions["transcribe-selection"].trigger()
    assert len(seen) == 1 and seen[0] is not None
    w._loop_ends = [1.5, 3.25]
    w._actions["transcribe-selection"].trigger()
    assert seen[-1] == (1.5, 3.25)
    w._actions["transcribe"].trigger()
    assert seen[-1] is None


def test_stem_transcription_passes_actual_range_to_worker(own_window, recording, jobs, monkeypatch):
    w = own_window
    w.audio_path = "/tmp/mix.wav"
    w._stems = {"guitar": Path(recording)}
    w._loop_ends = [1.25, 3.0]
    w.view.add_note(60, 0, 1)

    def accept(dialog):
        assert dialog.time_range() == (1.25, 3)
        dialog._start()
        dialog._poll()
        return dialog.result()

    monkeypatch.setattr(TranscriptionDialog, "exec", accept)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("no overlapping notes"))
    assert w.transcribe_stem("guitar", engine="game", use_selection=True)
    assert jobs == [(recording, (1.25, 3))]
    assert [(n.pitch, n.start) for n in w.view.notes()] == [(60, 0), (64, 4)]


def test_tails_metadata_and_controller_events_survive_in_one_step(own_window):
    w = own_window
    view = w.view
    view.set_tempo(TempoMap.from_pairs([(0, 120), (4, 60)]))
    view.set_channels([Channel(channel=0), Channel(channel=1)])
    view.midi_events = (MidiEvent(2, "control_change", 0, 45, 11, track=1, seq=9),)
    view.set_notes(
        [
            (50, 0, 3, 0, 101, "before", 61, 21, 2, (0, 1)),
            (51, 5, 2, 0, 102, "after", 62),
            (60, 3, 2, 0, 103, "replace", 63),
            (48, 4, 1, 1, 104, "other", 64),
            (52, 2, 4, 0, 105, "held", 80, 42, 3, (2, 3)),
            (53, 4, 2, 0, 106, "right", 78, 2, 1, (4, 5)),
        ]
    )
    before = view._capture()
    view.undo_stack.clear()
    w.project_dirty = False
    assert w._adopt_transcription([(1.2, 2.5, 64), (2.5, 3.4, 65)], time_range=(1.5, 3))
    after = view._capture()
    assert after.midi_events == before.midi_events
    assert after.tempo == before.tempo
    assert view.undo_stack.count() == 1 and w.project_dirty
    kept = {n.id: note_to_row(n.note) for n in view.notes()}
    assert 103 not in kept
    for row in (before.notes[0], before.notes[1], before.notes[3]):
        assert kept[row[4]] == row
    assert kept[105] == (52, 2, 1, 0, 105, "held", 80, 42, 3, ())
    assert kept[106] == (53, 5, 1, 0, 106, "right", 78, 2, 1, ())
    assert [(n.start, n.end, n.note.lyric) for n in view.notes() if n.pitch == 52] == [(2, 3, "held"), (5, 6, "")]
    assert [(n.start, n.end) for n in view.notes() if n.pitch in (64, 65)] == [(3, 4.5), (4.5, 5)]
    view.undo()
    assert view._capture() == before
    view.redo()
    assert view._capture() == after


def test_partial_muscriptor_keeps_chords_and_snaps_to_project_after_tempo_change(own_window, recording):
    tempo = TempoMap.from_pairs([(0, 120), (4, 60)])
    dialog = TranscriptionDialog(recording, 120, time_range=(2.1, 3.6), engine="muscriptor", tempo_map=tempo)
    parameter_writer(dialog, "quantize")(2)
    dialog._parameters = dialog.parameters()
    found = [(2.14, 2.68, 60), (2.14, 2.68, 64), (3.1, 3.59, 66)]
    dialog._parts = [("violin", 40, found)]
    dialog._settle(found, save=False)
    expected = [(2.1, 2.5, 60), (2.1, 2.5, 64), (3.0, 3.5, 66)]
    assert dialog.notes() == expected
    assert dialog.parts() == [("violin", 40, expected)]
    dialog.close()


def test_local_parts_use_free_channels_and_do_not_replace_matching_names(own_window):
    w = own_window
    w.view.set_channels([Channel(channel=0, name="violin"), Channel(channel=2, name="cello", lock=True)])
    w.view.midi_events = (MidiEvent(0, "control_change", 1, 100, 7),)
    w.view.set_notes([(60, 4, 2, 0, 103, "keep"), (48, 4, 2, 2, 104, "other")])
    w.view.undo_stack.clear()
    before = w.view._capture()
    parts = [("violin", 40, [(1.5, 2.5, 64), (2.5, 3, 65)]), ("cello", 42, [(2, 3.5, 50)]), ("drums", 0, [(4, 5, 45)])]
    assert w._adopt_parts(parts, time_range=(2, 3))
    assert [note_to_row(n.note) for n in w.view.notes()[:2]] == list(before.notes)
    assert [(n.channel, n.start, n.end, n.pitch) for n in w.view.notes()[2:]] == [
        (3, 4, 5, 64),
        (3, 5, 6, 65),
        (4, 4, 6, 50),
    ]
    assert [c.channel for c in w.view.channels] == [0, 2, 3, 4]
    w.view.undo()
    assert w.view._capture() == before


def test_locked_empty_and_invalid_ranges_are_no_ops(own_window):
    w = own_window
    w.view.set_channels([Channel(channel=0, lock=True), Channel(channel=1)])
    w.view.set_notes([(64, 0, 8, 0), (55, 0, 4, 1)])
    before = w.view._capture()
    w.view.undo_stack.clear()
    assert not w._adopt_transcription([(1, 3, 62)], time_range=(1, 2))
    assert not w._adopt_transcription([(3, 4, 62)], time_range=(1, 2), channel=1)
    assert not w._adopt_transcription([(1, 3, 62)], time_range=(float("nan"), 2), channel=1)
    assert w.view._capture() == before
    assert w.view.undo_stack.count() == 0


def test_local_separation_restores_time_once_on_fresh_and_cached_stems(monkeypatch, recording, tmp_path):
    from .test_transcription import source_writer

    span = (1.25, 3.0)
    stems = {"instrumental": tmp_path / "instrumental.wav"}
    stems["instrumental"].write_bytes(b"sample")
    stages = []
    cached = {}

    def split(audio, settings, time_range):
        stages.append(("split", time_range))
        cached[time_range] = stems
        return fake_job([("done", stems)])(audio, settings)

    def run(path, settings, time_range=None):
        stages.append(("transcribe", time_range))
        notes = [(0.25, 0.85, 60), (1.5, 2.1, 65)]
        return fake_job([("done", notes, [("cello", 42, notes)])])(path, settings)

    monkeypatch.setattr("namioto.ui.transcription_dialog.start_separation", split)
    monkeypatch.setattr("namioto.ui.transcription_dialog.start_job", run)
    monkeypatch.setattr("namioto.ui.transcription_dialog.devices.validate", lambda: None)
    monkeypatch.setattr(
        "namioto.analysis.separation.find_stems", lambda audio, model, time_range=None: cached.get(time_range)
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    for _ in range(2):
        dialog = TranscriptionDialog(recording, 120, time_range=span, engine="muscriptor")
        source_writer(dialog, "enabled")(True)
        dialog._start()
        dialog._poll()
        dialog._poll()
        assert dialog.notes() == [(1.5, 2.1, 60), (2.75, 3.0, 65)]
        assert dialog.parts() == [("cello", 42, dialog.notes())]
        assert dialog.result() == QDialog.DialogCode.Accepted
    assert stages == [("split", span), ("transcribe", None)]


def test_full_length_stem_is_cropped_once(own_window, recording, jobs, monkeypatch):
    from .test_transcription import source_writer

    path = Path(recording).with_name("vocals.wav")
    monkeypatch.setattr("namioto.analysis.separation.find_stems", lambda audio, model: {"vocals": path})
    dialog = TranscriptionDialog(recording, 120, time_range=(1.25, 3))
    source_writer(dialog, "enabled")(True)
    dialog._start()
    dialog._poll()
    assert jobs == [(str(path), (1.25, 3))]
    assert dialog.notes() == [(2, 2.5, 64)]


def test_local_muscriptor_option_keeps_locked_track_and_adds_parts(own_window, recording, monkeypatch):
    w = own_window
    w.audio_path = recording
    w.view.set_channels([Channel(channel=0, lock=True)])
    w.view.set_notes([(48, 2, 4, 0, 43)])
    w.ruler.selection_range = (1, 3)
    w.view.undo_stack.clear()

    def accept(dialog):
        parameter_writer(dialog, "engine")("muscriptor")
        dialog.new_parts.setChecked(True)
        assert dialog._confirm_target()
        dialog._parameters = dialog.parameters()
        dialog._parts = [("violin", 40, [(1, 2, 61)]), ("cello", 42, [(2, 3, 50)])]
        dialog._settle([(1, 2, 61), (2, 3, 50)], save=False)
        return dialog.result()

    monkeypatch.setattr(TranscriptionDialog, "exec", accept)
    w._open_transcription(selection_only=True)
    assert [(n.channel, n.pitch) for n in w.view.notes()] == [(0, 48), (1, 61), (2, 50)]
    assert w.view.undo_stack.count() == 1
    w.view.undo()
    assert [n.id for n in w.view.notes()] == [43]


def test_declining_local_overwrite_leaves_existing_notes_and_cache_alone(own_window, recording, monkeypatch, jobs):
    w = own_window
    w.audio_path = recording
    w.ruler.selection_range = (1.0, 3.0)
    w.view.set_notes([(60, 1, 6)])
    before = w.view._capture()
    w.view.undo_stack.clear()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)

    def decline(dialog):
        dialog._start()
        return dialog.result()

    monkeypatch.setattr(TranscriptionDialog, "exec", decline)
    w._open_transcription(selection_only=True)
    assert not jobs and w.view._capture() == before and not w.view.undo_stack.count()
    assert not transcription.load_runs(recording)


def test_sources_panel_accepts_ruler_then_selected_notes(own_window, recording, monkeypatch):
    w = own_window
    w.audio_path = recording
    w.sources_panel.range_check.setChecked(True)
    w.ruler.selection_range = (1, 2)
    w.edit.select.click()
    w.view.add_note(67, 2, 3).setSelected(True)
    seen = []
    monkeypatch.setattr(
        TranscriptionDialog, "exec", lambda dialog: seen.append(dialog.time_range()) or QDialog.DialogCode.Rejected
    )
    w._transcribe_panel_source()
    w.ruler.clear_selection()
    w._transcribe_panel_source()
    assert seen == [(1, 2), (1, 2.5)]


def test_new_channel_option_never_replaces_active_channel_when_cache_lacks_parts(own_window, recording, monkeypatch):
    w = own_window
    w.audio_path = recording
    w.ruler.selection_range = (1, 3)
    w.view.add_note(62, 2, 2)
    before = w.view._capture()

    def accept(dialog):
        parameter_writer(dialog, "engine")("muscriptor")
        dialog.new_parts.setChecked(True)
        dialog._parameters = dialog.parameters()
        dialog._settle([(1, 2, 72)], save=False)
        return dialog.result()

    monkeypatch.setattr(TranscriptionDialog, "exec", accept)
    w._open_transcription(selection_only=True)
    assert w.view._capture() == before


def test_local_transcription_cannot_replace_whole_channel_when_no_result(own_window, recording, monkeypatch):
    w = own_window
    w.audio_path = recording
    w.ruler.selection_range = (1, 3)
    w.view.add_note(62, 2, 2)
    before = w.view._capture()

    def empty(dialog):
        dialog._settle([(0, 1, 60), (3, 4, 60)], save=False)
        assert not dialog.notes()
        assert dialog.result() != QDialog.DialogCode.Accepted
        return dialog.result()

    monkeypatch.setattr(TranscriptionDialog, "exec", empty)
    w._open_transcription(selection_only=True)
    assert w.view._capture() == before


def test_local_transcription_default_end_fits_short_recording(own_window, recording):
    own_window.audio_path = recording
    assert own_window._transcription_range() == (0, 4)
