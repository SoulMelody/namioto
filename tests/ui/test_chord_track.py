# SPDX-License-Identifier: AGPL-3.0-only
"""Harmony edits, analysis preview and document lifecycle."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog

from namioto import midi, project
from namioto.channels import Channel
from namioto.harmony import Chord, Harmony
from namioto.tempo_map import TempoMap

from .helpers import make_spectrum


@pytest.fixture
def score(own_window):
    w = own_window
    w.view.set_channels([Channel(channel=0), Channel(channel=1, mute=True)])
    notes: list[tuple] = [
        (p, i * 4, 4, 0, 0, "", 90, 11, 1, (i * 10 + j, i * 10 + j + 3))
        for i, pitches in enumerate(((48, 64, 67), (53, 57, 60), (55, 59, 62, 65), (48, 64, 67)))
        for j, p in enumerate(pitches)
    ]
    notes.extend((p, 0, 16, 1) for p in (42, 46, 49))
    w.view.set_notes(notes)
    w.view.midi_events = (project.MidiEvent(2.5, "control_change", 0, 45, 11, track=1, seq=9),)
    w.view.undo_stack.clear()
    w.project_dirty = False
    return w


def test_open_preview_apply_history_and_persistence(score, tmp_path, monkeypatch):
    from namioto.ui.chord_track import HarmonyDialog

    w = score
    before = w.view._capture()

    def confirm(dialog):
        dialog.division.setCurrentIndex(dialog.division.findData("bar"))
        dialog.analyse()
        assert dialog.result_data.keys[0].key == "C"
        assert dialog.preview.rowCount() == 4
        assert dialog.key_box.currentData() == "C"
        assert w.view._capture() == before and not w.project_dirty
        dialog.apply_button.click()
        return dialog.result()

    monkeypatch.setattr(HarmonyDialog, "exec", confirm)
    w._actions["analyse-harmony"].trigger()
    applied = w.view.harmony
    assert [c.symbol for c in applied.chords] == ["C", "F", "G7", "C"]
    assert applied.key == "C" and w.project_dirty
    assert w.view.undo_stack.count() == 1
    assert w.view._capture().notes == before.notes and w.view.midi_events == before.midi_events
    assert w._actions["chord-track"].isChecked()
    w.view.undo()
    assert w.view._capture() == before
    w.view.redo()
    assert w.view.harmony == applied
    target = tmp_path / "score.nto"
    assert w.save_project(target)
    assert project.load(target).harmony == applied
    assert w.new_project()
    assert w.view.harmony == Harmony()
    assert w.load_project(target)
    assert w.view.harmony == applied and not w.project_dirty
    assert not w.view.undo_stack.count()
    w.reset_document()
    assert w.view.harmony == Harmony()


def test_selection_preview_does_not_change_global_key_and_cancel_is_safe(score, monkeypatch):
    from namioto.ui.chord_track import HarmonyDialog

    w = score
    original = Harmony((Chord(0, 16, "Dm7"),), "Dm")
    w.view.set_harmony(original)
    w.ruler.selection_range = (2.5, 5.5)

    def cancel(d):
        d.analyse()
        assert not d.apply_key.isChecked()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(HarmonyDialog, "exec", cancel)
    w._open_harmony()
    assert w.view.harmony == original
    assert not w.view.undo_stack.count()

    def accept(d):
        d.analyse()
        d.apply_button.click()
        return d.result()

    monkeypatch.setattr(HarmonyDialog, "exec", accept)
    w._open_harmony()
    assert w.view.harmony == Harmony(
        (Chord(0, 5, "Dm7"), Chord(5, 8, "F"), Chord(8, 11, "G7"), Chord(11, 16, "Dm7")), "Dm"
    )
    w.view.undo()
    assert w.view.harmony == original


def test_spectrum_preview_key_only_and_silence(own_window):
    from namioto.ui.chord_track import HarmonyDialog

    w = own_window
    spectrum = make_spectrum(frames=80, value=0)
    w.view.set_spectrum(spectrum)
    dialog = HarmonyDialog(w.view, None, w)
    assert dialog.source.currentData() == "spectrum"
    dialog.analyse()
    assert not dialog.apply_button.isEnabled()
    spectrum.table[:, [36, 40, 43]] = 1.0
    dialog.analyse()
    assert dialog.result_data.chords == (Chord(0, 8, "C"),)
    dialog.apply_chords.setChecked(False)
    dialog.key_box.setCurrentIndex(dialog.key_box.findData("Am"))
    dialog.apply_button.click()
    assert w.view.harmony == Harmony(key="Am")
    assert w.view.undo_stack.count() == 1
    dialog.close()


def test_manual_edit_snap_and_visibility(score, qt_app, monkeypatch):
    from namioto.ui.chord_track import ChordDialog

    w = score
    w.show()
    w.view.set_zoom(72, 16)
    w.view.center_on(6, 48)
    w.view.snap = 0.5
    action = w._actions["chord-track"]
    if not action.isChecked():
        action.trigger()
    qt_app.processEvents()
    track = w.chord_track
    assert track.isVisible()

    def at(beat):
        return QPoint(track.origin().x() + w.view.mapFromScene(QPointF(beat, 0)).x(), track.height() // 2)

    def create(d):
        d.symbol.setText("F#m7/C#")
        d.end.setValue(4)
        d.accept()
        return d.result()

    monkeypatch.setattr(ChordDialog, "exec", create)
    QTest.mouseDClick(track, Qt.MouseButton.LeftButton, pos=at(1.1))
    assert w.view.harmony.chords == (Chord(1, 4, "F#m7/C#"),)
    QTest.mousePress(track, Qt.MouseButton.LeftButton, pos=at(2))
    QTest.mouseRelease(track, Qt.MouseButton.LeftButton, pos=at(3))
    assert w.view.harmony.chords == (Chord(2, 5, "F#m7/C#"),)
    QTest.mousePress(track, Qt.MouseButton.LeftButton, pos=at(5) - QPoint(2, 0))
    QTest.mouseRelease(track, Qt.MouseButton.LeftButton, pos=at(6))
    assert w.view.harmony.chords == (Chord(2, 6, "F#m7/C#"),)
    QTest.mousePress(track, Qt.MouseButton.LeftButton, pos=at(3))
    QTest.keyClick(track, Qt.Key.Key_Escape)
    QTest.mouseRelease(track, Qt.MouseButton.LeftButton, pos=at(4))
    assert w.view.undo_stack.count() == 3
    QTest.mouseClick(track, Qt.MouseButton.LeftButton, pos=at(3))
    QTest.keyClick(track, Qt.Key.Key_Delete)
    assert not w.view.harmony.chords
    assert len(w.view.notes()) == 16
    w.view.undo()
    assert w.view.harmony.chords == (Chord(2, 6, "F#m7/C#"),)
    action.trigger()
    assert not track.isVisible()


def test_tempo_regrid_preserves_chord_seconds_and_undo(score):
    view = score.view
    original = Harmony((Chord(2, 6, "Dm"), Chord(6, 10, "Am")), "Am")
    view.set_harmony(original)
    view.set_tempo_map(TempoMap.from_pairs([(0, 120), (4, 60)]), "change tempo")
    assert view.harmony == Harmony((Chord(2, 5, "Dm"), Chord(5, 7, "Am")), "Am")
    view.undo()
    assert view.harmony == original
    view.bpm = 60
    assert view.harmony.chords == (Chord(1, 3, "Dm"), Chord(3, 5, "Am"))


def test_import_replaces_old_harmony_and_preserves_source_key_changes(score):
    original = Harmony((Chord(0, 12, "Gsus4"),), "G")
    score.view.set_harmony(original)
    tracks = (
        project.MidiTrackInfo(
            0,
            events=(
                project.MidiMetaEvent(0, "key_signature", key="Ab"),
                project.MidiMetaEvent(1, "key_signature", key="Fm"),
            ),
        ),
    )
    payload = midi.to_bytes([Channel()], [project.Note(0, 0.5, 64)], 120.0, tracks=tracks, preset="daw")
    imported = midi.read_bytes(payload, wavetone=False)
    score.apply_midi(imported)
    assert score.view.harmony == Harmony(key="Ab")
    assert score.view.midi_tracks == imported.tracks
    score.view.undo()
    assert score.view.harmony == original


def test_manual_key_and_preserving_later_midi_key_changes(score, monkeypatch, tmp_path):
    import mido
    from PySide6.QtWidgets import QInputDialog

    view = score.view
    view.midi_tracks = (
        project.MidiTrackInfo(
            0,
            events=(
                project.MidiMetaEvent(0, "key_signature", key="Ab"),
                project.MidiMetaEvent(1, "key_signature", key="Fm"),
                project.MidiMetaEvent(1, "text", text="verse"),
            ),
        ),
    )
    view.set_harmony(Harmony(key="Ab"))
    original = view.midi_tracks
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: ("E minor", True))
    score.chord_track.set_key()
    assert view.harmony.key == "Em" and view.midi_tracks == original
    for preset in ("standard", "daw", "wavetone"):
        path = tmp_path / f"{preset}.mid"
        assert score.export_midi(path, preset=preset)
        mid = mido.MidiFile(path, charset="utf-8")
        assert [e.key for t in mid.tracks for e in t if e.type == "key_signature"] == ["Em", "Fm"]
        if preset == "daw":
            assert [e.text for t in mid.tracks for e in t if e.type == "text"] == ["verse"]
    view.undo()
    assert view.harmony.key == "Ab"
    assert view.midi_tracks == original


def test_chord_conflict_rejected_before_dialog_is_accepted(score):
    from namioto.ui.chord_track import ChordDialog

    score.view.set_harmony(Harmony((Chord(2, 4, "Am"),)))
    dialog = ChordDialog(Chord(0, 1, "F"), score.chord_track)
    dialog.end.setValue(2.5)
    assert not dialog.ok.isEnabled()
    dialog.end.setValue(2)
    assert dialog.ok.isEnabled()
    dialog.symbol.clear()
    assert not dialog.ok.isEnabled()
    dialog.close()


def test_stale_selection_or_undetected_chords_cannot_wipe_metadata(score):
    from namioto.ui.chord_track import HarmonyDialog

    w = score
    original = Harmony((Chord(0, 16, "G7"),), "G")
    w.view.set_harmony(original)
    dialog = HarmonyDialog(w.view, (1, 4), w)
    dialog.analyse()
    assert dialog.apply_button.isEnabled()
    dialog.division.setCurrentIndex(dialog.division.findData("beat"))
    assert not dialog.apply_button.isEnabled()
    assert w.view.harmony == original
    dialog.close()


def test_split_on_snap_and_undo_without_touching_notes(score):
    view, track = score.view, score.chord_track
    view.snap = 0.5
    view.set_offset(0.125)
    view.set_harmony(Harmony((Chord(0, 8, "G7"),), "C"))
    before = view._capture()
    assert not track.split_at(0.0)
    assert not track.split_at(8.0)
    assert track.split_at(3.16)
    assert view.harmony == Harmony((Chord(0, 3.25, "G7"), Chord(3.25, 8, "G7")), "C")
    assert track.selected == view.harmony.chords[1]
    assert view.undo_stack.count() == 1
    view.undo()
    assert view._capture() == before


def test_clearing_imported_key_survives_reload_and_keeps_later_change(score, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    view = score.view
    view.midi_tracks = (
        project.MidiTrackInfo(
            0,
            events=(
                project.MidiMetaEvent(0, "key_signature", key="Ab"),
                project.MidiMetaEvent(1, "key_signature", key="Fm"),
            ),
        ),
    )
    view.set_harmony(Harmony(key="Ab"))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: ("Unset", True))
    score.chord_track.set_key()
    path = tmp_path / "no-key.nto"
    assert score.save_project(path)
    assert score.load_project(path)
    assert view.harmony.key == ""
    assert score.export_midi(tmp_path / "no-key.mid", preset="daw")
    data = midi.read(tmp_path / "no-key.mid", wavetone=False)
    assert [(event.time, event.key) for t in data.tracks for event in t.events if event.type == "key_signature"] == [
        (1, "Fm")
    ]


def test_loading_audio_while_analysis_dialog_open_enables_audio_source(own_window):
    from namioto.ui.chord_track import HarmonyDialog

    dialog = HarmonyDialog(own_window.view, None, own_window)
    assert not dialog.analyse_button.isEnabled()
    spectrum = make_spectrum(frames=80, value=0)
    spectrum.table[:, [36, 40, 43]] = 1
    own_window.view.set_spectrum(spectrum)
    assert dialog.analyse_button.isEnabled() and dialog.source.currentData() == "spectrum"
    dialog.analyse()
    assert dialog.apply_button.isEnabled()
    own_window.view.set_spectrum(None)
    assert not dialog.apply_button.isEnabled() and not dialog.analyse_button.isEnabled()
    dialog.close()
