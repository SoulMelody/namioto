# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the alignment window: its form, its two stages, and what it hands back."""

from __future__ import annotations

import queue
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog, QMessageBox

from namioto.analysis import alignment, separation
from namioto.ui import align_dialog
from namioto.ui.align_dialog import AlignDialog

from .helpers import parameter_writer


class FakeProcess:
    """A child that has already stopped, so the dialog sees what a real one leaves behind."""

    def __init__(self, exitcode: int = 0):
        self.exitcode = exitcode
        self.terminated = False

    def is_alive(self) -> bool:
        return False

    def terminate(self) -> None:
        self.terminated = True

    def join(self, timeout=None) -> None:
        pass


def fake_job(messages, exitcode: int = 0, calls: list | None = None):
    """The spawn seam replaced by a queue that is already full and a child that already stopped."""
    channel: queue.Queue = queue.Queue()
    for message in messages:
        channel.put(message)
    process = FakeProcess(exitcode)

    def start(*args):
        if calls is not None:
            calls.append(args)
        return process, channel

    return start


@pytest.fixture
def agreed(monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)


def make_dialog(window) -> AlignDialog:
    dialog = AlignDialog("/tmp/song.wav", ["き", "み"], [0.0, 0.5], 120.0, parent=window)
    return dialog


def test_the_align_button_needs_audio(own_window) -> None:
    assert own_window.edit.align.isEnabled() is False


def test_the_align_button_opens_the_dialog(own_window, monkeypatch) -> None:
    own_window.audio_path = "/tmp/song.wav"
    own_window.edit.align.setEnabled(True)
    item = own_window.view.add_note(60, 0.0, 1.0)
    item.note.lyric = "き"
    opened: list[AlignDialog] = []
    monkeypatch.setattr(AlignDialog, "exec", lambda self: opened.append(self) or QDialog.DialogCode.Rejected)

    own_window.edit.align.click()

    assert len(opened) == 1
    assert opened[0].parent() is own_window
    assert opened[0].words == ["き"]


def test_the_window_offers_every_parameter(own_window) -> None:
    dialog = make_dialog(own_window)
    names = [field.name for field, _read, _write in dialog._fields]
    assert names == [item.name for item in alignment.PARAMETERS]
    assert dialog.parameters()["asr_model"] == "0.6B"
    parameter_writer(dialog, "asr_model")("1.7B")
    assert dialog.parameters()["asr_model"] == "1.7B"
    assert [field.name for field, _read, _write in dialog._separation_fields] == [
        item.name for item in separation.PARAMETERS
    ]
    dialog.close()


def test_a_declined_confirmation_does_not_start_the_run(own_window, monkeypatch, agreed) -> None:
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.No)
    monkeypatch.setattr(align_dialog, "start_job", lambda *args: pytest.fail("must not run"))
    dialog = make_dialog(own_window)

    dialog._start()

    assert dialog.spans() == []
    assert dialog._process is None
    dialog.close()


def test_a_finished_run_snaps_its_spans_and_accepts(own_window, monkeypatch, agreed) -> None:
    monkeypatch.setattr(align_dialog, "has_runtime", lambda: True)
    monkeypatch.setattr(
        align_dialog,
        "start_job",
        fake_job([("done", [(0.51, 1.0), None])]),
    )
    dialog = make_dialog(own_window)
    parameter_writer(dialog, "quantize")(4)  # 1/16 notes: a 0.125 s cell at 120 BPM

    dialog._start()
    dialog._poll()

    assert dialog.spans() == [(0.5, 1.0), None]
    dialog.close()


def test_a_missing_runtime_stops_the_run(own_window, monkeypatch, agreed) -> None:
    monkeypatch.setattr(align_dialog, "has_runtime", lambda: False)
    monkeypatch.setattr(align_dialog, "start_job", lambda *args: pytest.fail("must not run"))
    dialog = make_dialog(own_window)

    dialog._start()

    assert "onnxruntime" in dialog.log.toPlainText()
    assert dialog.run_button.isEnabled()
    dialog.close()


def test_the_separation_stage_hands_the_vocal_stem_to_the_aligner(own_window, monkeypatch, agreed) -> None:
    monkeypatch.setattr(align_dialog, "has_runtime", lambda: True)
    monkeypatch.setattr(
        align_dialog,
        "start_separation",
        fake_job([("done", {"vocals": "/tmp/vocals.wav", "instrumental": "/tmp/inst.wav"})]),
    )
    calls: list = []
    monkeypatch.setattr(align_dialog, "start_job", fake_job([("done", [(0.0, 0.4), (0.4, 0.8)])], calls=calls))
    dialog = make_dialog(own_window)
    for field, _read, write in dialog._separation_fields:
        if field.name == "enabled":
            write(True)

    dialog._start()
    dialog._poll()
    dialog._poll()

    assert calls and calls[0][0] == str(Path("/tmp/vocals.wav"))
    assert dialog.spans() == [(0.0, 0.4), (0.4, 0.8)]
    dialog.close()


def test_a_child_that_cannot_start_is_reported(own_window, monkeypatch, agreed) -> None:
    monkeypatch.setattr(align_dialog, "has_runtime", lambda: True)

    def refuse(*args):
        raise OSError("no processes left")

    monkeypatch.setattr(align_dialog, "start_job", refuse)
    dialog = make_dialog(own_window)

    dialog._start()

    assert "no processes left" in dialog.log.toPlainText()
    assert dialog.run_button.isEnabled()
    dialog.close()


def test_the_box_holds_the_words_the_notes_already_sing(own_window) -> None:
    dialog = make_dialog(own_window)

    assert dialog.lyrics_text() == "き み"
    dialog.close()


def test_recognizing_puts_the_heard_words_in_the_box(own_window, monkeypatch) -> None:
    monkeypatch.setattr(align_dialog, "has_runtime", lambda: True)
    monkeypatch.setattr(align_dialog, "start_recognition", fake_job([("done", "きみのこえ")]))
    dialog = make_dialog(own_window)

    dialog._recognize()
    dialog._poll()

    assert dialog.lyrics_text() == "きみのこえ"
    assert dialog.recognize_button.isEnabled()
    assert dialog.spans() == []  # nothing was aligned, so the caller keeps the notes' timing
    dialog.close()


def test_recognition_runs_on_the_vocal_stem_when_separation_is_on(own_window, monkeypatch) -> None:
    monkeypatch.setattr(align_dialog, "has_runtime", lambda: True)
    monkeypatch.setattr(
        align_dialog,
        "start_separation",
        fake_job([("done", {"vocals": "/tmp/vocals.wav", "instrumental": "/tmp/inst.wav"})]),
    )
    calls: list = []
    monkeypatch.setattr(align_dialog, "start_recognition", fake_job([("done", "きみの")], calls=calls))
    dialog = make_dialog(own_window)
    for field, _read, write in dialog._separation_fields:
        if field.name == "enabled":
            write(True)

    dialog._recognize()
    dialog._poll()
    dialog._poll()

    assert calls and calls[0][0] == str(Path("/tmp/vocals.wav"))
    assert dialog.lyrics_text() == "きみの"
    dialog.close()


def test_the_alignment_aligns_what_the_box_holds(own_window, monkeypatch, agreed) -> None:
    monkeypatch.setattr(align_dialog, "has_runtime", lambda: True)
    calls: list = []
    spans = [(0.0, 0.4), (0.4, 0.8), (0.8, 1.2)]
    monkeypatch.setattr(align_dialog, "start_job", fake_job([("done", spans)], calls=calls))
    dialog = make_dialog(own_window)
    dialog.lyrics.setPlainText("き み の")

    dialog._start()

    assert calls and calls[0][1] == ["き", "み", "の"]
    dialog.close()


def test_a_pasted_text_keeps_the_notes_starts_until_its_word_count_differs(own_window) -> None:
    dialog = make_dialog(own_window)
    dialog.starts = [0.0, 2.0, 4.0]

    # one word per note: the windows are cut where the notes already sound
    assert dialog._word_starts(["き", "み", "の"]) == [0.0, 2.0, 4.0]
    # no longer: the same span, shared evenly, so the cuts still follow the phrases
    assert dialog._word_starts(["き", "み"]) == [0.0, 4.0]
    dialog.close()


def test_empty_lyrics_stop_the_run(own_window, monkeypatch, agreed) -> None:
    monkeypatch.setattr(align_dialog, "start_job", lambda *args: pytest.fail("must not run"))
    dialog = make_dialog(own_window)
    dialog.lyrics.setPlainText("  ")

    dialog._start()

    assert "recognize" in dialog.log.toPlainText()
    dialog.close()


def test_accepting_maps_words_onto_overlapping_notes_without_moving_them(own_window, monkeypatch) -> None:
    own_window.audio_path = "/tmp/song.wav"
    first = own_window.view.add_note(60, 0.0, 1.0)
    second = own_window.view.add_note(62, 1.0, 1.0)

    def accepted(dialog):
        dialog.lyrics.setPlainText("き み")
        # in beats at 120 BPM: word "き" spans 0..1.2 beats, word "み" spans 1.2..2.4 beats
        dialog._spans = [(0.0, 0.6), (0.6, 1.2)]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AlignDialog, "exec", accepted)

    own_window._open_align()

    assert [first.note.lyric, second.note.lyric] == ["き", "み"]
    assert (first.note.start, first.note.duration) == (0.0, 1.0)
    assert (second.note.start, second.note.duration) == (1.0, 1.0)
    assert first.pos().x() == pytest.approx(first.note.start)
    assert second.pos().x() == pytest.approx(second.note.start)
    assert first.lyric_text == "き"
    assert second.lyric_text == "み"


def test_alignment_keeps_pitch_order_and_interpolates_none_spans_without_moving_notes(own_window, monkeypatch) -> None:
    own_window.audio_path = "/tmp/song.wav"
    later = own_window.view.add_note(64, 1.2, 0.8)  # added first so scene order differs from time order
    early = own_window.view.add_note(60, 0.0, 0.9)
    mid = own_window.view.add_note(62, 1.0, 0.5)  # sits in the pause of word 2's None span
    early.note.lyric, mid.note.lyric, later.note.lyric = "旧", "旧", "旧"
    original = [(n.note.start, n.note.duration, n.note.pitch) for n in (early, mid, later)]

    def accepted(dialog):
        dialog.lyrics.setPlainText("あ い う")
        dialog._spans = [(0.0, 0.45), None, (0.6, 1.3)]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AlignDialog, "exec", accepted)

    own_window._open_align()

    # early overlaps span 0 (あ); None span for い is interpolated into the gap between あ and う
    # and lands on the overlapping mid note; later gets う; no note is moved
    assert [(n.note.start, n.note.duration, n.note.pitch) for n in (early, mid, later)] == original
    assert [n.note.lyric for n in (early, mid, later)] == ["あ", "い", "う"]
    assert [n.lyric_text for n in (early, mid, later)] == [n.note.lyric for n in (early, mid, later)]
    own_window.view.undo()
    restored = sorted(own_window.view.notes(), key=lambda item: item.note.start)
    assert [item.note.lyric for item in restored] == ["旧", "旧", "旧"]
    assert [(item.note.start, item.note.duration) for item in restored] == [(n[0], n[1]) for n in original]
