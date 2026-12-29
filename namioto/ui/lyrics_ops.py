# SPDX-License-Identifier: AGPL-3.0-only
"""Lyric window and lyric-to-note alignment mapping methods."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QDialog

from namioto import i18n
from namioto import lyrics as words
from namioto.ui.align_dialog import AlignDialog
from namioto.ui.lyrics_dialog import LyricsDialog

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


class LyricsMixin:
    def _open_lyrics(self: MainWindow) -> None:
        """Edit the words the notes of the active channel sing, one word per note."""
        if self.view.gesture_active:
            return
        notes = sorted(
            (item.note for item in self.view.notes() if item.note.channel == self.view.active_channel),
            key=lambda note: (note.start, note.id),
        )
        dialog = LyricsDialog(words.join(notes), parent=self)
        dialog.saved.connect(partial(self._adopt_lyrics, notes))
        dialog.exec()

    def _adopt_lyrics(self: MainWindow, notes, text: str) -> bool:
        """Put the words on the notes in time order, one per note, as one undo step."""
        ordered = sorted(notes, key=lambda note: (note.start, note.id))
        tokens = words.split(text)
        expected = [tokens[index] if index < len(tokens) else "" for index in range(len(ordered))]
        if all(note.lyric == lyric for note, lyric in zip(ordered, expected, strict=True)):
            return True
        self.view.begin_gesture(i18n.tr("Edit lyrics"))
        try:
            words.distribute(ordered, text)
        finally:
            self.view.commit_gesture()
        self.view.sync_notes()
        self._mark_dirty()
        return True

    def _open_align(self: MainWindow) -> None:
        """Map the words on the box onto the channel's notes by their aligned times, without moving notes."""
        if self.view.gesture_active:
            return
        if self.audio_path is None:
            self.statusBar().showMessage(i18n.tr("Load the audio before aligning the lyrics"))
            return
        notes = sorted(
            (item.note for item in self.view.notes() if item.note.channel == self.view.active_channel),
            key=lambda note: (note.start, note.id),
        )
        if not notes:
            self.statusBar().showMessage(i18n.tr("The selected channel has no notes to align"))
            return
        dialog = AlignDialog(
            self.audio_path,
            [note.lyric for note in notes if note.lyric],
            [self.view.to_seconds(note.start) for note in notes if note.lyric],
            self.transport.bpm.value(),
            self,
            offset=self.view.offset,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            target_notes = sorted(
                (item.note for item in self.view.notes() if item.note.channel == self.view.active_channel),
                key=lambda note: (note.start, note.id),
            )
            self._apply_aligned_lyrics(
                target_notes,
                dialog.lyrics_text(),
                dialog.spans(),
                dialog.parameters()["lyric_split"],
            )

    def _apply_aligned_lyrics(self: MainWindow, notes, text: str, spans, split_mode: str = "characters") -> None:
        """Put the timed lyric words on the notes they overlap, leaving note times and pitches alone.

        Transcribed notes already sit where their pitch sounds; moving them onto word spans would
        detach pitch from the waveform. `words.map_words_to_notes` instead pairs syllable onsets
        with note onsets monotonically, so pitch order never permutes, melisma syllables sit on
        their onset note rather than a later long fragment, and notes in pauses are skipped.
        """
        tokens = words.split(text, split_mode)
        interpolated = words.interpolate_missing_spans(tokens, spans)
        timed_words = [
            (token, self.view.to_beats(start), self.view.to_beats(end)) for token, start, end in interpolated
        ]
        assignment = words.map_words_to_notes([(note.start, note.end) for note in notes], timed_words)
        values = [assignment.get(index, "") for index in range(len(notes))]
        message = i18n.tr("Mapped {count} words onto notes without moving their timing", count=len(assignment))
        if not all(note.lyric == value for note, value in zip(notes, values, strict=True)):
            self.view.begin_gesture(i18n.tr("Align lyrics"))
            try:
                for note, value in zip(notes, values, strict=True):
                    note.lyric = value
            finally:
                self.view.commit_gesture()
            self.view.sync_notes()
            self._mark_dirty()
        self.statusBar().showMessage(message)
