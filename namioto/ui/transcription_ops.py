# SPDX-License-Identifier: AGPL-3.0-only
"""Automatic transcription entry points and result adoption onto channels."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QDialog

from namioto import i18n
from namioto.channels import Channel
from namioto.document import note_to_row, seconds_note_row
from namioto.ui.transcription_dialog import TranscriptionDialog

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


class TranscriptionMixin:
    def _open_transcription(self: MainWindow) -> None:
        """Ask the chosen engine for notes, over the audio the session is already listening to."""
        if self.audio_path is None:
            return
        occupied = any(note.channel == 0 for note in self.view.notes())
        dialog = TranscriptionDialog(
            self.audio_path,
            self.transport.bpm.value(),
            self,
            channel_has_notes=occupied,
            offset=self.view.offset,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if dialog.notes():
                self.transport.grid_offset.setValue(dialog.offset * 1000.0)
            if dialog.parts():
                self._adopt_parts(dialog.parts())
            else:
                self._adopt_transcription(dialog.notes())

    def _adopt_transcription(
        self: MainWindow,
        notes,
        channel: int = 0,
        time_range: tuple[float, float] | None = None,
        name: str = "GAME",
    ) -> bool:
        """Put transcribed notes on `channel`: whole channel, or only inside `time_range` in seconds.

        A range run replaces only existing notes overlapping `[start, end)` on that channel; notes
        outside it (and notes on every other channel) keep their beats, ids, lyrics and velocities.
        Returns True when notes were applied.
        """
        lo, hi = (float(time_range[0]), float(time_range[1])) if time_range is not None else (0.0, 0.0)
        arriving = []
        for onset, offset, pitch in notes:
            start_s, end_s = max(0.0, float(onset)), max(0.0, float(offset))
            if time_range is not None:
                start_s, end_s = max(start_s, lo), min(end_s, hi)
            if end_s <= start_s:
                continue
            arriving.append(seconds_note_row(pitch, start_s, end_s, channel, self.view.to_beats))
        if not arriving:
            self.statusBar().showMessage(i18n.tr("The transcription found no notes in the loaded audio"))
            return False
        channels = list(self.view.channels)
        if not any(entry.channel == channel for entry in channels):
            channels.append(Channel(name=name, channel=channel))
        kept = []
        for note in self.view.notes():
            if note.channel == channel:
                if time_range is None:
                    continue
                n_start = self.view.to_seconds(note.start)
                n_end = n_start + self.view.length_to_seconds(note.duration, note.start)
                if n_start < hi and n_end > lo:
                    continue  # overlaps the replaced span; manual notes outside it survive untouched
            kept.append(note_to_row(note.note))
        self.view.replace(channels, kept + arriving, "Transcribe")
        self.statusBar().showMessage(
            i18n.tr("Transcription found {notes} notes on channel {channel}", notes=len(arriving), channel=channel)
        )
        return True

    def _adopt_parts(self: MainWindow, parts) -> None:
        """Give each instrument its own channel, starting at the first free one.

        A part that finds no free channel is left out and said so: sixteen channels is the MIDI
        limit, and folding a leftover part into one that is taken would play the wrong instrument.
        """
        from namioto.channels import free_channel

        channels = list(self.view.channels)
        notes: list[tuple] = [note_to_row(note.note) for note in self.view.notes()]
        placed = 0
        skipped = 0
        for name, program, found in parts:
            number = free_channel(channels)
            if number is None:
                skipped += 1
                continue
            channels.append(Channel(name=name.replace("_", " "), channel=number, program=int(program)))
            notes.extend(
                seconds_note_row(pitch, onset, offset, number, self.view.to_beats) for onset, offset, pitch in found
            )
            placed += 1
        if placed == 0:
            self.statusBar().showMessage(i18n.tr("No free channel for the transcription"))
            return
        self.view.replace(channels, notes, "Transcribe")
        self.statusBar().showMessage(
            i18n.tr(
                "Transcription found {parts} parts{skipped}",
                parts=placed,
                skipped=i18n.tr(", {count} left out", count=skipped) if skipped else "",
            )
        )
