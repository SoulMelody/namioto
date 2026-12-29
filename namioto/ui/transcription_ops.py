# SPDX-License-Identifier: AGPL-3.0-only
"""Automatic transcription entry points and result adoption onto channels."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QDialog

from namioto import i18n
from namioto.analysis import transcription
from namioto.channels import CHANNEL_COUNT, Channel
from namioto.document import STORED_MIN_DURATION, Note, note_to_row, seconds_note_row
from namioto.ui.transcription_dialog import TranscriptionDialog

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


def _outside(note: Note, start: float, end: float) -> list[tuple]:
    """Keep both tails of a note crossing the selected beats. A split only sings its lyric once."""
    if note.end <= start + 1e-9 or note.start >= end - 1e-9:
        return [note_to_row(note)]
    rows = []
    if start - note.start >= STORED_MIN_DURATION:
        rows.append(note_to_row(replace(note, duration=start - note.start, seq=())))
    if note.end - end >= STORED_MIN_DURATION:
        tail = replace(note, start=end, duration=note.end - end, seq=())
        if rows:
            tail.id = 0
            tail.lyric = ""
        rows.append(note_to_row(tail))
    return rows


class TranscriptionMixin:
    def _ab_range(self: MainWindow) -> tuple[float, float] | None:
        """A and B remain useful for transcription even when playback looping is off."""
        if self.state.loop is not None:
            return self.state.loop
        a, b = self._loop_ends
        return (a, b) if a is not None and b is not None and a < b else None

    def _selected_time_range(self: MainWindow) -> tuple[float, float] | None:
        if self.ruler.selection_range is not None:
            return self.ruler.selection_range
        selected = self.view.selected_notes()
        if selected:
            return (
                self.view.to_seconds(min(note.start for note in selected)),
                self.view.to_seconds(max(note.end for note in selected)),
            )
        return self._ab_range()

    def _transcription_range(self: MainWindow) -> tuple[float, float]:
        span = self._selected_time_range()
        if span is not None:
            return span
        start = max(0.0, self.view.playhead or 0.0)
        end = transcription.audio_duration(self.audio_path) if self.audio_path is not None else None
        if end is None and self.song.is_loaded:
            end = self.song.duration
        if end and start >= end:
            start = 0.0
        return start, min(start + 5, end) if end else start + 5

    def _range_options(self: MainWindow, span: tuple[float, float], channel: int) -> dict:
        """Use the same target and tempo for the displayed range, the prompt and the edit."""

        def overlaps(start: float, end: float) -> bool:
            left, right = self.view.to_beats(start), self.view.to_beats(end)
            return any(
                n.channel == channel and n.start < right - 1e-9 and n.end > left + 1e-9
                for n in self.view.document.notes
            )

        return {
            "time_range": span,
            "target_channel": channel,
            "tempo_map": self.view.tempo,
            "overlaps": overlaps,
        }

    def _open_transcription(self: MainWindow, selection_only: bool = False) -> None:
        """Whole-song GAME uses channel 0. A selection targets the current channel."""
        if self.audio_path is None:
            self.statusBar().showMessage(i18n.tr("Open audio before transcribing"))
            return
        channel = self.view.active_channel if selection_only else 0
        options = {}
        if selection_only:
            options = self._range_options(self._transcription_range(), channel)
            options["allow_new_parts"] = True
            options["target_locked"] = self.view._locked(channel)
        dialog = TranscriptionDialog(
            self.audio_path,
            self.transport.bpm.value(),
            self,
            channel_has_notes=any(note.channel == channel for note in self.view.document.notes),
            offset=self.view.offset,
            **options,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        span = dialog.time_range()
        if dialog.notes() and span is None:
            self.transport.grid_offset.setValue(round(dialog.offset * 1000.0))
        parts = dialog.parts()
        if (span is None and parts) or (span is not None and dialog.new_parts.isChecked()):
            self._adopt_parts(parts, time_range=span)
        else:
            self._adopt_transcription(dialog.notes(), channel=channel, time_range=span)

    def _adopt_transcription(
        self: MainWindow,
        notes,
        channel: int = 0,
        time_range: tuple[float, float] | None = None,
        name: str = "GAME",
    ) -> bool:
        """Replace the chosen channel within the span, retaining original data everywhere else."""
        if self.view._locked(channel):
            self.statusBar().showMessage(i18n.tr("Channel {channel} is locked", channel=channel))
            return False
        try:
            span = transcription.normalise_time_range(time_range)
        except ValueError:
            self.statusBar().showMessage(i18n.tr("Choose a valid time range."))
            return False
        arriving = [
            seconds_note_row(pitch, start, end, channel, self.view.to_beats)
            for start, end, pitch in transcription.clip_notes(notes, span)
            if self.view.to_beats(end) - self.view.to_beats(start) >= STORED_MIN_DURATION
        ]
        if not arriving:
            self.statusBar().showMessage(i18n.tr("The transcription found no notes in the loaded audio"))
            return False
        channels = list(self.view.channels)
        if not any(entry.channel == channel for entry in channels):
            channels.append(Channel(name=name, channel=channel))
        bounds = (self.view.to_beats(span[0]), self.view.to_beats(span[1])) if span else None
        kept = []
        for note in self.view.document.notes:
            if note.channel != channel:
                kept.append(note_to_row(note))
            elif bounds:
                kept.extend(_outside(note, *bounds))
        self.view.replace(channels, kept + arriving, "Transcribe selection" if span else "Transcribe")
        self.statusBar().showMessage(
            i18n.tr("Transcription found {notes} notes on channel {channel}", notes=len(arriving), channel=channel)
        )
        return True

    def _adopt_parts(self: MainWindow, parts, time_range: tuple[float, float] | None = None) -> bool:
        """Allocate fresh channels, including when an instrument has the same name as an existing channel."""
        channels = list(self.view.channels)
        occupied = (
            {item.channel for item in channels}
            | {event.channel for event in self.view.midi_events}
            | {number for track in self.view.midi_tracks for number in track.channels}
        )
        available = (i for i in range(CHANNEL_COUNT) if i not in occupied)
        notes = [note_to_row(note) for note in self.view.document.notes]
        placed = skipped = 0
        for name, program, found in parts:
            clipped = transcription.clip_notes(found, time_range)
            if not clipped:
                continue
            number = next(available, None)
            if number is None:
                skipped += 1
                continue
            channels.append(Channel(name=name.replace("_", " "), channel=number, program=int(program)))
            notes.extend(
                seconds_note_row(pitch, onset, offset, number, self.view.to_beats) for onset, offset, pitch in clipped
            )
            placed += 1
        if not placed:
            self.statusBar().showMessage(
                i18n.tr("No free channel for the transcription")
                if skipped
                else i18n.tr("The transcription found no notes in the loaded audio")
            )
            return False
        self.view.replace(channels, notes, "Transcribe selection" if time_range else "Transcribe")
        self.statusBar().showMessage(
            i18n.tr(
                "Transcription found {parts} parts{skipped}",
                parts=placed,
                skipped=i18n.tr(", {count} left out", count=skipped) if skipped else "",
            )
        )
        return True
