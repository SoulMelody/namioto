# SPDX-License-Identifier: AGPL-3.0-only
"""MIDI import, merge, adoption and MIDI file export on the main window."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QDialog, QFileDialog

from namioto import i18n, libresvip, midi, project
from namioto.channels import Channel, free_channel
from namioto.channels import set_field as channel_set_field
from namioto.document import note_to_row, seconds_note_row
from namioto.harmony import Harmony, initial_key
from namioto.ui.midi_dialog import MidiImportDialog

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


def _project_filter() -> str:
    return i18n.tr("Namioto project (*{suffix})", suffix=project.SUFFIX)


def _midi_filter() -> str:
    return i18n.tr("MIDI file ({patterns})", patterns=" ".join(f"*{suffix}" for suffix in midi.SUFFIXES))


def _libresvip_filter() -> str:
    return i18n.tr("LibreSVIP JSON ({patterns})", patterns=f"*{libresvip.SUFFIX}")


class MidiSessionMixin:
    def _on_export_midi(self: MainWindow) -> bool:
        """Write the roll out as a MIDI file, a file of its own and never the project's name."""
        name = Path(self.audio_path).stem if self.audio_path is not None else "untitled"
        suggested = Path(self._start_directory()) / f"{name}{midi.SUFFIXES[0]}"
        chosen, _filter = QFileDialog.getSaveFileName(
            self,
            i18n.tr("Export MIDI"),
            str(suggested),
            _midi_filter(),
        )
        if not chosen:
            return False
        target = Path(chosen)
        if not midi.looks_like_midi(target):
            target = target.with_name(target.name + midi.SUFFIXES[0])
        return self.export_midi(target)

    def _on_export_libresvip(self: MainWindow) -> bool:
        """Write notes, pitch curve and audio accompaniment as a LibreSVIP (OpenSVIP) JSON file."""
        name = Path(self.audio_path).stem if self.audio_path is not None else "untitled"
        suggested = Path(self._start_directory()) / f"{name}{libresvip.SUFFIX}"
        chosen, _filter = QFileDialog.getSaveFileName(
            self,
            i18n.tr("Export LibreSVIP JSON"),
            str(suggested),
            _libresvip_filter(),
        )
        if not chosen:
            return False
        target = Path(chosen)
        if target.suffix.lower() != libresvip.SUFFIX:
            target = target.with_name(target.name + libresvip.SUFFIX)
        return self.export_libresvip(target)

    def export_libresvip(self: MainWindow, path: str | Path) -> bool:
        """Export the roll's notes with lyrics, the F0 pitch curve and the audio track as OpenSVIP JSON.

        The accompaniment prefers the cached `"instrumental"` stem when separation has produced one,
        and falls back to the loaded audio file itself. The monophonic F0 curve is attached to the
        active channel's singing track when possible.
        """
        notes = tuple(
            libresvip.LyricNote(note.pitch, note.start, note.duration, note.channel, note.note.lyric)
            for note in self.view.notes()
        )
        stems = getattr(self, "_stems", None) or {}
        audio = stems.get("instrumental") or self.audio_path
        try:
            libresvip.write(
                path,
                notes,
                tuple(self.view.channels),
                self.view.tempo,
                self.view.meter_map,
                pitch_curve=self.view.pitch_curve,
                pitch_channel=self.view.active_channel,
                audio_path=audio,
            )
        except OSError as error:
            self.statusBar().showMessage(i18n.tr("LibreSVIP JSON file could not be written: {error}", error=error))
            return False
        self.statusBar().showMessage(i18n.tr("Exported {name} — {notes} notes", name=Path(path).name, notes=len(notes)))
        return True

    def import_midi(self: MainWindow, path: str | Path) -> bool:
        """Put the notes and channels of a MIDI file into the running session, audio and view and all.

        Importing a MIDI over analyzed audio is the way a transcription made elsewhere is checked
        against the sound it came from, so nothing here is cleared away but the notes - and when
        there are notes to lose, the dialog says so and offers to merge into the channels instead.
        """
        if self.project_path is None:
            self.statusBar().showMessage(
                i18n.tr("Open a song first: a MIDI file is imported into a project, not on its own")
            )
            return False
        try:
            imported = midi.read(path, wavetone=self.settings.midi.wavetone)
        except (OSError, EOFError, ValueError) as error:
            self.statusBar().showMessage(i18n.tr("MIDI file could not be read: {error}", error=error))
            return False
        # the file's notes land on the roll's channels, keeping the instrument and volume the file
        # gave them; a name is not among them, because a MIDI channel cannot carry one
        origin = Path(path).name
        mode, mapping = "replace", ()
        if self.view.notes():
            occupied = {note.channel for note in self.view.notes()}
            dialog = MidiImportDialog(imported, self.view.channels, origin, occupied, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            mode, mapping = dialog.mode(), tuple(dialog.mapping())
        self.apply_midi(imported, mode, mapping)
        verb = i18n.tr("Merged") if mode == "merge" else i18n.tr("Imported")
        message = [i18n.tr("{verb} {notes} notes from {origin}", verb=verb, notes=len(imported.notes), origin=origin)]
        if imported.tempo_changes:
            message.append(
                i18n.tr("{notes} tempo changes", notes=imported.tempo_changes)
                if mode == "replace"
                else i18n.tr("{notes} tempo changes; the grid keeps its own", notes=imported.tempo_changes)
            )
        if imported.dropped:
            message.append(i18n.tr("{notes} note events left out", notes=imported.dropped))
        if imported.left_out:
            numbers = " ".join(str(channel) for channel in imported.left_out)
            message.append(i18n.tr("channels {numbers} left out", numbers=numbers))
        self.statusBar().showMessage(" — ".join(message))
        return True

    def apply_midi(self: MainWindow, imported, mode: str = "replace", mapping=()) -> None:
        """Put an imported MIDI into the running session, as the import dialog decided."""
        self._loading = True
        text = "Merge MIDI" if mode == "merge" else "Import MIDI"
        try:
            # one transaction: tempo, meter, markers, notes and pass-through MIDI data undo together
            with self.view.transaction(text):
                if mode == "merge":
                    self._merge_midi(imported, mapping)
                else:
                    # the file's own tempo map becomes the grid's, before the notes are placed on it
                    self.view.set_tempo(imported.tempo_map, keep_notes=False)
                    previous_block = self.transport.bpm.blockSignals(True)
                    try:
                        self.transport.bpm.setValue(imported.tempo_map.bpm)
                    finally:
                        self.transport.bpm.blockSignals(previous_block)
                    self.view.set_meter_map(imported.meter_map)
                    self.view.set_markers(imported.markers)
                    self.view.set_harmony(Harmony(key=initial_key(imported.tracks)))
                    self.view.midi_events = imported.events
                    self.view.midi_tracks = imported.tracks
                    self.view.midi_ppq = imported.ppq
                    self.view.replace(
                        imported.channels,
                        [
                            seconds_note_row(
                                note.pitch,
                                note.start,
                                note.start + note.duration,
                                note.channel,
                                self.view.to_beats,
                                lyric=note.lyric,
                                velocity=note.velocity,
                                release_velocity=note.release_velocity,
                                track=note.track,
                                seq=note.seq,
                            )
                            for note in imported.notes
                        ],
                        text,
                    )
        finally:
            self._loading = False
        self._mark_dirty()

    def _merge_midi(self: MainWindow, imported, mapping) -> None:
        """Add the file's notes to the roll, on the channels the dialog pointed them at.

        The tempo stays where it is: both sets of notes are timed against the same audio, and moving
        the grid under them would take the ones already there off it. A channel that already carries
        notes is merged into and keeps what it is; an empty one the file walks into takes the file's
        instrument and volume, exactly as a new one would.
        """
        channels = {channel.channel: channel for channel in self.view.channels}
        carried = {note.channel for note in self.view.notes()}
        landing: dict[int, int] = {}
        occupied_targets: set[int] = set()
        for source, wanted in enumerate(imported.channels):
            target = mapping[source]
            if target >= 0 and target in carried:
                landing[wanted.channel] = target
                occupied_targets.add(target)  # an occupied target keeps its own initial program/CC7
                continue
            place = target
            if place < 0:
                free = free_channel(channels.values())
                place = wanted.channel if wanted.channel not in channels else free
                if place is None:
                    place = wanted.channel  # sixteen channels are full; the file shares its own
            channels[place] = channel_set_field(
                channels.get(place, Channel(channel=place)), program=wanted.program, volume=wanted.volume
            )
            landing[wanted.channel] = place
        kept = [note_to_row(note.note) for note in self.view.notes()]
        arriving = [
            seconds_note_row(
                note.pitch,
                note.start,
                note.start + note.duration,
                landing[note.channel],
                self.view.to_beats,
                lyric=note.lyric,
                velocity=note.velocity,
                release_velocity=note.release_velocity,
                track=-1,  # merged notes join a target channel's existing track on export
            )
            for note in imported.notes
        ]
        moved_events = tuple(
            event._replace(channel=landing.get(event.channel, event.channel), track=-1, seq=-1)
            for event in imported.events
            if not (
                landing.get(event.channel, event.channel) in occupied_targets
                and event.time <= 1e-6
                and (event.type == "program_change" or (event.type == "control_change" and event.control == 7))
            )
        )
        self.view.midi_events = (*self.view.midi_events, *moved_events)
        self.view.replace(channels.values(), kept + arriving, "Merge MIDI")

    def _midi_export(self: MainWindow, preset: str | None = None) -> dict:
        chosen = preset or getattr(self.settings.midi, "export_preset", None)
        if chosen not in midi.PRESETS:
            chosen = "wavetone" if self.settings.midi.wavetone else "standard"
        elif preset is None and chosen == "wavetone" and not self.settings.midi.wavetone:
            chosen = "standard"  # turning WaveTone compatibility off drops the lead-in
        notes = tuple(
            project.Note(
                self.view.to_seconds(note.start),
                self.view.length_to_seconds(note.duration, note.start),
                note.pitch,
                note.channel,
                lyric=note.note.lyric,
                velocity=note.note.velocity,
                release_velocity=note.note.release_velocity,
                track=note.note.track,
                seq=note.note.seq,
            )
            for note in self.view.notes()
        )
        return {
            "channels": tuple(self.view.channels),
            "notes": notes,
            "tempo": self.view.tempo,
            "wavetone": chosen == "wavetone",
            "meter_map": self.view.meter_map,
            "preset": chosen,
            "events": self.view.midi_events,
            "tracks": self.view.midi_tracks,
            "markers": tuple(self.view.markers),
            "project_key": self.view.harmony.key,
            "ppq": self.view.midi_ppq or midi.PPQ,
        }

    def export_midi(self: MainWindow, path: str | Path, preset: str | None = None) -> bool:
        """Write every channel out as MIDI, on the project's own tempo."""
        exported = self._midi_export(preset)
        try:
            midi.write(path, **exported)
        except OSError as error:
            self.statusBar().showMessage(i18n.tr("MIDI file could not be written: {error}", error=error))
            return False
        self.statusBar().showMessage(
            i18n.tr("Exported {name} — {notes} notes", name=Path(path).name, notes=len(exported["notes"]))
        )
        return True

    def _import_midi_file(self: MainWindow) -> None:
        """The menu's Import MIDI: the chooser, then the same import the Open dialog would run."""
        if self.project_path is None:
            self.statusBar().showMessage(
                i18n.tr("Open a song first: a MIDI file is imported into a project, not on its own")
            )
            return
        chosen, _filter = QFileDialog.getOpenFileName(
            self, i18n.tr("Import MIDI"), self._start_directory(), _midi_filter()
        )
        if chosen:
            self.import_midi(chosen)
