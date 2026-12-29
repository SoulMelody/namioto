# SPDX-License-Identifier: AGPL-3.0-only
"""Project lifecycle: open, save, dirty state, autosave and discard confirmation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from namioto import i18n, midi, params, project
from namioto.channels import Channel
from namioto.document import seconds_note_row
from namioto.harmony import Harmony
from namioto.meter_map import MeterMap
from namioto.pitch_curve import PitchCurve
from namioto.tempo_map import TempoMap
from namioto.ui.midi_session import _midi_filter, _project_filter
from namioto.ui.open_dialog import OpenAudioDialog

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


def _audio_filter() -> str:
    return i18n.tr("Audio file ({patterns})", patterns=" ".join(f"*{suffix}" for suffix in AUDIO_SUFFIXES))


AUDIO_SUFFIXES = (
    ".wav",
    ".wave",
    ".flac",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".aiff",
    ".aif",
    ".aifc",
    ".au",
    ".caf",
    ".w64",
    ".rf64",
)


class ProjectSessionMixin:
    def reset_document(self: MainWindow, analysis: dict | None = None) -> None:
        """Start an untitled document from the remembered habits and the analysis values given.

        The remote interface uses this where the open dialog would otherwise ask: a fresh document
        points at no file, its notes and lyrics are gone, and the analysis values that came with it
        are the ones the next `load_audio` reads.
        """
        self._loading = True
        try:
            self.project_settings = project.default_settings(self.state.project)
            for name, value in (analysis or {}).items():
                if ("analysis", name) in project.FIELD_SPECS:
                    params.set_value(self.project_settings, "analysis", name, value)
            self.project_path = None
            self.project_dirty = False
            self.autosave_timer.stop()
            self.transport.bpm.setValue(project.FIELD_SPECS[("tempo", "bpm")].default)
            self.transport.grid_offset.setValue(project.FIELD_SPECS[("editor", "grid_offset_ms")].default)
            # the notes go first: `set_channels` gives a channel back to every note it still finds,
            # so setting the channels over the old notes would leave their channels behind
            self.view.clear_notes()
            self.view.set_channels([Channel(channel=0)])
            # bpm's valueChanged is muted while _loading is set, so the roll's tempo map is set here
            self.view.set_tempo(
                TempoMap.single(project.FIELD_SPECS[("tempo", "bpm")].default), keep_notes=False
            )
            self.view.set_meter_map(MeterMap.single())
            self.view.midi_events, self.view.midi_tracks, self.view.midi_ppq = (), (), 0
            self.view.set_markers(())
            self.view.set_harmony(Harmony())
            self.view.set_pitch_curve(PitchCurve())
            self.view.set_spectrum(None)
            self.view.undo_stack.clear()
            self._apply_project_settings()
        finally:
            self._loading = False
        self._update_status()

    def _on_open(self: MainWindow) -> None:
        filters = [i18n.tr("All files (*)"), _project_filter(), _audio_filter()]
        if self.project_path is not None:  # a MIDI is a project's, so it is only worth offering inside one
            filters.append(_midi_filter())
        chosen, _filter = QFileDialog.getOpenFileName(
            self,
            i18n.tr("Open"),
            self._start_directory(),
            ";;".join(filters),
        )
        if chosen:
            self.open_file(chosen)

    def open_file(self: MainWindow, path: str | Path) -> bool:
        """Open a file by what it is - a project, a MIDI file to import, or audio to analyse.

        The command line and the Open dialog both come through here, so a file behaves the same
        whichever way it arrives. A project and audio are a document each, so switching to one asks
        about unsaved work first; a MIDI is only a part that goes into the project already open.
        """
        if project.looks_like_project(path):
            return self._confirm_discard() and self.load_project(path)
        if midi.looks_like_midi(path):
            return self.import_midi(path)
        return self._confirm_discard() and self.open_audio(str(path))

    def open_audio(self: MainWindow, path: str) -> bool:
        """Open audio as part of a project: the sibling project if there is one, else a new one.

        A new one is asked about first - where its project is saved, and how the audio is analysed -
        because the notes and the analysis all belong to that file; a cancelled window leaves the
        audio untouched, and only the values the user changed carry on to the next document.
        """
        beside = Path(path).with_suffix(project.SUFFIX)
        if beside.exists():
            return self.load_project(beside)
        document = self._seed_analysis()
        dialog = OpenAudioDialog(path, document, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        chosen = dialog.document()
        if project.remember_changes(self.state.project, document, chosen):
            self._save_state()
        self._consume_analysis()
        self.reset_document()
        self.project_settings = chosen
        self._apply_project_settings()
        self.load_audio(path)
        return self.save_project(dialog.target())

    def _on_save(self: MainWindow) -> bool:
        if self.project_path is None:
            return self._on_save_as()
        return self.save_project(self.project_path)

    def _on_save_as(self: MainWindow) -> bool:
        name = Path(self.audio_path).stem if self.audio_path is not None else "untitled"
        suggested = Path(self._start_directory()) / f"{name}{project.SUFFIX}"
        chosen, _filter = QFileDialog.getSaveFileName(
            self,
            i18n.tr("Save project"),
            str(self.project_path or suggested),
            _project_filter(),
        )
        if not chosen:
            return False
        target = Path(chosen)
        if not project.looks_like_project(target):
            target = target.with_name(target.name + project.SUFFIX)
        return self.save_project(target)

    def new_project(self: MainWindow) -> bool:
        """Start an empty project: no audio, no notes, the default values.

        Audio is not what makes a project: a MIDI file can be imported into it, notes can be drawn
        on the default grid, and the spectrum simply stays empty until a recording is opened on top.
        """
        if not self._confirm_discard():
            return False
        self._loading = True
        try:
            self.project_settings = project.default_settings()
            self.project_path = None
            self.project_dirty = False
            self.autosave_timer.stop()
            self._clear_audio()
            self.view.set_tempo(TempoMap.single(self.project_settings.tempo.bpm), keep_notes=False)
            self.view.set_meter_map(MeterMap.single())
            self.view.midi_events, self.view.midi_tracks, self.view.midi_ppq = (), (), 0
            self.view.set_markers(())
            self.view.set_harmony(Harmony())
            self.view.set_pitch_curve(PitchCurve())
            self.view.set_channels((Channel(channel=0),))
            self.view.clear_notes()
            self._apply_project_settings()
            self.view.undo_stack.clear()
        finally:
            self._loading = False
        self._update_status()
        self.statusBar().showMessage(i18n.tr("New project"))
        return True

    def load_project(self: MainWindow, path: str | Path) -> bool:
        """Open a project: its values come over the running ones, and its notes replace the roll."""
        try:
            opened = project.load(path)
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(i18n.tr("Project could not be opened: {error}", error=error))
            return False
        # Stop audio and MIDI playback before the tempo map, channels, notes and player change under
        # them: reloading a project mid-playback otherwise leaves timers and synth port callbacks
        # running against half-replaced document state.
        self._stop()
        self._loading = True
        try:
            self.project_settings = opened.settings
            self.project_path = Path(path)
            self.project_dirty = False
            self.autosave_timer.stop()
            # the map comes before the notes: their beats are read out of it
            self.view.set_tempo(opened.tempo_map or TempoMap.single(opened.settings.tempo.bpm), keep_notes=False)
            self.view.set_meter_map(opened.meter_map)
            self.view.set_markers(opened.markers)
            self.view.set_harmony(opened.harmony)
            self.view.set_pitch_curve(opened.pitch_curve)
            if opened.pitch_curve.end_frame:
                self._actions["pitch-curve"].setChecked(True)
            missing = self._open_audio(project.resolve_audio(self.project_path, opened.audio))
            self.view.set_channels(opened.channels)
            self.view.midi_events = opened.midi_events
            self.view.midi_tracks = opened.midi_tracks
            self.view.midi_ppq = opened.ppq
            loaded = (
                seconds_note_row(
                    note.pitch,
                    note.start,
                    note.start + note.duration,
                    note.channel,
                    self.view.to_beats,
                    id=note.id,
                    lyric=note.lyric,
                    velocity=note.velocity,
                    release_velocity=note.release_velocity,
                    track=note.track,
                    seq=note.seq,
                )
                for note in opened.notes
            )
            self.view.set_notes(loaded, opened.next_id)
            # seeding the BPM bar must not emit valueChanged into `view.bpm`, which would rescale
            # an exact imported tempo map down to the spin box's one-decimal display value
            previous_block = self.transport.bpm.blockSignals(True)
            try:
                self._apply_project_settings()  # bars, zoom and player take the document's values
                self._sync_bpm_widget()
            finally:
                self.transport.bpm.blockSignals(previous_block)
            self.view.set_tempo(opened.tempo_map or TempoMap.single(opened.settings.tempo.bpm), keep_notes=False)
            self.view.undo_stack.clear()  # another document starts its history over
        finally:
            self._loading = False
        self._update_status()
        self.statusBar().showMessage(
            i18n.tr("Opened {name} — {notes} notes", name=self.project_path.name, notes=len(opened.notes)) + missing
        )
        return True

    def save_project(self: MainWindow, path: str | Path) -> bool:
        """Write the notes and the values that belong to them out to `path`."""
        self._remember_configuration()
        self._remember_session()
        target = Path(path)
        # scene order is not a file's order: sorted notes keep a saved project stable to diff
        notes = tuple(
            sorted(
                project.Note(
                    self.view.to_seconds(note.start),
                    self.view.length_to_seconds(note.duration, note.start),
                    note.pitch,
                    note.channel,
                    note.id,
                    lyric=note.note.lyric,
                    velocity=note.note.velocity,
                    release_velocity=note.note.release_velocity,
                    track=note.note.track,
                    seq=note.note.seq,
                )
                for note in self.view.notes()
            )
        )
        payload = project.Project(
            settings=self.project_settings,
            audio=project.store_audio(target, self.audio_path),
            channels=tuple(self.view.channels),
            notes=notes,
            next_id=self.view.document.next_id,
            tempo_map=self.view.tempo,
            meter_map=self.view.meter_map,
            markers=self.view.markers,
            harmony=self.view.harmony,
            pitch_curve=self.view.pitch_curve,
            midi_events=self.view.midi_events,
            midi_tracks=self.view.midi_tracks,
            ppq=self.view.midi_ppq,
        )
        try:
            project.save(payload, target)
        except OSError as error:
            self.statusBar().showMessage(i18n.tr("Project could not be saved: {error}", error=error))
            return False
        self.project_path = target
        self.project_dirty = False
        self.autosave_timer.stop()
        self.state.last_audio_dir = str(target.parent)
        self._save_state()
        self._update_status()
        self.statusBar().showMessage(i18n.tr("Saved {name} — {notes} notes", name=target.name, notes=len(notes)))
        return True

    def _confirm_discard(self: MainWindow) -> bool:
        """Ask before unsaved notes go; False means the caller should do nothing. A roll that has no
        file yet is a sketch, so it is not worth interrupting anyone over."""
        if self.project_path is None or not self.project_dirty:
            return True
        choice = QMessageBox.warning(
            self,
            "Namioto",
            i18n.tr("Save the changes to {name}?", name=self.project_path.name),
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Cancel:
            return False
        if choice == QMessageBox.StandardButton.Save:
            return self._on_save()
        return True

    def _seed_analysis(self: MainWindow) -> project.ProjectSettings:
        """What a new document starts from, with the analysis values the command line asked for."""
        document = project.default_settings(self.state.project)
        for name, value in self.overrides.items():
            if value is not None and ("analysis", name) in project.FIELD_SPECS:
                params.set_value(document, "analysis", name, value)
        return document

    def _consume_analysis(self: MainWindow) -> None:
        """The dialog took the command line's analysis values over: they are the document's now."""
        for name in tuple(self.overrides):
            if ("analysis", name) in project.FIELD_SPECS:
                del self.overrides[name]

    def _document_name(self: MainWindow) -> str:
        name = self.project_path.stem if self.project_path is not None else i18n.tr("Untitled")
        return f"{name}*" if self.project_dirty else name

    def _mark_dirty(self: MainWindow, *_args) -> None:
        """What a save would otherwise lose: the notes, the tempo and the audio. The view and the
        listening values are written with a project, but do not mark it as changed."""
        if self._loading:
            return
        if not self.project_dirty:
            self.project_dirty = True
            self._update_status()
        if self.settings.general.auto_save:
            self.autosave_timer.start()

    def _autosave(self: MainWindow) -> None:
        """Write the open project out once editing stops, and when the window loses focus.

        Only a document that already has a file is written: a sketch with no name waits for Save As.
        A modal dialog is asking something of its own, so the window losing focus to it is not a
        reason to write - the save-on-close prompt would otherwise answer itself.
        """
        if not self.settings.general.auto_save or self._loading:
            return
        if not self.project_dirty or self.project_path is None:
            return
        if QApplication.activeModalWidget() is not None:
            return
        self.save_project(self.project_path)

    def _start_directory(self: MainWindow) -> str:
        """Where a file dialog opens: the folder of the project in use, else the last one opened."""
        if self.project_path is not None:
            return str(self.project_path.parent)
        return self.state.last_audio_dir or str(Path.home())

    def _target_notes(self: MainWindow, channel: int = 0) -> list[tuple[float, float, int, int]]:
        """One channel's notes in seconds, ordered by time then pitch then stable id."""
        return list(self._notes_by_channel((channel,))[channel])

    def _notes_by_channel(self: MainWindow, channels) -> dict:
        found = {channel: [] for channel in channels}
        for note in self.view.notes():
            if note.channel in found:
                found[note.channel].append(
                    (self.view.to_seconds(note.start), self.view.to_seconds(note.end), note.pitch, note.id)
                )
        return {channel: tuple(sorted(notes)) for channel, notes in found.items()}
