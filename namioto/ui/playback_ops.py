# SPDX-License-Identifier: AGPL-3.0-only
"""Transport playback, note audition and channel volume/instrument controls."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from namioto import i18n
from namioto.channels import audible as audible_channels
from namioto.playback import note_frequency
from namioto.ui.audio import open_player
from namioto.ui.text import note_name

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


class PlaybackMixin:
    def _make_player(self: MainWindow):
        player, name = open_player(self)
        player.delay_ms = self.settings.midi.playback_delay_ms
        return player, name

    def _player_key(self: MainWindow) -> tuple:
        """What a player is built from: a change to any of it means building a new one."""
        return (self.project_settings.analysis.a4,)

    def _rebuild_player(self: MainWindow) -> None:
        """A player that has to be built again - for another tuning - takes the notes over."""
        playing = self.player.is_playing
        position = self._position()
        old_player = self.player
        old_player.stop()
        port = getattr(old_player, "port", None)
        if port is not None and callable(getattr(port, "close", None)):
            # close before opening the new one: exclusive WinMM ports refuse a second handle
            with suppress(Exception):
                port.close()
        if callable(getattr(old_player, "deleteLater", None)):
            old_player.deleteLater()
        self.player, self.player_name = self._make_player()
        self._current_player_key = self._player_key()
        self.player.gain = self.mix.midi_volume.value() / 100.0
        self.player.finished.connect(self._on_playback_finished)
        self._sync_midi_volume()
        self._send_program()
        if playing:
            self.player.play(position)

    def _sync_midi_volume(self: MainWindow) -> None:
        """The MIDI slider follows the note output: no MIDI service means zero and out of reach.

        Filling the bar in is not a change the user made, so it must not write the zero back.
        """
        silent = self.player.silent
        seeding, self._seeding = self._seeding, True
        try:
            self.mix.midi_volume.setEnabled(not silent)
            if silent:
                self.mix.midi_volume.set_value(0)
                self.mix.midi_volume.slider.setToolTip(i18n.tr("No MIDI output is available on this machine"))
            else:
                self.mix.midi_volume.slider.setToolTip(
                    i18n.tr("Volume of the note playback through {player}", player=self.player_name)
                )
        finally:
            self._seeding = seeding

    def _program(self: MainWindow) -> tuple[tuple, tuple]:
        """The notes of every channel that sounds, and each sounding channel's instrument, volume."""
        audible = set(audible_channels(self.view.channels))
        notes = tuple(
            (
                note.pitch,
                self.view.to_seconds(note.start),
                self.view.length_to_seconds(note.duration, note.start),
                note.channel,
                note.note.velocity,
                note.note.release_velocity,
            )
            for note in self.view.notes()
            if note.channel in audible
        )
        programs = tuple(
            (channel.channel, channel.program, channel.volume)
            for channel in self.view.channels
            if channel.channel in audible
        )
        return notes, programs

    def _send_program(self: MainWindow) -> None:
        """Hand the current notes and their channels to the player, as playback speed leaves them."""
        notes, programs = self._program()
        sounding = {channel for channel, _program, _volume in programs}
        self.player.events = tuple(event for event in self.view.midi_events if event.channel in sounding)
        self.player.delay_ms = self.settings.midi.playback_delay_ms
        self.player.set_program(notes, self.transport.speed.value(), programs)

    def _apply_speed(self: MainWindow) -> None:
        """Take the settled speed for the note layer; the song already follows the slider."""
        self._set_note_speed()

    def _set_note_speed(self: MainWindow) -> None:
        """Hand the notes over at the settled speed, carrying on from where they are playing."""
        if not self.view.notes():
            return
        playing = self.player.is_playing
        position = self._position()
        self._send_program()
        if playing:
            self.player.play(position)

    def _on_speed_changed(self: MainWindow, _value: int = 0) -> None:
        # the song retunes in place as the slider travels; the notes follow once it settles
        self.song.speed = self.transport.speed.value()
        self.speed_timer.start()

    def _on_channels_changed(self: MainWindow, *_args) -> None:
        """A channel edit is a document change, and a mute or instrument lands in the running sound."""
        self._mark_dirty()
        if self._is_playing():
            self._set_note_speed()

    def _on_active_channel_changed(self: MainWindow, number: int) -> None:
        channel = next(channel for channel in self.view.channels if channel.channel == number)
        self.statusBar().showMessage(i18n.tr("Drawing into {channel}", channel=channel.label), 2000)

    def _play(self: MainWindow) -> None:
        """Send the notes to the synth and start the audio file, both from where the cursor sits."""
        notes, _channels = self._program()
        if not notes and not self.song.is_loaded and self.audio_path is None:
            self.statusBar().showMessage(i18n.tr("Nothing to play: load a file or draw some notes"))
            return
        seconds = self._position()
        if seconds >= self._duration() - 1e-3:
            seconds = 0.0
        speed = self.transport.speed.value()
        if self.song.is_loaded:
            self._audio_play_pending = False
            self.song.speed = speed
            self.song.play(seconds)
        elif self.audio_path is not None:
            self._audio_play_pending = True
        self._send_program()
        self.player.play(seconds)
        if self.mtc_mode == "send":
            self.mtc.seek_to(seconds)
        self._show_position()
        if self._is_playing():
            self.position_timer.start()
        elif self._audio_play_pending:
            self.statusBar().showMessage(i18n.tr("Loading audio …"))
        elif self.player.silent:
            self.statusBar().showMessage(i18n.tr("No MIDI output is available on this machine"))
        else:
            self.statusBar().showMessage(i18n.tr("{player} did not accept the notes", player=self.player_name))

    def _toggle_play(self: MainWindow) -> None:
        """One button for both, so it asks the players what they are doing right now."""
        if self._is_playing():
            self._pause()
        else:
            self._play()

    def _play_from_start(self: MainWindow) -> None:
        self._seek(0.0)
        self._play()

    def _pause(self: MainWindow) -> None:
        self.position_timer.stop()
        self._audio_play_pending = False
        self.song.pause()
        self.player.pause()
        if self.mtc_mode == "send":
            self.mtc.seek_to(self._position())
        self._show_position()

    def _stop(self: MainWindow) -> None:
        self.position_timer.stop()
        self._audio_play_pending = False
        self.song.stop()
        self.player.stop()
        if self.mtc_mode == "send":
            self.mtc.seek_to(self._position())
        self._show_position()

    def _seek(self: MainWindow, seconds: float) -> None:
        self.song.seek(seconds)
        self.player.seek(seconds)
        if self.mtc_mode == "send":
            self.mtc.seek_to(seconds)  # the code follows the transport, wherever it was put
        self._show_position()

    def _position(self: MainWindow) -> float:
        """Where the transport sits: the audio file leads when one is loaded, else the notes."""
        return self.song.position if self.song.is_loaded else self.player.position

    def _duration(self: MainWindow) -> float:
        return self.song.duration if self.song.is_loaded else self.player.duration

    def _is_playing(self: MainWindow) -> bool:
        return self.song.is_playing or self.player.is_playing

    def _show_position(self: MainWindow) -> None:
        seconds = self._position()
        playing = self._is_playing()
        if playing and self._on_loop_tick(seconds):
            return  # the span was reached and `_seek` already showed where the loop sent it
        self.transport.set_position(seconds)
        self.transport.set_playing(playing)
        if playing != self._reported_playing:
            self._reported_playing = playing
            self.transport_changed.emit(playing)
        self.view.playing = playing
        self.view.set_playhead(seconds)
        if playing and self.transport.auto_page.isChecked():
            self.view.follow_playhead(seconds)

    def _on_playback_finished(self: MainWindow) -> None:
        if self._is_playing():  # the other layer is still running
            return
        self.position_timer.stop()
        self._show_position()

    def _on_midi_volume(self: MainWindow, *_args) -> None:
        self.player.gain = self.mix.midi_volume.value() / 100.0

    def _on_note_preview(self: MainWindow, pitch: int) -> None:
        """Audition a note the user clicked or drew."""
        self.player.preview(pitch)

    def _on_hover_changed(self: MainWindow, pitch: int | None) -> None:
        if pitch is None:
            self.cursor_note.clear()
            return
        self.cursor_note.setText(f"{note_name(pitch)}   {note_frequency(pitch):.2f} Hz")

    def _apply_tone(self: MainWindow) -> None:
        """Give the audio player the pitch and curve the settings hold.

        `audio.eq_bands` is a tuple either way: `namioto.params.coerce` builds it that way on the way
        in, and the engine takes a tuple, so nothing here has to guess at its length.
        """
        pitch = self.settings.audio.pitch_semitones
        bands = self.settings.audio.eq_bands
        self.mix.set_pitch(pitch)
        self.mix.set_eq_bands(bands)
        self._on_pitch(pitch)
        self._on_eq(self.mix.eq_bands)  # the engine always holds the curve the bar shows

    def _on_pitch(self: MainWindow, semitones: float) -> None:
        self.song.pitch_semitones = float(semitones)

    def _on_eq(self: MainWindow, bands) -> None:
        self.song.eq_bands = tuple(float(value) for value in bands)

    def _apply_delay_policy(self: MainWindow) -> None:
        """In receive mode the external clock says when the sound goes, so the playback delay must not
        move it: it is zeroed for the session and put back when sync ends.

        There is no delay slider among the bars - the delay is a settings field - so nothing can be
        disabled here; zeroing it is what removes the conflict, and the settings file keeps its value.
        """
        receiving = self.mtc_mode == "receive"
        self.player.delay_ms = 0 if receiving else self.settings.midi.playback_delay_ms
        if receiving:
            self.statusBar().showMessage(i18n.tr("MTC receive: the playback delay is off while the port drives"))
