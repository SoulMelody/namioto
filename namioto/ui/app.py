# SPDX-License-Identifier: AGPL-3.0-only
"""The editor window and its wiring: the bars, the roll, the sidebar and the status bar.

`MainWindow` owns the document, the players, the program's own preferences and the window's state,
and every path the program opens or writes, and runs in this one process - the analysis that must not
touch the GUI goes out to the `LoadingThread` loaders at the top of the file, or to a spawned
`namioto-transcription` child. Run it with `uv run namioto`.

Every bar value is one `_make_bindings` entry; `_remember_configuration` and the apply path both
walk that table, and `_seeding` keeps an apply's quiet writes from counting as user edits. A project
is the document: opening audio needs one (the sibling `.nto` when there is one, else a name from the
chooser), a MIDI is imported into the project already open and never on its own, and the Open dialog
offers its filter only inside a project; switching documents goes through `_confirm_discard` first.
The Export button writes the roll out as a MIDI file. A lyric is a word on a note, so the project
file keeps it with the note and nothing else carries a copy of the words.

Dirty state covers notes, channels, tempo and audio, and is asked about only once
the document has a file name. `general.auto_save` (off by default) writes the open project once an
edit settles (`AUTOSAVE_DELAY_MS`) and when the window loses focus; only a named document is written,
and a modal dialog holds the focus trigger back so the save-on-close prompt never answers itself.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QLibraryInfo, Qt, QThread, QTimer, QTranslator, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QVBoxLayout,
    QWidget,
)

from namioto import i18n, ipc, params, project, qtplugins
from namioto import settings as store
from namioto import state as window_state
from namioto.analysis import bpm, harmonic
from namioto.analysis.choices import BACKENDS
from namioto.analysis.spectrum import CHANNEL_MODES, NoteSpectrum
from namioto.interaction import Tool
from namioto.markers import MarkerList
from namioto.meter_map import MeterMap
from namioto.pitch_curve import PitchCurve
from namioto.ui import language as live_language
from namioto.ui import theme
from namioto.ui.bpm_dialog import BpmComparisonDialog
from namioto.ui.channel_panel import ChannelPanel
from namioto.ui.chord_track import ChordTrack, HarmonyDialog
from namioto.ui.controls import ControlArea, EditBar, MixBar, TransportBar
from namioto.ui.ipc_commands import WindowBridge
from namioto.ui.ipc_server import IpcServer
from namioto.ui.loading import LoadingThread
from namioto.ui.lyrics_ops import LyricsMixin
from namioto.ui.meter_dialog import MeterDialog
from namioto.ui.midi_session import MidiSessionMixin
from namioto.ui.mtc_ops import MtcMixin
from namioto.ui.mtc_ops import clamp_rate as clamp_rate
from namioto.ui.mtc_ops import mtc_correction as mtc_correction
from namioto.ui.mtc_port import MtcPort
from namioto.ui.pitch_dialog import PitchDialog
from namioto.ui.playback_ops import PlaybackMixin
from namioto.ui.project_session import ProjectSessionMixin
from namioto.ui.properties_dialog import wire as properties_action
from namioto.ui.record_dialog import wire as record_action
from namioto.ui.roll import PITCH_MAX, PITCH_MIN, SNAP_CHOICES, MarkerTrack, PianoKeyboard, PianoRollView, TimelineRuler
from namioto.ui.separation_runner import SeparationRunner
from namioto.ui.settings_dialog import SettingsDialog, SettingsStore
from namioto.ui.shortcuts_dialog import wire as shortcuts_action
from namioto.ui.song import SongLoader, SongPlayer
from namioto.ui.sources_ops import AudioSourcesMixin
from namioto.ui.sources_panel import ORIGINAL_SOURCE, AudioSourcesPanel
from namioto.ui.spectrogram import HarmonicLoader, SpectrumLoader
from namioto.ui.tempo_dialog import wire as tempo_action
from namioto.ui.text import format_time, note_name
from namioto.ui.transcription_ops import TranscriptionMixin
from namioto.ui.velocity_editor import VelocityEditor

POSITION_INTERVAL_MS = 40
SPEED_SETTLE_MS = 100
AUTOSAVE_DELAY_MS = 3000
# long enough to read the span and short enough that the message does not hold the status bar
LOOP_MESSAGE_MS = 3000
# the same bargain for the opening hint: it says where the help is, then gives the bar back
INTRO_MESSAGE_MS = 8000
# MTC chase, in the units the sync port hands over: seconds of drift and a rate around 1.0
# the file's spelling of each rate, so a settings value can be a person's word rather than an enum
# common libsndfile formats; anything rarer is reachable through All files


def _label(text: str) -> QLabel:
    """A caption in the interface's language: the dialogs here build their own rows."""
    return QLabel(i18n.tr(text))


def loop_target(span: tuple[float, float] | None, position: float) -> float | None:
    """Where a repeating transport jumps to, or None to let it run on.

    The whole A-B policy is this one comparison, kept out of the tick handler so a test can drive it
    without a timer: an armed span sends the playhead back to A as soon as it reaches B. Seconds, the
    same clock `player.position` runs on, so no beat conversion stands between the span and the seek.
    """
    if span is None:
        return None
    start, end = span
    return start if position >= end else None


def loop_text(span: tuple[float, float] | None) -> str:
    """The span as the status bar shows it: the two times, or that there is none.

    The label that used to carry this text is gone with the bar's A-B card, so the status bar is
    where the times are now; `_show_loop` gives them a timeout, since the window shows this while it
    is still opening and a message without one would sit over everything said afterwards.
    """
    if span is None:
        return i18n.tr("A-B off")
    return f"A {format_time(span[0])}  B {format_time(span[1])}"


_translators: list[QTranslator] = []


def _install_translations(language: str) -> None:
    """Load Qt's own translations, so standard buttons and file dialogs follow the chosen language."""
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    for translator in _translators:
        app.removeTranslator(translator)
    _translators.clear()
    locale = i18n.LOCALES.get(language)
    if language == i18n.DEFAULT or locale is None:
        return
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    for name in (f"qtbase_{locale}", f"qt_{locale}"):
        translator = QTranslator()
        if translator.load(name, folder):
            app.installTranslator(translator)
            _translators.append(translator)


@dataclass(frozen=True)
class _Binding:
    """One value the bars own: where it is read and written, and what a change to it means.

    The window keeps no second copy of these: `read` and `write` are the model's side, `show` is what
    a new value does to the roll and the players, and both directions - remember on screen, apply a
    document - walk this one table, so a bar value is a line here and nowhere else.
    """

    section: str
    name: str
    read: Callable[[], Any]
    write: Callable[[Any], None]
    signal: Any
    show: Callable[[], None] | None = None
    override: str = ""
    remember: Callable[[], bool] | None = None
    model: Callable[[], Any] | None = None  # None: the program's preferences, else this document's


class TempoLoader(LoadingThread):
    """Estimates the tempo of a file off the GUI thread, with the chosen algorithm."""

    loaded = Signal(object)

    def __init__(
        self,
        path: str | Path,
        algorithm: str = bpm.DEFAULT,
        window_seconds: float = 12.0,
        window_hop_seconds: float = 6.0,
        parent=None,
    ):
        super().__init__(path, parent)
        self.algorithm = algorithm
        self.window_seconds = window_seconds
        self.window_hop_seconds = window_hop_seconds

    def load(self) -> None:
        self.loaded.emit(
            bpm.estimate(
                self.path,
                self.algorithm,
                window_seconds=self.window_seconds,
                window_hop_seconds=self.window_hop_seconds,
            )
        )


class SpectrumTempoLoader(LoadingThread):
    """Tracks the beat of the spectrum already on screen, off the GUI thread."""

    loaded = Signal(object)

    def __init__(self, spectrum, window_seconds: float = 8.0, hop_seconds: float = 1.0, parent=None):
        super().__init__("", parent)
        self.spectrum = spectrum
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds

    def load(self) -> None:
        self.loaded.emit(
            bpm.from_spectrum(self.spectrum, window_seconds=self.window_seconds, hop_seconds=self.hop_seconds)
        )


class MainWindow(
    LyricsMixin,
    TranscriptionMixin,
    MidiSessionMixin,
    ProjectSessionMixin,
    AudioSourcesMixin,
    PlaybackMixin,
    MtcMixin,
    QMainWindow,
):
    transport_changed = Signal(bool)  # whether the transport is running, on every change

    def __init__(self, settings=None, overrides: dict | None = None):
        super().__init__()
        self.setWindowTitle("Namioto")
        self.resize(1200, 720)
        self.settings = settings if settings is not None else store.load()
        self.state = window_state.load()
        self.project_settings = project.default_settings(self.state.project)
        i18n.set_language(self.settings.general.language)
        _install_translations(i18n.current())
        live_language.install_catalog_translator()
        self.settings_store = SettingsStore(self.settings, parent=self)
        self.settings_store.changed.connect(self._on_settings_changed)
        self.settings_store.failed.connect(lambda message: self.statusBar().showMessage(message))
        self._theme = theme.apply(theme.running_app(), self.settings.general.style)
        self._startup_style = self.settings.general.style
        self._startup_plugins = self.settings.general.system_qt_plugins
        theme.hints().colorSchemeChanged.connect(self._on_color_scheme)
        self.overrides = dict(overrides or {})  # values this run was asked for, never written back
        self._display_overrides: dict[str, float] = {}
        self._seeding = False
        self._loading = False
        self.project_path: Path | None = None
        self.project_dirty = False
        self.audio_path: str | None = None
        self.loader: SpectrumLoader | None = None
        self.tempo_loader: TempoLoader | None = None
        self._tempo_manual = False
        self.song_loader: SongLoader | None = None
        # set when play is pressed while the song's decoder is still running, so `_on_song_loaded`
        # starts the song instead of leaving the transport without its audio layer
        self._audio_play_pending = False
        # the audio a result belongs to: a loader the window replaced may still report its own
        self._audio_generation = 0
        # the overtone estimate of the spectrum on screen, and the parameters it was fitted with
        self._harmonic = None
        self._harmonic_fit: tuple[int, float] | None = None
        self._workers: set[QThread] = set()
        self.ipc: IpcServer | None = None
        self._bridge: WindowBridge | None = None
        self._reported_playing: bool | None = None
        # every menu item is looked up here by name, so a command has one action and one place it
        # is wired; the bars' own buttons stay the state, and the actions that stand for them mirror
        self._actions: dict[str, QAction] = {}
        # English source strings kept for `retranslateUi` when `LanguageChange` arrives
        self._menu_sources: list[tuple[QMenu, str]] = []
        self._action_sources: dict[QAction, str] = {}
        # the A-B ends the user set, whether or not the loop is armed: `state.loop` holds the span in
        # force, and these keep the ends so switching the loop off and on loses nothing
        self._loop_ends: list[float | None] = [None, None]
        # what the status bar last said about the span, so showing it again does not repeat itself
        self._loop_text_shown = loop_text(None)
        self.mtc_mode = ""  # "", "send" or "receive"
        self.mtc = MtcPort(self)
        self.setAcceptDrops(True)  # a project dropped on the window opens, the way the chooser would

        editor = self.project_settings.editor
        self.view = PianoRollView()
        self.view.set_zoom(editor.zoom_x, editor.zoom_y)
        self.view.initial_center = (self.project_settings.view.center_x, self.project_settings.view.center_y)
        self.view.overtone_highlight = self.settings.editor.overtone_highlight
        self.view.division = editor.division
        self.ruler = TimelineRuler(self.view)
        self.ruler.transcribe_requested.connect(lambda: self._open_transcription(selection_only=True))
        self.keyboard = PianoKeyboard(self.view)
        self.marker_track = MarkerTrack(self.view)
        self.chord_track = ChordTrack(self.view)
        self.chord_track.analyse_requested.connect(self._open_harmony)
        self.chord_track.hide()
        self.velocity_editor = VelocityEditor(self.view)
        self.velocity_editor.hide()
        self._show_velocity_editor = True
        self.player, self.player_name = self._make_player()
        self._current_player_key = self._player_key()
        self.player.gain = self.project_settings.playback.midi_volume / 100.0
        self.song = SongPlayer(self)
        self.position_timer = QTimer(self)
        self.position_timer.setInterval(POSITION_INTERVAL_MS)
        self.position_timer.timeout.connect(self._show_position)
        self.speed_timer = QTimer(self)
        self.speed_timer.setSingleShot(True)
        self.speed_timer.setInterval(SPEED_SETTLE_MS)
        self.speed_timer.timeout.connect(self._apply_speed)
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setSingleShot(True)
        self.autosave_timer.setInterval(AUTOSAVE_DELAY_MS)
        self.autosave_timer.timeout.connect(self._autosave)

        corner = QWidget()
        corner.setFixedSize(self.keyboard.width(), self.ruler.height())

        layout = QGridLayout()
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(corner, 0, 0)
        layout.addWidget(self.ruler, 0, 1)
        # the bookmarks lane sits between the ruler and the roll: it reads the roll's markers and
        # scroll position, so it is a strip over the same viewport rather than a widget of its own
        layout.addWidget(self.marker_track, 1, 1)
        layout.addWidget(self.chord_track, 2, 0, 1, 2)
        layout.addWidget(self.keyboard, 3, 0)
        layout.addWidget(self.view, 3, 1)
        layout.addWidget(self.velocity_editor, 4, 0, 1, 2)
        layout.setColumnStretch(1, 1)
        layout.setRowStretch(3, 1)
        panel = QWidget()
        panel.setLayout(layout)

        self.transport = TransportBar(self)
        self.edit = EditBar(SNAP_CHOICES, self)
        self.mix = MixBar(self)
        self.controls = ControlArea((self.transport, self.edit, self.mix))

        central = QWidget()
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.controls)
        self.channel_panel = ChannelPanel(self.view)
        self.channel_panel.setVisible(False)  # one channel needs no sidebar; the icon opens it
        self.sources_panel = AudioSourcesPanel(self)
        self.sources_panel.setVisible(False)  # opened from View -> Audio Sources or a finished separation
        self._stems: dict[str, Path] = {}
        self._stem_model: str = ""
        self._source_generation = 0
        self._mix_generation = 0
        self._source_spectrum_cancel: threading.Event | None = None
        self._source_spec_timer = QTimer(self)
        self._source_spec_timer.setSingleShot(True)
        self._source_spec_timer.setInterval(120)  # collapse rapid clicks on adjacent stems into one run
        self._source_spec_timer.timeout.connect(self._start_source_spectrum_now)
        self._separation_runner = SeparationRunner(self)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.channel_panel)
        row.addWidget(panel, 1)
        row.addWidget(self.sources_panel)
        column.addLayout(row, 1)
        self.setCentralWidget(central)

        document = self.project_settings
        self.edit.snap.setCurrentIndex(max(0, self.edit.snap.findData(document.editor.snap)))
        self.transport.division.setChecked(document.editor.division == "beats")
        self.transport.auto_page.setChecked(self.settings.editor.auto_page)
        self.transport.overtone.setChecked(self.settings.editor.overtone_highlight)
        self.transport.harmonic.setChecked(self.settings.editor.harmonic_removal)
        self.view.snap = self.edit.snap.currentData()
        self.transport.bpm.setValue(document.tempo.bpm)
        self.transport.grid_offset.setValue(document.editor.grid_offset_ms)
        self.view.set_offset(self.transport.grid_offset.value() / 1000.0)
        self.transport.speed.set_value(document.playback.speed)
        self.mix.gain.set_value(document.spectrum.gain)
        self.mix.contrast.set_value(document.spectrum.contrast)
        self.mix.audio_volume.set_value(document.playback.audio_volume)
        self.mix.midi_volume.set_value(document.playback.midi_volume)

        # one table for every bar value: it feeds the roll and is what the program or the document remembers
        self._bindings = self._make_bindings()
        for binding in self._bindings:
            binding.signal.connect(partial(self._binding_changed, binding))
        self.edit.interaction_changed.connect(self.view.apply_interaction)
        self.view.zoom_changed.connect(self._on_zoom_changed)
        self.transport.detect.clicked.connect(lambda: self._start_tempo(manual=True))
        self.transport.suggestion.applied.connect(self._apply_tempo)
        self.transport.suggestion.dismissed.connect(self.transport.suggestion.hide)
        self.transport.rewind_requested.connect(lambda: self._seek(0.0))
        self.transport.forward_requested.connect(lambda: self._seek(self._duration()))
        self.transport.play_pause_requested.connect(self._toggle_play)
        self.transport.play_from_start_requested.connect(self._play_from_start)
        self.transport.stop_requested.connect(self._stop)
        self.transport.open_requested.connect(self._on_open)
        self.transport.save_requested.connect(self._on_save)
        self.transport.export_midi_requested.connect(self._on_export_midi)
        self.edit.transcribe_requested.connect(self._open_transcription)
        self.edit.align_requested.connect(self._open_align)
        self.edit.lyrics_requested.connect(self._open_lyrics)
        self.transport.note_lyrics.toggled.connect(self.view.set_note_lyrics_visible)
        self.player.finished.connect(self._on_playback_finished)
        self.song.finished.connect(self._on_playback_finished)
        self.song.failed.connect(self._on_song_failed)
        self.view.seek_requested.connect(self._seek)
        self.view.hover_changed.connect(self._on_hover_changed)
        self.view.note_preview.connect(self._on_note_preview)
        self.keyboard.key_preview.connect(self._on_note_preview)
        self.transport.settings_button.clicked.connect(self._open_settings)
        self._sync_midi_volume()
        self.view.gain = self.mix.gain.value()
        self.view.contrast = self.mix.contrast.value()
        self.view.bpm = self.transport.bpm.value()

        self.view.notes_changed.connect(self._update_status)
        self.view.tempo_changed.connect(self._sync_bpm_widget)
        self.view.notes_changed.connect(self._mark_dirty)
        self.view.harmony_changed.connect(self._mark_dirty)
        self.view.pitch_curve_changed.connect(self._mark_dirty)
        self.view.channels_changed.connect(self._on_channels_changed)
        self.view.active_channel_changed.connect(self._on_active_channel_changed)
        self.transport.channels.toggled.connect(self.channel_panel.setVisible)
        self.sources_panel.run_separation_requested.connect(self.run_stem_separation)
        self.sources_panel.import_requested.connect(self.import_stems_folder)
        self.sources_panel.export_requested.connect(self.export_stems)
        self.sources_panel.source_changed.connect(self._on_source_selected)
        self.sources_panel.monitor_changed.connect(self._on_source_monitor_changed)
        self.sources_panel.channel_mode_changed.connect(self._on_source_mode_changed)
        self.sources_panel.follow_spectrum_toggled.connect(self._on_follow_spectrum_changed)
        self.sources_panel.transcribe_button.clicked.connect(lambda *_args: self._transcribe_panel_source())
        self._separation_runner.finished.connect(self._on_stems_separated)
        self._separation_runner.failed.connect(self._on_stem_separation_failed)
        self._separation_runner.stopped.connect(lambda: self.sources_panel.set_separating(False))
        self.edit.quantize_requested.connect(self.view.quantize_notes)
        self.transport.bpm.valueChanged.connect(self._mark_dirty)
        self.play_shortcut = QShortcut(QKeySequence("Space"), self)
        self.play_shortcut.activated.connect(self._toggle_play)
        # F1 is the help key the platform already teaches, and the action the Help menu carries is
        # the one thing it triggers: `_mirror`'s rule, one binding per command
        self._shortcuts_action = shortcuts_action(self)
        QShortcut(QKeySequence("F1"), self).activated.connect(self._shortcuts_action.trigger)
        for keys, slot in (
            ("Ctrl+N", self.new_project),
            ("Ctrl+O", self._on_open),
            ("Ctrl+S", self._on_save),
            ("Ctrl+Shift+S", self._on_save_as),
        ):
            QShortcut(QKeySequence(keys), self).activated.connect(slot)
        for keys, slot in (
            ("Ctrl+C", self.view.copy_selection),
            ("Ctrl+V", self.view.paste_notes),
            ("Ctrl+D", self.view.delete_selection),
        ):
            # a widget shortcut, so these mean the notes only while the roll holds the keyboard and a
            # field keeps its own copy, paste and delete
            shortcut = QShortcut(QKeySequence(keys), self.view)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(slot)
        for standard, slot in (
            (QKeySequence.StandardKey.Undo, self.view.undo),
            (QKeySequence.StandardKey.Redo, self.view.redo),
        ):
            # `QKeySequence(standard)` keeps only the first binding, so Redo would lose Ctrl+Shift+Z
            # on X11 and Windows; the whole platform list is bound instead
            shortcut = QShortcut(self)
            shortcut.setKeys(QKeySequence.keyBindings(standard))
            shortcut.activated.connect(slot)
        self.pitch_readout = QLabel()
        self.statusBar().addPermanentWidget(self.pitch_readout)
        self.view.pitch_hovered.connect(self._on_pitch_hovered)
        self.cursor_note = QLabel()
        self.statusBar().addPermanentWidget(self.cursor_note)
        # the commands this batch adds: the audio tone, the sync port and the menus. The A-B loop is not
        # among them: it lives in the Transport menu, where WaveTone keeps it too, rather than adding a
        # second row to the bar. The twenty connects above stay as they are - rewriting them would be
        # a diff with no behaviour behind it, and the bars are still the one place each of those lives.
        self.mix.pitch_changed.connect(self._on_pitch)
        self.mix.eq_changed.connect(self._on_eq)
        self.mtc.position.connect(self._on_mtc_position)  # queued: RtMidi calls back on its own thread
        self.mtc.failed.connect(self._on_mtc_failed)
        self._apply_tone()
        self._build_menus()
        self._restore_loop()  # after the menu, because showing the span also fills its menu item
        self._restore_session()
        # a hint, not a manual: the keys live in the help dialog, and the bar is free for messages
        self.statusBar().showMessage(i18n.tr("Press F1 for the keyboard shortcuts"), INTRO_MESSAGE_MS)
        self._update_status()
        self.view.setFocus()  # the roll holds the keyboard, so the bar opens without a focus ring on its first button
        if self.settings.remote.enabled:
            self.start_ipc()

    def apply_overrides(self, gain: float | None = None, contrast: float | None = None) -> None:
        """Values a command line asked for: they shape this run, not what is remembered."""
        if gain is not None:
            self._display_overrides["gain"] = gain
        if contrast is not None:
            self._display_overrides["contrast"] = contrast
        self._seeding = True  # the panel is being filled in, not touched
        try:
            if gain is not None:
                self.mix.gain.set_value(gain)
            if contrast is not None:
                self.mix.contrast.set_value(contrast)
        finally:
            self._seeding = False
        self._on_spectrum_parameters()  # the seed was quiet, so show the roll what it landed on

    def start_ipc(self, address: str | None = None) -> ipc.Endpoint | None:
        """Listen for the remote-control interface and say where on the status bar.

        `address` comes from the command line; without one the setting and the environment decide, and
        an editor already listening keeps what it has. A port already taken is reported and leaves
        the editor running without the interface.
        """
        if self.ipc is not None:
            return self.ipc.endpoint
        endpoint = ipc.listen_endpoint(address or self.settings.remote.address or None)
        found = ipc.read_run()
        if found is not None:
            running, pid = found
            if pid != os.getpid() and running.kind == endpoint.kind and running.address == endpoint.address:
                # a unix socket is removed before the bind, so refusing here keeps a live editor's own
                self.statusBar().showMessage(
                    i18n.tr("Remote control is already listening on {address}", address=running.describe())
                )
                return None
        server = IpcServer(endpoint, parent=self)
        self._bridge = WindowBridge(self, server)
        try:
            bound = server.start()
        except OSError as error:
            self.statusBar().showMessage(i18n.tr("Remote control could not start: {error}", error=error))
            self._bridge = None
            return None
        self.ipc = server
        ipc.write_run(bound)
        self.statusBar().showMessage(i18n.tr("Remote control listening on {address}", address=bound.describe()))
        return bound

    def stop_ipc(self) -> None:
        if self.ipc is None:
            return
        if self._bridge is not None:
            self._bridge.close()
        self.ipc.stop()
        ipc.remove_run(os.getpid())
        self.ipc = None
        self._bridge = None

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.settings, parent=self)
        dialog.applied.connect(self.settings_store.apply)
        dialog.exec()

    def _make_bindings(self) -> tuple[_Binding, ...]:
        """Every bar value the settings hold, one line each: read, write, the signal, and its effect."""
        return (
            _Binding(
                "spectrum",
                "gain",
                self.mix.gain.value,
                self.mix.gain.set_value,
                self.mix.gain.value_changed,
                self._on_spectrum_parameters,
                "gain",
                model=lambda: self.project_settings,
            ),
            _Binding(
                "spectrum",
                "contrast",
                self.mix.contrast.value,
                self.mix.contrast.set_value,
                self.mix.contrast.value_changed,
                self._on_spectrum_parameters,
                "contrast",
                model=lambda: self.project_settings,
            ),
            _Binding(
                "playback",
                "audio_volume",
                self.mix.audio_volume.value,
                self.mix.audio_volume.set_value,
                self.mix.audio_volume.value_changed,
                self._on_audio_volume,
                model=lambda: self.project_settings,
            ),
            _Binding(
                "playback",
                "midi_volume",
                self.mix.midi_volume.value,
                self.mix.midi_volume.set_value,
                self.mix.midi_volume.value_changed,
                self._on_midi_volume,
                remember=lambda: not self.player.silent,
                model=lambda: self.project_settings,
            ),
            _Binding(
                "playback",
                "speed",
                self.transport.speed.value,
                self.transport.speed.set_value,
                self.transport.speed.slider.valueChanged,
                self._on_speed_changed,
                model=lambda: self.project_settings,
            ),
            _Binding(
                "editor",
                "grid_offset_ms",
                self.transport.grid_offset.value,
                self.transport.grid_offset.setValue,
                self.transport.grid_offset.valueChanged,
                self._on_grid_offset_changed,
                model=lambda: self.project_settings,
            ),
            _Binding(
                "tempo",
                "bpm",
                self.transport.bpm.value,
                self.transport.bpm.setValue,
                self.transport.bpm.valueChanged,
                self._on_bpm_changed,
                model=lambda: self.project_settings,
            ),
            _Binding(
                "editor",
                "snap",
                self._snap_value,
                self._set_snap,
                self.edit.snap.currentIndexChanged,
                self._on_snap_changed,
                model=lambda: self.project_settings,
            ),
            _Binding(
                "editor",
                "division",
                self._division_value,
                self._set_division,
                self.transport.division_changed,
                self._on_division_changed,
                model=lambda: self.project_settings,
            ),
            _Binding(
                "editor",
                "auto_page",
                self.transport.auto_page.isChecked,
                self.transport.auto_page.setChecked,
                self.transport.auto_page_toggled,
            ),
            _Binding(
                "editor",
                "overtone_highlight",
                self.transport.overtone.isChecked,
                self.transport.overtone.setChecked,
                self.transport.overtone_toggled,
                self._on_overtone,
            ),
            _Binding(
                "editor",
                "harmonic_removal",
                self.transport.harmonic.isChecked,
                self.transport.harmonic.setChecked,
                self.transport.harmonic_toggled,
                self._on_harmonic_toggle,
            ),
        )

    def _snap_value(self) -> float:
        return self.edit.snap.currentData()

    def _set_snap(self, value: float) -> None:
        self.edit.snap.setCurrentIndex(max(0, self.edit.snap.findData(value)))

    def _division_value(self) -> str:
        return "beats" if self.transport.division.isChecked() else "seconds"

    def _set_division(self, value: str) -> None:
        self.transport.division.setChecked(value == "beats")

    def _binding_changed(self, binding: _Binding, *_args) -> None:
        """A bar value the user moved: it reaches the roll, and it is what the program remembers."""
        if self._seeding:  # the window filled the bar in, so this is not a change to write back
            return
        if binding.show is not None:
            binding.show()
        self._display_overrides.clear()  # the bar was touched after all, so it is what is remembered
        self._remember_configuration()
        if binding.model is not None:
            spec = project.FIELD_SPECS.get((binding.section, binding.name))
            if spec is not None and spec.reuse:  # a habit the user chose, kept for the next document
                project.remember(self.state.project, binding.section, binding.name, binding.read())
        self.settings_store.touch()

    def _apply_theme(self) -> None:
        """Dress the window the way the settings ask, and follow the colours the desktop hands out.

        The colour the roll and the ruler draw with is read while they paint, so a switch is those
        two painting again; the keyboard keeps its fixed colours, and everything else is the
        style's to draw.
        """
        name = theme.apply(theme.running_app(), self.settings.general.style)
        if name == self._theme:
            return
        self._theme = name
        self.view.refresh()
        self.ruler.update()

    def _on_color_scheme(self, _scheme) -> None:
        """The desktop switched between light and dark, so the canvas follows it."""
        self._apply_theme()

    def _owner(self, binding: _Binding):
        """The object a bar reads and writes: the program's preferences, or the open document's."""
        return self.settings if binding.model is None else binding.model()

    def _seed_bindings(self, chosen: Callable[[_Binding], bool]) -> None:
        """Fill the chosen bars in quietly, then let each value show, even when the widget held it.

        `_seeding` keeps a write that is not the user's from being remembered as one.
        """
        self._seeding = True
        try:
            for binding in self._bindings:
                if not chosen(binding):
                    continue
                binding.write(params.get_value(self._owner(binding), binding.section, binding.name))
                if binding.show is not None:
                    binding.show()
        finally:
            self._seeding = False

    def _on_settings_changed(self, settings) -> None:
        """The settings window applied: the program's own preferences take over at once."""
        previous = self.settings
        self.settings = settings
        live_language.switch_language(settings.general.language)
        self.player.delay_ms = settings.midi.playback_delay_ms
        self._seed_bindings(lambda binding: binding.model is None)
        self._apply_tone()  # a pitch or a curve the settings hold reaches the player at once
        self._apply_mtc_settings(previous)  # a rate or a port changed under a running port
        self._apply_theme()
        self._update_status()
        if settings.remote.enabled and self.ipc is None:
            self.start_ipc()  # a switch flipped on reaches a running editor at once
        elif not settings.remote.enabled and self.ipc is not None:
            self.stop_ipc()
        self._advise_restart()

    def _advise_restart(self) -> None:
        """Say what the settings window changed that only the next run can take up."""
        pending = []
        if self.settings.general.system_qt_plugins != self._startup_plugins:
            pending.append(i18n.tr("Qt plugins"))
        if self.settings.general.style != self._startup_style:
            pending.append(i18n.tr("widget style"))
        if pending:
            self.statusBar().showMessage(i18n.tr("Restart namioto to apply: {what}", what=", ".join(pending)))

    def _apply_project_settings(self) -> None:
        """A document was opened or started: its values take over the bars, the roll and the player."""
        self._seed_bindings(lambda binding: binding.model is not None)
        document = self.project_settings
        self.view.set_zoom(document.editor.zoom_x, document.editor.zoom_y)
        self.view.center_on(document.view.center_x, document.view.center_y)
        self.view.refresh()
        if self._player_key() != self._current_player_key:
            self._rebuild_player()
        self._sync_midi_volume()

    def _remember_configuration(self) -> None:
        """The bar values are the model's, so what is on screen is what comes back next time.

        A bar the program filled in rather than the user - the silent MIDI volume - is not on
        screen either, so its binding is left alone.
        """
        for binding in self._bindings:
            if binding.remember is not None and not binding.remember():
                continue
            if binding.override and binding.override in self._display_overrides:
                continue
            params.set_value(self._owner(binding), binding.section, binding.name, binding.read())
        params.set_value(self.project_settings, "editor", "zoom_x", self.view.zoom[0])
        params.set_value(self.project_settings, "editor", "zoom_y", self.view.zoom[1])

    def _restore_session(self) -> None:
        if self.state.geometry:
            self.restoreGeometry(QByteArray.fromBase64(self.state.geometry.encode()))

    def _remember_session(self) -> None:
        self.state.geometry = self.saveGeometry().toBase64().data().decode()
        centre = self.view.mapToScene(self.view.viewport().rect().center())
        self.project_settings.view.center_x = round(centre.x(), 1)
        self.project_settings.view.center_y = round(centre.y(), 1)

    def _on_zoom_changed(self) -> None:
        """A zoom the user asked for is a habit: the next document starts where this one was left."""
        zoom_x, zoom_y = self.view.zoom
        project.remember(self.state.project, "editor", "zoom_x", zoom_x)
        project.remember(self.state.project, "editor", "zoom_y", zoom_y)

    def _save_state(self) -> None:
        try:
            window_state.save(self.state)
        except OSError as error:  # a read-only home must not take the editor down
            self.statusBar().showMessage(i18n.tr("Window state could not be saved: {error}", error=error))

    def _open_audio(self, target: Path | None) -> str:
        """Load the audio a project names, or say why there is none: its notes are worth having either way."""
        if target is not None and target.exists():
            self.load_audio(str(target))
            return ""
        self._clear_audio()
        return i18n.tr(" (audio not found: {path})", path=target) if target is not None else ""

    def _clear_audio(self) -> None:
        """Forget the analysed file, for a project that names one this machine does not have."""
        self._audio_generation += 1
        self._source_generation += 1
        self._mix_generation += 1
        if hasattr(self, "_source_spec_timer"):
            self._cancel_source_spectrum()
        if hasattr(self, "_separation_runner"):
            self._separation_runner.cancel()
            self.sources_panel.set_separating(False)
            self._stems = {}
            self._stem_model = ""
            self.sources_panel.set_sources({}, notify=False)
        self.position_timer.stop()
        self._audio_play_pending = False
        self.audio_path = None
        self.ruler.clear_selection()
        self._harmonic = None
        self._harmonic_fit = None
        self.view.set_spectrum(None)
        self.song.unload()
        self.player.stop()
        self.transport.detect.setEnabled(False)
        self.edit.transcribe.setEnabled(False)
        self.edit.align.setEnabled(False)
        self.transport.suggestion.hide()
        self._show_position()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange and hasattr(self, "_menu_sources"):
            self.retranslateUi()
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self._autosave()

    def retranslateUi(self) -> None:
        """Re-apply the window's own strings through Qt's `tr` after the catalog language changed."""
        for menu, source in self._menu_sources:
            menu.setTitle(self.tr(source))
        for action, source in self._action_sources.items():
            action.setText(self.tr(source))
        self._update_status()

    def closeEvent(self, event) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        # every timer this window owns must be disarmed here: a closed window is destroyed by the
        # cyclic collector sooner or later, and a collector run that lands inside Qt's timer dispatch
        # would free a timer that dispatch is still walking
        self.autosave_timer.stop()
        self.position_timer.stop()
        self.speed_timer.stop()
        for worker in tuple(self._workers):
            worker.wait()
        self._workers.clear()
        self._remember_configuration()
        self._remember_session()
        self.settings_store.flush()
        self._save_state()
        self.stop_ipc()
        self.mtc.stop()  # a port left open would outlive the window that owns it
        self.player.stop()  # a preview waiting on the delay would outlive the window that owns its timer
        if hasattr(self, "_separation_runner"):
            self._separation_runner.cancel()
        if hasattr(self, "_source_spec_timer"):
            self._cancel_source_spectrum()  # in-flight stem spectra unwind before worker.wait() below
        self.song.close()  # the engine owns the audio device, so it leaves before the window does
        super().closeEvent(event)

    def _analysis_options(self) -> dict:
        """What the analysis runs with: document values, then this run's explicit overrides."""
        analysis = self.project_settings.analysis
        chosen = {
            "channels": analysis.channels,
            "t_num": analysis.t_num,
            "fft_points": analysis.fft_points,
            "a4": analysis.a4,
        }
        chosen["backend"] = self.settings.devices.spectrum_backend
        for name, value in self.overrides.items():
            if value is not None and name in chosen:
                chosen[name] = value
        return chosen

    def _start_loader(self, attribute: str, worker: QThread) -> None:
        """Start a background loader and keep it alive until it finishes.

        A loader the window has replaced still runs to the end, so the window holds every one of
        them: a `QThread` collected mid-flight takes its callbacks down with it. `_release_loader`
        drops it once it reports, and `closeEvent` waits for whatever is left.
        """
        setattr(self, attribute, worker)
        self._workers.add(worker)
        worker.finished.connect(partial(self._release_loader, attribute, worker))
        worker.start()

    def _release_loader(self, attribute: str, worker: QThread) -> None:
        self._workers.discard(worker)
        if getattr(self, attribute, None) is worker:
            setattr(self, attribute, None)
        worker.deleteLater()

    def load_audio(self, path: str) -> None:
        new_file = str(path) != self.audio_path
        if not self._loading and new_file:
            self._harmonic = None
            self._harmonic_fit = None
            # the old song's spectrum must not sit under the new one while it is analysed
            self.view.set_spectrum(None)
            # another song brings its own tempo and offset; a re-analysis of the same one does not
            self.transport.bpm.setValue(project.FIELD_SPECS[("tempo", "bpm")].default)
            self.transport.grid_offset.setValue(project.FIELD_SPECS[("editor", "grid_offset_ms")].default)
        if new_file:
            self.ruler.clear_selection()
            # unload the old song right away: keeping it loaded while the new one decodes lets Play
            # start the previous file's audio, only for `song.load` to stop it and reset it to zero
            self._audio_play_pending = False
            self.position_timer.stop()
            self.song.pause()
            self.song.unload()
            self.player.pause()
            self.player.seek(0.0)
        self.audio_path = path
        self._audio_generation += 1
        self._source_generation += 1
        self._mix_generation += 1
        if hasattr(self, "_source_spec_timer"):
            self._cancel_source_spectrum()
        self._discover_cached_stems()
        generation = self._audio_generation
        self.edit.transcribe.setEnabled(True)
        self.edit.align.setEnabled(True)
        self._mark_dirty()
        self.state.last_audio_dir = str(Path(path).parent)
        self._save_state()
        loader = SpectrumLoader(path, parent=self, **self._analysis_options())
        loader.progress.connect(partial(self._on_analysis_progress, generation))
        loader.loaded.connect(partial(self._on_spectrum_loaded, generation))
        loader.failed.connect(partial(self._on_spectrum_failed, generation))
        self.statusBar().showMessage(i18n.tr("Analysing {path} …", path=path))
        self._start_loader("loader", loader)
        song_loader = SongLoader(path, parent=self)
        song_loader.loaded.connect(partial(self._on_song_loaded, generation))
        song_loader.failed.connect(partial(self._on_playback_failed, generation))
        self._start_loader("song_loader", song_loader)
        self._start_tempo()

    def _on_song_loaded(self, generation: int, samples, sample_rate: int) -> None:
        if generation != self._audio_generation:
            return
        # `song.load` resets the transport to paused at zero, so read the clock and play intent first
        resume = self.song.is_playing or self.player.is_playing or self._audio_play_pending
        position = self._position() if resume else 0.0
        self.song.load(samples, sample_rate)
        self._apply_source_gain()
        self.song.speed = self.transport.speed.value()
        self._audio_play_pending = False
        if resume:
            self.song.play(position)
            self.position_timer.start()
        self._show_position()

    def _on_spectrum_failed(self, generation: int, message: str) -> None:
        if generation != self._audio_generation:
            return
        self.statusBar().showMessage(i18n.tr("Spectrum failed: {error}", error=message))

    def _on_playback_failed(self, generation: int, message: str) -> None:
        if generation != self._audio_generation:
            return
        self.statusBar().showMessage(i18n.tr("Playback failed: {error}", error=message))

    def _on_song_failed(self, message: str) -> None:
        """The playback process has no generation of its own: a failure from it is always current."""
        self.statusBar().showMessage(i18n.tr("Playback failed: {error}", error=message))

    def _compare_tempo(self) -> None:
        if self.audio_path is None:
            self.statusBar().showMessage(i18n.tr("Load audio before comparing tempo"))
            return
        dialog = BpmComparisonDialog(self.audio_path, self)
        dialog.exec()

    def _start_tempo(self, manual: bool = False) -> None:
        """Estimate the tempo of the loaded audio in the background, as a suggestion only.

        A run the user asked for offers its result whatever the BPM field holds; one that follows an
        audio load stays quiet over a tempo of the user's own.
        """
        if self.audio_path is None:
            return
        generation = self._audio_generation
        self._tempo_manual = manual
        self.transport.suggestion.hide()
        self.transport.detect.setEnabled(False)
        if self.view.spectrum is not None:
            # the spectrum is already on screen, so its onset envelope costs nothing to reuse
            tempo_loader = SpectrumTempoLoader(self.view.spectrum.spectrum, parent=self)
        else:
            tempo = self.settings.tempo
            tempo_loader = TempoLoader(
                self.audio_path,
                algorithm=tempo.estimator,
                window_seconds=tempo.window_seconds,
                window_hop_seconds=tempo.window_hop_seconds,
                parent=self,
            )
        tempo_loader.loaded.connect(partial(self._on_tempo_loaded, generation))
        tempo_loader.failed.connect(partial(self._on_tempo_failed, generation))
        self._start_loader("tempo_loader", tempo_loader)

    def _on_tempo_loaded(self, generation: int, result) -> None:
        """Offer what was estimated as a candidate, unless the field already holds that tempo."""
        if generation != self._audio_generation:
            return
        self.transport.detect.setEnabled(True)
        manual, self._tempo_manual = self._tempo_manual, False
        if not result.bpm:
            return
        if not manual and self.transport.bpm.value() != project.FIELD_SPECS[("tempo", "bpm")].default:
            return  # a tempo the user set, or took from an estimate, is not one to suggest over
        if round(result.bpm) == round(self.transport.bpm.value()):
            return  # the balloon would read what the field already says
        self.transport.suggestion.estimate(result.bpm, result.agreement, result.windows, result.source, result.residual)
        self.transport.suggestion.show_under(self.transport.bpm)

    def _on_tempo_failed(self, generation: int, message: str) -> None:
        if generation != self._audio_generation:
            return
        self.transport.detect.setEnabled(self.audio_path is not None)
        self.statusBar().showMessage(i18n.tr("Tempo estimation failed: {error}", error=message))

    def _apply_tempo(self, bpm: float) -> None:
        self.transport.suggestion.hide()
        self.transport.bpm.setValue(bpm)
        self.statusBar().showMessage(i18n.tr("Tempo set to {bpm} BPM from the audio", bpm=f"{bpm:.0f}"))

    def _on_audio_volume(self, *_args) -> None:
        self._apply_source_gain()

    # -- audio sources (stem separation, audition and per-stem transcription) ------------

    def _on_division_changed(self, *_args) -> None:
        self.view.division = self._division_value()
        self.view.refresh()

    def _on_overtone(self, *_args) -> None:
        self.view.overtone_highlight = self.transport.overtone.isChecked()
        self.view.refresh()

    def _on_snap_changed(self, *_args) -> None:
        self.view.snap = self._snap_value()

    def _on_bpm_changed(self, *_args) -> None:
        if self._seeding or self._loading:
            return  # programmatic seeding or loading only displays a tempo; it never rewrites the map
        self.transport.suggestion.hide()  # a tempo the user typed wins over the suggestion
        self.view.bpm = self.transport.bpm.value()

    def _sync_bpm_widget(self) -> None:
        """Show the view's tempo on the BPM bar without emitting a valueChanged back into the map."""
        previous = self.transport.bpm.blockSignals(True)
        try:
            self.transport.bpm.setValue(self.view.tempo.bpm)
        finally:
            self.transport.bpm.blockSignals(previous)

    def _on_grid_offset_changed(self, *_args) -> None:
        """The offset only slides the drawn grid; the playhead and the notes keep their timestamps."""
        self.view.set_offset(self.transport.grid_offset.value() / 1000.0)

    def _harmonic_strength(self) -> float:
        """How much of the overtone estimate the drawing takes out: none while the switch is off."""
        return harmonic.STRENGTH if self.settings.editor.harmonic_removal else 0.0

    def _on_harmonic_toggle(self, *_args) -> None:
        self._on_spectrum_parameters()

    def _on_spectrum_parameters(self, *_args) -> None:
        self.view.gain = self.mix.gain.value()
        self.view.contrast = self.mix.contrast.value()
        self.view.set_harmonic(
            self._harmonic.table if self._harmonic is not None else None,
            self._harmonic_strength(),
        )
        self.view.refresh()
        self._ensure_harmonic()

    def _ensure_harmonic(self) -> None:
        """Fit the overtone estimate when the spectrum is up and one is wanted, once per fit."""
        strength = self._harmonic_strength()
        if strength <= 0.0 or self.view.spectrum is None or self.audio_path is None:
            self.view.set_harmonic(None, 0.0)
            return
        fit = (harmonic.HARMONICS, harmonic.DECAY)
        if self._harmonic is not None and self._harmonic_fit == fit:
            self.view.set_harmonic(self._harmonic.table, strength)
            return
        loader = HarmonicLoader(
            self.audio_path,
            self.view.spectrum.spectrum,
            harmonics=fit[0],
            decay=fit[1],
            parent=self,
        )
        loader.loaded.connect(partial(self._on_harmonic_loaded, self._audio_generation, fit))
        loader.failed.connect(partial(self._on_harmonic_failed, self._audio_generation))
        self._start_loader("harmonic_loader", loader)

    def _on_harmonic_loaded(self, generation: int, fit: tuple[int, float], result) -> None:
        if generation != self._audio_generation:
            return
        self._harmonic = result
        self._harmonic_fit = fit
        self.view.set_harmonic(result.table, self._harmonic_strength())

    def _on_harmonic_failed(self, generation: int, message: str) -> None:
        if generation != self._audio_generation:
            return
        self.statusBar().showMessage(i18n.tr("Overtone removal failed: {error}", error=message))

    def _on_analysis_progress(self, generation: int, done: int, total: int) -> None:
        if generation != self._audio_generation:
            return
        self.statusBar().showMessage(i18n.tr("Analysing … {percent}%", percent=done * 100 // max(1, total)))

    def _on_spectrum_loaded(self, generation: int, spectrum: NoteSpectrum) -> None:
        if generation != self._audio_generation:
            return
        if self.sources_panel.selected_source != ORIGINAL_SOURCE:
            return  # a stem spectrum is in view; the main mix analysis finishing late must not replace it
        self.view.set_spectrum(spectrum)
        self._ensure_harmonic()
        self.statusBar().showMessage(
            i18n.tr(
                "{frames} frames x {bands} bands, {ms} ms/frame, {seconds} s",
                frames=spectrum.frames,
                bands=spectrum.table.shape[1],
                ms=f"{spectrum.frame_ms:g}",
                seconds=f"{spectrum.duration:.1f}",
            )
        )

    def _update_status(self) -> None:
        self.setWindowTitle(
            i18n.tr(
                "{document} — Namioto — {notes} notes",
                document=self._document_name(),
                notes=len(self.view.notes()),
            )
        )

    # -- actions and menus -------------------------------------------------------------------

    def _register(self, name: str, action: QAction, source: str = "") -> QAction:
        self._actions[name] = action
        if source:
            self._action_sources[action] = source
        return action

    def _add_menu(self, parent, title: str) -> QMenu:
        menu = parent.addMenu(self.tr(title))
        self._menu_sources.append((menu, title))
        return menu

    def _mirror(self, name: str, button, label: str) -> QAction:
        """A menu item that stands for a button the bar already has.

        The button stays the one place the state lives: a checkable action copies the button's state,
        follows it with `toggled`, and triggering it clicks the button rather than flipping a second
        copy, so a menu and a button can never disagree about whether a switch is on. No shortcut is
        set here: the window's `QShortcut`s are the one binding, and a second one on the action would
        fire the command twice.
        """
        action = QAction(self.tr(label), self)
        if button.isCheckable():
            action.setCheckable(True)
            action.setChecked(button.isChecked())
            button.toggled.connect(action.setChecked)
        action.triggered.connect(lambda *_args: button.click())
        return self._register(name, action, label)

    def _command(self, name: str, label: str, slot: Callable, checkable: bool = False) -> QAction:
        """A menu item for a command only the menu offers - Save As, Quit, meter editing.

        A checkable command's slot wants the state the user just chose, so it is handed the same
        `checked` Qt puts on `triggered`; every other command takes no argument.
        """
        action = QAction(self.tr(label), self)
        action.setCheckable(checkable)
        if checkable:
            action.triggered.connect(lambda checked=False: slot(checked))
        else:
            action.triggered.connect(lambda *_args: slot())
        return self._register(name, action, label)

    def _open_pitch(self) -> None:
        if not self.audio_path:
            self.statusBar().showMessage(i18n.tr("Open audio before analysing pitch."))
            return
        generation, curve = self._audio_generation, self.view.pitch_curve
        sources = {ORIGINAL_SOURCE: Path(self.audio_path), **self._stems}
        dialog = PitchDialog(
            sources,
            self.sources_panel.selected_source,
            self._selected_time_range(),
            self.project_settings.analysis.a4,
            self,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_data is None:
                return
            if generation != self._audio_generation or self.view.pitch_curve is not curve or self.view.gesture_active:
                self.statusBar().showMessage(i18n.tr("The source or curve changed. Analyse pitch again."))
                return
            base = curve if dialog.time_range() is not None else PitchCurve()
            self.view.edit_pitch_curve(base.analyse(*dialog.result_data), "Analyse pitch")
            self._actions["pitch-curve"].setChecked(True)
        finally:
            # A forced application shutdown can exit the modal loop before a cancellation finishes.
            if dialog.worker is not None:
                dialog.worker.requestInterruption()
                dialog.worker.wait()
            dialog.deleteLater()

    def _on_pitch_hovered(self, value: float | None) -> None:
        if value is None:
            self.pitch_readout.clear()
            return
        note = round(value)
        hz = self.project_settings.analysis.a4 * 2 ** ((value - 69) / 12)
        self.pitch_readout.setText(f"F0   {note_name(note)}  {(value - note) * 100:+.0f} ¢   {hz:.2f} Hz")

    def _toggle_pitch(self, visible: bool) -> None:
        if not visible and self.view.tool is Tool.PITCH:
            self.edit.select.click()
        self.view.pitch_visible = visible
        self.pitch_readout.clear()
        self.view.viewport().update()

    def _show_harmony_if_present(self) -> None:
        if self.view.harmony.chords or self.view.harmony.key:
            self._actions["chord-track"].setChecked(True)

    def _open_harmony(self) -> None:
        dialog = HarmonyDialog(self.view, self._selected_time_range(), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._actions["chord-track"].setChecked(True)
        dialog.deleteLater()

    def _delete_selection(self) -> None:
        if self.chord_track.hasFocus():
            self.chord_track.delete_selected()
            return
        editor = self.velocity_editor
        if not editor.is_velocity and editor.isAncestorOf(self.focusWidget()):
            editor.delete_picked()
        else:
            self.view.delete_selection()

    def _toggle_velocity_editor(self, visible: bool) -> None:
        self._show_velocity_editor = visible
        if visible and not self.view.edit_mode:
            self.edit.select.click()
        else:
            self._sync_velocity_editor()

    def _sync_velocity_editor(self) -> None:
        visible = self._show_velocity_editor and self.view.edit_mode
        self.velocity_editor.setVisible(visible)
        self._actions["velocity-editor"].setChecked(visible)

    def _build_menus(self) -> None:
        """The window's menus, built from what the window already does.

        Every entry is either a button the bars already hold (mirrored, so one state) or a command
        this window already has. Nothing is listed that would do nothing: a dead menu item is worse
        than a missing one, and the grouping only follows WaveTone's where Namioto has the feature.
        """
        bars = self.menuBar()

        file_menu = self._add_menu(bars, "File")
        file_menu.addAction(self._mirror("open", self.transport.open, "Open…"))
        file_menu.addAction(self._mirror("save", self.transport.save, "Save"))
        file_menu.addAction(self._command("save-as", "Save As…", self._on_save_as))
        file_menu.addSeparator()
        file_menu.addAction(self._command("import-midi", "Import MIDI…", self._import_midi_file))
        file_menu.addAction(self._mirror("export-midi", self.transport.export, "Export MIDI…"))
        file_menu.addAction(self._command("export-libresvip", "Export LibreSVIP JSON…", self._on_export_libresvip))
        file_menu.addSeparator()
        file_menu.addAction(self._register("properties", properties_action(self), "Audio properties…"))
        file_menu.addAction(self._command("quit", "Quit", self.close))

        edit_menu = self._add_menu(bars, "Edit")
        edit_menu.addAction(self._command("undo", "Undo", self.view.undo))
        edit_menu.addAction(self._command("redo", "Redo", self.view.redo))
        edit_menu.addSeparator()
        edit_menu.addAction(self._command("cut", "Cut", self._cut_selection))
        edit_menu.addAction(self._command("copy", "Copy", self.view.copy_selection))
        edit_menu.addAction(self._command("paste", "Paste", self.view.paste_notes))
        edit_menu.addAction(self._command("delete", "Delete", self._delete_selection))
        edit_menu.addSeparator()
        pitch_tool = self._command(
            "edit-pitch",
            "Edit Pitch Curve",
            lambda checked: (self.edit.pitch if checked else self.edit.select).click(),
            checkable=True,
        )
        self.edit.pitch.toggled.connect(pitch_tool.setChecked)
        edit_menu.addAction(pitch_tool)

        view_menu = self._add_menu(bars, "View")
        view_menu.addAction(self._command("zoom-in", "Zoom In", lambda: self._zoom_view(1.25)))
        view_menu.addAction(self._command("zoom-out", "Zoom Out", lambda: self._zoom_view(0.8)))
        view_menu.addAction(self._command("zoom-fit", "Fit", self._fit_view))
        view_menu.addAction(self._mirror("follow", self.transport.auto_page, "Follow Playhead"))
        view_menu.addAction(
            self._command("audio-sources", "Audio Sources", self._set_sources_panel_visible, checkable=True)
        )
        self._actions["audio-sources"].setChecked(self.sources_panel.isVisible())
        dynamics = self._command(
            "velocity-editor", "Velocity and Controllers", self._toggle_velocity_editor, checkable=True
        )
        view_menu.addAction(dynamics)
        chords = self._register("chord-track", QAction(self.tr("Chord Track"), self), "Chord Track")
        chords.setCheckable(True)
        chords.toggled.connect(self.chord_track.setVisible)
        view_menu.addAction(chords)
        pitch = self._register("pitch-curve", QAction(self.tr("Pitch Curve"), self), "Pitch Curve")
        pitch.setCheckable(True)
        pitch.setChecked(self.view.pitch_visible)
        pitch.toggled.connect(self._toggle_pitch)
        self.edit.pitch.toggled.connect(lambda checked: pitch.setChecked(True) if checked else None)
        view_menu.addAction(pitch)
        self.view.harmony_changed.connect(self._show_harmony_if_present)
        self.edit.interaction_changed.connect(self._sync_velocity_editor)
        self.velocity_editor.close_requested.connect(dynamics.trigger)

        transport_menu = self._add_menu(bars, "Transport")
        transport_menu.addAction(self._mirror("play", self.transport.play_pause, "Play/Pause"))
        transport_menu.addAction(self._mirror("stop", self.transport.stop, "Stop"))
        transport_menu.addAction(self._register("record", record_action(self), "Record…"))
        # the A-B loop is four entries rather than a card on the bar: WaveTone keeps it in the menu
        # too, and a row of its own made the control area taller than the window had room for
        transport_menu.addAction(self._command("loop", "A-B Loop", self._on_loop_toggled, checkable=True))
        transport_menu.addAction(self._command("loop-a", "Set A", self._set_loop_a))
        transport_menu.addAction(self._command("loop-b", "Set B", self._set_loop_b))
        transport_menu.addAction(self._command("loop-clear", "Clear A-B", self._clear_loop))

        tools_menu = self._add_menu(bars, "Tools")
        tempo_menu = self._add_menu(tools_menu, "Tempo")
        tempo_menu.addAction(self._command("tempo-compare", "Compare Tempo Estimates…", self._compare_tempo))
        tempo_menu.addAction(self._register("tempo", tempo_action(self), "Tempo analysis…"))
        tools_menu.addAction(self._command("analyse-harmony", "Analyse Chords and Key…", self._open_harmony))
        tools_menu.addAction(self._command("analyse-pitch", "Analyse Pitch (AstraF0)…", self._open_pitch))
        tools_menu.addAction(self._command("transcribe", "Transcription…", self._open_transcription))
        tools_menu.addAction(
            self._command("transcribe-selection", "Transcribe Selection…", lambda: self._open_transcription(True))
        )
        tools_menu.addAction(self._command("align", "Align Lyrics…", self._open_align))
        tools_menu.addSeparator()
        tools_menu.addAction(self._command("bookmark-add", "Add Bookmark at Playhead", self._add_bookmark))
        tools_menu.addAction(self._command("bookmark-remove", "Remove Nearest Bookmark", self._remove_bookmark))
        tools_menu.addAction(self._command("meter", "Meter…", self._edit_meter))

        sync_menu = self._add_menu(bars, "Sync")
        send = QAction(self.tr("MTC Send…"), self)
        send.setCheckable(True)
        send.triggered.connect(lambda checked: self._set_mtc_mode("send" if checked else ""))
        sync_menu.addAction(self._register("mtc-send", send, "MTC Send…"))
        receive = QAction(self.tr("MTC Receive…"), self)
        receive.setCheckable(True)
        receive.triggered.connect(lambda checked: self._set_mtc_mode("receive" if checked else ""))
        sync_menu.addAction(self._register("mtc-receive", receive, "MTC Receive…"))

        settings_menu = self._add_menu(bars, "Settings")
        settings_menu.addAction(self._mirror("settings", self.transport.settings_button, "Settings…"))

        help_menu = self._add_menu(bars, "Help")
        help_menu.addAction(self._register("shortcuts", self._shortcuts_action, "Keyboard shortcuts…"))

    # -- dragging a file in ------------------------------------------------------------------

    def _dragged_file(self, event) -> str:
        """The local file a drag carries, or "": the same rule the Open dialog's filter applies.

        A drag may carry several paths; this window opens one document, so only the first is taken,
        as WaveTone's `DragQueryFileW(0)` does. Anything that is not a local file - a URL from a
        browser - is left to the widget underneath rather than guessed at.
        """
        mime = event.mimeData()
        if not mime.hasUrls():
            return ""
        urls = mime.urls()
        if not urls:
            return ""
        first = urls[0]
        return first.toLocalFile() if first.isLocalFile() else ""

    def dragEnterEvent(self, event) -> None:
        if self._dragged_file(event):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event) -> None:
        path = self._dragged_file(event)
        if not path:
            event.ignore()
            return
        event.acceptProposedAction()
        # `open_file` already decides by suffix and asks about unsaved work where it must, so a drop
        # behaves exactly like a file picked from the chooser - no second confirmation here
        self.open_file(path)

    def _cut_selection(self) -> None:
        """Cut is copy then delete: the roll owns those two and no third gesture.

        It is two undo steps rather than one, which is the honest cost of not adding a command to
        `roll.py` - a file this batch may not touch.
        """
        if self.view.copy_selection():
            self.view.delete_selection()

    # -- view zoom ---------------------------------------------------------------------------

    def _zoom_view(self, factor: float) -> None:
        """Zoom both axes around the middle: the menu's In and Out, on the roll's own setter."""
        zoom_x, zoom_y = self.view.zoom
        self.view.set_zoom(zoom_x * factor, zoom_y * factor)

    def _fit_view(self) -> None:
        """Fit the whole score: one bar of pixels per beat across, and the pitch range down the side."""
        beats = max(1.0, self.view.to_beats(self._duration()))
        viewport = self.view.viewport().size()
        rows = max(1, PITCH_MAX - PITCH_MIN + 1)
        self.view.set_zoom(viewport.width() / beats, viewport.height() / rows)
        self.view.center_on(beats / 2.0, (PITCH_MIN + PITCH_MAX) / 2.0)

    @property
    def meter_map(self) -> MeterMap:
        """The song's bar lengths, where `properties_dialog` looks for them."""
        return self.view.meter_map

    # -- the A-B loop ------------------------------------------------------------------------

    def _restore_loop(self) -> None:
        """Take up the span the last run left armed, if any, and show it."""
        span = self.state.loop
        if span is not None:
            self._loop_ends = [span[0], span[1]]
        self._show_loop()

    def _show_loop(self) -> None:
        """Show the span in force, filling the menu item in quietly: showing is not arming it.

        The item is the one place the armed state is visible now, so it is filled the way the toggle
        on the bar used to be - signals blocked, because a restored span is not the user switching
        the loop on. The times go to the status bar with a timeout, and only when they change: the
        window opens through here with no span at all, and there is nothing to announce then.
        """
        span = self.state.loop
        armed = span is not None
        action = self._actions["loop"]
        if action.isChecked() != armed:
            blocked = action.blockSignals(True)
            action.setChecked(armed)
            action.blockSignals(blocked)
        text = loop_text(span)
        if text != self._loop_text_shown:
            self._loop_text_shown = text
            self.statusBar().showMessage(text, LOOP_MESSAGE_MS)

    def _set_loop_a(self) -> None:
        self._store_loop_end(0, self._position())

    def _set_loop_b(self) -> None:
        self._store_loop_end(1, self._position())

    def _store_loop_end(self, index: int, seconds: float) -> None:
        """Place one end and, when both are placed, arm the loop.

        The span is session state and never touches the document: `docs/usage.md` keeps view and
        volume changes out of the dirty flag, and a loop is the same kind of thing - press A, press
        B, and the project is still saved. That is the opposite of the meter dialog, which edits the
        song and does mark it.
        """
        self._loop_ends[index] = seconds
        start, end = self._loop_ends
        if start is None or end is None or end <= start:
            self.state.loop = None
            self._show_loop()
            if start is not None and end is not None:
                self.statusBar().showMessage(i18n.tr("B must come after A"))
            return
        self.state.loop = (start, end)
        self._show_loop()
        self._save_state()

    def _clear_loop(self) -> None:
        self._loop_ends = [None, None]
        self.state.loop = None
        self._show_loop()
        self._save_state()

    def _on_loop_toggled(self, armed: bool) -> None:
        """The toggle arms the span the user placed; without both ends there is nothing to arm."""
        if not armed:
            self.state.loop = None
            self._show_loop()
            self._save_state()
            return
        start, end = self._loop_ends
        if start is None or end is None or end <= start:
            self._actions["loop"].setChecked(False)  # nothing to repeat: the item falls back
            self.statusBar().showMessage(i18n.tr("Set A and B on the transport first: A-B loop"))
            return
        self.state.loop = (start, end)
        self._show_loop()
        self._save_state()

    def _on_loop_tick(self, seconds: float) -> bool:
        """Send the transport back to A when it reaches B; True when it did."""
        target = loop_target(self.state.loop, seconds)
        if target is None:
            return False
        self._seek(target)
        return True

    # -- the audio tone: pitch and the equaliser ---------------------------------------------

    # -- MTC sync ----------------------------------------------------------------------------

    # -- bookmarks and meters ----------------------------------------------------------------

    def _add_bookmark(self) -> None:
        """A bookmark at the playhead, named for the beat it sits on until it is renamed."""
        beat = self.view.to_beats(max(0.0, self._position()))
        markers = MarkerList(self.view.markers)
        if any(abs(marker.beat - beat) < 1e-4 for marker in markers):
            self.statusBar().showMessage(i18n.tr("There is already a bookmark on this beat"))
            return
        markers.add(beat, "")
        self.view.set_markers(markers.markers)
        self._mark_dirty()  # a bookmark is song data: it goes into the project file
        self.statusBar().showMessage(i18n.tr("Bookmark added at {time}", time=format_time(self._position())))

    def _remove_bookmark(self) -> None:
        """Drop the bookmark nearest the playhead, if one is near at all."""
        markers = MarkerList(self.view.markers)
        if not markers:
            self.statusBar().showMessage(i18n.tr("This project has no bookmarks"))
            return
        beat = self.view.to_beats(max(0.0, self._position()))
        nearest = min(markers, key=lambda marker: abs(marker.beat - beat))
        markers.remove(nearest)
        self.view.set_markers(markers.markers)
        self._mark_dirty()
        self.statusBar().showMessage(i18n.tr("Bookmark removed"))

    def _edit_meter(self) -> None:
        """Edit the score's meter changes.

        Unlike the A-B loop, a meter is song data: it decides where every bar line and number falls,
        it is written into the project file and into the MIDI export, so a change here marks the
        project dirty. The dialog is built fresh each time because it edits a copy of whatever map is
        in force now.
        """
        dialog = MeterDialog(self.view.meter_map, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        meter = dialog.meter_map()
        if meter == self.view.meter_map:
            return
        self.view.set_meter_map(meter)
        self._mark_dirty()
        self.statusBar().showMessage(i18n.tr("Meter changed: {bars} bars", bars=len(meter.points)))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="namioto", description="Namioto piano-roll MIDI editor")
    parser.add_argument("audio", nargs="?", help="audio file to analyse, or a .nto project or a .mid file to open")
    parser.add_argument("--channels", choices=CHANNEL_MODES, help="which channels to analyse, over the settings")
    parser.add_argument("--backend", choices=BACKENDS, help="which spectrum backend to analyse, over the settings")
    parser.add_argument("--t-num", type=float, help="spectrum frames per second, over the settings")
    parser.add_argument("--gain", type=float, help="spectrum gain for this run")
    parser.add_argument("--contrast", type=float, help="spectrum contrast for this run")
    parser.add_argument(
        "--ipc",
        nargs="?",
        const="",
        metavar="ADDRESS",
        help="listen for remote control on ADDRESS (a socket path, tcp://host:port, or empty for the default)",
    )
    parser.add_argument("--no-ipc", action="store_true", help="do not listen for remote control")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    settings = store.load()
    added = qtplugins.system_dirs() if settings.general.system_qt_plugins else []
    if added:
        # Qt reads its plugin paths once, while the application is being built
        QCoreApplication.setLibraryPaths([*QCoreApplication.libraryPaths(), *(str(path) for path in added)])
    app = QApplication(sys.argv)
    window = MainWindow(settings, overrides={"backend": args.backend, "channels": args.channels, "t_num": args.t_num})
    window.apply_overrides(gain=args.gain, contrast=args.contrast)
    if args.no_ipc:
        window.stop_ipc()
    elif args.ipc:
        window.stop_ipc()  # an address on the command line wins over the one already listening
        window.start_ipc(args.ipc)
    elif args.ipc is not None:
        window.start_ipc()
    window.show()
    if args.audio is not None:
        # a file waits for the window. Naming a project opens the platform's file chooser, and on
        # Linux that is the xdg-desktop-portal one, which is only ready once the event loop has run -
        # asking before that falls back to Qt's own dialog.
        QTimer.singleShot(0, lambda: window.open_file(args.audio))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
