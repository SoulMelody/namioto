# SPDX-License-Identifier: AGPL-3.0-only
"""MIDI Time Code sync rate, ports, mode and position correction methods."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QInputDialog

from namioto import i18n, midi_port
from namioto.mtc import Rate

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


MTC_RATES = {"24": Rate.FPS_24, "25": Rate.FPS_25, "29.97drop": Rate.FPS_29_97_DROP, "30": Rate.FPS_30}


def mtc_correction(drift: float) -> tuple[str, float]:
    """What a position from the sync port does to the transport: `("seek", 0.0)` or `("trim", rate)`.

    50 ms is where a jump is worth more than a nudge; below that the transport keeps its place and
    only the rate moves - by half the drift, clamped to +/-5%, which is as far as a rate change stops
    being audible as a wobble. Negative drift (the port is behind us) follows the same rule.
    """
    if abs(drift) > MTC_SEEK_SECONDS:
        return ("seek", 0.0)
    return ("trim", clamp_rate(1.0 + MTC_TRIM_GAIN * drift))


def clamp_rate(speed: float) -> float:
    """A rate change is only ever a nudge: outside +/-5% it stops correcting and starts wobbling."""
    return max(1.0 - MTC_TRIM_LIMIT, min(1.0 + MTC_TRIM_LIMIT, speed))


MTC_SEEK_SECONDS = 0.05  # 50 ms: past this a jump is cheaper than a nudge

MTC_TRIM_GAIN = 0.5  # the proportional term of the nudge

MTC_TRIM_LIMIT = 0.05  # any more than 5% and the correction is heard as a wobble


class MtcMixin:
    def _mtc_rate(self: MainWindow) -> Rate | None:
        """The frame rate the settings name, or None when they name none.

        A silent fall back to 25 fps would put a wrong timecode on the wire, which a receiving machine
        cannot detect, so an unset rate refuses to start instead.
        """
        return MTC_RATES.get(self.settings.mtc.framerate)

    def _choose_midi_port(self: MainWindow, direction: str) -> str:
        """The port to sync over: the one the settings name, or one picked from what this machine has.

        A name in the settings file is the whole point of the two `mtc` port fields - a machine set up
        once should not ask again on every start - so the dialog only appears when the field is empty
        or the port it names is gone. A port the user picks is kept, so the next start needs no
        answer either. `namioto.ui.midi_dialog` picks channels out of a file and
        `namioto.analysis.devices` picks ONNX providers, so neither is a port picker;
        `QInputDialog.getItem` is the smallest honest one, and the names come from
        `namioto.midi_port`, which imports its backend lazily, so a machine with no MIDI backend
        still starts.
        """
        try:
            names = list(midi_port.output_names() if direction == "output" else midi_port.input_names())
        except Exception as error:  # a backend that cannot enumerate ports is the same as none
            self.statusBar().showMessage(i18n.tr("MIDI ports could not be read: {error}", error=error))
            return ""
        if not names:
            message = (
                "No MIDI output is available on this machine"
                if direction == "output"
                else "No MIDI input is available on this machine"
            )
            self.statusBar().showMessage(i18n.tr(message))
            return ""
        current = self._stored_port(direction)
        if current in names:
            return current
        if current:
            self.statusBar().showMessage(i18n.tr("MTC port {port} is not on this machine; pick another", port=current))
        chosen, accepted = QInputDialog.getItem(self, i18n.tr("MTC"), i18n.tr("Port"), names, 0, False)
        if not accepted or not chosen:
            return ""
        self._remember_port(direction, chosen)
        return chosen

    def _stored_port(self: MainWindow, direction: str) -> str:
        return getattr(self.settings.mtc, f"{direction}_port")

    def _remember_port(self: MainWindow, direction: str, port: str) -> None:
        """Keep the port that was picked, so the question is asked once rather than every start.

        `touch` rather than `apply`: this is one field of the settings already in force, and applying
        the whole lot back would re-enter `_on_settings_changed` in the middle of starting a port.
        """
        setattr(self.settings.mtc, f"{direction}_port", port)
        self.settings_store.touch()

    def _apply_mtc_settings(self: MainWindow, previous) -> None:
        """A frame rate or port the settings window changed reaches the port that is running.

        Sending on at the old rate after a new one was asked for would put a timecode on the wire that
        the receiving machine cannot tell is wrong, so a running port is stopped and started again;
        `_set_mtc_mode` then either opens it at the new settings or leaves it off and says why - an
        emptied frame rate refuses to start rather than quietly timing at the old one.
        """
        if not self.mtc_mode:
            return  # nothing is running, and the next start reads the settings anyway
        now, before = self.settings.mtc, previous.mtc
        if (now.framerate, now.input_port, now.output_port) == (
            before.framerate,
            before.input_port,
            before.output_port,
        ):
            return
        mode = self.mtc_mode
        self._set_mtc_mode("")  # the port open now speaks for the settings that have just been replaced
        self._set_mtc_mode(mode)

    def _set_mtc_mode(self: MainWindow, mode: str) -> None:
        """The one place the sync mode changes: stop what was running, start what was asked for.

        `mode` is "", "send" or "receive"; both menu items are switched to match, so a failed start
        cannot leave a checked item pointing at a port that never opened.
        """
        if mode == self.mtc_mode:
            self._sync_mtc_actions()
            return
        if self.mtc_mode:  # a port that was never started has nothing to close
            self.mtc.stop()
        self.mtc_mode = ""
        started = mode == "" or (self._start_mtc_send() if mode == "send" else self._start_mtc_receive())
        if started and mode:
            self.mtc_mode = mode
        self._sync_mtc_actions()
        self._apply_delay_policy()

    def _sync_mtc_actions(self: MainWindow) -> None:
        send, receive = self._actions.get("mtc-send"), self._actions.get("mtc-receive")
        if send is not None:
            send.setChecked(self.mtc_mode == "send")
        if receive is not None:
            receive.setChecked(self.mtc_mode == "receive")

    def _start_mtc_send(self: MainWindow) -> bool:
        rate = self._mtc_rate()
        if rate is None:
            self.statusBar().showMessage(
                i18n.tr("MTC needs a frame rate: set mtc.framerate in the settings file (24, 25, 29.97drop or 30)")
            )
            return False
        port = self._choose_midi_port("output")
        if not port:
            return False
        if not self.mtc.start_send(port, rate):
            return False
        self.mtc.seek_to(self._position())
        self.statusBar().showMessage(i18n.tr("MTC sent on {port}", port=port))
        return True

    def _start_mtc_receive(self: MainWindow) -> bool:
        port = self._choose_midi_port("input")
        if not port:
            return False
        if not self.mtc.start_receive(port):
            return False
        self.statusBar().showMessage(i18n.tr("MTC received on {port}", port=port))
        return True

    def _on_mtc_position(self: MainWindow, seconds: float) -> None:
        """A position from the port: a jump, or a nudge of the rate. GUI thread only.

        `MtcPort` emits from RtMidi's own thread and never touches the window; this slot runs on the
        GUI thread because Qt queues a cross-thread connection, which is the whole reason the port
        only emits.
        """
        if self.mtc_mode != "receive":
            return
        drift = seconds - self._position()
        kind, value = mtc_correction(drift)
        if kind == "seek":
            self._seek(seconds)
        else:
            self._trim_playback_rate(value)

    def _trim_playback_rate(self: MainWindow, speed: float) -> None:
        """Nudge the note playback's rate towards the external clock, without moving the playhead.

        `MidiPortOut` reads its position as `_start + (now - _started) * _speed`, so writing a new rate
        alone would jump the playhead by `elapsed × Δspeed`. Re-anchoring `_started` on the position
        the transport already shows keeps it continuous, and the formula itself is untouched. The
        audio player is left alone: its rate lives in the engine, and its position mapping is not
        this window's to re-anchor.
        """
        player = self.player
        if not player.is_playing:
            return
        position = player.position
        player._speed = speed
        player._started = time.monotonic() - (position - player._start) / speed

    def _on_mtc_failed(self: MainWindow, message: str) -> None:
        self.statusBar().showMessage(i18n.tr("MTC failed: {error}", error=message))
        self._set_mtc_mode("")
