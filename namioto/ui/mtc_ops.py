# SPDX-License-Identifier: AGPL-3.0-only
"""MIDI Time Code sync rate, ports, mode and position correction methods."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from namioto import i18n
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
        """The frame rate the settings name (default 30 fps, as in WaveTone), or None for an invalid value."""
        return MTC_RATES.get(self.settings.mtc.framerate)

    def _choose_midi_port(self: MainWindow, direction: str) -> str:
        """The port named in MTC settings; an unset port refuses with a hint rather than popping a dialog.

        Ports are picked once in the settings window's MTC page (dropdowns over the machine's MIDI
        ports), not in a prompt that interrupts the transport switch.
        """
        port = self._stored_port(direction)
        if port:
            return port
        message = (
            "Set the MTC output port in the MTC settings first"
            if direction == "output"
            else "Set the MTC input port in the MTC settings first"
        )
        self.statusBar().showMessage(i18n.tr(message))
        return ""

    def _stored_port(self: MainWindow, direction: str) -> str:
        return getattr(self.settings.mtc, f"{direction}_port")

    def _toggle_mtc_sync(self: MainWindow, checked: bool) -> None:
        """The Transport menu's one sync switch: follow an external MTC clock while it is on."""
        self._set_mtc_mode("receive" if checked else "")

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

        `mode` is "", "send" or "receive"; the Transport menu switch is set to match, so a failed
        start cannot leave a checked item pointing at a port that never opened.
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
        sync = self._actions.get("mtc-sync")
        if sync is not None:
            sync.setChecked(self.mtc_mode == "receive")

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
