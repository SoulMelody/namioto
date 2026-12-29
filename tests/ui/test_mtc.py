# SPDX-License-Identifier: AGPL-3.0-only
"""The sync policy in the window: what a position from the port does to the transport.

No port is opened here - `MtcPort` has `test_mtc_port.py` of its own - because everything below is
the layer above it: a drift becomes a seek or a rate, the rate stays a nudge, and the playback delay
is taken out of the picture while an external clock drives.
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QInputDialog

from namioto import settings as store
from namioto.mtc import Rate
from namioto.ui.app import clamp_rate, mtc_correction

from .helpers import RateOutput


def test_a_large_drift_seeks_the_transport(own_window) -> None:
    own_window.player = RateOutput(10.0)
    own_window.mtc_mode = "receive"
    own_window._on_mtc_position(10.2)  # 200 ms ahead: a jump is the cheap correction
    assert own_window.player.position == pytest.approx(10.2)
    assert "seek" in own_window.player.calls


def test_a_small_drift_only_trims_the_rate(own_window) -> None:
    player = RateOutput(10.0)
    own_window.player = player
    own_window.mtc_mode = "receive"
    own_window._on_mtc_position(10.02)  # 20 ms: half of it goes into the rate
    assert player._speed == pytest.approx(1.01)
    assert "seek" not in player.calls


def test_a_trimmed_rate_leaves_the_playhead_where_it_was(own_window) -> None:
    player = RateOutput(10.0)
    own_window.player = player
    own_window.mtc_mode = "receive"
    before = player.position
    own_window._on_mtc_position(10.02)
    assert player.position == pytest.approx(before)  # re-anchored, so no jump from the rate change


def test_the_rate_is_clamped_around_one() -> None:
    assert mtc_correction(0.05)[1] == pytest.approx(1.025)  # the most half of 50 ms can ask for
    assert mtc_correction(-0.05)[1] == pytest.approx(0.975)
    assert clamp_rate(9.0) == pytest.approx(1.05)
    assert clamp_rate(0.1) == pytest.approx(0.95)


def test_a_position_is_ignored_when_the_port_is_not_driving(own_window) -> None:
    player = RateOutput(10.0)
    own_window.player = player
    own_window.mtc_mode = ""
    own_window._on_mtc_position(20.0)
    assert player.calls == []


def test_receive_mode_takes_the_playback_delay_out(own_window) -> None:
    own_window.player = RateOutput()
    own_window.settings.midi.playback_delay_ms = 40
    own_window.mtc_mode = "receive"
    own_window._apply_delay_policy()
    assert own_window.player.delay_ms == 0  # the port says when the sound goes, not the delay
    own_window.mtc_mode = ""
    own_window._apply_delay_policy()
    assert own_window.player.delay_ms == 40


def test_the_default_frame_rate_is_30fps_like_wavetone(own_window) -> None:
    assert own_window.settings.mtc.framerate == "30"
    assert own_window._mtc_rate() is Rate.FPS_30


def test_the_settings_name_the_rate_the_port_speaks(own_window) -> None:
    own_window.settings.mtc.framerate = "25"
    assert own_window._mtc_rate() is Rate.FPS_25


def test_an_old_empty_or_invalid_stored_rate_loads_as_30fps() -> None:
    assert store.from_dict({"mtc": {"framerate": ""}}).mtc.framerate == "30"
    assert store.from_dict({"mtc": {"framerate": "23.976"}}).mtc.framerate == "30"


def test_a_named_port_is_used_without_asking(own_window, monkeypatch) -> None:
    monkeypatch.setattr(
        QInputDialog,
        "getItem",
        lambda *args, **kwargs: pytest.fail("the transport switch must not pop a port picker"),
    )
    own_window.settings.mtc.output_port = "IAC Driver"
    assert own_window._choose_midi_port("output") == "IAC Driver"


def test_an_unset_port_sends_the_user_to_settings_instead_of_popping_a_picker(own_window, monkeypatch) -> None:
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: pytest.fail("no port popup"))
    own_window.settings.mtc.input_port = ""
    assert own_window._choose_midi_port("input") == ""
    assert "MTC" in own_window.statusBar().currentMessage()


def test_the_transport_menu_sync_switch_turns_receive_on_and_off(own_window, monkeypatch) -> None:
    started = []
    monkeypatch.setattr(own_window.mtc, "start_receive", lambda port: started.append(port) or True)
    monkeypatch.setattr(own_window.mtc, "stop", lambda: None)
    own_window.settings.mtc.input_port = "IAC Driver"
    switch = own_window._actions["mtc-sync"]
    assert switch.isCheckable() and not switch.isChecked()

    switch.trigger()
    assert own_window.mtc_mode == "receive" and switch.isChecked() and started == ["IAC Driver"]
    switch.trigger()
    assert own_window.mtc_mode == "" and not switch.isChecked()


def test_a_new_frame_rate_restarts_the_running_port(own_window, monkeypatch) -> None:
    # a port left sending at the old rate would put a timecode nobody can detect as wrong on the wire
    calls = []
    monkeypatch.setattr(own_window, "_start_mtc_send", lambda: calls.append("start") or True)
    monkeypatch.setattr(own_window.mtc, "stop", lambda: calls.append("stop"))
    own_window.mtc_mode = "send"
    changed = store.clone(own_window.settings)
    changed.mtc.framerate = "25"
    own_window._on_settings_changed(changed)
    assert calls == ["stop", "start"]


def test_the_frame_rate_comes_from_the_settings(own_window) -> None:
    own_window.settings.mtc.framerate = "29.97drop"
    assert own_window._mtc_rate() is Rate.FPS_29_97_DROP
    own_window.settings.mtc.framerate = "25"
    assert own_window._mtc_rate() is Rate.FPS_25
    own_window.settings.mtc.framerate = "wild"  # not one of the four: no rate rather than a guess
    assert own_window._mtc_rate() is None
