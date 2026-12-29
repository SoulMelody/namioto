# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction tests for Namioto MIDI fidelity. No audio devices, models or music files.

Run with Namioto's venv from its root, passing this file directly to Python.
Alternatively place it in tests/ui/ and use the project's pytest command.
The tests assert the expected result, so failures identify outstanding issues.
"""

from __future__ import annotations

import io

import mido

from namioto import midi
from namioto.channels import Channel
from namioto.markers import Marker
from namioto.meter_map import MeterMap, MeterPoint
from namioto.tempo_map import TempoMap

msg = mido.Message
meta = mido.MetaMessage


def source(*tracks, ppq=960):
    smf = mido.MidiFile(type=1, ticks_per_beat=ppq, charset="utf-8")
    for track in tracks:
        smf.tracks.append(mido.MidiTrack(track))
    buf = io.BytesIO()
    smf.save(file=buf)
    return midi.read_bytes(buf.getvalue(), wavetone=False)


def note(pitch=60, channel=0, length=240, start=0, velocity=90, release=31):
    return [
        msg("note_on", note=pitch, velocity=velocity, channel=channel, time=start),
        msg("note_off", note=pitch, velocity=release, channel=channel, time=length),
    ]


def encode(data, preset="daw"):
    return midi.to_bytes(
        data.channels,
        data.notes,
        data.tempo_map,
        preset=preset,
        meter_map=data.meter_map,
        ppq=data.ppq,
        events=data.events,
        tracks=data.tracks,
        markers=data.markers,
    )


def decode(data):
    return mido.MidiFile(file=io.BytesIO(data), charset="utf-8")


def rows(smf, kind):
    out = []
    for index, track in enumerate(smf.tracks):
        tick = 0
        for m in track:
            tick += m.time
            if m.type == kind and (kind != "note_on" or m.velocity):
                out.append((index, tick, m))
    return out


def export_window(w):
    return decode(midi.to_bytes(**w._midi_export(preset="daw")))


def test_control_unique_channels_preserve_core_events():
    data = source(
        [meta("marker", text="A"), meta("time_signature", numerator=6, denominator=8)],
        [*note(60, 0), msg("pitchwheel", pitch=-440)],
        [*note(67, 2), msg("control_change", channel=2, control=11, value=84)],
    )
    after = midi.read_bytes(encode(data))
    assert after.ppq == 960
    assert after.notes == data.notes
    assert after.events == data.events
    assert after.markers == data.markers
    assert after.meter_map == data.meter_map


def test_shared_channel_notes_keep_track_identity():
    data = source(
        [meta("track_name", name="Drums"), *note(36, 9)],
        [meta("track_name", name="Hats"), *note(42, 9)],
    )
    smf = decode(encode(data))
    assert [(smf.tracks[i].name, m.note) for i, _, m in rows(smf, "note_on")] == [("Drums", 36), ("Hats", 42)]


def test_overlapping_same_pitch_on_two_tracks_does_not_exchange_note_offs():
    data = source(
        note(60, channel=0, start=0, length=480, velocity=108, release=56),
        note(60, channel=0, start=120, length=120, velocity=46, release=30),
    )
    actual = [(n.velocity, round(n.duration * 1920), n.release_velocity) for n in data.notes]
    assert actual == [(108, 480, 56), (46, 120, 30)]


def test_track_local_lyric_survives_simultaneous_bass():
    data = source([*note(36, 1)], [meta("lyrics", text="字"), *note(72, 0)])
    smf = decode(encode(data))
    assert [(i, m.text) for i, _, m in rows(smf, "lyrics")] == [(1, "字")]


def test_controller_only_channel_keeps_bend():
    data = source([*note()], [msg("pitchwheel", pitch=-284, channel=2, time=60)])
    assert [(i, tick, m.channel, m.pitch) for i, tick, m in rows(decode(encode(data)), "pitchwheel")] == [
        (1, 60, 2, -284)
    ]


def test_same_tick_bank_and_patch_before_first_note():
    data = source(
        [
            msg("control_change", control=0, value=0),
            msg("control_change", control=32, value=17),
            msg("program_change", program=4),
            *note(),
        ]
    )
    smf = decode(encode(data))
    ordered = [
        m.type if m.type != "control_change" else f"cc{m.control}"
        for m in smf.tracks[0]
        if m.type in ("program_change", "note_on") or (m.type == "control_change" and m.control in (0, 32))
    ]
    assert ordered == ["cc0", "cc32", "program_change", "note_on"]


def test_rpn_selector_precedes_data_entry():
    data = source([*note(), *(msg("control_change", control=c, value=v) for c, v in [(101, 0), (100, 0), (6, 12)])])
    assert [m.control for _, _, m in rows(decode(encode(data)), "control_change") if m.control != 7] == [101, 100, 6]


def test_nonzero_program_before_first_note_keeps_timing():
    data = source([msg("program_change", program=39, time=240), *note(start=720)])
    assert [tick for _, tick, m in rows(decode(encode(data)), "program_change") if m.program == 39] == [240]


def test_wave_lead_in_keeps_conductor_positions():
    data = source(
        [
            meta("set_tempo", tempo=500000),
            meta("time_signature", numerator=2, denominator=4),
            meta("marker", text="A"),
            *note(length=960),
            meta("time_signature", numerator=4, denominator=4, time=960),
            meta("marker", text="B"),
            meta("set_tempo", tempo=600000, time=1920),
            *note(start=960),
        ]
    )
    back = midi.read_bytes(encode(data, "wavetone"), wavetone=True)
    assert (back.tempo_map, back.meter_map, back.markers) == (data.tempo_map, data.meter_map, data.markers)


def test_daw_retains_timed_text_key_and_terminal_rest():
    data = source(
        [meta("key_signature", key="Ab"), meta("text", text="Fm7", time=120), *note(), meta("end_of_track", time=600)]
    )
    smf = decode(encode(data))
    observed = (
        [m.key for _, _, m in rows(smf, "key_signature")],
        [(tick, m.text) for _, tick, m in rows(smf, "text")],
        [tick for _, tick, _ in rows(smf, "end_of_track")],
    )
    assert observed == (["Ab"], [(120, "Fm7")], [960])


def test_gui_daw_keeps_short_notes(midi_window, tmp_path):
    w = midi_window
    w.apply_midi(source(note(60, length=12)))
    p = tmp_path / "short.nto"
    assert w.save_project(p)
    assert w.load_project(p)
    smf = export_window(w)
    assert [(tick, m.note) for _, tick, m in rows(smf, "note_off")] == [(12, 60)]


def test_gui_daw_keeps_pitches_outside_piano(midi_window):
    w = midi_window
    w.apply_midi(source([*note(12), *note(115)]))
    assert [m.note for _, _, m in rows(export_window(w), "note_on")] == [12, 115]


def test_high_ppq_nto_save_load_keeps_one_tick_start(midi_window, tmp_path):
    w = midi_window
    w.apply_midi(source(note(60, start=1, length=960), ppq=7680))
    assert [tick for _, tick, _ in rows(export_window(w), "note_on")] == [1]
    p = tmp_path / "high-ppq.nto"
    assert w.save_project(p)
    assert w.load_project(p)
    assert [tick for _, tick, _ in rows(export_window(w), "note_on")] == [1]


def test_channel_renumber_moves_automation(midi_window):
    w = midi_window
    w.apply_midi(source([*note(62, 1), msg("pitchwheel", channel=1, pitch=356)]))
    assert w.view.set_channel_number(1, 4)
    smf = export_window(w)
    assert [m.channel for _, _, m in rows(smf, "note_on")] == [4]
    assert [m.channel for _, _, m in rows(smf, "pitchwheel")] == [4]


def test_delete_channel_removes_automation(midi_window):
    w = midi_window
    w.apply_midi(source([*note(60, 0)], [*note(62, 1), msg("pitchwheel", channel=1, pitch=356)]))
    assert w.view.remove_channel(1)
    assert not rows(export_window(w), "pitchwheel")


def test_merge_undo_removes_new_controller_on_existing_channel(midi_window):
    w = midi_window
    w.view.set_channels((Channel(channel=0),))
    w.view.set_notes([(60, 0.0, 1.0, 0)])
    w.apply_midi(source([*note(62, 1), msg("pitchwheel", channel=1, pitch=356)]), "merge", (0,))
    assert len(w.view.notes()) == 2 and len(rows(export_window(w), "pitchwheel")) == 1
    w.view.undo()
    assert len(w.view.notes()) == 1
    assert not rows(export_window(w), "pitchwheel")


def test_replace_undo_restores_all_midi_state(midi_window):
    w = midi_window
    w.view.set_tempo(TempoMap.single(120), keep_notes=False)
    w.view.set_meter_map(MeterMap((MeterPoint(0, 3, 4),)))
    w.view.set_markers((Marker(0.0, "Before"),))
    w.view.set_notes([(60, 0.0, 1.0, 0)])
    w.view.undo_stack.clear()
    original = w._midi_export("daw")
    other = source(
        [meta("marker", text="After"), meta("set_tempo", tempo=600000), *note(64), msg("pitchwheel", pitch=-123)]
    )
    w.apply_midi(other)
    w.view.undo()
    restored = w._midi_export("daw")
    assert [key for key in original if original[key] != restored[key]] == []


def test_standard_means_one_track_per_channel():
    data = source([meta("track_name", name="Conductor")], [*note(36, 9)], [*note(42, 9)])
    assert len(decode(encode(data, "standard")).tracks) == 1


def test_missing_initial_meter_does_not_rewrite_opening_section():
    data = source([*note(length=960), meta("time_signature", numerator=3, denominator=4, time=2880)])
    smf = decode(encode(data))
    assert [(tick, m.numerator, m.denominator) for _, tick, m in rows(smf, "time_signature")] == [
        (0, 4, 4),
        (3840, 3, 4),
    ]


def test_gui_tempo_display_must_not_round_imported_map(midi_window):
    # 123.45679... BPM, with an onset on beat 400. The display is allowed to show 123.5.
    w = midi_window
    w.apply_midi(source([meta("set_tempo", tempo=486000), *note(60, start=960 * 400, length=960)]))
    smf = export_window(w)
    observed = ([m.tempo for _, _, m in rows(smf, "set_tempo")], [tick for _, tick, _ in rows(smf, "note_on")])
    assert observed == ([486000], [384000])
