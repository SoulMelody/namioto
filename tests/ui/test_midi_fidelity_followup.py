# SPDX-License-Identifier: AGPL-3.0-only
"""New Namioto MIDI fidelity cases after the first round. No audio devices, models or music files.

Run with Namioto's venv from its root, passing this file directly to Python.
Alternatively place it in tests/ui/ and use the project's pytest command.
The tests assert the expected result, so failures identify outstanding issues.
"""

from __future__ import annotations

import io

import mido
import pytest

from namioto import midi, project
from namioto.ui.audio import MidiPortOut
from namioto.ui.channel_panel import ChannelPanel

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


def test_instrument_name_roundtrip():
    data = source([meta("instrument_name", name="Steel Guitar"), *note()])
    out = decode(encode(data))
    assert [(tick, event.name) for _, tick, event in rows(out, "instrument_name")] == [(0, "Steel Guitar")]


def test_instrument_name_written_from_project_metadata():
    info = project.MidiTrackInfo(0, events=(project.MidiMetaEvent(0, "instrument_name", text="Kit"),))
    smf = decode(midi.to_bytes((), (), 120, preset="daw", tracks=(info,)))
    assert [event.name for _, _, event in rows(smf, "instrument_name")] == ["Kit"]


def test_control_plain_tempo_and_split_drums(midi_window, tmp_path):
    w = midi_window
    w.apply_midi(
        source(
            [meta("set_tempo", tempo=500000), meta("text", text="test")],
            [meta("track_name", name="Kick"), *note(36, 9, length=8)],
            [meta("track_name", name="Hat"), *note(42, 9, length=8)],
        )
    )
    p = tmp_path / "percussion.nto"
    assert w.save_project(p)
    assert w.load_project(p)
    out = export_window(w)
    assert [(i, tick, m.note) for i, tick, m in rows(out, "note_off")] == [(1, 8, 36), (2, 8, 42)]
    assert [(tick, m.text) for _, tick, m in rows(out, "text")] == [(0, "test")]


def test_exact_tempo_after_single_tempo_project_reload(midi_window, tmp_path):
    w = midi_window
    w.apply_midi(source([meta("set_tempo", tempo=486000), *note(start=384000, length=960)]))

    def tempos_and_ticks():
        result = export_window(w)
        return (rows(result, "set_tempo")[0][2].tempo, rows(result, "note_on")[0][1])

    assert tempos_and_ticks() == (486000, 384000)
    p = tmp_path / "fractional.nto"
    assert w.save_project(p)
    assert w.load_project(p)
    assert tempos_and_ticks() == (486000, 384000)


def test_multitempo_map_after_project_reload(midi_window, tmp_path):
    w = midi_window
    w.apply_midi(
        source(
            [
                meta("set_tempo", tempo=486000),
                meta("set_tempo", tempo=600000, time=4000),
                *note(start=380000, length=960),
            ]
        )
    )
    p = tmp_path / "variable.nto"
    assert w.save_project(p)
    assert w.load_project(p)
    out = export_window(w)
    assert [(tick, m.tempo) for _, tick, m in rows(out, "set_tempo")] == [(0, 486000), (4000, 600000)]
    assert rows(out, "note_on")[0][1] == 384000


def test_undo_then_save_does_not_reapply_replaced_tempo(midi_window, tmp_path):
    w = midi_window
    w.view.set_notes([(60, 0.0, 1.0, 0)])
    w.view.undo_stack.clear()
    before = w.view.tempo.bpm
    assert before == 120
    w.apply_midi(source([meta("set_tempo", tempo=600000), *note(65)]))
    w.view.undo()
    assert w.view.tempo.bpm == before
    p = tmp_path / "undo.nto"
    assert w.save_project(p)
    assert project.load(p).tempo_map.bpm == before


def setup(program, volume, channel=0):
    return [
        msg("program_change", channel=channel, program=program),
        msg("control_change", channel=channel, control=7, value=volume),
    ]


def initial_setup(smf):
    programs = [m.program for _, tick, m in rows(smf, "program_change") if tick == 0]
    levels = [m.value for _, tick, m in rows(smf, "control_change") if tick == 0 and m.control == 7]
    return (programs[-1] if programs else None, levels[-1] if levels else None)


@pytest.mark.parametrize("preset", ["daw", "standard"])
def test_user_instrument_and_volume_edits_reach_file(midi_window, preset):
    w = midi_window
    w.apply_midi(source([*setup(4, 80), *note(), msg("program_change", program=12, time=300)]))
    w.view.set_channel_field(0, program=33, volume=51)
    smf = decode(midi.to_bytes(**w._midi_export(preset)))
    assert initial_setup(smf) == (33, 51)
    assert [(tick, m.program) for _, tick, m in rows(smf, "program_change") if tick] == [(540, 12)]


def test_merging_into_occupied_channel_keeps_destination_setup(midi_window):
    w = midi_window
    w.apply_midi(source([*setup(4, 80), *note()]))
    w.apply_midi(source([*setup(42, 16, 1), *note(72, 1)]), "merge", (0,))
    assert (w.view.channels[0].program, w.view.channels[0].volume) == (4, 80)
    assert initial_setup(export_window(w)) == (4, 80)


def test_untouched_note_only_track_does_not_generate_patch_change():
    smf = decode(encode(source(note())))
    assert not rows(smf, "program_change")


def test_controller_only_track_and_note_track_do_not_duplicate_patch():
    data = source([msg("program_change", program=40)], [*note(60)])
    smf = decode(encode(data))
    assert [(i, tick, m.program) for i, tick, m in rows(smf, "program_change")] == [(0, 0, 40)]


def test_adding_channel_does_not_inherit_an_unrelated_pedal_lane(midi_window):
    w = midi_window
    w.apply_midi(source(note(), [msg("control_change", channel=1, control=64, value=127, time=10)]))
    new = w.view.add_channel(program=5)
    assert new is not None
    w.view.add_note(67, 0.0, 1.0, channel=new.channel)
    smf = export_window(w)
    assert not [m for _, _, m in rows(smf, "control_change") if m.channel == new.channel and m.control == 64]


def test_sidebar_paste_targets_destination_track(midi_window):
    w = midi_window
    w.apply_midi(
        source(
            [meta("track_name", name="A"), *setup(2, 80), *note()],
            [meta("track_name", name="B"), *setup(5, 90, 1), *note(65, 1)],
        )
    )
    panel = ChannelPanel(w.view)
    panel._cards[0]._copy_track()
    panel._cards[1]._paste_track()
    out = export_window(w)
    copied = [(i, m.channel) for i, _, m in rows(out, "note_on") if m.note == 60 and m.channel == 1]
    assert copied == [(1, 1)]


def test_unpaired_notes_on_one_track_keep_individual_pitch():
    data = source(
        [msg("note_on", note=60, velocity=67), msg("note_on", note=64, velocity=87, time=10)],
        [msg("note_off", note=60, time=80), msg("note_off", note=64, time=40)],
    )
    assert (sorted((n.pitch, n.velocity) for n in data.notes), data.dropped) == ([(60, 67), (64, 87)], 0)


def test_track_without_notes_does_not_lose_timed_lyrics():
    data = source([meta("track_name", name="Words"), meta("lyrics", text="字", time=120)], note(start=120))
    smf = decode(encode(data))
    assert [(track, tick, m.text) for track, tick, m in rows(smf, "lyrics")] == [(0, 120, "字")]


def test_mixed_event_order_at_same_tick_is_preserved_on_unedited_track():
    on, off = note()
    data = source([on, off, msg("control_change", control=64, value=127)])
    smf = decode(encode(data))
    messages = [m.type for m in smf.tracks[0] if m.type in ("note_off", "control_change")]
    assert messages == ["note_off", "control_change"]


def test_no_lost_marker_when_multiple_markers_share_a_tick():
    data = source([meta("marker", text="A"), meta("marker", text="B"), *note()])
    assert [m.text for _, _, m in rows(decode(encode(data)), "marker")] == ["A", "B"]


class Port:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(list(message))


def player_for(events, delay=0):
    port = Port()
    player = MidiPortOut(port)
    player.events = tuple(events)
    player.delay_ms = delay
    player.set_program([(60, 1.0, 0.5, 0, 81, 16)], 1.0, ((0, 4, 88),))
    port.messages.clear()
    return player, port


def advance(player, elapsed):
    # Stop the timer so the event schedule is tested without sleeping.
    player._tick.stop()
    player._started -= elapsed
    player._advance()


def test_play_from_middle_restores_previous_program_expression_and_bend():
    player, port = player_for(
        [
            project.MidiEvent(0.2, "program_change", value=33),
            project.MidiEvent(0.3, "control_change", value=48, control=11),
            project.MidiEvent(0.4, "pitchwheel", value=4096),
        ]
    )
    player.play(0.9)
    advance(player, 0.2)
    player.stop()
    before = port.messages[: port.messages.index([0x90, 60, 81])]
    assert [0xC0, 33] in before and [0xB0, 11, 48] in before and [0xE0, 0, 96] in before


def test_negative_delay_does_not_skip_initial_bank_select():
    player, port = player_for(
        [
            project.MidiEvent(0.0, "control_change", value=17, control=32),
            project.MidiEvent(0.0, "program_change", value=4),
        ],
        delay=-50,
    )
    player.play()
    advance(player, 1.02)
    player.stop()
    before = port.messages[: port.messages.index([0x90, 60, 81])]
    assert [0xB0, 32, 17] in before and [0xC0, 4] in before


def test_stopping_before_pedal_release_resets_pedal_and_bend():
    player, port = player_for(
        [
            project.MidiEvent(0.0, "control_change", value=127, control=64),
            project.MidiEvent(0.0, "pitchwheel", value=2048),
            project.MidiEvent(1.6, "control_change", value=0, control=64),
        ]
    )
    player.play()
    advance(player, 1.1)
    assert [0xB0, 64, 127] in port.messages and [0xE0, 0, 80] in port.messages
    port.messages.clear()
    player.stop()
    assert ([0xB0, 64, 0] in port.messages and [0xE0, 0, 64] in port.messages) or [0xB0, 121, 0] in port.messages
