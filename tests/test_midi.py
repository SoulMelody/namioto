# SPDX-License-Identifier: AGPL-3.0-only
"""Reading and writing MIDI files: the codec, its tempo walk and the WaveTone lead-in."""

from __future__ import annotations

import io
from typing import Any

import mido
import pytest

from namioto import midi, project
from namioto.channels import Channel
from namioto.meter_map import MeterMap, MeterPoint
from namioto.tempo_map import TempoMap, TempoPoint


def file_with(tracks, *, ppq: int = 480, tempo: int = 500000) -> mido.MidiFile:
    """A type 1 file with the conductor track every other one has."""
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq, charset="utf-8")
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    conductor.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(conductor)
    for name, messages in tracks:
        track = mido.MidiTrack()
        if name:
            track.append(mido.MetaMessage("track_name", name=name, time=0))
        track.extend(messages)
        mid.tracks.append(track)
    return mid


def note(channel: int, pitch: int, start: int, end: int, velocity: int = 100) -> list:
    return [
        mido.Message("note_on", channel=channel, note=pitch, velocity=velocity, time=start),
        mido.Message("note_on", channel=channel, note=pitch, velocity=0, time=end - start),
    ]


def absolute(track) -> list[tuple[int, Any]]:
    """(tick, message) with the delta times added up, the way a reader has to."""
    tick, events = 0, []
    for message in track:
        tick += message.time
        events.append((tick, message))
    return events


def test_a_round_trip_keeps_the_notes_and_the_channels(tmp_path) -> None:
    channels = (
        Channel(channel=0, program=4, volume=90),
        Channel(channel=3, program=48, volume=127),
    )
    notes = (
        project.Note(1.0, 0.5, 60, 0),
        project.Note(1.25, 0.25, 64, 3),
        project.Note(2.0, 1.0, 67, 0),
    )
    imported = midi.read(midi.write(tmp_path / "out.mid", channels, notes, 120.0))

    assert [(channel.channel, channel.program, channel.volume, channel.name) for channel in imported.channels] == [
        (0, 4, 90, ""),
        (3, 48, 127, ""),
    ]
    assert [(note.pitch, note.channel) for note in imported.notes] == [(60, 0), (64, 3), (67, 0)]
    for written, back in zip(notes, imported.notes, strict=True):
        assert abs(written.start - back.start) < 0.002
        assert abs(written.duration - back.duration) < 0.002


def test_a_files_track_name_is_kept(tmp_path) -> None:
    """Track names label both the channel that plays them and the saved `MidiTrackInfo`."""
    path = tmp_path / "named.mid"
    file_with([("Lead", [*note(0, 60, 0, 480)])]).save(path)

    imported = midi.read(path)
    assert imported.channels[0].name == "Lead"
    assert imported.tracks[1].name == "Lead"


def test_export_writes_lyrics_as_lyric_meta_events_on_the_notes_channel(tmp_path) -> None:
    channels = (Channel(channel=0), Channel(channel=2))
    notes = (
        project.Note(0.5, 0.5, 60, 0, lyric="歌"),
        project.Note(1.0, 0.5, 62, 0),  # no lyric: writes no lyric event
        project.Note(1.0, 0.5, 64, 2, lyric="きみ"),
    )
    data = midi.to_bytes(channels, notes, 120.0)
    mid = mido.MidiFile(file=io.BytesIO(data), charset="utf-8")
    lyrics_by_track = []
    for track in mid.tracks:
        tick = 0
        found = []
        for msg in track:
            tick += msg.time
            if msg.type == "lyrics":
                found.append((tick, msg.text))
        lyrics_by_track.append(found)
    # track 0 holds channel 0, track 1 channel 2; 0.5 s at 120 BPM is 1 beat; UTF-8 survives roundtrip
    assert lyrics_by_track == [[(midi.PPQ, "歌")], [(2 * midi.PPQ, "きみ")]]

    late = midi.to_bytes(channels, notes, 120.0, wavetone=True)
    mid_late = mido.MidiFile(file=io.BytesIO(late), charset="utf-8")
    lead = midi.LEAD_IN_BEATS * midi.PPQ
    absolute = 0
    ticks = []
    for msg in mid_late.tracks[0]:
        absolute += msg.time
        if msg.type == "lyrics":
            ticks.append(absolute)
    assert ticks == [lead + midi.PPQ]


def write_lyric_midi_with_charset(path, encoding: str, lyrics: list[str], lead_ticks: int = 0, ppq: int = 480) -> None:
    """Build a real MIDI file whose `lyrics` meta events are encoded in `encoding` raw bytes."""
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq, charset=encoding)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM: 480 ticks per beat
    raw_events = []  # (absolute_tick, priority, message)
    for i, lyric in enumerate(lyrics):
        start = lead_ticks + i * 480
        pitch = 60 + (i % 5)
        raw_events.append((start, 2, mido.Message("note_on", channel=0, note=pitch, velocity=100)))
        raw_events.append((start + 400, 1, mido.Message("note_off", channel=0, note=pitch, velocity=0)))
        raw_events.append((start + 2, 0, mido.MetaMessage("lyrics", text=lyric)))  # a couple of ticks late
    raw_events.append((0, 3, mido.MetaMessage("track_name", name="Vocal Track")))
    raw_events.sort(key=lambda item: (item[0], item[1]))
    prev = 0
    for tick, _order, message in raw_events:
        message.time = tick - prev
        prev = tick
        track.append(message)
    mid.tracks.append(track)
    mid.save(path)


@pytest.mark.parametrize(
    "encoding,lyrics",
    [
        ("utf-8", ["ら", "り", "歌", "雲"]),
        ("cp932", ["あいう", "歌", "ら", "り", "故", "人"]),
        ("euc_jp", ["更に雨", "雲煙", "故人", "離る"]),
        ("gbk", ["歌词", "隔窗", "雨叹", "霜雪", "寒在", "世情"]),
        ("big5", ["歌詞", "隔窗", "雨歎", "霜雪", "寒在"]),
    ],
)
@pytest.mark.parametrize("wavetone", [False, True])
def test_midi_lyrics_import_handles_non_utf8_encodings(tmp_path, encoding, lyrics, wavetone) -> None:
    lead = midi.LEAD_IN_BEATS * midi.PPQ if wavetone else 0
    path = tmp_path / f"{encoding}-{wavetone}.mid"
    write_lyric_midi_with_charset(path, encoding, lyrics, lead_ticks=lead)

    imported = midi.read(path, wavetone=wavetone)
    assert len(imported.notes) == len(lyrics)
    assert [n.lyric for n in imported.notes] == lyrics


def test_utf8_lyric_export_and_import_roundtrip_preserves_lyrics(tmp_path) -> None:
    channels = (Channel(channel=0),)
    notes = (
        project.Note(0.0, 0.4, 60, 0, lyric="雨"),
        project.Note(0.5, 0.4, 62, 0),  # unlyric'd note in between stays lyric-less
        project.Note(1.0, 0.4, 64, 0, lyric="雲"),
    )
    path = midi.write(tmp_path / "roundtrip.mid", channels, notes, 120.0)
    imported = midi.read(path)
    assert [(round(n.start, 3), n.lyric) for n in imported.notes] == [(0.0, "雨"), (0.5, ""), (1.0, "雲")]


def test_the_export_puts_every_note_where_it_belongs(tmp_path) -> None:
    """A note sits at its own tick, with nothing in front of it: WaveTone starts one bar late,
    and copying that would make our own round trips drift a bar."""
    channels = (Channel(channel=0),)
    notes = (project.Note(1.5, 0.5, 60, 0),)
    plain = midi.write(tmp_path / "plain.mid", channels, notes, 120.0)
    events = absolute(mido.MidiFile(plain).tracks[0])
    # program change and volume, then the note 1.5 s in, which is 3 beats at 120 BPM
    assert [tick for tick, message in events if not message.is_meta] == [0, 0, 3 * midi.PPQ, 4 * midi.PPQ]

    late = midi.write(tmp_path / "late.mid", channels, notes, 120.0, wavetone=True)
    played = [tick for tick, message in absolute(mido.MidiFile(late).tracks[0]) if not message.is_meta]
    assert played == [
        0,
        0,
        3 * midi.PPQ + midi.LEAD_IN_BEATS * midi.PPQ,
        4 * midi.PPQ + midi.LEAD_IN_BEATS * midi.PPQ,
    ]
    assert midi.read(late, wavetone=True).notes[0].start == pytest.approx(1.5, abs=0.002)


def test_the_first_channel_opens_the_file_with_the_tempo(tmp_path) -> None:
    """No conductor track stands in front of the channels: the notes start on track 0."""
    channels = (Channel(channel=0), Channel(channel=1))
    notes = (project.Note(0.0, 1.0, 60, 0), project.Note(0.0, 1.0, 62, 1))
    path = midi.write(tmp_path / "tracks.mid", channels, notes, 120.0)
    tracks = mido.MidiFile(path).tracks

    assert len(tracks) == 2
    assert tracks[0][0].type == "set_tempo"
    assert {message.channel for message in tracks[0] if message.type == "note_on"} == {0}
    assert {message.channel for message in tracks[1] if message.type == "note_on"} == {1}


def test_wavetone_files_lose_their_lead_in_only_when_asked(tmp_path) -> None:
    """WaveTone writes every note a bar (4/4) late: see a `vocal.mid` it exported."""
    path = tmp_path / "wavetone.mid"
    file_with([("", [*note(0, 60, 1920 + 480, 1920 + 960)])]).save(path)

    assert midi.read(path, wavetone=False).notes[0].start == pytest.approx(2.5)
    assert midi.read(path, wavetone=True).notes[0].start == pytest.approx(0.5)


def test_a_file_that_starts_at_once_keeps_its_notes(tmp_path) -> None:
    """Nothing may be lost to a bar that only a WaveTone file has in front of it."""
    path = tmp_path / "plain.mid"
    messages = [
        mido.Message("note_on", channel=0, note=60, velocity=100, time=0),
        mido.Message("note_on", channel=0, note=64, velocity=100, time=240),
        mido.Message("note_on", channel=0, note=60, velocity=0, time=240),
        mido.Message("note_on", channel=0, note=64, velocity=0, time=240),
    ]
    file_with([("", messages)]).save(path)

    imported = midi.read(path, wavetone=True)
    assert [(note.pitch, note.start) for note in imported.notes] == [(60, 0.0), (64, 0.25)]
    assert imported.dropped == 0


def test_a_type_zero_file_is_split_by_channel(tmp_path) -> None:
    track = mido.MidiTrack()
    for channel, program, volume in ((0, 4, 90), (9, 0, 127)):
        track.append(mido.Message("program_change", channel=channel, program=program, time=0))
        track.append(mido.Message("control_change", channel=channel, control=7, value=volume, time=0))
    track.extend(note(0, 60, 0, 480))
    track.extend(note(9, 36, 480, 960))
    flat = mido.MidiFile(type=0, ticks_per_beat=480, charset="utf-8")
    flat.tracks.append(track)
    flat.save(tmp_path / "flat.mid")

    imported = midi.read(tmp_path / "flat.mid")
    # the percussion channel is a channel like any other
    assert [channel.channel for channel in imported.channels] == [0, 9]
    assert [channel.program for channel in imported.channels] == [4, 0]
    assert [channel.volume for channel in imported.channels] == [90, 127]
    assert [(note.pitch, note.channel) for note in imported.notes] == [(60, 0), (36, 9)]


def test_the_tempo_map_is_walked_and_the_first_tempo_is_the_grid(tmp_path) -> None:
    path = tmp_path / "tempo.mid"
    mid = file_with([("", [*note(0, 60, 480, 960)])])
    mid.tracks[0].insert(1, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60), time=480))
    mid.save(path)

    imported = midi.read(path)
    assert imported.bpm == 120.0
    assert imported.tempo_changes == 1
    # the first beat is 0.5 s at 120, the second a whole second at 60
    assert imported.notes[0].start == pytest.approx(0.5)
    assert imported.notes[0].duration == pytest.approx(1.0)
    # and the change is kept as a point on the grid, on beat 1
    assert imported.tempo_map.points == (TempoPoint(0.0, 120.0), TempoPoint(1.0, 60.0))


def test_a_tempo_map_is_written_as_several_tempo_events_and_read_back(tmp_path) -> None:
    tempo = TempoMap((TempoPoint(0.0, 120.0), TempoPoint(4.0, 60.0)))
    path = tmp_path / "speeds.mid"
    # a note in each stretch: 0-2 s is beats 0-4, 2-6 s is beats 4-8
    notes = (project.Note(0.0, 1.0, 60, 0), project.Note(2.5, 1.0, 64, 0))
    midi.write(path, (Channel(channel=0),), notes, tempo)

    written = mido.MidiFile(path)
    changes = [message for track in written.tracks for message in track if message.type == "set_tempo"]
    assert [round(mido.tempo2bpm(message.tempo)) for message in changes] == [120, 60]

    imported = midi.read(path)
    assert imported.tempo_map == tempo
    assert [note.start for note in imported.notes] == pytest.approx([0.0, 2.5])
    assert [note.duration for note in imported.notes] == pytest.approx([1.0, 1.0])


def test_one_bpm_is_still_written_as_one_tempo_event(tmp_path) -> None:
    path = tmp_path / "one.mid"
    midi.write(path, (Channel(channel=0),), (project.Note(1.0, 0.5, 60, 0),), 120.0)
    written = mido.MidiFile(path)
    changes = [message for track in written.tracks for message in track if message.type == "set_tempo"]
    assert len(changes) == 1
    assert midi.read(path).tempo_map.is_single


def test_a_plain_four_four_score_writes_the_one_signature_it_always_wrote(tmp_path) -> None:
    path = tmp_path / "four.mid"
    midi.write(path, (Channel(channel=0),), (project.Note(1.0, 0.5, 60, 0),), 120.0)
    signatures = [
        message for track in mido.MidiFile(path).tracks for message in track if message.type == "time_signature"
    ]
    assert len(signatures) == 1
    assert (signatures[0].numerator, signatures[0].denominator) == (4, 4)
    assert signatures[0].time == 0
    # no meter passed at all still writes the same file as a plain 4/4 project did before
    assert midi.to_bytes((Channel(channel=0),), (project.Note(1.0, 0.5, 60, 0),), 120.0) == path.read_bytes()
    assert midi.to_bytes((), (), 120.0, meter_map=MeterMap.single()) == midi.to_bytes((), (), 120.0)


def test_a_meter_change_is_written_as_one_signature_on_its_own_beat(tmp_path) -> None:
    meter = MeterMap.from_pairs([[0, 4, 1], [8, 3, 1]])
    path = tmp_path / "meters.mid"
    midi.write(path, (Channel(channel=0),), (project.Note(1.0, 0.5, 60, 0),), 120.0, meter_map=meter)

    written = mido.MidiFile(path)
    events = [message for track in written.tracks for message in track if message.type == "time_signature"]
    assert [(message.numerator, message.denominator) for message in events] == [(4, 4), (3, 4)]
    # the second change lands on beat 8, on the file's own division
    ticks = [tick for tick, message in absolute(written.tracks[0]) if message.type == "time_signature"]
    assert ticks == [0, 8 * midi.PPQ]


def test_eighth_note_time_signatures_write_and_read_back_exactly() -> None:
    meter = MeterMap((MeterPoint(0.0, 6, 8, 1), MeterPoint(3.0, 7, 8, 1)))
    data = midi.to_bytes((Channel(channel=0),), (project.Note(0.5, 0.5, 60, 0),), 120.0, meter_map=meter)
    stream = mido.MidiFile(file=io.BytesIO(data))
    events = [
        (tick, msg.numerator, msg.denominator)
        for tick, msg in absolute(stream.tracks[0])
        if msg.type == "time_signature"
    ]
    assert events == [(0, 6, 8), (3 * 480, 7, 8)]
    back = midi.read_bytes(data).meter_map
    assert [(point.numerator, point.denominator) for point in back.points] == [(6, 8), (7, 8)]


def test_a_signature_shares_its_beat_with_the_notes_without_getting_in_front_of_them(tmp_path) -> None:
    meter = MeterMap.from_pairs([[0, 4, 1], [8, 3, 1]])
    path = tmp_path / "order.mid"
    midi.write(
        path,
        (Channel(channel=0),),
        (project.Note(0.5, 0.25, 60, 0), project.Note(3.0, 0.5, 62, 0)),
        TempoMap((TempoPoint(0.0, 120.0), TempoPoint(4.0, 60.0))),
        meter_map=meter,
    )
    written = mido.MidiFile(path)
    events = absolute(written.tracks[0])
    # a reader walks delta times, so none of them may be negative
    assert all(message.time >= 0 for track in written.tracks for message in track)
    # at the opening tick the conductor's meta events come before the channel's own, which is the
    # order mido writes and the order a reader expects: the grid is set up, then the notes land on it
    opening = [message.type for tick, message in events if tick == 0]
    assert opening[0] == "set_tempo"
    assert "program_change" in opening
    # and the later signature sits on its own beat, after the notes of the bars before it
    signature_ticks = [tick for tick, message in events if message.type == "time_signature"]
    note_ticks = [tick for tick, message in events if message.type == "note_on"]
    assert signature_ticks == [0, 8 * midi.PPQ]
    assert all(tick < 8 * midi.PPQ for tick in note_ticks)


def test_a_file_with_no_channel_still_carries_every_signature() -> None:
    meter = MeterMap.from_pairs([[0, 4, 1], [8, 3, 1]])
    data = midi.to_bytes((), (), TempoMap((TempoPoint(0.0, 120.0), TempoPoint(4.0, 60.0))), meter_map=meter)
    written = mido.MidiFile(file=io.BytesIO(data))
    events = [message for track in written.tracks for message in track if message.type == "time_signature"]
    assert [message.numerator for message in events] == [4, 3]
    assert all(message.time >= 0 for track in written.tracks for message in track)


def test_a_note_that_never_ends_is_dropped(tmp_path) -> None:
    messages = [
        mido.Message("note_on", channel=0, note=60, velocity=100, time=0),
        mido.Message("note_on", channel=0, note=64, velocity=100, time=480),
        mido.Message("note_on", channel=0, note=60, velocity=0, time=0),
    ]
    path = tmp_path / "open.mid"
    file_with([("", messages)]).save(path)

    imported = midi.read(path)
    assert [note.pitch for note in imported.notes] == [60]
    assert imported.dropped == 1


def test_overlapping_notes_of_one_pitch_pair_in_order(tmp_path) -> None:
    messages = [
        mido.Message("note_on", channel=0, note=60, velocity=100, time=0),
        mido.Message("note_on", channel=0, note=60, velocity=90, time=480),
        mido.Message("note_on", channel=0, note=60, velocity=0, time=480),
        mido.Message("note_on", channel=0, note=60, velocity=0, time=480),
    ]
    path = tmp_path / "overlap.mid"
    file_with([("", messages)]).save(path)

    imported = midi.read(path)
    assert [(round(note.start, 3), round(note.duration, 3)) for note in imported.notes] == [
        (0.0, 1.0),
        (0.5, 1.0),
    ]


def test_channels_past_the_limit_are_left_out(tmp_path) -> None:
    messages = []
    for channel in range(4):
        messages.extend(note(channel, 60 + channel, channel, channel + 480))
    path = tmp_path / "many.mid"
    file_with([("", messages)]).save(path)

    imported = midi.read(path, limit=2)
    assert [channel.channel for channel in imported.channels] == [0, 1]
    assert imported.left_out == (2, 3)
    assert len(imported.notes) == 2


def test_a_note_drawn_on_the_grid_lands_on_its_tick(tmp_path) -> None:
    # 0.5 beats in and one beat long at 120 BPM: an eighth-note grid divides the tick exactly
    notes = (project.Note(0.25, 0.5, 60, 0),)
    path = midi.write(tmp_path / "grid.mid", (Channel(channel=0),), notes, 120.0)

    events = absolute(mido.MidiFile(path).tracks[0])
    assert [tick for tick, message in events if not message.is_meta] == [0, 0, midi.PPQ // 2, 3 * midi.PPQ // 2]


def test_a_note_shorter_than_a_tick_still_has_one(tmp_path) -> None:
    path = midi.write(tmp_path / "tiny.mid", (Channel(channel=0),), (project.Note(0.0, 0.00001, 60, 0),), 120.0)
    assert len(midi.read(path).notes) == 1


def test_a_file_whose_text_is_not_utf8_still_reads(tmp_path) -> None:
    """A name is not read any more, but the file still has to load: its bytes are not ours to fix."""
    path = tmp_path / "latin.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480, charset="latin1")
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Café", time=0))
    track.extend(note(0, 60, 0, 480))
    mid.tracks.append(track)
    mid.save(path)

    assert len(midi.read(path).notes) == 1


def test_a_channel_without_its_own_metadata_gets_the_plain_defaults(tmp_path) -> None:
    path = tmp_path / "plain.mid"
    file_with([("", [*note(2, 60, 0, 480)])]).save(path)

    imported = midi.read(path)
    assert imported.channels[0].name == ""
    assert imported.channels[0].program == 0
    assert imported.channels[0].volume == midi.DEFAULT_VOLUME
    assert imported.channels[0].channel == 2


def test_the_ticks_per_beat_of_the_file_are_respected(tmp_path) -> None:
    path = tmp_path / "ppq.mid"
    file_with([("", [*note(0, 60, 960, 1920)])], ppq=960).save(path)

    imported = midi.read(path)
    assert imported.notes[0].start == pytest.approx(0.5)
    assert imported.notes[0].duration == pytest.approx(0.5)


def test_a_file_that_is_not_midi_says_so(tmp_path) -> None:
    bogus = tmp_path / "bogus.mid"
    bogus.write_bytes(b"this is not a MIDI file, it is a note to self")
    with pytest.raises(OSError):
        midi.read(bogus)

    empty = tmp_path / "empty.mid"
    empty.write_bytes(b"")
    with pytest.raises((EOFError, OSError, ValueError)):
        midi.read(empty)


def build_rich_midi(path) -> mido.MidiFile:
    """An 11-instrument-track score at PPQ 960 with bends, CCs, markers, meter and tempo changes."""
    mid = mido.MidiFile(type=1, ticks_per_beat=960, charset="utf-8")
    conductor = mido.MidiTrack()
    raw: list[tuple[int, int, mido.Message | mido.MetaMessage]] = [
        (0, 0, mido.MetaMessage("set_tempo", tempo=500000)),
        (0, 0, mido.MetaMessage("time_signature", numerator=2, denominator=4)),
        (4 * 960, 0, mido.MetaMessage("set_tempo", tempo=600000)),  # 100 BPM from beat 4
        (4 * 960, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    for index in range(21):
        raw.append((index * 2 * 960, 0, mido.MetaMessage("marker", text=f"Section {index + 1}")))
    prev = 0
    for tick, _order, message in sorted(raw, key=lambda item: (item[0], item[1])):
        message.time = tick - prev
        conductor.append(message)
        prev = tick
    mid.tracks.append(conductor)

    velocities = list(range(20, 98))  # 78 distinct velocities
    for index in range(11):
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=f"Instrument {index}", time=0))
        track.append(mido.Message("program_change", channel=index, program=index * 3, time=0))
        track.append(mido.Message("control_change", channel=index, control=10, value=64 + index, time=0))
        events: list[tuple[int, int, mido.Message]] = []
        for step in range(8):
            start = step * 960 + index
            end = start + 720
            velocity = velocities[(index * 7 + step) % len(velocities)]
            events.append((start, 3, mido.Message("note_on", channel=index, note=60 + index, velocity=velocity)))
            events.append((end, 1, mido.Message("note_off", channel=index, note=60 + index, velocity=12 + index)))
        for bend in range(20):
            events.append((bend * 240, 2, mido.Message("pitchwheel", channel=index, pitch=bend * 100 - 900)))
        for expr in range(5):
            events.append((expr * 480, 2, mido.Message("control_change", channel=index, control=11, value=40 + expr)))
        events.append((960 * 3, 2, mido.Message("control_change", channel=index, control=64, value=127)))
        events.append((960 * 4, 2, mido.Message("control_change", channel=index, control=64, value=0)))
        events.append((960 * 5, 2, mido.Message("program_change", channel=index, program=100 + index)))
        prev = 0
        for tick, _order, message in sorted(events, key=lambda item: (item[0], item[1])):
            message.time = tick - prev
            track.append(message)
            prev = tick
        mid.tracks.append(track)
    mid.save(path)
    return mid


def export_imported(data: bytes, preset: str = "daw") -> mido.MidiFile:
    imported = midi.read_bytes(data, wavetone=False)
    out = midi.to_bytes(
        imported.channels,
        imported.notes,
        imported.tempo_map,
        preset=preset,
        meter_map=imported.meter_map,
        events=imported.events,
        tracks=imported.tracks,
        markers=imported.markers,
        ppq=imported.ppq,
    )
    return mido.MidiFile(file=io.BytesIO(out))


def collect_exported(smfile: mido.MidiFile) -> dict:
    notes_on, pitchwheels, ccs, programs, markers, signatures = [], [], [], [], [], []
    track_names = []
    for track in smfile.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                notes_on.append((tick, msg.channel, msg.note, msg.velocity))
            elif msg.type == "pitchwheel":
                pitchwheels.append((tick, msg.channel, msg.pitch))
            elif msg.type == "control_change":
                ccs.append((tick, msg.channel, msg.control, msg.value))
            elif msg.type == "program_change":
                programs.append((tick, msg.channel, msg.program))
            elif msg.type == "marker":
                markers.append((tick, msg.text))
            elif msg.type == "time_signature":
                signatures.append((tick, msg.numerator, msg.denominator))
        for msg in track:
            if msg.type == "track_name":
                track_names.append(msg.name)
                break
    return {
        "notes_on": sorted(notes_on),
        "pitchwheels": sorted(pitchwheels),
        "ccs": sorted(ccs),
        "programs": sorted(programs),
        "markers": sorted(markers),
        "signatures": sorted(signatures),
        "track_names": track_names,
    }


def test_daw_round_trip_preserves_every_fidelity_row(tmp_path) -> None:
    source_path = tmp_path / "rich.mid"
    original = build_rich_midi(source_path)

    exported = export_imported(source_path.read_bytes(), preset="daw")
    assert exported.ticks_per_beat == 960
    assert len(exported.tracks) == len(original.tracks) == 12

    before = collect_exported(original)
    after = collect_exported(exported)
    assert len(after["notes_on"]) == len(before["notes_on"]) == 88
    assert {row[3] for row in after["notes_on"]} == {row[3] for row in before["notes_on"]}
    assert after["pitchwheels"] == before["pitchwheels"]
    # CC10 pan (11), CC11 expression (55) and CC64 pedal (22) all survive; only the opening CC7s differ
    cc_after = [row for row in after["ccs"] if row[2] != 7]
    assert cc_after == before["ccs"]
    assert sum(1 for row in after["programs"] if row[2] >= 100) == 11
    assert after["markers"] == before["markers"] and len(after["markers"]) == 21
    assert after["signatures"] == before["signatures"]
    assert after["track_names"] == before["track_names"]
    # release velocities ride on note_off too
    releases = [msg.velocity for track in exported.tracks for msg in track if msg.type == "note_off"]
    assert all(12 <= value <= 22 for value in releases)


def test_standard_and_wavetone_presets_choose_lead_in_and_layout(tmp_path) -> None:
    source_path = tmp_path / "rich.mid"
    build_rich_midi(source_path)

    standard = export_imported(source_path.read_bytes(), preset="standard")
    plain_notes = [row for row in collect_exported(standard)["notes_on"] if row[0] < 4 * 960]
    assert min(row[0] for row in plain_notes) < 960  # no four-beat lead-in pushed in front of notes

    wavetone = export_imported(source_path.read_bytes(), preset="wavetone")
    assert len(wavetone.tracks) == 11  # WaveTone layout is one track per channel
    assert len(collect_exported(wavetone)["pitchwheels"]) == 220  # curves are still not dropped
    stream = io.BytesIO()
    wavetone.save(file=stream)
    back = midi.read_bytes(stream.getvalue(), wavetone=True)
    original_notes = midi.read(source_path)
    assert [(round(n.start, 3), n.velocity) for n in back.notes] == [
        (round(n.start, 3), n.velocity) for n in original_notes.notes
    ]

    with pytest.raises(ValueError):
        midi.to_bytes((), (), 120.0, preset="nonsense")


def test_controller_events_and_release_velocity_round_trip_in_seconds() -> None:
    channel = Channel(channel=0)
    notes = (project.Note(0.0, 0.5, 60, 0, velocity=37, release_velocity=9),)
    events = (
        project.MidiEvent(0.25, "pitchwheel", 0, value=-2048),
        project.MidiEvent(0.25, "control_change", 0, value=100, control=11),
        project.MidiEvent(0.4, "aftertouch", 0, value=30),
        project.MidiEvent(0.4, "polytouch", 0, value=25, note=60),
    )
    data = midi.to_bytes((channel,), notes, 120.0, wavetone=False, events=events)
    imported = midi.read_bytes(data)
    assert imported.notes[0].velocity == 37
    assert imported.notes[0].release_velocity == 9
    curves = [
        (event.type, event.value, event.control, event.note)
        for event in imported.events
        if event.type != "program_change" and not (event.type == "control_change" and event.control == 7)
    ]
    assert curves == [
        ("pitchwheel", -2048, 0, 0),
        ("control_change", 100, 11, 0),
        ("aftertouch", 30, 0, 0),
        ("polytouch", 25, 0, 60),
    ]
