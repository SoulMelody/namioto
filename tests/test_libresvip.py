# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for LibreSVIP (OpenSVIP) JSON export against `libresvip.model.base`'s schema."""

from __future__ import annotations

import json

from namioto import libresvip
from namioto.channels import Channel
from namioto.meter_map import MeterMap, MeterPoint
from namioto.pitch_curve import PitchCurve
from namioto.tempo_map import TempoMap, TempoPoint


def test_libresvip_project_carries_tempo_meter_lyric_notes_pitch_and_audio(tmp_path) -> None:
    tempo = TempoMap((TempoPoint(0.0, 120.0), TempoPoint(4.0, 60.0)))
    # beat 4 is bar 2 (index 1) in 4/4, and switches to 3/4 there
    meter = MeterMap((MeterPoint(0.0, 4, 4, 1), MeterPoint(4.0, 3, 4, 2)))
    notes = [
        libresvip.LyricNote(60, 0.0, 1.0, channel=0, lyric="ら"),
        libresvip.LyricNote(62, 1.0, 0.5, channel=0, lyric="り"),
        libresvip.LyricNote(64, 4.5, 1.0, channel=2, lyric="歌"),
    ]
    # 120 BPM: beat 0 -> 0 s, beat 4 -> 2 s; then 60 BPM from beat 4
    curve = PitchCurve({0: 60.0, 1: 60.5, 3: 61.0}, {2: None})  # frame 2 masked to unvoiced
    audio = tmp_path / "accompaniment.wav"
    audio.write_bytes(b"RIFF")

    data = libresvip.to_dict(
        notes,
        [Channel(channel=0, name="Main", volume=80), Channel(channel=2, name="Harmony")],
        tempo,
        meter,
        pitch_curve=curve,
        pitch_channel=0,
        audio_path=audio,
    )

    assert data["Version"] == "1.0"
    assert data["SongTempoList"] == [
        {"Position": 0, "BPM": 120.0},
        {"Position": 1920, "BPM": 60.0},  # beat 4 * 480
    ]
    assert data["TimeSignatureList"] == [
        {"BarIndex": 0, "Numerator": 4, "Denominator": 4},
        {"BarIndex": 1, "Numerator": 3, "Denominator": 4},
    ]

    main, harmony, instrumental = data["TrackList"]
    assert main["Type"] == "Singing" and main["Title"] == "Main" and main["Volume"] == 0.8
    assert [(n["StartPos"], n["Length"], n["Lyric"]) for n in main["NoteList"]] == [
        (0, 480, "ら"),
        (480, 240, "り"),
    ]
    assert main["EditedParams"]["Pitch"]["TotalPointsCount"] == len(main["EditedParams"]["Pitch"]["PointList"])
    points = main["EditedParams"]["Pitch"]["PointList"]
    # start sentinel, then frame 0 (0 s -> beat 0), frame 1 (0.01 s at 120 BPM -> 0.02 beat -> 10 ticks),
    # frame 2 unvoiced (-100) and frame 3; end sentinel
    assert points[0] == [-192000, -100] and points[-1] == [1073741823, -100]
    assert points[1][1] == 6000 and points[2] == [round(0.02 * 480), 6050] and points[3][1] == -100
    assert harmony["NoteList"][0]["KeyNumber"] == 64 and harmony["NoteList"][0]["Lyric"] == "歌"
    assert harmony["NoteList"][0]["StartPos"] == round(4.5 * 480)  # beat positions, not seconds
    assert harmony["EditedParams"]["Pitch"] == {"PointList": [], "TotalPointsCount": 0}

    assert instrumental["Type"] == "Instrumental"
    assert instrumental["AudioFilePath"] == str(audio.resolve())
    assert instrumental["Offset"] == 0


def test_pitch_points_follow_tempo_changes_on_the_audio_clock() -> None:
    # 120 BPM for 1 s (beats 0..2), then 60 BPM: beat 2 lands at second 1
    tempo = TempoMap((TempoPoint(0.0, 120.0), TempoPoint(2.0, 60.0)))
    curve = PitchCurve({0: 60.0, 99: 62.0})  # frame 99 = 0.99 s -> beat 1.98
    data = libresvip.to_dict([], [], tempo, MeterMap.single(), pitch_curve=curve, pitch_channel=3)
    # no notes at all, but the pitch-only singing track for channel 3 is still emitted
    (track,) = data["TrackList"]
    assert track["Type"] == "Singing"
    points = track["EditedParams"]["Pitch"]["PointList"]
    # last voiced frame 99 -> 1.98 beats * 480 = 950 ticks
    assert points[-2] == [round(1.98 * 480), 6200]
    assert points[-1] == [1073741823, -100]


def test_write_round_trips_as_utf8_json(tmp_path) -> None:
    path = tmp_path / "out.json"
    libresvip.write(path, [libresvip.LyricNote(60, 0.0, 1.0, 0, "星")], [], TempoMap.single(), MeterMap.single())
    raw = path.read_bytes()
    assert "星".encode() in raw  # not ascii-escaped
    loaded = json.loads(raw.decode("utf-8"))
    assert loaded["TrackList"][0]["NoteList"][0]["Lyric"] == "星"
