# SPDX-License-Identifier: AGPL-3.0-only
"""Export the score, pitch curve and accompaniment as LibreSVIP's OpenSVIP JSON model.

The schema follows `libresvip.model.base` (`Project`, `SingingTrack`, `InstrumentalTrack`), which
LibreSVIP's `json` plugin reads and writes (`Project.model_validate_json` / `model_dump`). Positions
are integer ticks at 480 ticks per quarter-note beat on the song's own beat axis, so notes and pitch
points convert through `TempoMap` and stay aligned across tempo changes. Pitch curve `y` is absolute
MIDI pitch in cents (`midi * 100`), with `-100` marking an unvoiced frame.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from namioto.meter_map import MeterMap
from namioto.pitch_curve import FPS, PitchCurve
from namioto.tempo_map import TempoMap
from namioto.utils import write_json

SUFFIX = ".json"
TICKS_IN_BEAT = 480  # libresvip.core.constants.TICKS_IN_BEAT
PITCH_UNVOICED = -100  # OpenSVIP pitch curve interrupt / unvoiced value
# libresvip.model.point.Point.start_point / end_point
PITCH_START_POINT = [-192000, PITCH_UNVOICED]
PITCH_END_POINT = [1073741823, PITCH_UNVOICED]
OTHER_PARAMS = ("Volume", "Breath", "Gender", "Strength")


class LyricNote(NamedTuple):
    """One note on the beat axis: `start` and `duration` are in quarter-note beats."""

    pitch: int
    start: float
    duration: float
    channel: int = 0
    lyric: str = ""


def _param_curve(points: list[list[int]]) -> dict:
    return {"PointList": points, "TotalPointsCount": len(points)}


def _pitch_points(curve: PitchCurve | None, tempo: TempoMap) -> list[list[int]]:
    """Frame-indexed F0 (10 ms, audio clock) as tick/cent points, with `-100` on unvoiced frames."""
    if curve is None or curve.end_frame <= 0:
        return []
    last_voiced = next((i for i in range(curve.end_frame - 1, -1, -1) if curve.at(i) is not None), None)
    if last_voiced is None:
        return []
    points = [list(PITCH_START_POINT)]
    for frame in range(last_voiced + 1):
        value = curve.at(frame)
        tick = round(tempo.beats_at(frame / FPS) * TICKS_IN_BEAT)
        y = round(value * 100) if value is not None else PITCH_UNVOICED
        points.append([tick, y])
    points.append(list(PITCH_END_POINT))
    return points


def to_dict(
    notes: Iterable[LyricNote],
    channels: Iterable,
    tempo: TempoMap,
    meter_map: MeterMap,
    *,
    pitch_curve: PitchCurve | None = None,
    pitch_channel: int | None = None,
    audio_path: str | Path | None = None,
) -> dict:
    """Build a `libresvip.model.base.Project` JSON dictionary with PascalCase aliases."""
    ordered_notes = sorted(notes, key=lambda note: (note.channel, note.start, note.pitch))
    by_channel = {channel.channel: channel for channel in channels}
    pitch_points = _pitch_points(pitch_curve, tempo)

    note_groups: dict[int, list[LyricNote]] = {}
    for note in ordered_notes:
        note_groups.setdefault(note.channel, []).append(note)

    track_channels = sorted(
        set(note_groups) | ({pitch_channel} if pitch_points and pitch_channel is not None else set())
    )
    if pitch_points and pitch_channel not in track_channels:
        pitch_channel = track_channels[0] if track_channels else None

    track_list = []
    for channel_number in track_channels:
        channel = by_channel.get(channel_number)
        name = (channel.name if channel is not None else "") or f"Channel {channel_number}"
        note_list = []
        for note in note_groups.get(channel_number, ()):
            start_pos = round(note.start * TICKS_IN_BEAT)
            end_pos = round((note.start + note.duration) * TICKS_IN_BEAT)
            note_list.append(
                {
                    "StartPos": start_pos,
                    "Length": max(1, end_pos - start_pos),
                    "KeyNumber": int(note.pitch),
                    "HeadTag": None,
                    "Lyric": note.lyric or "",
                    "Pronunciation": None,
                    "EditedPhones": None,
                    "EvenSyllableDuration": None,
                    "Vibrato": None,
                }
            )
        curves = {param: _param_curve([]) for param in OTHER_PARAMS}
        curves["Pitch"] = _param_curve(pitch_points if channel_number == pitch_channel else [])
        track_list.append(
            {
                "Title": name,
                "Mute": bool(channel.mute) if channel is not None else False,
                "Solo": bool(channel.solo) if channel is not None else False,
                "Volume": round(channel.volume / 100.0, 4) if channel is not None else 1.0,
                "Pan": 0.0,
                "Type": "Singing",
                "AISingerName": "",
                "ReverbPreset": "",
                "NoteList": note_list,
                "EditedParams": curves,
            }
        )

    if audio_path:
        audio = Path(audio_path).expanduser().resolve()
        track_list.append(
            {
                "Title": audio.stem,
                "Mute": False,
                "Solo": False,
                "Volume": 1.0,
                "Pan": 0.0,
                "Type": "Instrumental",
                "AudioFilePath": str(audio),
                "Offset": 0,
            }
        )

    first_bar_number = meter_map.bar_at(0.0)[0]
    return {
        "Version": "1.0",
        "SongTempoList": [
            {"Position": round(point.beat * TICKS_IN_BEAT), "BPM": float(point.bpm)} for point in tempo.points
        ],
        "TimeSignatureList": [
            {
                "BarIndex": meter_map.bar_at(point.beat)[0] - first_bar_number,
                "Numerator": point.numerator,
                "Denominator": point.denominator,
            }
            for point in meter_map.points
        ],
        "TrackList": track_list,
    }


def write(
    path: str | Path,
    notes: Iterable[LyricNote],
    channels: Iterable,
    tempo: TempoMap,
    meter_map: MeterMap,
    *,
    pitch_curve: PitchCurve | None = None,
    pitch_channel: int | None = None,
    audio_path: str | Path | None = None,
) -> Path:
    """Write the OpenSVIP JSON project to `path`."""
    return write_json(
        to_dict(
            notes,
            channels,
            tempo,
            meter_map,
            pitch_curve=pitch_curve,
            pitch_channel=pitch_channel,
            audio_path=audio_path,
        ),
        path,
    )
