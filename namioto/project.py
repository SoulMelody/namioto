# SPDX-License-Identifier: AGPL-3.0-only
"""The project file: the notes, the audio they were drawn over, and the values that go with them.

Plain UTF-8 JSON, so a project can be read, diffed and edited by hand. Derived spectra are cached
separately by audio content and analysis parameters; they are not part of the project file.

Qt-free on purpose. Notes are stored in seconds and rounded to a tenth of a millisecond: seconds are
what the editor anchors them to, so a different tempo moves the grid, not the notes.

`ProjectSettings` holds the values that describe a song - how it is analysed, drawn and played back -
and the table below is their single source of truth. They are the project's alone: the program's own
preferences are in `namioto.settings`, and the window's state in `namioto.state`. A field marked
`reuse` is the exception - its last value says more about the user than about the song - so the
window keeps every change the user makes to one in `namioto.state`, and the next document starts
from it.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from namioto import params
from namioto.analysis.choices import CHANNEL_MODES
from namioto.channels import CHANNEL_COUNT, Channel, valid_color
from namioto.harmony import Harmony, initial_key
from namioto.markers import Marker, MarkerList
from namioto.meter_map import MeterMap
from namioto.params import Field, Section
from namioto.pitch_curve import PitchCurve
from namioto.tempo_map import TempoMap
from namioto.utils import write_json

FORMAT = "namioto"
VERSION = 2
SUFFIX = ".nto"
NOTE_DECIMALS = 7  # 100 ns resolution: keeps a single tick exact even at PPQ 7680
DIVISIONS = ("beats", "seconds")

PROJECT_SECTIONS: tuple[Section, ...] = (
    Section(
        "analysis",
        "Analysis",
        (
            Field(
                "channels",
                "choice",
                "mono",
                "Channels",
                "Which channels the analysis reads",
                choices=CHANNEL_MODES,
                reuse=True,
            ),
            Field(
                "t_num",
                "float",
                40.0,
                "Frames/s",
                "Analysis frames per second: the time resolution of the spectrum",
                low=1,
                high=200,
                decimals=2,
                reuse=True,
            ),
            Field(
                "fft_points",
                "int",
                8192,
                "FFT points",
                "Window size of the analysis: the frequency resolution",
                low=256,
                high=32768,
                step=256,
                reuse=True,
            ),
            Field(
                "a4",
                "float",
                440.0,
                "A4 (Hz)",
                "Frequency of A4, followed by both the analysis bands and the played notes",
                low=400,
                high=480,
                step=0.5,
                decimals=1,
            ),
        ),
    ),
    Section(
        "spectrum",
        "Spectrum",
        (
            Field(
                "gain",
                "float",
                240.0,
                "Gain",
                "Energy it takes for the spectrum to reach full red",
                low=10,
                high=600,
                step=1,
                reuse=True,
            ),
            Field(
                "contrast",
                "float",
                1.0,
                "Contrast",
                "Exponent applied to the spectrum's energy",
                low=0.2,
                high=4.0,
                step=0.1,
                decimals=1,
                reuse=True,
            ),
        ),
    ),
    Section(
        "playback",
        "Playback",
        (
            Field(
                "audio_volume",
                "int",
                80,
                "Audio volume",
                "Starting volume of the analysed audio",
                low=0,
                high=100,
                suffix="%",
                reuse=True,
            ),
            Field(
                "midi_volume",
                "int",
                80,
                "MIDI volume",
                "Starting volume of the note playback",
                low=0,
                high=100,
                suffix="%",
                reuse=True,
            ),
            Field(
                "speed",
                "float",
                1.0,
                "Speed",
                "Playback speed in 5% steps, 0.10x to 2.00x; the pitch is left alone",
                low=0.1,
                high=2.0,
                step=0.05,
                decimals=2,
                suffix="x",
            ),
        ),
    ),
    Section(
        "editor",
        "Editor",
        (
            Field("snap", "float", 0.5, "Snap", "Snap grid for the pen tool", low=0.0625, high=4.0, reuse=True),
            Field(
                "division",
                "choice",
                "beats",
                "Division",
                "What the ruler's lower row and the drawn grid lines divide by",
                choices=DIVISIONS,
                reuse=True,
            ),
            Field(
                "grid_offset_ms",
                "int",
                0,
                "Grid offset (ms)",
                "Shifts the drawn grid lines by this many ms; - left, + right, playback untouched",
                low=-500,
                high=500,
            ),
            Field(
                "zoom_x",
                "float",
                48.0,
                "Zoom x",
                "Pixels per beat at startup",
                low=3,
                high=900,
                decimals=1,
                reuse=True,
            ),
            Field(
                "zoom_y",
                "float",
                16.0,
                "Zoom y",
                "Pixels per semitone row at startup",
                low=8,
                high=64,
                decimals=1,
                reuse=True,
            ),
        ),
    ),
    Section(
        "tempo",
        "Tempo",
        (
            Field(
                "bpm",
                "float",
                120.0,
                "Tempo",
                "Tempo of the beat grid at startup",
                low=20,
                high=300,
                step=0.1,
                decimals=1,
            ),
        ),
    ),
    Section(
        "view",
        "View",
        (
            Field("center_x", "float", 8.0, "View center x", "", low=0.0, high=10000.0, decimals=1),
            Field("center_y", "float", 48.0, "View center y", "", low=0.0, high=88.0, decimals=1),
        ),
    ),
)

ProjectSettings = params.build(PROJECT_SECTIONS)
FIELD_SPECS = ProjectSettings.__field_specs__


def default_settings(remembered: Mapping | None = None) -> ProjectSettings:
    """The values a document starts from when the file names none of its own.

    `remembered` is what the window kept of the last document; only the fields marked reusable take
    from it, and every other one keeps the table's default.
    """
    settings = ProjectSettings()
    if not isinstance(remembered, Mapping):
        return settings
    for section in PROJECT_SECTIONS:
        fields = tuple(item for item in section.fields if item.reuse)
        values = remembered.get(section.name)
        if not fields or not isinstance(values, Mapping):
            continue
        for name, value in params.coerce_values(fields, values).items():
            setattr(getattr(settings, section.name), name, value)
    return settings


def remember(remembered: dict[str, dict], section: str, name: str, value: Any) -> None:
    """Keep one reusable field the user changed themselves, checked, for the next document."""
    remembered.setdefault(section, {})[name] = params.coerce(FIELD_SPECS[(section, name)], value)


def remember_changes(remembered: dict[str, dict], before: ProjectSettings, after: ProjectSettings) -> bool:
    """Keep every reusable field that differs between two documents, and say whether one did.

    Only what the user changed carries over: a field left at the value an earlier document or a
    dialog filled in says nothing about how they want the next one.
    """
    changed = False
    for section in PROJECT_SECTIONS:
        for item in section.fields:
            if not item.reuse:
                continue
            value = params.get_value(after, section.name, item.name)
            if value != params.get_value(before, section.name, item.name):
                remember(remembered, section.name, item.name, value)
                changed = True
    return changed


def settings_from_dict(data: Any) -> ProjectSettings:
    """The project-scoped values a parsed file holds, with every one checked as it is read."""
    settings = ProjectSettings()
    if not isinstance(data, dict):
        return settings
    for section in PROJECT_SECTIONS:
        for name, value in params.coerce_values(section.fields, data.get(section.name)).items():
            setattr(getattr(settings, section.name), name, value)
    return settings


def to_settings_dict(settings: ProjectSettings) -> dict[str, dict]:
    """The project-scoped values by section, as the project file spreads them over its top level."""
    return {
        section.name: {item.name: getattr(getattr(settings, section.name), item.name) for item in section.fields}
        for section in PROJECT_SECTIONS
    }


class Note(NamedTuple):
    """A note as the file holds it: when it starts and how long it lasts in seconds, its pitch, the
    MIDI channel it plays on, the word sung on it, the stable id a saved mapping names it by
    (0 for an old file), the MIDI velocity (default 100, as files written before velocities had)
    and the note-off release velocity (0 by default)."""

    start: float
    duration: float
    pitch: int
    channel: int = 0
    id: int = 0
    lyric: str = ""
    velocity: int = 100
    release_velocity: int = 0
    track: int = -1  # source MTrk index this note came from, -1 for notes created in the editor
    seq: tuple = ()  # (note_on seq, note_off seq) within the source track's channel messages, or ()


class MidiEvent(NamedTuple):
    """One non-note channel message kept verbatim for round trips, timed in seconds from the origin.

    `type` is mido's type name: `pitchwheel` (value = pitch, -8192..8191), `control_change`
    (control = controller number, value = 0..127, so CC10 pan, CC11 expression and CC64 sustain all
    survive), `program_change` (value = program, for mid-track patch changes), `aftertouch` and
    `polytouch` (note = key, value = pressure). `track` is the source MTrk index or -1 when loose.
    """

    time: float
    type: str
    channel: int = 0
    value: int = 0
    control: int = 0
    note: int = 0
    track: int = -1
    seq: int = -1  # position among the source track's channel messages (shares the Note.seq counter)


class MidiMetaEvent(NamedTuple):
    """A track-scoped meta message Namioto does not model structurally (`text`, `key_signature`, …)."""

    time: float  # seconds from the origin (after any stripped lead-in)
    type: str
    text: str = ""
    key: str = ""


class MidiTrackInfo(NamedTuple):
    """A source MTrk chunk: its position in the file, its name, and the MIDI channels it plays on."""

    index: int
    name: str = ""
    channel: int = -1  # primary MIDI channel for the track, or -1 when it carries no channel data
    channels: tuple[int, ...] = ()
    events: tuple[MidiMetaEvent, ...] = ()  # unmodeled meta events in source order, on this track
    end_time: float = 0.0  # source end_of_track position in seconds, so trailing rest survives


@dataclass(frozen=True)
class Project:
    settings: ProjectSettings = field(default_factory=ProjectSettings)  # how the song is analysed, drawn and played
    audio: str = ""
    channels: tuple[Channel, ...] = ()
    notes: tuple[Note, ...] = ()
    next_id: int = 1
    # the beat grid's tempo over the song; `settings.tempo.bpm` mirrors its first point.
    # None means "build one from settings"; an explicit map (even TempoMap()) is always authoritative
    tempo_map: TempoMap | None = None
    # the bar lengths that tempo is counted in, and the bookmarks laid on it; both are song data,
    # so they sit beside the tempo rather than inside a settings section
    meter_map: MeterMap = field(default_factory=MeterMap.single)
    markers: tuple[Marker, ...] = ()
    # MIDI controller curves, source tracks and time division
    midi_events: tuple[MidiEvent, ...] = ()
    midi_tracks: tuple[MidiTrackInfo, ...] = ()
    ppq: int = 0  # source ticks per quarter note; 0 writes the default division
    harmony: Harmony = Harmony()
    pitch_curve: PitchCurve = field(default_factory=PitchCurve)

    def __post_init__(self) -> None:
        """Keep the one-tempo field and the map's first point saying the same thing.

        A caller that names only a tempo gets a single-point map from it, and one that hands over a
        map has the tempo field follow the map's first point: two ways of saying the same value
        cannot drift apart into a file that says one tempo and draws another.
        """
        tempo_map = self.tempo_map
        if tempo_map is None:
            tempo_map = TempoMap.single(self.settings.tempo.bpm)
            object.__setattr__(self, "tempo_map", tempo_map)
        self.settings.tempo.bpm = tempo_map.bpm


def looks_like_project(path: str | Path) -> bool:
    return Path(path).suffix.lower() == SUFFIX


def resolve_audio(project_path: str | Path, stored: str) -> Path | None:
    """Where a project's audio is: beside the project file first, then where it was saved from."""
    if not stored:
        return None
    path = Path(stored).expanduser()
    if path.is_absolute():
        return path
    if path.anchor:  # Windows "/dir/file": root-relative, belongs to the current drive, not the project's
        return path.resolve()
    return Path(project_path).parent / path


def store_audio(project_path: str | Path, audio: str | Path | None) -> str:
    """How a project should record its audio: relative to the project when that still finds it."""
    if not audio:
        return ""
    target = Path(audio).expanduser().resolve()
    try:
        return str(target.relative_to(Path(project_path).expanduser().resolve().parent))
    except ValueError:
        return str(target)  # another drive or an unrelated tree: the absolute path still works


def to_dict(project: Project) -> dict:
    settings = to_settings_dict(project.settings)
    tempo_map = project.tempo_map or TempoMap.single(project.settings.tempo.bpm)
    # the tempo section is a single value, so it names the first point; the map carries the rest
    settings["tempo"]["bpm"] = tempo_map.bpm
    return {
        "format": FORMAT,
        "version": VERSION,
        **settings,
        **({} if tempo_map.is_single else {"tempo_map": tempo_map.to_pairs()}),
        # song data, not settings: written whether or not the score uses more than one meter, so a
        # reader never has to guess which side of the default a missing key meant
        "meter_map": project.meter_map.to_dict(),
        "markers": [{"beat": marker.beat, "name": marker.name} for marker in project.markers],
        **(
            {"harmony": project.harmony.to_dict()}
            if project.harmony != Harmony() or initial_key(project.midi_tracks)
            else {}
        ),
        **({"pitch_curve": project.pitch_curve.to_dict()} if project.pitch_curve.end_frame else {}),
        "audio": project.audio,
        "channels": [_channel_dict(channel) for channel in project.channels],
        "notes": [
            {
                "start": round(note.start, NOTE_DECIMALS),
                "duration": round(note.duration, NOTE_DECIMALS),
                "pitch": note.pitch,
                "channel": note.channel,
                **({"id": note.id} if note.id else {}),
                **({"lyric": note.lyric} if note.lyric else {}),
                **({"velocity": note.velocity} if note.velocity != 100 else {}),
                **({"release_velocity": note.release_velocity} if note.release_velocity else {}),
                **({"track": note.track} if note.track >= 0 else {}),
                **({"seq": list(note.seq)} if note.seq and len(note.seq) == 2 else {}),
            }
            for note in project.notes
        ],
        "note_id": project.next_id,
        **(
            {
                "midi_events": [
                    {
                        "time": round(event.time, NOTE_DECIMALS),
                        "type": event.type,
                        "channel": event.channel,
                        "value": event.value,
                        **({"control": event.control} if event.control else {}),
                        **({"note": event.note} if event.note else {}),
                        **({"track": event.track} if event.track >= 0 else {}),
                        **({"seq": event.seq} if event.seq >= 0 else {}),
                    }
                    for event in project.midi_events
                ]
            }
            if project.midi_events
            else {}
        ),
        **(
            {
                "midi_tracks": [
                    {
                        "index": track.index,
                        **({"name": track.name} if track.name else {}),
                        "channel": track.channel,
                        "channels": list(track.channels),
                        **(
                            {
                                "events": [
                                    {
                                        "time": round(meta.time, NOTE_DECIMALS),
                                        "type": meta.type,
                                        **({"text": meta.text} if meta.text else {}),
                                        **({"key": meta.key} if meta.key else {}),
                                    }
                                    for meta in track.events
                                ]
                            }
                            if track.events
                            else {}
                        ),
                        **({"end_time": round(track.end_time, NOTE_DECIMALS)} if track.end_time else {}),
                    }
                    for track in project.midi_tracks
                ]
            }
            if project.midi_tracks
            else {}
        ),
        **({"ppq": project.ppq} if project.ppq else {}),
    }


def _channel_dict(channel: Channel) -> dict:
    return {
        "name": channel.name,
        "color": channel.color,
        "channel": channel.channel,
        "program": channel.program,
        "volume": channel.volume,
        "mute": channel.mute,
        "solo": channel.solo,
        "visible": channel.visible,
        "lock": channel.lock,
    }


def _audio(value: Any) -> str:
    return str(value).strip()[: params.TEXT_LIMIT] if isinstance(value, str) else ""


def _note(entry: Any) -> Note | None:
    if not isinstance(entry, dict):
        return None
    start, duration, pitch = entry.get("start"), entry.get("duration"), entry.get("pitch")
    numbers = (start, duration, pitch)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numbers):
        return None
    if not all(math.isfinite(value) for value in numbers) or duration <= 0:
        return None
    channel = entry.get("channel", 0)
    if isinstance(channel, bool) or not isinstance(channel, int):
        channel = 0
    identifier = entry.get("id", 0)
    if isinstance(identifier, bool) or not isinstance(identifier, int) or identifier < 0:
        identifier = 0
    lyric = entry.get("lyric", "")
    velocity = entry.get("velocity", 100)
    release_velocity = entry.get("release_velocity", 0)
    if isinstance(velocity, bool) or not isinstance(velocity, (int, float)):
        velocity = 100
    if isinstance(release_velocity, bool) or not isinstance(release_velocity, (int, float)):
        release_velocity = 0
    track = entry.get("track", -1)
    if isinstance(track, bool) or not isinstance(track, int) or track < 0:
        track = -1
    seq_raw = entry.get("seq")
    seq: tuple = ()
    if (
        isinstance(seq_raw, (list, tuple))
        and len(seq_raw) == 2
        and all(not isinstance(v, bool) and isinstance(v, int) and v >= 0 for v in seq_raw)
    ):
        seq = (int(seq_raw[0]), int(seq_raw[1]))
    # a channel past the sixteen is a broken note, not a broken file: it plays on the last channel
    return Note(
        max(0.0, float(start)),
        float(duration),
        min(max(int(round(pitch)), 0), 127),
        min(max(channel, 0), CHANNEL_COUNT - 1),
        identifier,
        lyric.strip()[: params.TEXT_LIMIT] if isinstance(lyric, str) else "",
        min(max(int(round(velocity)), 1), 127),
        min(max(int(round(release_velocity)), 0), 127),
        track,
        seq,
    )


_EVENT_TYPES = ("pitchwheel", "control_change", "program_change", "aftertouch", "polytouch")


def _midi_event(entry: Any) -> MidiEvent | None:
    if not isinstance(entry, dict) or entry.get("type") not in _EVENT_TYPES:
        return None
    time = entry.get("time", 0.0)
    value = entry.get("value", 0)
    control = entry.get("control", 0)
    note = entry.get("note", 0)
    channel = entry.get("channel", 0)
    track = entry.get("track", -1)
    seq = entry.get("seq", -1)
    for number in (time, value, control, note, channel, track, seq):
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            return None
    kind = entry["type"]
    value = min(max(int(value), -8192), 8191) if kind == "pitchwheel" else min(max(int(value), 0), 127)
    return MidiEvent(
        max(0.0, float(time)),
        kind,
        min(max(int(channel), 0), CHANNEL_COUNT - 1),
        value,
        min(max(int(control), 0), 127),
        min(max(int(note), 0), 127),
        max(-1, int(track)),
        max(-1, int(seq)),
    )


def _midi_events(value: Any) -> tuple[MidiEvent, ...]:
    if not isinstance(value, list):
        return ()
    # keep the stored order: same-tick controller sequences (RPN, bank-before-program) rely on it
    return tuple(event for entry in value if (event := _midi_event(entry)) is not None)


def _midi_meta_events(value: Any) -> tuple[MidiMetaEvent, ...]:
    if not isinstance(value, list):
        return ()
    found = []
    for entry in value:
        if not isinstance(entry, dict) or entry.get("type") not in _META_EVENT_TYPES:
            continue
        time = entry.get("time", 0.0)
        if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time):
            continue
        text, key = entry.get("text", ""), entry.get("key", "")
        found.append(
            MidiMetaEvent(
                max(0.0, float(time)),
                entry["type"],
                text[: params.TEXT_LIMIT] if isinstance(text, str) else "",
                key[:8] if isinstance(key, str) else "",
            )
        )
    return tuple(found)


_META_EVENT_TYPES = (
    "text",
    "copyright",
    "instrument_name",
    "cue_marker",
    "key_signature",
    "marker",
    "lyrics",
)


def _midi_tracks(value: Any) -> tuple[MidiTrackInfo, ...]:
    if not isinstance(value, list):
        return ()
    tracks = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        index = entry.get("index", len(tracks))
        channel = entry.get("channel", -1)
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        if isinstance(channel, bool) or not isinstance(channel, int):
            channel = -1
        channels = entry.get("channels")
        numbers = tuple(
            sorted(
                {
                    number
                    for number in (channels if isinstance(channels, list) else ())
                    if not isinstance(number, bool) and isinstance(number, int) and 0 <= number < CHANNEL_COUNT
                }
            )
        )
        name = entry.get("name")
        end_time = entry.get("end_time", 0.0)
        if isinstance(end_time, bool) or not isinstance(end_time, (int, float)) or end_time < 0:
            end_time = 0.0
        tracks.append(
            MidiTrackInfo(
                max(0, index),
                name.strip()[: params.TEXT_LIMIT] if isinstance(name, str) else "",
                channel if 0 <= channel < CHANNEL_COUNT else -1,
                numbers,
                _midi_meta_events(entry.get("events")),
                float(end_time),
            )
        )
    return tuple(sorted(tracks, key=lambda track: track.index))


def _channel(entry: Any) -> Channel:
    if not isinstance(entry, dict):
        return Channel()

    def whole(value, low: int, high: int, default: int) -> int:
        ok = not isinstance(value, bool) and isinstance(value, int) and low <= value <= high
        return value if ok else default

    booleans = (
        entry.get("mute", False),
        entry.get("solo", False),
        entry.get("visible", True),
        entry.get("lock", False),
    )
    name = entry.get("name")
    return Channel(
        name=name.strip()[: params.TEXT_LIMIT] if isinstance(name, str) else "",
        color=valid_color(entry.get("color")),
        channel=whole(entry.get("channel", 0), 0, CHANNEL_COUNT - 1, 0),
        program=whole(entry.get("program", 0), 0, 127, 0),
        volume=whole(entry.get("volume", 100), 0, 127, 100),
        mute=booleans[0] if isinstance(booleans[0], bool) else False,
        solo=booleans[1] if isinstance(booleans[1], bool) else False,
        visible=booleans[2] if isinstance(booleans[2], bool) else True,
        lock=booleans[3] if isinstance(booleans[3], bool) else False,
    )


def _channels(value: Any) -> tuple[Channel, ...]:
    if not isinstance(value, list):
        return ()
    unique: dict[int, Channel] = {}
    for entry in value:
        channel = _channel(entry)
        unique.setdefault(channel.channel, channel)
    return tuple(unique[number] for number in sorted(unique))


def _notes(value: Any) -> tuple[Note, ...]:
    if not isinstance(value, list):
        return ()
    notes: list[Note] = []
    dropped = 0
    for entry in value:
        note = _note(entry)
        if note is None:
            dropped += 1
        else:
            notes.append(note)
    if dropped:
        warnings.warn(f"{dropped} of the notes in the project could not be read and were left out", stacklevel=3)
    return tuple(notes)


def from_dict(data: Any) -> Project:
    """Read a project out of a parsed file, with every value checked the way the settings are."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} project")
    channels = _channels(data.get("channels")) or (Channel(),)
    notes = _notes(data.get("notes"))
    # a note on a channel the file never described gets a plain entry back, the way the roll fills one
    missing = sorted({note.channel for note in notes} - {channel.channel for channel in channels})
    if missing:
        filled = (*channels, *(Channel(channel=number) for number in missing))
        channels = tuple(sorted(filled, key=lambda channel: channel.channel))
    settings = settings_from_dict(data)
    pairs = data.get("tempo_map")
    if pairs:
        tempo_map = TempoMap.from_pairs(pairs)
    else:
        # old single-tempo files stored the exact float in tempo.bpm; `settings.tempo.bpm` was
        # already rounded to the settings field's one-decimal display step above
        raw_bpm = (data.get("tempo") or {}).get("bpm") if isinstance(data.get("tempo"), dict) else None
        spec = FIELD_SPECS[("tempo", "bpm")]
        if isinstance(raw_bpm, bool) or not isinstance(raw_bpm, (int, float)) or not math.isfinite(raw_bpm):
            raw_bpm = settings.tempo.bpm
        tempo_map = TempoMap.single(min(max(float(raw_bpm), spec.low), spec.high))
    settings.tempo.bpm = tempo_map.bpm
    tracks = _midi_tracks(data.get("midi_tracks"))
    return Project(
        settings=settings,
        audio=_audio(data.get("audio")),
        channels=channels,
        notes=notes,
        next_id=_next_id(data.get("note_id"), notes),
        tempo_map=tempo_map,
        meter_map=_meter_map(data.get("meter_map")),
        markers=_markers(data.get("markers")),
        harmony=Harmony.from_dict(data["harmony"]) if "harmony" in data else Harmony(key=initial_key(tracks)),
        pitch_curve=PitchCurve.from_dict(data.get("pitch_curve")),
        midi_events=_midi_events(data.get("midi_events")),
        midi_tracks=tracks,
        ppq=_ppq(data.get("ppq")),
    )


def _ppq(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if 1 <= value <= 32767 else 0


def _meter_map(value: Any) -> MeterMap:
    """The file's meter map, or one plain 4/4 when the file is older or the value is unusable.

    A meter that cannot be read is not a reason to lose the notes beside it: the project falls back
    the way every other field does, and the score opens in 4/4 rather than not at all.
    """
    if not isinstance(value, dict):
        return MeterMap.single()
    try:
        return MeterMap.from_dict(value)
    except (AttributeError, TypeError, ValueError):
        return MeterMap.single()


def _markers(value: Any) -> tuple[Marker, ...]:
    """The file's markers, in beat order; an unreadable list leaves the score without bookmarks."""
    if not isinstance(value, list):
        return ()
    # `MarkerList` is the mutable editor-side shape; a project is frozen, so it keeps the tuple
    return MarkerList.from_list(value).markers


def _next_id(value: Any, notes: tuple[Note, ...]) -> int:
    """The id a new note takes: the file's own next free id, else one past the largest it holds."""
    if not isinstance(value, bool) and isinstance(value, int) and value > 0:
        return max(value, max((note.id for note in notes), default=0) + 1)
    return max((note.id for note in notes), default=0) + 1


def load(path: str | Path) -> Project:
    """Read a project. Raises OSError or ValueError, both of which say what was wrong."""
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save(project: Project, path: str | Path) -> Path:
    """Write the project out whole: a half-written file would be read as a broken one."""
    return write_json(to_dict(project), Path(path))
