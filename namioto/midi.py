# SPDX-License-Identifier: AGPL-3.0-only
"""MIDI files: reading them into notes and channels, and writing those back out.

Qt-free on purpose, like project.py and settings.py. mido is a file codec here and nothing else: no
port is ever opened, so a machine with no sound card and a test read and write the same.

A note's MIDI channel is still what the editor groups by: every channel with notes becomes one
`Channel`, and one MTrk holding several channels is read as several. Alongside that, `MidiTrackInfo`
and `MidiEvent` keep the file's track chunks, names, original PPQ, markers and non-note controller
messages (pitch bend, CCs, patch switches, touch pressure) so an export can hand them back. Track
names also label the matching `Channel` when a track names its notes' channel.

Notes are stored in seconds, as everywhere else in the project, so the tempo map of a file is walked
on the way in, kept as the grid's map, and written back out as the same set of tempo changes. A
file with one tempo is a map with one point, so nothing about the single-tempo case changes.

`lyrics` meta events (0x05) carry syllables at their onsets and import onto the nearest matching
notes without touching note times. MIDI marks no text encoding, and Japanese files often use
Shift-JIS while Chinese ones use GBK: meta strings are loaded 1:1 through latin-1 to recover the raw
bytes, then a file-wide encoding is chosen with `charset_normalizer` candidates weighted by text
plausibility (never `latin1` blind decode, which never fails yet turns CJK into mojibake).

`settings.midi.wavetone` (on by default) drops the leading bar WaveTone's own export writes in front
of every note and adds it back on the way out; a file whose notes start before that bar did not come
from WaveTone and is read as it stands.
"""

from __future__ import annotations

import bisect
import codecs
import io
import os
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido
from charset_normalizer import from_bytes

from namioto import params, project
from namioto.channels import CHANNEL_COUNT, Channel
from namioto.harmony import initial_key
from namioto.markers import Marker, MarkerList
from namioto.meter_map import MeterMap, MeterPoint
from namioto.tempo_map import TempoMap, TempoPoint

SUFFIXES = (".mid", ".midi")
PPQ = 480  # the beat grid, the standard division every DAW reads
VELOCITY = 100  # the default velocity for a note that names none
DEFAULT_VOLUME = 100  # MIDI's own channel volume when the file says nothing
LEAD_IN_BEATS = 4  # WaveTone's export starts one bar late; see `read` and `write`
PRESETS = ("standard", "wavetone", "daw")


def looks_like_midi(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUFFIXES


@dataclass(frozen=True)
class Imported:
    """What a MIDI file holds, in the project's terms."""

    channels: tuple[Channel, ...]
    notes: tuple[project.Note, ...]
    bpm: float
    tempo_changes: int = 0  # tempo events past the first
    tempo_map: TempoMap = TempoMap()  # the file's whole tempo map, in the grid's beats
    dropped: int = 0  # note events that never made a note: no pair, or no length
    left_out: tuple[int, ...] = ()  # channels past the limit
    events: tuple[project.MidiEvent, ...] = ()  # controller curves, pitch bends, patch switches
    tracks: tuple[project.MidiTrackInfo, ...] = ()  # the source MTrk chunks and their names
    ppq: int = PPQ  # the file's own division
    meter_map: MeterMap = MeterMap.single()
    markers: tuple[Marker, ...] = ()


def read(path: str | Path, *, wavetone: bool = False, limit: int = CHANNEL_COUNT) -> Imported:
    """Read a MIDI file into channels, notes, controller events, track info and meter/markers.

    Raises OSError, EOFError or ValueError for a file that is not MIDI, or is cut short.
    """
    return _read(_load(path), wavetone=wavetone, limit=limit)


def read_bytes(data: bytes, *, wavetone: bool = False, limit: int = CHANNEL_COUNT) -> Imported:
    """Read the same MIDI format from an in-memory export."""
    return _read(mido.MidiFile(file=io.BytesIO(data), charset="latin1"), wavetone=wavetone, limit=limit)


_TEXT_META_TYPES = ("text", "copyright", "instrument_name", "cue_marker")
_META_TYPES = (*_TEXT_META_TYPES, "key_signature")


def _meta_raw_text(message: Any) -> str:
    """mido uses `name` for instrument_name (and track_name) and `text` for the other text metas."""
    return message.name if message.type in ("instrument_name", "track_name") else message.text


def _pair_track_notes(events: list, track_index: int, lead_in: int) -> tuple:
    """Pair note ons and offs within one MTrk; return (pairs, unclosed ons, orphan offs, dropped).

    `events` rows are `(tick, channel, pitch, velocity, release, channel_seq)`. Keeping tracks
    apart stops two tracks sharing a channel and pitch from swapping note-offs; leftovers go to
    the cross-track fallback with their own pitch and source track intact.
    """
    ordered = sorted(events, key=lambda event: (event[0], event[3]))
    pending: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    paired: list[tuple] = []
    orphan_offs: list[tuple] = []
    dropped = 0
    for tick, channel, pitch, velocity, release, seq_no in ordered:
        key = (channel, pitch)
        if velocity > 0:
            pending.setdefault(key, []).append((tick, velocity, seq_no))
            continue
        queue = pending.get(key)
        if not queue:
            orphan_offs.append((tick, channel, pitch, release))
            continue
        start_tick, on_velocity, on_seq = queue.pop(0)
        start, end = max(0, start_tick - lead_in), max(0, tick - lead_in)
        if end <= start:
            dropped += 1
            continue
        paired.append((channel, start, end, pitch, on_velocity, release, track_index, (on_seq, seq_no)))
    unclosed = [
        (on_tick, channel, pitch, on_velocity, track_index)
        for (channel, pitch), queue in pending.items()
        for on_tick, on_velocity, _on_seq in queue
    ]
    return paired, unclosed, orphan_offs, dropped


def _read(mid: mido.MidiFile, *, wavetone: bool, limit: int) -> Imported:
    ppq = max(1, int(mid.ticks_per_beat))
    raw_tempos = _tempo_map(mid)
    lead_in = LEAD_IN_BEATS * ppq if wavetone else 0

    track_note_events: list[list] = []
    track_end_ticks: list[int] = []
    raw_lyrics: list[tuple[int, int, int, bytes]] = []  # (track_index, meta_pos, tick, raw)
    programs: dict[int, dict[int, int]] = {}
    volumes: dict[int, dict[int, int]] = {}
    raw_controls: list[tuple[int, int, int, Any]] = []  # (track_index, channel_seq, tick, message)
    raw_meta: list[tuple[int, int, int, Any]] = []  # (track_index, meta_pos, tick, meta message)
    signatures: dict[int, tuple[int, int]] = {}
    raw_markers: list[tuple[int, int, int, bytes]] = []  # (track_index, meta_pos, tick, raw)
    raw_names: list[bytes] = []
    per_track: list[tuple[int, set[int], list[int]]] = []

    for track_index, track in enumerate(mid.tracks):
        tick = 0
        meta_pos = 0
        channel_seq = 0
        name_index = -1
        used_channels: set[int] = set()
        note_channels: list[int] = []
        note_events: list = []
        for message in track:
            tick += message.time
            if message.type == "end_of_track":
                continue
            pos = meta_pos
            meta_pos += 1
            if message.type in ("note_on", "note_off"):
                velocity = message.velocity if message.type == "note_on" else 0
                release = message.velocity if message.type == "note_off" else 0
                note_events.append((tick, message.channel, message.note, velocity, release, channel_seq))
                channel_seq += 1
                used_channels.add(message.channel)
                if velocity > 0 and message.channel not in note_channels:
                    note_channels.append(message.channel)
            elif message.type == "program_change":
                programs.setdefault(message.channel, {})[tick] = message.program
                used_channels.add(message.channel)
                raw_controls.append((track_index, channel_seq, tick, message))
                channel_seq += 1
            elif message.type == "control_change":
                if message.control == 7:
                    volumes.setdefault(message.channel, {})[tick] = message.value
                used_channels.add(message.channel)
                raw_controls.append((track_index, channel_seq, tick, message))
                channel_seq += 1
            elif message.type in ("pitchwheel", "aftertouch", "polytouch"):
                used_channels.add(message.channel)
                raw_controls.append((track_index, channel_seq, tick, message))
                channel_seq += 1
            elif message.type == "lyrics":
                raw_lyrics.append((track_index, pos, tick, message.text.encode("latin1")))
            elif message.type == "track_name":
                if name_index < 0:
                    name_index = len(raw_names)
                    raw_names.append(message.name.encode("latin1"))
            elif message.type == "time_signature":
                signatures[tick] = (message.numerator, message.denominator)
            elif message.type == "marker":
                raw_markers.append((track_index, pos, tick, message.text.encode("latin1")))
            elif message.type in _META_TYPES:
                raw_meta.append((track_index, pos, tick, message))
        track_note_events.append(note_events)
        track_end_ticks.append(tick)
        per_track.append((name_index, used_channels, note_channels))

    first_on = min((ev[0] for lst in track_note_events for ev in lst if ev[3] > 0), default=0)
    if lead_in and first_on < lead_in:
        lead_in = 0  # a file whose notes start before that bar is not one WaveTone wrote

    # every position below is expressed in lead-in-free ticks against this shifted tempo table
    tempos: list[tuple[int, int]] = []
    for tick, micros in raw_tempos:
        adj = tick - lead_in
        if adj >= 0:
            if tempos and tempos[-1][0] == adj:
                tempos[-1] = (adj, micros)
            else:
                tempos.append((adj, micros))
    if not tempos or tempos[0][0] != 0:
        earlier = [m for t, m in raw_tempos if t <= lead_in]
        tempo0 = earlier[-1] if earlier else (tempos[0][1] if tempos else 500000)
        tempos.insert(0, (0, tempo0))
    tempos = _collapse_tempo_points(tempos)

    played: list[tuple] = []
    loose_ons: list[tuple] = []  # (on_tick, channel, pitch, on_velocity, track_index)
    loose_offs: list[tuple] = []  # (off_tick, channel, pitch, release)
    dropped = 0
    for track_index, note_events in enumerate(track_note_events):
        paired, unclosed, orphans, lost = _pair_track_notes(note_events, track_index, lead_in)
        played.extend(paired)
        dropped += lost
        loose_ons.extend(unclosed)
        loose_offs.extend(orphans)
    # cross-track fallback: pair only what never closed in its own track, keeping its pitch and track
    loose_ons.sort(key=lambda item: item[0])
    for on_tick, channel, pitch, velocity, on_track in loose_ons:
        match = next(
            (i for i, off in enumerate(loose_offs) if off[1] == channel and off[2] == pitch and off[0] > on_tick),
            None,
        )
        if match is None:
            dropped += 1
            continue
        off_tick, _ch, _p, release = loose_offs.pop(match)
        start, end = max(0, on_tick - lead_in), max(0, off_tick - lead_in)
        if end <= start:
            dropped += 1
        else:
            played.append((channel, start, end, pitch, velocity, release, on_track, ()))
    dropped += len(loose_offs)
    played.sort(key=lambda note: (note[1], note[3], note[0], note[6]))  # start, pitch, channel, track

    present = sorted({note[0] for note in played})
    kept, left_out = present[:limit], tuple(present[limit:])

    # decode every text payload with one shared file encoding: names, meta texts and markers
    meta_text_blobs = [_meta_raw_text(msg).encode("latin1") for *_p, msg in raw_meta if msg.type in _TEXT_META_TYPES]
    marker_blobs = [raw for *_p, raw in raw_markers]
    lyric_blobs = [raw for *_p, raw in raw_lyrics]
    all_blobs = list(raw_names) + meta_text_blobs + marker_blobs + lyric_blobs
    decoded = _decode_lyrics(all_blobs) if all_blobs else []
    names = decoded[: len(raw_names)]
    meta_texts = iter(decoded[len(raw_names) : len(raw_names) + len(meta_text_blobs)])
    m_start = len(raw_names) + len(meta_text_blobs)
    marker_texts = decoded[m_start : m_start + len(marker_blobs)]
    lyric_texts = decoded[-len(lyric_blobs) :] if lyric_blobs else []

    # lyrics attach only to notes of their own track; unmatched ones (and lyrics on note-less
    # tracks) stay as timed meta events on their track so none is ever dropped or moved tracks
    timed_by_track: dict[int, list[tuple[int, int, str]]] = {}  # track -> (meta_pos, tick_adj, text)
    for (track_index, mpos, tick, _raw), text in zip(raw_lyrics, lyric_texts, strict=True):
        if text:
            timed_by_track.setdefault(track_index, []).append((mpos, max(0, tick - lead_in), text))
    lyric_events_by_track: dict[int, list[tuple[int, project.MidiMetaEvent]]] = {}
    kept_played = [note for note in played if note[0] in kept]
    notes_list: list[project.Note] = [
        project.Note(
            _seconds(tempos, start, ppq),
            _seconds(tempos, end, ppq) - _seconds(tempos, start, ppq),
            pitch,
            channel,
            velocity=on_velocity,
            release_velocity=release,
            track=source_track,
            seq=note_seq,
        )
        for channel, start, end, pitch, on_velocity, release, source_track, note_seq in kept_played
    ]
    for track_index, timed_items in timed_by_track.items():
        timed_items.sort(key=lambda item: item[1])
        indices = [i for i, note in enumerate(kept_played) if note[6] == track_index]
        timed_plain = [(tick, text) for _pos, tick, text in timed_items]
        matched_notes, used_lyrics = _lyric_matches(
            [notes_list[i] for i in indices], [kept_played[i][1] for i in indices], timed_plain
        )
        for local_i, global_i in enumerate(indices):
            if local_i in matched_notes:
                notes_list[global_i] = notes_list[global_i]._replace(lyric=matched_notes[local_i])
        for li, (mpos, tick_adj, text) in enumerate(timed_items):
            if li not in used_lyrics:
                seconds = _seconds(tempos, tick_adj, ppq)
                lyric_entry = project.MidiMetaEvent(seconds, "lyrics", text=text)
                lyric_events_by_track.setdefault(track_index, []).append((mpos, lyric_entry))

    ordered_meta_events: list[tuple[int, int, project.MidiMetaEvent]] = []
    for track_index, mpos, tick, msg in raw_meta:
        seconds = _seconds(tempos, max(0, tick - lead_in), ppq)
        if msg.type in _TEXT_META_TYPES:
            entry = project.MidiMetaEvent(seconds, msg.type, text=next(meta_texts))
        else:
            entry = project.MidiMetaEvent(seconds, msg.type, key=msg.key)
        ordered_meta_events.append((track_index, mpos, entry))
    for (track_index, mpos, tick, _raw), text in zip(raw_markers, marker_texts, strict=True):
        seconds = _seconds(tempos, max(0, tick - lead_in), ppq)
        ordered_meta_events.append((track_index, mpos, project.MidiMetaEvent(seconds, "marker", text=text)))
    for track_index, items in lyric_events_by_track.items():
        for mpos, entry in items:
            ordered_meta_events.append((track_index, mpos, entry))
    by_track_meta: dict[int, list[tuple[int, project.MidiMetaEvent]]] = {}
    for track_index, mpos, entry in ordered_meta_events:
        by_track_meta.setdefault(track_index, []).append((mpos, entry))

    track_infos = tuple(
        project.MidiTrackInfo(
            index,
            names[name_index] if name_index >= 0 else "",
            note_channels[0] if note_channels else (min(used_channels) if used_channels else -1),
            tuple(sorted(used_channels)),
            tuple(entry for _pos, entry in sorted(by_track_meta.get(index, ()), key=lambda item: item[0])),
            _seconds(tempos, max(0, track_end_ticks[index] - lead_in), ppq),
        )
        for index, (name_index, used_channels, note_channels) in enumerate(per_track)
    )

    channel_names: dict[int, str] = {}
    ordered_tracks = sorted(range(len(per_track)), key=lambda i: not per_track[i][2])
    for index in ordered_tracks:
        name = track_infos[index].name
        if not name:
            continue
        for channel in per_track[index][2] or sorted(per_track[index][1]):
            channel_names.setdefault(channel, name)

    channels: list[Channel] = []
    for channel in kept:
        first = min(note[1] for note in played if note[0] == channel)
        channels.append(
            Channel(
                name=channel_names.get(channel, ""),
                channel=channel,
                program=_before(programs.get(channel, {}), first, 0),
                volume=_before(volumes.get(channel, {}), first, DEFAULT_VOLUME),
            )
        )
    notes = tuple(notes_list)

    # keep every channel event in exact source order (bank/RPN sequences rely on order), including
    # controller-only channels that have no notes on the roll
    ordered_controls = sorted(raw_controls, key=lambda item: (item[0], item[1]))
    left_out_set = set(left_out)
    midi_events = tuple(
        event
        for _track_index, seq_no, tick, message in ordered_controls
        if message.channel not in left_out_set
        for event in [_control_event(message, _seconds(tempos, max(0, tick - lead_in), ppq), _track_index, seq_no)]
        if event is not None
    )
    meter_points = [
        MeterPoint(max(0.0, (tick - lead_in) / ppq), numerator, denominator, 1)
        for tick, (numerator, denominator) in sorted(signatures.items())
        if denominator > 0 and denominator & (denominator - 1) == 0 and numerator > 0
    ]
    if meter_points and meter_points[0].beat != 0.0:
        meter_points.insert(0, MeterPoint(0.0, 4, 4, 1))  # MIDI's opening default before a late meter
    markers: tuple[Marker, ...] = MarkerList(
        Marker(max(0.0, (tick - lead_in) / ppq), text)
        for (_ti, _pos, tick, _raw), text in zip(raw_markers, marker_texts, strict=True)
        if text
    ).markers

    return Imported(
        channels=tuple(channels),
        notes=notes,
        bpm=_bpm(tempos),
        tempo_changes=len(tempos) - 1,
        tempo_map=TempoMap(tuple(TempoPoint(tick / ppq, mido.tempo2bpm(micros)) for tick, micros in tempos)),
        dropped=dropped,
        left_out=left_out,
        events=midi_events,
        tracks=track_infos,
        ppq=ppq,
        meter_map=MeterMap(tuple(meter_points)) if meter_points else MeterMap.single(),
        markers=markers,
    )


def _collapse_tempo_points(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep a tempo table strictly ascending in tick (equal ticks already merged by caller)."""
    clean: list[tuple[int, int]] = []
    for tick, micros in sorted(points):
        if clean and clean[-1][0] == tick:
            clean[-1] = (tick, micros)
        else:
            clean.append((tick, micros))
    return clean


def _control_event(message: Any, seconds: float, track_index: int, seq: int = -1) -> project.MidiEvent | None:
    if message.type == "pitchwheel":
        return project.MidiEvent(
            seconds, "pitchwheel", message.channel, value=message.pitch, track=track_index, seq=seq
        )
    if message.type == "control_change":
        return project.MidiEvent(
            seconds,
            "control_change",
            message.channel,
            value=message.value,
            control=message.control,
            track=track_index,
            seq=seq,
        )
    if message.type == "program_change":
        return project.MidiEvent(
            seconds, "program_change", message.channel, value=message.program, track=track_index, seq=seq
        )
    if message.type == "aftertouch":
        return project.MidiEvent(
            seconds, "aftertouch", message.channel, value=message.value, track=track_index, seq=seq
        )
    if message.type == "polytouch":
        return project.MidiEvent(
            seconds, "polytouch", message.channel, value=message.value, note=message.note, track=track_index, seq=seq
        )
    return None


def write(
    path: str | Path,
    channels,
    notes,
    tempo: TempoMap | float,
    *,
    wavetone: bool | None = None,
    meter_map: MeterMap | None = None,
    preset: str | None = None,
    events=(),
    tracks=(),
    markers=(),
    project_key: str | None = None,
    ppq: int | None = None,
) -> Path:
    """Write channels and notes, both in seconds, out as a MIDI file, on the project's own tempo.

    `preset` selects `standard`, `wavetone` or `daw`; an explicit `wavetone` bool still overrides the
    lead-in choice for callers that pass `wavetone=` directly. Notes write their own velocity and
    release velocity, controller `events` (seconds from the origin) are written alongside them, and
    non-empty `tracks` metadata (outside the WaveTone preset) rebuilds the original MTrk layout with
    track names and per-track events. `ppq` defaults to the module's `PPQ` when none is given. See
    `_build` for the full contract.
    """
    return _save(
        path,
        _build(
            channels,
            notes,
            tempo,
            wavetone=wavetone,
            meter_map=meter_map,
            preset=preset,
            events=events,
            tracks=tracks,
            markers=markers,
            project_key=project_key,
            ppq=ppq,
        ),
    )


def to_bytes(
    channels,
    notes,
    tempo: TempoMap | float,
    *,
    wavetone: bool | None = None,
    meter_map: MeterMap | None = None,
    preset: str | None = None,
    events=(),
    tracks=(),
    markers=(),
    project_key: str | None = None,
    ppq: int | None = None,
) -> bytes:
    """Export MIDI without requiring an intermediate file; keyword arguments match `write`."""
    stream = io.BytesIO()
    _build(
        channels,
        notes,
        tempo,
        wavetone=wavetone,
        meter_map=meter_map,
        preset=preset,
        events=events,
        tracks=tracks,
        markers=markers,
        project_key=project_key,
        ppq=ppq,
    ).save(file=stream)
    return stream.getvalue()


def _time_signatures(meter_map: MeterMap | None, ppq: int) -> list[tuple[int, mido.MetaMessage]]:
    """One `time_signature` per meter point, at the tick its beat names.

    The point's own numerator and denominator are written directly, so meters like 2/4, 6/8 or
    7/8 keep both their count and their note value.
    """
    meter = meter_map if meter_map is not None else MeterMap.single()
    return [
        (
            round(point.beat * ppq),
            mido.MetaMessage("time_signature", numerator=point.numerator, denominator=point.denominator),
        )
        for point in meter.points
    ]


def _build(
    channels,
    notes,
    tempo: TempoMap | float,
    *,
    wavetone: bool | None = None,
    meter_map: MeterMap | None = None,
    preset: str | None = None,
    events=(),
    tracks=(),
    markers=(),
    project_key: str | None = None,
    ppq: int | None = None,
) -> mido.MidiFile:
    """Assemble the SMF. Stream entries sort by `(tick, group, seq)` and never re-sort peers by control.

    Groups at one tick: 0 = conductor meta, 1 = track name / track meta, 2 = channel events (in source
    order, plus any synthesized default setup), 3 = lyrics, 4 = notes (offs before ons). Putting
    channel events before notes keeps CC0 -> CC32 -> program -> note_on and RPN 101 -> 100 -> 6 intact.

    - `standard`: no lead-in, one MTrk per MIDI channel (channels sharing a source track are merged).
    - `wavetone`: one MTrk per channel plus the four-beat lead-in on every timed event, tempos and
      signatures included, so reading back with `wavetone=True` restores the exact map.
    - `daw`: no lead-in, rebuilds the source MTrk chunks by `note.track` / `event.track` (untracked new
      notes fall back to their channel's primary track), keeping meta events, trailing rest and PPQ.
    """
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"unknown MIDI export preset {preset!r}; choose from {PRESETS}")
    chosen = preset or ("wavetone" if wavetone else "standard")
    use_wavetone = wavetone if wavetone is not None else chosen == "wavetone"
    division = max(1, int(ppq)) if ppq else PPQ
    tempo_map = tempo if isinstance(tempo, TempoMap) else TempoMap.single(float(tempo))
    lead_in = LEAD_IN_BEATS * division if use_wavetone else 0

    mid = mido.MidiFile(type=1, ticks_per_beat=division, charset="utf-8")
    changes = [(round(point.beat * division) + lead_in, mido.bpm2tempo(point.bpm)) for point in tempo_map.points]
    signatures = [(tick + lead_in, message) for tick, message in _time_signatures(meter_map, division)]
    markers_text = [(round(float(marker.beat) * division) + lead_in, marker.name) for marker in markers]
    note_list = list(notes)
    event_list = list(events)
    channel_entries: list[Channel] = list(channels)
    track_list = sorted(tracks, key=lambda item: item.index)
    channel_by_number = {entry.channel: entry for entry in channel_entries}

    # A project key edit affects only the opening signature. In DAW mode original
    # signatures keep their source tracks and order unless the opening key changed.
    original_key = initial_key(track_list)
    changed_key = project_key is not None and project_key != original_key
    key_events = [
        (_tick(event.time, tempo_map, division) + lead_in, event.key)
        for track in track_list
        for event in track.events
        if event.type == "key_signature" and chosen != "daw" and not (changed_key and event.time == 0)
    ]
    if changed_key and project_key:
        key_events.append((lead_in, project_key))

    # MarkerList dedupes per beat for the editor; source markers carried in track meta events win
    # first and only markers the track list does not already emit are added by the conductor block.
    remaining_markers = Counter(markers_text)
    if track_list and chosen == "daw":  # only DAW emits track-level marker meta events directly
        for info in track_list:
            for meta in getattr(info, "events", ()):
                if meta.type == "marker":
                    remaining_markers[(_tick(meta.time, tempo_map, division) + lead_in, meta.text)] -= 1

    # stream rows are (tick, category, position, tie, message):
    # category 0 = conductor / track meta; category 1 = source-ordered channel messages sharing the
    # per-track `seq` counter (so Note Off -> CC64 stays Note Off -> CC64); category 2 = new items by
    # default priority (CC/program -> note off -> note on).
    def conductor_items() -> list[tuple[int, int, int, int, Any]]:
        items: list[tuple[int, int, int, int, Any]] = []
        for tick, value in changes:
            items.append((tick, 0, len(items), 0, mido.MetaMessage("set_tempo", tempo=value)))
        for tick, message in signatures:
            items.append((tick, 0, len(items), 0, message))
        for tick, key in key_events:
            items.append((tick, 0, len(items), 0, mido.MetaMessage("key_signature", key=key)))
        for tick, name in markers_text:
            if remaining_markers[(tick, name)] > 0:
                remaining_markers[(tick, name)] -= 1
                items.append((tick, 0, len(items), 0, mido.MetaMessage("marker", text=name)))
        return items

    def note_tick_pair(note) -> tuple[int, int]:
        start = _tick(note.start, tempo_map, division) + lead_in
        end = max(start + 1, _tick(note.start + note.duration, tempo_map, division) + lead_in)
        return start, end

    def append_notes(items: list, notes_for_track: list, source_order: bool) -> None:
        placed: list[tuple] = []
        for note in notes_for_track:
            start, end = note_tick_pair(note)
            velocity = min(127, max(1, int(getattr(note, "velocity", VELOCITY))))
            release = min(127, max(0, int(getattr(note, "release_velocity", 0))))
            seq = getattr(note, "seq", ()) if source_order else ()
            on_pos = (1, seq[0]) if seq and len(seq) == 2 else (2, 2)
            off_pos = (1, seq[1]) if seq and len(seq) == 2 else (2, 1)
            placed.append((start, on_pos[0], on_pos[1], 0, note.pitch, note.channel, velocity, release, True))
            placed.append((end, off_pos[0], off_pos[1], 1, note.pitch, note.channel, 0, release, False))
        # stable source order when positions tie; otherwise off before on
        placed.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4], item[8]))
        for tie, (_tick_v, cat, pos, _off_first, pitch, channel, velocity, release, is_on) in enumerate(placed):
            message = (
                mido.Message("note_on", channel=channel, note=pitch, velocity=velocity)
                if is_on
                else mido.Message("note_off", channel=channel, note=pitch, velocity=release)
            )
            items.append((_tick_v, cat, pos, tie, message))

    def append_lyrics(items: list, notes_for_track: list) -> None:
        for seq, note in enumerate(notes_for_track):
            if note.lyric:
                tick = _tick(note.start, tempo_map, division) + lead_in
                items.append((tick, 3, seq, seq, mido.MetaMessage("lyrics", text=note.lyric)))

    def append_events(
        items: list, events_for_track: list, channels_in_scope: set[int], per_channel_defaults: bool, source_order: bool
    ) -> None:
        prog_channels = {e.channel for e in events_for_track if e.type == "program_change"}
        vol_channels = {
            e.channel for e in events_for_track if e.type == "control_change" and e.control == 7 and e.time <= 1e-6
        }
        if per_channel_defaults:
            for number in sorted(channels_in_scope):
                entry = channel_by_number.get(number)
                if entry is None:
                    continue
                if number not in vol_channels:
                    cc7 = mido.Message("control_change", channel=number, control=7, value=entry.volume)
                    items.append((0, 2, 0, -2, cc7))
                if number not in prog_channels:
                    items.append((0, 2, 0, -1, mido.Message("program_change", channel=number, program=entry.program)))
        # A newly drawn point needs to reach the synth before a simultaneous imported
        # attack. Use the first such attack's position without renumbering source messages.
        attacks = {}
        if source_order and any(getattr(e, "seq", -1) < 0 for e in events_for_track):
            for tick, category, position, _tie, message in items:
                if category == 1 and message.type == "note_on":
                    attacks.setdefault((tick, message.channel), position)
        for fallback_seq, event in enumerate(events_for_track):
            tick = _tick(event.time, tempo_map, division) + lead_in
            seq = getattr(event, "seq", -1)
            if source_order and seq >= 0:
                items.append((tick, 1, seq, fallback_seq, _midi_message(event)))
            elif (tick, event.channel) in attacks:
                tie = fallback_seq - len(events_for_track)  # before the note, whose tie is non-negative
                items.append((tick, 1, attacks[tick, event.channel], tie, _midi_message(event)))
            else:
                items.append((tick, 2, 0, fallback_seq, _midi_message(event)))

    def append_track_meta(items: list, info, position: int) -> None:
        pos = len(items)
        if info.name:
            items.append((0, 0, pos, 0, mido.MetaMessage("track_name", name=info.name)))
            pos += 1
        for meta in getattr(info, "events", ()):
            tick = _tick(meta.time, tempo_map, division) + lead_in
            if meta.type == "key_signature":
                if changed_key and meta.time == 0:
                    continue
                msg = mido.MetaMessage("key_signature", key=meta.key)
            elif meta.type == "instrument_name":
                msg = mido.MetaMessage("instrument_name", name=meta.text)
            else:
                msg = mido.MetaMessage(meta.type, text=meta.text)
            items.append((tick, 0, pos, 0, msg))
            pos += 1

    def assemble(stream: list[tuple[int, int, int, int, Any]], end_tick: int = 0) -> mido.MidiTrack:
        stream.sort(key=lambda item: item[:4])
        written = mido.MidiTrack()
        previous = 0
        for tick, _cat, _pos, _tie, message in stream:
            tick = max(previous, tick)
            message.time = tick - previous
            written.append(message)
            previous = tick
        end = max(previous, end_tick)
        written.append(mido.MetaMessage("end_of_track", time=end - previous))
        return written

    if track_list and chosen == "daw":
        track_ids = {info.index for info in track_list}
        channel_target: dict[int, int] = {}
        for number in {entry.channel for entry in channel_entries} | {n.channel for n in note_list}:
            primary = next((info.index for info in track_list if info.channel == number), None)
            fallback = next((info.index for info in track_list if number in info.channels), None)
            if primary is not None or fallback is not None:
                channel_target[number] = primary if primary is not None else fallback

        notes_by_track: dict[int, list] = {info.index: [] for info in track_list}
        loose_notes: list = []
        for note in note_list:
            origin = getattr(note, "track", -1)
            target = origin if origin in track_ids else channel_target.get(note.channel)
            if target is None:
                loose_notes.append(note)
            else:
                notes_by_track[target].append(note)

        events_by_track: dict[int, list] = {info.index: [] for info in track_list}
        loose_events: list = []
        for event in event_list:
            origin = getattr(event, "track", -1)
            target = origin if origin in track_ids else channel_target.get(event.channel)
            if target is None:
                loose_events.append(event)
            else:
                events_by_track[target].append(event)

        for position, info in enumerate(track_list):
            items: list[tuple[int, int, int, int, Any]] = conductor_items() if position == 0 else []
            append_track_meta(items, info, position)
            track_notes = notes_by_track[info.index]
            track_events = events_by_track[info.index]
            # source tracks carry their own setup events; only genuinely new extra channels get defaults
            append_notes(items, track_notes, source_order=True)
            append_events(items, track_events, set(), per_channel_defaults=False, source_order=True)
            append_lyrics(items, track_notes)
            end_tick = _tick(info.end_time, tempo_map, division) + lead_in if info.end_time else 0
            mid.tracks.append(assemble(items, end_tick))

        extra_channels = sorted(
            {note.channel for note in loose_notes}
            | {e.channel for e in loose_events}
            | {e.channel for e in channel_entries if e.channel not in channel_target}
        )
        for number in extra_channels:
            items: list[tuple[int, int, int, int, Any]] = []
            t_notes = [note for note in loose_notes if note.channel == number]
            t_events = [e for e in loose_events if e.channel == number]
            entry = channel_by_number.get(number, Channel(channel=number))
            if entry.name:
                items.append((0, 0, 0, 0, mido.MetaMessage("track_name", name=entry.name)))
            append_notes(items, t_notes, source_order=True)
            append_events(items, t_events, {number}, per_channel_defaults=True, source_order=True)
            append_lyrics(items, t_notes)
            mid.tracks.append(assemble(items))
        return mid

    # standard and wavetone: one MTrk per channel. Defaults only when there is no source track
    # metadata (pure hand-built score export), otherwise setup lives in `events` exactly once.
    for entry in channel_entries:
        items: list[tuple[int, int, int, int, Any]] = conductor_items() if not mid.tracks else []
        if entry.name:
            items.append((0, 0, 0, 0, mido.MetaMessage("track_name", name=entry.name)))
        t_notes = [note for note in note_list if note.channel == entry.channel]
        t_events = [e for e in event_list if e.channel == entry.channel]
        append_events(items, t_events, {entry.channel}, per_channel_defaults=not track_list, source_order=False)
        append_lyrics(items, t_notes)
        append_notes(items, t_notes, source_order=False)
        mid.tracks.append(assemble(items))
    if not mid.tracks:
        mid.tracks.append(assemble(conductor_items()))
    return mid


def _midi_message(event: project.MidiEvent) -> mido.Message:
    channel = min(CHANNEL_COUNT - 1, max(0, int(event.channel)))
    if event.type == "pitchwheel":
        return mido.Message("pitchwheel", channel=channel, pitch=min(8191, max(-8192, int(event.value))))
    if event.type == "control_change":
        return mido.Message(
            "control_change",
            channel=channel,
            control=min(127, max(0, int(event.control))),
            value=min(127, max(0, int(event.value))),
        )
    if event.type == "program_change":
        return mido.Message("program_change", channel=channel, program=min(127, max(0, int(event.value))))
    if event.type == "aftertouch":
        return mido.Message("aftertouch", channel=channel, value=min(127, max(0, int(event.value))))
    if event.type == "polytouch":
        return mido.Message(
            "polytouch",
            channel=channel,
            note=min(127, max(0, int(event.note))),
            value=min(127, max(0, int(event.value))),
        )
    raise ValueError(f"cannot write MIDI event of type {event.type!r}")


# Plausible MIDI lyric encodings, in tie-break priority order (Simplified Chinese before Big5).
_LYRIC_POOL = tuple(codecs.lookup(name).name for name in ("cp932", "gb18030", "euc_jp", "big5", "cp949", "iso8859-1"))


def _encoding_family(encoding: str) -> str:
    name = codecs.lookup(encoding).name
    if name in ("cp932", "shift_jis", "shift_jis_2004"):
        return "cp932"
    if name in ("euc_jp", "euc_jis_2004"):
        return "euc_jp"
    if name in ("gb18030", "gb2312", "gbk"):
        return "gb18030"
    if name in ("big5", "big5hkscs"):
        return "big5"
    return name


def _lyric_text_score(text: str, encoding: str) -> float:
    score = 0.0
    korean = "949" in encoding or "euc_kr" in encoding
    for ch in text:
        code = ord(ch)
        category = unicodedata.category(ch)
        if category.startswith("C"):  # C0/C1 controls, private use, unassigned (latin-1 mojibake lands here)
            score -= 5.0
        elif code > 0xFFFF:  # stray astral ideographs from misdecoded 2-byte pairs
            score -= 2.0
        elif 0xFF61 <= code <= 0xFF9F:  # half-width katakana strings from false Shift-JIS
            score -= 1.5
        elif 0x3040 <= code <= 0x30FF:  # natural kana
            score += 0.8
        elif 0x4E00 <= code <= 0x9FFF:
            score += 0.3
        elif 0xAC00 <= code <= 0xD7A3 and not korean:  # Hangul from false UTF-16/CP949 decoding
            score -= 0.4
    return score


def _detect_lyric_encoding(blobs: list[bytes]) -> str:
    """One encoding for a file's lyric events: UTF-8 first, else charset_normalizer + plausibility."""
    # join with spaces, never bare: a byte pair across blob boundaries could form a phantom CJK char
    sample = b" ".join(blobs)[:8192]
    if not sample.strip():
        return "utf-8"
    if sample.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if all(byte < 0x80 for byte in sample):
        return "ascii"
    try:
        decoded = sample.decode("utf-8")
        if not any(unicodedata.category(ch) == "Cc" for ch in decoded):
            return "utf-8"
    except UnicodeDecodeError:
        pass

    ranks: dict[str, int] = {}
    for rank, candidate in enumerate(from_bytes(sample)):
        family = _encoding_family(candidate.encoding)
        if family not in ranks:
            ranks[family] = rank
    best, best_score = "iso8859-1", float("-inf")
    for encoding in _LYRIC_POOL:
        try:
            text = sample.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            continue
        bonus = 0.3 / (1 + ranks[_encoding_family(encoding)]) if _encoding_family(encoding) in ranks else 0.0
        score = _lyric_text_score(text, encoding) + bonus
        if score > best_score:
            best, best_score = encoding, score
    return best


def _decode_lyrics(blobs: list[bytes]) -> list[str]:
    encoding = _detect_lyric_encoding(blobs)
    return [raw.decode(encoding, errors="replace").strip("\x00\r\n\t ")[: params.TEXT_LIMIT] for raw in blobs]


def _lyric_matches(
    notes, note_ticks: list[int], timed_lyrics: list[tuple[int, str]]
) -> tuple[dict[int, str], set[int]]:
    """Greedy closest-tick matching: returns `(note index -> lyric, used lyric indices)`."""
    starts = note_ticks
    pairs: list[tuple[int, int, int]] = []
    for li, (ltick, _text) in enumerate(timed_lyrics):
        center = bisect.bisect_left(starts, ltick)
        lo, hi = max(0, center - 32), min(len(notes), center + 32)
        for ni in range(lo, hi):
            pairs.append((abs(starts[ni] - ltick), li, ni))
    pairs.sort()
    used_l: set[int] = set()
    used_n: set[int] = set()
    assigned: dict[int, str] = {}
    for _cost, li, ni in pairs:
        if li in used_l or ni in used_n:
            continue
        used_l.add(li)
        used_n.add(ni)
        assigned[ni] = timed_lyrics[li][1]
    return assigned, used_l


def _attach_lyrics(notes, note_ticks: list[int], timed_lyrics: list[tuple[int, str]]) -> tuple:
    """Pair each lyric to an unused note of the closest start tick (one lyric per note at most)."""
    assigned, _used = _lyric_matches(notes, note_ticks, timed_lyrics)
    return tuple(note._replace(lyric=assigned.get(index, note.lyric)) for index, note in enumerate(notes))


def _tick(seconds: float, tempo: TempoMap, ppq: int) -> int:
    """The tick a time names: the beat the map gives it, on the file's own division."""
    return int(round(tempo.beats_at(seconds) * ppq))


def _load(path: str | Path) -> mido.MidiFile:
    # latin-1 never fails and maps every byte 0..255 1:1, so lyric bytes survive untouched to decoding
    return mido.MidiFile(path, charset="latin1")


def _tempo_map(mid: mido.MidiFile) -> list[tuple[int, int]]:
    """(tick, microseconds per beat) of every tempo the file sets, in order."""
    points: list[tuple[int, int]] = []
    tick = 0
    for message in mido.merge_tracks(mid.tracks):
        tick += message.time
        if message.type == "set_tempo":
            points.append((tick, message.tempo))
    if not points or points[0][0] != 0:
        return [(0, mido.bpm2tempo(120.0)), *points]  # MIDI's own default, for the opening stretch
    return points


def _seconds(tempos: list[tuple[int, int]], tick: int, ppq: int) -> float:
    """Seconds from the file's origin to `tick`, through every tempo change in between."""
    seconds = 0.0
    last, tempo = tempos[0]
    for point, value in tempos[1:]:
        if point >= tick:
            break
        seconds += (point - last) * tempo / 1e6 / ppq
        last, tempo = point, value
    return seconds + (tick - last) * tempo / 1e6 / ppq


def _bpm(tempos: list[tuple[int, int]]) -> float:
    return round(mido.tempo2bpm(tempos[0][1]), 1)


def _before(values: dict[int, int], tick: int, default: int) -> int:
    """What a controller or a program was set to just before `tick`."""
    earlier = [point for point in values if point <= tick]
    return values[max(earlier)] if earlier else default


def _save(path: str | Path, mid: mido.MidiFile) -> Path:
    """Write the file in one go, the way a project or a settings file is written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f"{target.name}.", suffix=".tmp")
    try:
        os.close(handle)
        mid.save(name)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return target
