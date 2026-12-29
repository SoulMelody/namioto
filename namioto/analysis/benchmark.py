# SPDX-License-Identifier: AGPL-3.0-only
"""Quality metrics for transcription, lyric alignment and MIDI round trips (Qt-free).

- `note_metrics`: pitch/onset bipartite matching (`scipy.optimize.linear_sum_assignment`) inside an
  onset tolerance (default 50 ms) and pitch tolerance (default 0.5 semitones), giving precision,
  recall, F1, onset/duration MAE (ms), and the octave error rate (fraction of onset-matched notes
  off by a whole octave, matched within +/-12.5 semitones so octave slips land here rather than
  hiding as unrelated pitches). An empty reference and an empty estimate score F1 = 1.
- `lyric_metrics`: placement rate, onset/offset MAE over placed words (ms), and the fraction of all
  reference words placed within `tolerance_ms` on both boundaries.
- `midi_roundtrip_loss`: compares two SMF byte strings event-by-event (exact MIDI ticks and Counter
  multisets): lost/extra notes, velocity variety lost (e.g. 78 -> 1), pitch bends, CCs, lyrics,
  markers, track names and count, meter signatures, PPQ and first-note shift, with a `clean` flag.
"""

from __future__ import annotations

import io
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import NamedTuple

import mido
import numpy as np
from scipy.optimize import linear_sum_assignment


class NoteSpan(NamedTuple):
    onset: float  # seconds
    offset: float
    pitch: float


@dataclass(frozen=True)
class NoteQuality:
    reference_notes: int
    estimated_notes: int
    true_positives: int
    false_positives: int
    missed: int
    precision: float
    recall: float
    f1: float
    onset_mae_ms: float
    duration_mae_ms: float
    octave_error_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LyricQuality:
    words: int
    placed: int
    placement_rate: float
    onset_mae_ms: float
    offset_mae_ms: float
    within_tolerance_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MidiRoundTripLoss:
    notes_before: int
    notes_after: int
    missing_notes: int
    extra_notes: int
    velocity_kinds_before: int
    velocity_kinds_after: int
    velocity_kinds_lost: int
    pitch_bends_lost: int
    cc_lost: int
    lyrics_lost: int
    markers_lost: int
    tracks_before: int
    tracks_after: int
    track_names_lost: int
    meter_matches: bool
    ppq_before: int
    ppq_after: int
    first_note_shift_ms: float
    clean: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _note_triplet(note) -> NoteSpan:
    if hasattr(note, "duration") and hasattr(note, "start") and hasattr(note, "pitch"):
        return NoteSpan(float(note.start), float(note.start + note.duration), float(note.pitch))
    onset, offset, pitch = note
    return NoteSpan(float(onset), float(offset), float(pitch))


def _match(
    ref: list[NoteSpan], est: list[NoteSpan], onset_tolerance: float, pitch_tolerance: float
) -> list[tuple[int, int]]:
    """Minimum-cost one-to-one assignment restricted to allowed pairs (Hungarian on dense cost)."""
    if not ref or not est:
        return []
    blocked = 1e12
    cost = np.full((len(ref), len(est)), blocked, dtype=np.float64)
    for i, r in enumerate(ref):
        for j, e in enumerate(est):
            dt = abs(r.onset - e.onset)
            dp = abs(r.pitch - e.pitch)
            if dt <= onset_tolerance and dp <= pitch_tolerance:
                cost[i, j] = dt * 100.0 + dp * 0.01
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if cost[r, c] < blocked / 2]


def note_metrics(
    reference: Iterable,
    estimated: Iterable,
    *,
    onset_tolerance: float = 0.05,
    pitch_tolerance: float = 0.5,
) -> NoteQuality:
    ref = [_note_triplet(n) for n in reference]
    est = [_note_triplet(n) for n in estimated]
    pairs = _match(ref, est, onset_tolerance, pitch_tolerance)
    tp = len(pairs)
    fp, missed = len(est) - tp, len(ref) - tp
    if not ref and not est:
        precision = recall = f1 = 1.0
    else:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + missed) if tp + missed else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    if pairs:
        onset_mae = sum(abs(ref[i].onset - est[j].onset) for i, j in pairs) / tp * 1000.0
        dur_mae = (
            sum(abs((ref[i].offset - ref[i].onset) - (est[j].offset - est[j].onset)) for i, j in pairs) / tp * 1000.0
        )
    else:
        onset_mae = dur_mae = 0.0

    wide_pairs = _match(ref, est, onset_tolerance, max(12.5, pitch_tolerance))
    octave_hits = sum(1 for i, j in wide_pairs if abs(abs(ref[i].pitch - est[j].pitch) - 12.0) <= 0.5)
    octave_rate = octave_hits / len(wide_pairs) if wide_pairs else 0.0
    return NoteQuality(len(ref), len(est), tp, fp, missed, precision, recall, f1, onset_mae, dur_mae, octave_rate)


def lyric_metrics(
    reference_spans: Iterable[tuple[float, float] | None],
    estimated_spans: Iterable[tuple[float, float] | None],
    *,
    tolerance_ms: float = 100.0,
) -> LyricQuality:
    ref = list(reference_spans)
    est = list(estimated_spans)
    count = len(ref)
    onset_errors: list[float] = []
    offset_errors: list[float] = []
    within = 0
    for index, r in enumerate(ref):
        e = est[index] if index < len(est) else None
        if r is None or e is None:
            continue
        onset_errors.append(abs(float(r[0]) - float(e[0])) * 1000.0)
        offset_errors.append(abs(float(r[1]) - float(e[1])) * 1000.0)
        if (
            abs(float(r[0]) - float(e[0])) * 1000.0 <= tolerance_ms
            and abs(float(r[1]) - float(e[1])) * 1000.0 <= tolerance_ms
        ):
            within += 1
    placed = len(onset_errors)
    return LyricQuality(
        words=count,
        placed=placed,
        placement_rate=placed / count if count else 1.0,
        onset_mae_ms=sum(onset_errors) / placed if placed else 0.0,
        offset_mae_ms=sum(offset_errors) / placed if placed else 0.0,
        within_tolerance_rate=within / count if count else 1.0,
    )


@dataclass(frozen=True)
class _MidiSnapshot:
    notes: Counter
    velocity_kinds: int
    bends: Counter
    ccs: Counter
    lyrics: Counter
    markers: Counter
    track_count: int
    track_names: Counter
    meter: tuple
    ppq: int
    first_note_seconds: float | None


def _snapshot(data: bytes) -> _MidiSnapshot:
    """Walk raw SMF tracks (absolute ticks) so comparisons are independent of seconds rounding."""
    smf = mido.MidiFile(file=io.BytesIO(data), charset="latin1")
    ppq = max(1, int(smf.ticks_per_beat))
    notes: Counter = Counter()
    velocities: set[int] = set()
    bends: Counter = Counter()
    ccs: Counter = Counter()
    lyrics: Counter = Counter()
    markers: Counter = Counter()
    names: Counter = Counter()
    meters: dict[int, tuple[int, int]] = {}
    tempos: list[tuple[int, int]] = []
    first_on_tick: int | None = None

    for track in smf.tracks:
        tick = 0
        pending: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if first_on_tick is None or tick < first_on_tick:
                    first_on_tick = tick
                pending.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity))
            elif msg.type in ("note_off",) or (msg.type == "note_on" and msg.velocity == 0):
                queue = pending.get((msg.channel, msg.note))
                if queue:
                    start_tick, vel = queue.pop(0)
                    notes[(start_tick, tick, msg.channel, msg.note, vel, msg.velocity)] += 1
                    velocities.add(vel)
            elif msg.type == "pitchwheel":
                bends[(tick, msg.channel, msg.pitch)] += 1
            elif msg.type == "control_change":
                ccs[(tick, msg.channel, msg.control, msg.value)] += 1
            elif msg.type == "lyrics":
                lyrics[(tick, msg.text)] += 1
            elif msg.type == "marker":
                markers[(tick, msg.text)] += 1
            elif msg.type == "track_name":
                names[msg.name] += 1
            elif msg.type == "time_signature":
                meters[tick] = (msg.numerator, msg.denominator)
            elif msg.type == "set_tempo":
                tempos.append((tick, msg.tempo))

    # seconds position of the first onset through the file's own tempo map
    first_seconds = 0.0
    if first_on_tick is not None:
        tempos_sorted = sorted(tempos) or [(0, 500000)]
        if tempos_sorted[0][0] != 0:
            tempos_sorted.insert(0, (0, 500000))
        last_t, last_us = tempos_sorted[0]
        acc = 0.0
        for point_t, us in tempos_sorted[1:]:
            if point_t >= first_on_tick:
                break
            acc += (point_t - last_t) * us / 1e6 / ppq
            last_t, last_us = point_t, us
        first_seconds = acc + (first_on_tick - last_t) * last_us / 1e6 / ppq

    return _MidiSnapshot(
        notes=notes,
        velocity_kinds=len(velocities),
        bends=bends,
        ccs=ccs,
        lyrics=lyrics,
        markers=markers,
        track_count=len(smf.tracks),
        track_names=names,
        meter=tuple(sorted(meters.items())),
        ppq=ppq,
        first_note_seconds=first_seconds if first_on_tick is not None else None,
    )


def _lost(before: Counter, after: Counter) -> int:
    return sum((before - after).values())


def midi_roundtrip_loss(before_bytes: bytes, after_bytes: bytes) -> MidiRoundTripLoss:
    before, after = _snapshot(before_bytes), _snapshot(after_bytes)
    missing, extra = _lost(before.notes, after.notes), _lost(after.notes, before.notes)
    bends_lost = _lost(before.bends, after.bends)
    cc_lost = _lost(before.ccs, after.ccs)
    lyrics_lost = _lost(before.lyrics, after.lyrics)
    markers_lost = _lost(before.markers, after.markers)
    names_lost = _lost(before.track_names, after.track_names)
    shift_ms = 0.0
    if before.first_note_seconds is not None and after.first_note_seconds is not None:
        shift_ms = abs(before.first_note_seconds - after.first_note_seconds) * 1000.0
    elif before.first_note_seconds != after.first_note_seconds:
        shift_ms = float("inf")
    meter_ok = before.meter == after.meter
    clean = (
        missing == 0
        and extra == 0
        and bends_lost == 0
        and cc_lost == 0
        and lyrics_lost == 0
        and markers_lost == 0
        and names_lost == 0
        and before.track_count == after.track_count
        and meter_ok
        and before.ppq == after.ppq
        and shift_ms <= 1.0
    )
    return MidiRoundTripLoss(
        notes_before=sum(before.notes.values()),
        notes_after=sum(after.notes.values()),
        missing_notes=missing,
        extra_notes=extra,
        velocity_kinds_before=before.velocity_kinds,
        velocity_kinds_after=after.velocity_kinds,
        velocity_kinds_lost=max(0, before.velocity_kinds - after.velocity_kinds),
        pitch_bends_lost=bends_lost,
        cc_lost=cc_lost,
        lyrics_lost=lyrics_lost,
        markers_lost=markers_lost,
        tracks_before=before.track_count,
        tracks_after=after.track_count,
        track_names_lost=names_lost,
        meter_matches=meter_ok,
        ppq_before=before.ppq,
        ppq_after=after.ppq,
        first_note_shift_ms=shift_ms,
        clean=clean,
    )
