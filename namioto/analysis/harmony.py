# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate chords and major/minor keys from note durations or cached spectral energy."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from namioto.analysis.spectrum import MIDI_OFFSET, NoteSpectrum
from namioto.harmony import MAJOR, MINOR, Chord
from namioto.meter_map import MeterMap
from namioto.tempo_map import TempoMap

DEFAULT_METER = MeterMap.single()

# Every entry is an unordered set of pitch classes relative to a candidate root.
QUALITIES = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
}
SHARPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLATS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_TYPES = [(root, quality) for quality in QUALITIES for root in range(12)]
_TEMPLATES = np.array(
    [[float((pitch - root) % 12 in QUALITIES[quality]) for pitch in range(12)] for root, quality in _TYPES]
)
_SIZE = _TEMPLATES.sum(axis=1)
_ROOTS = np.array([root for root, _ in _TYPES])


@dataclass(frozen=True)
class KeyMatch:
    key: str
    score: float  # relative fit, not a calibrated probability


@dataclass(frozen=True)
class Result:
    chords: tuple[Chord, ...] = ()
    keys: tuple[KeyMatch, ...] = ()


def _boundaries(start: float, end: float, meter: MeterMap, division: str, offset: float) -> list[float]:
    """Slice on the same bar lines as the roll, keeping partial windows at the ends."""
    if not 0 <= start < end or not math.isfinite(end):
        return []
    if division not in ("bar", "half_bar", "beat"):
        raise ValueError("Unknown harmony grid")
    edges = [start]
    for i, point in enumerate(meter.points):
        origin = point.beat + offset
        stop = min(end, meter.points[i + 1].beat + offset) if i + 1 < len(meter.points) else end
        if stop <= start or origin >= end:
            continue
        step = 1.0 if division == "beat" else point.beats_per_bar / (2 if division == "half_bar" else 1)
        first = math.floor((start - origin) / step) + 1
        if i:
            first = max(0, first)
        count = math.ceil((stop - origin) / step)
        if count - first > 100_000:
            raise ValueError("Too many harmony windows")
        for index in range(first, count):
            edge = origin + index * step
            if edges[-1] + 1e-9 < edge < end - 1e-9:
                edges.append(edge)
    edges.append(end)
    return edges


def _keys(weights: np.ndarray, roots: list[tuple[int, str, float]]) -> tuple[KeyMatch, ...]:
    """Balance scale coverage with tonic, dominant, and the harmony at the cadence."""
    if not weights.any() or np.count_nonzero(weights > 0.06 * weights.max()) < 3:
        return ()
    total = weights.sum()
    profile = weights / total
    if np.std(profile) < 0.012:
        return ()
    scores = []
    for names, third, sixth, seventh, quality in ((MAJOR, 4, 9, 11, ""), (MINOR, 3, 8, 10, "m")):
        scale = [0, 2, third, 5, 7, sixth, seventh]
        for tonic, name in enumerate(names):
            relative = np.roll(profile, -tonic)
            coverage = relative[scale].sum()
            if quality == "m":
                coverage += 0.68 * relative[11]  # raised leading tone
            score = coverage + 0.48 * relative[0] + 0.20 * relative[7] + 0.14 * relative[third]
            if roots:

                def is_tonic(item, tonic=tonic, quality=quality):
                    return item[0] == tonic and item[1] in (quality, "m7" if quality else "maj7")

                score += 0.12 * is_tonic(roots[-1]) + 0.04 * is_tonic(roots[0])
                score += 0.10 * sum(r[2] for r in roots if is_tonic(r)) / sum(r[2] for r in roots)
            scores.append(KeyMatch(name, float(score)))
    return tuple(sorted(scores, key=lambda candidate: -candidate.score)[:3])


def _analyse(edges, histogram: np.ndarray, bass: np.ndarray, inversions: bool) -> Result:
    # Normalize per window so a loud bar does not drown out the rest of the piece.
    peak = histogram.max(axis=1)
    if not peak.any():
        return Result()
    shape = histogram / np.maximum(peak[:, None], 1e-12)
    shape[peak < peak.max() * 0.01] = 0
    shape[shape < 0.10] = 0
    shape = np.sqrt(shape)
    norm = np.maximum(np.linalg.norm(shape, axis=1, keepdims=True), 1e-9)
    similarity = (shape / norm) @ _TEMPLATES.T / np.sqrt(_SIZE)
    coverage = (shape > 0).astype(float) @ _TEMPLATES.T
    # Slight preference for the bass root breaks ties between symmetric chords and suspensions.
    score = similarity + 0.045 * (bass[:, None] == _ROOTS) - 0.025 * (_SIZE - 3)
    score[coverage < _SIZE] = -1
    matches = []
    roots = []
    for i, index in enumerate(np.argmax(score, axis=1)):
        if similarity[i, index] < 0.76 or score[i, index] < 0:
            continue
        root, quality = _TYPES[index]
        matches.append((i, root, quality))
        roots.append((root, quality, edges[i + 1] - edges[i]))
    keys = _keys((shape * np.diff(edges)[:, None]).sum(axis=0), roots)
    names = (
        SHARPS if keys and keys[0].key in ("G", "D", "A", "E", "B", "F#", "Em", "Bm", "F#m", "C#m", "G#m") else FLATS
    )
    chords = []
    for i, root, quality in matches:
        symbol = names[root] + quality
        if inversions and bass[i] >= 0 and (bass[i] - root) % 12 in QUALITIES[quality][1:]:
            symbol += "/" + names[bass[i]]
        start, end = edges[i], edges[i + 1]
        if chords and chords[-1].end == start and chords[-1].symbol == symbol:
            start = chords.pop().start
        chords.append(Chord(start, end, symbol))
    return Result(tuple(chords), keys)


def analyse_notes(
    notes, *, meter=DEFAULT_METER, division="half_bar", offset=0.0, span=None, inversions=False
) -> Result:
    """Weight each pitch by the duration it actually sounds in a cell and by its velocity."""
    pitched = [n for n in notes if n.channel != 9]
    if not pitched:
        return Result()
    start, end = span or (0.0, max(n.end for n in pitched))
    edges = _boundaries(start, end, meter, division, offset)
    if not edges:
        return Result()
    histogram = np.zeros((len(edges) - 1, 12))
    lowest = np.full(len(histogram), 128, dtype=int)
    for note in pitched:
        if note.start >= end or note.end <= start:
            continue
        index = max(0, bisect_right(edges, note.start) - 1)
        while index < len(histogram) and edges[index] < note.end:
            overlap = min(note.end, edges[index + 1]) - max(note.start, edges[index])
            histogram[index, note.pitch % 12] += overlap * math.sqrt(note.velocity / 127)
            if overlap >= 0.1 * (edges[index + 1] - edges[index]):
                lowest[index] = min(lowest[index], note.pitch)
            index += 1
    return _analyse(edges, histogram, np.where(lowest < 128, lowest % 12, -1), inversions)


def analyse_spectrum(
    spectrum: NoteSpectrum,
    tempo: TempoMap,
    *,
    meter=DEFAULT_METER,
    division="half_bar",
    offset=0.0,
    span=None,
    inversions=False,
):
    """Fold local spectral peaks into pitch classes, using frame times on the project's tempo map."""
    duration = tempo.beats_at(spectrum.duration)
    start, end = span or (0.0, duration)
    end = min(duration, end)
    edges = _boundaries(start, end, meter, division, offset)
    if not edges:
        return Result()
    indices = [min(spectrum.frames, max(0, round(tempo.seconds_at(b) * 1000 / spectrum.frame_ms))) for b in edges]
    histogram = np.zeros((len(edges) - 1, 12))
    bass = np.full(len(histogram), -1, dtype=int)
    bins = np.arange(spectrum.table.shape[1]) + MIDI_OFFSET
    for i, (a, b) in enumerate(zip(indices, indices[1:], strict=False)):
        if a >= b:
            continue
        energy = np.maximum(0, np.nan_to_num(spectrum.table[a:b])).mean(axis=0)
        # A broad, nearly flat spectrum can have random peaks but no stable pitches.
        if energy.max() < 3.0 * energy.mean():
            continue
        # Subtract broadband energy and discard shoulders of the same peak.
        energy = np.maximum(energy - np.median(energy), 0)
        neighbours = np.pad(energy, 1)
        peaks = np.where((energy > neighbours[:-2]) & (energy >= neighbours[2:]), energy, 0)
        if not peaks.any():
            continue
        peaks[peaks < 0.15 * peaks.max()] = 0
        bass[i] = bins[np.flatnonzero(peaks >= 0.35 * peaks.max())[0]] % 12
        histogram[i] = np.bincount(bins % 12, weights=peaks, minlength=12)
    return _analyse(edges, histogram, bass, inversions)
