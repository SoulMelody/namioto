# SPDX-License-Identifier: AGPL-3.0-only
"""Project harmony. Chords occupy non-overlapping half-open ranges of quarter-note beats."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, replace
from operator import attrgetter

from namioto.tempo_map import TempoMap

MAJOR = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MINOR = ("Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm")
KEYS = MAJOR + MINOR + ("Cb", "Gb", "C#", "Abm", "D#m", "A#m")


def initial_key(tracks) -> str:
    """Use the first signature at the origin as the project key, leaving later changes on their tracks."""
    return next(
        (
            event.key
            for track in tracks
            for event in track.events
            if event.type == "key_signature" and event.time == 0 and event.key in KEYS
        ),
        "",
    )


@dataclass(frozen=True, order=True)
class Chord:
    start: float
    end: float
    symbol: str

    def __post_init__(self) -> None:
        if not (math.isfinite(self.start) and math.isfinite(self.end) and 0 <= self.start < self.end):
            raise ValueError("Invalid chord interval")
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("A chord needs a symbol")
        object.__setattr__(self, "symbol", self.symbol.strip())


@dataclass(frozen=True)
class Harmony:
    chords: tuple[Chord, ...] = ()
    key: str = ""

    def __post_init__(self) -> None:
        if self.key and self.key not in KEYS:
            raise ValueError("Unknown key")
        if any(a.end > b.start for a, b in zip(self.chords, self.chords[1:], strict=False)):
            raise ValueError("Chords must be ordered and disjoint")

    def at(self, beat: float) -> Chord | None:
        index = bisect_right(self.chords, beat, key=attrgetter("start")) - 1
        return self.chords[index] if index >= 0 and beat < self.chords[index].end else None

    def replace_range(self, start: float, end: float, chords=()) -> Harmony:
        """Overwrite only the requested interval, cutting through old chords at either edge."""
        if not 0 <= start < end or not math.isfinite(end):
            raise ValueError("Invalid replacement range")
        kept = []
        for old in self.chords:
            if old.end <= start or old.start >= end:
                kept.append(old)
                continue
            if old.start < start:
                kept.append(replace(old, end=start))
            if old.end > end:
                kept.append(replace(old, start=end))
        for chord in chords:
            if chord.start < start or chord.end > end:
                raise ValueError("Chord outside replacement range")
            kept.append(chord)
        return Harmony(tuple(sorted(kept)), self.key)

    def regrid(self, before: TempoMap, after: TempoMap) -> Harmony:
        """Keep every chord aligned with its audio when the beat grid changes."""

        def move(beat: float) -> float:
            return after.beats_at(before.seconds_at(beat))

        return Harmony(tuple(Chord(move(c.start), move(c.end), c.symbol) for c in self.chords), self.key)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "chords": [{"start": c.start, "end": c.end, "symbol": c.symbol} for c in self.chords],
        }

    @classmethod
    def from_dict(cls, data) -> Harmony:
        if not isinstance(data, dict):
            return cls()
        key = data.get("key", "")
        entries = data.get("chords")
        valid = []
        for entry in entries if isinstance(entries, list) else ():
            if not isinstance(entry, dict):
                continue
            try:
                valid.append(Chord(float(entry["start"]), float(entry["end"]), entry["symbol"]))
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
        ordered = []
        for chord in sorted(valid):
            if not ordered or chord.start >= ordered[-1].end:
                ordered.append(chord)
        return cls(tuple(ordered), key if key in KEYS else "")
