# SPDX-License-Identifier: AGPL-3.0-only
"""One monophonic F0 trace on the audio clock, independent of MIDI events and tempo.

Keys are 10 ms frame indices. Missing frames are unvoiced. A correction can itself be
None, masking a voiced frame until the user restores it. Undo snapshots share the
unmodified analysis and a drag keeps only its local preview until release.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Literal

FPS = 100
type Sample = float | None
type Brush = Literal["draw", "erase", "smooth", "restore"]


def _frames(data: object, *, edits: bool) -> dict[int, Sample]:
    result: dict[int, Sample] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            if not isinstance(key, str) or not key.isascii() or not key.isdigit() or len(key) > 10:
                continue
            if value is None and edits:
                result[int(key)] = None
            elif type(value) in (int, float) and 0 <= value <= 127:
                result[int(key)] = float(value)
    return result


@dataclass(frozen=True)
class PitchCurve:
    original: Mapping[int, Sample] = field(default_factory=dict)
    edits: Mapping[int, Sample] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.original, MappingProxyType):
            object.__setattr__(self, "original", MappingProxyType(dict(self.original)))
        if not isinstance(self.edits, MappingProxyType):
            object.__setattr__(self, "edits", MappingProxyType(dict(self.edits)))

    @cached_property
    def end_frame(self) -> int:
        return 1 + max(max(self.original, default=-1), max(self.edits, default=-1))

    def at(self, frame: int) -> Sample:
        return self.edits.get(frame, self.original.get(frame))

    def analyse(self, first: int, pitches: Sequence[Sample]) -> PitchCurve:
        """Replace only [first, end), including any previous edits and newly silent frames."""
        end = first + len(pitches)
        original = {i: p for i, p in self.original.items() if not first <= i < end}
        original.update((i, p) for i, p in enumerate(pitches, first) if p is not None)
        return PitchCurve(original, self.restore(first, end).edits)

    def edit(self, patch: Mapping[int, Sample]) -> PitchCurve:
        edits = dict(self.edits)
        for i, value in patch.items():
            if value == self.original.get(i):
                edits.pop(i, None)
            else:
                edits[i] = value
        return PitchCurve(self.original, edits)

    def restore(self, first: int, end: int) -> PitchCurve:
        return PitchCurve(self.original, {i: p for i, p in self.edits.items() if not first <= i < end})

    def to_dict(self) -> dict:
        return {
            "original": {str(i): p for i, p in self.original.items()},
            "edits": {str(i): p for i, p in self.edits.items()},
        }

    @classmethod
    def from_dict(cls, data: object) -> PitchCurve:
        if not isinstance(data, dict):
            return cls()
        original = _frames(data.get("original"), edits=False)
        return cls(original).edit(_frames(data.get("edits"), edits=True))


class Stroke:
    """Fill skipped frames in either direction. Smoothing always reads the pre-drag curve."""

    def __init__(self, curve: PitchCurve, brush: Brush):
        self.curve = curve
        self.brush = brush
        self.patch: dict[int, Sample] = {}
        self.previous: tuple[int, float] | None = None

    def _smooth(self, frame: int) -> Sample:
        center = self.curve.at(frame)
        if center is None:
            return None
        values = [center]
        for step in (-1, 1):
            for distance in range(1, 5):
                pitch = self.curve.at(frame + distance * step)
                if pitch is None:
                    break
                values.append(pitch)
        return math.fsum(values) / len(values)

    def move(self, frame: int, pitch: float) -> None:
        start, previous = self.previous or (frame, pitch)
        self.previous = frame, pitch
        for i in range(min(frame, start), max(frame, start) + 1):
            if self.brush == "restore":
                self.patch[i] = self.curve.original.get(i)
            elif self.brush == "erase":
                self.patch[i] = None
            elif self.brush == "smooth":
                self.patch[i] = self._smooth(i)
            else:
                self.patch[i] = (
                    pitch if frame == start else previous + (pitch - previous) * (i - start) / (frame - start)
                )

    def result(self) -> PitchCurve:
        return self.curve.edit(self.patch)
