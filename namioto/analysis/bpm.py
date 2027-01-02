# SPDX-License-Identifier: AGPL-3.0-only
"""The tempo algorithms behind one switch: WaveTone's DFT over an onset-flux envelope (the default),
the librosa beat tracker and the TempoCNN, DeepRhythm and Beat This! (CrispASR) models.

Each returns the same `BpmEstimate`, so the editor offers the number and where it came from without
knowing which algorithm ran. The model backends bring ONNX and their weights with them, so they are
imported only when one of them is the chosen one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from namioto.analysis import beats, wavetone
from namioto.analysis.beats import WINDOW_HOP_SECONDS, WINDOW_SECONDS
from namioto.analysis.choices import ALGORITHMS

SOURCES = {
    "wavetone": "WaveTone onset-flux DFT",
    "librosa": "Librosa beat tracking and least-squares fit",
    "tempocnn": "TempoCNN model",
    "deeprhythm": "DeepRhythm model",
    "beatthis": "Beat This! (CrispASR)",
    "spectrum": "Note-spectrum onset and beat tracking",
}
DEFAULT = ALGORITHMS[0]


@dataclass(frozen=True)
class BpmEstimate:
    """A tempo plus diagnostics used by the suggestion and comparison views."""

    bpm: float
    algorithm: str
    windows: int = 0
    agreement: float = 0.0
    residual: float | None = None
    candidates: tuple[float, ...] = ()
    distribution: tuple[float, ...] = ()

    @property
    def source(self) -> str:
        return SOURCES[self.algorithm]


def from_spectrum(
    spectrum,
    *,
    window_seconds: float = 8.0,
    hop_seconds: float = 1.0,
) -> BpmEstimate:
    """Tempo from a note spectrum already on screen, so no second pass over the audio is needed."""
    result = beats.track(spectrum, window_seconds=window_seconds, hop_seconds=hop_seconds)
    return BpmEstimate(
        result.bpm,
        "spectrum",
        windows=len(result.local),
        agreement=result.agreement,
        residual=result.residual,
    )


def estimate(
    path: str | Path,
    algorithm: str = DEFAULT,
    *,
    window_seconds: float = WINDOW_SECONDS,
    window_hop_seconds: float = WINDOW_HOP_SECONDS,
) -> BpmEstimate:
    if algorithm == "wavetone":
        value, candidates, distribution = wavetone.estimate_with_distribution(path)
        return BpmEstimate(
            value,
            algorithm,
            candidates=tuple(float(item) for item in candidates),
            distribution=tuple(float(item) for item in distribution),
        )
    if algorithm == "librosa":
        result = beats.estimate(path, window_seconds=window_seconds, window_hop_seconds=window_hop_seconds)
        return BpmEstimate(
            result.bpm,
            algorithm,
            windows=len(result.local),
            agreement=result.agreement,
            residual=result.residual,
        )
    if algorithm == "tempocnn":
        from namioto.analysis import devices, tempo

        problem = devices.validate()
        if problem is not None:
            raise RuntimeError(problem)
        result = tempo.estimate(path)
        agree = sum(1 for local in result.local if local.bpm == round(result.bpm))
        return BpmEstimate(
            result.bpm,
            algorithm,
            windows=len(result.local),
            agreement=agree / len(result.local) if result.local else 0.0,
        )
    if algorithm == "deeprhythm":
        from namioto.analysis import deeprhythm, devices

        problem = devices.validate()
        if problem is not None:
            raise RuntimeError(problem)
        result = deeprhythm.estimate(path)
        agree = sum(1 for local in result.local if local.bpm == round(result.bpm))
        return BpmEstimate(
            result.bpm,
            algorithm,
            windows=len(result.local),
            agreement=agree / len(result.local) if result.local else 0.0,
        )
    if algorithm == "beatthis":
        from namioto.analysis import beatthis

        result = beatthis.estimate(
            path, window_seconds=window_seconds, window_hop_seconds=window_hop_seconds
        )
        agree = sum(1 for local in result.local if round(local.bpm) == round(result.bpm))
        return BpmEstimate(
            result.bpm,
            algorithm,
            windows=len(result.local),
            agreement=agree / len(result.local) if result.local else 0.0,
        )
    raise ValueError(f"Unknown tempo algorithm {algorithm!r}, expected one of {ALGORITHMS}")
