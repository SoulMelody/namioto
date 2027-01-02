# SPDX-License-Identifier: AGPL-3.0-only
"""Beat and tempo estimation with Beat This! run through CrispASR's native beat arm.

Uses the F16 GGUF published at `cstr/beat-this-GGUF` (upstream CPJKU Beat This!, ISMIR 2024, MIT for
both code and weights). `crispasr` is already a core dependency for lyric recognition, so this
backend needs no `beat-this` Python package, PyTorch or DBN postprocessing. CrispASR's `Session`
returns beat times, downbeat flags and its median-interval tempo at the model's native rate
(22050 Hz); we resample with librosa before calling it because the native API rejects mismatched
sample rates rather than resampling them itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from namioto import net
from namioto.utils import data_dir

if TYPE_CHECKING:
    import numpy as np

SAMPLE_RATE = 22050
MODEL_ENV = "NAMIOTO_BEAT_THIS_MODEL"
ENV_THREADS = "NAMIOTO_BEAT_THIS_THREADS"
MODEL_REPO = "cstr/beat-this-GGUF"
MODEL_REVISION = "aa82ae3fc3a47fdf0457d3622aec4cae951704fb"
MODEL_FILENAME = "beat-this-f16.gguf"
MODEL_SIZE = 40_831_360
MODEL_SHA256 = "cfff4ce4a0c88e01330a8393547f11114d4391ebf522526c8dc08c2538782e49"

WINDOW_SECONDS = 12.0
WINDOW_HOP_SECONDS = 6.0
MIN_WINDOW_BEATS = 4


@dataclass(frozen=True)
class LocalTempo:
    start: float
    end: float
    bpm: float


@dataclass(frozen=True)
class BeatTrack:
    bpm: float
    beats: tuple[float, ...]
    downbeats: tuple[float, ...]
    local: tuple[LocalTempo, ...]
    tempo_bpm: float


def model_dir() -> Path:
    return data_dir("models", "beat-this-gguf")


def _candidate_path(value: str | Path) -> Path:
    path = Path(value)
    return path / MODEL_FILENAME if path.is_dir() else path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: Path) -> Path:
    digest = _sha256(path)
    if digest != MODEL_SHA256:
        path.unlink(missing_ok=True)
        raise OSError(f"{path} failed SHA-256 verification (expected {MODEL_SHA256}); removed it")
    return path


def default_model_path(
    model: str | Path | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """The Beat This! GGUF, downloaded through the configured HF endpoint on first use.

    An explicit `model` (file or folder holding it) wins, then `$NAMIOTO_BEAT_THIS_MODEL`, then the
    copy in the data directory. An explicit path that does not exist is an error rather than a
    reason to fetch a different file.
    """
    explicit = model or os.environ.get(MODEL_ENV) or None
    if explicit is not None:
        path = _candidate_path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"no Beat This! GGUF model at {path}")
        return path

    target = model_dir() / MODEL_FILENAME
    if target.is_file() and target.stat().st_size == MODEL_SIZE and _sha256(target) == MODEL_SHA256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    net.download_file(
        net.hf_url(MODEL_REPO, MODEL_REVISION, MODEL_FILENAME),
        target,
        expected_size=MODEL_SIZE,
        label=f"{MODEL_REPO} {MODEL_FILENAME}",
        progress=progress,
        open_url=net.opener(),
    )
    return _verify(target)


def _threads() -> int:
    raw = os.environ.get(ENV_THREADS, "").strip()
    if raw.isdigit():
        return int(raw)
    return max(4, min(16, os.cpu_count() or 8))


def load(model: str | Path | None = None, *, progress: Callable[[int, int], None] | None = None):
    """Open a CrispASR session on the Beat This! GGUF (CPU); caller is responsible for closing it."""
    path = default_model_path(model, progress=progress)
    try:
        import crispasr
    except ImportError as error:
        raise ModuleNotFoundError("crispasr is required for the Beat This! tempo backend") from error
    session = crispasr.Session(
        str(path.resolve()),
        n_threads=_threads(),
        backend="beat-this",
        use_gpu=False,
    )
    rate = int(session.beats_sample_rate())
    if rate <= 0:
        session.close()
        raise RuntimeError("This CrispASR build has no Beat This! beat arm (beats_sample_rate returned 0)")
    return session


def _local_windows(
    beats: tuple[float, ...], duration: float, window_seconds: float, hop_seconds: float
) -> tuple[LocalTempo, ...]:
    import numpy as np

    if not beats or window_seconds <= 0 or hop_seconds <= 0:
        return ()
    span = max(float(duration), window_seconds)
    out: list[LocalTempo] = []
    start = 0.0
    while start + window_seconds <= span + 1e-6:
        end = min(span, start + window_seconds)
        inside = [b for b in beats if start <= b < end]
        if len(inside) >= MIN_WINDOW_BEATS:
            period = float(np.median(np.diff(inside)))
            if period > 0:
                out.append(LocalTempo(round(start, 3), round(end, 3), round(60.0 / period, 3)))
        start += hop_seconds
    return tuple(out)


def track_session(
    session,
    audio: np.ndarray,
    sample_rate: int,
    *,
    window_seconds: float = WINDOW_SECONDS,
    window_hop_seconds: float = WINDOW_HOP_SECONDS,
) -> BeatTrack:
    """Track beats on a mono float32 array with an already-open CrispASR session."""
    import librosa
    import numpy as np

    native_rate = int(session.beats_sample_rate()) or SAMPLE_RATE
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate != native_rate:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=native_rate)
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    duration = len(mono) / float(native_rate)
    result = session.beats(mono, sample_rate=native_rate)

    events = np.asarray(result.events, dtype=np.float64).reshape(-1, 2)
    times = tuple(float(t) for t in events[:, 0]) if len(events) else ()
    downbeats = tuple(float(t) for t, flag in events if flag >= 0.5)
    tempo_bpm = float(result.tempo_bpm)
    bpm = tempo_bpm
    if bpm <= 0 and len(times) >= 2:
        period = float(np.median(np.diff(times)))
        bpm = 60.0 / period if period > 0 else 0.0
    if bpm <= 0 or len(times) < 2:
        raise ValueError("Beat This! found too few beats to estimate a tempo")
    local = _local_windows(times, duration, window_seconds, window_hop_seconds)
    return BeatTrack(bpm, times, downbeats, local, tempo_bpm)


def track(
    path: str | Path,
    *,
    model: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> BeatTrack:
    """Full beat/downbeat grid and tempo for `path` at CrispASR's native 22050 Hz input rate."""
    import librosa

    session = load(model=model, progress=progress)
    try:
        native_rate = int(session.beats_sample_rate()) or SAMPLE_RATE
        audio, rate = librosa.load(str(path), sr=native_rate, mono=True)
        return track_session(session, audio, rate)
    finally:
        session.close()


def estimate(
    path: str | Path,
    *,
    model: str | Path | None = None,
    window_seconds: float = WINDOW_SECONDS,
    window_hop_seconds: float = WINDOW_HOP_SECONDS,
    progress: Callable[[int, int], None] | None = None,
) -> BeatTrack:
    """BPM and beat grid from Beat This!, with local windows using the editor's window settings."""
    import librosa

    session = load(model=model, progress=progress)
    try:
        native_rate = int(session.beats_sample_rate()) or SAMPLE_RATE
        audio, rate = librosa.load(str(path), sr=native_rate, mono=True)
        return track_session(
            session,
            audio,
            rate,
            window_seconds=window_seconds,
            window_hop_seconds=window_hop_seconds,
        )
    finally:
        session.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="namioto-cli beatthis", description=__doc__)
    parser.add_argument("audio", help="input audio file")
    parser.add_argument("--model", help=f"Beat This! GGUF model ({MODEL_FILENAME} or its folder)")
    parser.add_argument("--local", action="store_true", help="also print per-window estimates")
    parser.add_argument("--json", action="store_true", help="print the estimate and beat grid as JSON")
    args = parser.parse_args(argv)

    result = estimate(args.audio, model=args.model)
    if args.json:
        json.dump(
            {
                "bpm": result.bpm,
                "tempo_bpm": result.tempo_bpm,
                "beats": list(result.beats),
                "downbeats": list(result.downbeats),
                "local": [vars(local) for local in result.local],
            },
            sys.stdout,
            indent=2,
        )
        print()
        return 0

    print(f"Song BPM: {result.bpm:.3f}")
    print(f"  {len(result.beats)} beats ({len(result.downbeats)} downbeats), {len(result.local)} local windows")
    if args.local:
        for window in result.local:
            print(f"  {window.bpm:7.3f} BPM at {window.start:.1f}-{window.end:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
