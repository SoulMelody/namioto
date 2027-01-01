# SPDX-License-Identifier: AGPL-3.0-only
"""Tempo (BPM) estimation with DeepRhythm in ONNX form, using ONNX Runtime only.

The model is the end-to-end export published at `Sg4Dylan/DeepRhythm-ONNX` on Hugging Face: it takes
8-second 22050 Hz mono PCM windows straight to 256 class probabilities (class k is 30 + k BPM), so no
PyTorch or HCQM front end is needed. The weights are not shipped; they are fetched through `namioto.net`
from the Hugging Face endpoint in the network settings on first use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import librosa
import numpy as np

from namioto import net
from namioto.analysis import model_store
from namioto.utils import data_dir

if TYPE_CHECKING:
    from namioto.analysis.tempo import TempoEstimate

SAMPLE_RATE = 22050
WINDOW_SECONDS = 8.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
BPM_OFFSET = 30

MODEL_ENV = "NAMIOTO_DEEPRHYTHM_MODEL"
MODEL_REPO = "Sg4Dylan/DeepRhythm-ONNX"
MODEL_REVISION = "22181d6a61198ff090d4ec5224c68c505f144bd1"
MODEL_FILENAME = "deeprhythm_slim.onnx"
MODEL_SIZE = 96985687
MODEL_SHA256 = "ffd68f9e89b1cdc0ff4ee75932893687ec87c1a11e001cb885f0222964e02c47"


def model_dir() -> Path:
    """Where the downloaded graph is filed in the data directory."""
    return data_dir("models", "deeprhythm")


def _candidate_path(value: str | Path) -> Path:
    path = Path(value)
    return path / MODEL_FILENAME if path.is_dir() else path


def _verify(path: Path) -> Path:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        path.unlink(missing_ok=True)
        raise OSError(f"{path} failed SHA-256 verification (expected {MODEL_SHA256}); removed it")
    return path


def default_model_path(
    model: str | Path | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """The DeepRhythm ONNX graph, downloaded from Hugging Face on first use when not installed.

    An explicit `model` (file or folder holding it) wins, then `$NAMIOTO_DEEPRHYTHM_MODEL`, then the
    copy in the data directory. An explicit path that does not exist is an error rather than a reason
    to fetch a different file.
    """
    explicit = model or os.environ.get(MODEL_ENV) or None
    if explicit is not None:
        path = _candidate_path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"no DeepRhythm ONNX model at {path}")
        return path

    target = model_dir() / MODEL_FILENAME
    if target.is_file() and target.stat().st_size == MODEL_SIZE:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    net.download_file(
        net.hf_url(MODEL_REPO, MODEL_REVISION, MODEL_FILENAME),
        target,
        expected_size=MODEL_SIZE,
        label=f"{MODEL_REPO} {MODEL_FILENAME}",
        progress=progress,
    )
    return _verify(target)


def split_clips(audio: np.ndarray) -> list[np.ndarray]:
    """Non-overlapping 8-second windows, matching DeepRhythm's own `split_audio` (tail remainder dropped)."""
    if len(audio) < WINDOW_SAMPLES:
        raise ValueError(
            f"Audio too short: DeepRhythm needs at least {WINDOW_SECONDS:.0f} s of audio, "
            f"got {len(audio) / SAMPLE_RATE:.1f} s"
        )
    return [audio[i : i + WINDOW_SAMPLES] for i in range(0, len(audio) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES)]


@lru_cache(maxsize=4)
def _session(model_path: str, provider: str):
    return model_store.session(model_path, provider)


def estimate_array(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    model: str | Path | None = None,
    provider: str = "cpu",
) -> TempoEstimate:
    # Imported here, not at module top: `tempo` backs the `tempocnn` CLI command, and `namioto-cli
    # deeprhythm --help` must not load another command's engine (nor onnxruntime) with it.
    from namioto.analysis.tempo import LocalTempo, TempoEstimate

    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    audio = np.asarray(audio, dtype=np.float32)
    clips = split_clips(audio)

    session = _session(str(default_model_path(model)), provider)
    input_name = session.get_inputs()[0].name
    # Although the export declares a dynamic batch axis, its internal reshape is traced at batch 1,
    # so clips have to go through one at a time (~30 ms per clip on CPU).
    predictions = np.concatenate(
        [session.run(None, {input_name: np.ascontiguousarray(clip[None])})[0] for clip in clips]
    )

    bpm = predictions.argmax(axis=1) + BPM_OFFSET
    probability = predictions.max(axis=1)
    local = tuple(
        LocalTempo(i * WINDOW_SECONDS, (i + 1) * WINDOW_SECONDS, int(value), float(prob))
        for i, (value, prob) in enumerate(zip(bpm, probability, strict=True))
    )
    # Upstream averages the softmax probabilities over clips and takes the winning class.
    global_bpm = float(predictions.mean(axis=0).argmax() + BPM_OFFSET)
    return TempoEstimate(global_bpm, local)


def estimate(
    path: str | Path,
    *,
    model: str | Path | None = None,
    provider: str = "cpu",
) -> TempoEstimate:
    audio, sample_rate = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return estimate_array(audio, sample_rate, model=model, provider=provider)


def main(argv: list[str] | None = None) -> int:
    from namioto.analysis import devices

    parser = argparse.ArgumentParser(prog="namioto-cli deeprhythm", description=__doc__)
    parser.add_argument("audio", help="input audio file")
    parser.add_argument("--model", help=f"DeepRhythm ONNX model ({MODEL_FILENAME} or its folder)")
    parser.add_argument(
        "--device",
        choices=devices.RUN_CHOICES,
        default="cpu",
        help="run on the CPU, or on the GPU backend the settings name",
    )
    parser.add_argument("--local", action="store_true", help="also print per-window estimates")
    parser.add_argument("--json", action="store_true", help="print the estimate as JSON")
    args = parser.parse_args(argv)

    result = estimate(args.audio, model=args.model, provider=devices.resolve(args.device))

    if args.json:
        json.dump(
            {
                "bpm": result.bpm,
                "local": [vars(local) for local in result.local],
                "segments": [vars(segment) for segment in result.segments()],
            },
            sys.stdout,
            indent=2,
        )
        print()
        return 0

    print(f"Song BPM: {result.bpm:g}")
    if args.local:
        for local in result.local:
            print(f"  {local.bpm} BPM (probability {local.probability:.4f}) at {local.center:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
