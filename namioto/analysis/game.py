# SPDX-License-Identifier: MIT
"""Singing-voice note extraction with GAME's ONNX models.

GAME (Generative Adaptive MIDI Extractor, Team OpenVPI) is a PyTorch project and does not ship ONNX
inference itself: the models are exported through `deploy.py`, and this module is a port of the
standalone `infer_onnx.py` that goes with those exports. It keeps that pipeline as it stands - slice
the waveform on silence, run the encoder, decode note boundaries with the segmenter's D3PM loop,
estimate pitches with the estimator, merge the chunks - with the file and CLI plumbing replaced by
this program's own.

The code follows GAME's MIT license; the models are a separate work under CC BY-NC-SA 4.0 and are not
shipped with the program, so a directory holding the ONNX export package (`config.json` plus
encoder/segmenter/estimator/dur2bd/bd2dur) is passed in, or pointed at with `$NAMIOTO_GAME_MODEL`.

`quantized` is monophonic and grid-bound: a note whose onset lands inside the one before it starts
where that one ended, and a note the grid leaves shorter than one cell is dropped, so what is kept is
at least one cell.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Callable, Sequence

import numpy as np

try:
    import librosa
except ImportError:  # the extractor itself only needs numpy; the file loader and pitch names do not
    librosa = None

from namioto.analysis import devices, model_store
from namioto.analysis.notes import (
    Note,
    estimate_grid_period,
    estimate_grid_phase,
    quantize_notes,
    quantized,
    save_midi,
)
from namioto.analysis.slicing import Slicer, get_rms

# the single-voiced grid helpers GAME's own CLI snaps with live in `namioto.analysis.notes`; they are
# named here again so the port keeps the names its tests and its CLI were written against
__all__ = [
    "MODEL_FILES",
    "MODEL_SIZES",
    "Note",
    "OnnxBackend",
    "asset_url",
    "collect_notes",
    "estimate_grid_period",
    "estimate_grid_phase",
    "extract",
    "is_installed",
    "main",
    "merge_notes",
    "model_dir",
    "models_root",
    "parse_args",
    "quantize_notes",
    "quantized",
    "resolve_model",
    "save_midi",
    "save_text",
]

MODEL_SIZES = ("small", "medium", "large")
# the package also holds `dur2bd`, which the run has no use for: see `extract`
MODEL_FILES = ("encoder", "segmenter", "estimator", "bd2dur")
# `cuda` keeps the CPU in the list, so a machine whose CUDA provider cannot be set up still runs
PROVIDERS = model_store.PROVIDERS
SAMPLE_FORMATS = (".wav", ".flac", ".mp3", ".aac", ".ogg")
DEFAULT_MAX_CHUNK_SECONDS = 15.0


def _size(size: str) -> str:
    """A size nobody publishes is a mistake worth raising before touching the disk."""
    if size not in MODEL_SIZES:
        raise ValueError(f"unknown model size {size!r}, expected one of {', '.join(MODEL_SIZES)}")
    return size


def asset_url(size: str) -> str:
    """Where the ONNX export package of one size is published."""
    return model_store.MODELS["game"].url((_size(size),))


def models_root() -> pathlib.Path:
    """Where the downloaded models live: the platform's data directory, not the package."""
    return model_store.path("game")


def model_dir(size: str) -> pathlib.Path:
    return model_store.path("game", _size(size))


def is_installed(size: str) -> bool:
    return model_store.installed("game", _size(size))


class OnnxBackend:
    """The ONNX modules the run needs, loaded once and driven through the pipeline they describe."""

    def __init__(self, model_dir: pathlib.Path | str, provider: str = "cpu"):
        model_store.providers(provider)  # a device nobody has is a mistake worth raising first
        self.provider = provider
        self.model_dir = pathlib.Path(model_dir)
        config_path = self.model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"{config_path} not found: point at a directory holding GAME's ONNX export package "
                "(config.json plus the five .onnx files)"
            )
        self.config = json.loads(config_path.read_text(encoding="utf8"))
        self.sr = int(self.config["samplerate"])
        self.timestep = float(self.config["timestep"])
        self.embedding_dim = int(self.config["embedding_dim"])
        self.languages = self.config.get("languages") or {}
        self.loop = bool(self.config.get("loop", False))
        self.sessions = {name: self._make_session(name) for name in MODEL_FILES}

    def _make_session(self, name: str):
        return model_store.session(self.model_dir / f"{name}.onnx", self.provider)

    def _run(self, name, feeds):
        session = self.sessions[name]
        return session.run(None, {i.name: feeds[i.name] for i in session.get_inputs()})

    def encode(self, waveforms: np.ndarray, durations: np.ndarray):
        x_seg, x_est, mask_t = self._run("encoder", {"waveform": waveforms, "duration": durations})
        return x_seg, x_est, mask_t

    def segment(self, x_seg, language, known_boundaries, prev_boundaries, t, mask_t, threshold, radius):
        feeds = {
            "x_seg": x_seg,
            "known_boundaries": known_boundaries,
            "maskT": mask_t,
            "threshold": threshold,
            "radius": radius,
        }
        if "language" in {i.name for i in self.sessions["segmenter"].get_inputs()}:
            feeds["language"] = language
        if self.loop:
            feeds["prev_boundaries"] = prev_boundaries
            feeds["t"] = t
        (boundaries,) = self._run("segmenter", feeds)
        return boundaries

    def durations_n_mask(self, boundaries, mask_t):
        return self._run("bd2dur", {"boundaries": boundaries, "maskT": mask_t})

    def estimate(self, x_est, boundaries, mask_t, mask_n, threshold):
        return self._run(
            "estimator",
            {"x_est": x_est, "boundaries": boundaries, "maskT": mask_t, "maskN": mask_n, "threshold": threshold},
        )


def collect_notes(durations, scores, presence, offset, length) -> list[Note]:
    """The notes one slice holds, from its part of the batch output."""
    notes = []
    onsets = np.concatenate(([0.0], np.cumsum(durations))).clip(max=length) + offset
    offsets = np.cumsum(durations).clip(max=length) + offset
    for onset, oset, score, valid in zip(onsets, offsets, scores, presence):  # noqa: B905
        # the estimator answers for the notes it kept, so its two arrays are the short ones
        if oset - onset <= 0 or not valid:
            continue
        notes.append((float(onset), float(oset), float(score)))
    return notes


def merge_notes(notes: Sequence[Note]) -> list[Note]:
    """Sort and remove overlaps, exactly like GAME's SaveCombinedFileCallback."""
    notes = sorted(notes, key=lambda note: (note[0], note[1], note[2]))
    last_time = 0.0
    merged = []
    for onset, oset, pitch in notes:
        onset = max(onset, last_time)
        oset = max(oset, onset)
        if oset <= onset:
            continue
        merged.append((onset, oset, pitch))
        last_time = oset
    return merged


def save_text(path: pathlib.Path, notes: Sequence[Note], file_format: str, round_pitch: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pitches = [str(round(p)) if round_pitch else f"{p:.3f}" for _, _, p in notes]
    if file_format == "txt":
        with path.open("w", encoding="utf8") as handle:
            for (onset, oset, _), pitch in zip(notes, pitches, strict=True):
                handle.write(f"{onset:.3f}\t{oset:.3f}\t{pitch}\n")
        return
    import csv

    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["onset", "offset", "pitch"])
        for (onset, oset, _), pitch in zip(notes, pitches, strict=True):
            writer.writerow([f"{onset:.3f}", f"{oset:.3f}", pitch])


def download_model(
    size: str,
    progress: Callable[[int, int], None] | None = None,
    *,
    opener: Callable[..., object] | None = None,
) -> pathlib.Path:
    """Fetch one size of the model into the data directory and unpack it."""
    return model_store.install("game", (_size(size),), progress, opener=opener)


def install_zip(archive: pathlib.Path, size: str) -> pathlib.Path:
    """Unpack a downloaded release zip into this size's directory, top-level folder and all."""
    return model_store.unpack("game", archive, (_size(size),))


def resolve_model(
    path: str | pathlib.Path | None = None,
    size: str = "small",
    *,
    download: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> pathlib.Path:
    """The directory to load the models from.

    An explicit path or `$NAMIOTO_GAME_MODEL` wins, then an already installed size, and only then a
    download of that size into the data directory; either way the directory has to hold the package.
    """
    return model_store.resolve("game", path, parts=(_size(size),), download=download, progress=progress)


def cap_chunk_lengths(chunks: Sequence[dict], sr: int, max_seconds: float) -> list[dict]:
    """Cut chunks past `max_seconds` into pieces of at most that length, keeping their time offsets.

    Silence slicing alone cannot bound a chunk: continuous singing, reverb or vocal-stem bleed can
    leave minutes without a cut, and turning silence slicing off hands over the whole file at once.
    Each forced cut lands on the quietest point (a breath or brief dip) within a few seconds before
    the length limit, rather than slicing a syllable at an exact multiple of `max_seconds`.
    """
    if max_seconds <= 0:
        raise ValueError("max_chunk_seconds must be positive")
    max_samples = max(1, round(sr * max_seconds))
    search_samples = min(max_samples // 2, round(sr * 4.0))  # look back up to 4 s, never past half a chunk
    hop = max(1, round(sr * 0.02))
    frame_length = hop * 2
    capped = []
    for chunk in chunks:
        waveform = chunk["waveform"]
        total = waveform.shape[0]
        rms = None
        start = 0
        while total - start > max_samples:
            if rms is None:
                rms = np.asarray(get_rms(waveform, frame_length=frame_length, hop_length=hop)).reshape(-1)
            lo = max(start + 1, start + max_samples - search_samples)
            hi = start + max_samples
            first_frame = min(rms.shape[0] - 1, max(0, round(lo / hop)))
            last_frame = min(rms.shape[0] - 1, max(first_frame, round(hi / hop)))
            window = rms[first_frame : last_frame + 1]
            # among equally quiet frames take the latest, so an uneventful stretch cuts near max_seconds
            tolerance = max(1e-12, float(window.min()) * 1e-3)
            quietest = np.flatnonzero(window <= window.min() + tolerance)[-1]
            cut = max(lo, min(hi, (first_frame + int(quietest)) * hop))
            capped.append({"offset": chunk["offset"] + start / sr, "waveform": waveform[start:cut]})
            start = cut
        if start < total:
            capped.append({"offset": chunk["offset"] + start / sr, "waveform": waveform[start:]})
    return capped


def _is_memory_error(error: Exception) -> bool:
    message = str(error).lower()
    return "failed to allocate memory" in message or "bfcarena" in message or "out of memory" in message


def extract(
    backend: OnnxBackend,
    path: str | pathlib.Path,
    *,
    language: str | None = None,
    batch_size: int = 4,
    max_chunk_seconds: float = DEFAULT_MAX_CHUNK_SECONDS,
    seg_threshold: float = 0.2,
    seg_radius: float = 0.02,
    est_threshold: float = 0.2,
    d3pm_t0: float = 0.0,
    d3pm_steps: int = 8,
    d3pm_ts: Sequence[float] | None = None,
    silence_slice: bool = True,
    progress: Callable[[int, int], None] | None = None,
    time_range: tuple[float, float] | None = None,
) -> list[Note]:
    """Extract the notes of one audio file as (onset, offset, pitch) in seconds.

    The audio is loaded at the sample rate the model wants and cut into chunks of at most
    `max_chunk_seconds`, which are then run through the pipeline in length-grouped batches; the
    notes of all chunks come back merged. A batch the device cannot allocate for is retried one
    chunk at a time.
    """
    if librosa is None:
        raise RuntimeError("librosa is required to load the audio and to convert pitch names")
    if language and language not in backend.languages:
        raise ValueError(f"language {language!r} is not in config.json: {', '.join(backend.languages)}")
    language_id = backend.languages.get(language, 0)
    if d3pm_ts:
        steps = [float(value) for value in d3pm_ts]
    else:
        step = (1 - d3pm_t0) / d3pm_steps
        steps = [d3pm_t0 + index * step for index in range(d3pm_steps)]
    radius = np.array(round(seg_radius / backend.timestep), dtype=np.int64)
    threshold = np.array(seg_threshold, dtype=np.float32)
    presence_threshold = np.array(est_threshold, dtype=np.float32)
    slicer = Slicer(sr=backend.sr, threshold=-40.0, min_length=1000, min_interval=200, max_sil_kept=100)

    if time_range is None:
        waveform, _ = librosa.load(path, sr=backend.sr, mono=True)
    else:
        from namioto.analysis.transcription import load_excerpt

        waveform = load_excerpt(path, time_range, backend.sr)
    if waveform.size == 0:
        return []
    raw_chunks = [{"offset": 0, "waveform": waveform}] if not silence_slice else slicer.slice(waveform)
    # similar lengths together keep a batch from padding every chunk out to its longest member
    chunks = sorted(
        cap_chunk_lengths(raw_chunks, backend.sr, max_chunk_seconds),
        key=lambda chunk: chunk["waveform"].shape[0],
    )

    def run_batch(batch: list[dict]) -> list[Note]:
        longest = max(chunk["waveform"].shape[0] for chunk in batch)
        waveforms = np.zeros((len(batch), longest), dtype=np.float32)
        durations = np.zeros((len(batch),), dtype=np.float32)
        for index, chunk in enumerate(batch):
            waveforms[index, : chunk["waveform"].shape[0]] = chunk["waveform"]
            durations[index] = chunk["waveform"].shape[0] / backend.sr
        x_seg, x_est, mask_t = backend.encode(waveforms, durations)
        # This program knows no region durations: `dur2bd` would drop the only one it is handed and
        # answer "no known boundaries" (upstream `modules/functional.py:44`), by way of an empty
        # reduction that ONNX Runtime's CUDA provider refuses to run. So the answer is written here.
        known = np.zeros_like(mask_t)
        language_batch = np.full((len(batch),), language_id, dtype=np.int64)
        if backend.loop:
            boundaries = known
            for t in steps:
                boundaries = backend.segment(
                    x_seg,
                    language_batch,
                    known,
                    boundaries,
                    np.full((len(batch),), t, dtype=np.float32),
                    mask_t,
                    threshold,
                    radius,
                )
        else:
            boundaries = backend.segment(x_seg, language_batch, known, None, None, mask_t, threshold, radius)
        chunk_durations, mask_n = backend.durations_n_mask(boundaries, mask_t)
        presence, scores = backend.estimate(x_est, boundaries, mask_t, mask_n, presence_threshold)
        found: list[Note] = []
        for index, chunk in enumerate(batch):
            found.extend(
                collect_notes(
                    chunk_durations[index],
                    scores[index],
                    presence[index],
                    chunk["offset"],
                    chunk["waveform"].shape[0] / backend.sr,
                )
            )
        return found

    notes: list[Note] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        try:
            notes.extend(run_batch(batch))
        except Exception as error:
            if not _is_memory_error(error):
                raise
            for chunk in batch:
                notes.extend(run_batch([chunk]))
        if progress is not None:
            progress(min(start + len(batch), len(chunks)), len(chunks))
    merged = merge_notes(notes)
    if time_range is None:
        return merged
    origin, end = time_range
    return [(origin + a, min(origin + b, end), p) for a, b, p in merged if origin + a < end]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="namioto-cli game",
        description="Extract the notes of a singing voice with GAME's ONNX models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("audio", nargs="?", help="audio file to extract from; leave out to only fetch a model")
    parser.add_argument("-m", "--model", type=pathlib.Path, help="directory holding the ONNX export package")
    parser.add_argument(
        "--size",
        choices=MODEL_SIZES,
        default="small",
        help="model size to use, downloaded into the data directory when it is not there yet",
    )
    parser.add_argument("-l", "--language", help="language code from config.json, if the model has any")
    parser.add_argument(
        "--device",
        choices=devices.RUN_CHOICES,
        default="cpu",
        help="run on the CPU, or on the GPU backend the settings name",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="chunks per inference batch")
    parser.add_argument(
        "--max-chunk-seconds",
        type=float,
        default=DEFAULT_MAX_CHUNK_SECONDS,
        help="longest chunk sent to the model; longer stretches are cut further to bound memory",
    )
    parser.add_argument("--seg-threshold", type=float, default=0.2, help="boundary decoding threshold")
    parser.add_argument("--seg-radius", type=float, default=0.02, help="boundary decoding radius, in seconds")
    parser.add_argument("--est-threshold", type=float, default=0.2, help="note presence threshold")
    parser.add_argument("--d3pm-t0", type=float, default=0.0, help="starting T of D3PM sampling")
    parser.add_argument("--d3pm-steps", type=int, default=8, help="number of D3PM sampling steps")
    parser.add_argument("--no-silence-slice", action="store_true", help="do not cut the audio at its silences")
    parser.add_argument("--tempo", type=float, default=120.0, help="tempo used for the grid and the MIDI file")
    parser.add_argument(
        "--quantize",
        type=int,
        choices=[1, 2, 4, 8, 16, 32],
        help="snap to a beat grid this many subdivisions per quarter note",
    )
    parser.add_argument("--quantize-fit-tempo", action="store_true", help="refine the grid period from the onsets")
    parser.add_argument("--midi", type=pathlib.Path, help="also write the notes to this MIDI file")
    parser.add_argument("--json", action="store_true", help="print the notes as JSON")
    return parser.parse_args(argv)


def report_download(done: int, total: int) -> None:
    """One line per megabyte on stderr, so a fetch does not look like a hang."""
    megabytes = done // (1 << 20)
    if megabytes != getattr(report_download, "last", -1):
        report_download.last = megabytes
        where = f" of {total // (1 << 20)}" if total else ""
        print(f"  {megabytes}{where} MB", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        model_dir = resolve_model(args.model, args.size, progress=report_download)
    except (OSError, ValueError) as error:
        print(f"No model to use: {error}", file=sys.stderr)
        return 2
    if args.audio is None:
        print(f"{args.size} model in {model_dir}")
        return 0
    backend = OnnxBackend(model_dir, provider=devices.resolve(args.device))
    notes = extract(
        backend,
        args.audio,
        language=args.language,
        batch_size=args.batch_size,
        max_chunk_seconds=args.max_chunk_seconds,
        seg_threshold=args.seg_threshold,
        seg_radius=args.seg_radius,
        est_threshold=args.est_threshold,
        d3pm_t0=args.d3pm_t0,
        d3pm_steps=args.d3pm_steps,
        silence_slice=not args.no_silence_slice,
        progress=lambda done, total: print(f"  parts {done}/{total}", file=sys.stderr),
    )
    grid = None
    if args.quantize:
        notes, unit, phase = quantized(notes, args.tempo, args.quantize, fit_tempo=args.quantize_fit_tempo)
        grid = (unit, 480 // args.quantize)
        print(f"grid {unit * 1000:.1f} ms, phase {phase * 1000:.1f} ms", file=sys.stderr)
    if args.midi:
        save_midi(args.midi, notes, args.tempo, grid=grid)
    if args.json:
        dump = {"notes": [{"onset": onset, "offset": oset, "pitch": pitch} for onset, oset, pitch in notes]}
        json.dump(dump, sys.stdout, indent=2)
        print()
    else:
        print(f"{len(notes)} notes")
        for onset, oset, pitch in notes[:20]:
            print(f"  {onset:8.3f} -> {oset:8.3f} s   {pitch:7.3f}")
        if len(notes) > 20:
            print(f"  … and {len(notes) - 20} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
