# SPDX-License-Identifier: AGPL-3.0-only
"""Lyric alignment as the editor uses it: the run's parameters, their store, and the child entries.

Qt-free on purpose: model weights are reached only in the spawned process, which is where the
weights are fetched and `onnxruntime` or `torch` loads the model, so a crash cannot touch the GUI
and opening the editor never loads a model. Chinese and Cantonese first get global coarse word
times from OmniaSR CTC-300M and are then refined locally with OpenVPI TiFA 1.0 (official PyTorch
checkpoint and inference code, phoneme G2P via
`g2pflow`); other languages use OmniaSR CTC alone. If TiFA's PyTorch runtime or checkpoint cannot
be prepared, that run falls back to the OmniaSR CTC result.

Two jobs live here because they are the two halves of one window. `align` puts a time on words the
user already has; `recognize` writes the words themselves, for a lyric nobody has typed yet. Only
the alignment is remembered in a store: a recognized text lands in the window's box where the user
edits it, so the text that gets aligned is theirs and re-running the recognizer would only undo
their corrections.

A run is keyed by the audio its alignment reads - the separated vocal when the source is a mix, the
file itself otherwise - together with the words on the notes and the parameters that change what the
model hears. The grid is not one of them: the quantize choice and the tempo are applied where the
spans are used, so changing either re-snaps a stored run instead of aligning again.

CTC alignment runs once over the whole file (the emission pass windows internally at a flat memory
cost), so words are never lost to audio windows cut at guessed note-start times.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import traceback
from collections.abc import Sequence
from typing import Any

from namioto import params
from namioto.analysis import devices, omniasr_aligner, qwen_asr, tifa_fa
from namioto.params import Field
from namioto.utils import config_dir, data_dir, file_stamp, resolved, write_json

LANGUAGE_CODES = omniasr_aligner.LANGUAGES
# the recognizer knows more languages than the aligner, and empty is "identify it yourself"
ASR_LANGUAGE_CODES = ("", *qwen_asr.LANGUAGES)
PARAMETER_FILE = "alignment.json"
STORE_VERSION = 1

PARAMETERS: tuple[Field, ...] = (
    Field(
        "language",
        "choice",
        "Japanese",
        "Language",
        "Chinese/Cantonese refine with TiFA over OmniaSR anchors; other languages use OmniaSR CTC",
        choices=LANGUAGE_CODES,
    ),
    Field(
        "lyric_split",
        "choice",
        "characters",
        "Lyric split",
        "How the lyric box splits into units for alignment: one character each, or one whitespace word each",
        choices=("characters", "whitespace"),
        labels=("Per character", "By whitespace"),
    ),
    Field(
        "asr_language",
        "choice",
        "",
        "Recognition language",
        "Language for automatic lyric recognition; empty lets Qwen identify it",
        choices=ASR_LANGUAGE_CODES,
        labels=("Auto", *qwen_asr.LANGUAGES),
    ),
    Field(
        "asr_model",
        "choice",
        "0.6B",
        "Recognition model",
        "Qwen3-ASR GGUF model and precision for lyric recognition, run through CrispASR (ggml); "
        "Q4_K is the compact default",
        choices=qwen_asr.ASR_MODELS,
        labels=qwen_asr.ASR_MODEL_LABELS,
    ),
    Field(
        "asr_backend",
        "choice",
        "cpu",
        "Recognition backend",
        "Run lyric recognition on CPU (built in) or Vulkan GPU (fetched on first use); "
        "independent of the alignment Device below",
        choices=qwen_asr.ASR_BACKENDS,
        labels=qwen_asr.ASR_BACKEND_LABELS,
    ),
    Field(
        "device",
        "choice",
        "cpu",
        "Device",
        "Run alignment (OmniaSR/TiFA) on the CPU or the GPU device chosen in Settings; "
        "lyric recognition uses its own backend",
        choices=devices.RUN_CHOICES,
        labels=devices.RUN_LABELS,
    ),
    Field(
        "quantize",
        "choice",
        0,
        "Quantize",
        "Snap the aligned onsets to the beat grid, this many cells per quarter note",
        choices=(0, 1, 2, 4, 8, 16, 32),
        labels=("Off", "1/4", "1/8", "1/16", "1/32", "1/64", "1/128"),
    ),
    Field(
        "model_dir",
        "text",
        "",
        "Weights",
        "Custom weights folder for the active aligner (TiFA PyTorch for Chinese/Cantonese, "
        "OmniaSR ONNX otherwise); empty downloads to the data directory",
    ),
)


def default_parameters() -> dict[str, Any]:
    return params.defaults(PARAMETERS)


def coerce_parameters(values: Any) -> dict[str, Any]:
    return params.coerce_values(PARAMETERS, values)


def parameter_path() -> pathlib.Path:
    """The preferences side of the tree: the window's remembered values sit next to settings.json."""
    return config_dir(PARAMETER_FILE)


def results_root() -> pathlib.Path:
    """The data side, where the models already live: aligned spans are derived, not preferences."""
    return data_dir("alignments")


def load_parameters() -> dict[str, Any]:
    """What the window opens with: the last run's values, or the defaults for anything unreadable."""
    return params.load_values(parameter_path(), PARAMETERS)


def save_parameters(values: Any) -> pathlib.Path:
    return params.save_values(parameter_path(), PARAMETERS, values)


def audio_key(path: Any) -> str:
    return hashlib.sha1(str(resolved(path)).encode("utf-8")).hexdigest()


def run_key(path: Any, words: Sequence[str], parameters: Any) -> str:
    """What makes two runs the same one: the audio, the words, and what the model is told.

    The quantize choice is not one of them, and neither is the grid offset: a quantised run and a
    raw one are the same run, so re-snapping a stored one costs nothing.
    """
    values = coerce_parameters(parameters)
    backend_id = (
        f"tifa-pt:{tifa_fa.REVISION}:p{tifa_fa.PIPELINE_VERSION}"
        if tifa_fa.supports(values["language"])
        else omniasr_aligner.REVISION
    )
    model_dir = str(values["model_dir"] or "").strip()
    identity = {
        "audio": list(file_stamp(path)),
        "words": list(words),
        "model": backend_id,
        # custom weights change what the model computes just as a new revision does; only fold
        # them in when set so default-model runs keep their existing keys
        "model_dir": str(pathlib.Path(model_dir).expanduser().resolve()) if model_dir else "",
        "parameters": {
            item.name: values[item.name]
            for item in PARAMETERS
            if item.name not in ("quantize", "model_dir", "asr_language", "asr_model", "asr_backend")
        },
    }
    return hashlib.sha1(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def _results_path(path: Any) -> pathlib.Path:
    return results_root() / f"{audio_key(path)}.json"


def _spans(run: dict) -> list[tuple[float, float] | None] | None:
    """The spans of one stored run, or None when the record is not one that can be used."""
    spans = run.get("spans")
    if not isinstance(spans, list):
        return None
    try:
        return [None if span is None else (float(span[0]), float(span[1])) for span in spans]
    except (TypeError, ValueError, IndexError):
        return None


def load_runs(path: Any) -> dict[str, dict]:
    """Every run saved for one audio file, keyed by run key; an unreadable file means no runs.

    A file another version wrote is no runs either: what it holds came out of a pipeline that has
    since changed, and re-running the model is cheaper than trusting spans it would not produce.
    """
    try:
        data = json.loads(_results_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != STORE_VERSION:
        return {}
    runs = data.get("runs")
    if not isinstance(runs, dict):
        return {}
    return {key: run for key, run in runs.items() if isinstance(run, dict) and _spans(run) is not None}


def find_run(path: Any, words: Sequence[str], parameters: Any) -> list[tuple[float, float] | None] | None:
    """The spans an identical run already found, or None when there is no such run."""
    found = load_runs(path).get(run_key(path, words, parameters))
    return _spans(found) if found else None


def save_run(path: Any, words: Sequence[str], parameters: Any, spans) -> pathlib.Path:
    """Keep one entry per run key: running the same thing again replaces what it found last time."""
    runs = load_runs(path)
    runs[run_key(path, words, parameters)] = {
        "at": int(time.time()),
        "parameters": coerce_parameters(parameters),
        "words": list(words),
        "spans": [None if span is None else [round(float(span[0]), 4), round(float(span[1]), 4)] for span in spans],
    }
    payload = {"version": STORE_VERSION, "audio": str(resolved(path)), "runs": runs}
    return write_json(payload, _results_path(path))


def snap_onsets(spans, tempo: float, cells: int, phase: float = 0.0):
    """Put every onset on the grid, leaving each aligned end where the model put it.

    A span the grid would push past its own end is dropped rather than flipped: the note it belongs
    to then keeps the time it has, which is what a word the aligner could not place means.
    """
    unit = (60.0 / tempo) / cells
    out = []
    for span in spans:
        if span is None:
            out.append(None)
            continue
        start, end = span
        snapped = unit * round((start - phase) / unit) + phase
        out.append(None if snapped >= end else (snapped, end))
    return out


def align(path: str, words: Sequence[str], starts: Sequence[float], parameters: dict, queue) -> None:
    """Align one audio file's words, reporting through `queue`: a spawned process's whole job.

    Neither backend blindly cuts audio by note starts (`starts` is only a fallback anchor hint):
    OmniaSR CTC aligns the whole file in one global pass (used alone for non-Chinese/Cantonese and
    as coarse anchors for TiFA); TiFA then refines each word inside tight windows around those
    rough anchor times.
    """
    values = coerce_parameters(parameters)
    try:
        try:
            found = _run_alignment(path, words, values, queue, starts=starts)
            placed = sum(1 for span in found if span is not None)
            queue.put(("log", f"{placed} of {len(words)} words placed"))
            queue.put(("done", found))
        except ModuleNotFoundError:
            # the traceback alone would not say what to do, so the window gets the sentence first
            queue.put(("log", omniasr_aligner.MISSING))
            raise
    except Exception:  # the child must report a crash rather than take the queue down with it
        queue.put(("error", traceback.format_exc()))


def _run_alignment(
    path: str, words: Sequence[str], values: dict, queue, starts: Sequence[float] | None = None
) -> list[tuple[float, float] | None]:
    """Route Chinese/Cantonese to TiFA refined over OmniaSR coarse anchors; others to OmniaSR."""
    import gc

    language = values["language"]
    device = devices.resolve(values["device"])
    if tifa_fa.supports(language):
        coarse: list[tuple[float, float] | None] | None = None
        try:
            queue.put(("log", f"OmniaSR CTC coarse anchors, {language}"))
            omni_folder = omniasr_aligner.resolve_model(
                values["model_dir"] or None,
                progress=lambda done, total: queue.put(("progress", "weights", done, total)),
            )
            omni_model = omniasr_aligner.load(omni_folder, device=device)
            coarse = _align_song(omni_model, path, words, language, queue)
            del omni_model
            gc.collect()
        except Exception as error:  # coarse anchors are an aid; TiFA can still run without them
            queue.put(("log", f"OmniaSR coarse pass skipped ({type(error).__name__}: {error})"))
        try:
            queue.put(("log", f"TiFA 1.0 official PyTorch refinement, {language}"))
            folder = tifa_fa.resolve_model(
                values["model_dir"] or None,
                progress=lambda done, total: queue.put(("progress", "weights", done, total)),
            )
            queue.put(("log", f"weights at {folder}"))
            model = tifa_fa.load(folder, device=device)
        except (ImportError, FileNotFoundError, OSError) as error:
            queue.put(("log", f"TiFA PyTorch unavailable ({error}); falling back to OmniaSR CTC"))
            if coarse is not None:
                return coarse
        else:
            if coarse is None and starts and len(starts) >= 2 and starts[-1] > starts[0]:
                coarse = _anchors_from_note_starts(words, starts)
            return tifa_fa.align_song(model, path, list(words), language, queue, anchors=coarse)
    queue.put(("log", f"OmniaSR CTC-300M (ONNX), {language}"))
    folder = omniasr_aligner.resolve_model(
        values["model_dir"] or None,
        progress=lambda done, total: queue.put(("progress", "weights", done, total)),
    )
    queue.put(("log", f"weights at {folder}"))
    model = omniasr_aligner.load(folder, device=device)
    return _align_song(model, path, words, language, queue)


def _anchors_from_note_starts(words: Sequence[str], starts: Sequence[float]) -> list[tuple[float, float] | None]:
    """Fallback coarse spans evenly spread between the first and last note start."""
    first, last = float(starts[0]), float(starts[-1])
    step = (last - first) / max(1, len(words))
    return [(first + i * step, first + (i + 0.8) * step) for i in range(len(words))]


def _align_song(model, path: str, words, language: str, queue) -> list[tuple[float, float] | None]:
    """One global CTC alignment over `words` against the whole file, mapped back per input word."""
    if not words:
        return []
    queue.put(("progress", "chunks", 0, 1))
    try:
        units = omniasr_aligner.align(model, path, " ".join(words), language)
    except ValueError as error:
        queue.put(("log", str(error)))
        queue.put(("progress", "chunks", 1, 1))
        return [None] * len(words)
    queue.put(("progress", "chunks", 1, 1))
    found: list[tuple[float, float] | None] = []
    for span in omniasr_aligner.match_units(units, words):
        if span is None or span[1] <= span[0]:
            found.append(None)
        else:
            found.append(span)
    return found


def recognize(path: str, parameters: dict, channel) -> None:
    """Recognize the lyric in a spawned process and report text or a traceback through `channel`."""
    values = coerce_parameters(parameters)
    try:
        model = None
        try:
            spec = qwen_asr.checkpoint(values["asr_model"])
            backend = values["asr_backend"]
            channel.put(("log", f"{spec.repo} (CrispASR {backend}), {values['asr_language'] or 'auto'}"))
            folder = qwen_asr.resolve_model(
                size=values["asr_model"],
                progress=lambda done, total: channel.put(("progress", "weights", done, total)),
            )
            channel.put(("log", f"weights at {folder}"))
            model = qwen_asr.load(
                folder,
                backend=backend,
                progress=lambda done, total: channel.put(("progress", "runtime", done, total)),
            )
            channel.put(("progress", "recognizing", 0, 0))
            text = qwen_asr.recognize(model, path, values["asr_language"])
            channel.put(("log", f"{len(text)} characters recognized"))
            channel.put(("done", text))
        except ModuleNotFoundError:
            channel.put(("log", qwen_asr.MISSING))
            raise
        finally:
            if model is not None:
                model.close()
    except Exception:  # the child must report a crash rather than take the queue down with it
        channel.put(("error", traceback.format_exc()))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="namioto-cli align",
        description="Put a time on every lyric word with TiFA (Chinese/Cantonese) or OmniaSR CTC (other languages).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("audio", help="audio file to align against; a separated vocal works best")
    parser.add_argument(
        "--words",
        required=True,
        help="the words to place, one per note, separated by spaces (quote the whole list)",
    )
    parser.add_argument("--language", choices=LANGUAGE_CODES, default="Japanese", help="language of the lyric")
    parser.add_argument("--device", choices=devices.RUN_CHOICES, default="cpu", help="where the model runs")
    parser.add_argument("--model", type=pathlib.Path, help="directory holding the active aligner's checkpoint")
    parser.add_argument("--json", action="store_true", help="print the spans as JSON")
    return parser.parse_args(argv)


def report_download(done: int, total: int) -> None:
    """One line per file, so a fetch does not look like a hang."""
    print(f"  {done}/{total} files", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    words = args.words.split()
    if not words:
        print("No words to align", file=sys.stderr)
        return 2
    parameters = coerce_parameters(
        {
            "language": args.language,
            "device": args.device,
            "model_dir": str(args.model) if args.model else "",
        }
    )
    try:
        found = _run_alignment(args.audio, words, parameters, _SilentQueue())
    except (OSError, ImportError, ValueError) as error:
        print(f"No weights to use: {error}", file=sys.stderr)
        return 2
    if args.json:
        payload = {
            "words": words,
            "spans": [None if span is None else {"onset": span[0], "offset": span[1]} for span in found],
        }
        json.dump(payload, sys.stdout, indent=2)
        print()
    else:
        placed = sum(1 for span in found if span is not None)
        print(f"{placed} of {len(words)} words placed")
        for word, span in zip(words, found, strict=True):
            print(f"  {word:12} {'—' if span is None else f'{span[0]:8.3f} -> {span[1]:8.3f} s'}")
    return 0


class _SilentQueue:
    """A queue-shaped sink, so the CLI can call the same worker the child does."""

    def put(self, _message) -> None:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
