# SPDX-License-Identifier: AGPL-3.0-only
"""Forced alignment with Qwen3-ForcedAligner (ONNX): a lyric and a voice in, times out.

TIFA aligns phonemes, so the languages a host can align are the languages it wrote a G2P for.
Qwen3-ForcedAligner reads the text itself: this module runs the ONNX conversion published by
`subtitleking` (`subtitleking/qwen3-forced-aligner-0.6b-onnx`, Apache-2.0) in-process through
`onnxruntime`, with no `torch` and no `qwen_asr` package:

    model = load(checkpoint_dir, device="cpu")
    units = align(model, "vocal.wav", "きみのこえ", "Japanese")
    times = match_units(units, ["き", "み", "の", "こ", "え"])

Its sibling (`namioto.analysis.qwen_asr`) hears the words out of the audio; the aligner here puts
a time on them. One call hears at most five minutes (the model's ceiling); the caller cuts long
audio into windows and aligns a separated vocal on a mix.
"""

from __future__ import annotations

import os
import pathlib
import unicodedata
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from namioto.analysis.qwen_checkpoint import MISSING as MISSING
from namioto.analysis.qwen_checkpoint import Checkpoint
from namioto.analysis.qwen_onnx import (
    align_prompt,
    embed_prompt,
    encode_with_audio,
    fix_timestamp,
    load_waveform,
    open_model,
    run_encoder,
)

CHECKPOINT = Checkpoint(
    repo="subtitleking/qwen3-forced-aligner-0.6b-onnx",
    revision="4a4b9f8353d10e17ea5b19afe8391c390610928b",
    files=(
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
        "onnx/audio_encoder_fp16.onnx",
        "onnx/audio_encoder_fp16.onnx_data",
        "onnx/embed_tokens_q4.onnx",
        "onnx/embed_tokens_q4.onnx_data",
        "onnx/decoder_model_q4.onnx",
        "onnx/decoder_model_q4.onnx_data",
    ),
    directory="qwen3-forcedaligner-0.6b-onnx",
    modelscope_fallback=False,
)
MODEL = CHECKPOINT.repo
REVISION = CHECKPOINT.revision
FILES = CHECKPOINT.files
LANGUAGES = (
    "Chinese",
    "Japanese",
    "English",
    "Cantonese",
    "Korean",
    "French",
    "German",
    "Italian",
    "Portuguese",
    "Russian",
    "Spanish",
)
# the model's own ceiling: one call hears five minutes of audio, and the window asks for less
MAX_SECONDS = 300.0
# how far the matching may move the cursor to find a word: a different reading of one character,
# not a word that is missing altogether
MAX_SKIP = 2


class Unit(NamedTuple):
    """One thing the model put a time on: the text it read, and where it heard it."""

    text: str
    start: float
    end: float


def model_dir() -> pathlib.Path:
    """Where the ONNX weights are filed, whether or not they have been fetched yet."""
    return CHECKPOINT.model_dir()


def is_installed(directory: pathlib.Path | None = None) -> bool:
    return CHECKPOINT.is_installed(directory)


def resolve_model(
    explicit: str | pathlib.Path | None = None,
    *,
    download: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> pathlib.Path:
    """The directory to load from: an explicit one, `$NAMIOTO_QWEN_ALIGNER_MODEL`, the data folder, or a fetch."""
    chosen = explicit or os.environ.get("NAMIOTO_QWEN_ALIGNER_MODEL") or None
    return CHECKPOINT.resolve(chosen, download=download, progress=progress)


def install(progress: Callable[[int, int], None] | None = None) -> pathlib.Path:
    """Fetch the pinned revision through the endpoint in force, one snapshot into `model_dir()`."""
    return CHECKPOINT.install(progress)


def _whole(directory: pathlib.Path) -> pathlib.Path:
    return CHECKPOINT.whole(directory)


def load(directory: str | pathlib.Path, device: str = "cpu"):
    """Open the three ONNX sessions on `device` (`devices` key such as `cpu`, `cuda`, `webgpu`)."""
    return open_model(directory, device, CHECKPOINT.files)


def align(
    model,
    audio: str | pathlib.Path,
    text: str,
    language: str,
) -> list[Unit]:
    """Every unit the model put a time on, in the order it read them.

    `audio` is a path or a 16 kHz mono numpy waveform, `text` is the whole lyric of the window,
    spaces included; a language the model does not name is refused before the run.
    """
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}, expected one of {', '.join(LANGUAGES)}")
    if not text.strip():
        return []
    waveform = audio if isinstance(audio, np.ndarray) else load_waveform(audio)
    features, mel_frames = run_encoder(model, waveform)
    word_list, prompt = align_prompt(text, language)
    ids = encode_with_audio(model, prompt, mel_frames)
    emb = embed_prompt(model, ids, features)
    length = ids.shape[1]
    (logits,) = model.decoder.run(
        None,
        {
            "inputs_embeds": np.ascontiguousarray(emb, dtype=np.float32),
            "attention_mask": np.ones((1, length), dtype=np.int64),
            "position_ids": np.arange(length, dtype=np.int64)[None],
        },
    )
    timestamp_id = int(model.config.get("timestamp_token_id", 151705))
    segment_ms = int(model.config.get("timestamp_segment_time", 80))
    positions = ids[0] == timestamp_id
    bins = np.asarray(logits)[0][positions].argmax(axis=-1)
    times = fix_timestamp(bins.astype(np.int64) * segment_ms)
    units: list[Unit] = []
    for index, word in enumerate(word_list):
        start = round(float(times[index * 2]) / 1000.0, 3)
        end = round(float(times[index * 2 + 1]) / 1000.0, 3)
        units.append(Unit(word, start, end))
    return units


def normalize(text: str) -> str:
    """What the matching compares: letters and digits, with forms folded and punctuation dropped.

    The model's units and our words differ in spacing and punctuation, never in the characters
    themselves, so keeping only `isalnum()` characters is enough. Kana and kanji are letters, and a
    long vowel mark is one too, so nothing a lyric carries is lost.
    """
    return "".join(char for char in unicodedata.normalize("NFKC", text) if char.isalnum())


def match_units(units: Sequence[Unit], words: Sequence[str]) -> list[tuple[float, float] | None]:
    """The span each word was given, or None when the model read something else there.

    A word may be one unit (the usual case) or several; a unit may run past the word it started in,
    because the model's tokenizer is not our word list. The stream is consumed in order, so a word
    that does not appear where the cursor is moves the cursor over one character at a time until it
    does; a word that never appears keeps None, and the caller leaves that note's time alone rather
    than inventing one.
    """
    stream: list[tuple[str, float, float]] = [
        (char, unit.start, unit.end) for unit in units for char in normalize(unit.text)
    ]
    spans: list[tuple[float, float] | None] = []
    cursor = 0
    for word in words:
        wanted = normalize(word)
        if not wanted:
            spans.append(None)
            continue
        found = _find(stream, cursor, wanted)
        if found is None:
            spans.append(None)
            continue
        start_index, end_index = found
        spans.append((stream[start_index][1], stream[end_index][2]))
        cursor = end_index + 1
    return spans


def _find(stream: Sequence[tuple[str, float, float]], cursor: int, wanted: str) -> tuple[int, int] | None:
    """Where `wanted` sits at or after `cursor`, as the first and last index it covers.

    The search is bounded: a character the model read differently puts the cursor one or two places
    out, while a word that is genuinely absent must answer None instead of attaching the first
    distant character that happens to match.
    """
    first = cursor
    limit = min(len(stream) - len(wanted), cursor + MAX_SKIP)
    for start in range(first, limit + 1):
        if all(stream[start + offset][0] == char for offset, char in enumerate(wanted)):
            return start, start + len(wanted) - 1
    return None
