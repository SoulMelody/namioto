# SPDX-License-Identifier: AGPL-3.0-only
"""Speech recognition with Qwen3-ASR: a voice in, the words it sings out, via ONNX Runtime.

Runs `subtitleking/qwen3-asr-0.6b-onnx` and `subtitleking/qwen3-asr-1.7b-onnx` (Apache-2.0,
quantized conversions of Qwen's checkpoints) in-process through `onnxruntime` — no `torch`,
no `qwen_asr` package, and none of `qwen_asr`'s Gradio/Flask server dependencies:

    model = load(checkpoint_dir, device="cpu")
    text = recognize(model, "vocal.wav", "Japanese")

Two specs are offered (`0.6B` and `1.7B`), filed in separate directories under `models/` so
both can be installed side by side. Weights are fetched from the Hugging Face endpoint the
network settings name (`namioto.net.hf_endpoint`) on first use.
"""

from __future__ import annotations

import pathlib

from namioto.analysis.qwen_checkpoint import MISSING as MISSING
from namioto.analysis.qwen_checkpoint import Checkpoint
from namioto.analysis.qwen_onnx import (
    clean_asr_text,
    decode_text,
    embed_prompt,
    encode_with_audio,
    greedy_generate,
    load_waveform,
    open_model,
    run_encoder,
    split_asr_audio,
)

_ONNX_FILES = (
    "onnx/audio_encoder_fp16.onnx",
    "onnx/audio_encoder_fp16.onnx_data",
    "onnx/embed_tokens_q4.onnx",
    "onnx/embed_tokens_q4.onnx_data",
    "onnx/decoder_model_merged_q4.onnx",
    "onnx/decoder_model_merged_q4.onnx_data",
)
_ROOT_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
)

CHECKPOINT = Checkpoint(
    repo="subtitleking/qwen3-asr-0.6b-onnx",
    revision="af89d4eb7c69249a1f4e57a3d685749d3063022c",
    files=_ROOT_FILES + _ONNX_FILES,
    directory="qwen3-asr-0.6b-onnx",
    modelscope_fallback=False,
)
CHECKPOINT_17 = Checkpoint(
    repo="subtitleking/qwen3-asr-1.7b-onnx",
    revision="cbad726153408b39dd655305a6ca4a382b83dcf7",
    files=_ROOT_FILES + _ONNX_FILES,
    directory="qwen3-asr-1.7b-onnx",
    modelscope_fallback=False,
)
SIZES = ("0.6B", "1.7B")
CHECKPOINTS = {"0.6B": CHECKPOINT, "1.7B": CHECKPOINT_17}
MODEL = CHECKPOINT.repo
REVISION = CHECKPOINT.revision
# what the model calls each language; empty is not one of them, and means "identify it yourself"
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
_PROMPT_TEMPLATE = (
    "<|im_start|>system\n<|im_end|>\n"
    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\n"
)


def checkpoint(size: str = "0.6B") -> Checkpoint:
    """The pinned ONNX snapshot of one ASR size; a size nobody publishes is refused."""
    if size not in CHECKPOINTS:
        raise ValueError(f"unknown ASR model size {size!r}, expected one of {', '.join(SIZES)}")
    return CHECKPOINTS[size]


def model_dir(size: str = "0.6B") -> pathlib.Path:
    """Where the ONNX weights of one size are filed, whether or not they have been fetched yet."""
    return checkpoint(size).model_dir()


def is_installed(directory: pathlib.Path | None = None, size: str = "0.6B") -> bool:
    return checkpoint(size).is_installed(directory)


def resolve_model(
    explicit: str | pathlib.Path | None = None,
    *,
    size: str = "0.6B",
    download: bool = True,
    progress=None,
) -> pathlib.Path:
    """The directory to load from: an explicit one, the size's own folder, or a fetch of its revision."""
    return checkpoint(size).resolve(explicit, download=download, progress=progress)


def load(directory: str | pathlib.Path, device: str = "cpu"):
    """Open the three ONNX sessions on `device` (`devices` key such as `cpu`, `cuda`, `webgpu`)."""
    return open_model(directory, device, CHECKPOINT.files)


def recognize(model, audio: str | pathlib.Path, language: str = "") -> str:
    """The words one audio file sings; an empty language lets the model identify it itself."""
    if language and language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}, expected one of {', '.join(LANGUAGES)}")
    waveform = load_waveform(audio)
    pieces = []
    for chunk in split_asr_audio(waveform):
        features, mel_frames = run_encoder(model, chunk)
        prompt = _PROMPT_TEMPLATE + (f"language {language}<asr_text>" if language else "")
        ids = encode_with_audio(model, prompt, mel_frames)
        emb = embed_prompt(model, ids, features)
        generated = greedy_generate(model, emb)
        pieces.append(clean_asr_text(decode_text(model, generated), language))
    return "".join(pieces).strip()
