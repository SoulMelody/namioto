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
# Younicorn's per-precision merged-decoder exports (transformers.js layout, same graph family).
# Offered alongside subtitleking's Q4 builds so users with larger GPUs can pick higher-precision runs.
_YOUNICORN_REV_06 = "ef4961bd64d946eb8911877b6584d03a09a969cc"
_YOUNICORN_REV_17 = "68a6c3ebbbb162678186f15f4b4bd0f8ada5eea3"


def _younicorn_files(variant: str, *, ext_decoder: bool, embed_variant: str | None = None) -> tuple[str, ...]:
    root = ("config.json", "generation_config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json")
    emb = embed_variant or variant
    graphs = [
        f"onnx/audio_encoder_{variant}.onnx",
        f"onnx/decoder_model_merged_{variant}.onnx",
        f"onnx/embed_tokens_{emb}.onnx",
    ]
    if ext_decoder:
        graphs.insert(2, f"onnx/decoder_model_merged_{variant}.onnx_data")
    return root + tuple(graphs)


def _younicorn(
    repo: str,
    rev: str,
    variant: str,
    directory: str,
    *,
    ext_decoder: bool,
    embed_variant: str | None = None,
):
    return Checkpoint(
        repo=repo,
        revision=rev,
        files=_younicorn_files(variant, ext_decoder=ext_decoder, embed_variant=embed_variant),
        directory=directory,
        modelscope_fallback=False,
    )


CHECKPOINT_Y06_Q8 = _younicorn(
    "Younicorn/Qwen3-ASR-0.6B-ONNX",
    _YOUNICORN_REV_06,
    "q8f16",
    "younicorn-qwen3-asr-0.6b-q8f16-onnx",
    ext_decoder=False,
)
CHECKPOINT_Y06_FP16 = _younicorn(
    "Younicorn/Qwen3-ASR-0.6B-ONNX", _YOUNICORN_REV_06, "fp16", "younicorn-qwen3-asr-0.6b-fp16-onnx", ext_decoder=True
)
CHECKPOINT_Y17_Q4F16 = _younicorn(
    "Younicorn/Qwen3-ASR-1.7B-ONNX",
    _YOUNICORN_REV_17,
    "q4f16",
    "younicorn-qwen3-asr-1.7b-q4f16-onnx",
    ext_decoder=False,
)
CHECKPOINT_Y17_Q8F16 = _younicorn(
    "Younicorn/Qwen3-ASR-1.7B-ONNX", _YOUNICORN_REV_17, "q8f16", "younicorn-qwen3-asr-1.7b-q8f16-onnx", ext_decoder=True
)
CHECKPOINT_Y17_YD = _younicorn(
    "Younicorn/Qwen3-ASR-1.7B-ONNX",
    _YOUNICORN_REV_17,
    "yd-q8mf16",
    "younicorn-qwen3-asr-1.7b-yd-q8mf16-onnx",
    ext_decoder=True,
    embed_variant="fp16",
)
CHECKPOINT_Y17_FP16 = _younicorn(
    "Younicorn/Qwen3-ASR-1.7B-ONNX", _YOUNICORN_REV_17, "fp16", "younicorn-qwen3-asr-1.7b-fp16-onnx", ext_decoder=True
)

SIZES = ("0.6B", "1.7B")
ASR_MODELS = (
    "0.6B",
    "1.7B",
    "0.6B-q8f16",
    "0.6B-fp16",
    "1.7B-q4f16",
    "1.7B-q8f16",
    "1.7B-yd-q8mf16",
    "1.7B-fp16",
)
ASR_MODEL_LABELS = (
    "0.6B (Q4, default)",
    "1.7B (Q4)",
    "0.6B q8f16 (Younicorn, ~1.5 GB)",
    "0.6B FP16 (Younicorn, ~1.8 GB)",
    "1.7B q4f16 (Younicorn, ~2.2 GB)",
    "1.7B q8f16 (Younicorn, ~3.1 GB)",
    "1.7B yd-q8mf16 (Younicorn, ~2.5 GB)",
    "1.7B FP16 (Younicorn, ~4.7 GB, high-end GPU)",
)
CHECKPOINTS = {
    "0.6B": CHECKPOINT,
    "1.7B": CHECKPOINT_17,
    "0.6B-q8f16": CHECKPOINT_Y06_Q8,
    "0.6B-fp16": CHECKPOINT_Y06_FP16,
    "1.7B-q4f16": CHECKPOINT_Y17_Q4F16,
    "1.7B-q8f16": CHECKPOINT_Y17_Q8F16,
    "1.7B-yd-q8mf16": CHECKPOINT_Y17_YD,
    "1.7B-fp16": CHECKPOINT_Y17_FP16,
}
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
    """The pinned ONNX snapshot for one ASR model choice; an unknown choice is refused."""
    if size not in CHECKPOINTS:
        raise ValueError(f"unknown ASR model size {size!r}, expected one of {', '.join(CHECKPOINTS)}")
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
    """Open the three ONNX sessions on `device` (`devices` key such as `cpu`, `cuda`, `webgpu`).

    Graph variants (q4 / fp16 / q8f16 ...) are discovered from the files present in `directory`.
    """
    return open_model(directory, device)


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
