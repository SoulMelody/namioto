# SPDX-License-Identifier: AGPL-3.0-only
"""Speech recognition with Qwen3-ASR: a voice in, the words it sings out.

A lyric is normally typed, and a sung one is usually easier to correct than to write down, so the
recognition exists to fill the editor's lyric box rather than to replace it:

    model = load("Qwen/Qwen3-ASR-0.6B")
    text = recognize(model, "vocal.wav", "Japanese")

Two calls and one model, like the aligner beside it (`namioto.analysis.qwen_aligner`), which then
puts a time on the words this finds. The model answers one text for the whole file: it cuts long
audio into the chunks it can hear itself, so no windowing is done here.

The model is Apache-2.0 and ungated, but it is a torch model: `torch` and `qwen_asr` are reached only
inside `load` and `recognize`, which a spawned process calls, so opening the editor never pulls a
torch build in. Its weights are a separate work fetched on first use from the Hugging Face endpoint
the network settings name (`namioto.net.hf_endpoint`, the domestic mirror by default).
"""

from __future__ import annotations

import pathlib

from namioto.analysis.qwen_checkpoint import MISSING, Checkpoint

CHECKPOINT = Checkpoint(
    repo="Qwen/Qwen3-ASR-0.6B",
    # the revision this module was written against; a checkpoint that moved under the old one would
    # change results without a version of this program changing
    revision="5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
    # what `from_pretrained` reads: the processor's tokenizer, the weights, and the generation
    # settings the chat template needs
    files=(
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
    ),
    directory="qwen3-asr-0.6b",
)
CHECKPOINT_17 = Checkpoint(
    repo="Qwen/Qwen3-ASR-1.7B",
    revision="7278e1e70fe206f11671096ffdd38061171dd6e5",
    # 1.7B publishes its weights in two shards plus the index `from_pretrained` reads them through
    files=(
        "config.json",
        "generation_config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
    ),
    directory="qwen3-asr-1.7b",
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


def checkpoint(size: str = "0.6B") -> Checkpoint:
    """The pinned snapshot of one ASR size; a size nobody publishes is refused."""
    if size not in CHECKPOINTS:
        raise ValueError(f"unknown ASR model size {size!r}, expected one of {', '.join(SIZES)}")
    return CHECKPOINTS[size]


def model_dir(size: str = "0.6B") -> pathlib.Path:
    """Where the weights of one size are filed, whether or not they have been fetched yet."""
    return checkpoint(size).model_dir()


def is_installed(directory: pathlib.Path | None = None, size: str = "0.6B") -> bool:
    return checkpoint(size).is_installed(directory)


def resolve_model(
    explicit: str | pathlib.Path | None = None,
    *,
    size: str = "0.6B",
    progress=None,
) -> pathlib.Path:
    """The directory to load from: an explicit one, the size's own folder, or a fetch of its revision."""
    return checkpoint(size).resolve(explicit, progress=progress)


def load(directory: str | pathlib.Path, device: str = "cpu"):
    """The recognizer, on the device a run names; half precision only where it is a win."""
    try:
        import torch
        from qwen_asr import Qwen3ASRModel
    except ImportError as error:
        raise ModuleNotFoundError(MISSING) from error

    target = pathlib.Path(directory)
    for candidate in CHECKPOINTS.values():
        try:
            candidate.whole(target)
            break
        except FileNotFoundError:
            continue
    else:
        CHECKPOINT.whole(target)  # raises naming what is missing
    if device == "webgpu":
        raise ValueError("Qwen3-ASR needs CUDA or the CPU; WebGPU is an ONNX Runtime provider")
    on_gpu = device == "cuda"
    return Qwen3ASRModel.from_pretrained(
        str(target),
        dtype=torch.bfloat16 if on_gpu else torch.float32,
        device_map="cuda" if on_gpu else "cpu",
        max_inference_batch_size=1,
    )


def recognize(model, audio: str | pathlib.Path, language: str = "") -> str:
    """The words one audio file sings; an empty language lets the model identify it itself."""
    if language and language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}, expected one of {', '.join(LANGUAGES)}")
    results = model.transcribe(audio=str(audio), language=language or None)
    return str(results[0].text).strip() if results else ""
