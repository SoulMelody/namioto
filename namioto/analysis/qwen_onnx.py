# SPDX-License-Identifier: Apache-2.0
"""Shared ONNX Runtime plumbing for the subtitleking Qwen3-ASR / ForcedAligner graphs.

The graphs come from `subtitleking/qwen3-asr-*-onnx` and
`subtitleking/qwen3-forced-aligner-0.6b-onnx` (Apache-2.0, converted from Qwen's checkpoints):
an fp16-weight audio encoder taking fp32 log-mel, a 4-bit `embed_tokens` lookup, and a 4-bit
decoder (`decoder_model_merged_q4` with a KV cache for ASR). Preprocessing and prompt/post-processing rules follow
Qwen's Apache-2.0 `qwen_asr` package so results stay comparable to the PyTorch checkpoints,
without importing `torch` or `qwen_asr`.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

import numpy as np

from namioto.analysis import model_store
from namioto.analysis.qwen_checkpoint import MISSING

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128
AUDIO_TOKEN = "<|audio_pad|>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD_ID = 151676
DEFAULT_EOS_IDS = (151643, 151645)
MAX_NEW_TOKENS = 512
# 60 s keeps a CPU prefill's attention matrix modest while the low-energy cut avoids mid-word cuts
MAX_ASR_CHUNK_SECONDS = 60.0
MIN_ASR_CHUNK_SECONDS = 0.5

_MEL_FILTERS: np.ndarray | None = None


def mel_filters() -> np.ndarray:
    """Whisper's 128-band Slaney mel bank (`htk=False`, `norm='slaney'`), computed once."""
    global _MEL_FILTERS
    if _MEL_FILTERS is None:
        import librosa

        _MEL_FILTERS = np.asarray(
            librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, htk=False, norm="slaney"),
            dtype=np.float32,
        )
    return _MEL_FILTERS


def log_mel(waveform: np.ndarray) -> np.ndarray:
    """`[1, 128, frames]` fp32 Whisper log-mel matching `WhisperFeatureExtractor` (3.7e-6 tolerance)."""
    import librosa

    spec = (
        np.abs(
            librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH, window="hann", center=True, pad_mode="reflect")
        )
        ** 2
    )
    # WhisperFeatureExtractor drops the final STFT frame (`[:, :-1]`)
    power = np.asarray(spec[:, :-1], dtype=np.float32)
    mel = mel_filters() @ power
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    out = ((log_spec + 4.0) / 4.0).astype(np.float32)
    return out[np.newaxis, :, :]


def audio_token_count(mel_frames: int) -> int:
    """How many `<|audio_pad|>` tokens Qwen's encoder emits for `mel_frames` mel frames."""
    leave = mel_frames % 100
    feat = (leave - 1) // 2 + 1
    out = ((feat - 1) // 2 + 1 - 1) // 2 + 1
    return int(out + (mel_frames // 100) * 13)


def load_waveform(audio: str | pathlib.Path) -> np.ndarray:
    """Mono 16 kHz float32 audio in [-1, 1] (peak-normalized only when a peak exceeds 1)."""
    import librosa

    wav, _ = librosa.load(str(audio), sr=SAMPLE_RATE, mono=True)
    wav = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


@dataclass
class OnnxQwenModel:
    """One loaded ONNX model: its three sessions, tokenizer and generation settings."""

    directory: pathlib.Path
    device: str
    tokenizer: object
    config: dict
    eos_ids: tuple[int, ...]
    encoder: object
    embed: object
    decoder: object

    @property
    def decoder_dtype(self):
        for item in self.decoder.get_inputs():
            if item.name == "past_key_values.0.key":
                return np.float16 if item.type == "tensor(float16)" else np.float32
        return np.float32


def _compiled_tokenizer(tokenizer):
    """A tokenizer exposing `.encode(...)` and `.decode(...)`.

    tokenizers 1.0 turned `Tokenizer` into an uncompiled component spec (`compile()` returns the
    runnable `CompiledTokenizer`, which has `encode`); tokenizers 0.x `Tokenizer` has no `compile`.
    """
    if hasattr(tokenizer, "encode"):
        return tokenizer
    if hasattr(tokenizer, "compile"):
        return tokenizer.compile()
    return tokenizer


def session_device(device: str) -> str:
    """The runtime device for the Q4 autoregressive ASR stack.

    DirectML (onnxruntime-windowsml) mispredicts the `decoder_model_merged_q4` numerics badly enough
    (logit cosine similarity ~0.95 against CPU) to derail greedy decoding into gibberish, and mixing
    DirectML encoder sessions with CPU decoder sessions is unstable. Run the whole model on CPU there;
    GAME and other non-quantized ONNX graphs still use DirectML.
    """
    return "cpu" if device == "directml" else device


def _pick_component(onnx_dir: pathlib.Path, component: str, order: tuple[str, ...]) -> pathlib.Path:
    for tag in order:
        candidate = onnx_dir / f"{component}_{tag}.onnx"
        if candidate.is_file():
            return candidate
    found = sorted(onnx_dir.glob(f"{component}_*.onnx"))
    if found:
        return found[0]
    raise FileNotFoundError(f"no {component}_*.onnx graph in {onnx_dir}")


def open_model(directory: str | pathlib.Path, device: str, required_files: tuple[str, ...] = ()) -> OnnxQwenModel:
    """Open the three ORT sessions for `device` (a `devices` key such as `cpu`, `cuda`, `webgpu`)."""
    device = session_device(device)
    try:
        import onnxruntime  # noqa: F401
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ModuleNotFoundError(MISSING) from error

    target = pathlib.Path(directory)
    core_files = ("config.json", "tokenizer.json")
    check = required_files or core_files
    missing = [name for name in check if not (target / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{target} is not a complete ONNX checkpoint: missing {', '.join(missing)}")
    config = json.loads((target / "config.json").read_text(encoding="utf-8"))
    gen_path = target / "generation_config.json"
    gen_config = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
    eos = gen_config.get("eos_token_id", DEFAULT_EOS_IDS)
    eos_ids = tuple(int(x) for x in (eos if isinstance(eos, list) else [eos]))
    onnx_dir = target / "onnx"
    encoder_path = _pick_component(onnx_dir, "audio_encoder", ("fp16", "yd-q8mf16", "q8f16", "q4f16", "q4"))
    embed_path = _pick_component(onnx_dir, "embed_tokens", ("q4", "fp16", "q8f16", "q4f16"))
    decoder_path = _pick_component(onnx_dir, "decoder_model_merged", ("q4", "yd-q8mf16", "q8f16", "q4f16", "fp16"))
    if decoder_path is None:  # subtitleking layout without merged names
        decoder_path = _pick_component(onnx_dir, "decoder_model", ("q4",))
    return OnnxQwenModel(
        directory=target,
        device=device,
        tokenizer=_compiled_tokenizer(Tokenizer.from_file(str(target / "tokenizer.json"))),
        config=config,
        eos_ids=eos_ids,
        encoder=model_store.session(encoder_path, device),
        embed=model_store.session(embed_path, device),
        decoder=model_store.session(decoder_path, device),
    )


def encode_text(model: OnnxQwenModel, text: str) -> list[int]:
    return list(model.tokenizer.encode(text, add_special_tokens=False).ids)


def decode_text(model: OnnxQwenModel, ids: list[int]) -> str:
    return str(model.tokenizer.decode(ids, skip_special_tokens=True))


def encode_with_audio(model: OnnxQwenModel, prompt: str, mel_frames: int) -> np.ndarray:
    """Expand the single `<|audio_pad|>` placeholder to the encoder's audio token count and tokenize."""
    count = mel_frames or audio_token_count(mel_frames)
    expanded = prompt.replace(AUDIO_TOKEN, AUDIO_TOKEN * count, 1)
    return np.asarray([encode_text(model, expanded)], dtype=np.int64)


def run_encoder(model: OnnxQwenModel, waveform: np.ndarray) -> tuple[np.ndarray, int]:
    """Run the audio encoder; returns (`[N, hidden]` fp32 features, encoder feature token count N)."""
    mel = log_mel(waveform)
    feeds = {"input_features": np.ascontiguousarray(mel, dtype=np.float32)}
    encoder_inputs = {item.name: item.type for item in model.encoder.get_inputs()}
    if "input_features_mask" in encoder_inputs:  # Younicorn exports take an int64 frame mask
        dtype = np.int64 if encoder_inputs["input_features_mask"] == "tensor(int64)" else np.float32
        feeds["input_features_mask"] = np.ones((1, mel.shape[2]), dtype=dtype)
    (features,) = model.encoder.run(None, feeds)
    features = np.asarray(features, dtype=np.float32).reshape(-1, features.shape[-1])
    # return the actual feature token count so the prompt's <audio_pad> span matches this encoder's output
    return features, features.shape[0]


def embed_prompt(model: OnnxQwenModel, input_ids: np.ndarray, audio_features: np.ndarray) -> np.ndarray:
    """Embed the prompt and splice the audio features over its `<|audio_pad|>` positions."""
    ids = np.asarray(input_ids, dtype=np.int64)
    (emb,) = model.embed.run(None, {"input_ids": ids})
    emb = np.array(emb, dtype=np.float32, copy=True)
    mask = ids[0] == AUDIO_PAD_ID
    count = int(mask.sum())
    if count != audio_features.shape[0]:
        raise ValueError(f"prompt has {count} audio tokens, encoder produced {audio_features.shape[0]}")
    emb[0, mask] = audio_features
    return emb


def greedy_generate(model: OnnxQwenModel, prompt_emb: np.ndarray, max_new_tokens: int = MAX_NEW_TOKENS) -> list[int]:
    """Greedy autoregressive decoding through the merged decoder's KV cache (any layer count)."""
    decoder_inputs = {item.name: item.type for item in model.decoder.get_inputs()}
    out_names = [o.name for o in model.decoder.get_outputs()]
    num_layers = sum(1 for name in decoder_inputs if name.startswith("past_key_values.") and name.endswith(".key"))
    kv_outputs = [
        out_names.index(f"present.{layer}.{kind}") for layer in range(num_layers) for kind in ("key", "value")
    ]
    kv_inputs = [f"past_key_values.{layer}.{kind}" for layer in range(num_layers) for kind in ("key", "value")]
    kv_dtype = model.decoder_dtype
    mask_type = decoder_inputs.get("attention_mask", "tensor(int64)")
    mask_dtype = np.int64 if mask_type == "tensor(int64)" else np.float32
    has_keep = "num_logits_to_keep" in decoder_inputs
    cache: list[np.ndarray] | None = None
    past_len = 0
    generated: list[int] = []
    cur = prompt_emb
    for _step in range(max_new_tokens):
        length = cur.shape[1]
        total = past_len + length
        feeds: dict[str, np.ndarray] = {
            "inputs_embeds": np.ascontiguousarray(cur, dtype=np.float32),
            "attention_mask": np.ones((1, total), dtype=mask_dtype),
            "position_ids": np.arange(past_len, total, dtype=np.int64)[None],
        }
        if has_keep:
            feeds["num_logits_to_keep"] = np.array(1, dtype=np.int64)
        for index, name in enumerate(kv_inputs):
            feeds[name] = cache[index] if cache is not None else np.zeros((1, 8, 0, 128), dtype=kv_dtype)
        out = model.decoder.run(None, feeds)
        token = int(np.argmax(np.asarray(out[0])[0, -1]))
        cache = [np.asarray(out[index], dtype=kv_dtype) for index in kv_outputs]
        past_len = total
        if token in model.eos_ids:
            break
        generated.append(token)
        cur = embed_one(model, token)
    return generated


def embed_one(model: OnnxQwenModel, token_id: int) -> np.ndarray:
    (emb,) = model.embed.run(None, {"input_ids": np.array([[token_id]], dtype=np.int64)})
    return np.asarray(emb, dtype=np.float32)


# --- ASR output cleanup (ported from Qwen's Apache-2.0 `qwen_asr.inference.utils`) ---


def fix_repetitions(text: str, threshold: int = 20) -> str:
    """Collapse extreme character or phrase loops a quantized decoder can fall into."""

    def fix_char_repeats(s: str, thresh: int) -> str:
        res: list[str] = []
        i = 0
        n = len(s)
        while i < n:
            count = 1
            while i + count < n and s[i + count] == s[i]:
                count += 1
            res.append(s[i] if count > thresh else s[i : i + count])
            i += count
        return "".join(res)

    def fix_pattern_repeats(s: str, thresh: int, max_len: int = 20) -> str:
        n = len(s)
        min_repeat = thresh * 2
        if n < min_repeat:
            return s
        i = 0
        result: list[str] = []
        found = False
        while i <= n - min_repeat:
            for k in range(1, max_len + 1):
                if i + k * thresh > n:
                    break
                pattern = s[i : i + k]
                if all(s[i + rep * k : i + (rep + 1) * k] == pattern for rep in range(1, thresh)):
                    total = thresh
                    end = i + thresh * k
                    while end + k <= n and s[end : end + k] == pattern:
                        total += 1
                        end += k
                    result.append(pattern)
                    result.append(fix_pattern_repeats(s[end:], thresh, max_len))
                    i = n
                    found = True
                    break
            if found:
                break
            result.append(s[i])
            i += 1
        if not found:
            result.append(s[i:])
        return "".join(result)

    return fix_pattern_repeats(fix_char_repeats(text.strip(), threshold), threshold)


def clean_asr_text(raw: str, language: str = "") -> str:
    """Extract the lyric text from a raw generation, given the forced language (if any)."""
    s = fix_repetitions(str(raw or "").strip())
    if not s:
        return ""
    if language:
        return s
    tag = "<asr_text>"
    if tag not in s:
        return s
    meta, text = s.split(tag, 1)
    if "language none" in meta.lower() and not text.strip():
        return ""
    return text.strip()


def split_asr_audio(waveform: np.ndarray, max_seconds: float = MAX_ASR_CHUNK_SECONDS) -> list[np.ndarray]:
    """Cut very long audio into <= `max_seconds` pieces at the quietest point near the boundary."""
    sr = SAMPLE_RATE
    max_samples = int(max_seconds * sr)
    if waveform.shape[0] <= max_samples:
        return [waveform]
    search = int(4.0 * sr)
    win = int(0.1 * sr)
    pieces: list[np.ndarray] = []
    start = 0
    while waveform.shape[0] - start > max_samples:
        cut = start + max_samples
        lo = max(start, cut - search)
        hi = min(waveform.shape[0], cut + search)
        segment = np.abs(waveform[lo:hi])
        if segment.size <= win:
            boundary = cut
        else:
            sums = np.convolve(segment, np.ones(win, dtype=np.float32), mode="valid")
            boundary = lo + int(np.argmin(sums)) + win // 2
        boundary = max(boundary, start + 1)
        pieces.append(waveform[start:boundary])
        start = boundary
    tail = waveform[start:]
    min_samples = int(MIN_ASR_CHUNK_SECONDS * sr)
    if tail.size and tail.shape[0] < min_samples and pieces:
        pieces[-1] = np.concatenate([pieces[-1], tail])
    elif tail.size:
        pieces.append(np.pad(tail, (0, max(0, min_samples - tail.shape[0]))))
    return pieces
