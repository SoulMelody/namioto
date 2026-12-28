# SPDX-License-Identifier: Apache-2.0
"""Shared ONNX Runtime plumbing for the subtitleking Qwen3-ASR / ForcedAligner graphs.

The graphs come from `subtitleking/qwen3-asr-*-onnx` and
`subtitleking/qwen3-forced-aligner-0.6b-onnx` (Apache-2.0, converted from Qwen's checkpoints):
an fp16-weight audio encoder taking fp32 log-mel, a 4-bit `embed_tokens` lookup, and a 4-bit
decoder (`decoder_model_merged_q4` with a KV cache for ASR, single-pass `decoder_model_q4` with
5,000 time-bin logits for alignment). Preprocessing and prompt/post-processing rules follow
Qwen's Apache-2.0 `qwen_asr` package so results stay comparable to the PyTorch checkpoints,
without importing `torch` or `qwen_asr`.
"""

from __future__ import annotations

import json
import pathlib
import unicodedata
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
TIMESTAMP_TOKEN = "<timestamp>"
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

    spec = np.abs(
        librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH, window="hann", center=True, pad_mode="reflect")
    ) ** 2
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


def open_model(directory: str | pathlib.Path, device: str, required_files: tuple[str, ...]) -> OnnxQwenModel:
    """Open the three ORT sessions for `device` (a `devices` key such as `cpu`, `cuda`, `webgpu`)."""
    try:
        import onnxruntime  # noqa: F401
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ModuleNotFoundError(MISSING) from error

    target = pathlib.Path(directory)
    missing = [name for name in required_files if not (target / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{target} is not a complete ONNX checkpoint: missing {', '.join(missing)}")
    config = json.loads((target / "config.json").read_text(encoding="utf-8"))
    gen_path = target / "generation_config.json"
    gen_config = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
    eos = gen_config.get("eos_token_id", DEFAULT_EOS_IDS)
    eos_ids = tuple(int(x) for x in (eos if isinstance(eos, list) else [eos]))
    onnx_dir = target / "onnx"
    encoder_path = onnx_dir / "audio_encoder_fp16.onnx"
    embed_path = onnx_dir / "embed_tokens_q4.onnx"
    merged = onnx_dir / "decoder_model_merged_q4.onnx"
    decoder_path = merged if merged.is_file() else onnx_dir / "decoder_model_q4.onnx"
    return OnnxQwenModel(
        directory=target,
        device=device,
        tokenizer=Tokenizer.from_file(str(target / "tokenizer.json")),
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
    count = audio_token_count(mel_frames)
    expanded = prompt.replace(AUDIO_TOKEN, AUDIO_TOKEN * count, 1)
    return np.asarray([encode_text(model, expanded)], dtype=np.int64)


def run_encoder(model: OnnxQwenModel, waveform: np.ndarray) -> tuple[np.ndarray, int]:
    """Run the audio encoder; returns (`[N, hidden]` fp32 features, mel frame count)."""
    mel = log_mel(waveform)
    (features,) = model.encoder.run(None, {"input_features": np.ascontiguousarray(mel, dtype=np.float32)})
    features = np.asarray(features, dtype=np.float32)
    return features, mel.shape[2]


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
    """Greedy autoregressive decoding through `decoder_model_merged_q4`'s KV cache."""
    out_names = [o.name for o in model.decoder.get_outputs()]
    kv_outputs = [
        out_names.index(f"present.{layer}.{kind}")
        for layer in range(28)
        for kind in ("key", "value")
    ]
    kv_inputs = [
        f"past_key_values.{layer}.{kind}"
        for layer in range(28)
        for kind in ("key", "value")
    ]
    cache: list[np.ndarray] | None = None
    past_len = 0
    generated: list[int] = []
    cur = prompt_emb
    for _step in range(max_new_tokens):
        length = cur.shape[1]
        total = past_len + length
        feeds: dict[str, np.ndarray] = {
            "inputs_embeds": np.ascontiguousarray(cur, dtype=np.float32),
            "attention_mask": np.ones((1, total), dtype=np.int64),
            "position_ids": np.arange(past_len, total, dtype=np.int64)[None],
            "num_logits_to_keep": np.array(1, dtype=np.int64),
        }
        for index, name in enumerate(kv_inputs):
            feeds[name] = (
                cache[index]
                if cache is not None
                else np.zeros((1, 8, 0, 128), dtype=np.float32)
            )
        out = model.decoder.run(None, feeds)
        token = int(np.argmax(np.asarray(out[0])[0, -1]))
        cache = [np.asarray(out[index], dtype=np.float32) for index in kv_outputs]
        past_len = total
        if token in model.eos_ids:
            break
        generated.append(token)
        cur = embed_one(model, token)
    return generated


def embed_one(model: OnnxQwenModel, token_id: int) -> np.ndarray:
    (emb,) = model.embed.run(None, {"input_ids": np.array([[token_id]], dtype=np.int64)})
    return np.asarray(emb, dtype=np.float32)


# --- Forced aligner text/timestamp codec (rules from Qwen's Apache-2.0 ForcedAlignerProcessor) ---


def _kept_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return ch == "'" or cat.startswith("L") or cat.startswith("N")


def _clean_token(token: str) -> str:
    return "".join(ch for ch in token if _kept_char(ch))


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
        or 0xAC00 <= code <= 0xD7A3  # Hangul syllables (character-level units without soynlp)
        or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
    )


def align_words(text: str, language: str) -> list[str]:
    """Clean word/character units for the aligner prompt.

    Japanese and Korean are split per character with Latin runs grouped, rather than through
    `nagisa` (which drags in `DyNet38`); lyric alignment maps cleanly onto per-note characters.
    """
    lang = language.lower()
    if lang in ("japanese", "korean"):
        raw_chars: list[str] = []
        latin: list[str] = []
        for ch in text:
            if _is_cjk_char(ch):
                if latin:
                    cleaned = _clean_token("".join(latin))
                    if cleaned:
                        raw_chars.append(cleaned)
                    latin = []
                raw_chars.append(ch)
            elif _kept_char(ch):
                latin.append(ch)
            else:
                if latin:
                    cleaned = _clean_token("".join(latin))
                    if cleaned:
                        raw_chars.append(cleaned)
                    latin = []
        if latin:
            cleaned = _clean_token("".join(latin))
            if cleaned:
                raw_chars.append(cleaned)
        return raw_chars

    words: list[str] = []
    for seg in text.split():
        cleaned = _clean_token(seg)
        if not cleaned:
            continue
        # split CJK characters out of otherwise Latin runs, as upstream does
        buf: list[str] = []
        for ch in cleaned:
            if _is_cjk_char(ch):
                if buf:
                    words.append("".join(buf))
                    buf = []
                words.append(ch)
            else:
                buf.append(ch)
        if buf:
            words.append("".join(buf))
    return words


def align_prompt(text: str, language: str) -> tuple[list[str], str]:
    word_list = align_words(text, language)
    body = "<timestamp><timestamp>".join(word_list) + "<timestamp><timestamp>"
    prompt = f"{AUDIO_START}{AUDIO_TOKEN}{AUDIO_END}" + body
    return word_list, prompt


def fix_timestamp(values: np.ndarray | list[float]) -> list[int]:
    """Monotone the timestamp sequence via longest non-decreasing subsequence and neighbour fill."""
    data = [float(x) for x in values]
    n = len(data)
    if n == 0:
        return []
    dp = [1] * n
    parent = [-1] * n
    for i in range(1, n):
        for j in range(i):
            if data[j] <= data[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
                parent[i] = j
    max_idx = max(range(n), key=lambda i: dp[i])
    normal_indices: list[int] = []
    idx = max_idx
    while idx != -1:
        normal_indices.append(idx)
        idx = parent[idx]
    normal_indices.reverse()
    is_normal = [False] * n
    for i in normal_indices:
        is_normal[i] = True

    result = data.copy()
    i = 0
    while i < n:
        if is_normal[i]:
            i += 1
            continue
        j = i
        while j < n and not is_normal[j]:
            j += 1
        left_val = next((result[k] for k in range(i - 1, -1, -1) if is_normal[k]), None)
        right_val = next((result[k] for k in range(j, n) if is_normal[k]), None)
        count = j - i
        if count <= 2:
            for k in range(i, j):
                if left_val is None:
                    result[k] = right_val if right_val is not None else result[i]
                elif right_val is None:
                    result[k] = left_val
                else:
                    result[k] = left_val if (k - (i - 1)) <= (j - k) else right_val
        else:
            if left_val is not None and right_val is not None:
                step = (right_val - left_val) / (count + 1)
                for k in range(i, j):
                    result[k] = left_val + step * (k - i + 1)
            elif left_val is not None:
                for k in range(i, j):
                    result[k] = left_val
            elif right_val is not None:
                for k in range(i, j):
                    result[k] = right_val
        i = j
    return [int(round(v)) for v in result]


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
            res.append(s[i] if count > thresh else s[i:i + count])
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
                pattern = s[i:i + k]
                if all(s[i + rep * k : i + (rep + 1) * k] == pattern for rep in range(1, thresh)):
                    total = thresh
                    end = i + thresh * k
                    while end + k <= n and s[end:end + k] == pattern:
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
