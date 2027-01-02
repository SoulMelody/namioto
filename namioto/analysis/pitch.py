# SPDX-License-Identifier: AGPL-3.0-only
"""AstraF0 ONNX inference in cancellable, overlapping windows, indexed on the source clock.

Uses the FP32 `astraf0.onnx` weights published by `KakaruHayate/libastraf0` (tag `v0.1.2`, MIT
license, converted from `KdaiP/AstraF0` under commit `f1b4d62`), run through ONNX Runtime with a
NumPy-only log-Mel frontend and AstraF0's centroid pitch decode. Neither `torch` nor `torchaudio`
is needed.
"""

from __future__ import annotations

import math
import os
import pathlib
from collections.abc import Callable

import numpy as np

from namioto import net
from namioto.analysis.transcription import normalise_time_range
from namioto.pitch_curve import FPS, Sample
from namioto.utils import data_dir

MODEL_NAME = "astraf0.onnx"
MODEL_URL = "https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.2/models/astraf0.onnx"
MODEL_FALLBACK_URL = "https://github.com/KakaruHayate/libastraf0/raw/v0.1.2/models/astraf0.onnx"
MODEL_SIZE = 4_347_816
MODEL_SHA256 = "679cdb0a963515bfce89a607d77dc8ff1bb0cba4ce1befe736a86cb88d98d062"
REVISION = MODEL_SHA256
ENV_MODEL = "NAMIOTO_ASTRAF0_MODEL"

SAMPLE_RATE = 16000
N_FFT = 1024
HOP = 160  # 10 ms at 16 kHz
N_MELS = 128
PITCH_BINS = 360
DEFAULT_THRESHOLD = 0.06

_CHUNK = 16 * FPS
_CONTEXT = 3 * FPS  # AstraF0's internal context is 296 Mel frames on each side

_VERIFIED: dict[str, tuple[int, int]] = {}
_MEL_FB: np.ndarray | None = None
_WINDOW: np.ndarray | None = None


def model_dir() -> pathlib.Path:
    return data_dir("models", "astraf0-onnx")


def _sha256_file(path: pathlib.Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified(path: pathlib.Path) -> bool:
    if not path.is_file():
        return False
    stat = path.stat()
    if stat.st_size != MODEL_SIZE:
        return False
    stamp = (stat.st_size, stat.st_mtime_ns)
    key = str(path.resolve())
    if _VERIFIED.get(key) != stamp:
        if _sha256_file(path) != MODEL_SHA256:
            return False
        _VERIFIED[key] = stamp
    return True


def _model_file(candidate: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(candidate)
    return p / MODEL_NAME if p.is_dir() or p.suffix.lower() != ".onnx" else p


def resolve_model(
    explicit: str | pathlib.Path | None = None,
    *,
    download: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> pathlib.Path:
    """Verified `astraf0.onnx` file path: explicit/env copy, cached copy, or downloaded release."""
    for candidate in (explicit, os.environ.get(ENV_MODEL) or None):
        if candidate is not None:
            target = _model_file(candidate)
            if not _verified(target):
                raise FileNotFoundError(f"{target} is missing or failed size/SHA-256 verification for AstraF0")
            return target
    target = model_dir() / MODEL_NAME
    if _verified(target):
        return target
    if not download:
        raise FileNotFoundError(f"no AstraF0 ONNX model in {model_dir()}")
    target.parent.mkdir(parents=True, exist_ok=True)
    net.download_file(
        net.mirrored(MODEL_URL),
        target,
        fallback_url=MODEL_FALLBACK_URL,
        expected_size=MODEL_SIZE,
        label=MODEL_NAME,
        progress=progress,
        open_url=net.opener(),
    )
    _VERIFIED.pop(str(target.resolve()), None)
    if not _verified(target):
        target.unlink(missing_ok=True)
        raise RuntimeError("Downloaded AstraF0 ONNX model failed its SHA-256 checksum")
    return target


def _session_device(device: str) -> str:
    from namioto.analysis import devices

    key = {"mps": "mlx", "xpu": "openvino", "": "cpu"}.get(device, device)
    try:
        return devices.get(key).key
    except ValueError:
        return "cpu"


def load(model_path: str | pathlib.Path, device: str = "cpu") -> dict:
    """Open an ONNX Runtime session for AstraF0, falling back to CPU if the device cannot open it."""
    from namioto.analysis import model_store

    source = _model_file(model_path)
    if not source.is_file():
        raise FileNotFoundError(f"AstraF0 ONNX model not found: {source}")
    provider = _session_device(device)
    try:
        session = model_store.session(source, provider)
    except Exception:
        if provider == "cpu":
            raise
        session = model_store.session(source, "cpu")
    return {
        "session": session,
        "input": session.get_inputs()[0].name,
        "model_path": source,
    }


def _mel_filterbank() -> np.ndarray:
    """AstraF0's 128-band Slaney-scale, area-normalized triangular bank (float32, 513 bins)."""
    global _MEL_FB
    if _MEL_FB is not None:
        return _MEL_FB
    linear = np.float32(200.0 / 3.0)
    step = np.float32(np.log(6.4) / 27.0)
    lo = np.float32(20.0) / linear
    hi = np.float32(15.0) + np.float32(np.log(8.0)) / step
    hz = []
    for i in range(N_MELS + 2):
        m = lo + (hi - lo) * np.float32(i) / np.float32(N_MELS + 1)
        value = np.float32(1000.0) * np.float32(np.exp(step * (m - np.float32(15.0)))) if m >= 15.0 else linear * m
        hz.append(value)
    freqs = np.arange(N_FFT // 2 + 1, dtype=np.float32) * np.float32(SAMPLE_RATE / N_FFT)
    bank = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(N_MELS):
        left, center, right = hz[m], hz[m + 1], hz[m + 2]
        weights = np.minimum((freqs - left) / (center - left), (right - freqs) / (right - center))
        mask = (freqs > left) & (freqs < right)
        bank[m] = np.where(mask, weights * (np.float32(2.0) / (right - left)), np.float32(0.0)).astype(np.float32)
    _MEL_FB = bank
    return bank


def _hann_window() -> np.ndarray:
    global _WINDOW
    if _WINDOW is None:
        i = np.arange(N_FFT, dtype=np.float32)
        angle = np.float32(2.0 * math.pi) * i / np.float32(N_FFT)
        _WINDOW = (np.float32(0.5) - np.float32(0.5) * np.cos(angle)).astype(np.float32)
    return _WINDOW


def _log_mel(mono_16k: np.ndarray) -> np.ndarray:
    """Centered reflect-padded STFT -> `ln(max(mel, 1e-5))` with shape `[n // HOP + 1, N_MELS]`."""
    audio = np.ascontiguousarray(mono_16k, dtype=np.float32)
    frames_count = len(audio) // HOP + 1
    padded = np.pad(audio, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:frames_count]
    windowed = (frames * _hann_window()).astype(np.float32)
    spec = np.fft.rfft(windowed, n=N_FFT, axis=-1)
    mag = np.sqrt((spec.real**2 + spec.imag**2 + np.float32(1e-6)).astype(np.float32)).astype(np.float32)
    mel = np.log(np.maximum((mag @ _mel_filterbank().T).astype(np.float32), np.float32(1e-5))).astype(np.float32)
    return np.ascontiguousarray(mel, dtype=np.float32)


def _decode_logits(logits: np.ndarray, threshold: float) -> np.ndarray:
    """AstraF0 bin decode: argmax peak, sigmoid confidence threshold and ±4-bin centroid in cents."""
    logits = np.asarray(logits, dtype=np.float32)
    count = logits.shape[0]
    if count == 0:
        return np.empty(0, dtype=np.float64)
    peak = logits.argmax(axis=-1)
    sigmoid = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    confidence = sigmoid[np.arange(count), peak]
    offsets = np.arange(-4, 5)
    indices = peak[:, None] + offsets[None, :]
    valid = (indices >= 0) & (indices < PITCH_BINS)
    clipped = np.clip(indices, 0, PITCH_BINS - 1)
    weights = np.take_along_axis(sigmoid, clipped, axis=1) * valid
    lo = 1200.0 * math.log2(32.7 / 10.0)
    hi = 1200.0 * math.log2(1975.5 / 10.0)
    cents = lo + (hi - lo) * np.arange(PITCH_BINS, dtype=np.float64) / (PITCH_BINS - 1)
    total_cents = (cents[clipped] * weights).sum(axis=1)
    total_weight = np.maximum(weights.sum(axis=1), 1e-8)
    voiced_hz = 10.0 * np.exp2(total_cents / total_weight / 1200.0)
    return np.where(confidence > threshold, voiced_hz, 0.0)


def _hz_chunk(model: dict, mono: np.ndarray, rate: int, threshold: float) -> np.ndarray:
    import librosa

    audio16 = (
        librosa.resample(np.asarray(mono, dtype=np.float32), orig_sr=rate, target_sr=SAMPLE_RATE)
        if rate != SAMPLE_RATE
        else np.asarray(mono, dtype=np.float32)
    )
    mel = _log_mel(audio16)
    session = model["session"]
    try:
        logits = session.run(None, {model["input"]: mel})[0]
    except Exception:
        if model.get("cpu_fallback"):
            raise
        from namioto.analysis import model_store

        cpu_session = model_store.session(model["model_path"], "cpu")
        model["session"] = cpu_session
        model["input"] = cpu_session.get_inputs()[0].name
        model["cpu_fallback"] = True
        logits = cpu_session.run(None, {model["input"]: mel})[0]
    return _decode_logits(logits, threshold)


def analyse_pitch(
    path: str | pathlib.Path,
    span: tuple[float, float] | None = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    a4: float = 440.0,
    device: str = "cpu",
    progress: Callable[[int], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[int, list[Sample]] | None:
    """Return the first global frame and its samples. Never return a partial run on cancellation."""
    import soundfile as sf

    span = normalise_time_range(span)
    if cancelled():
        return None
    with sf.SoundFile(path) as audio:
        rate = audio.samplerate
        # Frame i is centred on i / FPS. Never let a model's extra endpoint cross the selection.
        first = math.ceil(span[0] * FPS - 1e-9) if span else 0
        end = (audio.frames * FPS + rate - 1) // rate
        if span:
            end = min(end, math.ceil(span[1] * FPS - 1e-9))
        if end <= first:
            raise ValueError("No audio frames in this range")
        try:
            source = resolve_model()
            model = load(source, device=device)
        except ImportError as exc:
            raise RuntimeError(
                "AstraF0 ONNX requires onnxruntime; install namioto[cpu], namioto[cuda], "
                "namioto[webgpu] or namioto[directml]"
            ) from exc

        values: list[Sample] = []
        for i in range(first, end, _CHUNK):
            if cancelled():
                return None
            stop = min(i + _CHUNK, end)
            # Align the left context with the model's four-frame downsampling grid.
            left = max(0, i - _CONTEXT) // 4 * 4
            start_sample = round(left * rate / FPS)
            stop_sample = min(audio.frames, round((stop + _CONTEXT) * rate / FPS))
            audio.seek(start_sample)
            samples = audio.read(stop_sample - start_sample, dtype="float32", always_2d=True)
            if len(samples) < stop_sample - start_sample:
                # MP3 headers can count a trailing MPEG frame that the decoder drops.
                actual_end = left + (len(samples) * FPS + rate - 1) // rate
                end = min(end, actual_end)
                stop = min(stop, end)
                if stop <= i:
                    if not values:
                        raise ValueError("No audio frames in this range")
                    if progress:
                        progress(100)
                    break
            mono = samples.mean(axis=1).astype(np.float32)
            hz = _hz_chunk(model, mono, rate, threshold)
            part = hz[i - left : stop - left].tolist()
            if len(part) != stop - i:
                raise ValueError("Incomplete AstraF0 output")
            for f in part:
                pitch = 69 + 12 * math.log2(f / a4) if f > 0 else -1
                values.append(round(pitch, 5) if 0 <= pitch <= 127 else None)
            if progress:
                progress((stop - first) * 100 // (end - first))
            if stop == end:
                break
        return None if cancelled() else (first, values)
