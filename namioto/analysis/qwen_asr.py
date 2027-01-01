# SPDX-License-Identifier: AGPL-3.0-only
"""Speech recognition with Qwen3-ASR through CrispASR (ggml): a voice in, the words it sings out.

One inference implementation for every backend: `crispasr.Session` over a single merged Qwen3-ASR
GGUF (text decoder and audio encoder in one file). CPU uses the native library bundled in the standard
PyPI `crispasr` wheel; `asr_backend="vulkan"` fetches the matching official `+vulkan` wheel from GitHub
Releases and loads its `crispasr.dll` (or `libcrispasr.so`, which also carries `ggml-cpu`) from disk
via `Session(lib_path=...)`. The Python wrapper code is identical across those wheels, so neither a
custom uv index nor extra conflicts are needed. Backend choice is independent of Settings → Device.

Recognition already runs inside a spawned worker process, so native inference stays isolated from
the editor and needs no helper server process. Weights come from `cstr/qwen3-asr-{0.6b,1.7b}-GGUF`
(Qwen's Apache-2.0 model, CrispASR GGUF conversions), pinned by revision and LFS SHA-256.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import platform
import sys
import tempfile
import zipfile
from dataclasses import dataclass

import numpy as np

from namioto import net
from namioto.analysis.hf_checkpoint import Checkpoint
from namioto.utils import data_dir

SAMPLE_RATE = 16000
CRISPASR_VERSION = "0.8.61"
ENV_VULKAN_DEVICES = "GGML_VK_VISIBLE_DEVICES"  # comma-separated Vulkan device indices; honoured if user sets it
ENV_THREADS = "NAMIOTO_ASR_THREADS"
# desktop `asr_backend` choices; the CPU runtime ships inside PyPI's crispasr wheel
ASR_BACKENDS = ("cpu", "vulkan")
ASR_BACKEND_LABELS = ("CPU", "GPU (Vulkan)")

MISSING = "lyric recognition needs the crispasr package (installed with namioto's core dependencies)"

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

_C06_REV = "0ad0cd8fb1ac09d2b76233443afd7a2982ec7d1c"
_C17_REV = "e03b1343bb603f92efe9318381465c080634f4f6"


@dataclass(frozen=True)
class GGUFWeights(Checkpoint):
    """A single-file GGUF checkpoint pinned by Hugging Face revision, byte size and LFS SHA-256."""

    size: int = 0
    sha256: str = ""

    def install(self, progress=None) -> pathlib.Path:
        """Fetch the GGUF through the configured HF endpoint (no `huggingface_hub` needed) and verify it."""
        chosen_name = self.files[0]
        target = self.model_dir()
        target.mkdir(parents=True, exist_ok=True)
        destination = target / chosen_name
        if not (destination.is_file() and destination.stat().st_size == self.size):
            net.download_file(
                net.hf_url(self.repo, self.revision, chosen_name),
                destination,
                expected_size=self.size,
                label=chosen_name,
                progress=progress,
            )
        digest = _sha256(destination)
        if digest != self.sha256:
            raise ValueError(f"{chosen_name} SHA-256 mismatch: expected {self.sha256}, got {digest}")
        return self.whole(target)


CHECKPOINT = GGUFWeights(
    repo="cstr/qwen3-asr-0.6b-GGUF",
    revision=_C06_REV,
    files=("qwen3-asr-0.6b-q4_k.gguf",),
    directory="qwen3-asr-0.6b-q4k-crispasr-gguf",
    modelscope_fallback=False,
    size=669367968,
    sha256="968e5695eaa8a6cafa2da1e080869072fdba8f3509c4b8dc1f489d519629bc91",
)
CHECKPOINT_17 = GGUFWeights(
    repo="cstr/qwen3-asr-1.7b-GGUF",
    revision=_C17_REV,
    files=("qwen3-asr-1.7b-q4_k.gguf",),
    directory="qwen3-asr-1.7b-q4k-crispasr-gguf",
    modelscope_fallback=False,
    size=1607208832,
    sha256="c63ddb13133829495c8317f5135b2b3a81dd5e4c5f9e3691f5e18c1b87ed8626",
)
CHECKPOINT_Q8_06 = GGUFWeights(
    repo="cstr/qwen3-asr-0.6b-GGUF",
    revision=_C06_REV,
    files=("qwen3-asr-0.6b-q8_0.gguf",),
    directory="qwen3-asr-0.6b-q8-crispasr-gguf",
    modelscope_fallback=False,
    size=1006809760,
    sha256="f547589d5ca582e093b2d3312ad9ff13b609b43d413f972c0e92b823dde70a00",
)
CHECKPOINT_Q8_17 = GGUFWeights(
    repo="cstr/qwen3-asr-1.7b-GGUF",
    revision=_C17_REV,
    files=("qwen3-asr-1.7b-q8_0.gguf",),
    directory="qwen3-asr-1.7b-q8-crispasr-gguf",
    modelscope_fallback=False,
    size=2506723200,
    sha256="9851ab996591a2d0cb0efb216002764b509c86bd40c95e613d7b65b8e69c8a6e",
)

CHECKPOINTS = {
    "0.6B": CHECKPOINT,
    "1.7B": CHECKPOINT_17,
    "0.6B-q8": CHECKPOINT_Q8_06,
    "1.7B-q8": CHECKPOINT_Q8_17,
}
ASR_MODELS = tuple(CHECKPOINTS)
ASR_MODEL_LABELS = (
    "0.6B Q4_K (default, ~0.67 GB)",
    "1.7B Q4_K (~1.61 GB)",
    "0.6B Q8_0 (~1.01 GB)",
    "1.7B Q8_0 (~2.51 GB)",
)
MODEL = CHECKPOINT.repo
REVISION = CHECKPOINT.revision


@dataclass(frozen=True)
class _WheelLib:
    filename: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        asset = self.filename.replace("+", "%2B")
        return f"https://github.com/CrispStrobe/CrispASR/releases/download/v{CRISPASR_VERSION}/{asset}"


_VULKAN_WHEELS = {
    ("win32", "x86_64"): _WheelLib(
        f"crispasr-{CRISPASR_VERSION}+vulkan-py3-none-win_amd64.whl",
        30217451,
        "a71825e89eb986c435c1816bb841b7ef7dcef213dcb7d8af7dbca453b8c79bc5",
    ),
    ("linux", "x86_64"): _WheelLib(
        f"crispasr-{CRISPASR_VERSION}+vulkan-py3-none-manylinux_2_35_x86_64.whl",
        89123512,
        "298d9a5c214f40343267f28b653b24151316702f708369a079e7c767a7d6602a",
    ),
}


def _arch_key() -> str:
    return "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"


def validate_backend(backend: str) -> str:
    if backend not in ASR_BACKENDS:
        raise ValueError(f"unknown ASR backend {backend!r}, expected one of {', '.join(ASR_BACKENDS)}")
    return backend


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _native_main_lib(folder: pathlib.Path) -> pathlib.Path | None:
    name = "crispasr.dll" if sys.platform == "win32" else "libcrispasr.so"
    candidate = folder / name
    if candidate.is_file():
        return candidate
    return next(folder.glob(f"{name}.*"), None)


def vulkan_lib_dir() -> pathlib.Path:
    """Cache directory holding the official `+vulkan` wheel's native libraries."""
    return data_dir("crispasr-runtime", f"{CRISPASR_VERSION}-vulkan-{sys.platform}-{_arch_key()}")


def resolve_vulkan_lib(progress=None) -> pathlib.Path:
    """`crispasr.dll` / `libcrispasr.so` built with Vulkan: `CRISPASR_LIB_PATH` override, cache, or download."""
    override = os.environ.get("CRISPASR_LIB_PATH", "").strip()
    if override and pathlib.Path(override).is_file():
        return pathlib.Path(override)
    target = vulkan_lib_dir()
    cached = _native_main_lib(target)
    if cached is not None:
        return cached
    entry = _VULKAN_WHEELS.get((sys.platform, _arch_key()))
    if entry is None:
        raise ValueError(
            f"CrispASR Vulkan runtime has no pinned wheel for {sys.platform} {_arch_key()}; "
            "choose CPU or set CRISPASR_LIB_PATH to a Vulkan libcrispasr library"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".crispasr-vk-") as work:
        work_path = pathlib.Path(work)
        archive = work_path / entry.filename
        net.download_file(
            net.mirrored(entry.url),
            archive,
            expected_size=entry.size,
            label=entry.filename,
            progress=progress,
        )
        digest = _sha256(archive)
        if digest != entry.sha256:
            raise ValueError(f"CrispASR Vulkan wheel SHA-256 mismatch: expected {entry.sha256}, got {digest}")
        unpacked = work_path / "pkg"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(unpacked)
        source = unpacked / "crispasr"
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            # keep native shared libraries beside each other; skip Python sources and licence folders
            if item.is_file() and (item.suffix == ".dll" if sys.platform == "win32" else ".so" in item.name):
                dest = target / item.name
                dest.unlink(missing_ok=True)
                os.replace(item, dest)
    lib = _native_main_lib(target)
    if lib is None:
        raise RuntimeError(f"{entry.filename} did not hold a libcrispasr native library")
    return lib


def checkpoint(size: str = "0.6B") -> GGUFWeights:
    """The pinned GGUF snapshot for one ASR model choice; an unknown choice is refused."""
    if size not in CHECKPOINTS:
        raise ValueError(f"unknown ASR model size {size!r}, expected one of {', '.join(CHECKPOINTS)}")
    return CHECKPOINTS[size]


def model_dir(size: str = "0.6B") -> pathlib.Path:
    """Where the GGUF weights of one choice are filed, whether or not they have been fetched yet."""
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


@dataclass
class QwenASRModel:
    """A loaded CrispASR Qwen3-ASR session; `close()` releases the model, KV cache and GPU memory."""

    session: object
    directory: pathlib.Path
    backend: str
    _dll_cookie: object = None

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None  # type: ignore[assignment]
        if self._dll_cookie is not None and hasattr(self._dll_cookie, "close"):
            self._dll_cookie.close()
            self._dll_cookie = None


def load(directory: str | pathlib.Path, backend: str = "cpu", progress=None) -> QwenASRModel:
    """Open a CrispASR `Session` over the folder's merged Qwen3-ASR GGUF on `backend` (`cpu`/`vulkan`)."""
    validate_backend(backend)
    folder = pathlib.Path(directory)
    gguf = next(folder.glob("*.gguf"), None)
    if gguf is None:
        raise FileNotFoundError(f"{folder} holds no .gguf model")
    try:
        import crispasr
    except ImportError as error:
        raise ModuleNotFoundError(MISSING) from error

    lib_path = None
    dll_cookie = None
    if backend == "vulkan":
        lib_path = str(resolve_vulkan_lib(progress))
        if sys.platform == "win32":
            # make ggml-vulkan.dll beside crispasr.dll discoverable to the OS loader
            dll_cookie = os.add_dll_directory(str(pathlib.Path(lib_path).parent))
        crispasr.set_gpu_backend("vulkan", lib_path=lib_path)
    threads_env = os.environ.get(ENV_THREADS, "").strip()
    n_threads = int(threads_env) if threads_env.isdigit() else max(4, min(16, os.cpu_count() or 8))
    session = crispasr.Session(
        str(gguf.resolve()),
        lib_path=lib_path,
        n_threads=n_threads,
        use_gpu=backend == "vulkan",
    )
    return QwenASRModel(session, folder, backend, dll_cookie)


def recognize(model: QwenASRModel, audio: str | pathlib.Path, language: str = "") -> str:
    """The words one audio file sings; an empty language lets the model identify it itself."""
    if language and language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}, expected one of {', '.join(LANGUAGES)}")
    waveform = load_waveform(audio)
    pieces = []
    for chunk in split_asr_audio(waveform):
        segments = model.session.transcribe(chunk, SAMPLE_RATE, language=language or None)  # type: ignore[attr-defined]
        text = "".join(str(seg.text) for seg in segments).strip()
        pieces.append(clean_asr_text(text, language))
    return "".join(pieces).strip()


def load_waveform(audio: str | pathlib.Path) -> np.ndarray:
    """Mono 16 kHz float32 audio in [-1, 1] (peak-normalized only when a peak exceeds 1)."""
    import librosa

    wav, _ = librosa.load(str(audio), sr=SAMPLE_RATE, mono=True)
    wav = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def split_asr_audio(waveform: np.ndarray, max_seconds: float = 60.0) -> list[np.ndarray]:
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
    min_samples = int(0.5 * sr)
    if tail.size and tail.shape[0] < min_samples and pieces:
        pieces[-1] = np.concatenate([pieces[-1], tail])
    elif tail.size:
        pieces.append(np.pad(tail, (0, max(0, min_samples - tail.shape[0]))))
    return pieces


# --- ASR output cleanup (ported from Qwen's Apache-2.0 `qwen_asr.inference.utils`) ---


def fix_repetitions(text: str, threshold: int = 20) -> str:
    """Collapse extreme character or phrase loops a decoder can fall into."""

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
    """Tidy one recognized segment (strip optional `language X<asr_text>` wrapper and fix repeats)."""
    s = fix_repetitions(str(raw or "").strip())
    if not s:
        return ""
    tag = "<asr_text>"
    if tag in s:
        meta, body = s.split(tag, 1)
        if "language none" in meta.lower() and not body.strip():
            return ""
        s = body.strip()
    return s
