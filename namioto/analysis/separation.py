# SPDX-License-Identifier: AGPL-3.0-only
"""Source separation as the transcription window uses it: the model's parameters, their store, and the child entry.

A mix hides the two things the editors hear: one singing voice and everything that is not it. GAME
transcribes a voice badly when the band plays over it, and MuScriptor hears the instruments best
without one, so a run can split the audio first and transcribe only the stem its engine wants.

Qt-free on purpose, and free of `pymss`, `torch`, `librosa` and ffmpeg at import: those are reached
inside `separate` and `main` only, which a spawned process or the CLI calls, so opening the editor
never pulls a torch build in. The weights are a separate work fetched from the pymss catalog into
`models_root()` on first use; nothing of them ships with this program.

The stems are derived results, so they sit in the data directory beside the transcriptions, one
directory per audio file and model. `manifest.json` is what makes a directory usable: it records the
audio's stamp, so the same path holding a different file is not the same recording, and it is
written only after every wav is there, so a killed run never looks like a finished one.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import traceback
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any

from namioto import i18n, params
from namioto.params import Field
from namioto.utils import config_dir, data_dir, file_stamp, resolved, write_json

# the catalog's own file names, pinned because a run's cache is keyed by them; only these were
# checked to load and to answer with the stems the two engines need
MODELS = (
    "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
    "voc_fv7.ckpt",
    "HTDemucs4.th",
)
MODEL_LABELS = (
    "BS-RoFormer (vocals / instrumental)",
    "Mel-Band RoFormer (vocals / instrumental)",
    "HTDemucs4 (four stems)",
)
PARAMETER_FILE = "separation.json"
MANIFEST = "manifest.json"
# the stem names the rest of the program speaks; a separator's own casing is normalised to these
STEM_VOCALS = "vocals"
STEM_INSTRUMENTAL = "instrumental"
EXTERNAL_MODEL = "external"  # manifest tag for stems imported from an external folder
# preferred display order for the usual names; any other names a model returns follow alphabetically
STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other", "instrumental")
AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif", ".opus")
CHANNEL_MODES = ("mono", "left", "right", "sum", "side")
STORE_VERSION = 1
# the variables that keep every BLAS in the child to one thread: a model run is already using all
# the cores it was given, and a library that decides otherwise oversubscribes the machine
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
MISSING = "pymss is not installed; run `pip install namioto[separation]`"
# shown after the traceback when the OS / allocator ran out of commit (RAM + page file)
MEMORY_HINT = (
    "Virtual memory / page file exhausted: close other memory-heavy apps or enlarge the Windows page file "
    "(System managed, or 24 GB+), then retry; choosing CPU avoids a CUDA context but still needs page-file room."
)
_MEMORY_TOKENS = (
    "memoryerror",
    "out of memory",
    "defaultcpuallocator",
    "can't allocate memory",
    "cannot allocate memory",
    "winerror 1455",
    "1455",
    "页面文件太小",
    "虚拟内存不足",
    "not enough memory",
)

PARAMETERS: tuple[Field, ...] = (
    Field(
        "enabled",
        "bool",
        False,
        "Separate first",
        "Split the audio into stems before transcribing, and transcribe only the stem the engine hears best",
    ),
    Field(
        "model",
        "choice",
        MODELS[0],
        "Separation model",
        "Separator model from pymss's supported catalog; every stem it returns is cached per part",
        choices=MODELS,
        labels=MODEL_LABELS,
    ),
    Field(
        "device",
        "choice",
        "auto",
        "Device",
        "Run the separator on the CPU, CUDA, Vulkan (torchvulkan) or Apple Silicon MLX; "
        "Auto picks the available GPU backend",
        choices=("auto", "cpu", "cuda", "vulkan", "mlx"),
        labels=("Auto", "CPU", "CUDA", "Vulkan", "MLX"),
    ),
)


def default_parameters() -> dict[str, Any]:
    return params.defaults(PARAMETERS)


@lru_cache(maxsize=1)
def _catalog_entries() -> tuple[Any, ...] | None:
    """Supported entries from pymss's model catalog (local cache or bundled JSON, torch-free)."""
    try:
        import pymss

        return tuple(pymss.list_models(supported=True, include_user=True))
    except Exception:
        # pymss absent (e.g. CI) or its catalog unreadable: callers fall back to MODELS
        return None


@lru_cache(maxsize=4)
def _options_for_language(lang: str) -> tuple[tuple[str, str], ...]:
    chinese = lang == "zh"
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    # pin the three built-in defaults on top so existing users find them immediately
    for name, label in zip(MODELS, MODEL_LABELS, strict=True):
        found.append((name, i18n.tr(label)))
        seen.add(name)

    entries = _catalog_entries()
    if entries is not None:
        rest = [entry for entry in entries if entry.name not in seen]
        category_rank = {
            cat: i
            for i, cat in enumerate(
                (
                    "music_stems",
                    "vocal",
                    "instrumental",
                    "experimental_general",
                    "legacy_models",
                    "legacy_vr",
                    "karaoke",
                )
            )
        }
        rest.sort(
            key=lambda e: (
                category_rank.get(e.primary_category or "", len(category_rank)),
                e.sort_key or e.secondary_category or "",
                e.name,
            )
        )
        for entry in rest:
            category = (
                entry.secondary_category_cn
                if chinese and entry.secondary_category_cn
                else (entry.secondary_category or entry.primary_category or "").replace("_", " ")
            )
            label = f"{category} · {entry.name}" if category else entry.name
            found.append((entry.name, label))
            seen.add(entry.name)
    return tuple(found)


def model_options() -> tuple[tuple[str, str], ...]:
    """`(model_name, dropdown label)` for every supported model in pymss's catalog, defaults first."""
    return _options_for_language(i18n.current())


def model_category_label(name: str) -> str:
    """The category prefix used in `model_options` labels (`""` for pinned default entries)."""
    for option_name, label in model_options():
        if option_name == name:
            return label.split(" · ", 1)[0] if " · " in label else ""
    return ""


def known_model_names() -> frozenset[str]:
    """Names accepted by `separate` and parameter coercion (the catalog list plus built-ins)."""
    names = {name for name, _label in model_options()}
    names.update(MODELS)
    return frozenset(names)


def clear_model_cache() -> None:
    """Drop cached catalog/options lists (used after catalog refresh or in tests)."""
    _catalog_entries.cache_clear()
    _options_for_language.cache_clear()


def coerce_parameters(values: Any) -> dict[str, Any]:
    result = params.coerce_values(PARAMETERS, values)
    # the model dropdown is built from pymss's live catalog, wider than static PARAMETERS choices
    raw_model = values.get("model") if isinstance(values, Mapping) else None
    if isinstance(raw_model, str) and raw_model in known_model_names():
        result["model"] = raw_model
    return result


def parameter_path() -> pathlib.Path:
    """The preferences side of the tree: the window's remembered values sit next to settings.json."""
    return config_dir(PARAMETER_FILE)


def load_parameters() -> dict[str, Any]:
    """What the window opens with: the last run's values, or the defaults for anything unreadable."""
    base = params.load_values(parameter_path(), PARAMETERS)
    try:
        raw = json.loads(parameter_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return base
    # `params.load_values` checks against static Field.choices; keep a catalog model that passed coerce
    if isinstance(raw, dict) and "model" in raw:
        return coerce_parameters({**base, "model": raw["model"]})
    return base


def save_parameters(values: Any) -> pathlib.Path:
    return write_json(coerce_parameters(values), parameter_path())


def models_root() -> pathlib.Path:
    """Where the separator's weights live: this program's data directory, not the package's cache.

    Both the download and the load are pointed here, so one tree holds every model the program
    fetched, and a person clearing a model knows where to look.
    """
    return data_dir("models", "pymss")


def results_root() -> pathlib.Path:
    """The data side, where the models already live: stems are derived, not preferences."""
    return data_dir("stems")


def model_name(name: str | None = None) -> str:
    """The model a run asks for: `$NAMIOTO_SEPARATION_MODEL` wins, then the stored choice."""
    return os.environ.get("NAMIOTO_SEPARATION_MODEL") or name or MODELS[0]


def stem_key(audio: str) -> str:
    return hashlib.sha1(str(resolved(audio)).encode("utf-8")).hexdigest()


def stems_dir(audio: str, model: str, time_range: tuple[float, float] | None = None) -> pathlib.Path:
    """Keep a partial stem set separate from the full-length stems used for audition."""
    folder = results_root() / stem_key(audio) / _slug(model)
    if time_range is None:
        return folder
    start, end = time_range
    return folder / f"clip-{float(start)}-{float(end)}"


def normalise_stem_name(raw: str) -> str:
    """Canonical stem key from a filename or model label (`Vocals`, `track_drums_1`, `Guitar`…)."""
    stem = pathlib.Path(str(raw)).stem.lower().strip().replace("-", "_").replace(" ", "_")
    aliases = {
        "voice": STEM_VOCALS,
        "vocal": STEM_VOCALS,
        "lead_vocal": STEM_VOCALS,
        "drum": "drums",
        "guitars": "guitar",
        "others": "other",
        "no_vocals": STEM_INSTRUMENTAL,
        "backing": STEM_INSTRUMENTAL,
        "accompaniment": STEM_INSTRUMENTAL,
    }
    if stem in aliases:
        return aliases[stem]
    if stem in STEM_ORDER:
        return stem
    for token, canonical in (
        ("instrumental", STEM_INSTRUMENTAL),
        ("no_vocals", STEM_INSTRUMENTAL),
        ("guitar", "guitar"),
        ("piano", "piano"),
        ("bass", "bass"),
        ("drum", "drums"),
        ("vocal", STEM_VOCALS),
        ("voice", STEM_VOCALS),
        ("other", "other"),
    ):
        if token in stem:
            return canonical
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_")
    return cleaned or "stem"


def display_stems(stems: dict[str, Any]) -> list[str]:
    """All stem keys dynamically, in a friendly order; hide redundant summed `instrumental` when
    split instrument stems (drums/bass/…) are already present in the returned set."""
    keys = [key for key in stems if key != STEM_INSTRUMENTAL]
    has_other_parts = any(key != STEM_VOCALS for key in keys)
    ordered = sorted(
        keys,
        key=lambda key: (STEM_ORDER.index(key) if key in STEM_ORDER else len(STEM_ORDER), key),
    )
    if STEM_INSTRUMENTAL in stems and not has_other_parts:
        ordered.append(STEM_INSTRUMENTAL)
    return ordered


def select_channel_audio(data, mode: str):
    """Select a mono buffer from mono `(N,)` or multi-channel `(C, N)` samples by channel mode.

    Modes match the spectrum's: `mono` averages, `left`/`right` pick L/R, `sum` is Mid (`L + R`) and
    `side` is Side (`L - R`). Pure NumPy so `song.py` playback and `spectrum.py` can share one mode.
    """
    import numpy

    if mode not in CHANNEL_MODES:
        raise ValueError(f"unknown channel mode {mode!r}, expected one of {CHANNEL_MODES}")
    array = numpy.asarray(data, dtype=numpy.float32)
    if array.ndim == 1:
        array = array[None, :]
    left, right = array[0], array[-1]
    if mode == "left":
        out = left
    elif mode == "right":
        out = right
    elif mode == "sum":
        out = left + right
    elif mode == "side":
        out = left - right
    else:
        out = array.mean(axis=0)
    return numpy.ascontiguousarray(out, dtype=numpy.float32)


def import_external_stems(
    audio: str, folder: str | pathlib.Path, model_tag: str = EXTERNAL_MODEL
) -> dict[str, pathlib.Path]:
    """Register an existing stems folder for `audio` in the standard cache and return its stems.

    Each audio file in `folder` becomes one stem keyed by its canonical stem name (unique even if
    two files map to the same name). Files are hardlinked into the cache where the filesystem allows
    (copying otherwise) and the manifest is written last, just like a model run.
    """
    source_dir = pathlib.Path(folder)
    if not source_dir.is_dir():
        raise ValueError(f"stems folder does not exist: {source_dir}")
    files = sorted(path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES)
    mapped: dict[str, pathlib.Path] = {}
    for path in files:
        base = normalise_stem_name(path.stem)
        key = base
        suffix = 2
        while key in mapped:
            key = f"{base}_{suffix}"
            suffix += 1
        mapped[key] = path
    if not mapped:
        raise ValueError(f"no audio stem files found in {source_dir}")

    target_dir = stems_dir(audio, model_tag)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for key, src in mapped.items():
        dest = target_dir / f"{key}{src.suffix.lower()}"
        if dest.exists():
            dest.unlink()
        try:
            os.link(src, dest)
        except OSError:
            shutil.copyfile(src, dest)
        written[key] = dest.name
    write_json(
        {
            "version": STORE_VERSION,
            "audio": str(resolved(audio)),
            "stamp": list(file_stamp(audio)),
            "model": model_tag,
            "rate": 0,
            "stems": written,
        },
        target_dir / MANIFEST,
    )
    found = find_stems(audio, model_tag)
    return found or {}


def _slug(model: str) -> str:
    """A checkpoint's file name made fit to be a directory's: dots stay, a path separator does not."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def find_stems(audio: str, model: str, time_range: tuple[float, float] | None = None) -> dict[str, pathlib.Path] | None:
    """The stems a run of this model already wrote for this exact audio, or None when there are none.

    The manifest is the whole check: a version another store wrote, another model's directory, a
    changed audio or a missing wav all mean the directory cannot be used, and running the model
    again is cheaper than transcribing a stem of a recording that is no longer there.
    """
    target = stems_dir(audio, model, time_range)
    try:
        manifest = json.loads((target / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    if manifest.get("version") != STORE_VERSION or manifest.get("model") != model:
        return None
    if list(manifest.get("stamp") or []) != list(file_stamp(audio)):
        return None
    stored = manifest.get("stems")
    if not isinstance(stored, dict) or not stored:
        return None
    folder = resolved(target)
    found: dict[str, pathlib.Path] = {}
    for name, file in stored.items():
        if not isinstance(file, str):
            return None
        path = target / file
        if not path.is_file() or resolved(path).parent != folder:
            return None
        found[str(name)] = path
    return found


def instrumental(stems: dict[str, Any]) -> tuple[str, Any]:
    """The one instrumental stem a transcription runs on, whatever the separator called its stems.

    A two-stem model names it; a four-stem one has no such stem at all, so what is left after the
    voice is summed into it, in a stable order so two runs of the same audio add up the same way.
    """
    if STEM_INSTRUMENTAL in stems:
        return STEM_INSTRUMENTAL, stems[STEM_INSTRUMENTAL]
    parts = [name for name in sorted(stems) if name != STEM_VOCALS]
    if not parts:
        available = ", ".join(sorted(stems)) or "nothing"
        raise ValueError(f"no instrumental stem to keep; the separator returned {available}")
    # accumulate into one copy instead of stacking all parts into a temporary of its own
    summed = stems[parts[0]].copy()
    for name in parts[1:]:
        summed += stems[name]
    return STEM_INSTRUMENTAL, summed


def separate(audio: str, parameters: dict, queue, time_range: tuple[float, float] | None = None) -> None:
    """Separate one audio file, reporting through `queue`: a spawned process's whole job.

    The messages are `("log", text)`, `("progress", stage, done, total)`, `("done", {stem: path})`
    and `("error", traceback)`. The download has no progress to report, so its message carries a
    zero total and the window shows a bar that does not pretend to know how far it is.
    """
    values = coerce_parameters(parameters)
    model = model_name(values["model"])
    try:
        try:
            if time_range is not None:
                from namioto.analysis.transcription import normalise_time_range

                time_range = normalise_time_range(time_range)
            queue.put(("log", f"separation model {model}"))
            if model not in known_model_names():
                raise ValueError(f"unknown separation model {model!r}, pick one from pymss's supported model list")
            rate, stems = _split(
                audio,
                model,
                values["device"],
                # the download has nothing to report, so the window shows a bar that does not pretend
                lambda: queue.put(("progress", "download", 0, 0)),
                lambda done, total, _message: queue.put(("progress", "separating", done, total)),
                time_range=time_range,
            )
            written = _write(audio, model, rate, stems, target=stems_dir(audio, model, time_range))
            for name, path in written.items():
                queue.put(("log", f"{name} stem at {path}"))
            queue.put(("done", {name: str(path) for name, path in written.items()}))
        except ModuleNotFoundError:
            # the traceback alone would not say what to do, so the window gets the sentence first
            queue.put(("log", MISSING))
            raise
    except Exception:  # the child must report a crash rather than take the queue down with it
        report = traceback.format_exc()
        if is_memory_error(report):
            report = report.rstrip("\n") + "\n" + MEMORY_HINT + "\n"
        queue.put(("error", report))


def is_memory_error(report: str) -> bool:
    """True when a traceback is an allocator / virtual-memory (page-file) failure, CUDA or CPU."""
    lowered = report.lower()
    return any(token.lower() in lowered for token in _MEMORY_TOKENS)


def resolve_split_device(choice: str) -> str:
    """A concrete `MSSeparator` device (`cpu`, `cuda`, `vulkan` or `mlx`) for a parameter choice.

    `MSSeparator`'s own `auto` never probes torchvulkan, so `auto` is resolved here: CUDA first when
    its torch build is present, then torchvulkan, then Apple Silicon MLX, then CPU. An explicit choice
    whose backend is unavailable falls back to CPU rather than failing mid-run.
    """
    from namioto.analysis import devices

    if choice == "auto":
        if devices.available("cuda"):
            return "cuda"
        if devices.available("vulkan"):
            return "vulkan"
        return "mlx" if mlx_separation_available() else "cpu"
    if choice == "cuda":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "vulkan":
        return "vulkan" if devices.torch_target("vulkan") == "vulkan" else "cpu"
    if choice == "mlx":
        return "mlx" if mlx_separation_available() else "cpu"
    return "cpu"


def mlx_separation_available() -> bool:
    """Whether `pymss` can run its `mlx` (`mlx_full`) separator backend on this machine."""
    import sys

    if sys.platform != "darwin":
        return False
    try:
        import mlx.core  # noqa: F401
        import torch
    except Exception:
        return False
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def _register_vulkan_device() -> bool:
    """Teach pymss's private-accelerator profile table about `vulkan` before `MSSeparator` loads.

    pymss discovers private devices through `pymss_core.device` (the mechanism it already uses for
    NPU, MLU and TPU): a `DeviceProfile` with `plugin="torchvulkan"` makes its `_select_private_device`
    import torchvulkan (registering `torch.vulkan`) and select `vulkan:0`. The conservative flags keep
    pymss on the code paths we verified on torchvulkan: `complex_fft=False` uses real `rfft`/`irfft`
    instead of complex STFT/ISTFT, windows are built on CPU (`window_on_device=False`), and AMP stays
    off for fp32 accuracy. Must run before `import pymss` builds `pymss.separator.SUPPORTED_DEVICES`.
    """
    try:
        import pymss_core.device as core_device
    except ImportError:
        return False

    vendor = "vulkan"
    if vendor not in core_device._PROFILES:
        core_device._PROFILES[vendor] = core_device.DeviceProfile(
            vendor,
            vendor,
            plugin="torchvulkan",
            complex_fft=False,
            amp=False,
            channels_last=False,
            window_on_device=False,
            fft_result_check=False,
            multi_device=False,
        )
    if vendor not in core_device.DEVICE_ALIASES:
        core_device.DEVICE_ALIASES = (*core_device.DEVICE_ALIASES, vendor)
    core_device.ALIAS_TO_VENDOR.setdefault(vendor, vendor)
    core_device._DEVICE_TYPE_VENDOR.setdefault(vendor, vendor)
    core_device.clear_device_cache()
    return True


def _allow_vulkan_in_separator_module() -> None:
    """Add `vulkan` to pymss's runtime private-vendor allow-list (idempotent, for late imports)."""
    try:
        import pymss.separator as separator_module
    except Exception:
        return
    if "vulkan" not in separator_module._VENDOR_ALIASES:
        separator_module._VENDOR_ALIASES = frozenset(set(separator_module._VENDOR_ALIASES) | {"vulkan"})
    # SUPPORTED_DEVICES is captured from backends at import time; keep it in step as well
    if "vulkan" not in separator_module.SUPPORTED_DEVICES:
        with contextlib.suppress(AttributeError):
            separator_module.SUPPORTED_DEVICES = tuple(separator_module.SUPPORTED_DEVICES) + ("vulkan",)


def _split(
    audio: str,
    model: str,
    device: str,
    notice: Callable[[], None],
    progress: Callable[[int, int, str], None],
    time_range: tuple[float, float] | None = None,
) -> tuple[int, dict[str, Any]]:
    """The audio as a sample rate and its stems: the model's own step, shared by the child and the CLI.

    `notice` is called once the weights are on disk, because the download itself reports nothing:
    the caller turns that into the message its own audience reads.
    """
    device = resolve_split_device(device)
    if device == "vulkan":
        _register_vulkan_device()
    for name in THREAD_VARIABLES:
        os.environ.setdefault(name, "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    previous_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if device == "cpu":
        # a CPU run must not bring up a CUDA context or reserve GPU driver memory it never uses
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import pymss

        if device == "vulkan":
            _allow_vulkan_in_separator_module()
        pymss.download_model(model, model_dir=str(models_root()))
        notice()
        separator = pymss.MSSeparator.from_model_name(
            model,
            model_dir=str(models_root()),
            download=False,
            device=device,
            output_format="wav",
            progress_callback=progress,
        )
        try:
            rate = int(separator.config.audio.get("sample_rate", 44100))
            if time_range is None:
                mix, _ = pymss.load_audio(audio, sr=rate, mono=False)
            else:
                start, end = time_range
                mix, _ = pymss.load_audio(audio, sr=rate, mono=False, offset=start, duration=end - start)
            results = separator.separate(mix, pbar=False)
        finally:
            separator.close()
        if device == "vulkan":
            try:
                import torchvulkan

                torchvulkan.empty_cache()
            except Exception:
                pass
    finally:
        if device == "cpu":
            if previous_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous_visible
    # a two-stem model answers with "Vocals" and "Instrumental", a four-stem one in lowercase
    stems = {str(name).lower(): audio_array for name, audio_array in results.items()}
    name, summed = instrumental(stems)
    stems[name] = summed
    return rate, stems


def _write(
    audio: str,
    model: str,
    rate: int,
    stems: dict[str, Any],
    target: pathlib.Path | None = None,
    manifest: bool = True,
) -> dict[str, pathlib.Path]:
    """Every stem as a float wav, then the manifest: a half-written set is never offered as a cache."""
    import pymss

    folder = stems_dir(audio, model) if target is None else target
    folder.mkdir(parents=True, exist_ok=True)
    written: dict[str, pathlib.Path] = {}
    for name in sorted(stems):
        path = folder / f"{name}.wav"
        pymss.save_audio(str(path), stems[name], rate, "wav", {"wav_bit_depth": "FLOAT"})
        written[name] = path
    if not manifest:
        return written
    write_json(
        {
            "version": STORE_VERSION,
            "audio": str(resolved(audio)),
            "stamp": list(file_stamp(audio)),
            "model": model,
            "rate": rate,
            "stems": {name: path.name for name, path in written.items()},
        },
        folder / MANIFEST,
    )
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="namioto-cli separate", description="Separate an audio file into the stems a transcription engine wants"
    )
    parser.add_argument("audio", type=pathlib.Path, help="audio file to separate")
    parser.add_argument("--model", help="separator from pymss's supported catalog; $NAMIOTO_SEPARATION_MODEL wins")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "vulkan", "mlx"),
        default="auto",
        help="run on the CPU, a CUDA GPU, a Vulkan GPU (torchvulkan), or Apple Silicon MLX",
    )
    parser.add_argument("--out", type=pathlib.Path, help="directory to write the stems into")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model = model_name(args.model)
    if model not in known_model_names():
        print(f"No model to use: unknown separation model {model!r} (not in pymss's supported list)", file=sys.stderr)
        return 2
    try:
        rate, stems = _split(
            str(args.audio),
            model,
            args.device,
            lambda: print("  model ready", file=sys.stderr),
            lambda done, total, _message: print(f"  chunks {done}/{total}", file=sys.stderr),
        )
    except ModuleNotFoundError:
        print(f"No separator to use: {MISSING}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"No separator to use: {error}", file=sys.stderr)
        return 2
    # into the cache when no directory is given, so a later transcription finds the stems again; a
    # directory of the caller's own is written without a manifest, which is what makes a set a cache
    target = stems_dir(str(args.audio), model) if args.out is None else args.out
    written = _write(str(args.audio), model, rate, stems, target, manifest=args.out is None)
    for path in written.values():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
