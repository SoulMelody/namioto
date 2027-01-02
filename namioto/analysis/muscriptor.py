# SPDX-License-Identifier: AGPL-3.0-only
"""Instrument transcription with MuScriptor GGUF weights through the audio.cpp CLI.

GAME hears one singing voice. MuScriptor hears instruments, and answers with one part per instrument
it kept. The model runs inside the prebuilt `audiocpp_cli` from https://github.com/0xShug0/audio.cpp
(Apache-2.0) over `audio-cpp/audio.cpp-gguf`'s F32 GGUF conversions; both are pinned and verified by
SHA-256 on first use, so no `muscriptor` package, `torch` or local compiler is needed. On Windows and
Linux x64 the accelerator backend is Vulkan (one runtime for NVIDIA, AMD and Intel GPUs); Apple
Silicon uses Metal; everything else falls back to CPU.

Nothing here is imported by the GUI. The CLI is reached only inside `load` and `extract`, which a
spawned process calls. The weights are a separate work under CC BY-NC 4.0 and are not shipped; they
are fetched from the Hugging Face endpoint the network settings name (`namioto.net.hf_url`), or read
from a path given with `--model` or `$NAMIOTO_MUSCRIPTOR_MODEL`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from namioto import net
from namioto.analysis import devices
from namioto.analysis.notes import Note, Part, quantized_parts, save_parts
from namioto.utils import data_dir

MODEL_SIZES = ("small", "medium", "large")
MODEL_FILES = ("muscriptor-small-f32.gguf", "muscriptor-medium-f32.gguf", "muscriptor-large-f32.gguf")
# the instruments the released tokenizer knows, with the General MIDI program each one is written as
INSTRUMENTS: dict[str, int] = {
    "acoustic_piano": 0,
    "electric_piano": 2,
    "chromatic_percussion": 8,
    "organ": 16,
    "acoustic_guitar": 24,
    "clean_electric_guitar": 26,
    "distorted_electric_guitar": 29,
    "acoustic_bass": 32,
    "electric_bass": 33,
    "violin": 40,
    "viola": 41,
    "cello": 42,
    "contrabass": 43,
    "orchestral_harp": 46,
    "timpani": 47,
    "string_ensemble": 48,
    "synth_strings": 50,
    "voice": 52,
    "orchestra_hit": 55,
    "trumpet": 56,
    "trombone": 57,
    "tuba": 58,
    "french_horn": 60,
    "brass_section": 61,
    "soprano_and_alto_sax": 64,
    "tenor_sax": 66,
    "baritone_sax": 67,
    "oboe": 68,
    "english_horn": 69,
    "bassoon": 70,
    "clarinet": 71,
    "flutes": 73,
    "synth_lead": 80,
    "synth_pad": 88,
    "drums": 0,
}
# the three pinned F32 GGUF conversions; all share one repository and one revision
_WEIGHTS_REPO = "audio-cpp/audio.cpp-gguf"
_WEIGHTS_REVISION = "0dc9c9307387635eb7731ae879671026c6994824"
_WEIGHTS_DIR = "MuScriptor-Small-GGUF"
# file name, byte size and Hugging Face LFS SHA-256 per size
_WEIGHTS: dict[str, tuple[str, int, str]] = {
    "small": (
        "muscriptor-small-f32.gguf",
        411_908_672,
        "4bff6f1c45b445e144c176434fbe27614ad6c4686e03f99ee11b17e15163fba2",
    ),
    "medium": (
        "muscriptor-medium-f32.gguf",
        1_228_154_944,
        "24302a7d9c6a78c1db2ca0d29c6e48c9fddbf35ff937f56358b0b125d2250ce9",
    ),
    "large": (
        "muscriptor-large-f32.gguf",
        5_465_656_576,
        "570e1048c5d9c01c6a8f698d5c0bfd9d4d5927a20bfbf2bb0c2b99f17bb9c971",
    ),
}
# the prebuilt audio.cpp runtime: tag and per (OS, architecture, backend) archive
AUDIO_CPP_TAG = "v0.9.10-preview"
ENV_AUDIOCPP_BIN = "NAMIOTO_AUDIOCPP_BIN"


@dataclass(frozen=True)
class _RuntimeArchive:
    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"https://github.com/0xShug0/audio.cpp/releases/download/{AUDIO_CPP_TAG}/{self.name}"


_RUNTIMES: dict[tuple[str, str, str], _RuntimeArchive] = {
    ("win32", "x86_64", "cpu"): _RuntimeArchive(
        f"audio-{AUDIO_CPP_TAG}-bin-windows-x64-cpu-portable.zip",
        43_041_333,
        "31a4b8efeeaedd77214d04f3b8e41374ff15028bcae4367d7847befac25b8bf4",
    ),
    ("win32", "x86_64", "vulkan"): _RuntimeArchive(
        f"audio-{AUDIO_CPP_TAG}-bin-windows-x64-vulkan-portable.zip",
        60_376_256,
        "3a80ed863d0e1fd348e27234ee64f9846135f12c135acd8e770a66658374e5b2",
    ),
    ("linux", "x86_64", "cpu"): _RuntimeArchive(
        f"audio-{AUDIO_CPP_TAG}-bin-ubuntu-x64-cpu-portable.tar.gz",
        83_219_746,
        "b1ab60359ab20bfd9e0f7cbc2950405fbcdd878c81b8765e07fff6bba340dbaf",
    ),
    ("linux", "x86_64", "vulkan"): _RuntimeArchive(
        f"audio-{AUDIO_CPP_TAG}-bin-ubuntu-x64-vulkan-portable.tar.gz",
        97_058_937,
        "7e402e38c77d9e361ee943096594130ee3ba2df7c296fe209e4dde00952ed703",
    ),
    ("linux", "arm64", "cpu"): _RuntimeArchive(
        f"audio-{AUDIO_CPP_TAG}-bin-ubuntu-arm64-cpu-portable.tar.gz",
        72_982_703,
        "3388a7813fa815331fa8990971f35399d0485384815afabf8d2c33f27b16ad22",
    ),
    ("darwin", "arm64", "metal"): _RuntimeArchive(
        f"audio-{AUDIO_CPP_TAG}-bin-macos-arm64-metal.tar.gz",
        47_503_546,
        "090b762746f191343b185a98378f4c2c69d916f28d4a0cf5c943a90a6414fc9d",
    ),
    ("darwin", "x86_64", "cpu"): _RuntimeArchive(
        f"audio-{AUDIO_CPP_TAG}-bin-macos-x64-cpu.tar.gz",
        50_545_594,
        "6db4eb65a52fe9aa7cf38e826befdc16e6743e977214ca8319013cc4b323a4f4",
    ),
}


def _size(size: str) -> str:
    """A size nobody publishes is a mistake worth raising before touching the disk."""
    if size not in MODEL_SIZES:
        raise ValueError(f"unknown model size {size!r}, expected one of {', '.join(MODEL_SIZES)}")
    return size


def model_dir(size: str) -> pathlib.Path:
    """Where one size is filed, whether or not it has been fetched yet."""
    return data_dir("models", "muscriptor", _size(size))


def _gguf_file(folder: pathlib.Path, size: str) -> pathlib.Path | None:
    """The GGUF checkpoint of `size` inside `folder`, or None when it is not there."""
    exact = folder / _WEIGHTS[size][0]
    if exact.is_file():
        return exact
    matches = sorted(folder.glob("*.gguf"))
    return matches[0] if len(matches) == 1 else None


def is_installed(size: str) -> bool:
    return _gguf_file(model_dir(size), _size(size)) is not None


def resolve_model(
    path: str | pathlib.Path | None = None,
    size: str = "small",
    *,
    download: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> pathlib.Path:
    """The directory to load one size from.

    An explicit path or `$NAMIOTO_MUSCRIPTOR_MODEL` wins, then an already installed size, and only
    then a download of that size into the data directory.
    """
    chosen = _size(size)
    for candidate in (path, os.environ.get("NAMIOTO_MUSCRIPTOR_MODEL") or None):
        if candidate is not None:
            return _whole(pathlib.Path(candidate), chosen)
    target = model_dir(chosen)
    if is_installed(chosen):
        return target
    if not download:
        raise FileNotFoundError(f"no MuScriptor {chosen} checkpoint in {target}")
    return install(chosen, progress)


def install(size: str, progress: Callable[[int, int], None] | None = None) -> pathlib.Path:
    """Fetch one size's F32 GGUF into the data directory, through the endpoint in force."""
    chosen = _size(size)
    name, expected_size, expected_sha = _WEIGHTS[chosen]
    target = model_dir(chosen)
    target.mkdir(parents=True, exist_ok=True)
    destination = target / name
    if not (destination.is_file() and destination.stat().st_size == expected_size):
        net.download_file(
            net.hf_url(_WEIGHTS_REPO, _WEIGHTS_REVISION, f"{_WEIGHTS_DIR}/{name}"),
            destination,
            expected_size=expected_size,
            label=f"MuScriptor {chosen}",
            progress=progress,
        )
    digest = _sha256(destination)
    if digest != expected_sha:
        destination.unlink(missing_ok=True)
        raise ValueError(f"{name} SHA-256 mismatch: expected {expected_sha}, got {digest}")
    return target


def _whole(directory: pathlib.Path, size: str) -> pathlib.Path:
    """A directory is a checkpoint for `size` only when it holds the matching GGUF file."""
    folder = directory.parent if directory.is_file() else directory
    found = directory if directory.is_file() and directory.suffix.lower() == ".gguf" else _gguf_file(folder, size)
    if found is None or not found.is_file():
        raise FileNotFoundError(f"{folder} is not a MuScriptor {size} checkpoint: missing {_WEIGHTS[size][0]}")
    return folder


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _os_key() -> str:
    if sys.platform == "win32":
        return "win32"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _arch_key() -> str:
    return "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"


def runtime_backend(device: str) -> str:
    """The audio.cpp backend a device key runs on: Vulkan on Windows/Linux x64, Metal on Apple Silicon."""
    key = devices.canonical_key(device)
    if key == "cpu":
        return "cpu"
    if sys.platform == "darwin":
        return "metal" if _arch_key() == "arm64" else "cpu"
    if _arch_key() == "x86_64":
        return "vulkan"
    return "cpu"


def _runtime_archive(backend: str) -> _RuntimeArchive:
    key = (_os_key(), _arch_key(), backend)
    found = _RUNTIMES.get(key)
    if found is None and backend != "cpu":
        found = _RUNTIMES.get((key[0], key[1], "cpu"))
    if found is None:
        raise ValueError(f"audio.cpp has no pinned prebuilt runtime for {key[0]} {key[1]} ({backend})")
    return found


def runtime_dir(backend: str) -> pathlib.Path:
    return data_dir("audio-cpp", f"{AUDIO_CPP_TAG}-{backend}")


def _cli_name() -> str:
    return "audiocpp_cli.exe" if sys.platform == "win32" else "audiocpp_cli"


def _binary_in(folder: pathlib.Path) -> pathlib.Path | None:
    direct = folder / _cli_name()
    if direct.is_file():
        return direct
    return next(folder.rglob(_cli_name()), None) if folder.is_dir() else None


def installed_binary(backend: str) -> pathlib.Path | None:
    """The installed audio.cpp CLI for `backend`, without downloading anything."""
    override = os.environ.get(ENV_AUDIOCPP_BIN, "").strip()
    if override:
        path = pathlib.Path(override).expanduser()
        return _binary_in(path) if path.is_dir() else (path if path.is_file() else None)
    return _binary_in(runtime_dir(backend))


def resolve_binary(backend: str, progress: Callable[[int, int], None] | None = None) -> pathlib.Path:
    """The audio.cpp CLI for `backend`: env override, installed copy, or a verified download."""
    found = installed_binary(backend)
    if found is not None:
        return found
    override = os.environ.get(ENV_AUDIOCPP_BIN, "").strip()
    if override:
        raise FileNotFoundError(f"{ENV_AUDIOCPP_BIN} points to no {_cli_name()} at {override}")
    archive = _runtime_archive(backend)
    target = runtime_dir(backend)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".audio-cpp-fetch-") as work:
        staging = pathlib.Path(work)
        bundle = staging / archive.name
        net.download_file(
            net.mirrored(archive.url),
            bundle,
            expected_size=archive.size,
            label=archive.name,
            progress=progress,
        )
        digest = _sha256(bundle)
        if digest != archive.sha256:
            raise ValueError(
                f"audio.cpp archive SHA-256 mismatch ({archive.name}): expected {archive.sha256}, got {digest}"
            )
        unpacked = staging / "unpacked"
        unpacked.mkdir()
        _extract_native(bundle, unpacked)
        binary = _binary_in(unpacked)
        if binary is None:
            raise RuntimeError(f"{archive.name} did not contain {_cli_name()}")
        target.mkdir(parents=True, exist_ok=True)
        for entry in unpacked.iterdir():
            destination = target / entry.name
            if destination.exists():
                destination.unlink()
            shutil.move(str(entry), str(destination))
    installed = _binary_in(target)
    if installed is None:
        raise RuntimeError(f"failed to place {_cli_name()} in {target}")
    if sys.platform != "win32":
        installed.chmod(0o755)
    return installed


def _native_member(name: str) -> bool:
    """Whether an archive entry is the CLI or a runtime library it loads beside itself."""
    base = name.rsplit("/", 1)[-1].lower()
    if base == _cli_name().lower():
        return True
    return base.endswith((".dll", ".dylib", ".metallib")) or ".so" in base


def _extract_native(archive: pathlib.Path, target: pathlib.Path) -> None:
    """Extract only the CLI and its native libraries, flat, leaving bundled tools/docs out."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as package:
            for info in package.infolist():
                if info.is_dir() or not _native_member(info.filename):
                    continue
                name = info.filename.rsplit("/", 1)[-1]
                with package.open(info) as source, (target / name).open("wb") as out:
                    shutil.copyfileobj(source, out)
        return
    with tarfile.open(archive, "r:gz") as package:
        for member in package.getmembers():
            if not member.isfile() or not _native_member(member.name):
                continue
            name = member.name.rsplit("/", 1)[-1]
            source = package.extractfile(member)
            if source is None:
                continue
            with source, (target / name).open("wb") as out:
                shutil.copyfileobj(source, out)


@dataclass
class AudioCppModel:
    """One resolved audio.cpp backend and the MuScriptor GGUF it should load."""

    binary: pathlib.Path
    model_path: pathlib.Path
    backend: str


def load(directory: str | pathlib.Path, device: str = "cpu", progress: Callable[[int, int], None] | None = None):
    """Resolve the audio.cpp runtime for `device` and pin the folder's GGUF path."""
    folder = pathlib.Path(directory)
    folder = folder.parent if folder.is_file() else folder
    size = next((name for name in MODEL_SIZES if _gguf_file(folder, name) is not None), "small")
    gguf = _gguf_file(folder, size)
    if gguf is None:
        gguf = folder / _WEIGHTS[size][0]
    backend = runtime_backend(device)
    binary = resolve_binary(backend, progress=progress)
    return AudioCppModel(binary=binary, model_path=gguf, backend=backend)


# which device index of the Vulkan backend to use, per CLI binary; resolved once per process
_VULKAN_DEVICE_CACHE: dict[str, int] = {}


def _vulkan_device(binary: pathlib.Path) -> int | None:
    """The Vulkan device index to pass: the first discrete GPU, else the first Vulkan device."""
    key = str(binary)
    if key in _VULKAN_DEVICE_CACHE:
        return _VULKAN_DEVICE_CACHE[key]
    try:
        result = subprocess.run(
            [str(binary), "--list-devices", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
        )
        start = result.stdout.find("{")
        if start < 0:
            return None
        payload = json.loads(result.stdout[start:])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    entries = [item for item in payload.get("devices", []) if item.get("backend") == "vulkan"]
    if not entries:
        return None
    chosen = next((item for item in entries if item.get("type") == "gpu"), entries[0])
    _VULKAN_DEVICE_CACHE[key] = int(chosen["index"])
    return _VULKAN_DEVICE_CACHE[key]


def _run_audiocpp(model: AudioCppModel, audio: str | pathlib.Path, instruments: Sequence[str]) -> list[dict]:
    """Run one MuScriptor transcription and return its raw note-event dicts."""
    with tempfile.TemporaryDirectory(prefix="namioto-msc-") as work:
        out = pathlib.Path(work) / "events.json"
        command = [
            str(model.binary),
            "--task",
            "midi",
            "--family",
            "muscriptor",
            "--model",
            str(model.model_path.resolve()),
            "--backend",
            model.backend,
            "--audio",
            str(pathlib.Path(audio).resolve()),
            "--out",
            str(out),
            "--request-option",
            "output_format=json",
            "--request-option",
            "do_sample=false",
            "--request-option",
            "temperature=0",
        ]
        if instruments:
            command += ["--request-option", f"instruments={','.join(instruments)}"]
        if model.backend == "vulkan":
            index = _vulkan_device(model.binary)
            if index is not None:
                command += ["--device", str(index)]
        if model.backend == "cpu":
            command += ["--threads", str(max(1, os.cpu_count() or 4))]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        if result.returncode != 0 or not out.is_file():
            tail = (result.stderr or result.stdout or "").strip().splitlines()[-8:]
            raise RuntimeError(
                f"audio.cpp MuScriptor failed (exit {result.returncode}): {' | '.join(tail) or 'no output'}"
            )
        payload = json.loads(out.read_text(encoding="utf-8"))
    return payload if isinstance(payload, list) else list(payload.get("events", ()))


def _events_to_parts(events: Sequence[dict], time_range: tuple[float, float] | None) -> list[Part]:
    """Pair start/end events into per-instrument notes, clamping to `time_range` in song time."""
    open_notes: dict[object, tuple[str, int, float]] = {}
    found: dict[str, list[Note]] = {}
    for event in events:
        kind = event.get("type")
        if kind == "start":
            open_notes[event.get("index")] = (
                str(event.get("instrument", "")),
                int(event.get("pitch", 0)),
                float(event.get("start_time", 0.0)),
            )
        elif kind == "end":
            start = open_notes.pop(event.get("start_event_index"), None)
            if start is None:
                continue
            instrument, pitch, onset = start
            offset = float(event.get("end_time", onset))
            if instrument not in INSTRUMENTS:
                raise RuntimeError(f"MuScriptor returned an instrument this program has no program for: {instrument}")
            if time_range is not None:
                origin, end = time_range
                onset = max(origin, origin + onset)
                offset = min(end, origin + offset)
                if offset <= onset:
                    continue
            found.setdefault(instrument, []).append((onset, offset, float(pitch)))
    return [
        Part(name, INSTRUMENTS[name], tuple(sorted(notes)))
        for name, notes in found.items()
        if notes
    ]


def extract(
    model: AudioCppModel,
    path: str | pathlib.Path,
    *,
    instruments: Sequence[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    time_range: tuple[float, float] | None = None,
) -> list[Part]:
    """The notes of one audio file, one part per instrument the model kept.

    `instruments` narrows what may be decoded; an empty sequence leaves the choice to the model. A
    name the released tokenizer does not know is refused before the run, rather than dropped inside
    it. A `time_range` excerpt is decoded to a temporary 16 kHz WAV here, the CLI reads that, and
    its note times are shifted back into song time and clamped to the range.
    """
    chosen = _instruments(instruments)
    if progress is not None:
        progress(0, 1)
    if time_range is not None:
        import soundfile as sf

        from namioto.analysis.transcription import load_excerpt

        samples = load_excerpt(path, time_range, 16000)
        with tempfile.TemporaryDirectory(prefix="namioto-msc-clip-") as work:
            excerpt = pathlib.Path(work) / "excerpt.wav"
            sf.write(str(excerpt), samples, 16000, subtype="FLOAT")
            events = _run_audiocpp(model, excerpt, chosen)
    else:
        events = _run_audiocpp(model, path, chosen)
    if progress is not None:
        progress(1, 1)
    return _events_to_parts(events, time_range)


def _instruments(instruments: Sequence[str] | None) -> list[str]:
    chosen = [name for name in (instruments or ()) if name]
    unknown = [name for name in chosen if name not in INSTRUMENTS]
    if unknown:
        raise ValueError(f"unknown instrument {unknown[0]!r}, expected one of {', '.join(INSTRUMENTS)}")
    return chosen


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="namioto-cli muscriptor",
        description="Extract the notes of instruments with MuScriptor's GGUF checkpoints through audio.cpp.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("audio", nargs="?", help="audio file to extract from; leave out to only fetch a model")
    parser.add_argument("-m", "--model", type=pathlib.Path, help="directory or .gguf file holding the MuScriptor model")
    parser.add_argument(
        "--size",
        choices=MODEL_SIZES,
        default="small",
        help="model size to use, downloaded into the data directory when it is not there yet",
    )
    parser.add_argument(
        "--device",
        choices=devices.RUN_CHOICES,
        default="cpu",
        help="run on the CPU, or on the GPU backend the settings name",
    )
    parser.add_argument(
        "--instrument",
        action="append",
        help="keep only this instrument; repeat to keep more, leave out to keep whatever the model hears",
    )
    parser.add_argument("--tempo", type=float, default=120.0, help="tempo used for the MIDI file")
    parser.add_argument(
        "--quantize",
        type=int,
        choices=[1, 2, 4, 8, 16, 32],
        help="snap to a beat grid this many subdivisions per quarter note",
    )
    parser.add_argument("--midi", type=pathlib.Path, help="also write the parts to this MIDI file")
    parser.add_argument("--json", action="store_true", help="print the parts as JSON")
    return parser.parse_args(argv)


def report_download(done: int, total: int) -> None:
    """One line per megabyte on stderr, so a fetch does not look like a hang."""
    megabytes = done // (1 << 20)
    if megabytes != getattr(report_download, "last", -1):
        report_download.last = megabytes
        where = f" of {total // (1 << 20)}" if total else ""
        print(f"  {megabytes}{where} MB", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        folder = resolve_model(args.model, args.size, progress=report_download)
    except (OSError, ValueError) as error:
        print(f"No model to use: {error}", file=sys.stderr)
        return 2
    if args.audio is None:
        print(f"{args.size} model in {folder}")
        return 0
    try:
        model = load(folder, device=devices.resolve(args.device), progress=report_download)
    except (OSError, ValueError) as error:
        print(f"No runtime to use: {error}", file=sys.stderr)
        return 2
    parts = extract(
        model,
        args.audio,
        instruments=args.instrument,
        progress=lambda done, total: print(f"  chunks {done}/{total}", file=sys.stderr),
    )
    grid = None
    if args.quantize:
        parts, unit, phase = quantized_parts(parts, args.tempo, args.quantize)
        grid = (unit, 480 // args.quantize)
        print(f"grid {unit * 1000:.1f} ms, phase {phase * 1000:.1f} ms", file=sys.stderr)
    if args.midi:
        save_parts(args.midi, parts, args.tempo, grid=grid)
    if args.json:
        payload = {
            "parts": [
                {
                    "instrument": part.name,
                    "program": part.program,
                    "notes": [{"onset": onset, "offset": oset, "pitch": pitch} for onset, oset, pitch in part.notes],
                }
                for part in parts
            ]
        }
        json.dump(payload, sys.stdout, indent=2)
        print()
    else:
        total = sum(len(part.notes) for part in parts)
        print(f"{len(parts)} parts, {total} notes")
        for part in parts:
            print(f"  {part.name:24} {len(part.notes):6} notes   program {part.program}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
