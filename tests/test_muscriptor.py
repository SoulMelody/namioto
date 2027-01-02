# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the MuScriptor side: audio.cpp runtime, GGUF weights and note events."""

from __future__ import annotations

import hashlib
import io
import platform
import sys
import tarfile
import zipfile

import pytest

from namioto.analysis import muscriptor
from namioto.analysis.notes import Part


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("NAMIOTO_MUSCRIPTOR_MODEL", raising=False)
    monkeypatch.delenv(muscriptor.ENV_AUDIOCPP_BIN, raising=False)
    return tmp_path


def test_an_unknown_size_is_refused() -> None:
    with pytest.raises(ValueError):
        muscriptor.model_dir("tiny")


def test_a_checkpoint_is_installed_only_when_its_gguf_is_there(tmp_path) -> None:
    folder = tmp_path / "muscriptor-small"
    folder.mkdir()
    assert muscriptor.is_installed("small") is False

    (folder / "muscriptor-small-f32.gguf").write_bytes(b"weights")
    assert muscriptor._gguf_file(folder, "small") is not None
    assert muscriptor.resolve_model(folder, size="small", download=False) == folder


def test_an_explicit_directory_or_gguf_file_wins_over_a_download(tmp_path) -> None:
    folder = tmp_path / "given"
    folder.mkdir()
    (folder / "muscriptor-large-f32.gguf").write_bytes(b"x")
    assert muscriptor.resolve_model(folder, size="large", download=False) == folder
    assert muscriptor.resolve_model(folder / "muscriptor-large-f32.gguf", size="large", download=False) == folder


def test_a_directory_missing_a_gguf_is_not_a_checkpoint(tmp_path) -> None:
    folder = tmp_path / "empty"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        muscriptor.resolve_model(folder, download=False)


def test_the_weights_are_pinned_per_size() -> None:
    for size in muscriptor.MODEL_SIZES:
        name, size_bytes, digest = muscriptor._WEIGHTS[size]
        assert name == f"muscriptor-{size}-f32.gguf" and size_bytes > 0 and len(digest) == 64
        assert name in muscriptor.MODEL_FILES
    assert muscriptor._WEIGHTS_REVISION and "audio.cpp-gguf" in muscriptor._WEIGHTS_REPO


def test_install_verifies_the_digest_and_skips_present_files(tmp_path, monkeypatch) -> None:
    payload = b"gguf-fake-bytes"
    name, _, _ = muscriptor._WEIGHTS["small"]
    monkeypatch.setattr(
        muscriptor,
        "_WEIGHTS",
        {"small": (name, len(payload), hashlib.sha256(payload).hexdigest())},
    )
    target = tmp_path / "weights"
    monkeypatch.setattr(muscriptor, "model_dir", lambda size: target)
    calls: list[str] = []

    def fake_download(url, destination, **kwargs):
        calls.append(url)
        destination.write_bytes(payload)
        return destination

    monkeypatch.setattr(muscriptor.net, "download_file", fake_download)
    folder = muscriptor.install("small")
    assert folder == target and (folder / name).read_bytes() == payload
    assert len(calls) == 1 and "audio.cpp-gguf" in calls[0]

    # present with the right size + digest: no second download
    muscriptor.install("small")
    assert len(calls) == 1

    # a corrupt file of the right size but wrong digest is rejected and removed
    (target / name).write_bytes(b"rotten" + b"x" * (len(payload) - len(b"rotten")))
    bad_download = lambda url, dest, **kw: dest.write_bytes(b"*" * len(payload))  # noqa: E731
    monkeypatch.setattr(muscriptor.net, "download_file", bad_download)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        muscriptor.install("small")
    assert not (target / name).exists()


def test_runtime_backend_maps_platforms(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    assert muscriptor.runtime_backend("cpu") == "cpu"
    assert muscriptor.runtime_backend("cuda") == "vulkan"
    assert muscriptor.runtime_backend("webgpu") == "vulkan"
    assert muscriptor.runtime_backend("directml") == "vulkan"

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert muscriptor.runtime_backend("cpu") == "cpu"
    assert muscriptor.runtime_backend("webgpu") == "metal"

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert muscriptor.runtime_backend("webgpu") == "cpu"

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert muscriptor.runtime_backend("openvino") == "cpu"


def test_the_pinned_runtimes_exist_for_every_platform() -> None:
    assert ("win32", "x86_64", "cpu") in muscriptor._RUNTIMES
    assert ("win32", "x86_64", "vulkan") in muscriptor._RUNTIMES
    assert ("linux", "x86_64", "cpu") in muscriptor._RUNTIMES
    assert ("linux", "x86_64", "vulkan") in muscriptor._RUNTIMES
    assert ("darwin", "arm64", "metal") in muscriptor._RUNTIMES
    assert ("linux", "arm64", "cpu") in muscriptor._RUNTIMES


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buffer.getvalue()


def test_resolve_binary_extracts_only_the_cli_and_libraries(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    cli = muscriptor._cli_name()
    payload = _zip_bytes(
        {
            f"{cli}": b"exe",
            "ggml-vulkan.dll": b"dll",
            "ggml-cpu.dll": b"cpu-dll",
            "tools/model_manager_v2.py": b"script",
            "model_specs/muscriptor.json": b"spec",
            "LICENSE": b"license",
        }
    )
    archive = muscriptor._RuntimeArchive("audio-test-win-vulkan.zip", len(payload), hashlib.sha256(payload).hexdigest())
    monkeypatch.setitem(muscriptor._RUNTIMES, ("win32", "x86_64", "vulkan"), archive)
    target = tmp_path / "runtime"
    monkeypatch.setattr(muscriptor, "runtime_dir", lambda backend: target)
    seen: list[str] = []

    def fake_download(url, destination, **kwargs):
        seen.append(url)
        destination.write_bytes(payload)
        return destination

    monkeypatch.setattr(muscriptor.net, "download_file", fake_download)
    monkeypatch.setattr(muscriptor.net, "mirrored", lambda url: "mirror/" + url)
    found = muscriptor.resolve_binary("vulkan")
    assert found == target / cli and found.read_bytes() == b"exe"
    assert (target / "ggml-vulkan.dll").is_file() and (target / "ggml-cpu.dll").is_file()
    assert not (target / "tools").exists() and not (target / "model_specs").exists()
    assert seen and seen[0].startswith("mirror/")
    # cached: a second call does not fetch again
    muscriptor.resolve_binary("vulkan")
    assert len(seen) == 1


def test_resolve_binary_extracts_tar_gz_runtimes(tmp_path, monkeypatch) -> None:
    payload = io.BytesIO()
    entries = (
        ("bin/audiocpp_cli", b"#!/bin/sh\n"),
        ("bin/libggml.so", b"so"),
        ("bin/libggml.so.1", b"so1"),
        ("bin/tools/x.py", b"x"),
    )
    with tarfile.open(fileobj=payload, mode="w:gz") as tf:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    blob = payload.getvalue()
    archive = muscriptor._RuntimeArchive("audio-test-linux.tar.gz", len(blob), hashlib.sha256(blob).hexdigest())
    monkeypatch.setitem(muscriptor._RUNTIMES, ("linux", "x86_64", "cpu"), archive)
    target = tmp_path / "runtime"
    monkeypatch.setattr(muscriptor, "runtime_dir", lambda backend: target)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(muscriptor.net, "download_file", lambda url, dest, **kw: dest.write_bytes(blob))
    monkeypatch.setattr(muscriptor.net, "mirrored", lambda url: url)
    found = muscriptor.resolve_binary("cpu")
    assert found.name == "audiocpp_cli" and (target / "libggml.so").is_file() and (target / "libggml.so.1").is_file()
    assert not (target / "tools").exists()


def test_env_binary_override_skips_the_download(tmp_path, monkeypatch) -> None:
    binary = tmp_path / muscriptor._cli_name()
    binary.write_bytes(b"x")
    monkeypatch.setenv(muscriptor.ENV_AUDIOCPP_BIN, str(tmp_path))
    assert muscriptor.resolve_binary("vulkan") == binary
    monkeypatch.setenv(muscriptor.ENV_AUDIOCPP_BIN, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        muscriptor.resolve_binary("cpu")


def test_load_pins_the_gguf_and_backend(tmp_path, monkeypatch) -> None:
    folder = tmp_path / "weights"
    folder.mkdir()
    (folder / "muscriptor-medium-f32.gguf").write_bytes(b"x")
    binary = tmp_path / "audiocpp_cli"
    binary.write_bytes(b"x")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(muscriptor, "resolve_binary", lambda backend, progress=None: binary)
    model = muscriptor.load(folder, device="webgpu")
    assert model.backend == "vulkan" and model.binary == binary
    assert model.model_path.name == "muscriptor-medium-f32.gguf"


def test_events_become_one_part_per_instrument(monkeypatch) -> None:
    events = [
        {"type": "start", "pitch": 60, "start_time": 0.0, "index": 0, "instrument": "violin"},
        {"type": "start", "pitch": 48, "start_time": 0.5, "index": 1, "instrument": "cello"},
        {"type": "end", "end_time": 0.5, "start_event_index": 0},
        {"type": "end", "end_time": 1.0, "start_event_index": 1},
    ]
    model = muscriptor.AudioCppModel(binary=tmp_path_bin(), model_path=tmp_path_gguf(), backend="cpu")
    seen: list = []
    monkeypatch.setattr(muscriptor, "_run_audiocpp", lambda m, path, instr: events)
    parts = muscriptor.extract(model, "/tmp/song.wav", progress=lambda done, total: seen.append((done, total)))
    assert parts == [
        Part("violin", 40, ((0.0, 0.5, 60.0),)),
        Part("cello", 42, ((0.5, 1.0, 48.0),)),
    ]
    assert seen == [(0, 1), (1, 1)]


def test_time_range_clamps_each_part_in_song_time(monkeypatch) -> None:
    events = [
        {"type": "start", "pitch": 60, "start_time": 0.0, "index": 0, "instrument": "violin"},
        {"type": "end", "end_time": 0.5, "start_event_index": 0},
        {"type": "start", "pitch": 48, "start_time": 0.25, "index": 1, "instrument": "cello"},
        {"type": "end", "end_time": 2.0, "start_event_index": 1},
        {"type": "start", "pitch": 55, "start_time": 1.25, "index": 2, "instrument": "cello"},
        {"type": "end", "end_time": 1.5, "start_event_index": 2},
    ]
    model = muscriptor.AudioCppModel(binary=tmp_path_bin(), model_path=tmp_path_gguf(), backend="cpu")

    def fake_run(m, audio, instruments):
        # the excerpt is decoded to a temporary 16 kHz WAV and given to the CLI
        assert str(audio).endswith("excerpt.wav")
        return events

    monkeypatch.setattr(muscriptor, "_run_audiocpp", fake_run)
    monkeypatch.setattr("namioto.analysis.transcription.load_excerpt", lambda path, span, sr: _excerpt_samples())
    parts = muscriptor.extract(model, "/tmp/song.wav", time_range=(1.25, 2.0))
    assert parts == [
        Part("violin", 40, ((1.25, 1.75, 60.0),)),
        Part("cello", 42, ((1.5, 2.0, 48.0),)),
    ]


def test_an_instrument_the_model_does_not_know_is_refused() -> None:
    with pytest.raises(ValueError):
        muscriptor.extract(object(), "/tmp/song.wav", instruments=("bagpipe",))


def test_an_unknown_instrument_in_events_is_refused(monkeypatch) -> None:
    events = [
        {"type": "start", "pitch": 60, "start_time": 0.0, "index": 0, "instrument": "program_52"},
        {"type": "end", "end_time": 0.5, "start_event_index": 0},
    ]
    model = muscriptor.AudioCppModel(binary=tmp_path_bin(), model_path=tmp_path_gguf(), backend="cpu")
    monkeypatch.setattr(muscriptor, "_run_audiocpp", lambda m, path, instr: events)
    with pytest.raises(RuntimeError, match="program_52"):
        muscriptor.extract(model, "/tmp/song.wav")


def test_vulkan_picks_the_discrete_gpu(monkeypatch) -> None:
    import json
    import subprocess

    devices = {
        "devices": [
            {"backend": "vulkan", "index": 0, "description": "Intel Iris Xe", "type": "igpu"},
            {"backend": "vulkan", "index": 1, "description": "NVIDIA RTX", "type": "gpu"},
        ]
    }

    class Result:
        stdout = "noise\n" + json.dumps(devices)

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: Result())
    monkeypatch.setattr(muscriptor, "_VULKAN_DEVICE_CACHE", {})
    assert muscriptor._vulkan_device(muscriptor.pathlib.Path("cli")) == 1


def tmp_path_bin():
    return muscriptor.pathlib.Path("cli")


def tmp_path_gguf():
    return muscriptor.pathlib.Path("model.gguf")


def _excerpt_samples():
    import numpy as np

    return np.zeros(12000, dtype=np.float32)


def test_module_docstring_mentions_audio_cpp() -> None:
    assert "audio.cpp" in (muscriptor.__doc__ or "")


def test_saving_overlapping_out_of_order_parts_to_midi_never_hangs(tmp_path) -> None:
    """Overlapping chord notes out of order used to feed negative deltas into _vlq (infinite loop)."""
    from namioto.analysis.notes import save_parts

    parts = [
        Part("acoustic_piano", 0, ((5.27, 5.62, 62), (5.95, 6.26, 67), (6.26, 6.92, 43), (5.62, 6.92, 60))),
    ]
    out = tmp_path / "parts.mid"
    save_parts(out, parts, 120.0)
    data = out.read_bytes()
    assert data[:4] == b"MThd" and data[-3:] == b"\xff\x2f\x00"
