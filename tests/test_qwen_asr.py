# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the CrispASR Qwen3-ASR recognizer: GGUF weights, native Vulkan libs and Session wiring."""

from __future__ import annotations

import hashlib
import io
import pathlib
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from namioto.analysis import alignment, qwen_asr


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("CRISPASR_LIB_PATH", raising=False)
    monkeypatch.delenv(qwen_asr.ENV_THREADS, raising=False)
    return tmp_path


def _complete(folder: pathlib.Path, files) -> pathlib.Path:
    for name in files:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    return folder


def _native_name() -> str:
    return "crispasr.dll" if sys.platform == "win32" else "libcrispasr.so"


def test_the_model_directory_is_under_models_and_distinct_per_precision() -> None:
    default = qwen_asr.model_dir()
    assert default.name == "qwen3-asr-0.6b-q4k-crispasr-gguf"
    assert qwen_asr.model_dir("1.7B").name == "qwen3-asr-1.7b-q4k-crispasr-gguf"
    dirs = {qwen_asr.checkpoint(name).directory for name in qwen_asr.ASR_MODELS}
    assert len(dirs) == len(qwen_asr.ASR_MODELS)
    for name in qwen_asr.ASR_MODELS:
        spec = qwen_asr.checkpoint(name)
        assert len(spec.files) == 1 and spec.files[0].endswith(".gguf")
        assert len(spec.sha256) == 64 and spec.size > 0
    field = next(item for item in alignment.PARAMETERS if item.name == "asr_model")
    assert qwen_asr.ASR_MODELS[0] == "0.6B" and field.default == "0.6B"


def test_a_directory_missing_the_gguf_file_is_refused_by_name(tmp_path) -> None:
    folder = tmp_path / "half"
    folder.mkdir()
    with pytest.raises(FileNotFoundError) as error:
        qwen_asr.resolve_model(folder, download=False)
    assert "qwen3-asr-0.6b-q4_k.gguf" in str(error.value)


def test_a_complete_directory_is_used_as_it_is(tmp_path) -> None:
    folder = _complete(tmp_path / "whole", qwen_asr.CHECKPOINT.files)
    assert qwen_asr.resolve_model(folder, download=False) == folder
    assert qwen_asr.is_installed(folder) is True


def test_gguf_download_verifies_sha256_and_size(tmp_path, monkeypatch) -> None:
    payload = b"fake gguf weights"
    spec = qwen_asr.GGUFWeights(
        repo="cstr/test-GGUF",
        revision="rev1",
        files=("model.gguf",),
        directory="test-gguf",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        modelscope_fallback=False,
    )
    monkeypatch.setattr(qwen_asr.GGUFWeights, "model_dir", lambda self: tmp_path / "weights")
    seen_urls = []

    def fake_download(url, destination, **kwargs):
        seen_urls.append((url, kwargs.get("expected_size")))
        destination.write_bytes(payload)
        return destination

    monkeypatch.setattr(qwen_asr.net, "download_file", fake_download)
    folder = spec.resolve()
    assert folder == tmp_path / "weights"
    assert seen_urls[0][1] == len(payload)
    # already complete and hash-verified: resolving again downloads nothing
    spec.resolve()
    assert len(seen_urls) == 1

    # a corrupt cache is refused with a clear mismatch error
    bad_spec = qwen_asr.GGUFWeights(
        repo=spec.repo,
        revision=spec.revision,
        files=spec.files,
        directory=spec.directory,
        size=len(payload),
        sha256="0" * 64,
        modelscope_fallback=False,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bad_spec.install()


def test_vulkan_native_library_download_and_cache(tmp_path, monkeypatch) -> None:
    main = _native_name()
    side = "ggml-vulkan.dll" if sys.platform == "win32" else "libggml-vulkan.so"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"crispasr/{main}", b"main-lib")
        zf.writestr(f"crispasr/{side}", b"vk-lib")
        zf.writestr("crispasr/_binding.py", b"python")  # Python files must not be copied
    payload = buf.getvalue()
    wheel = qwen_asr._WheelLib("crispasr-0.8.61+vulkan-test.whl", len(payload), hashlib.sha256(payload).hexdigest())
    target = tmp_path / "vk-cache"
    monkeypatch.setattr(qwen_asr, "vulkan_lib_dir", lambda: target)
    monkeypatch.setattr(qwen_asr, "_VULKAN_WHEELS", {("win32", "x86_64"): wheel, ("linux", "x86_64"): wheel})
    calls = []

    def fake_download(url, destination, **kwargs):
        calls.append(url)
        destination.write_bytes(payload)
        return destination

    monkeypatch.setattr(qwen_asr.net, "download_file", fake_download)
    monkeypatch.setattr(qwen_asr.net, "mirrored", lambda url: "mirror/" + url)
    lib = qwen_asr.resolve_vulkan_lib()
    assert lib.name == main and lib.parent == target and lib.read_bytes() == b"main-lib"
    assert (target / side).is_file() and not (target / "_binding.py").exists()
    assert calls[0].startswith("mirror/")
    # cached second resolution performs no download
    qwen_asr.resolve_vulkan_lib()
    assert len(calls) == 1

    # explicit CRISPASR_LIB_PATH override wins
    custom = tmp_path / main
    custom.write_bytes(b"custom")
    monkeypatch.setenv("CRISPASR_LIB_PATH", str(custom))
    assert qwen_asr.resolve_vulkan_lib() == custom


def _stub_crispasr(monkeypatch, texts: list[str]):
    calls = {"session": [], "gpu_backend": []}
    transcripts: list = []

    class FakeSession:
        def __init__(self, model_path, lib_path=None, n_threads=4, use_gpu=None):
            self.closed = False
            calls["session"].append({"model_path": model_path, "lib_path": lib_path, "use_gpu": use_gpu})
            calls.setdefault("n_threads", []).append(n_threads)

        def transcribe(self, pcm, rate, language=None):
            transcripts.append((len(pcm), rate, language))
            return [SimpleNamespace(text=texts.pop(0))]

        def close(self):
            self.closed = True
            calls.setdefault("closed", 0)
            calls["closed"] += 1

    fake_mod = SimpleNamespace(
        Session=FakeSession,
        set_gpu_backend=lambda name, lib_path=None: calls["gpu_backend"].append((name, lib_path)),
    )
    monkeypatch.setitem(sys.modules, "crispasr", fake_mod)
    monkeypatch.setattr(qwen_asr, "load_waveform", lambda path: np.zeros(16000, dtype=np.float32))
    return calls, transcripts


def test_cpu_load_uses_bundled_library_and_passes_full_language(tmp_path, monkeypatch) -> None:
    folder = _complete(tmp_path / "whole", qwen_asr.CHECKPOINT.files)
    calls, transcripts = _stub_crispasr(monkeypatch, ["きみのこえ"])
    model = qwen_asr.load(folder, backend="cpu")
    assert model.backend == "cpu"
    info = calls["session"][0]
    assert info["lib_path"] is None and info["use_gpu"] is False
    assert calls["gpu_backend"] == []

    assert qwen_asr.recognize(model, "/tmp/a.wav", "Japanese") == "きみのこえ"
    assert transcripts[0][1:] == (16000, "Japanese")
    model.close()
    assert calls["closed"] == 1
    model.close()
    assert calls["closed"] == 1


def test_vulkan_load_points_session_at_vulkan_library(tmp_path, monkeypatch) -> None:
    folder = _complete(tmp_path / "whole", qwen_asr.CHECKPOINT.files)
    vk_lib = tmp_path / "vk" / _native_name()
    vk_lib.parent.mkdir(parents=True)
    vk_lib.write_bytes(b"lib")
    calls, transcripts = _stub_crispasr(monkeypatch, ["hello"])
    monkeypatch.setattr(qwen_asr, "resolve_vulkan_lib", lambda progress=None: vk_lib)
    model = qwen_asr.load(folder, backend="vulkan")
    info = calls["session"][0]
    assert info["lib_path"] == str(vk_lib) and info["use_gpu"] is True
    assert calls["gpu_backend"][0][0] == "vulkan"
    assert qwen_asr.recognize(model, "/tmp/a.wav") == "hello"
    assert transcripts[0][2] is None
    model.close()


def test_long_audio_is_chunked_and_joined(tmp_path, monkeypatch) -> None:
    folder = _complete(tmp_path / "whole", qwen_asr.CHECKPOINT.files)
    calls, _ = _stub_crispasr(monkeypatch, ["前半", "後半"])
    monkeypatch.setattr(qwen_asr, "split_asr_audio", lambda wav: [wav[:100], wav[100:]])
    model = qwen_asr.load(folder)
    assert qwen_asr.recognize(model, "/tmp/a.wav", "Chinese") == "前半後半"


def test_backends_are_independent_and_unknown_options_refused(tmp_path) -> None:
    assert qwen_asr.ASR_BACKENDS == ("cpu", "vulkan")
    field = next(item for item in alignment.PARAMETERS if item.name == "asr_backend")
    assert field.default == "cpu" and field.choices == ("cpu", "vulkan")
    with pytest.raises(ValueError):
        qwen_asr.validate_backend("cuda")
    with pytest.raises(ValueError):
        qwen_asr.checkpoint("3B")


def test_missing_crispasr_package_raises_module_not_found(tmp_path, monkeypatch) -> None:
    folder = _complete(tmp_path / "whole", qwen_asr.CHECKPOINT.files)
    monkeypatch.setitem(sys.modules, "crispasr", None)
    with pytest.raises(ModuleNotFoundError):
        qwen_asr.load(folder)
