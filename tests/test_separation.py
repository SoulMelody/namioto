# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the separation side: where the stems are filed, what a run writes, and what it reports.

`pymss` is not installed in the test environment and would pull a torch build in if it were, so a
module with just the attributes `separation` reads is put in its place. That is what the child
imports, so the whole `separate` path runs without a model.
"""

from __future__ import annotations

import json
import pathlib
import queue
import sys
import types

import numpy
import pytest

from namioto.analysis import separation, transcription


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    from namioto.analysis import devices

    # No real GPU probe, including when separate() uses the default "auto".
    monkeypatch.setattr(devices, "torch_target", lambda key: "cpu")
    monkeypatch.setattr(devices, "available", lambda key: False)
    monkeypatch.setattr(devices, "webgpu_available", lambda: False)
    monkeypatch.setattr(separation, "mlx_separation_available", lambda: False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("NAMIOTO_SEPARATION_MODEL", raising=False)
    return tmp_path


@pytest.fixture
def audio(tmp_path) -> pathlib.Path:
    path = tmp_path / "song.wav"
    path.write_bytes(b"RIFF0000WAVE")
    return path


def fake_pymss(monkeypatch, results=None):
    """A stand-in for the package: what `separation` imports, and a separator that returns what it is told."""
    seen: dict[str, object] = {}
    stems = results or {"Vocals": numpy.ones((2, 4)), "Instrumental": numpy.zeros((2, 4))}

    class FakeSeparator:
        def __init__(self):
            self.config = types.SimpleNamespace(audio={"sample_rate": 44100})
            self.closed = False

        @classmethod
        def from_model_name(cls, model, **kwargs):
            seen["model"] = model
            seen["kwargs"] = kwargs
            return cls()

        def separate(self, mix, pbar=False):
            seen["mix"] = mix
            seen["pbar"] = pbar
            return dict(stems)

        def close(self):
            seen["closed"] = True

    def download_model(model, model_dir=None, **_kwargs):
        seen["download"] = (model, model_dir)
        return {"entry": None, "downloaded": [], "skipped": []}

    def load_audio(path, sr=None, mono=False):
        seen["load"] = (path, sr, mono)
        return numpy.zeros((2, 8)), sr

    def save_audio(path, data, sr, output_format, audio_params):
        seen.setdefault("saved", []).append((pathlib.Path(path).name, numpy.shape(data), sr, output_format))
        # a real file, because the manifest check is about what is on disk
        pathlib.Path(path).write_bytes(b"wav")

    module = types.ModuleType("pymss")
    module.download_model = download_model
    module.MSSeparator = FakeSeparator
    module.load_audio = load_audio
    module.save_audio = save_audio
    monkeypatch.setitem(sys.modules, "pymss", module)
    return seen


def drain(channel: queue.Queue) -> list[tuple]:
    messages = []
    while True:
        try:
            messages.append(channel.get_nowait())
        except queue.Empty:
            return messages


def write_manifest(audio: pathlib.Path, model: str, stems: dict[str, str]) -> pathlib.Path:
    """A manifest as a finished run leaves it, written by hand so a check needs no model."""
    folder = separation.stems_dir(str(audio), model)
    folder.mkdir(parents=True, exist_ok=True)
    for name in stems.values():
        (folder / name).write_bytes(b"wav")
    (folder / separation.MANIFEST).write_text(
        json.dumps(
            {
                "version": separation.STORE_VERSION,
                "audio": str(audio),
                "stamp": list(separation.file_stamp(str(audio))),
                "model": model,
                "rate": 44100,
                "stems": stems,
            }
        ),
        encoding="utf-8",
    )
    return folder


def test_an_unknown_model_is_refused_with_a_readable_message(monkeypatch, audio) -> None:
    monkeypatch.setenv("NAMIOTO_SEPARATION_MODEL", "nope.ckpt")
    channel: queue.Queue = queue.Queue()

    separation.separate(str(audio), separation.default_parameters(), channel)

    messages = drain(channel)
    assert messages[-1][0] == "error"
    assert "unknown separation model 'nope.ckpt'" in messages[-1][1]
    assert any(kind == "log" and "nope.ckpt" in text for kind, text in messages)


def test_find_stems_without_a_manifest_is_no_stems(audio) -> None:
    assert separation.find_stems(str(audio), separation.MODELS[0]) is None


def test_find_stems_after_the_audio_changed_is_no_stems(audio) -> None:
    write_manifest(audio, separation.MODELS[0], {"vocals": "vocals.wav", "instrumental": "instrumental.wav"})
    assert separation.find_stems(str(audio), separation.MODELS[0]) is not None

    audio.write_bytes(b"RIFF0000WAVE-more")  # the same path, a different file

    assert separation.find_stems(str(audio), separation.MODELS[0]) is None


def test_find_stems_with_a_missing_wav_is_no_stems(audio) -> None:
    folder = write_manifest(audio, separation.MODELS[0], {"vocals": "vocals.wav"})
    (folder / "vocals.wav").unlink()

    assert separation.find_stems(str(audio), separation.MODELS[0]) is None


def test_find_stems_returns_the_paths_of_a_good_manifest(audio) -> None:
    model = separation.MODELS[0]
    folder = write_manifest(audio, model, {"vocals": "vocals.wav", "instrumental": "instrumental.wav"})

    found = separation.find_stems(str(audio), model)

    assert found == {"vocals": folder / "vocals.wav", "instrumental": folder / "instrumental.wav"}
    assert separation.stem_key(str(audio)) in str(folder)


def test_instrumental_is_the_stem_a_two_stem_model_names() -> None:
    stems = {"vocals": numpy.ones(4), "instrumental": numpy.zeros(4)}

    name, found = separation.instrumental(stems)

    assert name == "instrumental"
    assert found is stems["instrumental"]


def test_instrumental_sums_what_is_left_after_the_voice() -> None:
    stems = {
        "vocals": numpy.full(4, 100.0),
        "bass": numpy.ones(4),
        "drums": numpy.full(4, 2.0),
        "other": numpy.full(4, 3.0),
    }

    name, found = separation.instrumental(stems)

    assert name == "instrumental"
    assert found == pytest.approx(numpy.full(4, 6.0))


def test_instrumental_with_only_vocals_names_what_it_got() -> None:
    with pytest.raises(ValueError, match="vocals"):
        separation.instrumental({"vocals": numpy.ones(4)})


def test_input_for_reads_the_stem_each_engine_hears() -> None:
    stems = {"vocals": pathlib.Path("vocals.wav"), "instrumental": pathlib.Path("instrumental.wav")}

    assert transcription.input_for("game", stems) == pathlib.Path("vocals.wav")
    assert transcription.input_for("muscriptor", stems) == pathlib.Path("instrumental.wav")


def test_input_for_a_missing_stem_names_the_engine_and_what_there_is() -> None:
    with pytest.raises(ValueError, match="game"):
        transcription.input_for("game", {"drums": pathlib.Path("drums.wav")})


def test_separate_writes_the_stems_and_the_manifest(monkeypatch, audio) -> None:
    seen = fake_pymss(monkeypatch)
    channel: queue.Queue = queue.Queue()

    separation.separate(str(audio), separation.default_parameters(), channel)

    messages = drain(channel)
    kinds = [message[0] for message in messages]
    assert kinds[-1] == "done"
    assert kinds.count("progress") >= 1
    assert messages[0][0] == "log"
    assert all(kind in ("log", "progress", "done") for kind in kinds)
    # the download reports nothing, so it says so with a zero total
    assert ("progress", "download", 0, 0) in messages
    assert seen["download"][1] == str(separation.models_root())
    assert seen["kwargs"]["download"] is False
    assert seen["kwargs"]["model_dir"] == str(separation.models_root())
    assert seen["kwargs"]["output_format"] == "wav"
    assert seen["pbar"] is False
    assert seen["closed"] is True

    model = separation.MODELS[0]
    folder = separation.stems_dir(str(audio), model)
    done = messages[-1][1]
    assert set(done) == {"vocals", "instrumental"}
    for path in done.values():
        assert pathlib.Path(path).is_file()
    manifest = json.loads((folder / separation.MANIFEST).read_text(encoding="utf-8"))
    assert manifest["version"] == separation.STORE_VERSION
    assert manifest["model"] == model
    assert manifest["rate"] == 44100
    assert sorted(manifest["stems"]) == ["instrumental", "vocals"]
    assert separation.find_stems(str(audio), model) is not None


def test_separate_normalises_the_stem_keys(monkeypatch, audio) -> None:
    fake_pymss(monkeypatch, results={"Vocals": numpy.ones((2, 4)), "Instrumental": numpy.zeros((2, 4))})
    channel: queue.Queue = queue.Queue()

    separation.separate(str(audio), separation.default_parameters(), channel)

    assert set(drain(channel)[-1][1]) == {"vocals", "instrumental"}


def test_separate_sums_a_four_stem_model_into_an_instrumental(monkeypatch, audio) -> None:
    fake_pymss(
        monkeypatch,
        results={
            "drums": numpy.ones((2, 4)),
            "bass": numpy.ones((2, 4)),
            "other": numpy.ones((2, 4)),
            "vocals": numpy.zeros((2, 4)),
        },
    )
    channel: queue.Queue = queue.Queue()

    separation.separate(str(audio), dict(separation.default_parameters(), model=separation.MODELS[2]), channel)

    done = drain(channel)[-1][1]
    assert set(done) == {"bass", "drums", "instrumental", "other", "vocals"}


def test_a_missing_package_tells_the_user_what_to_install(monkeypatch, audio) -> None:
    monkeypatch.setitem(sys.modules, "pymss", None)  # an import of it raises ModuleNotFoundError
    channel: queue.Queue = queue.Queue()

    separation.separate(str(audio), separation.default_parameters(), channel)

    messages = drain(channel)
    assert any(kind == "log" and "namioto[separation]" in text for kind, text in messages)
    assert messages[-1][0] == "error"


def test_the_command_line_refuses_an_unknown_model(capsys) -> None:
    assert separation.main(["song.wav", "--model", "nope.ckpt"]) == 2
    assert "unknown separation model" in capsys.readouterr().err


def test_the_command_line_writes_into_the_cache(monkeypatch, audio, capsys) -> None:
    fake_pymss(monkeypatch)

    assert separation.main([str(audio)]) == 0

    printed = capsys.readouterr().out.split()
    assert len(printed) == 2
    assert all(pathlib.Path(path).is_file() for path in printed)
    assert separation.find_stems(str(audio), separation.MODELS[0]) is not None


def test_display_stems_is_dynamic_for_two_four_six_or_custom_counts() -> None:
    two = {"vocals": 1, "instrumental": 2}
    assert separation.display_stems(two) == ["vocals", "instrumental"]
    four = {"instrumental": 5, "other": 4, "bass": 3, "drums": 2, "vocals": 1}
    assert separation.display_stems(four) == ["vocals", "drums", "bass", "other"]
    six = {"piano": 7, "guitar": 6, "vocals": 1, "drums": 2, "bass": 3, "other": 4, "sax": 8}
    assert separation.display_stems(six) == ["vocals", "drums", "bass", "guitar", "piano", "other", "sax"]


def test_normalise_stem_name_handles_aliases_and_no_vocals() -> None:
    assert separation.normalise_stem_name("Vocals") == "vocals"
    assert separation.normalise_stem_name("track_bass_01.wav") == "bass"
    assert separation.normalise_stem_name("no_vocals.wav") == "instrumental"
    assert separation.normalise_stem_name("Saxophone Solo.flac") == "saxophone_solo"


def test_select_channel_audio_left_right_mid_side_mono() -> None:
    import numpy as np

    stereo = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert np.allclose(separation.select_channel_audio(stereo, "left"), [1.0, 2.0])
    assert np.allclose(separation.select_channel_audio(stereo, "right"), [3.0, 4.0])
    assert np.allclose(separation.select_channel_audio(stereo, "sum"), [4.0, 6.0])
    assert np.allclose(separation.select_channel_audio(stereo, "side"), [-2.0, -2.0])
    assert np.allclose(separation.select_channel_audio(stereo, "mono"), [2.0, 3.0])
    with pytest.raises(ValueError):
        separation.select_channel_audio(stereo, "mid")


def test_import_external_stems_caches_and_refreshes_dynamically(audio, tmp_path) -> None:
    folder = tmp_path / "external_stems"
    folder.mkdir()
    (folder / "Lead Vocal.wav").write_bytes(b"R")
    (folder / "Bass.flac").write_bytes(b"B")
    (folder / "Piano.wav").write_bytes(b"P")

    found = separation.import_external_stems(str(audio), folder)
    assert set(found) == {"vocals", "bass", "piano"}
    assert separation.find_stems(str(audio), separation.EXTERNAL_MODEL) == found
    for path in found.values():
        assert path.is_file() and path.parent == separation.stems_dir(str(audio), separation.EXTERNAL_MODEL)

    # re-importing a smaller folder replaces the manifest so old keys do not linger
    small = tmp_path / "small_stems"
    small.mkdir()
    (small / "OnlyDrums.wav").write_bytes(b"D")
    again = separation.import_external_stems(str(audio), small)
    assert set(again) == {"drums"}
    assert set(separation.find_stems(str(audio), separation.EXTERNAL_MODEL)) == {"drums"}

    empty = tmp_path / "empty_stems"
    empty.mkdir()
    with pytest.raises(ValueError):
        separation.import_external_stems(str(audio), empty)


def test_instrumental_does_not_mutate_the_input_stems() -> None:
    bass = numpy.ones(4)
    drums = numpy.full(4, 2.0)
    _name, summed = separation.instrumental({"bass": bass, "drums": drums})
    assert numpy.allclose(summed, 3.0)
    assert numpy.allclose(bass, 1.0) and numpy.allclose(drums, 2.0)


def test_memory_failure_appends_page_file_guidance(monkeypatch, audio) -> None:
    def boom(*_a, **_k):
        raise MemoryError("DefaultCPUAllocator: can't allocate memory")

    monkeypatch.setattr(separation, "_split", boom)
    channel: queue.Queue = queue.Queue()
    separation.separate(str(audio), separation.default_parameters(), channel)
    messages = drain(channel)
    assert messages[-1][0] == "error"
    assert separation.MEMORY_HINT in messages[-1][1]
    assert separation.is_memory_error("torch.cuda.OutOfMemoryError: CUDA out of memory")
    assert not separation.is_memory_error("ValueError: unknown separation model")


def test_webgpu_device_is_offered_in_parameters_and_cli(capsys) -> None:
    spec = next(f for f in separation.PARAMETERS if f.name == "device")
    assert "webgpu" in spec.choices and spec.labels[spec.choices.index("webgpu")] == "WebGPU"
    assert "vulkan" not in spec.choices
    for choice in ("webgpu", "vulkan"):
        assert separation.parse_args(["song.wav", "--device", choice]).device == "webgpu"
    with pytest.raises(SystemExit):
        separation.parse_args(["--help"])
    help_text = capsys.readouterr().out.lower()
    assert "webgpu" in help_text and "vulkan" not in help_text


def test_legacy_separation_device_survives_load_and_is_saved_as_webgpu(monkeypatch, tmp_path) -> None:
    path = tmp_path / "separation.json"
    monkeypatch.setattr(separation, "parameter_path", lambda: path)
    path.write_text(json.dumps({"device": "vulkan", "enabled": True}), encoding="utf-8")
    values = separation.load_parameters()
    assert values["device"] == "webgpu" and values["enabled"] is True
    assert json.loads(path.read_text(encoding="utf-8"))["device"] == "vulkan"
    separation.save_parameters({"device": "vulkan"})
    assert json.loads(path.read_text(encoding="utf-8"))["device"] == "webgpu"
    assert separation.coerce_parameters({"device": []})["device"] == "auto"


def test_load_parameters_reads_once_and_only_warns_on_unreadable_preferences(monkeypatch, tmp_path) -> None:
    path = tmp_path / "separation.json"
    monkeypatch.setattr(separation, "parameter_path", lambda: path)
    assert separation.load_parameters() == separation.default_parameters()
    path.write_text("{broken", encoding="utf-8")
    reads = []
    read_text = pathlib.Path.read_text

    def count_reads(self, *args, **kwargs):
        if self == path:
            reads.append(self)
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", count_reads)
    with pytest.warns(UserWarning, match="could not be read .*defaults are in use"):
        assert separation.load_parameters() == separation.default_parameters()
    assert reads == [path]


def test_resolve_split_device_picks_and_falls_back_sensibly(monkeypatch) -> None:
    from namioto.analysis import devices

    # Separation runs on torch even without an ONNX execution provider.
    monkeypatch.setattr(devices, "webgpu_available", lambda: True)
    monkeypatch.setattr(devices, "torch_target", lambda key: "webgpu" if key == "webgpu" else "cpu")
    assert separation.resolve_split_device("auto") == "webgpu"
    assert separation.resolve_split_device("webgpu") == "webgpu"
    assert separation.resolve_split_device("vulkan") == "webgpu"

    monkeypatch.setattr(devices, "torch_target", lambda key: key)
    assert separation.resolve_split_device("auto") == "cuda"  # CUDA wins when both are up
    assert separation.resolve_split_device("cuda") == "cuda"

    monkeypatch.setattr(devices, "webgpu_available", lambda: False)
    monkeypatch.setattr(devices, "xpu_available", lambda: False)
    monkeypatch.setattr(devices, "torch_target", lambda key: "cpu")
    assert separation.resolve_split_device("auto") == "cpu"
    assert separation.resolve_split_device("webgpu") == "cpu"
    assert separation.resolve_split_device("vulkan") == "cpu"
    assert separation.resolve_split_device("openvino") == "cpu"
    assert separation.resolve_split_device("cpu") == "cpu"


def test_xpu_split_device_is_selected(monkeypatch) -> None:
    from namioto.analysis import devices

    monkeypatch.setattr(devices, "webgpu_available", lambda: False)
    monkeypatch.setattr(devices, "xpu_available", lambda: True)
    monkeypatch.setattr(devices, "torch_target", lambda key: "xpu" if key == "openvino" else "cpu")
    assert separation.resolve_split_device("openvino") == "xpu"
    assert separation.resolve_split_device("auto") == "xpu"


def test_webgpu_split_registers_the_pymss_profile_and_passes_device_to_mss_separator(monkeypatch, audio) -> None:
    """Without importing real torch/pymss: a fake core-device table and fake pymss module verify wiring."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class FakeProfile:
        vendor: str
        device_type: str
        plugin: str | None = None
        complex_fft: bool = True
        amp: bool = True
        channels_last: bool = True
        window_on_device: bool = True
        fft_result_check: bool = True
        multi_device: bool = True

    cleared = []
    fake_core = types.ModuleType("pymss_core.device")
    fake_core.DeviceProfile = FakeProfile
    fake_core._PROFILES = {"cpu": FakeProfile("cpu", "cpu")}
    fake_core.DEVICE_ALIASES = ("cpu",)
    fake_core.ALIAS_TO_VENDOR = {"cpu": "cpu"}
    fake_core._DEVICE_TYPE_VENDOR = {"cpu": "cpu"}
    fake_core.clear_device_cache = lambda: cleared.append(True)
    pymss_core = types.ModuleType("pymss_core")
    monkeypatch.setitem(sys.modules, "pymss_core", pymss_core)
    monkeypatch.setitem(sys.modules, "pymss_core.device", fake_core)
    monkeypatch.setattr(pymss_core, "device", fake_core, raising=False)

    seen = fake_pymss(monkeypatch)
    fake_pymss_sep = types.ModuleType("pymss.separator")
    fake_pymss_sep._VENDOR_ALIASES = frozenset()
    fake_pymss_sep.SUPPORTED_DEVICES = ("auto", "cpu")
    monkeypatch.setitem(sys.modules, "pymss.separator", fake_pymss_sep)
    monkeypatch.setattr(sys.modules["pymss"], "separator", fake_pymss_sep, raising=False)
    cache_events = []
    backend = types.SimpleNamespace(empty_cache=lambda: cache_events.append(seen.get("closed")))
    monkeypatch.setitem(sys.modules, "torch_webgpu", types.SimpleNamespace(webgpu=backend))

    from namioto.analysis import devices

    monkeypatch.setattr(devices, "torch_target", lambda key: "webgpu")

    rate, stems = separation._split(str(audio), separation.MODELS[0], "webgpu", lambda: None, lambda *a: None)
    assert rate == 44100 and stems
    assert seen["kwargs"]["device"] == "webgpu"
    assert fake_core._PROFILES["webgpu"] == FakeProfile(
        "webgpu",
        "webgpu",
        plugin="torch_webgpu",
        complex_fft=False,
        amp=False,
        channels_last=False,
        window_on_device=False,
        fft_result_check=False,
        multi_device=False,
    )
    assert fake_core.ALIAS_TO_VENDOR["webgpu"] == fake_core._DEVICE_TYPE_VENDOR["webgpu"] == "webgpu"
    assert "webgpu" in fake_pymss_sep._VENDOR_ALIASES and "webgpu" in fake_pymss_sep.SUPPORTED_DEVICES
    assert cache_events == [True]
    # idempotent on a second call
    assert separation._register_webgpu_device() is True and len(cleared) >= 2
    assert fake_core.DEVICE_ALIASES.count("webgpu") == 1


def test_mlx_separation_choice_and_auto_preference(monkeypatch) -> None:
    from namioto.analysis import devices

    spec = next(f for f in separation.PARAMETERS if f.name == "device")
    assert "mlx" in spec.choices and separation.parse_args(["song.wav", "--device", "mlx"]).device == "mlx"
    assert separation.resolve_split_device("mlx") == "cpu"  # unavailable off Apple Silicon -> cpu

    monkeypatch.setattr(separation.sys, "platform", "darwin")
    monkeypatch.setattr(separation, "mlx_separation_available", lambda: True)
    monkeypatch.setattr(devices, "available", lambda key: False)
    assert separation.resolve_split_device("auto") == "mlx"
    assert separation.resolve_split_device("mlx") == "mlx"
    # pymss's native `mlx` device string is passed straight through to MSSeparator
    seen = fake_pymss(monkeypatch)
    separation._split("song.wav", separation.MODELS[0], "mlx", lambda: None, lambda *a: None)
    assert seen["kwargs"]["device"] == "mlx"


def test_cpu_split_hides_cuda_during_run_and_restores_env(monkeypatch, audio) -> None:
    import os

    seen = {}

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    fake_pymss(monkeypatch)
    orig_download = sys.modules["pymss"].download_model

    def spy_download(*a, **k):
        seen["visible_during"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        return orig_download(*a, **k)

    sys.modules["pymss"].download_model = spy_download
    channel: queue.Queue = queue.Queue()
    separation.separate(str(audio), dict(separation.default_parameters(), device="cpu"), channel)
    assert drain(channel)[-1][0] == "done"
    assert seen["visible_during"] == ""
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"


def test_pymss_catalog_options_pin_defaults_and_accept_catalog_models(monkeypatch) -> None:
    import types

    separation.clear_model_cache()
    entries = [
        types.SimpleNamespace(
            name="my_six_stem.ckpt",
            primary_category="music_stems",
            secondary_category="six_stem",
            secondary_category_cn="六轨分离",
            sort_key="",
        ),
        types.SimpleNamespace(
            name="HTDemucs4.th",
            primary_category="music_stems",
            secondary_category="four_stem",
            secondary_category_cn="四轨分离",
            sort_key="",
        ),
        types.SimpleNamespace(
            name="karaoke_model.ckpt",
            primary_category="karaoke",
            secondary_category="karaoke",
            secondary_category_cn="卡拉OK",
            sort_key="",
        ),
    ]
    fake = types.ModuleType("pymss")
    fake.list_models = lambda supported=None, include_user=False: list(entries)
    monkeypatch.setitem(sys.modules, "pymss", fake)
    try:
        opts = separation.model_options()
        assert [name for name, _l in opts[:3]] == list(separation.MODELS)  # defaults pinned first
        assert len(opts) == 5  # HTDemucs4.th deduplicated, 3 more dynamic names appended
        names = [name for name, _l in opts]
        assert "my_six_stem.ckpt" in names and "karaoke_model.ckpt" in names
        assert separation.coerce_parameters({"model": "my_six_stem.ckpt"})["model"] == "my_six_stem.ckpt"
        # unknown names still fall back to the default rather than entering the run unchecked
        assert separation.coerce_parameters({"model": "made_up_nope.ckpt"})["model"] == separation.MODELS[0]

        separation.save_parameters(dict(separation.default_parameters(), model="my_six_stem.ckpt"))
        assert separation.load_parameters()["model"] == "my_six_stem.ckpt"
    finally:
        separation.clear_model_cache()
