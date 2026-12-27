# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the ported GAME extractor: note assembly, the grid, and where the models come from."""

from __future__ import annotations

import io
import json
import pathlib
import zipfile

import numpy as np
import pytest

from namioto import net
from namioto.analysis import game as game_module
from namioto.analysis.game import (
    MODEL_FILES,
    OnnxBackend,
    asset_url,
    cap_chunk_lengths,
    collect_notes,
    download_model,
    estimate_grid_period,
    estimate_grid_phase,
    extract,
    install_zip,
    is_installed,
    main,
    merge_notes,
    model_dir,
    models_root,
    parse_args,
    quantize_notes,
    quantized,
    resolve_model,
)


def test_collect_notes_turns_boundaries_and_scores_into_notes() -> None:
    # the estimator answers only for the notes it kept, so its arrays are the shorter ones
    notes = collect_notes(
        durations=[0.5, 0.5, 0.5],
        scores=[60.0, 62.0],
        presence=[True, False],
        offset=1.0,
        length=1.5,
    )
    assert notes == [(1.0, 1.5, 60.0)]  # the second note is absent, the third is past the chunk


def test_collect_notes_keeps_python_numbers() -> None:
    notes = collect_notes(
        durations=np.array([0.5], dtype=np.float32),
        scores=np.array([60.0], dtype=np.float32),
        presence=np.array([True]),
        offset=0.0,
        length=1.0,
    )
    assert [type(value) for value in notes[0]] == [float, float, float]


def test_merge_notes_sorts_and_drops_the_overlaps() -> None:
    jumbled = [(0.5, 1.0, 62.0), (0.0, 0.5, 60.0), (0.4, 0.9, 64.0), (1.0, 1.0, 65.0)]
    assert merge_notes(jumbled) == [
        (0.0, 0.5, 60.0),
        (0.5, 0.9, 64.0),  # pushed to start where the one before it ended
        (0.9, 1.0, 62.0),
        # the last one has no length left and is dropped
    ]


def test_quantize_notes_lands_on_the_grid_and_drops_a_note_with_no_cell() -> None:
    notes = [(0.51, 0.98, 60.0), (1.02, 1.03, 62.0)]
    assert quantize_notes(notes, 0.5) == [(0.5, 1.0, 60.0)]


def test_quantize_notes_drops_a_note_the_onset_push_leaves_without_a_cell() -> None:
    # GAME's notes may overlap: the second here starts before the first ends, and the grid rounds
    # its end behind where the onset is pushed to, so there is no cell left for it
    notes = [(0.0, 0.6, 60.0), (0.2, 0.4, 62.0)]
    assert quantize_notes(notes, 0.5) == [(0.0, 0.5, 60.0)]


def test_quantized_puts_the_notes_on_the_offset_grid() -> None:
    snapped, unit, phase = quantized([(0.51, 0.98, 60.0)], 120.0, 2, offset=0.25)
    assert snapped == [(0.5, 1.0, 60.0)]  # the cells sit at 0.25 + k*0.25, so the note lands on 1.0
    assert unit == pytest.approx(0.25)
    assert phase == pytest.approx(0.25)


def test_the_grid_phase_is_the_one_that_fits_the_onsets() -> None:
    onsets = [0.02 + 0.5 * index for index in range(12)]  # notes a little late of the grid
    phase = estimate_grid_phase(onsets, 0.5)
    assert phase == pytest.approx(0.02, abs=0.01)
    assert estimate_grid_phase([], 0.5) == 0.0


def test_the_grid_period_follows_a_slightly_wrong_tempo() -> None:
    unit = 0.5
    onsets = [0.0 + index * unit * 1.03 for index in range(16)]  # 3% slower than the grid says
    assert estimate_grid_period(onsets, 0.0, unit) == pytest.approx(unit * 1.03, rel=0.01)
    assert estimate_grid_period([0.0, 0.5], 0.0, unit) == unit  # too few notes to say anything


def test_a_model_directory_without_a_config_is_refused(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="config.json"):
        OnnxBackend(tmp_path)


def test_an_unknown_provider_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown provider"):
        OnnxBackend(tmp_path, provider="gpu")


def test_the_backend_hands_its_provider_to_every_session(tmp_path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"samplerate": 44100, "timestep": 0.01, "embedding_dim": 8}), encoding="utf8"
    )
    seen: list[list[str]] = []

    class Session:
        def __init__(self, path, providers=None, **options):
            seen.append(providers)

    monkeypatch.setattr("onnxruntime.InferenceSession", Session)
    backend = OnnxBackend(tmp_path, provider="cuda")

    assert backend.provider == "cuda"
    assert seen == [["CUDAExecutionProvider", "CPUExecutionProvider"]] * len(MODEL_FILES)


def test_the_cli_runs_on_the_cpu_unless_asked_otherwise() -> None:
    assert parse_args(["song.wav"]).device == "cpu"
    assert parse_args(["song.wav", "--device", "gpu"]).device == "gpu"
    with pytest.raises(SystemExit):
        parse_args(["song.wav", "--device", "cuda"])


def test_extract_checks_the_language_against_the_config() -> None:
    class Backend:
        languages = {"zh": 4}
        sr = 44100

    with pytest.raises(ValueError, match="japanese"):
        extract(Backend(), "song.wav", language="japanese")


def test_the_models_live_in_the_data_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert models_root() == tmp_path / "namioto" / "models" / "game"
    assert model_dir("medium") == models_root() / "medium"
    assert not is_installed("medium")
    assert is_installed("small") is False


def test_the_asset_url_names_the_release_and_the_size() -> None:
    assert asset_url("small").endswith("/v1.0.3/GAME-1.0.3-small-onnx.zip")
    assert asset_url("large").startswith("https://github.com/openvpi/GAME/releases/download/")
    with pytest.raises(ValueError, match="unknown model size"):
        asset_url("tiny")


def make_zip(path: pathlib.Path) -> pathlib.Path:
    """A release zip the way GAME publishes them: one top-level folder holding the package."""
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("GAME-1.0.3-small-onnx/config.json", "{}")
        bundle.writestr("GAME-1.0.3-small-onnx/encoder.onnx", "not really a model")
    return path


def test_unpacking_a_release_zip_moves_the_package_into_place(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    target = install_zip(make_zip(tmp_path / "release.zip"), "small")

    assert target == model_dir("small")
    assert (target / "config.json").is_file()
    assert (target / "encoder.onnx").read_text() == "not really a model"
    assert is_installed("small")


def test_a_zip_without_a_package_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as bundle:
        bundle.writestr("readme.txt", "nothing here")
    with pytest.raises(ValueError, match="no config.json"):
        install_zip(empty, "small")


class FakeResponse(io.BytesIO):
    """What urlopen hands back, as far as the downloader is concerned."""

    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()


def test_downloading_unpacks_the_release_into_the_data_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    make_zip(tmp_path / "release.zip")
    payload = (tmp_path / "release.zip").read_bytes()
    seen: list[str] = []

    def opener(url):
        seen.append(url)
        return FakeResponse(payload)

    steps: list[tuple[int, int]] = []
    target = download_model("small", lambda done, total: steps.append((done, total)), opener=opener)

    assert seen == [net.mirrored(asset_url("small"))]
    assert is_installed("small") and (target / "encoder.onnx").is_file()
    assert steps == [(len(payload), len(payload))]  # the whole file, in one block
    assert not list(target.parent.glob("*.zip"))  # the archive does not linger


def test_resolve_model_prefers_what_is_already_there(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("NAMIOTO_GAME_MODEL", raising=False)
    for directory in (tmp_path / "handmade", tmp_path / "from-env"):
        directory.mkdir()
        (directory / "config.json").write_text("{}", encoding="utf8")
    (tmp_path / "bare").mkdir()

    assert resolve_model(tmp_path / "handmade") == tmp_path / "handmade"  # an explicit path wins
    monkeypatch.setenv("NAMIOTO_GAME_MODEL", str(tmp_path / "from-env"))
    assert resolve_model() == tmp_path / "from-env"
    monkeypatch.delenv("NAMIOTO_GAME_MODEL")

    install_zip(make_zip(tmp_path / "release.zip"), "small")
    assert resolve_model(size="small") == model_dir("small")  # already installed: no download
    with pytest.raises(FileNotFoundError, match="no medium model"):
        resolve_model(size="medium", download=False)
    with pytest.raises(FileNotFoundError, match="config.json"):
        resolve_model(tmp_path / "bare")  # a path that holds nothing is refused


def test_the_cli_reports_a_model_it_cannot_get(capsys, monkeypatch) -> None:
    def failing(*args, **kwargs):
        raise FileNotFoundError("no small model in /nowhere")

    monkeypatch.setattr("namioto.analysis.game.resolve_model", failing)
    assert main(["song.wav"]) == 2
    assert "no small model in /nowhere" in capsys.readouterr().err


def test_the_cli_can_only_fetch_a_model(capsys, monkeypatch) -> None:
    monkeypatch.setattr("namioto.analysis.game.resolve_model", lambda *args, **kwargs: pathlib.Path("/models/small"))
    assert main([]) == 0
    assert f"small model in {pathlib.Path('/models/small')}" in capsys.readouterr().out


def test_cap_chunk_lengths_keeps_offsets_and_splits_long_pieces() -> None:
    wave = np.ones(3200, dtype=np.float32)  # steady energy: cuts stay close to max_seconds
    chunks = [{"offset": 2.0, "waveform": wave}]

    capped = cap_chunk_lengths(chunks, sr=100, max_seconds=15.0)

    assert [chunk["offset"] for chunk in capped] == [2.0, 17.0, 32.0]
    assert [len(chunk["waveform"]) for chunk in capped] == [1500, 1500, 200]
    assert np.array_equal(np.concatenate([chunk["waveform"] for chunk in capped]), wave)


def test_cap_chunk_lengths_cuts_at_a_breath_instead_of_mid_phrase() -> None:
    rng = np.random.default_rng(0)
    sr = 1000
    wave = rng.normal(0.0, 0.5, 34000).astype(np.float32)  # 34 s of steady singing
    # a breath / silent gap at 12.0-12.3 s, well before the 15 s hard limit
    wave[12000:12300] = 0.0
    chunks = [{"offset": 5.0, "waveform": wave}]

    capped = cap_chunk_lengths(chunks, sr=sr, max_seconds=15.0)

    assert max(len(chunk["waveform"]) for chunk in capped) <= 15000
    first_length = len(capped[0]["waveform"])
    assert abs(first_length - 12150) < 300  # cut inside or right beside the breath, not at 15 s
    assert capped[1]["offset"] == pytest.approx(5.0 + first_length / sr)
    assert np.array_equal(np.concatenate([chunk["waveform"] for chunk in capped]), wave)


def _fake_backend(sr: int, on_encode=None):
    class Backend:
        languages: dict = {}
        timestep = 0.01
        loop = False
        batch_sizes: list[int] = []
        longest_samples: list[int] = []

        def encode(self, waveforms, durations):
            self.batch_sizes.append(len(waveforms))
            self.longest_samples.append(waveforms.shape[1])
            if on_encode is not None:
                on_encode(len(waveforms))
            b = len(waveforms)
            return None, None, np.ones((b, 10), dtype=np.int64)

        def segment(self, x_seg, language, known, prev, t, mask_t, threshold, radius):
            return np.zeros((mask_t.shape[0], 1), dtype=np.int64)

        def durations_n_mask(self, boundaries, mask_t):
            b = mask_t.shape[0]
            return np.ones((b, 1), dtype=np.float32), np.ones((b, 1), dtype=bool)

        def estimate(self, x_est, boundaries, mask_t, mask_n, threshold):
            b = mask_t.shape[0]
            return np.ones((b, 1), dtype=bool), np.full((b, 1), 60.0, dtype=np.float32)

    backend = Backend()
    backend.sr = sr
    return backend


def test_extract_caps_unsilenced_chunks_and_groups_batch_lengths(monkeypatch) -> None:
    backend = _fake_backend(sr=100)
    monkeypatch.setattr(game_module.librosa, "load", lambda *a, **k: (np.ones(3200, dtype=np.float32), 100))

    notes = extract(backend, "song.wav", silence_slice=False, max_chunk_seconds=10.0, batch_size=4)

    assert max(backend.longest_samples) <= 1000
    assert [note[0] for note in notes] == [0.0, 10.0, 20.0, 30.0]
    assert backend.batch_sizes == [4]


def test_extract_retries_a_memory_failed_batch_one_chunk_at_a_time(monkeypatch) -> None:
    def fail_on_batches(size: int) -> None:
        if size > 1:
            raise RuntimeError("BFCArena::AllocateRawInternal Failed to allocate memory for requested buffer")

    backend = _fake_backend(sr=100, on_encode=fail_on_batches)
    monkeypatch.setattr(game_module.librosa, "load", lambda *a, **k: (np.ones(2500, dtype=np.float32), 100))

    notes = extract(backend, "song.wav", silence_slice=False, max_chunk_seconds=10.0, batch_size=4)

    assert backend.batch_sizes == [3, 1, 1, 1]
    assert [note[0] for note in notes] == [0.0, 10.0, 20.0]


def test_extract_does_not_retry_non_memory_errors(monkeypatch) -> None:
    def bad_input(size: int) -> None:
        raise ValueError("bad shape")

    backend = _fake_backend(sr=100, on_encode=bad_input)
    monkeypatch.setattr(game_module.librosa, "load", lambda *a, **k: (np.ones(2500, dtype=np.float32), 100))

    with pytest.raises(ValueError, match="bad shape"):
        extract(backend, "song.wav", silence_slice=False, max_chunk_seconds=10.0, batch_size=4)
