# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the DeepRhythm ONNX tempo pipeline."""

from __future__ import annotations

import json
import os

import librosa
import numpy as np
import pytest
import soundfile

from namioto.analysis import bpm, deeprhythm
from namioto.analysis.choices import ALGORITHMS

SAMPLE_RATE_IN = 22050


class FakeSession:
    """Stands in for an ONNX Runtime session, predicting class 90 (120 BPM) unless a clip is loud."""

    def __init__(self) -> None:
        self.batch_shapes: list[tuple[int, ...]] = []

    def get_inputs(self):
        return [type("Input", (), {"name": "audio_pcm"})()]

    def run(self, _outputs, feed):
        clip = feed["audio_pcm"]
        self.batch_shapes.append(tuple(clip.shape))
        index = 100 if clip.max() > 0.5 else 90  # loud windows vote for 130 BPM, quiet ones for 120
        probs = np.full((1, 256), 0.001, dtype=np.float32)
        probs[0, index] = 0.9
        return [probs]


def music_tone(seconds: float = 30.0, amplitude: float = 0.2, sample_rate: int = SAMPLE_RATE_IN) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def write_wav(path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE_IN):
    soundfile.write(str(path), audio, sample_rate)
    return str(path)


@pytest.fixture
def fake_session(monkeypatch, tmp_path):
    session = FakeSession()
    model = tmp_path / "fake.onnx"
    model.write_bytes(b"onnx")
    monkeypatch.setattr(deeprhythm, "_session", lambda path, provider: session)
    return session, model


def test_deeprhythm_is_an_offered_algorithm():
    assert "deeprhythm" in ALGORITHMS
    assert bpm.SOURCES["deeprhythm"]


def test_split_clips_uses_non_overlapping_eight_second_windows():
    audio = np.zeros(int(27 * deeprhythm.SAMPLE_RATE), dtype=np.float32)
    clips = deeprhythm.split_clips(audio)
    assert len(clips) == 3
    assert all(len(clip) == deeprhythm.WINDOW_SAMPLES for clip in clips)


def test_split_clips_rejects_audio_under_eight_seconds():
    with pytest.raises(ValueError, match="too short"):
        deeprhythm.split_clips(np.zeros(deeprhythm.SAMPLE_RATE * 4, dtype=np.float32))


def test_estimate_array_averages_probabilities_and_builds_windows(fake_session):
    session, model = fake_session
    audio = music_tone(24.0)
    audio[: int(8 * SAMPLE_RATE_IN)] = 0.8  # first window loud -> votes 130, other two vote 120
    result = deeprhythm.estimate_array(audio, SAMPLE_RATE_IN, model=model)

    assert session.batch_shapes == [(1, deeprhythm.WINDOW_SAMPLES)] * 3
    assert [local.bpm for local in result.local] == [130, 120, 120]
    assert (result.local[1].start, result.local[1].end) == (8.0, 16.0)
    assert result.local[0].probability == pytest.approx(0.9)
    # mean probability: class 90 has 0.9 * 2 / 3, class 100 has 0.9 / 3 -> 120 wins globally
    assert result.bpm == 120.0
    assert len(result.segments()) == 2


def test_estimate_array_resamples_other_rates(fake_session):
    _, model = fake_session
    audio = librosa.resample(music_tone(16.0), orig_sr=SAMPLE_RATE_IN, target_sr=48000)
    result = deeprhythm.estimate_array(audio, 48000, model=model)
    assert len(result.local) == 2


def test_default_model_path_prefers_explicit_file_or_folder(monkeypatch, tmp_path):
    model = tmp_path / deeprhythm.MODEL_FILENAME
    model.write_bytes(b"onnx")
    monkeypatch.setenv(deeprhythm.MODEL_ENV, str(tmp_path))
    assert deeprhythm.default_model_path() == model
    assert deeprhythm.default_model_path(model) == model
    with pytest.raises(FileNotFoundError, match="no DeepRhythm ONNX model"):
        deeprhythm.default_model_path(tmp_path / "missing")


def test_default_model_path_downloads_and_verifies_once(monkeypatch, tmp_path):
    import hashlib

    payload = b"fake onnx weights"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.delenv(deeprhythm.MODEL_ENV, raising=False)
    monkeypatch.setattr(deeprhythm, "model_dir", lambda: tmp_path)
    monkeypatch.setattr(deeprhythm, "MODEL_SIZE", len(payload))
    monkeypatch.setattr(deeprhythm, "MODEL_SHA256", digest)
    calls = []

    def fake_download(url, target, **kwargs):
        calls.append(url)
        target.write_bytes(payload)
        return target

    monkeypatch.setattr("namioto.net.download_file", fake_download)
    path = deeprhythm.default_model_path()
    assert path == tmp_path / deeprhythm.MODEL_FILENAME
    assert deeprhythm.default_model_path() == path  # already installed, not fetched again
    assert len(calls) == 1 and "Sg4Dylan/DeepRhythm-ONNX" in calls[0]


def test_default_model_path_removes_bad_hash(monkeypatch, tmp_path):
    monkeypatch.delenv(deeprhythm.MODEL_ENV, raising=False)
    monkeypatch.setattr(deeprhythm, "model_dir", lambda: tmp_path)
    monkeypatch.setattr(deeprhythm, "MODEL_SIZE", 4)
    monkeypatch.setattr(deeprhythm, "MODEL_SHA256", "0" * 64)
    monkeypatch.setattr("namioto.net.download_file", lambda url, target, **kw: target.write_bytes(b"abcd"))

    with pytest.raises(OSError, match="SHA-256"):
        deeprhythm.default_model_path()
    assert not (tmp_path / deeprhythm.MODEL_FILENAME).exists()


def test_bpm_switch_dispatches_to_deeprhythm(monkeypatch):
    from namioto.analysis.tempo import LocalTempo, TempoEstimate

    fake = TempoEstimate(120.0, (LocalTempo(0.0, 8.0, 120, 0.9), LocalTempo(8.0, 16.0, 125, 0.8)))
    monkeypatch.setattr("namioto.analysis.devices.validate", lambda: None)
    monkeypatch.setattr(deeprhythm, "estimate", lambda path: fake)

    estimate = bpm.estimate("song.wav", "deeprhythm")
    assert estimate.algorithm == "deeprhythm"
    assert estimate.bpm == 120.0
    assert estimate.windows == 2
    assert estimate.agreement == pytest.approx(0.5)
    assert estimate.source == bpm.SOURCES["deeprhythm"]


@pytest.fixture(scope="module")
def installed_model() -> str:
    """The real graph from a local install or `$NAMIOTO_DEEPRHYTHM_MODEL`, skipping when absent."""
    if not os.environ.get(deeprhythm.MODEL_ENV):
        target = deeprhythm.model_dir() / deeprhythm.MODEL_FILENAME
        if not target.is_file():
            pytest.skip(
                f"no DeepRhythm model installed; set {deeprhythm.MODEL_ENV} to one, "
                "or let namioto-cli deeprhythm fetch it"
            )
    return str(deeprhythm.default_model_path())


def test_real_model_estimates_a_real_file(tmp_path, installed_model):
    pytest.importorskip("onnxruntime")
    path = write_wav(tmp_path / "tone.wav", music_tone(20.0))
    result = deeprhythm.estimate(path, model=installed_model)
    assert 30 <= result.bpm <= 285
    assert len(result.local) == 2


def test_real_model_cli_json(tmp_path, installed_model, capsys):
    pytest.importorskip("onnxruntime")
    path = write_wav(tmp_path / "tone.wav", music_tone(18.0))
    assert deeprhythm.main([path, "--model", installed_model, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bpm"] >= 30
    assert len(payload["local"]) == 2
    assert len(payload["segments"]) >= 1
