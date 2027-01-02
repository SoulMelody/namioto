# SPDX-License-Identifier: AGPL-3.0-only
"""Offline checks for the CrispASR Beat This! tempo backend."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from namioto.analysis import beatthis, bpm
from namioto.analysis.choices import ALGORITHMS


class FakeCrispSession:
    def __init__(self, events=None, tempo_bpm: float = 120.0, rate: int = 22050):
        self._rate = rate
        self._tempo = tempo_bpm
        self._events = (
            np.asarray(events, dtype=np.float32)
            if events is not None
            else np.asarray([[0.5 * i, float(i % 4 == 0)] for i in range(60)], dtype=np.float32)
        )
        self.received: list[tuple[int, float, int]] = []
        self.closed = False

    def beats_sample_rate(self) -> int:
        return self._rate

    def beats(self, pcm, sample_rate=None):
        self.received.append((pcm.dtype.str, float(len(pcm) / sample_rate), int(sample_rate)))
        assert sample_rate == self._rate
        return SimpleNamespace(events=self._events, tempo_bpm=self._tempo, sample_rate=sample_rate)

    def close(self) -> None:
        self.closed = True


def test_beatthis_is_an_offered_algorithm_with_a_source() -> None:
    assert "beatthis" in ALGORITHMS
    assert ALGORITHMS[0] == "wavetone"  # default unchanged
    assert bpm.SOURCES["beatthis"]


def test_bpm_estimate_dispatches_to_beatthis_and_maps_windows(monkeypatch, tmp_path) -> None:
    path = tmp_path / "song.wav"
    soundfile.write(str(path), np.zeros(beatthis.SAMPLE_RATE * 30, dtype=np.float32), beatthis.SAMPLE_RATE)
    seen: dict = {}

    def fake_estimate(audio_path, *, model=None, window_seconds=12.0, window_hop_seconds=6.0, progress=None):
        seen.update(path=audio_path, window=window_seconds, hop=window_hop_seconds)
        return beatthis.BeatTrack(
            120.0,
            tuple(i * 0.5 for i in range(60)),
            (),
            (beatthis.LocalTempo(0, 12, 120.0), beatthis.LocalTempo(6, 18, 90.0)),
            120.0,
        )

    monkeypatch.setattr(beatthis, "estimate", fake_estimate)
    result = bpm.estimate(path, "beatthis", window_seconds=10.0, window_hop_seconds=5.0)
    assert result.bpm == 120.0 and result.algorithm == "beatthis" and result.source == bpm.SOURCES["beatthis"]
    assert result.windows == 2 and result.agreement == pytest.approx(0.5)
    assert seen == {"path": path, "window": 10.0, "hop": 5.0}


def test_track_session_resamples_and_separates_downbeats_and_closes(tmp_path, monkeypatch) -> None:
    session = FakeCrispSession()
    monkeypatch.setattr(beatthis, "load", lambda model=None, progress=None: session)
    path = tmp_path / "song44.wav"
    soundfile.write(str(path), np.zeros(44100 * 30, dtype=np.float32), 44100)

    result = beatthis.estimate(path)
    assert session.closed
    assert session.received[0][2] == 22050
    assert abs(session.received[0][1] - 30.0) < 0.01
    assert len(result.beats) == 60 and len(result.downbeats) == 15
    assert result.bpm == 120.0 and result.tempo_bpm == 120.0
    assert len(result.local) >= 3


def test_track_session_raises_instead_of_reporting_zero_bpm() -> None:
    empty = FakeCrispSession(events=[], tempo_bpm=0.0)
    with pytest.raises(ValueError, match="too few beats"):
        beatthis.track_session(empty, np.zeros(22050 * 4, dtype=np.float32), 22050)
    one_beat = FakeCrispSession(events=[[0.0, 1.0]], tempo_bpm=0.0)
    with pytest.raises(ValueError, match="too few beats"):
        beatthis.track_session(one_beat, np.zeros(22050 * 4, dtype=np.float32), 22050)


def test_load_rejects_a_crispasr_build_without_a_beat_arm(monkeypatch, tmp_path) -> None:
    model_file = tmp_path / beatthis.MODEL_FILENAME
    model_file.write_bytes(b"gguf")
    monkeypatch.setattr(beatthis, "default_model_path", lambda *a, **kw: model_file)
    session = FakeCrispSession(rate=0)
    fake_crisp = SimpleNamespace(Session=lambda *a, **kw: session)
    monkeypatch.setitem(__import__("sys").modules, "crispasr", fake_crisp)

    with pytest.raises(RuntimeError, match="no Beat This! beat arm"):
        beatthis.load()
    assert session.closed

    good = FakeCrispSession(rate=22050)
    fake_crisp.Session = lambda *a, **kw: good
    assert beatthis.load() is good
    assert not good.closed


def test_default_model_path_verifies_download_and_env_override(tmp_path, monkeypatch) -> None:
    payload = b"fake gguf weights"
    monkeypatch.setattr(beatthis, "MODEL_SIZE", len(payload))
    monkeypatch.setattr(beatthis, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(beatthis, "model_dir", lambda: tmp_path)
    monkeypatch.delenv(beatthis.MODEL_ENV, raising=False)
    calls: list[str] = []

    def fake_download(url, dest, **kwargs):
        calls.append(url)
        assert kwargs["expected_size"] == len(payload)
        dest.write_bytes(payload)
        return dest

    monkeypatch.setattr(beatthis.net, "download_file", fake_download)
    monkeypatch.setattr(beatthis.net, "opener", lambda: None)

    found = beatthis.default_model_path()
    assert found == tmp_path / beatthis.MODEL_FILENAME and len(calls) == 1
    # cached verified file is reused without another download
    assert beatthis.default_model_path() == found and len(calls) == 1

    monkeypatch.setenv(beatthis.MODEL_ENV, str(tmp_path))
    assert beatthis.default_model_path() == found

    # corrupted cached file is replaced and bad new downloads are deleted
    found.write_bytes(b"bad")
    monkeypatch.setattr(beatthis.net, "download_file", lambda url, dest, **kw: dest.write_bytes(b"bad2"))
    monkeypatch.setenv(beatthis.MODEL_ENV, "")
    with pytest.raises(OSError, match="SHA-256"):
        beatthis.default_model_path()
    assert not found.exists()


def test_cli_beatthis_json_output(monkeypatch, capsys) -> None:
    fake_track = beatthis.BeatTrack(120.0, (0.0, 0.5), (0.0,), (beatthis.LocalTempo(0.0, 12.0, 120.0),), 120.0)
    monkeypatch.setattr(beatthis, "estimate", lambda path, model=None: fake_track)
    assert beatthis.main(["song.wav", "--json"]) == 0
    out = capsys.readouterr().out
    assert '"bpm": 120.0' in out and '"beats": [' in out
