# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded reads and absolute timestamps for partial transcription."""

from __future__ import annotations

import queue
import sys

import numpy as np
import pytest
import soundfile as sf

from namioto.analysis import game, muscriptor, transcription
from namioto.analysis.notes import Part


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "excerpt.wav"
    samples = np.zeros((48000, 2), dtype=np.float32)
    samples[20000:32000, :] = 0.25
    sf.write(path, samples, 16000, subtype="FLOAT")
    return path


def test_game_analyzes_only_requested_samples_and_returns_song_time(recording, monkeypatch):
    from test_game import _fake_backend

    backend = _fake_backend(16000)
    encode = backend.encode

    def check(samples, durations):
        assert samples.shape == (1, 12000)
        assert np.allclose(samples, 0.25)
        return encode(samples, durations)

    backend.encode = check
    monkeypatch.setattr(game, "resolve_model", lambda **kw: "model")
    monkeypatch.setattr(game, "OnnxBackend", lambda *a, **kw: backend)
    messages = queue.Queue()
    transcription.transcribe(str(recording), {"silence_slice": False}, messages, time_range=(1.25, 2))
    result = list(messages.queue)[-1]
    assert result == ("done", [(1.25, 2.0, 60.0)], []), result


def test_muscriptor_reads_clip_in_memory_and_clamps_each_part(recording, monkeypatch):
    events = [
        {"type": "start", "pitch": 60, "start_time": -0.03, "index": 0, "instrument": "violin"},
        {"type": "end", "end_time": 0.5, "start_event_index": 0},
        {"type": "start", "pitch": 48, "start_time": 0.25, "index": 1, "instrument": "cello"},
        {"type": "end", "end_time": 2.0, "start_event_index": 1},
        {"type": "start", "pitch": 55, "start_time": 1.25, "index": 2, "instrument": "cello"},
        {"type": "end", "end_time": 1.5, "start_event_index": 2},
    ]
    seen_audio = []
    model = muscriptor.AudioCppModel(
        binary=muscriptor.pathlib.Path("cli"),
        model_path=muscriptor.pathlib.Path("m.gguf"),
        backend="cpu",
    )

    def fake_run(m, audio, instruments):
        seen_audio.append(audio)
        import soundfile as sf

        samples, rate = sf.read(str(audio), dtype="float32")
        assert rate == 16000 and samples.size == 12000
        assert np.allclose(samples, 0.25)
        return events

    monkeypatch.setattr(muscriptor, "_run_audiocpp", fake_run)
    monkeypatch.setattr(muscriptor, "resolve_model", lambda **kw: "model")
    monkeypatch.setattr(muscriptor, "load", lambda *a, **kw: model)
    messages = queue.Queue()
    transcription.transcribe(str(recording), {"engine": "muscriptor"}, messages, time_range=(1.25, 2))
    high, low = (1.25, 1.75, 60), (1.5, 2, 48)
    result = list(messages.queue)[-1]
    assert result == ("done", [high, low], [("violin", 40, [high]), ("cello", 42, [low])]), result
    assert seen_audio and str(seen_audio[0]).endswith("excerpt.wav")


def test_excerpt_has_its_own_cache_and_is_never_a_preference(recording):
    settings = transcription.default_parameters()
    span = (1.25, 2.0)
    a, b = [(0, 1, 60)], [(1.5, 2, 67)]
    transcription.save_run(recording, settings, a)
    transcription.save_run(recording, settings, b, [Part("violin", 40, tuple(b))], time_range=span)
    assert transcription.find_run(recording, settings) == a
    assert transcription.find_run(recording, settings, time_range=(1.2, 2)) is None
    assert transcription.find_run(recording, dict(settings, quantize=4), time_range=span) == b
    assert transcription.find_parts(recording, settings, time_range=span) == [("violin", 40, b)]
    assert transcription.find_parts(recording, settings) == []
    transcription.save_parameters(dict(settings, time_range=span))
    assert "time_range" not in transcription.load_parameters()


@pytest.mark.parametrize("span", [(-1, 2), (3, 1), (1, 1), (0, float("nan")), (1, float("inf")), (1,), (3, 4), (2, 5)])
def test_invalid_excerpt_never_falls_back_to_whole_file(recording, monkeypatch, span):
    monkeypatch.setattr(game, "resolve_model", lambda **kw: pytest.fail("model should not start"))
    messages = queue.Queue()
    transcription.transcribe(str(recording), {}, messages, time_range=span)
    assert list(messages.queue)[-1][0] == "error"


def test_local_separation_only_reads_the_span_and_caches_it_apart(recording, monkeypatch):
    from test_separation import fake_pymss

    from namioto.analysis import separation

    monkeypatch.delenv("NAMIOTO_SEPARATION_MODEL", raising=False)
    seen = fake_pymss(monkeypatch)
    span = (1.25, 2.0)

    def load_audio(path, sr, mono, *, offset, duration):
        assert (offset, duration, mono) == (1.25, 0.75, False)
        return np.zeros((2, round(sr * duration))), sr

    monkeypatch.setattr(sys.modules["pymss"], "load_audio", load_audio)
    messages = queue.Queue()
    separation.separate(recording, separation.default_parameters(), messages, time_range=span)
    assert list(messages.queue)[-1][0] == "done"
    assert np.shape(seen["mix"]) == (2, 33075)
    model = separation.MODELS[0]
    assert separation.find_stems(recording, model) is None
    assert separation.find_stems(recording, model, (0.1, 1.2)) is None
    assert separation.find_stems(recording, model, span)
