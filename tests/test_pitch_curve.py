# SPDX-License-Identifier: AGPL-3.0-only
"""Absolute F0 frames, non-destructive corrections and AstraF0 analysis."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from namioto import project


def test_old_projects_have_an_empty_pitch_curve():
    p = project.from_dict({"format": project.FORMAT})
    assert hasattr(p, "pitch_curve") and p.pitch_curve.end_frame == 0
    assert "pitch_curve" not in project.to_dict(p)


def test_edits_restore_and_partial_reanalysis(tmp_path):
    from namioto.pitch_curve import PitchCurve

    start = PitchCurve().analyse(98, [60.1, 61, None, 62, 63])
    changed = start.edit({97: 59, 99: None, 100: 60.5, 102: 65})
    assert start.at(99) == 61 and changed.at(99) is None
    assert changed.end_frame == 103
    path = tmp_path / "pitch.nto"
    project.save(project.Project(pitch_curve=changed), path)
    loaded = project.load(path).pitch_curve
    assert loaded == changed
    redone = loaded.analyse(100, [None, 68.25])
    assert [redone.at(i) for i in range(97, 103)] == [59, 60.1, None, None, 68.25, 65]
    assert redone.restore(97, 102) == start.analyse(100, [None, 68.25]).edit({102: 65})
    assert changed.restore(0, 103) == start
    assert start.edit({98: 60.1, 100: None}) == start


def test_invalid_frames_are_ignored():
    from namioto.pitch_curve import PitchCurve

    raw = {
        "original": {"-1": 12, "x": 77, "3": True, "4": -2, "5": 129, "6": float("nan"), "7": 50.5},
        "edits": {"8": [1], "7": "bad", "0": None, "9": float("inf")},
    }
    loaded = project.from_dict({"format": project.FORMAT, "pitch_curve": raw})
    assert loaded.pitch_curve == PitchCurve().analyse(7, [50.5])
    assert PitchCurve.from_dict([]) == PitchCurve()


def test_brush_interpolates_backwards_and_smooths_only_voiced_runs():
    from namioto.pitch_curve import PitchCurve, Stroke

    original = PitchCurve().analyse(0, [60, 60, 66, 60, 60, None, 90, 90])
    stroke = Stroke(original, "draw")
    stroke.move(5, 62.5)
    stroke.move(1, 60.5)
    drawn = stroke.result()
    assert [drawn.at(i) for i in range(6)] == [60, 60.5, 61, 61.5, 62, 62.5]
    eraser = Stroke(drawn, "erase")
    eraser.move(2, 0)
    eraser.move(5, 0)
    assert eraser.result().restore(1, 6) == original
    smooth = Stroke(original, "smooth")
    smooth.move(2, 0)
    smooth.move(7, 0)
    softened = smooth.result()
    center, edge = softened.at(2), softened.at(4)
    assert center is not None and 60 < center < 66 and softened.at(1) == 60
    assert softened.at(5) is None and softened.at(6) == 90
    assert edge is not None and edge < 66
    restore = Stroke(softened, "restore")
    restore.move(7, 0)
    restore.move(0, 0)
    assert restore.result() == original


def test_astraf0_real_audio_and_sample_aligned_selection(tmp_path):
    from namioto.analysis.pitch import analyse_pitch

    pytest.importorskip("onnxruntime")
    rate = 44100
    t = np.arange(rate * 2) / rate
    audio = np.where(t < 1, 0.4 * np.sin(2 * np.pi * 440 * t), 0)
    path = tmp_path / "tone.wav"
    sf.write(path, np.column_stack([audio, audio]), rate)
    progress = []
    result = analyse_pitch(path, progress=progress.append)
    assert result is not None
    first, values = result
    assert first == 0 and len(values) == 200
    assert np.median([x for x in values[20:80] if x is not None]) == pytest.approx(69, abs=0.3)
    assert all(x is None for x in values[-50:])
    assert progress[-1] == 100
    selection = analyse_pitch(path, (0.215, 0.58))
    assert selection is not None
    first, portion = selection
    assert first == 22 and len(portion) == 36
    assert portion == pytest.approx(values[22:58], abs=0.05)


def test_analysis_stops_before_model_load_for_cancelled_and_empty_spans(tmp_path):
    from namioto.analysis.pitch import analyse_pitch

    path = tmp_path / "short.wav"
    sf.write(path, np.zeros(1600), 16000)
    assert analyse_pitch(path, cancelled=lambda: True) is None
    for span in [(1, 2), (0.021, 0.029), (0.1, 0), (-1, 0), (0, float("inf"))]:
        with pytest.raises(ValueError):
            analyse_pitch(path, span)


def test_short_final_decode_and_multichunk_progress(tmp_path, monkeypatch):
    """Some MP3 headers report more samples than the decoder can return at EOF."""
    from namioto.analysis import pitch

    pytest.importorskip("onnxruntime")
    path = tmp_path / "tone.wav"
    sf.write(path, np.zeros(16000), 16000)

    class ShortFinalRead(sf.SoundFile):
        def read(self, *args, **kwargs):
            return super().read(*args, **kwargs)[:-480]

    monkeypatch.setattr(sf, "SoundFile", ShortFinalRead)
    monkeypatch.setattr(pitch, "_CHUNK", 40)
    progress = []
    result = pitch.analyse_pitch(path, progress=progress.append)
    assert result == (0, [None] * 97)
    assert len(progress) == 3 and progress[-1] == 100
    assert pitch.analyse_pitch(path, (0.5, 2.0)) == (50, [None] * 47)
    progress.clear()
    assert pitch.analyse_pitch(path, progress=progress.append, cancelled=lambda: bool(progress)) is None
    assert len(progress) == 1
