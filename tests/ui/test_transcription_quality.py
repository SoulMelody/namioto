# SPDX-License-Identifier: AGPL-3.0-only
"""End-to-end synthetic-audio transcription/adoption/project/MIDI fidelity regressions (no weights)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from namioto import midi
from namioto.analysis import benchmark
from namioto.channels import Channel


def write_synthetic_vocal_wav(path: Path, spans) -> None:
    """Write harmonic notes at exact known `(onset, offset, pitch)` so ground truth is exact."""
    sr = 44100
    end_s = max(offset for _onset, offset, _p in spans) + 0.3
    t = np.arange(int(sr * end_s), dtype=np.float64) / sr
    mix = np.zeros_like(t)
    for onset, offset, pitch in spans:
        mask = (t >= onset) & (t < offset)
        freq = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        local = t[mask] - onset
        env = np.minimum(1.0, local / 0.01) * np.minimum(1.0, (offset - t[mask]) / 0.01)
        tone = sum(np.sin(2 * math.pi * freq * k * local) / k for k in (1, 2, 3))
        mix[mask] += 0.2 * env * tone
    sf.write(str(path), mix.astype(np.float32), sr, subtype="FLOAT")


def test_end_to_end_synthetic_pipeline_note_and_midi_fidelity(midi_window, tmp_path, monkeypatch) -> None:
    from PySide6.QtWidgets import QDialog

    from .test_transcription import fake_job

    spans = [(0.15 + i * 0.4, 0.38 + i * 0.4, 60 + (i % 5)) for i in range(10)]
    audio = tmp_path / "synthetic.wav"
    write_synthetic_vocal_wav(audio, spans)
    w = midi_window
    w.settings.midi.wavetone = False
    w.audio_path = str(audio)
    w.view.set_channels((Channel(channel=0),))

    assert audio.exists() and audio.stat().st_size > 10000
    # model boundary replaced with ground-truth-derived events, running the real dialog -> window chain
    from namioto.ui.transcription_dialog import TranscriptionDialog

    monkeypatch.setattr("namioto.ui.transcription_dialog.start_job", fake_job([("done", spans, [])]))
    dialog = TranscriptionDialog(str(audio), 120.0, parent=w)
    dialog._start()
    dialog._poll()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert w._adopt_transcription(dialog.notes()) is True

    # save and reload the project, then export through the DAW preset
    proj = tmp_path / "score.nto"
    assert w.save_project(proj) is True
    assert w.load_project(proj) is True
    out_mid = tmp_path / "out.mid"
    assert w.export_midi(out_mid, preset="daw") is True
    back = midi.read(out_mid)
    ref_triplets = list(spans)
    got_triplets = [(n.start, n.start + n.duration, n.pitch) for n in back.notes]
    q = benchmark.note_metrics(ref_triplets, got_triplets, onset_tolerance=0.005)
    assert q.f1 == 1.0 and q.onset_mae_ms < 1.0 and q.duration_mae_ms < 1.0
    assert q.octave_error_rate == 0.0

    # lyric mapping writes words without moving note timings (guard the no-move invariant)
    before_starts = sorted(w.view.to_seconds(n.start) for n in w.view.notes())
    words = [f"w{i}" for i in range(len(spans))]
    spans_in = [(s + 0.005, e - 0.004) for s, e, _p in spans]
    w._apply_aligned_lyrics([item.note for item in w.view.notes()], " ".join(words), spans_in, "whitespace")
    after_notes = w.view.notes()
    after_starts = sorted(w.view.to_seconds(n.start) for n in after_notes)
    assert after_starts == pytest.approx(before_starts, abs=1e-4)
    assert sum(1 for n in after_notes if n.note.lyric) >= len(spans) // 2

    # lyric timing metric reports a 10 ms alignment bias faithfully
    shifted = [(s + 0.01, e + 0.01) for s, e in spans_in]
    lm = benchmark.lyric_metrics(spans_in, shifted, tolerance_ms=20.0)
    assert lm.placement_rate == 1.0 and lm.onset_mae_ms == pytest.approx(10.0)
    assert lm.within_tolerance_rate == 1.0


def test_range_retranscription_keeps_manual_notes_outside_span_and_midi_lossless(midi_window) -> None:
    from namioto.tempo_map import TempoMap

    w = midi_window
    w.settings.midi.wavetone = False
    w.view.set_tempo(TempoMap.single(120.0), keep_notes=False)
    w.view.set_channels((Channel(channel=0), Channel(channel=1)))
    # outside manual notes at 0.0-0.5s and 10-11s with lyrics; inside old note 2-3s gets replaced
    w.view.set_notes(
        [
            (60, 0.0, 1.0, 0, 501, "甲", 66, 0, -1),
            (62, 20.0, 2.0, 0, 502, "乙", 88, 0, -1),
            (63, 4.0, 2.0, 0, 503, "旧", 50, 0, -1),
            (64, 4.0, 2.0, 1, 504, "别轨", 77, 0, -1),
        ]
    )
    incoming = [(1.8, 2.6, 65.0), (2.6, 4.5, 67.0)]
    assert w._adopt_transcription(incoming, channel=0, time_range=(2.0, 4.0), name="Stem") is True

    items = w.view.notes()
    by_id = {n.id: n for n in items}
    assert 501 in by_id and 502 in by_id and 504 in by_id and 503 not in by_id
    assert by_id[501].note.lyric == "甲" and by_id[502].note.velocity == 88 and by_id[504].note.lyric == "别轨"

    ch0_ref = [(0.0, 0.5, 60.0), (2.0, 2.6, 65.0), (2.6, 4.0, 67.0), (10.0, 11.0, 62.0)]
    ch0_got = [(w.view.to_seconds(n.start), w.view.to_seconds(n.end), n.pitch) for n in items if n.channel == 0]
    q = benchmark.note_metrics(ch0_ref, ch0_got, onset_tolerance=1e-3)
    assert q.f1 == 1.0 and q.missed == 0 and q.false_positives == 0
