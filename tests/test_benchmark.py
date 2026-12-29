# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for the quality metrics and the offline synthetic benchmark."""

from __future__ import annotations

import io
import json

import mido
import pytest

from namioto import midi, project
from namioto.analysis import benchmark
from namioto.channels import Channel
from namioto.meter_map import MeterMap


def test_note_metrics_perfect_and_perturbed_errors() -> None:
    ref = [(0.0, 0.5, 60.0), (1.0, 1.5, 62.0), (2.0, 2.4, 64.0)]
    perfect = benchmark.note_metrics(ref, ref)
    assert perfect.f1 == 1.0 and perfect.precision == 1.0 and perfect.recall == 1.0
    assert perfect.onset_mae_ms == 0.0 and perfect.duration_mae_ms == 0.0 and perfect.octave_error_rate == 0.0

    est = [
        (0.02, 0.55, 60.0),  # +20 ms onset, +30 ms duration -> matches note 1
        (1.0, 1.5, 74.0),  # octave slip on note 2 (outside pitch tol for F1)
        (5.0, 5.5, 70.0),  # false positive (note 3 missed)
    ]
    q = benchmark.note_metrics(ref, est, onset_tolerance=0.05)
    assert (q.true_positives, q.false_positives, q.missed) == (1, 2, 2)
    assert q.precision == pytest.approx(1 / 3) and q.recall == pytest.approx(1 / 3)
    assert q.onset_mae_ms == pytest.approx(20.0) and q.duration_mae_ms == pytest.approx(30.0)
    assert q.octave_error_rate == pytest.approx(1 / 2)  # note 1 exact pitch, note 2 octave slip -> 1/2
    assert benchmark.note_metrics([], []).f1 == 1.0


def test_lyric_metrics_placement_and_errors() -> None:
    ref = [(0.0, 0.4), (0.5, 0.9), (1.0, 1.4)]
    est = [(0.01, 0.42), None, (1.05, 1.3)]
    m = benchmark.lyric_metrics(ref, est, tolerance_ms=60.0)
    assert m.words == 3 and m.placed == 2 and m.placement_rate == pytest.approx(2 / 3)
    assert m.onset_mae_ms == pytest.approx(30.0) and m.offset_mae_ms == pytest.approx(60.0)
    assert m.within_tolerance_rate == pytest.approx(1 / 3)  # only the first fits 60 ms on both


def _rich_smf_bytes() -> bytes:
    tempo = 120.0
    meter = MeterMap.from_pairs([[0, 4, 4, 1], [8, 6, 8, 1]])
    notes = tuple(
        project.Note(0.5 * i, 0.4, 60 + i, 0, velocity=40 + i * 5, lyric=f"w{i}" if i % 2 == 0 else "")
        for i in range(6)
    )
    events = tuple(project.MidiEvent(0.2 * i, "pitchwheel", 0, value=500 * i - 500) for i in range(5))
    return midi.to_bytes(
        (Channel(channel=0, name="Lead"),), notes, tempo, preset="daw", meter_map=meter, events=events, ppq=960
    )


def test_midi_roundtrip_loss_clean_on_lossless_and_detects_degradation() -> None:
    original = _rich_smf_bytes()
    imp = midi.read_bytes(original)
    exported = midi.to_bytes(
        imp.channels,
        imp.notes,
        imp.tempo_map,
        preset="daw",
        meter_map=imp.meter_map,
        events=imp.events,
        tracks=imp.tracks,
        markers=imp.markers,
        ppq=imp.ppq,
    )
    loss = benchmark.midi_roundtrip_loss(original, exported)
    assert loss.clean is True and loss.missing_notes == 0 and loss.pitch_bends_lost == 0

    # corrupt every note_on velocity to 100 (the old fixed-velocity regression): metric flags it
    smf = mido.MidiFile(file=io.BytesIO(original))
    for track in smf.tracks:
        for msg in track:
            if msg.type == "note_on" and msg.velocity:
                msg.velocity = 100
    buf = io.BytesIO()
    smf.save(file=buf)
    bad = benchmark.midi_roundtrip_loss(original, buf.getvalue())
    assert bad.clean is False and bad.velocity_kinds_lost > 0

    # dropping pitch bends is also caught
    smf2 = mido.MidiFile(file=io.BytesIO(original))
    for track in smf2.tracks:
        track[:] = [msg for msg in track if msg.type != "pitchwheel"]
    buf2 = io.BytesIO()
    smf2.save(file=buf2)
    assert benchmark.midi_roundtrip_loss(original, buf2.getvalue()).pitch_bends_lost == 5


def test_synthetic_benchmark_script_offline_and_json(capsys) -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bench_quality

    report = bench_quality.run_synthetic_benchmark()
    assert report["notes"]["f1"] == 1.0 and report["notes"]["onset_mae_ms"] < 1.0
    assert report["midi_roundtrip"]["clean"] is True
    assert 0 < report["lyrics_simulated_jitter"]["placement_rate"] < 1.0

    assert bench_quality.main(["--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["midi_roundtrip"]["clean"] is True
