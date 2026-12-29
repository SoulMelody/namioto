#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Transcription, lyric-alignment and MIDI round-trip quality benchmark.

Offline synthetic mode (no model weights needed):
    uv run python scripts/bench_quality.py --json

Real transcription run (needs the chosen engine's models installed):
    uv run python scripts/bench_quality.py --audio song.wav --reference-midi ref.mid --engine game --json
"""

from __future__ import annotations

import argparse
import json
import queue

from namioto import midi, project
from namioto.analysis import benchmark, transcription
from namioto.channels import Channel
from namioto.markers import Marker
from namioto.meter_map import MeterMap
from namioto.tempo_map import TempoMap, TempoPoint

PPQ = 960


def synthetic_bundle() -> tuple[bytes, list, list[tuple[float, float]]]:
    """Build a deterministic synthetic multi-feature score as SMF bytes plus ground-truth notes/spans."""
    tempo = TempoMap((TempoPoint(0.0, 120.0), TempoPoint(8.0, 90.0)))
    meter = MeterMap.from_pairs([[0, 4, 4, 1], [8, 3, 4, 1]])
    notes = tuple(
        project.Note(
            0.13 + i * 0.45,
            0.21 + (i % 3) * 0.07,
            57 + (i * 5) % 20,
            i % 2,
            velocity=31 + i * 4,
            release_velocity=10 + (i % 5),
            track=i % 2,
        )
        for i in range(16)
    )
    tracks = (
        project.MidiTrackInfo(0, "Lead", 0, (0,)),
        project.MidiTrackInfo(1, "Harmony", 1, (1,)),
    )
    events = tuple(
        project.MidiEvent(0.2 + i * 0.3, "pitchwheel", i % 2, value=-1500 + i * 200, track=i % 2) for i in range(8)
    ) + tuple(
        project.MidiEvent(0.25 + i * 0.4, "control_change", i % 2, value=40 + i, control=11, track=i % 2)
        for i in range(8)
    )
    markers = tuple(Marker(i * 1.5, f"M{i}") for i in range(4))
    lyrics_ref = [(n.start, n.start + 0.18) for n in notes[:12]]
    lyric_notes = tuple(n._replace(lyric=f"w{i}") for i, n in enumerate(notes))
    payload = midi.to_bytes(
        (Channel(channel=0), Channel(channel=1)),
        lyric_notes,
        tempo,
        preset="daw",
        meter_map=meter,
        events=events,
        tracks=tracks,
        markers=markers,
        ppq=PPQ,
    )
    return payload, list(notes), lyrics_ref


def run_synthetic_benchmark() -> dict:
    """Score codec/transcription round-trip fidelity and synthetic-perturbation lyric alignment."""
    original_bytes, ground_notes, lyric_ref = synthetic_bundle()
    imported = midi.read_bytes(original_bytes)
    reexport = midi.to_bytes(
        imported.channels,
        imported.notes,
        imported.tempo_map,
        preset="daw",
        meter_map=imported.meter_map,
        events=imported.events,
        tracks=imported.tracks,
        markers=imported.markers,
        ppq=imported.ppq,
    )
    # deterministic simulated aligner jitter (+12 ms onset, -8 ms offset on 11 of 12 words) for the
    # offline lyric metric demonstration; real aligner runs pass --reference-spans on real audio
    sim_est = [(s + 0.012, e - 0.008) if i < len(lyric_ref) - 1 else None for i, (s, e) in enumerate(lyric_ref)]
    return {
        "mode": "synthetic-codec",
        "notes": benchmark.note_metrics(ground_notes, imported.notes).to_dict(),
        "lyrics_simulated_jitter": benchmark.lyric_metrics(lyric_ref, sim_est).to_dict(),
        "midi_roundtrip": benchmark.midi_roundtrip_loss(original_bytes, reexport).to_dict(),
    }


def _run_engine(audio: str, engine: str, size: str | None) -> list:
    parameters = transcription.coerce_parameters({"engine": engine})
    if size and engine == "game":
        parameters = transcription.coerce_parameters({**parameters, "size": size})
    channel: queue.Queue = queue.Queue()
    transcription.transcribe(audio, parameters, channel)
    notes: list = []
    while True:
        message = channel.get()
        kind = message[0]
        if kind == "done":
            notes = list(message[1])
            break
        if kind == "error":
            raise RuntimeError(f"{engine} failed:\n{message[1]}")
    return notes


def run_real_benchmark(audio: str, reference_midi: str, engine: str, size: str | None = None) -> dict:
    ref = midi.read(reference_midi)
    estimated = _run_engine(audio, engine, size)
    ref_bytes = midi.to_bytes(
        ref.channels,
        ref.notes,
        ref.tempo_map,
        preset="daw",
        meter_map=ref.meter_map,
        events=ref.events,
        tracks=ref.tracks,
        markers=ref.markers,
        ppq=ref.ppq,
    )
    reimported = midi.read_bytes(ref_bytes)
    reexport = midi.to_bytes(
        reimported.channels,
        reimported.notes,
        reimported.tempo_map,
        preset="daw",
        meter_map=reimported.meter_map,
        events=reimported.events,
        tracks=reimported.tracks,
        markers=reimported.markers,
        ppq=reimported.ppq,
    )
    return {
        "mode": f"engine:{engine}",
        "notes": benchmark.note_metrics(ref.notes, estimated).to_dict(),
        "midi_roundtrip": benchmark.midi_roundtrip_loss(ref_bytes, reexport).to_dict(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", help="audio file for a real transcription run")
    parser.add_argument("--reference-midi", help="ground-truth MIDI file for a real run")
    parser.add_argument("--engine", choices=("game", "muscriptor"), default="game", help="transcription engine")
    parser.add_argument("--size", help="model size override (e.g. GAME small/medium/large)")
    parser.add_argument("--json", action="store_true", help="print only JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.audio or args.reference_midi:
        if not (args.audio and args.reference_midi):
            raise SystemExit("--audio and --reference-midi must be given together")
        report = run_real_benchmark(args.audio, args.reference_midi, args.engine, args.size)
    else:
        report = run_synthetic_benchmark()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        n = report["notes"]
        r = report["midi_roundtrip"]
        print(
            f"mode={report['mode']} F1={n['f1']:.3f} onset_MAE={n['onset_mae_ms']:.2f}ms "
            f"duration_MAE={n['duration_mae_ms']:.2f}ms octave_rate={n['octave_error_rate']:.3f}"
        )
        print(
            f"MIDI round-trip clean={r['clean']} missing={r['missing_notes']} vel_lost={r['velocity_kinds_lost']} "
            f"bends_lost={r['pitch_bends_lost']} cc_lost={r['cc_lost']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
