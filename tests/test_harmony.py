# SPDX-License-Identifier: AGPL-3.0-only
"""Harmony is a separate timeline. Its analysis sees notes or the note spectrum."""

from __future__ import annotations

import numpy as np
import pytest

from namioto import project
from namioto.analysis.harmony import analyse_notes, analyse_spectrum
from namioto.analysis.spectrum import MIDI_OFFSET, NOTE_COUNT, NoteSpectrum
from namioto.document import Note
from namioto.harmony import Chord, Harmony
from namioto.meter_map import MeterMap
from namioto.tempo_map import TempoMap


def notes_for(voicings, length=4, start=0):
    return [Note(pitch, start + i * length, length) for i, chord in enumerate(voicings) for pitch in chord]


def test_replace_span_keeps_unaffected_chords_and_both_tails():
    original = Harmony((Chord(0, 8, "Cmaj7/E"), Chord(8, 12, "F")), "C")
    edited = original.replace_range(2, 6, [Chord(2, 4, "Dm7"), Chord(5, 6, "G7")])
    assert edited.chords == (
        Chord(0, 2, "Cmaj7/E"),
        Chord(2, 4, "Dm7"),
        Chord(5, 6, "G7"),
        Chord(6, 8, "Cmaj7/E"),
        Chord(8, 12, "F"),
    )
    assert edited.at(4) is None
    assert edited.at(2) == edited.chords[1]
    assert edited.at(12) is None
    assert original.at(3) == Chord(0, 8, "Cmaj7/E")
    assert edited.key == "C"


def test_project_roundtrip_and_defensive_loading(tmp_path):
    track = Harmony((Chord(0.5, 4.5, "F#m7/C#"), Chord(6, 7.5, "B7")), "E")
    path = tmp_path / "chords.nto"
    project.save(project.Project(harmony=track), path)
    assert project.load(path).harmony == track
    assert "harmony" not in project.to_dict(project.Project())
    assert project.from_dict({"format": "namioto"}).harmony == Harmony()
    malformed = {
        "key": "X",
        "chords": [
            None,
            {"start": 0, "end": 1, "symbol": ""},
            {"start": -1, "end": 1, "symbol": "G"},
            {"start": 2, "end": 1, "symbol": "Am"},
            {"start": 0, "end": float("inf"), "symbol": "Em"},
            {"start": 0, "end": 2, "symbol": "C"},
            {"start": 1, "end": 3, "symbol": "G"},
            {"start": 3, "end": 5, "symbol": "F"},
        ],
    }
    assert project.from_dict({"format": "namioto", "harmony": malformed}).harmony == Harmony(
        (Chord(0, 2, "C"), Chord(3, 5, "F"))
    )


@pytest.mark.parametrize(
    "chord, symbol",
    [
        ((60, 64, 67), "C"),
        ((60, 63, 67), "Cm"),
        ((60, 64, 67, 70), "C7"),
        ((60, 64, 67, 71), "Cmaj7"),
        ((60, 63, 67, 70), "Cm7"),
        ((60, 63, 66), "Cdim"),
        ((60, 64, 68), "Caug"),
        ((60, 65, 67), "Csus4"),
        ((60, 62, 67), "Csus2"),
        ((60, 63, 66, 70), "Cm7b5"),
        ((60, 63, 66, 69), "Cdim7"),
    ],
)
def test_chord_vocabulary(chord, symbol):
    result = analyse_notes(notes_for([chord]))
    assert result.chords == (Chord(0, 4, symbol),)


def test_major_progression_and_passing_notes_with_loud_drums():
    notes = notes_for([(48, 64, 67), (53, 57, 60), (55, 59, 62, 65), (48, 64, 67)])
    notes.extend(Note(42, i, 1, channel=9, velocity=127) for i in range(16))
    notes.append(Note(62, 1, 0.2, velocity=15))
    result = analyse_notes(notes, division="bar")
    assert [chord.symbol for chord in result.chords] == ["C", "F", "G7", "C"]
    assert result.keys[0].key == "C"
    assert result.keys[0].score > result.keys[1].score


def test_harmonic_minor_progression():
    notes = notes_for([(45, 60, 64), (50, 53, 57), (52, 56, 59, 62), (45, 60, 64)])
    result = analyse_notes(notes, division="half_bar")
    assert [chord.symbol for chord in result.chords] == ["Am", "Dm", "E7", "Am"]
    assert result.keys[0].key == "Am"


def test_broken_chord_inversion_and_silence():
    notes = [Note(60, 0, 1), Note(64, 1, 1), Note(67, 2, 1), Note(60, 3, 1)] + notes_for([(52, 60, 67)], start=8)
    assert analyse_notes(notes, division="bar", inversions=True).chords == (Chord(0, 4, "C"), Chord(8, 12, "C/E"))
    for empty in ([], [Note(40, 0, 8, channel=9)], [Note(60, 0, 8)]):
        result = analyse_notes(empty)
        assert not result.chords and not result.keys


def test_grid_handles_meter_changes_grid_offset_and_clipped_range():
    meter = MeterMap.from_pairs([[0, 3, 4, 1], [6, 4, 4, 3]])
    notes = notes_for([(60, 64, 67), (53, 57, 60)], length=3, start=0.25)
    notes.extend(notes_for([(55, 59, 62)], length=4, start=6.25))
    result = analyse_notes(notes, meter=meter, division="bar", offset=0.25, span=(1.0, 9.0))
    assert result.chords == (Chord(1, 3.25, "C"), Chord(3.25, 6.25, "F"), Chord(6.25, 9, "G"))


def test_spectrum_uses_tempo_changes_and_ignores_uniform_noise():
    table = np.zeros((120, NOTE_COUNT), dtype=np.float32)
    table[:40, np.array([60, 64, 67]) - MIDI_OFFSET] = 1
    table[40:, np.array([55, 59, 62]) - MIDI_OFFSET] = 1
    spectrum = NoteSpectrum(table, 50, 44100, 8192, 2205, 440, 1)
    tempo = TempoMap.from_pairs([(0, 120), (4, 60)])
    result = analyse_spectrum(spectrum, tempo, division="bar")
    assert result.chords == (Chord(0, 4, "C"), Chord(4, 8, "G"))
    for value in (0, 1):
        table.fill(value)
        result = analyse_spectrum(spectrum, tempo)
        assert not result.chords and not result.keys


def test_non_tonal_chromatic_input_and_white_noise_do_not_get_arbitrary_keys():
    from namioto.analysis.spectrum import stft_notes

    all_notes = [Note(60 + i, 0, 8) for i in range(12)]
    assert not analyse_notes(all_notes).keys
    noise = np.random.default_rng(42).normal(size=44100 * 4).astype(np.float32)
    result = analyse_spectrum(stft_notes(noise, 44100), TempoMap())
    assert not result.keys and not result.chords


@pytest.mark.parametrize("mode", ["major", "minor"])
def test_transposition_preserves_key_in_all_twelve_tonics(mode):
    from namioto.harmony import MAJOR, MINOR

    if mode == "major":
        voicings = ((48, 52, 55), (53, 57, 60), (55, 59, 62, 65), (48, 52, 55))
        names = MAJOR
    else:
        voicings = ((48, 51, 55), (53, 56, 60), (55, 59, 62, 65), (48, 51, 55))
        names = MINOR
    for shift, name in enumerate(names):
        notes = notes_for([[p + shift for p in chord] for chord in voicings])
        assert analyse_notes(notes).keys[0].key == name


def test_spectrum_excludes_out_of_audio_tail():
    table = np.zeros((40, NOTE_COUNT), dtype=np.float32)
    table[:, [36, 40, 43]] = 1
    result = analyse_spectrum(
        NoteSpectrum(table, 50, 44100, 8192, 2205, 440, 1), TempoMap(), span=(1.0, 20), division="bar"
    )
    assert result.chords == (Chord(1, 4, "C"),)
    result = analyse_spectrum(
        NoteSpectrum(table, 50, 44100, 8192, 2205, 440, 1),
        TempoMap(),
        span=(1.0, 20),
        meter=MeterMap.single(7),
        division="bar",
    )
    assert result.chords == (Chord(1, 4, "C"),)
