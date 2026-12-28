# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for mapping timed lyrics onto existing note intervals without moving notes."""

from __future__ import annotations

import pytest

from namioto.lyrics import interpolate_missing_spans, map_words_to_notes, split


def test_overlapping_syllables_land_on_their_matching_notes() -> None:
    notes = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    words = [("き", 0.1, 0.9), ("み", 1.1, 1.9), ("の", 2.1, 2.9)]
    assert map_words_to_notes(notes, words) == {0: "き", 1: "み", 2: "の"}


def test_extra_micro_notes_under_one_syllable_keep_pitch_order_and_only_one_gets_word() -> None:
    # notes 0 and 1 both sound inside syllable "あ"; note 2 sings syllable "い"
    notes = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0)]
    words = [("あ", 0.0, 1.0), ("い", 1.05, 2.0)]
    result = map_words_to_notes(notes, words)
    assert result[2] == "い"
    # only one of the two micro-notes receives "あ", and keys stay strictly increasing
    assert list(result) == sorted(result)
    assert 1 not in result or result[1] != "い"
    assert sum(1 for v in result.values() if v == "あ") == 1


def test_word_in_a_pause_is_not_forced_onto_a_non_overlapping_note() -> None:
    notes = [(0.0, 1.0), (5.0, 6.0)]
    words = [("き", 0.0, 1.0), ("み", 2.0, 3.0), ("の", 5.0, 6.0)]
    assert map_words_to_notes(notes, words) == {0: "き", 1: "の"}


def test_words_never_swap_note_order() -> None:
    notes = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    words = [("late", 0.8, 1.2), ("first", 0.9, 1.8), ("last", 2.0, 3.0)]
    result = map_words_to_notes(notes, words)
    indices = list(result)
    assert indices == sorted(indices)
    assert list(result.values()) == [w for w in ("late", "first", "last") if w in result.values()]
    assert result[max(result)] == "last"


def test_empty_inputs_return_empty_mapping() -> None:
    assert map_words_to_notes([], [("き", 0.0, 1.0)]) == {}
    assert map_words_to_notes([(0.0, 1.0)], []) == {}


def test_split_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown lyric split mode"):
        split("あいう", "lines")


def test_interpolation_handles_leading_and_trailing_missing_runs() -> None:
    filled = interpolate_missing_spans(["甲", "乙", "丙"], [None, (1.0, 1.4), None])
    assert len(filled) == 3
    assert all(e > s >= 0.0 for _w, s, e in filled)
    assert [w for w, _s, _e in filled] == ["甲", "乙", "丙"]
