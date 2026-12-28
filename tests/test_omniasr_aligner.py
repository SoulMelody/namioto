# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the pure NumPy CTC trellis and OmniaSR interval generation."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from namioto.analysis import omniasr_aligner as omni

VOCAB = {"<pad>": 0, "a": 1, "b": 2, "き": 3, "|": 4, "x": 5}


def test_viterbi_recovers_a_known_monotone_ctc_path() -> None:
    lp = np.full((6, 3), -5.0, dtype=np.float32)
    # blank -> 'a' (two frames) -> blank -> 'b' (two frames)
    for frame, token in enumerate((0, 1, 1, 0, 2, 2)):
        lp[frame, token] = 0.0
    path = omni.forced_align_numpy(lp, [1, 2], blank=0)
    assert path.tolist() == [0, 1, 1, 0, 2, 2]


def test_tokenize_skips_punctuation_and_keeps_space_flags() -> None:
    units = omni.tokenize("あ、 a b", {**VOCAB, "あ": 6})
    assert [u.text for u in units] == ["あ", "a", "b"]
    assert [u.space_before for u in units] == [False, True, True]


def test_normalize_chars_keeps_inner_apostrophes_drops_outer() -> None:
    assert omni.normalize_chars("'Don't'!") == "don't"


def _fake_model_for_sequence(seq_tokens: list[int], dim: int) -> dict:
    # 20 logit frames: frame 2..3 -> first token, frame 8..9 -> second token
    logits = np.full((1, 20, dim), -10.0, dtype=np.float32)
    logits[0, :, 0] = 0.0  # default blank everywhere
    for frame in (2, 3):
        logits[0, frame, :] = -10.0
        logits[0, frame, seq_tokens[0]] = 5.0
    for frame in (8, 9):
        logits[0, frame, :] = -10.0
        logits[0, frame, seq_tokens[1]] = 5.0

    class Session:
        def get_inputs(self):
            return [types.SimpleNamespace(name="input_values")]

        def run(self, *_args, **_kwargs):
            return [logits]

    return {"session": Session(), "vocab": VOCAB, "blank": 0, "sep": 4, "ratio": 320}


def test_align_emits_positive_non_overlapping_anchor_intervals() -> None:
    model = _fake_model_for_sequence([3, 1], dim=len(VOCAB))
    units = omni.align(model, np.zeros(6400, dtype=np.float32), "き a", "Japanese")
    # match_units-style spans for the two character units
    assert [u.text for u in units] == ["き", "a"]
    assert units[0].end <= units[1].start + 1e-6
    for u in units:
        assert u.end > u.start


def test_align_refuses_unknown_language_and_missing_files(tmp_path) -> None:
    with pytest.raises(ValueError, match="Klingon"):
        omni.align(object(), "/tmp/a.wav", "きみ", "Klingon")
    with pytest.raises(FileNotFoundError):
        omni.load(tmp_path)


def test_checkpoint_files_live_under_the_dedicated_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert omni.model_dir().name == "omniasr-ctc-300m-onnx"
    assert omni.CHECKPOINT.files == ("config.json", "vocab.json", "onnx/model.onnx")
    json.dumps(omni.CHECKPOINT.files)  # serializable for cache/store keys


def test_match_units_maps_words_onto_character_units() -> None:
    units = [omni.Unit("き", 0.0, 0.4), omni.Unit("み", 0.4, 0.9), omni.Unit("の", 0.9, 1.4)]
    assert omni.match_units(units, ["き", "みの", "あ"]) == [(0.0, 0.4), (0.4, 1.4), None]
    assert omni.match_units(units, ["き", "ん"]) == [(0.0, 0.4), None]
    assert omni.normalize(" き、み。の ") == "きみの"
    assert omni.normalize("ＡＢ　１２") == "ab12"


def test_match_units_ignores_empty_word_tokens_and_case() -> None:
    units = [omni.Unit("abc", 0.0, 0.4)]
    assert omni.match_units(units, ["，", "ABC", ""]) == [None, (0.0, 0.4), None]
