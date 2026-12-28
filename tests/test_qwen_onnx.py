# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the shared ONNX Qwen preprocessing, codec and cleanup helpers."""

from __future__ import annotations

import numpy as np

from namioto.analysis import qwen_onnx


def test_audio_token_count_matches_the_encoder_ratio() -> None:
    assert qwen_onnx.audio_token_count(300) == 39
    assert qwen_onnx.audio_token_count(1500) == 195
    assert qwen_onnx.audio_token_count(3000) == 390


def test_log_mel_shape_and_dynamic_length() -> None:
    mel = qwen_onnx.log_mel(np.zeros(16000 * 3, dtype=np.float32))
    assert mel.shape == (1, 128, 300)
    assert np.isfinite(mel).all()


def test_align_prompt_places_exactly_two_timestamps_per_word() -> None:
    words, prompt = qwen_onnx.align_prompt("きみ の", "Japanese")
    assert words == ["き", "み", "の"]
    assert prompt.count("<timestamp>") == 2 * len(words)
    assert prompt.startswith("<|audio_start|><|audio_pad|><|audio_end|>")


def test_japanese_alignment_keeps_latin_runs_and_splits_kana() -> None:
    assert qwen_onnx.align_words("愛してる baby", "Japanese") == ["愛", "し", "て", "る", "baby"]


def test_fix_timestamp_monotonizes_anomalous_bins() -> None:
    fixed = qwen_onnx.fix_timestamp([10, 50, 40, 80])
    assert fixed == sorted(fixed)
    assert len(fixed) == 4


def test_clean_asr_text_handles_tags_and_empty_audio() -> None:
    assert qwen_onnx.clean_asr_text("language Japanese<asr_text>きみ", "") == "きみ"
    assert qwen_onnx.clean_asr_text("language None<asr_text>  ", "") == ""
    assert qwen_onnx.clean_asr_text("きみ" + "あ" * 25, "Japanese") == "きみあ"
