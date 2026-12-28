# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the shared ONNX Qwen ASR preprocessing and output cleanup helpers."""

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


def test_clean_asr_text_handles_tags_and_empty_audio() -> None:
    assert qwen_onnx.clean_asr_text("language Japanese<asr_text>きみ", "") == "きみ"
    assert qwen_onnx.clean_asr_text("language None<asr_text>  ", "") == ""
    assert qwen_onnx.clean_asr_text("きみ" + "あ" * 25, "Japanese") == "きみあ"
