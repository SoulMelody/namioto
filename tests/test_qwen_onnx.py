# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the shared ONNX Qwen ASR preprocessing and output cleanup helpers."""

from __future__ import annotations

from types import SimpleNamespace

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


def test_qwen_onnx_runs_on_cpu_instead_of_directml() -> None:
    assert qwen_onnx.session_device("directml") == "cpu"
    assert qwen_onnx.session_device("cpu") == "cpu"
    assert qwen_onnx.session_device("webgpu") == "webgpu"
    assert qwen_onnx.session_device("cuda") == "cuda"


def test_tokenizer_adapter_supports_both_compiled_and_legacy_tokenizers() -> None:
    legacy = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=[1, 2]),
        decode=lambda ids, skip_special_tokens=True: "legacy",
    )
    assert qwen_onnx._compiled_tokenizer(legacy) is legacy

    compiled = SimpleNamespace(encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=[7, 8]))
    uncompiled = SimpleNamespace(compile=lambda: compiled)
    model = SimpleNamespace(tokenizer=qwen_onnx._compiled_tokenizer(uncompiled))
    assert qwen_onnx.encode_text(model, "hi") == [7, 8]


def test_real_tokenizers_package_load_and_encode_round_trip(tmp_path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"hello": 0, "world": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))

    spec = Tokenizer.from_file(str(path))
    model = SimpleNamespace(tokenizer=qwen_onnx._compiled_tokenizer(spec))
    ids = qwen_onnx.encode_text(model, "hello world")
    assert isinstance(ids, list) and ids  # works for tokenizers 0.x and 1.x alike
    assert qwen_onnx.decode_text(model, ids)
