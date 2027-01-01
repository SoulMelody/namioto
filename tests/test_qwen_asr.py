# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the ONNX Qwen recognizer: directories, runtime checks, and prompt/decoding wiring."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from namioto.analysis import qwen_asr


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path


def _complete(folder: pathlib.Path, files) -> pathlib.Path:
    for name in files:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    return folder


def test_the_model_directory_is_the_data_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert qwen_asr.model_dir() == tmp_path / "namioto" / "models" / "qwen3-asr-0.6b-onnx"
    assert qwen_asr.model_dir("1.7B").name == "qwen3-asr-1.7b-onnx"


def test_a_directory_missing_a_file_is_refused_by_name(tmp_path) -> None:
    folder = tmp_path / "half"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError) as error:
        qwen_asr.resolve_model(folder, download=False)

    assert "onnx/audio_encoder_fp16.onnx" in str(error.value)
    assert "merges.txt" in str(error.value)


def test_a_complete_directory_is_used_as_it_is(tmp_path) -> None:
    folder = _complete(tmp_path / "whole", qwen_asr.CHECKPOINT.files)
    assert qwen_asr.resolve_model(folder, download=False) == folder
    assert qwen_asr.is_installed(folder) is True


def test_the_model_is_refused_without_its_runtime(monkeypatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", None)
    with pytest.raises(ModuleNotFoundError) as error:
        qwen_asr.load("/models")
    assert "onnxruntime" in str(error.value)


def _stub_engine(monkeypatch, raw_outputs: list[str]) -> list[str]:
    prompts: list[str] = []
    monkeypatch.setattr(qwen_asr, "load_waveform", lambda path: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(qwen_asr, "split_asr_audio", lambda wav: [wav])
    monkeypatch.setattr(qwen_asr, "run_encoder", lambda model, wav: (np.zeros((2, 8), dtype=np.float32), 2))

    def encode(model, prompt, mel_frames):
        prompts.append(prompt)
        return np.array([[1, 2]], dtype=np.int64)

    monkeypatch.setattr(qwen_asr, "encode_with_audio", encode)
    monkeypatch.setattr(qwen_asr, "embed_prompt", lambda model, ids, features: np.zeros((1, 2, 8), dtype=np.float32))
    monkeypatch.setattr(qwen_asr, "greedy_generate", lambda model, emb: [5, 6])
    monkeypatch.setattr(qwen_asr, "decode_text", lambda model, ids: raw_outputs.pop(0))
    return prompts


def test_forced_language_appends_the_text_tag_suffix(monkeypatch) -> None:
    prompts = _stub_engine(monkeypatch, ["きみのこえ"])
    assert qwen_asr.recognize(object(), "/tmp/a.wav", "Japanese") == "きみのこえ"
    assert prompts[0].endswith("<|im_start|>assistant\nlanguage Japanese<asr_text>")


def test_an_empty_language_parses_the_meta_tag(monkeypatch) -> None:
    prompts = _stub_engine(monkeypatch, ["language Japanese<asr_text>きみのこえ"])
    assert qwen_asr.recognize(object(), "/tmp/a.wav") == "きみのこえ"
    assert prompts[0].endswith("<|im_start|>assistant\n")


def test_an_unknown_language_is_refused_before_the_run() -> None:
    with pytest.raises(ValueError):
        qwen_asr.recognize(object(), "/tmp/a.wav", "Klingon")


def test_younicorn_variants_are_distinct_downloadable_choices() -> None:
    from namioto.analysis import alignment

    default_spec = next(item for item in alignment.PARAMETERS if item.name == "asr_model")
    assert qwen_asr.ASR_MODELS[0] == "0.6B" and default_spec.default == "0.6B"
    spec = qwen_asr.checkpoint("1.7B-fp16")
    assert spec.repo == "Younicorn/Qwen3-ASR-1.7B-ONNX"
    assert "onnx/audio_encoder_fp16.onnx" in spec.files
    assert "onnx/decoder_model_merged_fp16.onnx_data" in spec.files
    assert "onnx/embed_tokens_fp16.onnx" in spec.files
    # the mixed yd-q8mf16 decoder pairs with the fp16 embedding table
    yd = qwen_asr.checkpoint("1.7B-yd-q8mf16")
    assert "onnx/embed_tokens_fp16.onnx" in yd.files and "onnx/embed_tokens_yd-q8mf16.onnx" not in yd.files
    # each option gets its own directory so different precisions can coexist
    dirs = {qwen_asr.checkpoint(name).directory for name in qwen_asr.ASR_MODELS}
    assert len(dirs) == len(qwen_asr.ASR_MODELS)


def test_the_17b_checkpoint_uses_its_own_onnx_folder_and_sharded_repo(tmp_path) -> None:
    spec = qwen_asr.checkpoint("1.7B")
    assert spec.repo == "subtitleking/qwen3-asr-1.7b-onnx"
    assert "onnx/decoder_model_merged_q4.onnx_data" in spec.files
    assert qwen_asr.model_dir("1.7B").name == "qwen3-asr-1.7b-onnx"
    folder = _complete(tmp_path / "qwen3-asr-1.7b-onnx", spec.files)
    assert qwen_asr.resolve_model(size="1.7B", explicit=folder, download=False) == folder
    with pytest.raises(ValueError, match="unknown ASR model size"):
        qwen_asr.checkpoint("3B")


def test_load_opens_the_three_onnx_sessions_via_model_store(tmp_path, monkeypatch) -> None:
    spec = qwen_asr.CHECKPOINT
    folder = _complete(tmp_path / "whole", spec.files)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "generation_config.json").write_text('{"eos_token_id": [151643, 151645]}', encoding="utf-8")
    opened: list[str] = []

    monkeypatch.setattr(
        "tokenizers.Tokenizer.from_file",
        classmethod(lambda cls, path: object()),
    )

    from namioto.analysis import model_store

    def fake_session(path, provider):
        opened.append(pathlib.Path(path).name)
        return object()

    monkeypatch.setattr(model_store, "session", fake_session)
    model = qwen_asr.load(folder, device="cpu")
    assert opened == ["audio_encoder_fp16.onnx", "embed_tokens_q4.onnx", "decoder_model_merged_q4.onnx"]
    assert model.eos_ids == (151643, 151645)
