# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the alignment run layer: its parameters, the windows, and the child entry."""

from __future__ import annotations

import queue

import numpy as np
import pytest
import soundfile

from namioto.analysis import alignment, omniasr_aligner, qwen_asr, tifa_fa

AUDIO = "/tmp/song.wav"


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path


def drain(channel) -> list[tuple]:
    messages = []
    while True:
        try:
            messages.append(channel.get_nowait())
        except queue.Empty:
            return messages


def test_every_parameter_is_a_usable_field() -> None:
    names = [item.name for item in alignment.PARAMETERS]
    assert len(names) == len(set(names))
    for item in alignment.PARAMETERS:
        assert item.caption
        assert len(item.labels) in (0, len(item.choices)), item.name
        assert item.kind != "choice" or item.default in item.choices, item.name
        if item.kind in ("int", "float"):
            assert item.high > item.low, item.name
            assert item.low <= item.default <= item.high, item.name


def test_the_languages_are_the_ones_the_model_names() -> None:
    offered = next(item for item in alignment.PARAMETERS if item.name == "language")
    assert offered.choices == omniasr_aligner.LANGUAGES


def test_a_bad_parameter_falls_back_to_its_default() -> None:
    values = alignment.coerce_parameters({"language": "Klingon", "quantize": 3})
    assert values["language"] == "Japanese"
    assert values["quantize"] == 0
    assert alignment.coerce_parameters("nonsense") == alignment.default_parameters()


def test_the_parameters_round_trip() -> None:
    values = alignment.default_parameters()
    values.update(language="Chinese", device="gpu", quantize=4)
    alignment.save_parameters(values)

    loaded = alignment.load_parameters()
    assert loaded["language"] == "Chinese"
    assert loaded["device"] == "gpu"
    assert loaded["quantize"] == 4


def test_alignment_aligns_the_whole_file_without_cutting_by_guessed_starts(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    soundfile.write(audio, np.zeros(16000 * 4, dtype=np.float32), 16000)
    monkeypatch.setattr(omniasr_aligner, "resolve_model", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(omniasr_aligner, "load", lambda folder, device="cpu": object())
    calls: list[tuple[str, str]] = []

    def fake_align(model, path, text, language):
        calls.append((str(path), text))
        return [omniasr_aligner.Unit(char, index, index + 0.5) for index, char in enumerate(text.split())]

    monkeypatch.setattr(omniasr_aligner, "align", fake_align)
    channel: queue.Queue = queue.Queue()
    # all-zero guessed starts used to put the whole song into one short audio slice and drop the tail
    alignment.align(str(audio), ["き", "み", "の"], [0.0, 0.0, 0.0], {}, channel)

    messages = drain(channel)
    assert calls == [(str(audio), "き み の")]  # the original full file, in one pass
    assert messages[-1] == ("done", [(0.0, 0.5), (1.0, 1.5), (2.0, 2.5)])


def test_chinese_routes_to_tifa_and_japanese_to_omniasr(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    soundfile.write(audio, np.zeros(16000, dtype=np.float32), 16000)
    calls: list[str] = []

    monkeypatch.setattr(tifa_fa, "resolve_model", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(tifa_fa, "load", lambda folder, device="cpu": {"tifa": True})

    def fake_tifa(model, path, words, language, queue, anchors=None):
        calls.append(f"tifa:{language}:{len(words)}")
        assert anchors is not None and len(anchors) == len(words)  # coarse anchors passed through
        return [(float(i), float(i) + 0.4) for i in range(len(words))]

    monkeypatch.setattr(tifa_fa, "align_song", fake_tifa)
    monkeypatch.setattr(omniasr_aligner, "resolve_model", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(omniasr_aligner, "load", lambda folder, device="cpu": object())
    monkeypatch.setattr(
        omniasr_aligner,
        "align",
        lambda m, p, text, lang: (
            calls.append(f"omnia:{lang}") or [omniasr_aligner.Unit(c, i, i + 0.5) for i, c in enumerate(text.split())]
        ),
    )

    zh_channel: queue.Queue = queue.Queue()
    alignment.align(str(audio), ["嶙", "峋"], [0.0, 1.0], {"language": "Chinese"}, zh_channel)
    assert calls == ["omnia:Chinese", "tifa:Chinese:2"]
    assert drain(zh_channel)[-1] == ("done", [(0.0, 0.4), (1.0, 1.4)])

    ja_channel: queue.Queue = queue.Queue()
    alignment.align(str(audio), ["あ", "い"], [0.0, 1.0], {"language": "Japanese"}, ja_channel)
    assert calls == ["omnia:Chinese", "tifa:Chinese:2", "omnia:Japanese"]
    assert drain(ja_channel)[-1] == ("done", [(0.0, 0.5), (1.0, 1.5)])


def test_tifa_missing_runtime_falls_back_to_omniasr(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    soundfile.write(audio, np.zeros(16000, dtype=np.float32), 16000)
    monkeypatch.setattr(tifa_fa, "resolve_model", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no ckpt")))
    monkeypatch.setattr(omniasr_aligner, "resolve_model", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(omniasr_aligner, "load", lambda folder, device="cpu": object())
    monkeypatch.setattr(
        omniasr_aligner,
        "align",
        lambda m, p, text, lang: [omniasr_aligner.Unit("嶙", 0.0, 0.5), omniasr_aligner.Unit("峋", 0.5, 1.0)],
    )
    channel: queue.Queue = queue.Queue()

    alignment.align(str(audio), ["嶙", "峋"], [0.0, 0.5], {"language": "Cantonese"}, channel)

    messages = drain(channel)
    assert any("falling back to OmniaSR CTC" in msg[1] for msg in messages if msg[0] == "log")
    assert messages[-1] == ("done", [(0.0, 0.5), (0.5, 1.0)])


def test_run_key_separates_tifa_and_omniasr_backends() -> None:
    values = alignment.default_parameters()
    zh_key = alignment.run_key(AUDIO, ["嶙", "峋"], dict(values, language="Chinese"))
    ja_key = alignment.run_key(AUDIO, ["嶙", "峋"], dict(values, language="Japanese"))
    yue_key = alignment.run_key(AUDIO, ["嶙", "峋"], dict(values, language="Cantonese"))
    assert zh_key != ja_key
    assert zh_key != yue_key


def test_the_run_key_follows_the_words_and_leaves_quantize_out() -> None:
    values = alignment.default_parameters()
    assert alignment.run_key(AUDIO, ["き", "み"], values) == alignment.run_key(AUDIO, ["き", "み"], values)
    assert alignment.run_key(AUDIO, ["き", "み"], values) != alignment.run_key(AUDIO, ["き", "の"], values)
    assert alignment.run_key(AUDIO, ["き"], values) != alignment.run_key(
        AUDIO, ["き"], dict(values, language="Chinese")
    )
    assert alignment.run_key(AUDIO, ["き"], values) == alignment.run_key(AUDIO, ["き"], dict(values, quantize=4))
    assert alignment.run_key(AUDIO, ["き"], values) == alignment.run_key(AUDIO, ["き"], dict(values, asr_model="1.7B"))


def test_a_run_is_found_by_its_exact_inputs() -> None:
    values = alignment.default_parameters()
    spans = [(0.0, 0.5), None, (1.0, 1.5)]
    alignment.save_run(AUDIO, ["き", "み", "の"], values, spans)

    assert alignment.find_run(AUDIO, ["き", "み", "の"], values) == spans
    assert alignment.find_run(AUDIO, ["き", "み"], values) is None
    assert alignment.find_run("/tmp/other.wav", ["き", "み", "の"], values) is None


def test_a_stored_run_of_another_version_is_not_reused(tmp_path) -> None:
    values = alignment.default_parameters()
    alignment.save_run(AUDIO, ["き"], values, [(0.0, 0.5)])
    path = alignment._results_path(AUDIO)
    path.write_text('{"version": 99, "runs": {}}', encoding="utf-8")

    assert alignment.find_run(AUDIO, ["き"], values) is None


def test_snapping_moves_the_onset_and_keeps_the_end() -> None:
    # at 120 BPM a 1/16 cell is 0.125 s
    assert alignment.snap_onsets([(0.51, 1.0), None], 120.0, 4) == [(0.5, 1.0), None]


def test_snapping_refuses_a_span_the_grid_would_flip() -> None:
    # the grid moves this onset to 0.5, which is past its own end, so there is no span to keep
    assert alignment.snap_onsets([(0.49, 0.5)], 120.0, 4) == [None]
    assert alignment.snap_onsets([(0.26, 0.3)], 120.0, 4) == [(0.25, 0.3)]


def test_the_child_reports_the_spans_it_found(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    soundfile.write(audio, np.zeros(16000, dtype=np.float32), 16000)
    monkeypatch.setattr(omniasr_aligner, "resolve_model", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(omniasr_aligner, "load", lambda folder, device="cpu": object())

    def fake_align(model, part, text, language):
        return [omniasr_aligner.Unit(char, index * 0.5, index * 0.5 + 0.5) for index, char in enumerate(text.split())]

    monkeypatch.setattr(omniasr_aligner, "align", fake_align)
    channel: queue.Queue = queue.Queue()

    alignment.align(str(audio), ["き", "み"], [0.0, 0.5], {}, channel)

    messages = drain(channel)
    assert messages[-1] == ("done", [(0.0, 0.5), (0.5, 1.0)])
    assert any(kind == "progress" for kind, *_ in messages)


def test_the_child_reports_a_missing_runtime(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    soundfile.write(audio, np.zeros(16000, dtype=np.float32), 16000)
    monkeypatch.setattr(omniasr_aligner, "resolve_model", lambda *args, **kwargs: tmp_path)

    def missing(folder, device="cpu"):
        raise ModuleNotFoundError(omniasr_aligner.MISSING)

    monkeypatch.setattr(omniasr_aligner, "load", missing)
    channel: queue.Queue = queue.Queue()

    alignment.align(str(audio), ["き"], [0.0], {}, channel)

    messages = drain(channel)
    assert ("log", omniasr_aligner.MISSING) in messages
    assert messages[-1][0] == "error"


def _fake_asr_session():
    from types import SimpleNamespace

    return SimpleNamespace(close=lambda: None)


def test_the_recognition_child_reports_the_text_it_heard(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    soundfile.write(audio, np.zeros(16000, dtype=np.float32), 16000)
    monkeypatch.setattr(qwen_asr, "resolve_model", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(qwen_asr, "load", lambda folder, backend="cpu", **kwargs: _fake_asr_session())
    calls: list = []

    def fake_recognize(model, path, language=""):
        calls.append((path, language))
        return "きみのこえ"

    monkeypatch.setattr(qwen_asr, "recognize", fake_recognize)
    channel: queue.Queue = queue.Queue()

    alignment.recognize(str(audio), {"asr_language": "Japanese"}, channel)

    messages = drain(channel)
    assert messages[-1] == ("done", "きみのこえ")
    assert calls == [(str(audio), "Japanese")]


def test_the_recognition_child_reports_a_missing_runtime(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(qwen_asr, "resolve_model", lambda *args, **kwargs: tmp_path)

    def missing(folder, backend="cpu", **kwargs):
        raise ModuleNotFoundError(qwen_asr.MISSING)

    monkeypatch.setattr(qwen_asr, "load", missing)
    channel: queue.Queue = queue.Queue()

    alignment.recognize(str(tmp_path / "song.wav"), {}, channel)

    messages = drain(channel)
    assert ("log", qwen_asr.MISSING) in messages
    assert messages[-1][0] == "error"


def test_the_recognition_child_uses_the_chosen_asr_model_size_and_backend(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    soundfile.write(audio, np.zeros(16000, dtype=np.float32), 16000)
    sizes: list[str] = []
    backends: list[str] = []
    monkeypatch.setattr(qwen_asr, "resolve_model", lambda *args, size="0.6B", **kwargs: sizes.append(size) or tmp_path)

    def fake_load(folder, backend="cpu", **kwargs):
        backends.append(backend)
        return _fake_asr_session()

    monkeypatch.setattr(qwen_asr, "load", fake_load)
    monkeypatch.setattr(qwen_asr, "recognize", lambda model, path, language="": "歌詞")
    channel: queue.Queue = queue.Queue()

    alignment.recognize(str(audio), {"asr_model": "1.7B", "asr_backend": "vulkan"}, channel)

    messages = drain(channel)
    assert sizes == ["1.7B"] and backends == ["vulkan"]
    assert ("log", f"{qwen_asr.checkpoint('1.7B').repo} (CrispASR vulkan), auto") in messages
    assert messages[-1] == ("done", "歌詞")
