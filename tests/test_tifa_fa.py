# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the official TiFA PyTorch alignment wrapper (no model weights loaded)."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from namioto.analysis import tifa_fa


def test_supports_only_chinese_and_cantonese() -> None:
    assert tifa_fa.supports("Chinese")
    assert tifa_fa.supports("Cantonese")
    assert not tifa_fa.supports("Japanese")
    assert not tifa_fa.supports("English")
    assert not tifa_fa.supports("zh")


def test_word_groups_are_disjoint_and_cover_every_index() -> None:
    anchors = [(i * 0.4, i * 0.4 + 0.3) for i in range(120)]
    groups = tifa_fa._word_groups(anchors)
    assert groups[0][0] == 0 and groups[-1][1] == 120
    assert all(a[1] == b[0] for a, b in zip(groups, groups[1:], strict=False))
    for lo, hi in groups:
        assert (hi - lo) <= tifa_fa.MAX_GROUP_WORDS


def test_align_song_refines_each_group_and_keeps_fallback_for_squeezed_words(monkeypatch) -> None:
    sr = 16000
    wav = np.ones(90 * sr, dtype=np.float32)
    words = [chr(0x4E00 + i) for i in range(60)]
    coarse = [(i * 1.0, i * 1.0 + 0.4) for i in range(60)]

    def fake_chunk(model, seg, text, lang_tag):
        assert lang_tag == "zh"
        return [(tok, 0.1 * i, 0.1 * i + 0.01) for i, tok in enumerate(text.split())]  # squeezed

    monkeypatch.setattr(tifa_fa, "_align_chunk", fake_chunk)
    model = {"backend": SimpleNamespace(sample_rate=sr)}

    spans = tifa_fa.align_song(model, wav, words, "Chinese", anchors=coarse)

    assert len(spans) == len(words)
    # squeezed 0.01 s spans are rejected in favor of the rough anchor spans
    assert spans[0] == (0.0, 0.4)
    assert spans[10] == (10.0, 10.4)
    starts = [span[0] for span in spans if span is not None]
    assert starts == sorted(starts)


def test_align_song_rejects_unsupported_language() -> None:
    model = {"backend": SimpleNamespace(sample_rate=16000)}
    with pytest.raises(ValueError, match="TiFA does not support"):
        tifa_fa.align_song(model, np.zeros(16000, dtype=np.float32), ["a"], "Japanese")


def test_verified_checks_every_required_file_sha256(tmp_path, monkeypatch) -> None:
    tifa_fa._VERIFIED_MODELS.clear()
    monkeypatch.setattr(tifa_fa, "REQUIRED_FILES", ("model.pt", "config.yaml"))
    folder = tmp_path / "ckpt"
    folder.mkdir()
    (folder / "model.pt").write_bytes(b"weights")
    (folder / "config.yaml").write_bytes(b"model: {}")
    hashes = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("model.pt", "config.yaml")
    }
    monkeypatch.setattr(tifa_fa, "EXPECTED_FILE_SHA256", hashes)

    assert tifa_fa._verified(folder)
    (folder / "config.yaml").write_bytes(b"corrupted")
    assert not tifa_fa._verified(folder)
