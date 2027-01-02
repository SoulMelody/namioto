# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the TiFA 1.0 ONNX alignment wrapper (no model weights downloaded)."""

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
    sr = 48000
    wav = np.ones(90 * sr, dtype=np.float32)
    words = [chr(0x4E00 + i) for i in range(60)]
    coarse = [(i * 1.0, i * 1.0 + 0.4) for i in range(60)]

    def fake_chunk(model, seg, text, lang_tag):
        assert lang_tag == "zh"
        return [(tok, 0.1 * i, 0.1 * i + 0.01) for i, tok in enumerate(text.split())]  # squeezed

    monkeypatch.setattr(tifa_fa, "_align_chunk", fake_chunk)
    model = {"sample_rate": sr}

    spans = tifa_fa.align_song(model, wav, words, "Chinese", anchors=coarse)

    assert len(spans) == len(words)
    # squeezed 0.01 s spans are rejected in favor of the rough anchor spans
    assert spans[0] == (0.0, 0.4)
    assert spans[10] == (10.0, 10.4)
    starts = [span[0] for span in spans if span is not None]
    assert starts == sorted(starts)


def test_align_song_rejects_unsupported_language() -> None:
    model = {"sample_rate": 48000}
    with pytest.raises(ValueError, match="TiFA does not support"):
        tifa_fa.align_song(model, np.zeros(48000, dtype=np.float32), ["a"], "Japanese")


def test_verified_checks_model_size_and_sha256(tmp_path, monkeypatch) -> None:
    payload = b"fake tifa onnx weights"
    target = tmp_path / tifa_fa.MODEL_NAME
    target.write_bytes(payload)
    monkeypatch.setattr(tifa_fa, "MODEL_SIZE", len(payload))
    monkeypatch.setattr(tifa_fa, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    tifa_fa._VERIFIED.clear()

    assert tifa_fa._verified(target)
    target.write_bytes(b"x" * len(payload))
    tifa_fa._VERIFIED.clear()
    assert not tifa_fa._verified(target)
    assert not tifa_fa._verified(tmp_path / "missing.onnx")


def test_resolve_model_downloads_and_rejects_corrupt_payload(tmp_path, monkeypatch) -> None:
    payload = b"onnx-model-bytes"
    monkeypatch.setattr(tifa_fa, "MODEL_SIZE", len(payload))
    monkeypatch.setattr(tifa_fa, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(tifa_fa, "model_dir", lambda: tmp_path)
    monkeypatch.setattr(tifa_fa.net, "mirrored", lambda url: "mirror/" + url)
    tifa_fa._VERIFIED.clear()

    seen: list[str] = []

    def fake_download(url, dest, **kwargs):
        seen.append(url)
        assert kwargs["expected_size"] == len(payload)
        dest.write_bytes(payload)
        return dest

    monkeypatch.setattr(tifa_fa.net, "download_file", fake_download)
    monkeypatch.setattr(tifa_fa.net, "opener", lambda: None)
    found = tifa_fa.resolve_model()
    assert found == tmp_path / tifa_fa.MODEL_NAME and found.read_bytes() == payload
    assert seen == ["mirror/" + tifa_fa.MODEL_URL]

    # corrupt cached file triggers a re-download rather than loading broken weights
    (tmp_path / tifa_fa.MODEL_NAME).write_bytes(b"corrupted!!")
    tifa_fa._VERIFIED.clear()
    tifa_fa.resolve_model()
    assert len(seen) == 2

    def bad_download(url, dest, **kwargs):
        dest.write_bytes(b"corrupted!!")
        return dest

    monkeypatch.setattr(tifa_fa.net, "download_file", bad_download)
    (tmp_path / tifa_fa.MODEL_NAME).unlink()
    tifa_fa._VERIFIED.clear()
    with pytest.raises(RuntimeError, match="SHA-256"):
        tifa_fa.resolve_model()
    assert not (tmp_path / tifa_fa.MODEL_NAME).exists()


def test_decode_viterbi_tracks_frames_and_skips_expensive_tokens() -> None:
    # token 0 peaks on frames 1..2, token 1 peaks on frames 4..5 (same syllable group: no internal gap)
    sim = np.full((7, 2), -1.0, dtype=np.float32)
    sim[1:3, 0] = 1.0
    sim[4:6, 1] = 1.0
    spans = tifa_fa._decode_viterbi(sim, [1, 1], skip_penalty=0.5)
    assert spans[0, 0] == 1 and spans[1, 1] == 6
    assert spans[0, 1] == spans[1, 0] and 3 <= spans[0, 1] <= 4

    # with two syllable groups a gap may be entered between them
    separated = tifa_fa._decode_viterbi(sim, [1, 2], skip_penalty=0.5)
    assert separated[0, 1] <= separated[1, 0]

    # very high skip penalty still never emits negative or non-monotonic spans
    skipped = tifa_fa._decode_viterbi(np.full((5, 3), -2.0, dtype=np.float32), [1, 1, 1], skip_penalty=0.5)
    assert np.all(np.diff(skipped[:, 1]) >= 0)


def test_encode_chunk_picks_first_encodable_reading_and_tracks_groups() -> None:
    phone_ids = {"zh/ong": 11, "zh/zh": 12, "zh/aa": 20}

    def group(script, phonemes):
        return SimpleNamespace(script=script, phonemes=phonemes)

    gw = [
        SimpleNamespace(
            text="重",
            readings=[
                SimpleNamespace(paths=[[group("chong", ["ch", "ong"])]]),
                SimpleNamespace(paths=[[group("zhong", ["zh", "ong"])]]),
            ],
        ),
        SimpleNamespace(
            text="未知",
            readings=[SimpleNamespace(paths=[[group("xx", ["unknown"])]])],
        ),
        SimpleNamespace(
            text="啊",
            readings=[SimpleNamespace(paths=[[group("aa", ["aa"])]])],
        ),
    ]
    fake_g2p = SimpleNamespace(convert=lambda text, languages: gw)
    tokens, owners, syl_ids, labels = tifa_fa._encode_chunk(fake_g2p, phone_ids, "重 未知 啊", "zh")
    assert tokens == [12, 11, 20]
    assert owners == [1, 1, 2]
    assert syl_ids == [1, 1, 2]
    assert labels == ["重", "啊"]
