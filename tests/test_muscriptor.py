# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the MuScriptor side: where a checkpoint is filed, and how its events become parts."""

from __future__ import annotations

import pytest

from namioto.analysis import muscriptor
from namioto.analysis.notes import Part


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(
        muscriptor, "model_dir", lambda size: tmp_path / "models" / "muscriptor" / muscriptor._size(size)
    )
    monkeypatch.delenv("NAMIOTO_MUSCRIPTOR_MODEL", raising=False)
    return tmp_path


def test_an_unknown_size_is_refused() -> None:
    with pytest.raises(ValueError):
        muscriptor.model_dir("tiny")


def test_a_checkpoint_is_installed_only_when_both_files_are_there(tmp_path) -> None:
    folder = muscriptor.model_dir("small")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    assert muscriptor.is_installed("small") is False

    (folder / "model.safetensors").write_bytes(b"weights")
    assert muscriptor.is_installed("small") is True
    assert muscriptor.resolve_model(size="small", download=False) == folder


def test_an_explicit_directory_wins_over_a_download(tmp_path) -> None:
    folder = tmp_path / "given"
    folder.mkdir()
    for name in muscriptor.MODEL_FILES:
        (folder / name).write_bytes(b"x")

    assert muscriptor.resolve_model(folder, size="large", download=False) == folder


def test_a_directory_missing_a_file_is_not_a_checkpoint(tmp_path) -> None:
    folder = tmp_path / "half"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        muscriptor.resolve_model(folder, download=False)


def test_events_become_one_part_per_instrument(monkeypatch) -> None:
    class NoteStart:
        def __init__(self, instrument, pitch, start):
            self.instrument = instrument
            self.pitch = pitch
            self.start_time = start

    class NoteEnd:
        def __init__(self, start, end):
            self.start_event = start
            self.end_time = end

    class Progress:
        def __init__(self, completed, total):
            self.completed = completed
            self.total = total

    class Events:
        NoteStartEvent = NoteStart
        NoteEndEvent = NoteEnd
        ProgressEvent = Progress

    class Torch:
        @staticmethod
        def inference_mode():
            from contextlib import nullcontext

            return nullcontext()

    starts = [NoteStart("violin", 60, 0.0), NoteStart("cello", 48, 0.5)]
    emitted = [Progress(1, 2), NoteEnd(starts[0], 0.5), NoteEnd(starts[1], 1.0)]

    class Model:
        def transcribe(self, path, **kwargs):
            return iter(emitted)

    monkeypatch.setitem(__import__("sys").modules, "torch", Torch)
    monkeypatch.setitem(__import__("sys").modules, "muscriptor.events", Events)
    seen = []
    parts = muscriptor.extract(Model(), "/tmp/song.wav", progress=lambda done, total: seen.append((done, total)))

    assert parts == [
        Part("violin", 40, ((0.0, 0.5, 60.0),)),
        Part("cello", 42, ((0.5, 1.0, 48.0),)),
    ]
    assert seen == [(1, 2)]


def test_an_instrument_the_model_does_not_know_is_refused() -> None:
    with pytest.raises(ValueError):
        muscriptor.extract(object(), "/tmp/song.wav", instruments=("bagpipe",))


def test_download_sends_hf_token_and_explains_a_gated_repo(monkeypatch) -> None:
    import io
    import urllib.error

    from huggingface_hub import get_token

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    assert get_token() == "hf_test_token"
    seen = {}

    def open_ok(request, timeout=None):
        seen["auth"] = request.get_header("Authorization")
        return io.BytesIO(b"{}")

    assert muscriptor._fetch(open_ok, "https://example.test/config.json", "MuScriptor/muscriptor-small").read() == b"{}"
    assert seen["auth"] == "Bearer hf_test_token"

    def open_gated(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)

    with pytest.raises(PermissionError, match="accept the license"):
        muscriptor._fetch(open_gated, "https://example.test/config.json", "MuScriptor/muscriptor-small")


def test_install_falls_back_to_modelscope_when_hf_is_gated(monkeypatch) -> None:
    import io
    import urllib.error

    monkeypatch.setattr(
        muscriptor,
        "_CHECKPOINTS",
        {"small": ("MuScriptor/muscriptor-small", "rev", {"config.json": 2, "model.safetensors": 2})},
    )
    seen = []

    class Response(io.BytesIO):
        headers: dict = {}

    def fake_open(request, timeout=None):
        url = request.full_url if hasattr(request, "full_url") else request
        auth = request.get_header("Authorization") if hasattr(request, "get_header") else None
        seen.append((url, auth))
        if "modelscope.cn" not in url:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        return Response(b"{}")

    monkeypatch.setattr(muscriptor.net, "opener", lambda: fake_open)
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    folder = muscriptor.install("small")
    assert (folder / "config.json").read_bytes() == b"{}"
    assert seen[0][0].endswith("/MuScriptor/muscriptor-small/resolve/rev/config.json")
    assert seen[0][1] == "Bearer hf_secret"
    assert seen[-1][0].startswith("https://www.modelscope.cn/models/MuScriptor/muscriptor-small/resolve/master/")
    assert seen[-1][1] is None
    assert sum(1 for url, _ in seen if "huggingface" in url or "resolve/rev" in url) == 2


def test_download_resumes_after_a_429(monkeypatch) -> None:
    import io
    import urllib.error

    monkeypatch.setattr(muscriptor, "time", type("T", (), {"sleep": staticmethod(lambda s: None)})())
    payload = b"0123456789abcdef"
    monkeypatch.setattr(
        muscriptor,
        "_CHECKPOINTS",
        {"small": ("MuScriptor/muscriptor-small", "rev", {"model.safetensors": len(payload), "config.json": 2})},
    )

    class Response(io.BytesIO):
        def __init__(self, data, status=200):
            super().__init__(data)
            self.status = status
            self.headers = {"Content-Length": str(len(data))}

    calls = []

    def fake_open(request, timeout=None):
        url = request.full_url
        rng = request.get_header("Range")
        calls.append((url, rng))
        if url.endswith("config.json"):
            return Response(b"{}")
        if not rng:
            return Response(payload[:8])
        if len(calls) <= 3:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "1"}, None)
        start = int(rng.removeprefix("bytes=").rstrip("-"))
        return Response(payload[start:], 206)

    monkeypatch.setattr(muscriptor.net, "opener", lambda: fake_open)
    folder = muscriptor.install("small")
    assert (folder / "model.safetensors").read_bytes() == payload
    assert (folder / "config.json").read_bytes() == b"{}"
    assert any(rng == "bytes=8-" for _, rng in calls)


def test_a_single_codebook_key_is_remapped() -> None:
    assert muscriptor._remap("emb.0.weight") == "emb.weight"
    assert muscriptor._remap("linears.0.weight") == "linear.weight"
    assert muscriptor._remap("transformer.weight") == "transformer.weight"
    with pytest.raises(ValueError):
        muscriptor._remap("emb.1.weight")
