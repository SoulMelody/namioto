# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the parallel / resumable download path in `namioto.net`."""

from __future__ import annotations

import io

import pytest

from namioto import net


def _range_server(payload: bytes, *, support_ranges: bool = True, seen: list | None = None):
    """Fake `open_url`: answers Range headers with 206 and Content-Range like a real server."""

    class Response(io.BytesIO):
        def __init__(self, body: bytes, status: int, headers: dict):
            super().__init__(body)
            self.status = status
            self.headers = headers

    def fake_open(request, timeout=None):
        url = request.full_url
        range_header = request.get_header("Range")
        if seen is not None:
            seen.append((url, range_header))
        if not support_ranges or not range_header:
            return Response(payload, 200, {"Content-Length": str(len(payload))})
        spec = range_header.split("=", 1)[1]
        start_s, _, end_s = spec.partition("-")
        start = int(start_s)
        end = int(end_s) if end_s else len(payload) - 1
        body = payload[start : end + 1]
        headers = {
            "Content-Length": str(len(body)),
            "Content-Range": f"bytes {start}-{end}/{len(payload)}",
        }
        return Response(body, 206, headers)

    return fake_open


def test_small_file_uses_one_stream(tmp_path, monkeypatch) -> None:
    """Below the parallel threshold the single stream reads once and lands atomically."""
    payload = b"x" * 1024
    seen: list = []
    target = tmp_path / "small.bin"
    net.download_file(
        "https://example.test/small.bin",
        target,
        expected_size=len(payload),
        open_url=_range_server(payload, seen=seen),
    )
    assert target.read_bytes() == payload
    assert not target.with_name(f".{target.name}.part").exists()
    assert len(seen) == 1


def test_large_file_fetches_parallel_ranges_and_assembles_in_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(net, "PARALLEL_MIN_BYTES", 64)
    monkeypatch.setattr(net, "PARALLEL_CHUNK_BYTES", 10)
    monkeypatch.setattr(net, "PARALLEL_WORKERS", 4)
    payload = bytes(range(95))  # 95 unique bytes, 10-byte chunks (last one 5)
    seen: list = []
    progress: list[tuple[int, int]] = []
    target = tmp_path / "big.bin"
    net.download_file(
        "https://example.test/big.bin",
        target,
        expected_size=len(payload),
        progress=lambda done, total: progress.append((done, total)),
        open_url=_range_server(payload, seen=seen),
    )
    assert target.read_bytes() == payload
    # initial probe + one ranged request per chunk
    ranges = [rng for _, rng in seen[1:]]
    assert ranges and all(r and not r.startswith("bytes 0-") for r in ranges)
    assert len(ranges) == 10
    assert progress and progress[-1] == (len(payload), len(payload))


def test_parallel_falls_back_to_single_stream_without_range_support(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(net, "PARALLEL_MIN_BYTES", 64)
    monkeypatch.setattr(net, "PARALLEL_CHUNK_BYTES", 10)
    payload = b"y" * 128
    seen: list = []
    target = tmp_path / "norange.bin"
    net.download_file(
        "https://example.test/norange.bin",
        target,
        expected_size=len(payload),
        open_url=_range_server(payload, support_ranges=False, seen=seen),
    )
    assert target.read_bytes() == payload
    # first probe, then the parallel attempt gets a 200 and falls back; final single-stream read
    assert len(seen) >= 2


def test_resume_uses_part_prefix_only_for_same_source(tmp_path) -> None:
    payload = bytes(range(256)) * 64  # 16 KB
    target = tmp_path / "resume.bin"
    part = tmp_path / ".resume.bin.part"
    part.write_bytes(payload[:5000])  # prefix from an interrupted earlier run
    seen: list = []

    def fake_open(request, timeout=None):
        range_header = request.get_header("Range")
        seen.append(range_header)
        start = int(range_header.split("=", 1)[1].partition("-")[0]) if range_header else 0
        body = payload[start:]
        return type(
            "R",
            (io.BytesIO,),
            {"status": 206 if range_header else 200, "headers": {
                "Content-Length": str(len(body)),
                "Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}",
            }},
        )(body)

    # same URL recorded in the source marker -> resume from 5000, not from 0
    (tmp_path / ".resume.bin.part.url").write_text("https://a.test/f.bin", encoding="utf-8")
    net.download_file("https://a.test/f.bin", target, expected_size=len(payload), open_url=fake_open)
    assert target.read_bytes() == payload
    assert seen[0] == "bytes=5000-"


def test_a_different_source_does_not_reuse_partial_bytes_without_size(tmp_path) -> None:
    payload = bytes(range(256)) * 64
    target = tmp_path / "resume.bin"
    part = tmp_path / ".resume.bin.part"
    part.write_bytes(b"z" * 5000)
    (tmp_path / ".resume.bin.part.url").write_text("https://a.test/f.bin", encoding="utf-8")
    seen: list = []

    def fake_open(request, timeout=None):
        range_header = request.get_header("Range")
        seen.append(range_header)
        return type(
            "R",
            (io.BytesIO,),
            {"status": 200, "headers": {"Content-Length": str(len(payload))}},
        )(payload)

    net.download_file("https://b.test/f.bin", target, open_url=fake_open)
    assert target.read_bytes() == payload
    assert seen[0] is None  # started from the top instead of joining foreign partial bytes


def test_a_mirror_may_resume_a_partial_part_when_the_size_is_known(tmp_path) -> None:
    payload = bytes(range(256)) * 64
    target = tmp_path / "resume.bin"
    (tmp_path / ".resume.bin.part").write_bytes(payload[:5000])
    (tmp_path / ".resume.bin.part.url").write_text("https://a.test/f.bin", encoding="utf-8")
    seen: list = []

    def fake_open(request, timeout=None):
        range_header = request.get_header("Range")
        seen.append(range_header)
        start = int(range_header.split("=", 1)[1].partition("-")[0]) if range_header else 0
        body = payload[start:]
        return type(
            "R",
            (io.BytesIO,),
            {"status": 206 if range_header else 200, "headers": {
                "Content-Length": str(len(body)),
                "Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}",
            }},
        )(body)

    net.download_file("https://b.test/f.bin", target, expected_size=len(payload), open_url=fake_open)
    assert target.read_bytes() == payload
    assert seen[0] == "bytes=5000-"


@pytest.mark.parametrize("header,expected", [
    ("bytes 0-9/1000", 1000),
    ("bytes 0-9/*", None),
    (None, None),
    ("garbage", None),
])
def test_range_total_parsing(header, expected) -> None:
    assert net._parse_total_from_range(header) == expected
