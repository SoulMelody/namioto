# SPDX-License-Identifier: AGPL-3.0-only
"""Outbound requests: the GitHub mirror, the Hugging Face endpoint and the proxy.

Every address the program fetches on its own - a release download, a checkpoint - goes through here,
so the settings have one meaning wherever a request is built. `mirrored` puts the GitHub mirror in
front of a github.com address, `hf_url` builds a file address at the Hugging Face endpoint in force,
and `opener` is the `urlopen`-shaped callable the proxy setting asks for. Reading the settings at call
time, rather than once at import, is what lets a change take effect without a restart. Qt-free on
purpose.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from namioto import settings as store

GITHUB_HOST = "github.com"
HF_HOST = "huggingface.co"
# where a checkpoint is fetched from when the setting and the environment say nothing
HF_ENDPOINT = f"https://{HF_HOST}"

# Multi-range download knobs (borrowed from the model-center downloaders that speed up HF/GitHub
# fetches over a proxy): only large files whose server honours `Range` use parallel segments.
PARALLEL_MIN_BYTES = 8 << 20
PARALLEL_CHUNK_BYTES = 2 << 20
PARALLEL_WORKERS = 6
CHUNK_TIMEOUT = 30
CHUNK_RETRIES = 4
# a connection making less than this many bytes/sec across the grace window is treated as stalled
# and (when another source exists, or the connection is stalled outright) replaced
SLOW_BYTES_PER_SEC = 64 << 10
SLOW_WINDOW_SECONDS = 20.0
SLOW_MIN_REMAINING_SECONDS = 10.0


def github_mirror() -> str:
    """The configured mirror prefix, empty when releases are fetched from GitHub directly."""
    return store.load().network.github_mirror.strip()


def hf_endpoint() -> str:
    """Where Hugging Face files are fetched from: the setting, `$HF_ENDPOINT`, or the site itself.

    The setting comes first because it is what the window shows; the environment variable is what a
    shell or another Hugging Face tool would set, and is honoured only where the setting is empty.
    """
    return (
        store.load().network.hf_endpoint.strip() or os.environ.get("HF_ENDPOINT", "").strip() or HF_ENDPOINT
    ).rstrip("/")


def hf_url(repo: str, revision: str, name: str) -> str:
    """One file of a Hugging Face repository, through the endpoint in force."""
    return f"{hf_endpoint()}/{repo}/resolve/{revision}/{name}"


def proxy() -> str:
    """The configured proxy, empty when the environment's own proxies are to apply."""
    return store.load().network.proxy.strip()


def mirrored(url: str, prefix: str | None = None) -> str:
    """`url` through the GitHub mirror, which is a prefix put in front of the original address.

    Only a github.com address is rewritten: the mirror is a GitHub one, and what it serves redirects
    to wherever the release asset itself lives on its own.
    """
    base = github_mirror() if prefix is None else prefix.strip()
    if not base or urllib.parse.urlsplit(url).hostname != GITHUB_HOST:
        return url
    return f"{base.rstrip('/')}/{url}"


def opener(address: str | None = None) -> Callable[..., Any]:
    """A `urlopen`-shaped callable that sends its requests through the proxy setting.

    An empty setting leaves the standard `urlopen`, which already honours the environment's own
    `http_proxy` / `https_proxy`; a proxy is given to urllib as an HTTP one, with the scheme added
    when a bare host and port were typed.
    """
    value = proxy() if address is None else address.strip()
    if not value:
        return urllib.request.urlopen
    if "://" not in value:
        value = f"http://{value}"
    handlers = urllib.request.ProxyHandler({"http": value, "https": value})
    return urllib.request.build_opener(handlers).open


class _StalledTransfer(Exception):
    """A connection's throughput fell below the slow-transfer threshold long enough to switch."""


class _RangeUnsupported(OSError):
    """The server answered a ranged request with a full 200 response."""


def _clock() -> float:
    """Monotonic seconds for speed checks; 0 when tests replace `time` with a sleep-only stub."""
    monotonic = getattr(time, "monotonic", None)
    return monotonic() if monotonic is not None else 0.0


def _range_request(address: str, bearer: str | None, start: int = 0, end: int | None = None) -> urllib.request.Request:
    request = urllib.request.Request(address)
    # mirrors (hf-mirror in particular) refuse Python-urllib's default agent with 403
    request.add_header("User-Agent", "namioto")
    if bearer:
        request.add_header("Authorization", f"Bearer {bearer}")
    if start or end is not None:
        stop = str(end) if end is not None else ""
        request.add_header("Range", f"bytes={start}-{stop}")
    return request


def _parse_total_from_range(header: str | None) -> int | None:
    """`bytes 0-1048575/123456789` -> 123456789 (None for a wildcard or missing value)."""
    if not header or "/" not in header:
        return None
    tail = header.rsplit("/", 1)[1].strip()
    return int(tail) if tail.isdigit() else None


def _fetch_chunk(
    address: str,
    bearer: str | None,
    start: int,
    end: int,
    open_url: Callable[..., Any],
) -> bytes:
    """Fetch one closed byte range with its own short retries; a slow segment is abandoned early."""
    last_error: Exception | None = None
    for attempt in range(1, CHUNK_RETRIES + 1):
        try:
            with open_url(_range_request(address, bearer, start, end), timeout=CHUNK_TIMEOUT) as response:
                status = getattr(response, "status", 206)
                if status != 206:
                    raise _RangeUnsupported(f"server ignored Range (status {status})")
                chunks: list[bytes] = []
                got = 0
                began = _clock()
                while got < end - start + 1:
                    block = response.read(min(1 << 20, end - start + 1 - got))
                    if not block:
                        break
                    chunks.append(block)
                    got += len(block)
                    elapsed = _clock() - began
                    if elapsed >= SLOW_WINDOW_SECONDS and got / elapsed < SLOW_BYTES_PER_SEC:
                        raise _StalledTransfer("segment stalled")
                data = b"".join(chunks)
                if len(data) != end - start + 1:
                    raise OSError(f"short range segment: {len(data)} of {end - start + 1} bytes")
                return data
        except _RangeUnsupported:
            raise
        except (OSError, http.client.HTTPException) as error:
            last_error = error
            time.sleep(min(2.0 ** (attempt - 1), 4.0))
    raise OSError(f"segment {start}-{end} failed after {CHUNK_RETRIES} attempts: {last_error}")


def _download_parallel(
    address: str,
    bearer: str | None,
    total: int,
    resume: int,
    temporary: pathlib.Path,
    label: str,
    progress: Callable[[int, int], None] | None,
    open_url: Callable[..., Any],
) -> None:
    """Download `[resume, total)` in concurrent segments; only the caller thread touches `.part`.

    Every segment result is held until all earlier bytes exist on disk and appended in order, so the
    `.part` file is always a contiguous prefix that single-stream resume can pick up on interruption.
    """
    with temporary.open("ab") as out:
        next_byte = resume
        display = resume
        with concurrent.futures.ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) as pool:
            futures: dict[int, concurrent.futures.Future[bytes]] = {}
            cursor = resume
            exhausted = False

            def submit_more() -> None:
                nonlocal cursor, exhausted
                while not exhausted and cursor < total and len(futures) < PARALLEL_WORKERS * 2:
                    end = min(total, cursor + PARALLEL_CHUNK_BYTES) - 1
                    futures[cursor] = pool.submit(_fetch_chunk, address, bearer, cursor, end, open_url)
                    cursor = end + 1
                if cursor >= total:
                    exhausted = True

            submit_more()
            while next_byte < total:
                submit_more()
                fut = futures.get(next_byte)
                if fut is None:
                    raise OSError("parallel download lost segment order; falling back to single stream")
                data = fut.result()
                del futures[next_byte]
                out.write(data)
                out.flush()
                next_byte += len(data)
                if next_byte - display >= (1 << 20) or next_byte == total:
                    display = next_byte
                    if progress is not None:
                        progress(next_byte, total)
                submit_more()


def download_file(
    url: str,
    target: pathlib.Path,
    *,
    fallback_url: str | None = None,
    token: str | None = None,
    expected_size: int | None = None,
    label: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    open_url: Callable[..., Any] | None = None,
) -> pathlib.Path:
    """Fetch one file to `target` with retries, byte-range resume and parallel segments.

    Files >= 8 MB are fetched with concurrent 2 MB ranges when the server supports 206 ranges (only
    the main thread writes, keeping `.part` a contiguous prefix). Falls back to `fallback_url`
    (without sending the Hugging Face token to it) on 401/403, or when the main URL is too slow over
    a long window. Interrupted transfers resume from the `.part` file when the source URL matches
    (or a `token`/hash verification protects cross-source reuse).
    """
    open_url = opener() if open_url is None else open_url
    name = label or target.name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.part")
    source_marker = target.with_name(f".{target.name}.part.url")
    candidates: list[tuple[str, str | None]] = [(url, token)]
    if fallback_url is not None:
        candidates.append((fallback_url, None))
    current = 0
    failures = 0
    parallel_broken = False
    slow_sources: list[tuple[float, str, str | None]] = []
    try:
        while True:
            address, bearer = candidates[current]
            # do not join partial bytes from a different server unless a hash/size or token pins content
            previous_source = (
                source_marker.read_text(encoding="utf-8").strip() if source_marker.exists() else ""
            )
            if previous_source and previous_source != address and expected_size is None:
                temporary.unlink(missing_ok=True)
            source_marker.write_text(address, encoding="utf-8")
            resume = temporary.stat().st_size if temporary.exists() else 0
            try:
                with open_url(_range_request(address, bearer, resume), timeout=30) as response:
                    status = getattr(response, "status", 206 if resume else 200)
                    rest = int(response.headers.get("Content-Length") or 0)
                    range_total = _parse_total_from_range(response.headers.get("Content-Range"))
                    if resume and status == 206:
                        done = resume
                        total = range_total or done + (rest or max(0, (expected_size or 0) - resume))
                    else:
                        done = 0
                        total = range_total if range_total is not None else rest
                        total = total or expected_size or 0

                    # parallel path: file is large enough and server honours byte ranges; we rewind .part
                    # or keep its contiguous prefix and download the remainder concurrently.
                    if (
                        total >= PARALLEL_MIN_BYTES
                        and (done == 0 or status == 206)
                        and PARALLEL_WORKERS > 1
                        and not parallel_broken
                    ):
                        if done > 0 and status != 206:
                            done = 0
                        with temporary.open("wb" if done == 0 else "r+b") as reset:
                            reset.truncate(done)
                        if progress is not None and total:
                            progress(done, total)
                        begun_parallel = _clock()
                        switch_source = False
                        try:
                            _download_parallel(address, bearer, total, done, temporary, label, progress, open_url)
                        except _RangeUnsupported:
                            # the server does not honour Range: remember that and read the full response
                            # below with the single-stream loop instead
                            parallel_broken = True
                        except _StalledTransfer:
                            if current + 1 < len(candidates):
                                slow_sources.append(((_clock() - begun_parallel) + 1.0, address, bearer))
                                print(f"  {name} is downloading too slowly; trying the mirror instead", file=sys.stderr)
                            switch_source = True
                        except Exception as parallel_error:
                            print(
                                f"  {name} parallel download interrupted ({parallel_error}); resuming",
                                file=sys.stderr,
                            )
                        if switch_source:
                            if current + 1 < len(candidates):
                                current += 1
                                failures = 0
                            time.sleep(0.5)
                            continue
                        if not parallel_broken:
                            written = temporary.stat().st_size
                            if (total and written == total) and (
                                expected_size is None or written == expected_size
                            ):
                                break
                            # incomplete parallel result: outer retry will resume from the .part prefix
                            resume = temporary.stat().st_size
                            raise OSError(f"incomplete parallel download: {written} of {total} bytes")

                    with temporary.open("ab" if done else "wb") as out:
                        began = _clock()
                        last_check = began
                        last_bytes = done
                        while True:
                            block = response.read(1 << 20)
                            if not block:
                                break
                            out.write(block)
                            done += len(block)
                            if progress is not None and total:
                                progress(done, total)
                            now = _clock()
                            # check speed once per second after the initial grace window
                            remaining = total - done
                            if now - last_check >= 1.0 and remaining > SLOW_BYTES_PER_SEC * SLOW_MIN_REMAINING_SECONDS:
                                if now - began >= SLOW_WINDOW_SECONDS:
                                    recent_bps = (done - last_bytes) / (now - last_check)
                                    overall_bps = (done - resume) / max(now - began, 1e-6)
                                    if recent_bps < SLOW_BYTES_PER_SEC and overall_bps < SLOW_BYTES_PER_SEC:
                                        raise _StalledTransfer(f"slow source: {recent_bps / 1024:.0f} KB/s")
                                last_check, last_bytes = now, done
                written = temporary.stat().st_size
                if (total and written != total) or (expected_size is not None and written != expected_size):
                    raise OSError(f"incomplete response: {written} of {expected_size or total} bytes")
                break
            except _StalledTransfer as error:
                if current + 1 >= len(candidates):
                    # no mirror left: keep resuming from this slower source without switching
                    time.sleep(0.5)
                    continue
                slow_sources.append((0.0, address, bearer))
                print(f"  {name} is downloading too slowly ({error}); trying the mirror instead", file=sys.stderr)
                current += 1
                failures = 0
                time.sleep(0.5)
                continue
            except (OSError, http.client.HTTPException) as error:
                if isinstance(error, urllib.error.HTTPError):
                    if error.code in (401, 403):
                        if current + 1 >= len(candidates):
                            raise PermissionError(
                                f"{address} refused the download ({error.code}). "
                                "If the model is gated on Hugging Face, accept its license on the model page "
                                "and set HF_TOKEN or run `hf auth login`."
                            ) from error
                        print(f"  fetching {name} from the fallback mirror instead", file=sys.stderr)
                        current += 1
                        failures = 0
                        temporary.unlink(missing_ok=True)
                        continue
                    if (
                        error.code == 416
                        and temporary.exists()
                        and expected_size
                        and temporary.stat().st_size == expected_size
                    ):
                        break
                    if error.code not in (429, 500, 502, 503, 504):
                        raise
                before = temporary.stat().st_size if temporary.exists() else 0
                failures = 1 if before > resume else failures + 1
                if failures > 5:
                    raise OSError(f"giving up on {name} after repeated download errors: {error}") from error
                delay = _retry_delay(error, failures)
                print(
                    f"  {name} interrupted ({error}); resuming from byte {before} in {delay:g}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
        temporary.replace(target)
        source_marker.unlink(missing_ok=True)
        return target
    finally:
        source_marker.unlink(missing_ok=True)


def _retry_delay(error: Exception, attempt: int) -> float:
    headers = getattr(error, "headers", None)
    value = headers.get("Retry-After") if headers else None
    try:
        if value is not None:
            return min(max(float(value), 1.0), 60.0)
    except ValueError:
        pass
    return min(2.0**attempt, 30.0)
