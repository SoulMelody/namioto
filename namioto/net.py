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
    """Fetch one file to `target` with retries and byte-range resume.

    Falls back to `fallback_url` (without sending the Hugging Face token to it) when `url` answers
    401 or 403. Rate limits (429) and 5xx answers wait for `Retry-After` or a backoff, and interrupted
    transfers resume from the bytes already in the `.part` file rather than starting over.
    """
    open_url = opener() if open_url is None else open_url
    name = label or target.name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.part")
    candidates: list[tuple[str, str | None]] = [(url, token)]
    if fallback_url is not None:
        candidates.append((fallback_url, None))
    current = 0
    failures = 0
    try:
        while True:
            address, bearer = candidates[current]
            resume = temporary.stat().st_size if temporary.exists() else 0
            try:
                request = urllib.request.Request(address)
                # mirrors (hf-mirror in particular) refuse Python-urllib's default agent with 403
                request.add_header("User-Agent", "namioto")
                if bearer:
                    request.add_header("Authorization", f"Bearer {bearer}")
                if resume > 0:
                    request.add_header("Range", f"bytes={resume}-")
                with open_url(request, timeout=30) as response:
                    status = getattr(response, "status", 206 if resume else 200)
                    rest = int(response.headers.get("Content-Length") or 0)
                    if resume and status == 206:
                        done = resume
                        total = done + (rest or max(0, (expected_size or 0) - resume))
                    else:
                        done = 0
                        total = rest or expected_size or 0
                    with temporary.open("ab" if done else "wb") as out:
                        while True:
                            block = response.read(1 << 20)
                            if not block:
                                break
                            out.write(block)
                            done += len(block)
                            if progress is not None and total:
                                progress(done, total)
                written = temporary.stat().st_size
                if (total and written != total) or (expected_size is not None and written != expected_size):
                    raise OSError(f"incomplete response: {written} of {expected_size or total} bytes")
                break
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
        return target
    finally:
        temporary.unlink(missing_ok=True)


def _retry_delay(error: Exception, attempt: int) -> float:
    headers = getattr(error, "headers", None)
    value = headers.get("Retry-After") if headers else None
    try:
        if value is not None:
            return min(max(float(value), 1.0), 60.0)
    except ValueError:
        pass
    return min(2.0**attempt, 30.0)
