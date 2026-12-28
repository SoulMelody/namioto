# SPDX-License-Identifier: AGPL-3.0-only
"""Background workers must never leave cyclic GC running (or stuck off) on the wrong thread."""

from __future__ import annotations

import gc
import threading
import time

from PySide6.QtWidgets import QApplication

from namioto.ui.loading import BackgroundThread


class _CoordinatedJob(BackgroundThread):
    def __init__(self, entered: threading.Barrier, release: threading.Event | None):
        super().__init__()
        self._entered = entered
        self._release = release
        self.saw_gc_enabled = False

    def job(self) -> None:
        enabled_at_start = gc.isenabled()
        self._entered.wait(timeout=5.0)
        enabled_after_barrier = gc.isenabled()
        if self._release is not None:
            self._release.wait(timeout=5.0)
        enabled_at_end = gc.isenabled()
        self.saw_gc_enabled = enabled_at_start or enabled_after_barrier or enabled_at_end


class _FailingJob(BackgroundThread):
    def job(self) -> None:
        raise RuntimeError("boom")


def _drain_events_until_gc_restored() -> None:
    app = QApplication.instance()
    deadline = time.monotonic() + 3.0
    while not gc.isenabled() and time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        time.sleep(0.01)
    if app is not None:
        app.processEvents()


def test_concurrent_workers_keep_gc_paused_until_all_finish_and_restore_on_gui(qt_app) -> None:
    gc.enable()
    barrier = threading.Barrier(2)
    release = threading.Event()
    first, second = _CoordinatedJob(barrier, release), _CoordinatedJob(barrier, None)
    try:
        first.start()
        second.start()
        second.wait(5000)
        # one worker (first) is still blocked on `release` after second finished: GC stays paused
        for _ in range(10):
            qt_app.processEvents()
        assert not gc.isenabled()
        release.set()
        first.wait(5000)
        _drain_events_until_gc_restored()
        assert first.saw_gc_enabled is False
        assert second.saw_gc_enabled is False
        assert gc.isenabled()
    finally:
        release.set()
        first.wait(5000)
        second.wait(5000)
        _drain_events_until_gc_restored()
        gc.enable()


def test_a_crashing_worker_still_restores_gc(qt_app) -> None:
    gc.enable()
    job = _FailingJob()
    failures: list[str] = []
    job.failed.connect(failures.append)
    try:
        job.start()
        job.wait(5000)
        _drain_events_until_gc_restored()
        assert failures and "boom" in failures[0]
        assert gc.isenabled()
    finally:
        job.wait(5000)
        _drain_events_until_gc_restored()
        gc.enable()
