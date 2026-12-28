# SPDX-License-Identifier: AGPL-3.0-only
"""A one-shot background job, and the only thread the interface starts itself.

The work runs off the GUI thread with automatic cyclic garbage collection paused. A cyclic GC
pass on a worker thread is free to destroy a Qt object whose last reference was dropped on the GUI
thread (timers, graphics items, child QObjects) — freeing it on the worker thread while Qt's GUI
event loop is still walking those timer or scene lists is a segmentation fault, not an exception.

`gc.freeze()` did not prevent that: it only froze objects that already existed at `run()` start, so
Qt objects the GUI created *while* a job was running stayed collectable on the worker thread, and
with concurrent jobs one job's `gc.unfreeze()` thawed the heap under the others. Instead a
reference-counted guard disables automatic GC for the duration of all running jobs and re-enables
it *together with a `gc.collect()` on the GUI thread* once the last job finishes. Refcounting still
frees ordinary non-cyclic arrays and containers immediately inside workers.
"""

from __future__ import annotations

import gc
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import QApplication

_gc_lock = threading.Lock()
_gc_jobs = 0
_gc_bridge: _GcBridge | None = None


class _GcBridge(QObject):
    """Lives on the GUI thread; a queued signal brings GC restoration back to that thread."""

    restore = Signal()


def _restore_gc_now() -> None:
    with _gc_lock:
        if _gc_jobs > 0:
            # another job started before the queued callback ran; leave GC paused for it
            return
    if not gc.isenabled():
        gc.enable()
    gc.collect()


def _pause_gc_for_job() -> None:
    global _gc_jobs
    with _gc_lock:
        _gc_jobs += 1
        if gc.isenabled():
            gc.disable()


def _resume_gc_after_job() -> None:
    global _gc_jobs, _gc_bridge
    with _gc_lock:
        _gc_jobs = max(0, _gc_jobs - 1)
        if _gc_jobs > 0:
            return

    app = QApplication.instance()
    if app is None or QThread.currentThread() is app.thread():
        _restore_gc_now()
        return

    with _gc_lock:
        bridge = _gc_bridge
        if bridge is None:
            bridge = _GcBridge()
            bridge.restore.connect(_restore_gc_now, Qt.ConnectionType.QueuedConnection)
            bridge.moveToThread(app.thread())
            _gc_bridge = bridge
    bridge.restore.emit()


class BackgroundThread(QThread):
    """The shape every background job shares: a `job()` off the GUI thread, and one `failed` signal
    for whatever it throws - a broken file must not take the editor down."""

    failed = Signal(str)

    def run(self) -> None:
        _pause_gc_for_job()
        try:
            self.job()
        except Exception as error:  # noqa: BLE001 - the worker reports whatever the job raised
            self.failed.emit(f"{type(error).__name__}: {error}")
        finally:
            _resume_gc_after_job()

    def job(self) -> None:
        raise NotImplementedError


class LoadingThread(BackgroundThread):
    """A `BackgroundThread` that reads one file, which is every loader."""

    def __init__(self, path: str | Path, parent=None):
        super().__init__(parent)
        self.path = Path(path)

    def job(self) -> None:
        self.load()

    def load(self) -> None:
        raise NotImplementedError
