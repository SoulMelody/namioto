# SPDX-License-Identifier: AGPL-3.0-only
"""A small background runner for a standalone source-separation child process.

The Audio Sources panel runs separation on its own (not as a stage of the transcription dialog), so
it needs its own process + queue poller. The child is `namioto.analysis.separation.separate`, the
same worker `TranscriptionDialog` uses, and reports on a queue with `log`, `progress`, `done` and
`error` messages. A `launcher` callable can be injected in tests to avoid spawning a real process.
"""

from __future__ import annotations

import multiprocessing
import queue
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

from namioto.analysis import separation

POLL_MS = 100


def spawn_separation(audio: str, parameters: dict):
    context = multiprocessing.get_context("spawn")
    channel = context.Queue()
    process = context.Process(
        target=separation.separate,
        args=(audio, parameters, channel),
        daemon=True,
    )
    process.start()
    return process, channel


class SeparationRunner(QObject):
    log = Signal(str)
    progress = Signal(str, int, int)
    finished = Signal(object)  # dict[str, str]: stem name -> wav path
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, parent=None, launcher: Callable = spawn_separation):
        super().__init__(parent)
        self._launcher = launcher
        self._process = None
        self._queue = None
        self._settled = True
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)

    @property
    def running(self) -> bool:
        return not self._settled

    def start(self, audio: str, parameters: dict) -> None:
        self.cancel()
        self._settled = False
        try:
            self._process, self._queue = self._launcher(audio, parameters)
        except Exception as error:
            self._settled = True
            self.failed.emit(f"{type(error).__name__}: {error}")
            return
        self._timer.start()

    def cancel(self) -> None:
        self._timer.stop()
        process, self._process = self._process, None
        self._queue = None
        was_running = not self._settled
        self._settled = True
        if process is not None and process.is_alive():
            process.terminate()
            process.join(2000)
        if was_running:
            self.stopped.emit()

    def _poll(self) -> None:
        if self._queue is not None:
            while True:
                try:
                    message = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._handle(message)
                if self._settled:
                    return
        process = self._process
        if process is None or self._settled:
            return
        if not process.is_alive():
            self._drain_after_exit()
            if not self._settled:
                self._finish_failure(f"Separation stopped unexpectedly (exit code {process.exitcode})")

    def _drain_after_exit(self) -> None:
        if self._queue is None:
            return
        while True:
            try:
                message = self._queue.get_nowait()
            except queue.Empty:
                return
            self._handle(message)
            if self._settled:
                return

    def _handle(self, message) -> None:
        if self._settled or not message:
            return
        kind = message[0]
        if kind == "log":
            self.log.emit(str(message[1]))
        elif kind == "progress" and len(message) >= 4:
            self.progress.emit(str(message[1]), int(message[2]), int(message[3]))
        elif kind == "done":
            stems = {str(name): str(path) for name, path in dict(message[1]).items()}
            self._settled = True
            self._cleanup()
            self.finished.emit(stems)
        elif kind == "error":
            text = str(message[1]).strip().splitlines()[-1]
            self._finish_failure(text)

    def _finish_failure(self, message: str) -> None:
        self._settled = True
        self._cleanup()
        self.failed.emit(message)

    def _cleanup(self) -> None:
        self._timer.stop()
        self._process = None
        self._queue = None
