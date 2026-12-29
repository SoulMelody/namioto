# SPDX-License-Identifier: AGPL-3.0-only
"""The transcription window: the engines' parameters, the run's progress and log, and what it found.

The run lives in a process of its own (`namioto.analysis.transcription.transcribe`), so a model crash cannot
take the editor down; this window only spawns it, drains its queue and offers the result. A separation run
(`namioto.analysis.separation.separate`) is a stage of the same window rather than a window of its own: it
writes the stems a transcription reads, and only its `("done", stems)` matters here.

The run is two stages at most, kept as two fields: `_stage` says which one the child is running and
`_input` is the audio that stage actually reads. A separation stage resolves `_input` to the stem the
engine wants and hands over to the transcription stage, which may still offer a cached run of that stem.
"""

from __future__ import annotations

import multiprocessing
import pathlib
import queue
import shutil
from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from namioto.analysis import devices, separation, transcription
from namioto.i18n import tr
from namioto.params import Field
from namioto.tempo_map import TempoMap
from namioto.ui.form import add_row, advanced_section, field_editor

POLL_MS = 100
LOG_HEIGHT = 140
# the rows the form folds away: the ones only worth reaching for when the small model misses
ADVANCED = ("batch_size", "seg_threshold", "seg_radius", "est_threshold", "d3pm_t0", "d3pm_steps", "silence_slice")
# which stage a child is running; a run is at most these two, in this order
SEPARATION = "separation"
TRANSCRIPTION = "transcription"
# the stage name a separation child puts on its progress messages
SEPARATING = "separating"


def start_job(audio: str, parameters: dict, time_range=None):
    """Spawn the GAME child and the queue it reports on; the one seam the tests replace."""
    context = multiprocessing.get_context("spawn")
    channel = context.Queue()
    process = context.Process(
        target=transcription.transcribe,
        args=(audio, parameters, channel, time_range),
        daemon=True,
    )
    process.start()
    return process, channel


def start_separation(audio: str, parameters: dict, time_range=None):
    """Spawn the separation child and the queue it reports on; the second seam the tests replace."""
    context = multiprocessing.get_context("spawn")
    channel = context.Queue()
    process = context.Process(
        target=separation.separate,
        args=(audio, parameters, channel, time_range),
        daemon=True,
    )
    process.start()
    return process, channel


class TranscriptionDialog(QDialog):
    """Options, progress and results for a whole recording or a selected time span."""

    def __init__(
        self,
        audio: str,
        tempo: float,
        parent=None,
        channel_has_notes: bool = False,
        offset: float = 0.0,
        *,
        engine: str | None = None,
        separate_first: bool | None = None,
        time_range: tuple[float, float] | None = None,
        tempo_map: TempoMap | None = None,
        target_channel: int = 0,
        target_locked: bool = False,
        overlaps: Callable[[float, float], bool] | None = None,
        allow_new_parts: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle(tr("Transcribe Selection…") if time_range is not None else tr("Transcribe"))
        self.audio = str(audio)
        self.tempo = float(tempo)
        self.offset = float(offset)
        self._time_range = transcription.normalise_time_range(time_range)
        self._tempo_map = tempo_map or TempoMap.single(self.tempo)
        self._target_channel = target_channel
        self._target_locked = target_locked
        self._overlaps = overlaps
        self._allow_new_parts = allow_new_parts
        self.channel_has_notes = bool(channel_has_notes)
        self._parameters = transcription.load_parameters()
        self._separation_parameters = separation.load_parameters()
        self._fields: list[tuple[Field, Callable[[], object], Callable[[object], None]]] = []
        self._separation_fields: list[tuple[Field, Callable[[], object], Callable[[object], None]]] = []
        self._process = None
        self._queue = None
        self._notes: list[tuple[float, float, float]] = []
        self._parts: list[tuple] = []
        self._settled = True
        self._downloading = False
        # the run's own two fields: which stage the child is in, and the audio that stage reads
        self._stage = TRANSCRIPTION
        self._input = pathlib.Path(self.audio)
        self._stems: dict[str, pathlib.Path] | None = None
        self._clipped_stem = False
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)

        self.form = self._build_form()
        if engine is not None:
            for field, _read, write in self._fields:
                if field.name == "engine":
                    write(engine)
        if separate_first is not None:
            for field, _read, write in self._separation_fields:
                if field.name == "enabled":
                    write(bool(separate_first))
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress_label = QLabel(tr("Ready"))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(LOG_HEIGHT)
        self.log.hide()
        self.run_button = QPushButton(tr("Transcribe"))
        self.run_button.clicked.connect(self._start)
        self.close_button = QPushButton(tr("Close"))
        self.close_button.clicked.connect(self._close_or_cancel)

        status = QHBoxLayout()
        status.addWidget(self.progress, 1)
        status.addWidget(self.progress_label)
        actions = QHBoxLayout()
        actions.addStretch(1)
        actions.addWidget(self.run_button)
        actions.addWidget(self.close_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.form)
        layout.addWidget(self.log, 1)
        layout.addLayout(status)
        layout.addLayout(actions)
        if self._time_range is not None:
            self.engine_box.currentIndexChanged.connect(self._update_target)
            self._update_target()
        self._fit()

    def parameters(self) -> dict:
        """What the form holds now, checked the way the store checks it."""
        return transcription.coerce_parameters({field.name: read() for field, read, _write in self._fields})

    def separation_parameters(self) -> dict:
        """What the Source section holds now, checked the way its own store checks it."""
        return separation.coerce_parameters({field.name: read() for field, read, _write in self._separation_fields})

    def notes(self) -> list[tuple[float, float, float]]:
        return list(self._notes)

    def parts(self) -> list[tuple]:
        """The instrument parts, snapped on the same grid as `notes`; empty for a single-voice run."""
        if self._time_range is not None:
            parts = []
            for name, program, notes in self._parts:
                found = self._local_notes(notes)
                if found:
                    parts.append((name, program, found))
            return parts
        cells = self._parameters["quantize"]
        if not cells:
            return list(self._parts)
        from namioto.analysis.notes import Part, quantized_parts

        phase = self.offset if self._parameters["estimate_phase"] else 0.0
        snapped, _unit, _phase = quantized_parts(
            [Part(name, program, tuple(notes)) for name, program, notes in self._parts],
            self.tempo,
            cells,
            phase=phase,
        )
        return [(part.name, part.program, list(part.notes)) for part in snapped]

    def time_range(self) -> tuple[float, float] | None:
        """The whole-file seconds this run will analyze and replace."""
        return self._time_range

    def _range_controls(self, span: tuple[float, float]) -> QWidget:
        widget = QWidget()
        rows = QVBoxLayout(widget)
        rows.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.range_start = QDoubleSpinBox()
        self.range_end = QDoubleSpinBox()
        for box, label, seconds in (
            (self.range_start, tr("Start (s)"), span[0]),
            (self.range_end, tr("End (s)"), span[1]),
        ):
            box.setDecimals(3)
            box.setRange(0.0, max(86400.0, span[1]))
            box.setSingleStep(0.1)
            box.setValue(seconds)
            box.setAccessibleName(label)
            row.addWidget(QLabel(label))
            row.addWidget(box, 1)
        rows.addLayout(row)
        self.target_label = QLabel()
        rows.addWidget(self.target_label)
        self.new_parts = QCheckBox(tr("Add each instrument on a new channel"))
        rows.addWidget(self.new_parts)
        self.new_parts.toggled.connect(self._update_target)
        return widget

    def _update_target(self) -> None:
        enabled = self._allow_new_parts and self.engine_box.currentData() == "muscriptor"
        self.new_parts.setVisible(enabled)
        if not enabled:
            self.new_parts.setChecked(False)
        if self.new_parts.isChecked():
            label = tr("Existing channels will stay unchanged.")
        elif self._target_locked:
            label = tr("Channel {channel} is locked", channel=self._target_channel)
        else:
            label = tr("Replace notes in this range on channel {channel}", channel=self._target_channel)
        self.target_label.setText(label)
        self._fit()

    def _read_range(self) -> tuple[float, float]:
        # Retain sub-millisecond accuracy for untouched ruler and note endpoints.
        assert self._time_range is not None
        left, right = self._time_range
        start, end = self.range_start.value(), self.range_end.value()
        if abs(start - left) <= 0.0005:
            start = left
        if abs(end - right) <= 0.0005:
            end = right
        return start, end

    def _local_notes(self, notes) -> list[tuple[float, float, float]]:
        """Snap absolute beats using the project's tempo changes and clip again at both edges."""
        span = self._time_range
        clipped = transcription.clip_notes(notes, span)
        cells = self._parameters["quantize"]
        if not cells:
            return clipped
        tempo = self._tempo_map
        origin = tempo.beats_at(self.offset)

        def snapped(seconds: float) -> float:
            cell = round((tempo.beats_at(seconds) - origin) * cells)
            return tempo.seconds_at(origin + cell / cells)

        return transcription.clip_notes(((snapped(a), snapped(b), p) for a, b, p in clipped), span)

    def _build_form(self) -> QWidget:
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        if self._time_range is not None:
            layout.addWidget(self._range_controls(self._time_range))
        for advanced in (False, True):
            items = [item for item in transcription.PARAMETERS if (item.name in ADVANCED) is advanced]
            if not items:
                continue
            form = QFormLayout()
            form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            for item in items:
                editor, read, write = field_editor(self._parameters[item.name], item)
                add_row(form, editor, item)
                if self._time_range is not None:
                    if item.name == "engine" and isinstance(editor, QComboBox):
                        self.engine_box = editor
                    if item.name == "estimate_phase":
                        editor.setEnabled(False)
                        editor.setToolTip(tr("Selection quantization uses the current project grid."))
                self._fields.append((item, read, write))
            if advanced:
                heading = advanced_section(form)
                layout.addWidget(heading)
                heading.toggled.connect(lambda _open: QTimer.singleShot(0, self._fit))
            layout.addLayout(form)
            if not advanced:
                # the separation switch follows the engine rows: what it does is about the source
                # those rows name, and it is folded away because most runs transcribe the mix
                layout.addWidget(self._build_source())
        return widget

    def _build_source(self) -> QWidget:
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for item in separation.PARAMETERS:
            value = self._separation_parameters[item.name]
            row_item = item
            if item.name == "model":
                options = separation.model_options()
                names = [name for name, _label in options]
                labels = [label for _name, label in options]
                if value and value not in names:
                    names.insert(0, value)
                    labels.insert(0, value)
                row_item = replace(item, choices=tuple(names), labels=tuple(labels))
            editor, read, write = field_editor(value, row_item)
            add_row(form, editor, row_item)
            self._separation_fields.append((row_item, read, write))
        heading = advanced_section(form, tr("Source"))
        layout.addWidget(heading)
        layout.addLayout(form)
        heading.toggled.connect(lambda _open: QTimer.singleShot(0, self._fit))
        return widget

    def _fit(self) -> None:
        """Pin the window to its content: Hyprland resizes a native toplevel only while it is rigid,
        `min == max`, and ignores the request otherwise. https://github.com/hyprwm/Hyprland/issues/3167

        Showing or hiding rows leaves the layout's cached size hint behind, so drop it first; the
        deferred callers let the layout update land before the size is read.
        """
        self.form.updateGeometry()
        self.layout().invalidate()
        self.setFixedSize(self.sizeHint())

    def _confirm_target(self) -> bool:
        if self._time_range is None:
            if not self.channel_has_notes:
                return True
            text = tr("Channel 0 already has notes. Replace them with the transcription?")
        else:
            if self.new_parts.isChecked():
                return True
            if self._target_locked:
                self._fail(tr("Channel {channel} is locked", channel=self._target_channel))
                return False
            start, end = self._time_range
            occupied = self._overlaps(start, end) if self._overlaps else self.channel_has_notes
            if not occupied:
                return True
            text = tr(
                "Replace notes on channel {channel} between {start:.3f} and {end:.3f} seconds?",
                channel=self._target_channel,
                start=start,
                end=end,
            )
        return QMessageBox.question(self, tr("Transcribe"), text) == QMessageBox.StandardButton.Yes

    def _close_or_cancel(self) -> None:
        """The one button closes the window when idle and stops a running model when it is not."""
        if self._process is None:
            self.reject()
        else:
            self._cancel()

    def _cancel(self) -> None:
        self._stop()
        self._settled = True
        self._notes = []
        self._log_line(tr("Cancelled"))
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress_label.setText(tr("Ready"))
        self._set_running(False)

    def _start(self) -> None:
        self.log.clear()
        if self._time_range is not None:
            start, end = self._read_range()
            if end <= start:
                self._fail(tr("Choose a valid time range."))
                return
            duration = transcription.audio_duration(self.audio)
            if duration is not None and end > duration + 1e-7:
                self._fail(tr("The recording ends at {end:.3f} seconds. Shorten the selection.", end=duration))
                return
            self._time_range = (start, end)
        if not self._confirm_target():
            return
        self._notes = []
        self._parts = []
        self._parameters = self.parameters()
        transcription.save_parameters(self._parameters)
        self._separation_parameters = self.separation_parameters()
        separation.save_parameters(self._separation_parameters)
        # the input this run transcribes: the mix, or the stem a previous separation already wrote
        self._stems = None
        self._clipped_stem = False
        self._input = pathlib.Path(self.audio)
        if self._separation_parameters["enabled"]:
            # the override a shell sets wins here too, so the stems looked for are the ones written
            model = separation.model_name(self._separation_parameters["model"])
            stems = separation.find_stems(self.audio, model)
            if stems is None and self._time_range is not None:
                self._clipped_stem = True
                stems = separation.find_stems(self.audio, model, self._time_range)
            if stems is not None:
                try:
                    self._input = transcription.input_for(self._parameters["engine"], stems)
                except ValueError as error:  # a cached set this engine cannot read is worth no re-run
                    self._fail(str(error))
                    return
                self._stems = stems
                self._log_line(tr("stems reused: {names}", names=", ".join(sorted(stems))))
        # only look up a cached run once the input is final: with separation still to run, the
        # mix at self._input is not what this run will transcribe
        if not self._separation_parameters["enabled"] or self._stems is not None:
            cached = transcription.find_run(self._input, self._parameters, self._time_range)
            if cached is not None and self._use_cache(len(cached)):
                self._parts = transcription.find_parts(self._input, self._parameters, self._time_range)
                self._log_line(tr("saved run reused: {count} notes", count=len(cached)))
                self._settle(cached, save=False)
                return
        # two branches, not a chain: either the separation stage comes first or the mix is transcribed
        if self._separation_parameters["enabled"] and self._stems is None:
            self._launch_separation()
        else:
            self._launch()

    def _use_cache(self, count: int) -> bool:
        """Ask before a repeat run is skipped; the notes are never listed anywhere, only offered back."""
        answer = QMessageBox.question(
            self,
            tr("Transcribe"),
            tr(
                "A run with these exact parameters already found {count} notes.\n"
                "Use it instead of running the model again?",
                count=count,
            ),
        )
        return answer == QMessageBox.StandardButton.Yes

    def _launch_separation(self) -> None:
        """Stage one: split the mix, so the transcription stage can read the stem it hears."""
        self._stage = SEPARATION
        self._input = pathlib.Path(self.audio)
        self._notes = []
        self._settled = False
        self._downloading = False
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress_label.setText(tr("Separating …"))
        self._set_running(True)
        self._log_line(tr("Separating {name} …", name=pathlib.Path(self.audio).name))
        try:
            if self._time_range is None:
                self._process, self._queue = start_separation(self.audio, self._separation_parameters)
            else:
                self._process, self._queue = start_separation(self.audio, self._separation_parameters, self._time_range)
        except Exception as error:  # a child that cannot start must not leave the form stuck
            self._fail(f"{type(error).__name__}: {error}")
            return
        self._timer.start()

    def _launch(self) -> None:
        """Stage two, or the only stage: transcribe `_input`, which a separation may have just named."""
        self._stage = TRANSCRIPTION
        problem = devices.validate()
        if problem is not None:
            self._fail(tr(problem))
            return
        self._log_line(tr("Transcribing {name} …", name=self._input.name))
        self._notes = []
        self._settled = False
        self._downloading = False
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress_label.setText(
            tr("Starting GAME …") if self._parameters["engine"] == "game" else tr("Starting MuScriptor …")
        )
        self._set_running(True)
        try:
            if self._time_range is None or self._clipped_stem:
                self._process, self._queue = start_job(str(self._input), self._parameters)
            else:
                self._process, self._queue = start_job(str(self._input), self._parameters, self._time_range)
        except Exception as error:  # a child that cannot start must not leave the form stuck
            self._fail(f"{type(error).__name__}: {error}")
            return
        self._timer.start()

    def _poll(self) -> None:
        process = self._process
        self._drain()
        # a finished stage may have handed over to the next one, which reports on later ticks
        if process is None or self._process is not process:
            return
        if self._settled or process.is_alive():
            return
        self._drain()  # the last messages can land just after the child exits
        self._timer.stop()
        self._process = None
        self._queue = None
        if not self._settled:
            self._crash(process.exitcode)

    def _drain(self) -> None:
        while self._queue is not None:
            try:
                message = self._queue.get_nowait()
            except queue.Empty:
                return
            self._handle(message)

    def _handle(self, message) -> None:
        kind = message[0]
        if kind == "log":
            self._log_line(message[1])
        elif kind == "progress":
            self._show_progress(*message[1:])
        elif kind == "done":
            if self._stage == SEPARATION:
                self._settle_separation(dict(message[1]))
            else:
                self._parts = list(message[2]) if len(message) > 2 else []
                found = list(message[1])
                # A freshly split excerpt starts at zero. Cache its answer in song time like
                # all other runs, so the cache path never adds the selection start twice.
                if self._clipped_stem and self._time_range is not None:
                    start = self._time_range[0]

                    def in_song(notes):
                        return transcription.clip_notes(
                            ((a + start, b + start, p) for a, b, p in notes), self._time_range
                        )

                    found = in_song(found)
                    self._parts = [(name, program, in_song(notes)) for name, program, notes in self._parts]
                self._settle(found, save=True)
        elif kind == "error":
            self._fail(message[1])

    def _settle_separation(self, stems: dict) -> None:
        """The stems are written; hand the one this engine reads to the transcription stage.

        The child has done its whole job, so the timer stops here, but nothing is settled: a
        transcription may still be offered from the cache or started against the stem.
        """
        self._timer.stop()
        self._process = None
        self._queue = None
        self._stems = {name: pathlib.Path(path) for name, path in stems.items()}
        try:
            self._input = transcription.input_for(self._parameters["engine"], self._stems)
        except ValueError as error:  # a model that kept no stem this engine reads
            self._fail(str(error))
            return
        self._log_line(tr("Transcribing the {stem} stem", stem=tr(self._input.stem)))
        cached = transcription.find_run(self._input, self._parameters, self._time_range)
        if cached is not None and self._use_cache(len(cached)):
            self._parts = transcription.find_parts(self._input, self._parameters, self._time_range)
            self._log_line(tr("saved run reused: {count} notes", count=len(cached)))
            self._settle(cached, save=False)
            return
        self._launch()

    def _show_progress(self, stage: str, done: int, total: int) -> None:
        if stage == "download":
            # only a transcription download leaves an archive behind; a separation one is pymss's
            self._downloading = self._stage == TRANSCRIPTION
            if total:
                where = tr(" of {total}", total=total // (1 << 20))
                label = tr("Downloading the model … {done}{where} MB", done=done // (1 << 20), where=where)
            else:
                # the catalog downloader reports nothing, so the bar does not pretend to know
                label = tr("Downloading the model …")
        elif stage == SEPARATING:
            label = tr("Separating … {done}/{total}", done=done, total=total)
        else:
            label = tr("Extracting … {done}/{total}", done=done, total=total)
        self.progress_label.setText(label)
        if total:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        else:
            self.progress.setRange(0, 0)

    def _settle(self, notes, save: bool) -> None:
        self._settled = True
        self._timer.stop()
        self._process = None
        self._queue = None
        self._notes = self._snapped(notes) if self._time_range is None else self._local_notes(notes)
        if self._time_range is not None and self.new_parts.isChecked() and self._notes and not self.parts():
            self._fail(tr("No instrument parts available. Run the model again to create new channels."))
            return
        if save:
            try:
                # raw: the grid is applied here
                transcription.save_run(self._input, self._parameters, notes, self._parts, time_range=self._time_range)
            except OSError as error:
                self._log_line(tr("the result could not be saved: {error}", error=error))
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.progress_label.setText(tr("{count} notes", count=len(self._notes)))
        self._log_line(tr("{count} notes", count=len(self._notes)))
        self._set_running(False)
        if self._notes:
            self.accept()
        elif self._time_range is not None:
            self._log_line(tr("No notes found in the selection. The project is unchanged."))

    def _snapped(self, notes) -> list[tuple[float, float, float]]:
        """GAME's own notes on the grid the editor draws: the run's quantize choice, the tempo and the
        grid offset go on here, not in the model run, so changing any of them re-snaps a stored run
        instead of asking for another one."""
        raw = [(float(onset), float(offset), float(pitch)) for onset, offset, pitch in notes]
        cells = self._parameters["quantize"]
        if not cells:
            return raw
        from namioto.analysis import game

        if self._parameters["estimate_phase"]:
            unit = (60.0 / self.tempo) / cells
            phase = game.estimate_grid_phase([note[0] for note in raw], unit)
            self.offset = round(phase * 1000.0) / 1000.0
        snapped, unit, phase = game.quantized(raw, self.tempo, cells, phase=self.offset, offset=self.offset)
        self._log_line(f"grid {unit * 1000:.1f} ms, phase {phase * 1000:.1f} ms, offset {self.offset * 1000:.1f} ms")
        return [(float(onset), float(offset), float(pitch)) for onset, offset, pitch in snapped]

    def _fail(self, message: str) -> None:
        self._settled = True
        self._timer.stop()
        self._process = None
        self._queue = None
        for line in str(message).strip().splitlines()[-8:]:
            self._log_line(line)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress_label.setText(tr("Failed"))
        self._set_running(False)

    def _crash(self, exitcode) -> None:
        if self._stage == SEPARATION:
            self._log_line(tr("Separation stopped unexpectedly (exit code {code})", code=exitcode))
        else:
            self._log_line(tr("GAME stopped unexpectedly (exit code {code})", code=exitcode))
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress_label.setText(tr("Failed"))
        self._set_running(False)

    def _set_running(self, running: bool) -> None:
        self.form.setEnabled(not running)
        self.run_button.setEnabled(not running)
        self.run_button.setText(tr("Transcribing …") if running else tr("Transcribe"))
        self.close_button.setText(tr("Cancel") if running else tr("Close"))

    def _log_line(self, text: str) -> None:
        self.log.show()
        QTimer.singleShot(0, self._fit)
        self.log.appendPlainText(text)

    def _stop(self) -> None:
        self._timer.stop()
        process, self._process = self._process, None
        self._queue = None
        if process is not None and process.is_alive():
            process.terminate()
            process.join(2000)
            self._sweep()

    def _sweep(self) -> None:
        """A killed download leaves its archive in the model directory; it is worth no keeping.

        Only the transcription stage downloads through a temporary archive, so a killed separation
        leaves nothing behind that this has to remove.
        """
        if not self._downloading:
            return
        from namioto.analysis import game

        for stale in game.models_root().glob("tmp*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
            else:
                stale.unlink(missing_ok=True)

    def reject(self) -> None:
        self._stop()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop()
        super().closeEvent(event)
