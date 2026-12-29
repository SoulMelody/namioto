# SPDX-License-Identifier: AGPL-3.0-only
"""Audio Sources panel logic: separation, stem audition, L/R/Mid/Side, import/export and stem transcription."""

from __future__ import annotations

import shutil
import threading
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QDialog, QFileDialog

from namioto import i18n
from namioto.analysis import separation, transcription
from namioto.ui.song import SongLoader
from namioto.ui.sources_panel import ORIGINAL_SOURCE, stem_display_name
from namioto.ui.spectrogram import SpectrumLoader
from namioto.ui.transcription_dialog import TranscriptionDialog

if TYPE_CHECKING:
    from namioto.ui.app import MainWindow


class AudioSourcesMixin:
    def _set_sources_panel_visible(self: MainWindow, visible: bool) -> None:
        self.sources_panel.setVisible(bool(visible))
        action = self._actions.get("audio-sources")
        if action is not None:
            blocked = action.blockSignals(True)
            action.setChecked(bool(visible))
            action.blockSignals(blocked)

    def _source_path_for_key(self: MainWindow, key: str) -> Path | None:
        if key == ORIGINAL_SOURCE:
            return Path(self.audio_path) if self.audio_path else None
        return self._stems.get(key)

    def _source_gain_factor(self: MainWindow) -> float:
        return 1.0 if self.sources_panel.monitor_keys() else 0.0

    def _apply_source_gain(self: MainWindow) -> None:
        self.song.gain = (self.mix.audio_volume.value() / 100.0) * self._source_gain_factor()

    def _discover_cached_stems(self: MainWindow) -> None:
        """Offer stems already in the cache for `audio_path` (selected model, external, then others)."""
        self._stems = {}
        self._stem_model = ""
        if self.audio_path:
            candidates = [self.sources_panel.model(), separation.EXTERNAL_MODEL, *separation.MODELS]
            seen: set[str] = set()
            for model in candidates:
                if model in seen:
                    continue
                seen.add(model)
                found = separation.find_stems(self.audio_path, model)
                if found:
                    self._stems = found
                    self._stem_model = model
                    break
        self.sources_panel.set_sources(self._stems, selected=ORIGINAL_SOURCE, notify=False)

    def run_stem_separation(self: MainWindow, model: str | None = None, parameters: dict | None = None) -> bool:
        """Separate `audio_path` in the background and offer every returned stem in the panel."""
        if self.audio_path is None:
            self.statusBar().showMessage(i18n.tr("Open audio before separating stems"))
            return False
        values = separation.default_parameters()
        values.update(parameters or {})
        values["enabled"] = True
        values["model"] = model or self.sources_panel.model()
        values["device"] = self.sources_panel.device()
        self._separation_runner.start(self.audio_path, values)
        self.sources_panel.set_separating(True)
        self.statusBar().showMessage(i18n.tr("Separating stems of {name} …", name=Path(self.audio_path).name))
        return True

    def _on_stems_separated(self: MainWindow, stems: dict) -> None:
        self.sources_panel.set_separating(False)
        self._stems = {name: Path(path) for name, path in dict(stems).items()}
        self._stem_model = self.sources_panel.model()
        selected = self.sources_panel.selected_source
        self.sources_panel.set_sources(self._stems, selected=selected, notify=False)
        self._set_sources_panel_visible(True)
        self._on_source_selected(self.sources_panel.selected_source)
        self.statusBar().showMessage(
            i18n.tr("{count} stems ready: {names}", count=len(self._stems), names=", ".join(sorted(self._stems)))
        )

    def _on_stem_separation_failed(self: MainWindow, message: str) -> None:
        self.sources_panel.set_separating(False)
        self.statusBar().showMessage(i18n.tr("Stem separation failed: {error}", error=message))

    def import_stems_folder(self: MainWindow, folder: str | Path | None = None) -> bool:
        """Load stems from an existing folder into the cache and show them in the panel."""
        if self.audio_path is None:
            self.statusBar().showMessage(i18n.tr("Open audio before importing stems"))
            return False
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, i18n.tr("Import stems folder"), self._start_directory())
        if not folder:
            return False
        try:
            stems = separation.import_external_stems(self.audio_path, folder)
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(i18n.tr("Stems could not be imported: {error}", error=error))
            return False
        self._stems = stems
        self._stem_model = separation.EXTERNAL_MODEL
        self.sources_panel.set_sources(stems, selected=self.sources_panel.selected_source, notify=False)
        self._set_sources_panel_visible(True)
        self._on_source_selected(self.sources_panel.selected_source)
        self.statusBar().showMessage(i18n.tr("Imported {count} stems", count=len(stems)))
        return True

    def export_stems(
        self: MainWindow, dest_dir: str | Path | None = None, stem_keys: list[str] | None = None
    ) -> list[Path]:
        """Copy the selected source stem (or the given `stem_keys`) as independent files."""
        if self.audio_path is None:
            self.statusBar().showMessage(i18n.tr("Open audio before exporting stems"))
            return []
        if dest_dir is None:
            dest_dir = QFileDialog.getExistingDirectory(
                self, i18n.tr("Export stems to folder"), self._start_directory()
            )
        if not dest_dir:
            return []
        keys = list(stem_keys) if stem_keys is not None else [self.sources_panel.selected_source]
        target = Path(dest_dir)
        base = Path(self.audio_path).stem
        written: list[Path] = []
        try:
            target.mkdir(parents=True, exist_ok=True)
            for key in keys:
                src = self._source_path_for_key(key)
                if src is None or not src.is_file():
                    continue
                label = key if key != ORIGINAL_SOURCE else "original"
                suffix = src.suffix.lower() or ".wav"
                out = target / f"{base}_{label}{suffix}"
                shutil.copyfile(src, out)
                written.append(out)
        except OSError as error:
            self.statusBar().showMessage(i18n.tr("Stems could not be exported: {error}", error=error))
            return written
        self.statusBar().showMessage(i18n.tr("Exported {count} stems to {dir}", count=len(written), dir=str(target)))
        return written

    def _on_source_selected(self: MainWindow, key: str) -> None:
        self._refresh_source_playback()
        self._refresh_source_spectrum()

    def _on_source_monitor_changed(self: MainWindow) -> None:
        self._refresh_source_playback()
        self._apply_source_gain()

    def _on_source_mode_changed(self: MainWindow, _mode: str) -> None:
        # L/R/Mid/Side is an audition selector: decoding it must not kick off another spectrum run
        self._refresh_source_playback()

    def _on_follow_spectrum_changed(self: MainWindow, enabled: bool) -> None:
        if enabled:
            self._refresh_source_spectrum()

    def _refresh_source_playback(self: MainWindow) -> None:
        """Decode the selected source (or the soloed stem mix) with the L/R/Mid/Side channel mode."""
        if self.audio_path is None:
            return
        keys = self.sources_panel.monitor_keys()
        self._apply_source_gain()
        mode = self.sources_panel.channel_mode
        token = self._mix_generation = self._mix_generation + 1
        if not keys:
            return  # muted and nothing soloed: no reload needed, gain already zero
        paths = [str(self._source_path_for_key(key)) for key in keys if self._source_path_for_key(key) is not None]
        if not paths:
            return
        gains = self.sources_panel.monitor_gains(keys)
        if len(paths) == 1:
            loader = SongLoader(paths[0], parent=self, mode=mode)
        else:
            loader = SongLoader(paths[0], parent=self, mode=mode, mix_paths=paths, gains=gains)
        loader.loaded.connect(partial(self._on_stem_song_loaded, token))
        loader.failed.connect(partial(self._on_playback_failed, self._audio_generation))
        self._start_loader("song_loader", loader)

    def _on_stem_song_loaded(self: MainWindow, token: int, samples, sample_rate: int) -> None:
        if token != self._mix_generation or self.audio_path is None:
            return
        self._on_song_loaded(self._audio_generation, samples, sample_rate)

    def _refresh_source_spectrum(self: MainWindow) -> None:
        """Queue a spectrum for the selected stem (debounced); cancel any older in-flight compute."""
        if self.audio_path is None or not self.sources_panel.follow_check.isChecked():
            return
        self._cancel_source_spectrum()
        source = self.sources_panel.selected_source
        self.statusBar().showMessage(i18n.tr("Loading spectrum of {source} …", source=stem_display_name(source)))
        self._source_spec_timer.start()

    def _cancel_source_spectrum(self: MainWindow) -> None:
        self._source_spec_timer.stop()
        if self._source_spectrum_cancel is not None:
            self._source_spectrum_cancel.set()
            self._source_spectrum_cancel = None

    def _start_source_spectrum_now(self: MainWindow) -> None:
        if self.audio_path is None or not self.sources_panel.follow_check.isChecked():
            return
        self._cancel_source_spectrum()
        source = self.sources_panel.selected_source
        options = self._analysis_options()
        if source != ORIGINAL_SOURCE and source in self._stems:
            target = str(self._stems[source])
            # a stem preview must feel instant: notedigger computes a stem in ~1 s vs ~30 s for
            # WaveTone's full DFT matrix, and its mono table stays the same while auditioning L/R/Side
            options["channels"] = "mono"
            options["backend"] = "notedigger"
        else:
            target = str(self.audio_path)  # Original uses the project's normal analysis settings
        cancel_event = threading.Event()
        self._source_spectrum_cancel = cancel_event
        token = self._source_generation = self._source_generation + 1
        loader = SpectrumLoader(target, parent=self, cancel_event=cancel_event, **options)
        loader.loaded.connect(partial(self._on_source_spectrum_loaded, token))
        loader.failed.connect(partial(self._on_spectrum_failed, self._audio_generation))
        self._start_loader("source_spectrum_loader", loader)

    def _on_source_spectrum_loaded(self: MainWindow, token: int, spectrum) -> None:
        if token != self._source_generation or self.audio_path is None:
            return
        self.view.set_spectrum(spectrum)
        self.statusBar().showMessage(
            i18n.tr(
                "{source}: {frames} x {bands} spectrum",
                source=stem_display_name(self.sources_panel.selected_source),
                frames=spectrum.frames,
                bands=spectrum.table.shape[1],
            )
        )

    def _transcribe_panel_source(self: MainWindow) -> bool:
        key = self.sources_panel.selected_source
        engine = self.sources_panel.engine_for(key) if key != ORIGINAL_SOURCE else None
        use_range = self.sources_panel.range_check.isChecked()
        return self.transcribe_stem(key, engine=engine, use_selection=use_range)

    def transcribe_stem(
        self: MainWindow,
        stem_key: str,
        engine: str | None = None,
        use_selection: bool = False,
        range_seconds: tuple[float, float] | None = None,
        target_channel: int | None = None,
    ) -> bool:
        """Transcribe one stem with its own engine, adopting into `target_channel` (or active).

        With `use_selection` (or explicit `range_seconds`) only the given time range in seconds is
        replaced on the target channel. Separation inside the dialog is forced off because the
        input is already the stem.
        """
        if self.audio_path is None:
            return False
        source = self._source_path_for_key(stem_key)
        if source is None:
            self.statusBar().showMessage(i18n.tr("Stem {name} is not available", name=stem_key))
            return False
        try:
            span = transcription.normalise_time_range(range_seconds)
        except ValueError:
            self.statusBar().showMessage(i18n.tr("Choose a valid time range."))
            return False
        if span is None and use_selection:
            span = self._selected_time_range()
        if use_selection and span is None:
            self.statusBar().showMessage(i18n.tr("Select a time range, select notes, or set A and B first."))
            return False
        channel = target_channel if target_channel is not None else self.view.active_channel
        if self.view._locked(channel):
            self.statusBar().showMessage(i18n.tr("Channel {channel} is locked", channel=channel))
            return False
        chosen_engine = engine if engine is not None else self.sources_panel.engine_for(stem_key)
        dialog = TranscriptionDialog(
            str(source),
            self.transport.bpm.value(),
            self,
            channel_has_notes=False,
            offset=self.view.offset,
            engine=chosen_engine,
            separate_first=False,
            **(self._range_options(span, channel) if span else {}),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        if span is not None:
            span = dialog.time_range()
        found = dialog.notes()
        label = stem_display_name(stem_key)
        return self._adopt_transcription(found, channel=channel, time_range=span, name=label)
