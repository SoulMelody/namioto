# SPDX-License-Identifier: AGPL-3.0-only
"""The Audio Sources panel: audition any stem (or a soloed mix of stems) with M/S, a level and L/R/Mid/Side.

The panel only holds widget state and emits intent signals; `MainWindow` owns the audio decoders,
spectrum workers, stems on disk and transcription runs. The row list is dynamic: two stems from a
vocal separator, four from a four-stem separator, or whatever an external stems folder supplied all
render as one row each. `Original` is always row zero with key `ORIGINAL_SOURCE`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from namioto.analysis import separation
from namioto.i18n import tr

ORIGINAL_SOURCE = "original"
CHANNEL_MODE_ITEMS = (
    ("Mono", "mono"),
    ("L (Left)", "left"),
    ("R (Right)", "right"),
    ("Mid (L+R)", "sum"),
    ("Side (L−R)", "side"),
)
ENGINE_CHOICES = (("GAME", "game"), ("MuScriptor", "muscriptor"))


@dataclass
class SourceRow:
    key: str
    widget: QWidget
    radio: QRadioButton
    mute: QToolButton
    solo: QToolButton
    volume: QSlider
    engine: QComboBox


def default_engine_for(key: str) -> str:
    return "game" if key in (ORIGINAL_SOURCE, "vocals") else "muscriptor"


_STEM_LABEL_KEYS = {
    "vocals": "Vocals",
    "drums": "Drums",
    "bass": "Bass",
    "guitar": "Guitar",
    "piano": "Piano",
    "other": "Other",
    "instrumental": "Instrumental",
}


def _option_category(label: str) -> str:
    return label.split(" · ", 1)[0] if " · " in label else ""


def stem_display_name(key: str) -> str:
    """Translated label for Original and the canonical stem names; file stems stay readable."""
    if key == ORIGINAL_SOURCE:
        return tr("Original")
    source = _STEM_LABEL_KEYS.get(key.lower())
    return tr(source) if source else key.replace("_", " ")


class AudioSourcesPanel(QWidget):
    run_separation_requested = Signal()
    import_requested = Signal()
    export_requested = Signal()
    source_changed = Signal(str)
    monitor_changed = Signal()
    channel_mode_changed = Signal(str)
    follow_spectrum_toggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("audioSourcesPanel")
        self._rows: dict[str, SourceRow] = {}
        self._row_order: list[str] = []
        self._stems: dict[str, Path] = {}
        self._updating = False
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        box = QGroupBox(tr("Audio Sources"), self)
        self._rows_widget = QWidget(box)
        self._rows_layout = QVBoxLayout(self._rows_widget)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(4)
        box_layout = QVBoxLayout(box)
        box_layout.addWidget(self._rows_widget)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.addWidget(box)

        self._model_options: tuple[tuple[str, str], ...] = ()
        self._filling_models = False
        self.model_combo = QComboBox()
        outer.addWidget(self.model_combo)

        controls = QHBoxLayout()
        self.category_combo = QComboBox()
        self.device_combo = QComboBox()
        device = separation.DEVICE_FIELD
        for label, value in zip(device.labels, device.choices, strict=True):
            self.device_combo.addItem(tr(label), value)
        self.device_combo.setToolTip(tr(device.tooltip))
        controls.addWidget(self.category_combo, 1)
        controls.addWidget(self.device_combo)
        outer.addLayout(controls)

        buttons = QHBoxLayout()
        self.separate_button = QPushButton(tr("Separate"))
        self.import_button = QPushButton(tr("Import stems…"))
        self.export_button = QPushButton(tr("Export"))
        buttons.addWidget(self.separate_button)
        buttons.addWidget(self.import_button)
        buttons.addWidget(self.export_button)
        outer.addLayout(buttons)

        audition = QHBoxLayout()
        audition.addWidget(QLabel(tr("Listen:")))
        self.mode_combo = QComboBox()
        for label, mode in CHANNEL_MODE_ITEMS:
            self.mode_combo.addItem(tr(label), mode)
        self.mode_combo.setToolTip(tr("Audition channel mode (L/R/Mid/Side); spectrum follows the selected source"))
        audition.addWidget(self.mode_combo)
        outer.addLayout(audition)

        self.follow_check = QCheckBox(tr("Follow selected source in spectrum"))
        self.follow_check.setChecked(True)
        self.only_source_check = QCheckBox(tr("Transcribe only current source"))
        self.only_source_check.setChecked(True)
        self.range_check = QCheckBox(tr("Transcribe selection only"))
        self.range_check.setToolTip(tr("Use the ruler selection, selected notes or A–B range."))
        outer.addWidget(self.follow_check)
        outer.addWidget(self.only_source_check)
        outer.addWidget(self.range_check)

        self.transcribe_button = QPushButton(tr("Transcribe source"))
        outer.addWidget(self.transcribe_button)
        outer.addStretch(1)

        self.category_combo.currentIndexChanged.connect(self._on_category_changed)
        self.set_model_options(separation.model_options())
        self.separate_button.clicked.connect(self.run_separation_requested)
        self.import_button.clicked.connect(self.import_requested)
        self.export_button.clicked.connect(self.export_requested)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.follow_check.toggled.connect(self.follow_spectrum_toggled)

        self.set_sources({}, selected=ORIGINAL_SOURCE)

    # --- model properties --------------------------------------------------

    @property
    def stems(self) -> dict[str, Path]:
        return dict(self._stems)

    @property
    def selected_source(self) -> str:
        for key in self._row_order:
            if self._rows[key].radio.isChecked():
                return key
        return ORIGINAL_SOURCE

    @property
    def channel_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def model(self) -> str:
        data = self.model_combo.currentData()
        if data:
            return str(data)
        return str(self.model_combo.currentText() or separation.MODELS[0])

    def model_options(self) -> tuple[tuple[str, str], ...]:
        """The `(model_name, label)` pairs the panel was given from pymss's catalog."""
        return self._model_options

    def device(self) -> str:
        return str(self.device_combo.currentData() or "auto")

    def stem_path(self, key: str | None = None, original: str = "") -> Path | None:
        wanted = self.selected_source if key is None else key
        if wanted == ORIGINAL_SOURCE:
            return Path(original) if original else None
        return self._stems.get(wanted)

    def engine_for(self, key: str) -> str:
        row = self._rows.get(key)
        return str(row.engine.currentData()) if row is not None else default_engine_for(key)

    # --- building / updating rows ------------------------------------------

    def set_sources(
        self,
        stems: dict[str, Path],
        selected: str | None = None,
        engines: dict[str, str] | None = None,
        notify: bool = True,
    ) -> None:
        """Rebuild rows for `stems` (plus Original), preserving mute/solo/level/engine per key."""
        previous_selected = self.selected_source if self._row_order else ORIGINAL_SOURCE
        previous_rows = self._rows
        self._updating = True
        try:
            self._group.setExclusive(False)
            for row in previous_rows.values():
                self._group.removeButton(row.radio)
                self._rows_layout.removeWidget(row.widget)
                row.widget.deleteLater()
            self._rows.clear()
            self._row_order.clear()

            self._stems = dict(stems)
            keys = [ORIGINAL_SOURCE, *separation.display_stems(stems)]
            for key in keys:
                self._add_row(key, stem_display_name(key), previous_rows.get(key), (engines or {}).get(key))
            self._group.setExclusive(True)

            wanted = selected if selected is not None else previous_selected
            chosen = wanted if wanted in self._rows else ORIGINAL_SOURCE
            self._rows[chosen].radio.setChecked(True)
        finally:
            self._updating = False
        if notify:
            self.source_changed.emit(self.selected_source)

    def _add_row(self, key: str, label: str, old: SourceRow | None, preset_engine: str | None) -> None:
        widget = QWidget()
        line = QHBoxLayout(widget)
        line.setContentsMargins(0, 0, 0, 0)
        radio = QRadioButton(label)
        mute = QToolButton()
        mute.setText("M")
        mute.setCheckable(True)
        solo = QToolButton()
        solo.setText("S")
        solo.setCheckable(True)
        volume = QSlider(Qt.Orientation.Horizontal)
        volume.setRange(0, 150)
        volume.setValue(100)
        volume.setMaximumWidth(90)
        engine = QComboBox()
        for engine_label, value in ENGINE_CHOICES:
            engine.addItem(engine_label, value)
        if key == ORIGINAL_SOURCE:
            engine.hide()  # Original uses the Transcribe dialog's own engine choice

        engine_value = preset_engine or default_engine_for(key)
        values = [v for _label, v in ENGINE_CHOICES]
        engine.setCurrentIndex(values.index(engine_value) if engine_value in values else 0)

        if old is not None:
            mute.setChecked(old.mute.isChecked())
            solo.setChecked(old.solo.isChecked())
            volume.setValue(old.volume.value())
            if key != ORIGINAL_SOURCE and preset_engine is None:
                engine.setCurrentIndex(old.engine.currentIndex())

        line.addWidget(radio, 1)
        line.addWidget(mute)
        line.addWidget(solo)
        line.addWidget(volume)
        line.addWidget(engine)
        self._rows_layout.addWidget(widget)
        self._group.addButton(radio)
        radio.toggled.connect(lambda checked, k=key: self._on_radio(k, checked))
        for signal in (mute.toggled, solo.toggled):
            signal.connect(self._on_mix_changed)
        volume.valueChanged.connect(self._on_mix_changed)
        engine.currentIndexChanged.connect(self._on_mix_changed)

        self._rows[key] = SourceRow(key, widget, radio, mute, solo, volume, engine)
        self._row_order.append(key)

    def select_source(self, key: str) -> None:
        if key in self._rows and not self._rows[key].radio.isChecked():
            self._rows[key].radio.setChecked(True)

    # --- monitor / solo-mix computation ------------------------------------

    def monitor_keys(self) -> list[str]:
        """Keys whose audio plays now: any soloed rows (solo wins), else the selected source."""
        soloed = [key for key in self._row_order if self._rows[key].solo.isChecked()]
        if soloed:
            return soloed
        chosen = self.selected_source
        if self._rows[chosen].mute.isChecked():
            return []
        return [chosen]

    def monitor_gains(self, keys: list[str]) -> list[float]:
        gains = []
        for key in keys:
            row = self._rows.get(key)
            gains.append((row.volume.value() / 100.0) if row is not None else 1.0)
        return gains

    def set_separating(self, running: bool) -> None:
        self.separate_button.setEnabled(not running)
        self.separate_button.setText(tr("Separating …") if running else tr("Separate"))

    def set_model_options(self, options, default_model: str | None = None) -> None:
        """Populate category and model dropdowns from `pymss.list_models` options."""
        self._model_options = tuple(options)
        previous = default_model or self.model()
        self.category_combo.blockSignals(True)
        self.category_combo.clear()
        self.category_combo.addItem(tr("All models ({count})").format(count=len(self._model_options)), None)
        counts: dict[str, int] = {}
        for _name, label in self._model_options:
            cat = _option_category(label)
            if cat:
                counts[cat] = counts.get(cat, 0) + 1
        for cat in sorted(counts):
            self.category_combo.addItem(f"{cat} ({counts[cat]})", cat)
        self.category_combo.blockSignals(False)
        self._fill_model_combo(previous)

    def _fill_model_combo(self, preferred: str) -> None:
        category = self.category_combo.currentData()
        self._filling_models = True
        self.model_combo.clear()
        for name, label in self._model_options:
            if category is None or _option_category(label) == category:
                self.model_combo.addItem(label, name)
        index = self.model_combo.findData(preferred)
        self.model_combo.setCurrentIndex(index if index >= 0 else (0 if self.model_combo.count() else -1))
        self._filling_models = False

    def _on_category_changed(self, _index: int) -> None:
        if not self._filling_models:
            self._fill_model_combo(self.model())

    def set_separation_model(self, model: str) -> None:
        if self.model_combo.findData(model) >= 0:
            self.model_combo.setCurrentIndex(self.model_combo.findData(model))
            return
        cat = separation.model_category_label(model)
        if cat:
            cat_index = self.category_combo.findData(cat)
            if cat_index >= 0:
                self.category_combo.setCurrentIndex(cat_index)
        self._fill_model_combo(model)

    # --- signal handlers ---------------------------------------------------

    def _on_radio(self, key: str, checked: bool) -> None:
        if checked and not self._updating:
            self.source_changed.emit(key)

    def _on_mix_changed(self, *_args) -> None:
        if not self._updating:
            self.monitor_changed.emit()

    def _on_mode_changed(self, _index: int) -> None:
        if not self._updating:
            self.channel_mode_changed.emit(self.channel_mode)
