# SPDX-License-Identifier: AGPL-3.0-only
"""Audio Sources panel, L/R/Mid/Side decode, stem switching, external stems and range re-transcription."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QPushButton, QRadioButton

from namioto.analysis import separation
from namioto.channels import Channel
from namioto.tempo_map import TempoMap
from namioto.ui.separation_runner import SeparationRunner
from namioto.ui.sources_panel import ORIGINAL_SOURCE, AudioSourcesPanel
from namioto.ui.transcription_dialog import TranscriptionDialog

from .helpers import make_spectrum


def test_panel_lists_dynamic_stem_rows_and_engine_defaults(qt_app) -> None:
    panel = AudioSourcesPanel()
    stems = {k: Path(f"/tmp/{k}.wav") for k in ("vocals", "drums", "guitar", "violin")}
    panel.set_sources(stems)
    assert list(panel._rows) == [ORIGINAL_SOURCE, "vocals", "drums", "guitar", "violin"]
    assert panel.engine_for("vocals") == "game"
    assert panel.engine_for("drums") == "muscriptor"
    panel._rows["drums"].engine.setCurrentIndex(0)  # user switches drums to GAME for this run
    assert panel.engine_for("drums") == "game"
    panel.close()


def test_panel_monitor_keys_solo_mute_and_selection(qt_app) -> None:
    panel = AudioSourcesPanel()
    stems = {k: Path(f"/tmp/{k}.wav") for k in ("drums", "bass")}
    panel.set_sources(stems, selected="drums")
    assert panel.monitor_keys() == ["drums"]
    panel.select_source("bass")
    assert panel.selected_source == "bass" and panel.monitor_keys() == ["bass"]
    panel._rows["drums"].solo.setChecked(True)  # soloing drums overrides the selected bass
    assert set(panel.monitor_keys()) == {"drums"}
    panel._rows["bass"].solo.setChecked(True)
    assert set(panel.monitor_keys()) == {"drums", "bass"}
    panel._rows["drums"].solo.setChecked(False)
    panel._rows["bass"].solo.setChecked(False)
    panel._rows["bass"].mute.setChecked(True)
    assert panel.monitor_keys() == []
    panel.close()


def test_load_song_and_mix_songs_channel_modes(monkeypatch) -> None:
    from namioto.ui import song as song_mod

    stereo = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    monkeypatch.setattr(song_mod, "decode_audio", lambda path, sr=None, mono=False: (stereo, song_mod.ENGINE_RATE))
    assert np.allclose(song_mod.load_song("x.wav", "left")[0], [1.0, 2.0])
    assert np.allclose(song_mod.load_song("x.wav", "right")[0], [3.0, 4.0])
    assert np.allclose(song_mod.load_song("x.wav", "side")[0], [-2.0, -2.0])
    mixed, rate = song_mod.mix_songs(["a.wav", "b.wav"], "left", [2.0, 0.5])
    assert rate == song_mod.ENGINE_RATE
    assert np.allclose(mixed, np.array([1.0, 2.0]) * 2.0 + np.array([1.0, 2.0]) * 0.5)


class _Proc:
    def __init__(self):
        self.alive = True
        self.exitcode = 0

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.alive = False

    def join(self, timeout=None):
        pass


def test_separation_runner_reports_done_and_failure(qt_app) -> None:
    events = []
    errors = []

    def launcher(audio, params):
        return _Proc(), queue.Queue()

    runner = SeparationRunner(launcher=launcher)
    runner.finished.connect(events.append)
    runner.failed.connect(errors.append)
    runner.start("song.wav", {"model": "x"})
    runner._queue.put(("log", "working"))
    runner._queue.put(("done", {"Bass": "/tmp/b.wav"}))
    runner._poll()
    assert events == [{"Bass": "/tmp/b.wav"}] and not runner.running

    runner.start("song.wav", {})
    runner._queue.put(("error", "Traceback\nRuntimeError: no model"))
    runner._poll()
    assert errors == ["RuntimeError: no model"] and len(events) == 1


class _RecSignal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)

    def emit(self, *args):
        for slot in list(self.slots):
            slot(*args)


class _Loader:
    created: list = []

    def __init__(self, path, *args, parent=None, **kwargs):
        self.path = path
        self.args = args
        self.kwargs = kwargs
        self.progress = _RecSignal()
        self.loaded = _RecSignal()
        self.failed = _RecSignal()
        self.finished = _RecSignal()
        type(self).created.append(self)

    def start(self):
        pass

    def wait(self):
        pass

    def deleteLater(self):
        pass


@pytest.fixture
def fake_loaders(monkeypatch):
    _Loader.created = []
    monkeypatch.setattr("namioto.ui.app.SongLoader", _Loader)
    monkeypatch.setattr("namioto.ui.app.SpectrumLoader", _Loader)
    monkeypatch.setattr("namioto.ui.sources_ops.SongLoader", _Loader)
    monkeypatch.setattr("namioto.ui.sources_ops.SpectrumLoader", _Loader)
    return _Loader.created


def test_window_separates_and_switches_source_spectrum_and_playback(
    own_window, fake_loaders, tmp_path, monkeypatch
) -> None:
    w = own_window
    original = tmp_path / "mix.wav"
    original.write_bytes(b"mix")
    w.audio_path = str(original)

    seen_params = {}

    def fake_start(audio, params):
        seen_params.update(params)

    monkeypatch.setattr(w._separation_runner, "start", fake_start)
    assert w.run_stem_separation(model=separation.MODELS[2]) is True
    assert seen_params["model"] == separation.MODELS[2] and seen_params["enabled"] is True

    stems = {
        "vocals": tmp_path / "vocals.wav",
        "drums": tmp_path / "drums.wav",
        "guitar": tmp_path / "guitar.wav",
    }
    for path in stems.values():
        path.write_bytes(b"stem")
    w._on_stems_separated({k: str(p) for k, p in stems.items()})
    assert not w.sources_panel.isHidden() and w._actions["audio-sources"].isChecked()
    assert set(w.sources_panel._rows) == {ORIGINAL_SOURCE, "vocals", "drums", "guitar"}

    fake_loaders.clear()
    w.sources_panel.select_source("drums")
    assert "Loading spectrum" in w.statusBar().currentMessage() or "正在计算" in w.statusBar().currentMessage()
    w._start_source_spectrum_now()  # run the debounced loader immediately for the test
    song_loaders = [loader for loader in fake_loaders if loader.kwargs.get("mode")]
    spec_loaders = [loader for loader in fake_loaders if "channels" in loader.kwargs]
    assert song_loaders and Path(song_loaders[-1].path) == stems["drums"]
    assert spec_loaders and Path(spec_loaders[-1].path) == stems["drums"]
    assert spec_loaders[-1].kwargs["backend"] == "notedigger"  # fast stem preview, not a 30 s WaveTone pass

    spectrum = make_spectrum(frames=4)
    spec_loaders[-1].loaded.emit(spectrum)
    assert "drums" in w.statusBar().currentMessage().lower() or "鼓" in w.statusBar().currentMessage()

    before_mode_change = len(spec_loaders)
    w.sources_panel.mode_combo.setCurrentIndex(1)  # L (Left): audition only, no new spectrum run
    song_loaders = [loader for loader in fake_loaders if loader.kwargs.get("mode")]
    assert song_loaders[-1].kwargs["mode"] == "left"
    spec_loaders = [loader for loader in fake_loaders if "channels" in loader.kwargs]
    assert len(spec_loaders) == before_mode_change

    w.sources_panel.select_source(ORIGINAL_SOURCE)
    w._start_source_spectrum_now()
    spec_loaders = [loader for loader in fake_loaders if "channels" in loader.kwargs]
    assert Path(spec_loaders[-1].path) == original
    assert spec_loaders[-1].kwargs["backend"] == w._analysis_options()["backend"]


def test_import_and_export_external_stems_via_window(own_window, fake_loaders, tmp_path) -> None:
    w = own_window
    original = tmp_path / "song.wav"
    original.write_bytes(b"original")
    w.audio_path = str(original)
    ext = tmp_path / "external"
    ext.mkdir()
    (ext / "Vocals.wav").write_bytes(b"V")
    (ext / "Bass.wav").write_bytes(b"B")
    (ext / "Accordion.wav").write_bytes(b"A")

    assert w.import_stems_folder(ext) is True
    assert set(w.sources_panel.stems) == {"vocals", "bass", "accordion"}
    assert set(w._stems) == {"vocals", "bass", "accordion"}

    w.sources_panel.select_source("bass")
    out_dir = tmp_path / "out"
    written = w.export_stems(out_dir)
    assert len(written) == 1 and written[0].read_bytes() == b"B"
    multi = w.export_stems(out_dir, stem_keys=["vocals", "accordion"])
    assert len(multi) == 2


def test_dialog_seeds_engine_and_disables_second_separation(own_window) -> None:
    dialog = TranscriptionDialog("stem.wav", 120.0, parent=own_window, engine="muscriptor", separate_first=False)
    assert dialog.parameters()["engine"] == "muscriptor"
    assert dialog.separation_parameters()["enabled"] is False
    dialog.close()


def test_transcribe_stem_engine_and_range_preserve_manual_notes(own_window, monkeypatch) -> None:
    w = own_window
    w.audio_path = "/tmp/mix.wav"
    guitar_path = Path("/tmp/guitar.wav")
    w._stems = {"guitar": guitar_path}
    w.sources_panel.set_sources({"guitar": guitar_path}, notify=False)
    w.view.set_tempo(TempoMap.single(120.0), keep_notes=False)
    w.view.set_channels((Channel(channel=0), Channel(channel=1)))
    w.view.set_active_channel(0)

    # at 120 BPM one beat = 0.5 s: manual notes outside [2.0, 6.0] s, plus one stale note inside it
    w.view.set_notes(
        [
            (60, 0.0, 1.0, 0, 901, "前", 77, 0, -1),  # 0.0–0.5 s
            (61, 20.0, 2.0, 0, 902, "后", 88, 0, -1),  # 10.0–11.0 s
            (63, 4.0, 4.0, 0, 903, "旧", 50, 0, -1),  # 2.0–4.0 s (inside selection)
            (65, 4.0, 4.0, 1, 904, "其它轨", 66, 0, -1),  # channel 1, untouched
        ]
    )

    captured = {}

    class FakeDialog:
        def __init__(self, audio, tempo, parent=None, **kwargs):
            captured["audio"] = audio
            captured.update(kwargs)

        def exec(self):
            return QDialog.DialogCode.Accepted

        def time_range(self):
            return captured["time_range"]

        def notes(self):
            return [(1.5, 2.5, 62.0), (2.5, 5.5, 64.0), (5.5, 7.0, 67.0)]

    monkeypatch.setattr("namioto.ui.sources_ops.TranscriptionDialog", FakeDialog)
    ok = w.transcribe_stem("guitar", engine="muscriptor", range_seconds=(2.0, 6.0), target_channel=0)
    assert ok is True
    assert captured["engine"] == "muscriptor" and captured["separate_first"] is False
    assert captured["audio"] == str(guitar_path)
    assert captured["time_range"] == (2.0, 6.0)

    items = w.view.notes()
    by_id = {n.id: n for n in items}
    assert 901 in by_id and 902 in by_id and 904 in by_id
    assert 903 not in by_id  # only the overlapping note in the selection was replaced
    assert by_id[901].note.lyric == "前" and by_id[901].note.velocity == 77
    assert by_id[902].note.lyric == "后" and by_id[902].note.velocity == 88

    fresh = sorted((n for n in items if n.id not in (901, 902, 904)), key=lambda n: (n.start, n.pitch))
    times = [
        (round(w.view.to_seconds(n.start), 4), round(w.view.length_to_seconds(n.duration, n.start), 4), n.pitch)
        for n in fresh
    ]
    assert times == [(2.0, 0.5, 62), (2.5, 3.0, 64), (5.5, 0.5, 67)]  # boundary notes clipped to the range
    assert all(n.channel == 0 for n in fresh)

    # use_selection without an A–B loop refuses cleanly without opening a dialog
    w.state.loop = None
    captured.clear()
    assert w.transcribe_stem("guitar", use_selection=True) is False
    assert not captured


def test_stem_panel_strings_are_translated_in_chinese() -> None:
    from namioto import i18n

    previous = i18n.current()
    try:
        i18n.set_language("zh")
        from namioto.ui.sources_panel import stem_display_name

        assert stem_display_name(ORIGINAL_SOURCE) == "原混音"
        assert stem_display_name("drums") == "鼓"
        assert stem_display_name("vocals") == "人声"
        panel = AudioSourcesPanel()
        panel.set_sources({"drums": Path("/tmp/d.wav"), "bass": Path("/tmp/b.wav")}, notify=False)
        labels = [b.text() for b in panel.findChildren(QPushButton)]
        assert "分离分轨" in labels and "导入分轨…" in labels and "转录当前分轨" in labels
        radio_texts = [r.text() for r in panel.findChildren(QRadioButton)]
        assert "原混音" in radio_texts and "鼓" in radio_texts and "贝斯" in radio_texts
        panel.close()
    finally:
        i18n.set_language(previous)


def test_spectrum_loader_stops_early_when_cancelled(monkeypatch) -> None:
    from namioto.ui import spectrogram as spec_ui

    events = threading.Event()
    loaded_results = []

    loader = spec_ui.SpectrumLoader("x.wav", cancel_event=events)
    loader.loaded.connect(loaded_results.append)
    # pre-set cancel: analyse is never even entered
    called = []
    monkeypatch.setattr(spec_ui, "analyse", lambda *a, **k: called.append(1))
    events.set()
    loader.load()
    assert not called and not loaded_results

    # cancel set mid-run from a progress tick unwinds quietly without emitting loaded
    progress_seen = []

    def slow_analyse(_path, **kwargs):
        for i in range(50):
            kwargs["progress"](i, 50)
        return "should not reach"

    monkeypatch.setattr(spec_ui, "analyse", slow_analyse)
    events.clear()
    loader.progress.connect(lambda d, _t: (progress_seen.append(d), events.set() if d >= 5 else None))
    loader.load()
    assert progress_seen == [0, 1, 2, 3, 4, 5]
    assert not loaded_results


def test_panel_model_dropdown_lists_catalog_and_filters_by_category(own_window, monkeypatch) -> None:
    options = (
        (separation.MODELS[0], "BS-RoFormer（人声 / 伴奏）"),
        (separation.MODELS[2], "四轨分离 · HTDemucs4.th"),
        ("other_four.ckpt", "四轨分离 · other_four.ckpt"),
        ("my_vocals.ckpt", "人声提取 · my_vocals.ckpt"),
    )
    monkeypatch.setattr(separation, "model_options", lambda: options)
    panel = AudioSourcesPanel()
    assert panel.model_combo.count() == len(options)
    assert panel.model() == separation.MODELS[0]  # pinned default selected initially

    cat_index = panel.category_combo.findData("四轨分离")
    assert cat_index > 0
    panel.category_combo.setCurrentIndex(cat_index)
    assert panel.model_combo.count() == 2  # only the two four-stem models remain in the dropdown
    assert panel.model() in {separation.MODELS[2], "other_four.ckpt"}

    # set_separation_model jumps back to a model from another category
    panel.set_separation_model("my_vocals.ckpt")
    assert panel.model() == "my_vocals.ckpt"
    panel.close()


def test_transcription_dialog_separation_model_dropdown_uses_catalog(own_window, monkeypatch) -> None:
    from namioto.ui import transcription_dialog as td

    options = tuple(separation.model_options())
    monkeypatch.setattr(td.separation, "model_options", lambda: options)
    dialog = TranscriptionDialog("/tmp/song.wav", 120.0, parent=own_window)
    non_default = [name for name, _l in options if name not in separation.MODELS]
    target = non_default[0] if non_default else separation.MODELS[1]
    for field, _read, write in dialog._separation_fields:
        if field.name == "model":
            write(target)
    assert dialog.separation_parameters()["model"] == target
    dialog.close()
