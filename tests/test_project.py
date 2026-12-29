# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the project file: the values it holds, how a bad one is brought back, and what it refuses."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from namioto import project
from namioto.markers import Marker
from namioto.meter_map import MeterMap
from namioto.tempo_map import TempoMap, TempoPoint


def make(**values) -> project.Project:
    return project.Project(settings=project.default_settings(), **values)


def test_a_saved_project_can_be_read_back(tmp_path) -> None:
    path = tmp_path / "song.nto"
    saved = make(audio="vocal.wav", notes=(project.Note(0.73, 0.37, 63), project.Note(1.5, 2.0, 55)))
    project.save(saved, path)
    opened = project.load(path)
    assert opened.audio == "vocal.wav"
    assert opened.notes == (project.Note(0.73, 0.37, 63), project.Note(1.5, 2.0, 55))
    assert opened.settings == saved.settings


def test_the_file_is_text_with_a_name_and_a_version(tmp_path) -> None:
    path = tmp_path / "song.nto"
    project.save(make(), path)
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    data = json.loads(text)
    assert (data["format"], data["version"]) == (project.FORMAT, project.VERSION)
    assert data["notes"] == []


def test_only_the_values_that_belong_to_the_document_are_written() -> None:
    settings = project.default_settings()
    settings.playback.speed = 0.75
    written = project.to_dict(project.Project(settings=settings))
    assert "wavetone" not in json.dumps(written)  # the program's own preference is not the song's
    assert "last_audio_dir" not in json.dumps(written)
    assert set(written) == {
        "format",
        "version",
        "audio",
        "channels",
        "notes",
        "note_id",
        "meter_map",
        "markers",
        "analysis",
        "spectrum",
        "playback",
        "editor",
        "tempo",
        "view",
    }
    assert set(written["playback"]) == {"audio_volume", "midi_volume", "speed"}
    assert set(written["editor"]) == {"snap", "division", "grid_offset_ms", "zoom_x", "zoom_y"}
    assert set(written["view"]) == {"center_x", "center_y"}


def test_the_machine_values_in_a_file_are_ignored(tmp_path) -> None:
    path = tmp_path / "song.nto"
    path.write_text(
        json.dumps(
            {
                "format": "namioto",
                "playback": {"speed": 0.75},
                "editor": {"grid_offset_ms": 120},
                "midi": {"wavetone": False},
                "paths": {"last_audio_dir": "/tmp"},
                "notes": [],
            }
        )
    )
    opened = project.load(path)
    assert opened.settings.playback.speed == 0.75
    assert opened.settings.editor.grid_offset_ms == 120
    assert not hasattr(opened.settings, "midi")
    assert not hasattr(opened.settings, "paths")


def test_a_field_from_an_older_project_is_ignored_rather_than_refused(tmp_path) -> None:
    path = tmp_path / "song.nto"
    path.write_text(json.dumps({"format": "namioto", "playback": {"latency_ms": 120}}))
    opened = project.load(path)
    assert opened.settings.editor.grid_offset_ms == 0


def test_an_empty_or_partial_file_still_gives_every_value(tmp_path) -> None:
    path = tmp_path / "song.nto"
    path.write_text(json.dumps({"format": "namioto", "tempo": {"bpm": 93.0}}))
    opened = project.load(path)
    assert opened.settings.tempo.bpm == 93.0
    assert opened.settings.analysis.a4 == 440.0
    assert opened.notes == ()


def test_a_value_out_of_range_is_brought_back_in_line(tmp_path) -> None:
    path = tmp_path / "song.nto"
    path.write_text(
        json.dumps(
            {
                "format": "namioto",
                "tempo": {"bpm": 9999.0},
                "analysis": {"channels": "middle", "a4": "high"},
                "playback": {"speed": "fast"},
            }
        )
    )
    opened = project.load(path)
    assert opened.settings.tempo.bpm == 300.0
    assert opened.settings.analysis.channels == "mono"
    assert opened.settings.analysis.a4 == 440.0
    assert opened.settings.playback.speed == 1.0


def test_another_json_file_is_refused() -> None:
    with pytest.raises(ValueError, match="not a namioto project"):
        project.from_dict({"version": 1})
    with pytest.raises(ValueError, match="not a namioto project"):
        project.from_dict([1, 2, 3])


def test_a_file_that_is_not_json_is_refused(tmp_path) -> None:
    path = tmp_path / "song.nto"
    path.write_text("this is not json")
    with pytest.raises(ValueError):
        project.load(path)
    with pytest.raises(OSError):
        project.load(tmp_path / "missing.nto")


def test_a_file_from_a_later_version_is_still_read(tmp_path) -> None:
    path = tmp_path / "song.nto"
    path.write_text(json.dumps({"format": "namioto", "version": 99, "tempo": {"bpm": 100.0}}))
    assert project.load(path).settings.tempo.bpm == 100.0


def test_notes_are_rounded_to_a_tenth_of_a_millisecond() -> None:
    written = project.to_dict(make(notes=(project.Note(0.7300000001, 0.37000001, 63),)))
    assert written["notes"] == [{"start": 0.73, "duration": 0.37, "pitch": 63, "channel": 0}]


def test_a_note_that_makes_no_sense_is_left_out(recwarn) -> None:
    data = {
        "format": "namioto",
        "notes": [
            {"start": 1.0, "duration": 1.0, "pitch": 60},
            {"start": -2.0, "duration": 1.0, "pitch": 60.4},  # brought back in line, not dropped
            {"start": 0.0, "duration": 0.0, "pitch": 60},
            {"start": 0.0, "duration": -1.0, "pitch": 60},
            {"start": "x", "duration": 1.0, "pitch": 60},
            {"start": 0.0, "duration": 1.0},
            {"start": 0.0, "duration": 1.0, "pitch": True},
            {"start": float("inf"), "duration": 1.0, "pitch": 60},
            [1.0, 1.0, 60],
        ],
    }
    assert project.from_dict(data).notes == (project.Note(1.0, 1.0, 60), project.Note(0.0, 1.0, 60))
    assert "7 of the notes" in str(recwarn[0].message)


def test_notes_that_are_not_a_list_leave_an_empty_project() -> None:
    assert project.from_dict({"format": "namioto", "notes": "lots"}).notes == ()


def test_the_audio_is_stored_beside_the_project_when_it_can_be(tmp_path) -> None:
    (tmp_path / "song.wav").write_bytes(b"")
    assert project.store_audio(tmp_path / "song.nto", tmp_path / "song.wav") == "song.wav"
    assert project.store_audio(tmp_path / "song.nto", str(tmp_path / "song.wav")) == "song.wav"
    assert project.store_audio(tmp_path / "song.nto", "/elsewhere/song.wav") == str(
        Path("/elsewhere/song.wav").resolve()
    )
    assert project.store_audio(tmp_path / "song.nto", None) == ""
    assert project.store_audio(tmp_path / "song.nto", "") == ""


def test_the_audio_is_found_next_to_the_project_first(tmp_path) -> None:
    assert project.resolve_audio(tmp_path / "song.nto", "song.wav") == tmp_path / "song.wav"
    assert project.resolve_audio(tmp_path / "song.nto", "/elsewhere/song.wav") == Path("/elsewhere/song.wav").resolve()
    assert project.resolve_audio(tmp_path / "song.nto", "~/song.wav") == Path.home() / "song.wav"
    assert project.resolve_audio(tmp_path / "song.nto", "") is None


@pytest.mark.skipif(sys.platform != "win32", reason="root-relative paths without a drive are a Windows rule")
def test_a_root_relative_audio_path_does_not_borrow_the_project_drive(tmp_path) -> None:
    other_drive = "Z" if tmp_path.drive != "Z:" else "Y"
    other_project = Path(f"{other_drive}:\\proj\\song.nto")
    assert project.resolve_audio(other_project, "/elsewhere/song.wav") == Path("/elsewhere/song.wav").resolve()


def test_the_suffix_says_whether_a_file_is_one_of_ours() -> None:
    assert project.SUFFIX == ".nto"
    assert project.looks_like_project("song.nto")
    assert project.looks_like_project(Path("SONG.NTO"))
    assert not project.looks_like_project("song.wav")
    assert not project.looks_like_project("song")


def test_saving_leaves_no_half_written_file_behind(tmp_path) -> None:
    path = tmp_path / "song.nto"
    project.save(make(notes=(project.Note(1.0, 1.0, 60),)), path)
    project.save(make(notes=(project.Note(2.0, 1.0, 62),)), path)
    assert [item.name for item in tmp_path.iterdir()] == ["song.nto"]
    assert project.load(path).notes == (project.Note(2.0, 1.0, 62),)


def test_only_the_habits_are_worth_carrying_across_projects() -> None:
    reusable = {key for key, spec in project.FIELD_SPECS.items() if spec.reuse}
    assert reusable == {
        ("analysis", "channels"),
        ("analysis", "t_num"),
        ("analysis", "fft_points"),
        ("spectrum", "gain"),
        ("spectrum", "contrast"),
        ("playback", "audio_volume"),
        ("playback", "midi_volume"),
        ("editor", "snap"),
        ("editor", "division"),
        ("editor", "zoom_x"),
        ("editor", "zoom_y"),
    }


def test_a_new_document_takes_the_remembered_values_it_is_worth_carrying() -> None:
    settings = project.default_settings({"spectrum": {"gain": 300.0, "contrast": 1.4}, "editor": {"zoom_x": 96.0}})
    assert settings.spectrum.gain == 300.0
    assert settings.spectrum.contrast == 1.4
    assert settings.editor.zoom_x == 96.0
    assert settings.editor.zoom_y == project.FIELD_SPECS[("editor", "zoom_y")].default


def test_a_remembered_value_is_checked_like_any_other() -> None:
    settings = project.default_settings({"spectrum": {"gain": 9999.0}, "editor": {"snap": "wide"}})
    assert settings.spectrum.gain == 600.0
    assert settings.editor.snap == 0.5


def test_a_remembered_value_the_song_owns_is_left_out() -> None:
    settings = project.default_settings(
        {"tempo": {"bpm": 93.0}, "editor": {"grid_offset_ms": 120}, "view": {"center_x": 5.0}}
    )
    assert settings.tempo.bpm == 120.0
    assert settings.editor.grid_offset_ms == 0
    assert settings.view.center_x == 8.0


def test_remembering_a_habit_checks_it_like_any_other_value() -> None:
    remembered: dict[str, dict] = {}
    project.remember(remembered, "spectrum", "gain", 9999.0)
    project.remember(remembered, "editor", "zoom_x", 72.0)
    assert remembered["spectrum"]["gain"] == 600.0
    assert remembered["editor"]["zoom_x"] == 72.0


def test_remembering_changes_keeps_only_the_reusable_fields_that_moved() -> None:
    before = project.default_settings()
    after = project.default_settings()
    after.analysis.fft_points = 4096
    after.analysis.a4 = 442.0  # the song's own, so not a habit
    remembered: dict[str, dict] = {}

    assert project.remember_changes(remembered, before, after) is True
    assert remembered == {"analysis": {"fft_points": 4096}}
    assert project.remember_changes(remembered, before, before) is False


def test_a_remembered_map_that_is_not_a_map_gives_the_defaults() -> None:
    assert project.default_settings(None) == project.default_settings()
    assert project.default_settings("nonsense") == project.default_settings()
    assert project.default_settings({"spectrum": "loud"}) == project.default_settings()


def test_note_ids_and_the_next_free_id_survive_a_round_trip(tmp_path) -> None:
    path = tmp_path / "song.nto"
    notes = (project.Note(1.0, 1.0, 60, 0, 4), project.Note(2.0, 1.0, 62, 0, 7))
    project.save(make(notes=notes, next_id=9), path)
    opened = project.load(path)
    assert opened.notes == notes
    assert opened.next_id == 9


def test_a_project_without_ids_leaves_them_for_the_document_to_fill() -> None:
    data = {
        "format": "namioto",
        "notes": [
            {"start": 1.0, "duration": 1.0, "pitch": 60},
            {"start": 2.0, "duration": 1.0, "pitch": 62},
        ],
    }
    opened = project.from_dict(data)
    assert [note.id for note in opened.notes] == [0, 0]
    assert opened.next_id == 1


def test_a_next_id_that_would_reuse_a_taken_one_is_pushed_past_it() -> None:
    data = {
        "format": "namioto",
        "note_id": 2,
        "notes": [{"start": 1.0, "duration": 1.0, "pitch": 60, "id": 5}],
    }
    assert project.from_dict(data).next_id == 6


def test_a_single_tempo_project_writes_no_map(tmp_path) -> None:
    path = tmp_path / "song.nto"
    project.save(make(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "tempo_map" not in data
    assert data["tempo"]["bpm"] == project.FIELD_SPECS[("tempo", "bpm")].default


def test_a_tempo_map_round_trips_and_names_its_first_point_in_the_tempo_section(tmp_path) -> None:
    tempo = TempoMap((TempoPoint(0.0, 96.0), TempoPoint(16.0, 120.0)))
    path = tmp_path / "song.nto"
    project.save(make(tempo_map=tempo), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["tempo_map"] == [[0.0, 96.0], [16.0, 120.0]]
    assert data["tempo"]["bpm"] == 96.0

    opened = project.load(path)
    assert opened.tempo_map == tempo
    assert opened.settings.tempo.bpm == 96.0


def test_a_new_project_writes_its_meter_and_markers_as_top_level_keys() -> None:
    written = project.to_dict(make())
    # song data beside the notes, not a settings section: `PROJECT_SECTIONS` holds neither
    assert written["meter_map"] == {"points": [[0.0, 4, 4, 1]]}
    assert written["markers"] == []
    assert "meter_map" not in written["editor"]
    assert "markers" not in written["editor"]


def test_an_older_project_without_the_new_keys_opens_in_plain_four_four() -> None:
    data = {"format": "namioto", "tempo": {"bpm": 100.0}, "notes": []}
    opened = project.from_dict(data)
    assert opened.meter_map == MeterMap.single()
    assert opened.meter_map.bar_at(0.0) == (1, 0.0)
    assert opened.markers == ()


def test_a_meter_map_and_three_markers_round_trip(tmp_path) -> None:
    meter = MeterMap.from_pairs([[0, 4, 1], [8, 3, 1]])
    markers = (Marker(0.0, "intro"), Marker(8.0, "bridge"), Marker(11.0, "chorus"))
    path = tmp_path / "song.nto"
    project.save(make(meter_map=meter, markers=markers), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["meter_map"] == {"points": [[0.0, 4, 4, 1], [8.0, 3, 4, 1]]}
    assert data["markers"] == [
        {"beat": 0.0, "name": "intro"},
        {"beat": 8.0, "name": "bridge"},
        {"beat": 11.0, "name": "chorus"},
    ]

    opened = project.load(path)
    assert opened.meter_map == meter
    assert opened.markers == markers
    assert opened.meter_map.bar_at(11.0) == (4, 0.0)


def test_a_broken_meter_map_falls_back_instead_of_failing_the_load() -> None:
    for broken in ("garbage", [1, 2, 3], 42, {"points": "junk"}, {"points": [[0, "high", 1]]}):
        opened = project.from_dict({"format": "namioto", "meter_map": broken})
        assert opened.meter_map == MeterMap.single()
    # a bar length of zero cannot be a meter, so the file still opens in 4/4
    assert project.from_dict({"format": "namioto", "meter_map": {"points": [[0, 0, 1]]}}).meter_map == MeterMap.single()


def test_markers_that_make_no_sense_leave_the_score_without_bookmarks() -> None:
    assert project.from_dict({"format": "namioto", "markers": "junk"}).markers == ()
    opened = project.from_dict(
        {"format": "namioto", "markers": [{"beat": 4.0, "name": "verse"}, {"name": "nowhere"}, "junk"]}
    )
    assert opened.markers == (Marker(4.0, "verse"),)
    # a repeated beat keeps one marker, as the editor's own list does
    assert project.from_dict(
        {"format": "namioto", "markers": [{"beat": 4.0, "name": "a"}, {"beat": 4.0, "name": "b"}]}
    ).markers == (Marker(4.0, "b"),)


def test_a_version_one_file_is_read_as_one_tempo_point() -> None:
    data = project.to_dict(make())
    data["version"] = 1
    data["tempo"] = {"bpm": 84.0}
    data.pop("tempo_map", None)

    opened = project.from_dict(data)
    assert opened.tempo_map.is_single
    assert opened.tempo_map.bpm == 84.0


def test_midi_velocities_and_round_trip_metadata_survive_the_project_file(tmp_path) -> None:
    note = project.Note(0.5, 0.25, 64, 2, id=7, lyric="ら", velocity=42, release_velocity=13)
    events = (
        project.MidiEvent(0.5, "pitchwheel", 2, value=-1024, track=1),
        project.MidiEvent(0.75, "control_change", 2, value=88, control=11, track=1),
    )
    tracks = (project.MidiTrackInfo(0, "", -1, ()), project.MidiTrackInfo(1, "Strings", 2, (2,)))
    saved = make(notes=(note,), midi_events=events, midi_tracks=tracks, ppq=960)
    path = tmp_path / "fidelity.nto"
    project.save(saved, path)

    opened = project.load(path)
    assert opened.notes == (note,)
    assert opened.midi_events == events
    assert opened.midi_tracks == tracks
    assert opened.ppq == 960

    # older files that carry none of these open with the plain defaults
    legacy = project.from_dict({"format": "namioto", "notes": [{"start": 0.0, "duration": 1.0, "pitch": 60}]})
    assert legacy.notes[0].velocity == 100 and legacy.notes[0].release_velocity == 0
    assert legacy.midi_events == () and legacy.midi_tracks == () and legacy.ppq == 0
