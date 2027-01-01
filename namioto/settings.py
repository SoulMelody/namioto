# SPDX-License-Identifier: AGPL-3.0-only
"""The program's own preferences: what it remembers between runs, and the file it keeps them in.

Qt-free on purpose. The table below is the whole set: a value the user can change about the program
itself, never about a song. A document's values belong to `namioto.project`, and the window's own
state to `namioto.state`, so nothing here has to say whether it is remembered or for one file.

`namioto.ui.settings_dialog` builds its pages from this table without repeating anything, and the
`Section`s that get a page are named in that window; `editor` has no page, so its switches are
kept and never typed in. A value read from the file is checked by `namioto.params.coerce`, which
brings a bad one back in line.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

from namioto import params
from namioto.analysis import devices
from namioto.analysis.choices import ALGORITHMS
from namioto.i18n import LANGUAGE_CODES, LANGUAGE_LABELS, SYSTEM
from namioto.params import Field, Section
from namioto.utils import config_dir, write_json

VERSION = 1

SECTIONS: tuple[Section, ...] = (
    Section(
        "general",
        "General",
        (
            Field(
                "language",
                "choice",
                SYSTEM,
                "Language",
                "Which language the interface speaks; clicking Apply or OK switches the open window at once",
                choices=LANGUAGE_CODES,
                labels=LANGUAGE_LABELS,
            ),
            Field(
                "auto_save",
                "bool",
                False,
                "Auto-save",
                "Save the open project once editing stops, and when the window loses focus",
            ),
            Field(
                "style",
                "style",
                "",
                "Style",
                "Which widget style draws the window; the desktop's own unless another one is picked",
            ),
            Field(
                "system_qt_plugins",
                "bool",
                False,
                "System Qt plugins",
                "Search the plugin directories of the Qt this machine installed as well, so styles "
                "such as Breeze or Kvantum can be picked; a change takes effect the next time it starts",
            ),
        ),
    ),
    Section(
        "devices",
        "Devices",
        (
            Field(
                "gpu",
                "device",
                devices.AUTO,
                "GPU",
                "Which GPU backend a run that asks for the GPU uses; the line under it says whether "
                "its runtime is installed",
                choices=(devices.AUTO, *devices.GPU_KEYS),
                labels=("Automatic", *devices.GPU_LABELS),
            ),
            Field(
                "power",
                "choice",
                devices.POWER_PREFERENCES[0],
                "GPU power",
                "Which of the machine's GPUs the ONNX WebGPU provider runs on: the discrete one, or the "
                "integrated one to save power",
                choices=devices.POWER_PREFERENCES,
                labels=devices.POWER_LABELS,
            ),
            Field(
                "spectrum_backend",
                "choice",
                "wavetone",
                "Spectrum backend",
                "Which note spectrum algorithm analyses the audio",
                choices=("wavetone", "notedigger", "cqt"),
            ),
        ),
    ),
    Section(
        "tempo",
        "Tempo",
        (
            Field(
                "estimator",
                "choice",
                ALGORITHMS[0],
                "Algorithm",
                "Which algorithm estimates the tempo from the audio",
                choices=ALGORITHMS,
            ),
            Field(
                "window_seconds",
                "float",
                12.0,
                "Window (s)",
                "Length of the windows the local tempo is fitted to",
                low=2,
                high=120,
                step=1,
            ),
            Field(
                "window_hop_seconds",
                "float",
                6.0,
                "Hop (s)",
                "Distance between those windows",
                low=1,
                high=60,
                step=1,
            ),
        ),
    ),
    Section(
        "network",
        "Network",
        (
            Field(
                "github_mirror",
                "text",
                "https://gh-proxy.org",
                "GitHub mirror",
                "Downloads of GitHub releases are fetched through this mirror; empty goes straight to github.com",
            ),
            Field(
                "hf_endpoint",
                "text",
                "https://hf-mirror.com",
                "Hugging Face endpoint",
                (
                    "MuScriptor checkpoints are fetched from this endpoint; "
                    "empty falls back to $HF_ENDPOINT, then huggingface.co"
                ),
            ),
            Field(
                "proxy",
                "text",
                "",
                "Proxy",
                "HTTP(S) proxy for downloads, such as http://127.0.0.1:7890; empty follows the environment",
            ),
        ),
    ),
    Section(
        "midi",
        "MIDI",
        (
            Field(
                "playback_delay_ms",
                "int",
                0,
                "MIDI playback delay (ms)",
                "Negative sends MIDI early; positive sends it late. Mouse previews cannot play early. "
                "Changes take effect on the next playback or seek.",
                low=-1000,
                high=1000,
                step=1,
            ),
            Field(
                "wavetone",
                "bool",
                True,
                "WaveTone compatibility",
                "WaveTone's MIDI export starts every note one bar late: reading that back turns it "
                "back, and writing MIDI adds it, so files and the two programs agree",
            ),
            Field(
                "export_preset",
                "choice",
                "wavetone",
                "MIDI export preset",
                "Standard merges notes into one track per MIDI channel (no lead-in); WaveTone uses one "
                "track per channel with its one-bar lead-in; DAW keeps the imported track layout, "
                "original PPQ, track names and all controller and meta events",
                choices=("standard", "wavetone", "daw"),
                labels=("Standard MIDI", "WaveTone", "DAW (full fidelity)"),
            ),
        ),
    ),
    # the sound the program plays with, then the clock it can share: MIDI, audio, sync
    Section(
        "audio",
        "Audio",
        (
            Field(
                "pitch_semitones",
                "float",
                0.0,
                "Playback pitch (semitones)",
                "Shifts the pitch of the audio without changing its length; 0 leaves it alone.",
                low=-24.0,
                high=24.0,
                step=1.0,
                decimals=0,
            ),
            Field(
                "eq_bands",
                "floats",
                (0.0,) * 10,
                "Playback equaliser (dB)",
                "Ten band gains from 31.5 Hz to 16 kHz; every band at 0 is flat.",
                low=-24.0,
                high=12.0,
                step=1.0,
                decimals=0,
            ),
        ),
    ),
    Section(
        "mtc",
        "MTC",
        (
            Field(
                "framerate",
                "choice",
                "30",
                "MTC frame rate",
                "The frame rate the timecode is sent and read at; 30 fps by default, as in WaveTone",
                choices=("24", "25", "29.97drop", "30"),
                labels=("24 fps", "25 fps", "29.97 fps (drop)", "30 fps"),
            ),
            Field(
                "input_port",
                "port",
                "",
                "MTC input port",
                "The MIDI input MTC sync listens to; pick a port from this machine's MIDI inputs",
            ),
            Field(
                "output_port",
                "port",
                "",
                "MTC output port",
                "The MIDI output MTC timecode is sent to when sending; pick a port from this machine",
            ),
        ),
    ),
    # no page: a habit of the editor, kept between runs and never typed into the settings window
    Section(
        "editor",
        "Editor",
        (
            Field(
                "auto_page",
                "bool",
                False,
                "Auto page turn",
                "Take the next page of the roll once the playhead reaches the right of the window",
            ),
            Field(
                "overtone_highlight",
                "bool",
                False,
                "Overtone highlight",
                "Paint the overtones of the row under the mouse - f, 2f, 3f and 4f - as well",
            ),
            Field(
                "harmonic_removal",
                "bool",
                False,
                "Overtone removal",
                "Take the partials a note puts above itself out of the spectrum, so an octave above it "
                "stops looking like a note of its own",
            ),
        ),
    ),
    Section(
        "remote",
        "Remote",
        (
            Field(
                "enabled",
                "bool",
                False,
                "Remote control",
                "Listen for the namioto-ctl remote control interface; off unless it is asked for",
            ),
            Field(
                "address",
                "text",
                "",
                "Address",
                "Where to listen: a socket path, tcp://host:port, or empty for a per-user socket",
            ),
        ),
    ),
)

Settings = params.build(SECTIONS)
FIELD_SPECS = Settings.__field_specs__

get_value = params.get_value
clone = params.clone


def set_value(model, section: str, name: str, value) -> None:
    """Migrate old device names before the field's choice validation."""
    if (section, name) == ("devices", "gpu") and isinstance(value, str):
        value = devices.canonical_key(value)
    params.set_value(model, section, name, value)


def default_path() -> Path:
    """`$NAMIOTO_SETTINGS`, else the platform's config directory, where preferences belong."""
    from_env = os.environ.get("NAMIOTO_SETTINGS")
    if from_env:
        return Path(from_env)
    return config_dir("settings.json")


def to_dict(settings: Settings) -> dict:
    result: dict = {
        "version": VERSION,
        **{
            section.name: {item.name: getattr(getattr(settings, section.name), item.name) for item in section.fields}
            for section in SECTIONS
        },
    }
    result["devices"]["gpu"] = devices.canonical_key(settings.devices.gpu)
    return result


def from_dict(data) -> Settings:
    settings = Settings()
    if not isinstance(data, dict):
        return settings
    for section in SECTIONS:
        stored = data.get(section.name)
        if isinstance(stored, dict):
            for item in section.fields:
                if item.name in stored:
                    set_value(settings, section.name, item.name, stored[item.name])
    return settings


def load(path: str | Path | None = None) -> Settings:
    """Read the preferences, falling back to the defaults for anything missing or unusable."""
    target = Path(path) if path is not None else default_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Settings()
    except (OSError, ValueError) as error:
        warnings.warn(f"{target} could not be read as settings ({error}); defaults are in use", stacklevel=2)
        return Settings()
    return from_dict(data)


def save(settings: Settings, path: str | Path | None = None) -> Path:
    """Write the preferences out whole: a half-written file would be read as a broken one."""
    return write_json(to_dict(settings), Path(path) if path is not None else default_path())
