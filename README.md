# Namioto

Namioto is an open-source, WaveTone-style editor for transcribing audio into MIDI notes.
View a pitch spectrum behind a piano roll, listen to the recording, and draw or adjust
notes against what you hear and see.

![Namioto editor](docs/screenshot.png)

## What you can do

- Transcribe by hand with a pitch spectrum, slowed-down playback and a snap grid.
- Import MIDI and edit up to 16 channels with separate instruments, colours and mute controls.
- Shape velocity, release velocity, MIDI CC and pitch bend below the piano roll.
- Trace a voice or solo instrument with [AstraF0](https://github.com/KdaiP/AstraF0)
  and [edit the pitch curve](docs/usage.md#pitch-curve) over the piano roll.
- Analyse chords and major/minor keys from MIDI or audio and edit the chord track above the roll.
- Shift-drag on the time ruler to transcribe a passage and keep edits outside it.
- Extract singing-voice notes with [GAME](https://github.com/openvpi/GAME).
- Extract instrument parts with [MuScriptor](https://github.com/muscriptor/muscriptor), one channel
  per instrument it hears.
- Separate a mix into stems with pymss models: audition individual parts with mute/solo and L/R/Mid/Side,
  and transcribe a single stem or an A–B selection without touching manual edits outside it.
- Add lyrics and readings, hear them out of the recording with
  [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B), align them against a separated vocal with
  [OmniaSR CTC-300M](https://huggingface.co/SajayR/omniasr-ctc-300m-forced-aligner) (refined by OpenVPI
  TiFA 1.0 ONNX for Chinese and Cantonese), and map the words onto notes without moving note timing.
- Save your work as a `.nto` project and export MIDI.
- Run analysis, extraction and alignment from the command line, or control a running editor
  remotely.

## Feature previews

### Transcribe against the spectrum

The editor above shows a vocal's pitch spectrum, editable MIDI notes and the channel sidebar.
Slow playback down, adjust the grid, and check notes against the recording.

### Map lyrics onto notes

The words belong to the project: write them in the Lyrics window, and the readings appear on
notes. The lyrics strip shows how sounds share or consume note slots, and the mapping is edited
directly, with each gesture kept as one undo step.

![Lyrics mapped to vocal notes](docs/lyrics-mapping.png)

### Extract notes

Two engines transcribe automatically: GAME for a singing voice, and MuScriptor for instruments,
which keeps one part per instrument it hears. These previews show the setup dialog, not a completed
inference run.

| Transcription | Lyrics mapping |
| --- | --- |
| ![Transcription options](docs/transcription.png) | ![Lyrics mapped onto notes](docs/lyrics-mapping.png) |

The **Engine** row picks which one runs. GAME writes to one channel. MuScriptor runs on
[audio.cpp](https://github.com/0xShug0/audio.cpp) (its prebuilt CLI and GGUF weights are downloaded
automatically on first use) and needs none of the optional runtime extras. Its GGUF checkpoints
come from the Hugging Face endpoint set in **Settings → Network**.

The **Source** section separates the recording before transcribing it, with [pymss](https://pypi.org/project/pymss/):
GAME then hears the vocals and MuScriptor the instrumental. The separation weights come from the pymss
model catalog on first use and stay in the data directory, and the same recording is not split twice.
It needs the `separation` extra, and the same models are available as `namioto-cli separate`.

## Install and launch

You need [uv](https://docs.astral.sh/uv/), Python `>=3.13,<3.15` (3.13 or 3.14), and a C++17 compiler.
For a source checkout, first follow the [source setup prerequisites](docs/development.md#source-setup).
From the cloned repository directory, run:

```bash
uv sync --extra cpu
uv run namioto
```

To open a recording or an existing project directly:

```bash
uv run namioto song.mp3
uv run namioto song.nto
```

The CPU setup is the simplest starting point. Some analysis tasks download models on first
use and need an internet connection. See [analysis devices and models](docs/cli.md#devices-and-models)
for GPU options.

**To hear MIDI notes**, run an external software MIDI synthesiser such as TiMidity or
FluidSynth. Without a recognised synth, notes are silent; recording playback still works.

## Your first transcription

1. Click **Open** (`Ctrl+O`) and choose an audio file. Choose where to save its `.nto`
   project and accept the analysis options to start.
2. Wait for the spectrum to appear. Adjust **Gain** and **Contrast** to make the pitches
   easier to see.
3. Press `Space` to play or pause. Lower **Speed** to listen more slowly without changing
   pitch. If a tempo suggestion appears, accept it or enter the BPM yourself.
4. Select the **Pen** tool to enter edit mode. Drag across an empty area to draw a note;
   drag a note to move it, or its edge to resize it. Set **Snap** to the note length you need.
5. Save with `Ctrl+S`. Use **Export** to write a MIDI file when you want to use the notes
   elsewhere.

The project stores a reference to the audio, not a copy: keep the recording available when
moving your project. Changing BPM moves the beat grid, not the notes.

**Exchanging MIDI with another application?** Disable **WaveTone compatibility** in Settings.
It is enabled by default and adds/removes WaveTone's leading bar.

## Guides

| Guide | What it covers |
| --- | --- |
| [Using the editor](docs/usage.md) | Projects, spectrum, editing shortcuts, playback, channels and settings |
| [Lyrics](docs/lyrics.md) | Lyric text, readings and the mapping onto notes |
| [Command-line tools](docs/cli.md) | Analysis, note extraction, alignment and remote control |
| [Development](docs/development.md) | Source setup, tests, packaging and models |

## License

Namioto is licensed under **GNU AGPL v3.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE)
for licensing and third-party attributions.

Downloaded analysis models have separate licenses, including **non-commercial** restrictions.
They are not bundled with the program. Check [NOTICE](NOTICE) before using model-assisted
results commercially.
