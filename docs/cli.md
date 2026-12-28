# Command-line tools

[README](../README.md) · [Editor guide](usage.md) · [Lyrics](lyrics.md)

Examples below assume the source checkout and `uv sync --extra ort-cpu` setup. Prefix commands
with `uv run` in that environment. `namioto-cli` runs tasks without a GUI; `namioto-ctl`
controls an already running editor.

```bash
uv run namioto-cli --help
uv run namioto-cli spectrum --help
```

Use each command's `--help` for its complete options.

## Spectrum and tempo

```bash
uv run namioto-cli spectrum song.mp3
uv run namioto-cli spectrum song.mp3 --bench
uv run namioto-cli spectrum song.mp3 --threshold 1.2
uv run namioto-cli wavetone song.mp3
uv run namioto-cli tempo song.mp3
uv run namioto-cli tempo song.mp3 --local
uv run namioto-cli tempo song.mp3 --json
uv run namioto-cli tempocnn song.mp3
```

Spectrum analyses 84 bands (C1–B7); `--bench` adds timings and `--threshold` adds detected
note spans. WaveTone's onset-flux DFT estimator is the editor default. `tempo` uses a
librosa beat tracker and least-squares fit; local estimates use 12-second windows, 6 seconds
apart. JSON output includes beats. TempoCNN works best on full mixes rather than stems.

## Extract notes

Two engines are available; the same choice is in the editor's transcription window.

```bash
uv run namioto-cli game song.wav --language zh
uv run namioto-cli game song.wav --size medium
uv run namioto-cli game song.wav --device gpu
uv run namioto-cli game song.wav --quantize 4 --tempo 93 --midi out.mid
uv run namioto-cli game
```

GAME hears one singing voice. It downloads a model on first use; running without audio only
fetches the model.

| Size | Download |
| --- | --- |
| small | 46 MB |
| medium | 180 MB |
| large | 362 MB |

Models are cached under the platform's data directory (`~/.local/share/namioto/models/game/<size>`
on Linux). `--model DIR` or `$NAMIOTO_GAME_MODEL` selects an existing directory instead.
`--quantize` snaps the inferred pitches and timing to a beat grid before MIDI export.

In the editor, the wand opens GAME options. **Target** selects a new or active channel,
with confirmation before overwriting notes. A completed run inserts its notes automatically.
Options and results are remembered; identical requests can reuse cached notes.

![GAME transcription setup in the editor](transcription.png)

## Extract instrument parts

```bash
uv run namioto-cli muscriptor song.wav
uv run namioto-cli muscriptor song.wav --size medium --device gpu
uv run namioto-cli muscriptor song.wav --instrument violin --instrument cello
uv run namioto-cli muscriptor song.wav --quantize 4 --tempo 93 --midi parts.mid
uv run namioto-cli muscriptor
```

MuScriptor keeps one part per instrument it hears, so its MIDI file has one track per part, each
naming its General MIDI program. `--instrument` narrows what may be decoded; leaving it out keeps
whatever the model hears. The command needs the `pytorch-cpu` extra (or `ort-cuda` on an NVIDIA
machine), because the package runs on torch rather than ONNX Runtime.

| Size | Checkpoint |
| --- | --- |
| small | 412 MB |
| medium | 1.2 GB |
| large | 5.5 GB |

Checkpoints are cached under `~/.local/share/namioto/models/muscriptor/<size>` on Linux.
`--model DIR` or `$NAMIOTO_MUSCRIPTOR_MODEL` selects an existing directory instead. They are
gated and fetched from the Hugging Face endpoint in Settings → Network, which defaults to the
domestic mirror; accept the license on the model page first.

## Separate the source

```bash
uv run namioto-cli separate song.wav
uv run namioto-cli separate song.wav --model voc_fv7.ckpt
uv run namioto-cli separate song.wav --device cuda --out stems/
```

`separate` splits a recording into the stems a transcription reads: the vocals a singing-voice run
transcribes, and an instrumental the instrument run transcribes instead. The two-stem models keep
`vocals` and `instrumental`; `HTDemucs4.th` keeps four stems, and the instrumental is the sum of
everything that is not the vocal. The weights are fetched from the pymss model catalog on first use
into `~/.local/share/namioto/models/pymss` on Linux and are never shipped with this program.
Without `--out` the stems are written to `~/.local/share/namioto/stems/<audio hash>/<model>` and
recorded in a manifest, so a later transcription reuses them; `--out` writes plain wav files
wherever it is told. `--model` or `$NAMIOTO_SEPARATION_MODEL` picks the separator, and `--device`
takes `auto`, `cpu` or `cuda`. The command needs the `separation` extra.

## Align a vocal

```bash
uv run namioto-cli align vocal.wav --words "き み の こ え"
uv run namioto-cli align vocal.wav --words "你好 世界" --language Chinese --device gpu
uv run namioto-cli align vocal.wav --words "き み の" --starts "0,1.2,2.4" --json
```

`--words` is one word per note, in the order they sound; the command writes the time it found for
each. `--starts` is optional and only decides where the audio is cut: the model hears at most five
minutes per call, so a longer file is aligned in windows between words, and without starts they are
spread evenly over the file. A word the model could not place comes back as `null`.

The command needs an ONNX Runtime extra (`ort-cpu`, `ort-cuda` or `ort-webgpu`), because the aligner runs through ONNX Runtime rather than PyTorch.
Weights are fetched from the Hugging Face endpoint in Settings → Network on first use, or read from
`--model DIR` / `$NAMIOTO_QWEN_ALIGNER_MODEL`. See [development](development.md#alignment-weights).

## Devices and models

The initial `uv sync --extra ort-cpu` installs ONNX Runtime for CPU analysis. Alternatively:

```bash
uv sync --extra ort-cuda
# Or:
uv sync --extra ort-webgpu
# Source separation, on top of either:
uv sync --extra separation
```

`ort-cuda` also installs torch and MuScriptor (Qwen alignment and ASR run on any of the three ONNX Runtime extras). CUDA requires the GPU runtime, CUDA 12 and cuDNN 9. WebGPU uses
Vulkan with the CPU runtime and a provider plugin. CPU and CUDA builds conflict: select one, not
both. The editor's Settings → Devices chooses the backend used by `--device gpu`. If a GPU provider
cannot be created, ONNX Runtime reports it and continues on CPU.

Models are downloaded separately from this project's `models` release or GAME's release.
They are not included in builds. Configure a GitHub mirror or proxy in Settings → Network
if needed. Models have separate licenses, including non-commercial restrictions; see
[NOTICE](../NOTICE).

## Remote control

Remote control is off by default. Start with `uv run namioto --ipc`, or enable it in
Settings → Remote. `--ipc ADDRESS` selects an endpoint; `--no-ipc` disables it for one run.

```bash
uv run namioto-ctl status
uv run namioto-ctl play
uv run namioto-ctl seek 12.5
uv run namioto-ctl bpm 132
uv run namioto-ctl notes
uv run namioto-ctl document.add_notes notes='[{"pitch":60,"start":0.5,"duration":1.0}]'
uv run namioto-ctl project.save path=song.nto
uv run namioto-ctl audio.open path=song.mp3 analysis='{"channels":"both"}'
uv run namioto-ctl methods
uv run namioto-ctl --watch toggle
```

Parameters use `NAME=VALUE` with JSON types preserved. A short alias can take a single
positional value. `seek` also accepts `beat=8` or `fraction=0.5`. Calls that would discard
unsaved notes fail with `dirty` unless passed `force=true`.

### Endpoints and authentication

The default is `$XDG_RUNTIME_DIR/namioto/control.sock`, with mode 0600 inside a 0700 directory.
The editor records discovery information in `$XDG_RUNTIME_DIR/namioto/ipc.json`.
`$NAMIOTO_IPC` or `--endpoint` overrides discovery.

`--ipc tcp://host:port` uses TCP and requires a token. The server takes `$NAMIOTO_IPC_TOKEN`
or generates one; clients supply it with `--token` or `$NAMIOTO_IPC_TOKEN`.

### Protocol

Messages are JSON objects, one per line:

```json
{"id":1,"method":"transport.play"}
{"id":1,"ok":true,"result":{}}
{"id":1,"ok":false,"error":{"code":"dirty","message":"Unsaved changes"}}
{"event":"state","data":{}}
```

These illustrate request, success, error and pushed-event shapes. Watchers receive events
without polling. Python integrations can use `namioto.ipc.Client`; query `methods` for the
running editor's methods and parameters.
