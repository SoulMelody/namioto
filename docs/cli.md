# Command-line tools

[README](../README.md) · [Editor guide](usage.md) · [Lyrics](lyrics.md)

Examples below assume the source checkout and `uv sync --extra cpu` setup. Prefix commands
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
uv run namioto-cli deeprhythm song.mp3 --local
uv run namioto-cli beatthis song.mp3 --json
```

Spectrum analyses 84 bands (C1–B7); `--bench` adds timings and `--threshold` adds detected
note spans. WaveTone's onset-flux DFT estimator is the editor default. `tempo` uses a
librosa beat tracker and least-squares fit; local estimates use 12-second windows, 6 seconds
apart. JSON output includes beats. TempoCNN works best on full mixes rather than stems.
`deeprhythm` runs `Sg4Dylan/DeepRhythm-ONNX` on non-overlapping 8-second windows at 22050 Hz
(at least 8 seconds of audio required); its ONNX graph is downloaded from Hugging Face into
`models/deeprhythm` on first use, and `--device gpu` follows the GPU backend in Settings.
`beatthis` runs Beat This! (MIT weights, beat and downbeat grid plus BPM) through CrispASR on CPU at
22050 Hz; its F16 GGUF (~41 MB) is downloaded from `cstr/beat-this-GGUF` into `models/beat-this-gguf`
on first use (or `--model` / `$NAMIOTO_BEAT_THIS_MODEL`). It is also an optional `beatthis` algorithm
in the editor's tempo settings and tempo comparison dialog, and needs no extra Python package.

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
whatever the model hears. MuScriptor runs on the prebuilt `audiocpp_cli` from
[audio.cpp](https://github.com/0xShug0/audio.cpp) (downloaded on first use into `audio-cpp/` under the
data directory, SHA-256 verified, or pointed to with `NAMIOTO_AUDIOCPP_BIN`), reading F32 GGUF weights
over audio.cpp's `muscriptor` family. On Windows and Linux x64 non-CPU runs use Vulkan (NVIDIA, AMD and
Intel GPUs); Apple Silicon uses Metal. Neither PyTorch nor the `muscriptor` package is needed.

| Size | GGUF file |
| --- | --- |
| small | 412 MB (`muscriptor-small-f32.gguf`) |
| medium | 1.2 GB (`muscriptor-medium-f32.gguf`) |
| large | 5.5 GB (`muscriptor-large-f32.gguf`) |

Checkpoints are cached under `~/.local/share/namioto/models/muscriptor/<size>` on Linux.
`--model DIR` (a directory holding the `.gguf` or a `.gguf` file itself) or `$NAMIOTO_MUSCRIPTOR_MODEL`
selects an existing copy instead. Weights are fetched non-gated from `audio-cpp/audio.cpp-gguf` at a
pinned revision (SHA-256 verified) through the Hugging Face endpoint in Settings → Network, which
defaults to the domestic mirror. The weights carry MuScriptor's CC BY-NC 4.0 license.

## Separate the source

```bash
uv run namioto-cli separate song.wav
uv run namioto-cli separate song.wav --model voc_fv7.ckpt
uv run namioto-cli separate song.wav --device cuda --out stems/
uv run namioto-cli separate song.wav --device webgpu --out stems/
```

`separate` splits a recording into the stems a transcription reads: the vocals a singing-voice run
transcribes, and an instrumental the instrument run transcribes instead. The two-stem models keep
`vocals` and `instrumental`; `HTDemucs4.th` keeps four stems, and the instrumental is the sum of
everything that is not the vocal. The weights are fetched from the pymss model catalog on first use
into `~/.local/share/namioto/models/pymss` on Linux and are never shipped with this program.
Without `--out` the stems are written to `~/.local/share/namioto/stems/<audio hash>/<model>` and
recorded in a manifest, so a later transcription reuses them; `--out` writes plain wav files
wherever it is told. `--model` or `$NAMIOTO_SEPARATION_MODEL` picks the separator, and `--device`
takes `auto`, `cpu`, `cuda`, `webgpu` or `mlx`. The default `auto` tries CUDA, WebGPU, Apple Silicon
MLX and CPU in that order. For WebGPU, install both extras with
`uv sync --extra separation --extra webgpu`. Older commands using `--device vulkan` still select
WebGPU. On Apple Silicon, `separation` includes MLX and `--device mlx` uses pymss's `mlx_full` backend.

## Align a vocal

```bash
uv run namioto-cli align vocal.wav --words "き み の こ え"
uv run namioto-cli align vocal.wav --words "你好 世界" --language Chinese --device gpu
uv run namioto-cli align vocal.wav --words "き み の" --json
```

`--words` is one word per note, in the order they sound. OmniaSR CTC-300M aligns the whole file in one
global CTC pass; for Chinese and Cantonese its coarse word times then anchor a TiFA 1.0 ONNX
refinement pass when ONNX Runtime is available (falling back to OmniaSR otherwise). A word the model could not
place comes back as `null`.

OmniaSR and TiFA both run through ONNX Runtime from the `cpu`, `cuda` or `webgpu` extra; neither needs PyTorch.
OmniaSR weights are fetched from the Hugging Face endpoint in Settings → Network on first use; TiFA's
80.8 MB `tifa-1.0.onnx` is fetched from OpenKara's GitHub model release. Either can be read from
`--model DIR` (an OmniaSR CTC ONNX checkpoint directory holding `onnx/model.onnx` and `vocab.json`, or a folder holding `tifa-1.0.onnx`). See [development](development.md#alignment-weights).

## Devices and models

The initial `uv sync --extra cpu` installs CPU ONNX Runtime. Alternatively:

```bash
uv sync --extra cuda
uv sync --extra webgpu
uv sync --extra intel
# Add source separation to a WebGPU setup
uv sync --extra webgpu --extra separation
```

The `cpu` extra installs plain `onnxruntime` plus PyTorch on supported platforms (PyTorch is used
for pymss source separation and `torch-webgpu`; OmniaSR, TiFA and AstraF0 all run on ONNX Runtime, and
MuScriptor runs on audio.cpp).
On Apple Silicon it also includes `onnxruntime-ep-mlx` for the **MLX** device. The `cuda` extra installs `onnxruntime-gpu` with PyTorch
and needs CUDA 12 and cuDNN 9. You can combine `cpu` and `webgpu` in one environment. Install
`cuda` separately because it uses different builds of ONNX Runtime and PyTorch.

For commands with `--device gpu`, choose **WebGPU** in Settings → Devices to run ONNX models
through `onnxruntime-ep-webgpu` and PyTorch separation models through
`torch-webgpu`. The **GPU power** preference applies to the ONNX provider. If a GPU backend
is unavailable, the model falls back to CPU.

On Windows, PyTorch uses Vulkan when the system Vulkan loader is present and Direct3D 12
otherwise. To override this choice, set `TORCH_WEBGPU_BACKEND` to `vulkan` or `d3d12` before
starting the editor or CLI. Keep **WebGPU** selected for either backend. Existing settings
that name `vulkan` also select WebGPU.

On Windows, if the WebGPU plugin EP fails with `DXC compile failed` on certain models (such as
GAME), install the `directml` extra instead (`uv sync --extra directml`, which replaces plain
`onnxruntime` with `onnxruntime-windowsml` and also installs `torch-webgpu`) and choose **DirectML**
in Settings → Devices. That routes ONNX models (GAME included) through WindowsML's built-in
DirectML execution provider and PyTorch models through `torch-webgpu`. `directml` conflicts with
`cpu`, `webgpu` and `cuda` because their `onnxruntime` builds provide the same Python module.

On Intel GPUs (Arc or Iris Xe), install the `intel` extra on Windows or Linux x86_64
(`uv sync --extra intel`) and choose **Intel (OpenVINO / XPU)** in Settings → Devices. ONNX models
run through the `onnxruntime-ep-openvino` plugin (selecting the OpenVINO GPU device) and PyTorch
models run on the XPU PyTorch build. `intel` conflicts with `cpu`, `webgpu`, `directml` and `cuda`.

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
