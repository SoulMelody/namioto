# Development

[README](../README.md) · [CLI guide](cli.md)

## Source setup

Install uv, Python `>=3.13,<3.15` (3.13 or 3.14) and PortAudio, then run from the repository root:

```bash
uv sync --extra cpu
uv run namioto
```

Choose `--extra cuda` for CUDA or `--extra webgpu` for WebGPU. The latter installs the
`onnxruntime-ep-webgpu` plugin for ONNX models and `torch-webgpu==0.1.0` for PyTorch models
on supported platforms. It needs a compatible WebGPU adapter and driver. Add `--extra separation`
to the same sync command for pymss source separation. See [devices](cli.md#devices-and-models)
for the Windows backend setting.

For Intel GPUs (Arc discrete or Iris Xe integrated), `uv sync --extra intel` on Windows or Linux
x86_64 installs `onnxruntime-ep-openvino` for ONNX models plus the XPU PyTorch wheels
(`torch`, `triton-xpu` from the `pytorch-xpu` index) and selects the **Intel
(OpenVINO / XPU)** device. The OpenVINO plugin carries its own OpenVINO runtime; no Intel oneAPI
toolkit is needed. It is mutually exclusive with the other `onnxruntime` extras.

The locked `torch-webgpu` wheels support Windows x64, Linux x86_64 with glibc 2.35 or later,
and macOS 26 or later on Apple Silicon. For earlier supported macOS releases on Apple Silicon,
use the `cpu` extra and select MLX. Linux ARM64 has the ONNX plugin only, so the combined
WebGPU device is unavailable.

Audio output goes through `sounddevice`, which needs the system PortAudio its Linux wheel does not
carry - `libportaudio2` on Debian, `portaudio` on Arch. Everything else is a prebuilt wheel, MIDI
ports included, so no compiler, meson or pybind11 is involved at any point.

## Tests and lint

```bash
uv run pytest
uv run pytest -m slow
uv run pytest -m ''
uvx ruff check namioto tests
uvx ruff format namioto tests
uvx ty check
uv run scripts/bench_spectrum.py
uv run python scripts/bench_quality.py --json
```

`scripts/bench_quality.py` runs an offline synthetic transcription/alignment/MIDI quality benchmark
(no model weights needed) and reports note F1, onset and duration MAE, octave error rate, lyric
alignment onset/offset error and MIDI round-trip data loss. Pass `--audio SONG.wav --reference-midi
ref.mid --engine game|muscriptor` on a machine with the models installed to score a real run.
The offline synthetic benchmark and MIDI round-trip fidelity checks run in CI on both Linux and
Windows through `tests/test_benchmark.py` and `tests/ui/test_transcription_quality.py`.

The default test run excludes slow beat-tracker tests. Tests must not require a display,
a synthesiser or an audio device. See `tests/conftest.py` and `tests/test_ui.py`
for the enforced boundaries.

## Packaging

```bash
./build.sh wheel   # dist/*.whl and dist/*.tar.gz
./build.sh cli     # dist/namioto-cli/
./build.sh ctl     # dist/namioto-ctl/
./build.sh app     # dist/namioto/
./build.sh all
./build.sh clean
```

Neither wheels nor frozen builds bundle analysis models. Model publishing uses
`scripts/upload_models.sh`; preserve each model's license and attribution in [NOTICE](../NOTICE).

## Alignment weights

Alignment picks its backend from the **Language** parameter (`namioto/analysis/alignment.py`):

- **Chinese and Cantonese** use a **coarse-to-fine pipeline**: first an **OmniaSR CTC** global pass over
  the whole file gives rough per-word times (the OmniaSR ONNX session is freed before TiFA loads), then
  **OpenVPI TiFA 1.0 ONNX** (`namioto/analysis/tifa_fa.py`) refines them. TiFA runs `tifa-1.0.onnx` from
  OpenKara's `word-timing-v1` release (exported from OpenVPI's official `TIFA-1.0.zip`; weights stored
  fp16, computed in fp32) on ONNX Runtime, returning a frame×phoneme cosine-similarity matrix. G2P uses
  OpenVPI's `g2pflow` (`chinese-pinyin` / `yue-jyutping`) so rare Hanzi such as
  `嶙峋` are mapped through pronunciation rather than dropped by a character vocabulary, and a pure
  Python Viterbi decoder (ported from OpenKara's `decodeSimilarity`, `skip_penalty=0.5`) decodes the
  similarity matrix. TiFA is an
  utterance-level aligner and compresses surplus words into instrumental passages if given text outside
  the window's sung range, so each TiFA window refines a disjoint core group of words (~12 s of coarse
  span, at most 36 words) embedded inside 4 neighbor context words on each side, with audio spanning
  those context words plus 1.5 s of edge padding (only core words are reported). Zero-width skipped
  phonemes are omitted per OpenVPI's official `skip_handling="omit"` post-processing; TiFA word spans
  are accepted only at 0.08–4.0 s width when they intersect the word's rough anchor interval (±2 s),
  otherwise the width-capped rough span (≤2.5 s) is kept and output starts are kept non-decreasing. If
  ONNX Runtime or a valid TiFA checkpoint cannot be prepared, that run falls back to the OmniaSR CTC
  result. TiFA needs only `onnxruntime` (and `g2pflow`, a core dependency), never PyTorch.

AstraF0 pitch tracking (`namioto/analysis/pitch.py`) likewise runs on ONNX Runtime: it downloads
libastraf0's FP32 `astraf0.onnx` (4.3 MB, SHA-256 pinned) on first use, computes a 16 kHz / 128-bin
Slaney log-Mel in pure NumPy and decodes the 360-bin logits by peak ±4 centroid interpolation.
- **All other languages** use **OmniaSR CTC 300M** (`SajayR/omniasr-ctc-300m-forced-aligner`, Apache-2.0,
  Meta Omnilingual ASR weights): a single 1.3 GB fp32 ONNX graph `onnx/model.onnx` run with `onnxruntime`
  and a pure NumPy CTC Viterbi trellis. `namioto.analysis.omniasr_aligner` fetches the pinned revision
  from the Hugging Face endpoint in Settings → Network into
  `<data dir>/namioto/models/omniasr-ctc-300m-onnx`. Point `--model DIR` at a local copy to skip the
  fetch. The revision is pinned in `CHECKPOINT.revision`.

Aligned word times are matched monotonically (maximum overlap) onto the existing transcribed notes'
`lyric` attributes; notes' starts, durations and pitches are never changed by alignment.

## Recognition weights

The recognizer behind **Recognize lyrics** is chosen with the **Recognition model** dropdown
(`0.6B` / `1.7B` in Q4_K or Q8_0, single-file merged GGUFs from `cstr/qwen3-asr-*-GGUF` pinned by
revision and LFS SHA-256) and runs in-process via **CrispASR** (`crispasr==0.8.61`, ctypes binding to
ggml) inside the recognition worker process. It is **independent** of the global inference device:
the **Recognition backend** dropdown (`CPU` or `GPU (Vulkan)`) selects the engine library. `CPU` uses
the native `libcrispasr` bundled in PyPI's standard CPU wheel (no extra download). `GPU (Vulkan)`
downloads the official `0.8.61+vulkan` wheel (SHA-256 verified, through the GitHub mirror in Settings)
into `<data dir>/namioto/crispasr-runtime/` and loads its `crispasr.dll` / `libcrispasr.so` via
`Session(lib_path=...)`; `CRISPASR_LIB_PATH` overrides that library path. With multiple GPUs,
`GGML_VK_VISIBLE_DEVICES` selects which Vulkan device index to expose. `NAMIOTO_ASR_THREADS` overrides
CPU thread count. A recognized text is not cached: it lands in the window's box where it is corrected
before it is mapped onto notes.

### GitHub Actions and releases

The CI workflow runs lint and the default headless tests on Ubuntu 24.04 for pull requests,
main-branch commits, version tags and manual runs. Slow tests are excluded.

Every run builds the CPU-only GUI on Ubuntu 24.04 x86_64 and Windows x64 after checks pass,
and uploads it as an Actions artifact: the AppImage for Linux, the frozen application directory
for Windows (extract the downloaded artifact and run `namioto.exe`). Only a `v*` tag push creates
a GitHub Release **draft** containing:

- `namioto-linux-x86_64.AppImage`
- `namioto-windows-x86_64.zip` (extract the entire archive and run `namioto/namioto.exe`)
- `SHA256SUMS`

Review the draft and manually test the applications before publishing. The workflow verifies
build/package success, not application startup, desktop interaction or audio-device operation.
Windows builds are unsigned and may trigger SmartScreen. Linux builds target Ubuntu 24.04 and
newer compatible systems; older glibc distributions such as Ubuntu 22.04 are not supported.
AppImage execution normally requires FUSE; where unavailable, use its
`--appimage-extract-and-run` option.

No wheel, sdist or separate CLI package is published by this workflow. Both applications keep
settings and downloaded models in the normal user directories, not beside the executable.

To package locally, first run `bash build.sh app`, then:

```bash
# Linux: download appimagetool 1.9.1 for x86_64 and make it executable first
python3 scripts/package_release.py appimage --appimagetool /path/to/appimagetool-x86_64.AppImage
# Windows: zip the frozen application
python3 scripts/package_release.py windows
```

Packages are written to `dist/release/`.

## Code map

| Location | Responsibility |
| --- | --- |
| `namioto/ui/` | Qt editor, dialogs, spectrum rendering and remote-control server |
| `namioto/ui/{midi_session,project_session,playback_ops,transcription_ops,lyrics_ops,sources_ops,mtc_ops}.py` | `MainWindow` domain mixins (see below) |
| `namioto/analysis/` | Spectrum, tempo, transcription, alignment, model downloads and devices |
| `namioto/lyrics.py` | The word a note sings, and how a text becomes one word per note |
| `namioto/document.py`, `project.py`, `midi.py` | Notes, project persistence and MIDI interchange |
| `namioto/settings.py`, `state.py` | Preferences and remembered UI/new-project values |
| `namioto/cli.py`, `ipc.py` | Headless tasks and remote-control client/protocol |
| `namioto/audio/` | Song playback: the phase vocoder, the transport and the `sounddevice` output |
| `tests/`, `scripts/` | Tests and developer tools |

Read module docstrings before changes. Keep Qt imports under `namioto/ui/`; core analysis,
project, MIDI and lyrics modules must remain usable without Qt. Note editing uses beats
internally; project files and MIDI use seconds. Keep conversions at the piano-roll boundary,
and keep each user gesture as one undo step.

`MainWindow` composes those seven domain mixins with `QMainWindow` via multiple inheritance. Each
mixin is a plain Python class: it never subclasses `QObject` and defines no `__init__` (state is
initialised on `MainWindow`), so MRO only resolves methods. `MainWindow` itself keeps construction,
Qt event overrides (`closeEvent`, `changeEvent`, drag/drop), menus, bindings and the methods whose
module-level names tests patch on `namioto.ui.app` (for example `MeterDialog`, `SongLoader`,
`SpectrumLoader` in `load_audio` and `TempoLoader`). Methods in a mixin call sibling methods through
`self`, and import dialog classes or helpers from their defining modules (patch those module paths
when replacing a dialog class in tests). `SongLoader` lives in `namioto/ui/song.py` and is re-exported
from `namioto.ui.app` for existing callers and `fake_loaders`.
