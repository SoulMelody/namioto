# Using the editor

[README](../README.md) · [Lyrics](lyrics.md) · [CLI](cli.md)

## Projects and files

Use **Open** (`Ctrl+O`) to open audio or a `.nto` project. Opening audio asks for a project
location and analysis options, then creates the project. MIDI files are imported into an
open project, not opened as standalone projects.

- **Save**: `Ctrl+S`; **Save As**: `Ctrl+Shift+S`.
- **Export**: MIDI, or **File → Export LibreSVIP JSON…** for LibreSVIP's OpenSVIP `.json` (notes with
  lyrics, the F0 curve as pitch points, and the instrumental stem or loaded audio). Exporting does
  not replace saving the project.
- A `*` in the title means there are unsaved changes. Switching projects or closing asks
  before discarding them. An unnamed sketch closes without asking.

A `.nto` is a plain JSON file containing notes, lyrics, the audio path and project-specific
settings. Audio is referenced rather than copied; paths are relative when possible. A project
with missing audio still opens its notes and reports the missing recording.

Notes are saved in seconds. Changing BPM changes the grid without changing their timing.
View and volume changes are saved but do not mark the project as dirty.

## Spectrum

The spectrum displays energy across note bands C1–B7, from dark blue through green to red.
Analysis runs in the background, with progress in the status bar.

![Pitch spectrum](spectrum.png)

- **Gain** changes how much energy reaches full red.
- **Contrast** changes the balance between weak and strong energy.
- Audio channels, frame rate, FFT window and tuning are selected when opening audio.
- **Overtone highlight** marks the hovered pitch and its first overtones.

## Playback and tempo

Press `Space` to play or pause. **Audio** controls the recording volume; **MIDI** controls
note volume through an external synth. Without a recognised software MIDI synth, notes are
silent and the MIDI volume control is disabled. Its tooltip identifies the selected synth.

**Speed** ranges from 0.10× to 2.00× without changing pitch. The reset button returns to 1.00×.
Clicking a piano key or a pitch row auditions that pitch when a synth is available.

When stopped, pressing or dragging in the roll moves the playhead while editing. During
playback, roll edits do not seek: click the timeline ruler to seek instead.

Loading audio estimates tempo but does not apply it automatically. Accept or dismiss the
suggestion next to BPM; use the round arrow to estimate again. Right-click the BPM field
(or press `*` / `/` while it has focus) to double or halve it.

**Grid offset (ms)** moves the grid and snapping, not the audio or note timestamps.
**Time division** switches the axis between beats/bars and seconds.

## Editing notes

Choose **Pen** or **Select** to enter edit mode. Outside edit mode, the roll shows the spectrum
without notes and clicks move the playhead. Snap and quantize remain available in either mode.

| Action | Input |
| --- | --- |
| Draw | Pen: left-drag empty space |
| Move | Left-drag a note; a selection moves together |
| Resize | Drag an edge, or Shift-drag the left/right half |
| Select | Left-click a note |
| Add to selection | Ctrl-click |
| Box select | Select tool: drag empty space; Ctrl-drag with either tool |
| Select all | `Ctrl+A` |
| Delete | Right-click a note, or `Delete` / `Backspace` |
| Copy / paste | `Ctrl+C` / `Ctrl+V`; paste starts at the playhead |
| Cancel a drag | `Escape` |
| Pan | Middle-drag, scrollbars, or drag the timeline ruler |
| Zoom time | Ctrl-wheel |
| Zoom pitch | Ctrl-Shift-wheel |
| Scroll time / pitch | Wheel / Shift-wheel |

**Snap** sets the grid for drawing, moving and resizing. Moving preserves a note's offset
within its snap cell. **Quantize** moves starts and ends onto the grid: it affects selected
notes, or all notes when there is no selection, and skips locked channels. Resizing and
quantizing keep notes at least one snap cell long.

Paste aligns the first note to the grid and quantizes the spacing within the copied block.

## Pitch curve

Choose **Tools → Analyse Pitch (AstraF0)…**. The dialog starts with the source selected
in **View → Audio Sources**. For a single melody, choose a vocal or solo instrument stem.
AstraF0 estimates one pitch at a time. A dense mix can produce gaps or octave jumps.

Shift-drag the ruler to analyse a passage. Selected notes and A–B endpoints also define
a range, in that order of priority. Choose **Whole song** to replace the entire curve.
AstraF0 runs on ONNX Runtime (included in the `cpu`, `cuda`, `webgpu` and `directml` extras) and downloads its 4.3 MB FP32 weights on first use. Start with the default voicing
threshold of 0.06. Lower it to pick up quiet phrases or raise it to reject noise.

Click **Analyse** to preview the trace and the percentage of voiced frames. **Apply**
replaces the analysis and manual edits in the chosen range as one undo step. Cancelling
keeps the existing curve. **View → Pitch Curve** toggles the overlay. Hover over the
roll to read the pitch, cents and frequency at that time.

Choose **Edit → Edit Pitch Curve** or the curve button beside **Select**. You can
also draw on an empty project. Each gesture works on a 10 ms grid, independent of note snap.

| Gesture | Effect |
| --- | --- |
| Left-drag | Draw a continuous line, including fractional semitones |
| Right-drag | Erase the pitches in a time range |
| Shift + left-drag | Smooth the existing curve without bridging unvoiced gaps |
| Alt + left-drag | Restore the original analysis or remove manual additions |
| Escape | Cancel the current stroke |

Switch to **Pen** or **Select** to edit notes again. The `.nto` file saves both the
original trace and your edits in audio time. Tempo changes preserve alignment. This
visual guide leaves audio playback, MIDI notes, pitch bend and MIDI export unchanged.

## Chord track and key

Choose **Tools → Analyse Chords and Key…**. Use audible MIDI channels (excluding drum
channel 9) or the displayed audio spectrum. For a passage, Shift-drag on the ruler first.
The dialog also recognises selected notes and A–B endpoints. Choose **Whole song** to
ignore a selection.

Choose a beat, half-bar or bar interval and click **Analyse**. Short intervals follow
faster changes. A whole bar can group the notes of a broken chord. The optional bass
display uses slash notation such as `C/E`. Double-click a preview row to seek to it.

Review the ranked major and minor keys and choose which results to apply. Replacing
chords clears previous labels inside the chosen range, including gaps between detected
chords. A selection leaves the project key unchanged unless you check **Set project key**.
Applying the results takes one undo step. The suggestions depend on the pitches present
and can be ambiguous in sparse passages or across a change of key.

**View → Chord Track** opens the lane for manual editing. Double-click an empty space to
add a chord or a block to edit its symbol and beat boundaries. The first beat is 0.
Drag a block to move it, drag an edge to resize it, or press **Delete** to remove it.
**Escape** cancels a drag. Right-click a long chord and choose **Split chord here** to cut
it at the nearest snap point. Double-click the left heading to set or clear the project key.

Chord labels are annotations stored in the `.nto` project. MIDI export writes the project
key as the opening key signature and preserves later imported key changes.

## Velocity and controllers

Choose **Pen** or **Select** to open the lane under the roll. **View → Velocity and Controllers**
shows or hides it. Pick a channel in the lane or the channel sidebar.

- **Velocity** (1–127) and **Release velocity** (0–127) share the note starts. Drag across
  the bars to shape a phrase. With no selection the stroke affects the active channel.
  Select notes first to restrict the stroke, for example to one note of a chord.
- **Controller (CC)** offers all 128 controller numbers, including CC 1 modulation,
  CC 7 volume, CC 10 pan, CC 11 expression and CC 64 sustain. A dot (●) marks each
  controller that has events on this channel. CC 7 at the start sets the channel volume.
  The MIDI volume slider scales it during playback. **Pitch bend** ranges from −8192
  to 8191 with zero in the middle.
- Click to add a point or drag across empty space to draw a series of points at the snap
  interval. Hold `Alt` for free timing. Drag a handle to move a point. Right-click the
  handle or select it and press `Delete` to remove it.
- For an exact value, select notes or a controller point, enter the number and press
  **Apply** or `Enter`. Press `Escape` during a drag to cancel. Each stroke takes one undo
  step. Project saves and MIDI exports include the edits.

## MIDI channels and import

The layers button opens the channel sidebar. Click a card to make it the drawing channel;
double-click its name to rename it. Each card offers an instrument, lock, visibility and mute.
The context menu adds or deletes channels and sets channel volume. The final channel cannot
be deleted. Up to 16 MIDI channels are available, including percussion.

- **Lock** prevents editing.
- **Hide** changes drawing only; hidden notes still export.
- **Mute** silences playback.

MIDI import preserves the audio, view and snap grid. If notes already exist, choose **Replace**
or **Merge**. Merge lets you map incoming MIDI channels to existing or new channels. Unsupported
content, such as later tempo changes or unterminated notes, is counted in the status bar.

Export writes one track per channel at the project tempo. Channel names are project-only:
they are neither imported from nor exported to MIDI track names.

**WaveTone compatibility** is on by default. It removes WaveTone's leading bar on import
and adds it on export. Disable it for ordinary MIDI exchange with other tools.

## Transcription

The wand transcribes the whole recording. GAME inserts a vocal line on channel 0.
MuScriptor places instrument parts on new channels.

### Transcribe a passage

1. Choose the destination channel. Hold `Shift` and drag on the time ruler in either direction.
2. Right-click the ruler and choose **Transcribe Selection…**, or use **Tools → Transcribe Selection…**.
   With no ruler selection, the dialog uses the span of selected notes, then A and B, then
   five seconds from the playhead. You can edit both times in seconds before starting.
3. Choose GAME or MuScriptor. The default replaces the current channel inside the displayed
   interval. For separate MuScriptor parts, check **Add each instrument on a new channel**.
4. Click **Transcribe**. If the interval already contains notes on the target channel,
   confirm the replacement. Cancelled runs and empty results keep the project unchanged.

A note crossing an edge keeps its portion outside the selection. If both ends survive, the
first fragment keeps the lyric and the second gets a fresh ID. Controller events stay in place.
Quantization follows the project tempo map and grid offset. One undo restores the entire edit.

Right-click the ruler and choose **Clear time selection** to remove the highlight. In
**View → Audio Sources**, **Transcribe selection only** uses the ruler selection, selected
notes or A–B interval on the chosen source. You can turn off looping and keep using the two endpoints.

With **Separate first**, Namioto reads the passage from a cached full-length stem if one
exists. Otherwise it separates only the requested interval and caches those clips separately.

### Separate the source first

**Source → Separate first** splits the audio before transcribing and keeps only the stem the chosen
engine hears: the vocals for GAME, the instrumental for MuScriptor. A two-stem model supplies both;
`HTDemucs4` supplies four stems, and the instrumental is built by summing the ones that are not the
vocal. The separator is chosen in the same section, and the weights download on first use. Stems are
kept in the data directory and reused on the next run over the same recording; changing the audio
file makes them stale rather than wrong.

## Settings and remembered values

The gear opens Settings. Changes to interface language take effect on the next run.

![Settings window](settings.png)

| Page / option | Purpose |
| --- | --- |
| General | Language, auto-save and widget style |
| Devices | GPU backend and runtime availability |
| Tempo | Estimation algorithm; WaveTone is the default |
| WaveTone compatibility | Leading-bar handling for MIDI |
| Network | GitHub download mirror and HTTP proxy |
| Remote | Optional remote-control server |

Auto-save is off by default. When enabled, it saves the open project after editing stops and
when the window loses focus. **Apply** applies settings without closing; **Restore defaults**
resets them.

Project-specific analysis, display, playback and view values live in the `.nto`. Preferences
live in `~/.config/namioto/settings.json`; window state and new-project habits live in
`~/.config/namioto/state.json`. `$NAMIOTO_SETTINGS` and `$NAMIOTO_STATE` override those paths.
Opening a project does not overwrite new-project habits.

The GUI options `--channels`, `--t-num`, `--gain` and `--contrast` override values for one run
without updating preferences. For automated workflows, see the [CLI guide](cli.md).
