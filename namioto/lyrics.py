# SPDX-License-Identifier: AGPL-3.0-only
"""The word sung on a note, and how a text becomes one word per note.

A lyric lives on the note that sings it: `document.Note.lyric` is the whole of the model, so
nothing here keeps a second copy of the words. `split` turns a text into the words a note takes -
whitespace separates words, and text without whitespace is read one character at a time, which is
how Japanese lyrics are typed - and `distribute` puts them on the notes in the order they sound.
`join` reads them back for the window that edits them.

Qt-free.
"""

from __future__ import annotations

from collections.abc import Sequence

from namioto.document import Note


def split(text: str, mode: str = "auto") -> list[str]:
    """Split lyric text into units: `"characters"` one per character, `"whitespace"` by whitespace,
    `"auto"` (the legacy Lyrics window rule) per character when there is no inner whitespace.

    Pasted multi-line Chinese lyrics often mix lines without spaces and lines with spaces: `"auto"`
    would keep whole phrases as one unit, while `"characters"` puts one character on a unit.
    """
    if mode == "characters":
        return [char for char in text if not char.isspace()]
    words = text.split()
    if mode == "whitespace":
        return words
    if mode == "auto":
        return words if len(words) > 1 else [char for char in text if not char.isspace()]
    raise ValueError(f"unknown lyric split mode {mode!r}, expected 'characters' or 'whitespace'")


def distribute(notes: Sequence[Note], text: str) -> None:
    """Put one word on each note, in the order the notes sound; a note past the text keeps none."""
    words = split(text)
    for index, note in enumerate(notes):
        note.lyric = words[index] if index < len(words) else ""


def join(notes: Sequence[Note]) -> str:
    """The words the notes carry, in their order, as the text the lyrics window shows."""
    return " ".join(note.lyric for note in notes if note.lyric)


def has_lyrics(notes: Sequence[Note]) -> bool:
    return any(note.lyric for note in notes)


def interpolate_missing_spans(
    tokens: Sequence[str],
    spans: Sequence[tuple[float, float] | None],
    default_width: float = 0.2,
) -> list[tuple[str, float, float]]:
    """Timed `(word, start, end)` entries for lyric tokens, filling `None` spans by interpolation.

    Aligners drop out-of-vocabulary characters (e.g. rare Hanzi missing from OmniaSR's table) to
    `None`. Anchor-to-anchor intervals of placed words touch end-to-start (`prev.end == next.start`),
    so there is no literal gap between their ends: the singing of missing characters lies inside the
    window from the previous anchor's start to the next anchor's start. That window is split into
    `count + 1` parts, giving the previous word the first part (shrinking its tail so it does not
    hog the gap) and the missing words the rest; leading/trailing runs extend outwards from the
    nearest anchor. Pure punctuation tokens (`no alnum`) are excluded and never take a slot.
    """
    items = [(token, spans[index] if index < len(spans) else None) for index, token in enumerate(tokens)]
    keep = [index for index, (token, _span) in enumerate(items) if any(ch.isalnum() for ch in token)]
    filled: list[tuple[str, float, float] | None] = [None] * len(items)

    for i in keep:
        span = items[i][1]
        if span is not None:
            filled[i] = (items[i][0], float(span[0]), float(span[1]))

    pos = 0
    n_keep = len(keep)
    while pos < n_keep:
        i = keep[pos]
        if filled[i] is not None:
            pos += 1
            continue
        end = pos
        while end < n_keep and filled[keep[end]] is None:
            end += 1
        run_indices = [keep[k] for k in range(pos, end)]
        count = len(run_indices)
        prev_index = keep[pos - 1] if pos > 0 else None
        prev_span = items[prev_index][1] if prev_index is not None else None
        next_span = items[keep[end]][1] if end < n_keep else None
        if prev_span is not None and next_span is not None and prev_index is not None:
            anchor_start, next_start = float(prev_span[0]), float(next_span[0])
            if next_start - anchor_start >= 0.02:
                step = (next_start - anchor_start) / (count + 1)
                prev_filled = filled[prev_index]
                if prev_filled is not None:
                    filled[prev_index] = (prev_filled[0], prev_filled[1], anchor_start + step)
                for k, idx in enumerate(run_indices):
                    s = anchor_start + (k + 1) * step
                    filled[idx] = (items[idx][0], s, s + step)
            else:
                step = default_width
                base = max(0.0, (anchor_start + next_start) / 2 - count * step / 2)
                for k, idx in enumerate(run_indices):
                    s = base + k * step
                    filled[idx] = (items[idx][0], s, s + step)
        elif next_span is not None:
            width = max(default_width, min(0.5, float(next_span[1] - next_span[0])))
            boundary = float(next_span[0])
            for offset, idx in enumerate(reversed(run_indices), start=1):
                s = max(0.0, boundary - offset * width)
                filled[idx] = (items[idx][0], s, s + width)
        elif prev_span is not None:
            width = max(default_width, min(0.5, float(prev_span[1] - prev_span[0])))
            base = float(prev_span[1])
            for k, idx in enumerate(run_indices):
                s = base + k * width
                filled[idx] = (items[idx][0], s, s + width)
        pos = end

    return [entry for entry in filled if entry is not None]


def map_words_to_notes(
    note_ranges: Sequence[tuple[float, float]],
    word_ranges: Sequence[tuple[str, float, float]],
) -> dict[int, str]:
    """Match timed lyric syllables onto existing notes by onset time, in monotone order.

    Maximizing raw overlap puts a melisma syllable onto the longest mid-syllable pitch fragment
    instead of its onset note, and drops words that overlap less. Here a monotonic DP pairs each
    word's onset (`start`) with a note's onset at cost `abs(word_start - note_start)`; skipping an
    ornament/micro note is cheap, while skipping a word is expensive enough that a syllable with a
    real note nearby is never dropped — yet a syllable sitting far inside an instrumental pause is
    left unassigned rather than dragged onto the next phrase. Unassigned words are finally offered
    any free note left between their neighbors' mapped notes. Note times are never touched, and
    `{note_index: word}` keys are strictly ascending.
    """
    import statistics

    n_notes = len(note_ranges)
    ordered_words = list(word_ranges)
    n_words = len(ordered_words)
    if n_notes == 0 or n_words == 0:
        return {}

    durations = sorted(end - start for start, end in note_ranges if end > start)
    median_dur = statistics.median(durations) if durations else 1.0
    word_skip_cost = 2.5 * median_dur
    note_skip_cost = 0.3 * median_dur
    inf = float("inf")

    prev_row = [inf] * (n_notes + 1)
    prev_row[0] = 0.0
    for i in range(1, n_notes + 1):
        prev_row[i] = prev_row[i - 1] + note_skip_cost
    # choices[j][i]: 3 = pair word j-1 with note i-1, 1 = skip word j-1, 2 = skip note i-1
    choices: list[bytearray] = [bytearray([0] + [2] * n_notes)]
    for j in range(1, n_words + 1):
        ws = float(ordered_words[j - 1][1])
        row = [inf] * (n_notes + 1)
        row[0] = prev_row[0] + word_skip_cost
        pick = bytearray(n_notes + 1)
        pick[0] = 1
        for i in range(1, n_notes + 1):
            ns = float(note_ranges[i - 1][0])
            best, kind = row[i - 1] + note_skip_cost, 2
            if prev_row[i] + word_skip_cost < best - 1e-9:
                best, kind = prev_row[i] + word_skip_cost, 1
            pair_cost = prev_row[i - 1] + abs(ws - ns)
            if pair_cost < best - 1e-9:
                best, kind = pair_cost, 3
            row[i], pick[i] = best, kind
        prev_row = row
        choices.append(pick)

    word_to_note: dict[int, int] = {}
    i, j = n_notes, n_words
    while i > 0 or j > 0:
        kind = choices[j][i]
        if kind == 3:
            word_to_note[j - 1] = i - 1
            i -= 1
            j -= 1
        elif kind == 1:
            j -= 1
        else:
            i -= 1

    used = set(word_to_note.values())
    mapped_words = sorted(word_to_note)
    for word_index in range(n_words):
        if word_index in word_to_note or not any(ch.isalnum() for ch in ordered_words[word_index][0]):
            continue
        prev_note = -1
        next_note = n_notes
        for mapped in mapped_words:
            if mapped < word_index:
                prev_note = max(prev_note, word_to_note[mapped])
            elif mapped > word_index:
                next_note = min(next_note, word_to_note[mapped])
                break
        ws = float(ordered_words[word_index][1])
        free = [ni for ni in range(prev_note + 1, next_note) if ni not in used]
        if free:
            best_note = min(free, key=lambda ni: abs(float(note_ranges[ni][0]) - ws))
            word_to_note[word_index] = best_note
            used.add(best_note)

    assigned = {note_index: ordered_words[word_index][0] for word_index, note_index in word_to_note.items()}
    return dict(sorted(assigned.items()))
