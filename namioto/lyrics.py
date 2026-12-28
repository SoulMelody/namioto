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


def split(text: str) -> list[str]:
    """One word per note: whitespace separates words, text without whitespace reads per character."""
    words = text.split()
    if len(words) <= 1:
        return [char for char in text if not char.isspace()]
    return words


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


def map_words_to_notes(
    note_ranges: Sequence[tuple[float, float]],
    word_ranges: Sequence[tuple[str, float, float]],
) -> dict[int, str]:
    """Match timed lyric words onto existing notes by maximum overlap, in monotone order.

    `note_ranges` are `(start, end)` in time order (transcribed note spans, left untouched by the
    caller); `word_ranges` are `(word, start, end)` in lyric order. Returns `{note_index: word}` in
    ascending note-index order with a monotone subsequence of the words, so pitch order and lyric
    order can never be permuted and a note never gets a word it does not overlap. Multiple notes
    under one syllable only give the word to the best-overlapping note; words landing in pauses
    between notes are left unassigned.
    """
    n_notes = len(note_ranges)
    ordered_words = list(word_ranges)
    n_words = len(ordered_words)
    if n_notes == 0 or n_words == 0:
        return {}

    # dp[j][i]: best total overlap aligning words[:j] to notes[:i]; choice: 0=skip note, 1=skip word, 2=pair
    prev_row = [0.0] * (n_notes + 1)
    choices: list[bytearray] = [bytearray(n_notes + 1)]
    for j in range(1, n_words + 1):
        _text, ls, le = ordered_words[j - 1]
        row = [0.0] * (n_notes + 1)
        pick = bytearray(n_notes + 1)
        for i in range(1, n_notes + 1):
            ns, ne = note_ranges[i - 1]
            overlap = min(le, ne) - max(ls, ns)
            best, kind = row[i - 1], 0  # skip this note
            if prev_row[i] > best:
                best, kind = prev_row[i], 1  # skip this word
            if overlap > 0 and prev_row[i - 1] + overlap >= best:
                best, kind = prev_row[i - 1] + overlap, 2
            row[i], pick[i] = best, kind
        prev_row = row
        choices.append(pick)

    assigned: dict[int, str] = {}
    i, j = n_notes, n_words
    while i > 0 and j > 0:
        kind = choices[j][i]
        if kind == 2:
            assigned[i - 1] = ordered_words[j - 1][0]
            i -= 1
            j -= 1
        elif kind == 1:
            j -= 1
        else:
            i -= 1
    return dict(sorted(assigned.items()))
