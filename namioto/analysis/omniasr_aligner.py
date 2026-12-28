# SPDX-License-Identifier: AGPL-3.0-only
"""CTC forced alignment with OmniaSR CTC-300M (ONNX) and a NumPy Viterbi trellis.

Runs Meta's Omnilingual ASR CTC-300M v2 converted to `Wav2Vec2ForCTC` and shipped as ONNX by
`SajayR/omniasr-ctc-300m-forced-aligner` (Apache-2.0). Input is raw 16 kHz mono waveform; output
logits are over a 10,288-entry character vocabulary at one frame per 20 ms.

Unlike an LLM timestamp regressor, CTC forced alignment finds one monotonic path through the
character sequence, so it does not drop runs of words to `None`. CTC emits sharp character peaks,
so this module uses each unit's first peak frame as its onset anchor and the next unit's anchor
as its end (rather than the 20 ms pulse width or subtitle blank-gap padding).

Text cleanup, 30 s windowing with 2 s context, and the Viterbi recursion follow the Apache-2.0
reference `scripts/aligner.py` from Cis Labs (`github.com/Cis-Labs-Hub/forced-aligner`), rewritten
on NumPy and ONNX Runtime without `torch` or `torchaudio`.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from namioto.analysis.qwen_checkpoint import MISSING as MISSING
from namioto.analysis.qwen_checkpoint import Checkpoint

CHECKPOINT = Checkpoint(
    repo="SajayR/omniasr-ctc-300m-forced-aligner",
    revision="3bf7ccf2e5215a7ae70e3d64442732c6cbdde945",
    files=("config.json", "vocab.json", "onnx/model.onnx"),
    directory="omniasr-ctc-300m-onnx",
    modelscope_fallback=False,
)
MODEL = CHECKPOINT.repo
REVISION = CHECKPOINT.revision
SAMPLE_RATE = 16000
FRAME_RATIO = 320  # samples per logit frame: 20 ms
WINDOW_S = 30
CONTEXT_S = 2
MAX_SECONDS = 1200.0

_LANG_CODES = {
    "Chinese": "chi",
    "Cantonese": "yue",
    "Japanese": "jpn",
    "Korean": "kor",
    "English": "eng",
    "French": "fra",
    "German": "deu",
    "Italian": "ita",
    "Portuguese": "por",
    "Russian": "rus",
    "Spanish": "spa",
}
_APOSTROPHES = {"’", "‘", "‛", "ʼ"}
_HYPHENS = {"‐", "‑"}
LANGUAGES = (
    "Chinese",
    "Japanese",
    "English",
    "Cantonese",
    "Korean",
    "French",
    "German",
    "Italian",
    "Portuguese",
    "Russian",
    "Spanish",
)
MAX_SKIP = 2


class Unit(NamedTuple):
    """One timed unit of text returned by the aligner."""

    text: str
    start: float
    end: float


@dataclass
class _Token:
    text: str
    space_before: bool
    ids: list[int] = field(default_factory=list)


def model_dir() -> pathlib.Path:
    return CHECKPOINT.model_dir()


def is_installed(directory: pathlib.Path | None = None) -> bool:
    return CHECKPOINT.is_installed(directory)


def resolve_model(
    explicit: str | pathlib.Path | None = None,
    *,
    download: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> pathlib.Path:
    return CHECKPOINT.resolve(explicit, download=download, progress=progress)


def load(directory: str | pathlib.Path, device: str = "cpu") -> dict:
    """Open the single CTC ONNX session and its character vocabulary."""
    from namioto.analysis import model_store

    target = pathlib.Path(directory)
    CHECKPOINT.whole(target)
    try:
        import onnxruntime  # noqa: F401
    except ImportError as error:
        raise ModuleNotFoundError(MISSING) from error
    vocab_raw = json.loads((target / "vocab.json").read_text(encoding="utf-8"))
    vocab = {str(k).lower(): int(v) for k, v in vocab_raw.items()}
    return {
        "session": model_store.session(target / "onnx/model.onnx", device),
        "vocab": vocab,
        "blank": vocab["<pad>"],
        "sep": vocab["|"],
        "ratio": FRAME_RATIO,
    }


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


def _is_cjk(ch: str) -> bool:
    name = unicodedata.name(ch, "")
    return name.startswith(("CJK UNIFIED", "CJK COMPATIBILITY IDEOGRAPH", "HIRAGANA", "KATAKANA", "HANGUL SYLLABLE"))


def normalize_chars(token: str) -> str:
    """NFKC, lowercase, drop punctuation/format marks; keep internal apostrophes and hyphens."""
    s = unicodedata.normalize("NFKC", token).lower()
    out: list[str] = []
    for i, ch in enumerate(s):
        if ch in _APOSTROPHES:
            ch = "'"
        elif ch in _HYPHENS:
            ch = "-"
        if unicodedata.category(ch)[0] in "CZ":
            continue
        if ch in "'-":
            if 0 < i < len(s) - 1 and s[i - 1].isalnum() and s[i + 1].isalnum():
                out.append(ch)
            continue
        if _is_punct(ch):
            continue
        out.append(ch)
    return "".join(out)


def split_units(text: str) -> list[_Token]:
    """Character granularity: CJK characters stand alone, Latin/digit runs stay together."""
    units: list[_Token] = []
    for m in re.finditer(r"\S+", text):
        space = m.start() > 0
        buf = ""
        for ch in m.group(0):
            if _is_cjk(ch) or _is_punct(ch):
                if buf:
                    units.append(_Token(buf, space))
                    space, buf = False, ""
                units.append(_Token(ch, space))
                space = False
            elif unicodedata.category(ch).startswith("M") and not buf and units:
                units[-1].text += ch
            else:
                buf += ch
        if buf:
            units.append(_Token(buf, space))
    return units


def tokenize(text: str, vocab: dict[str, int]) -> list[_Token]:
    """Map words/characters to vocabulary ids; pure punctuation and out-of-vocab tokens drop out."""
    blank, sep = vocab["<pad>"], vocab["|"]
    with_ids: list[_Token] = []
    for u in split_units(text):
        clean = normalize_chars(u.text)
        ids: list[int] = []
        for ch in clean:
            tid = vocab.get(ch)
            if tid is not None and tid not in (blank, sep):
                ids.append(tid)
        if ids:
            with_ids.append(_Token(clean, u.space_before, ids))
    return with_ids


def forced_align_numpy(lp: np.ndarray, targets: list[int], blank: int = 0) -> np.ndarray:
    """Best CTC frame path for `targets` through log-probs `lp` (T, C); numpy port of torchaudio."""
    T = lp.shape[0]
    S = 2 * len(targets) + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = targets
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    neg = np.float32(-1e30)
    alpha = np.full(S, neg, dtype=np.float32)
    alpha[0] = lp[0, ext[0]]
    alpha[1] = lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)
    cand = np.empty((3, S), dtype=np.float32)
    for t in range(1, T):
        cand[0] = alpha
        cand[1, 0], cand[1, 1:] = neg, alpha[:-1]
        cand[2, :2], cand[2, 2:] = neg, alpha[:-2]
        cand[2, ~skip] = neg
        choice = cand.argmax(0)
        alpha = cand[choice, np.arange(S)] + lp[t, ext]
        back[t] = choice
    s = S - 1 if alpha[S - 1] > alpha[S - 2] else S - 2
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = ext[s]
        s -= int(back[t, s])
    return path


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    mx = x.max(axis=-1, keepdims=True)
    return x - mx - np.log(np.exp(x - mx).sum(axis=-1, keepdims=True))


def emissions(model: dict, wav: np.ndarray, columns: list[int]) -> np.ndarray:
    """Log-probs over `columns` computed in 30 s windows with 2 s context (flat memory)."""
    sess = model["session"]
    input_name = sess.get_inputs()[0].name
    ratio = model["ratio"]
    window, context = WINDOW_S * SAMPLE_RATE, CONTEXT_S * SAMPLE_RATE
    cf, wf = context // ratio, window // ratio
    idx = np.asarray(columns, dtype=np.int64)
    x = np.asarray(wav, dtype=np.float32)
    if x.size < window:
        logits = sess.run(None, {input_name: x[None].astype(np.float32)})[0][0]
        return log_softmax(logits)[:, idx]
    extension = math.ceil(x.size / window) * window - x.size
    padded = np.pad(x, (context, context + extension))
    chunks = np.lib.stride_tricks.sliding_window_view(padded, window + 2 * context)[::window]
    out = []
    for chunk in chunks:
        logits = sess.run(None, {input_name: np.ascontiguousarray(chunk)[None]})[0][0]
        out.append(log_softmax(logits)[cf : cf + wf][:, idx])
    em = np.concatenate(out, axis=0)
    trim = extension // ratio
    return em[:-trim] if trim > 0 else em


def align(model: dict, audio, text: str, language: str) -> list[Unit]:
    """Forced-align `text` to `audio` (16 kHz mono wav or numpy array); returns per-unit intervals."""
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}, expected one of {', '.join(LANGUAGES)}")
    if not text.strip():
        return []
    import librosa

    wav = (
        np.asarray(audio, dtype=np.float32)
        if isinstance(audio, np.ndarray)
        else librosa.load(str(audio), sr=SAMPLE_RATE, mono=True)[0]
    )
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    total_s = wav.size / float(SAMPLE_RATE)
    units = tokenize(text, model["vocab"])
    if not units:
        return []
    blank, sep = model["blank"], model["sep"]
    targets, owner = [], []
    for n, u in enumerate(units):
        if n > 0 and u.space_before:
            targets.append(sep)
            owner.append(-1)
        targets.extend(u.ids)
        owner.extend([n] * len(u.ids))
    columns = [blank] + sorted(set(targets) - {blank})
    col = {c: i for i, c in enumerate(columns)}
    star = len(columns)
    tgt = [star] + [col[t] for t in targets] + [star]
    owner = [-1] + owner + [-1]

    em = emissions(model, wav, columns)
    em = np.concatenate([em, np.zeros((em.shape[0], 1), dtype=np.float32)], axis=1)
    T = em.shape[0]
    repeats = sum(1 for a, b in zip(tgt, tgt[1:], strict=False) if a == b)
    if len(tgt) + repeats > T:
        raise ValueError(f"transcript is too long for this audio window ({len(tgt)} characters for {T * 0.02:.1f} s)")
    path = forced_align_numpy(em, tgt, blank=blank)

    # non-blank segments map in order onto target tokens; `<star>` and blank stay skipped
    segs: list[tuple[int, int, int]] = []
    k, t = 0, 0
    while t < T:
        t2 = t
        while t2 + 1 < T and path[t2 + 1] == path[t]:
            t2 += 1
        if path[t] != blank:
            segs.append((k, t, t2))
            k += 1
        t = t2 + 1

    frame_s = model["ratio"] / float(SAMPLE_RATE)
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for ti, a, b in segs:
        ui = owner[ti] if ti < len(owner) else -1
        if ui < 0:
            continue
        first.setdefault(ui, a)
        last[ui] = b

    starts = [first[i] * frame_s for i in range(len(units))]
    out: list[Unit] = []
    for i, u in enumerate(units):
        s = starts[i]
        if i + 1 < len(starts):
            e = starts[i + 1]
        else:
            natural_end = (last.get(i, int(round(s / frame_s))) + 1) * frame_s
            e = min(total_s, max(s + 0.08, natural_end))
        out.append(Unit(u.text, round(s, 3), round(max(s + frame_s, e), 3)))
    return out


def normalize(text: str) -> str:
    """Lowercase letters and digits only, forms folded and punctuation dropped (matches tokenize)."""
    return "".join(char for char in unicodedata.normalize("NFKC", text) if char.isalnum()).lower()


def match_units(units: Sequence[Unit], words: Sequence[str]) -> list[tuple[float, float] | None]:
    """The span each word occupies across the aligner's character units, or None when not read."""
    stream: list[tuple[str, float, float]] = [
        (char, unit.start, unit.end) for unit in units for char in normalize(unit.text)
    ]
    spans: list[tuple[float, float] | None] = []
    cursor = 0
    for word in words:
        wanted = normalize(word)
        if not wanted:
            spans.append(None)
            continue
        found = _find(stream, cursor, wanted)
        if found is None:
            spans.append(None)
            continue
        start_index, end_index = found
        spans.append((stream[start_index][1], stream[end_index][2]))
        cursor = end_index + 1
    return spans


def _find(stream: Sequence[tuple[str, float, float]], cursor: int, wanted: str) -> tuple[int, int] | None:
    first = cursor
    limit = min(len(stream) - len(wanted), cursor + MAX_SKIP)
    for start in range(first, limit + 1):
        if all(stream[start + offset][0] == char for offset, char in enumerate(wanted)):
            return start, start + len(wanted) - 1
    return None
