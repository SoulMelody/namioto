# SPDX-License-Identifier: AGPL-3.0-only
"""TiFA 1.0 official PyTorch forced alignment for Mandarin and Cantonese.

Uses OpenVPI's official `TIFA-1.0.zip` weights (`model.pt`, verified by archive and file
SHA-256), loaded into OpenVPI's own PyTorch model (`inference/backend.py`, vendored
byte-for-byte from `openvpi/TIFA` tag `v1.0.1` under `namioto/analysis/_tifa_official/`,
MIT license included there). No third-party ONNX conversion and no VWA runtime needed.

G2P uses OpenVPI's official `g2pflow` package (`chinese-pinyin` / `yue-jyutping`), which
maps rare Hanzi through pinyin/jyutping instead of a fixed character vocabulary, so
characters like `嶙峋` are never dropped for missing a character-table entry.

`torch` is imported lazily inside functions only: the window and run-key code can read
this module without loading torch. Callers run this in a spawned worker process.

Weights license: CC BY-NC-SA 4.0 (non-commercial, share-alike). Weights are fetched from
the official OpenVPI GitHub release into the data directory on first use, never bundled.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import zipfile
from collections.abc import Sequence

from namioto.analysis.omniasr_aligner import Unit, match_units
from namioto.utils import data_dir

OFFICIAL_ZIP_URL = "https://github.com/openvpi/TIFA/releases/download/v1.0.0/TIFA-1.0.zip"
OFFICIAL_ZIP_SHA256 = "36595b2746f0d1183346fd448c7b99df9d7c51fd403bc45025438c3ebf439396"
MODEL_PT_SHA256 = "20a0bf2ed21dd2d7160bea76e1805db5365e0339739efd2ada50f83eec879057"
REVISION = MODEL_PT_SHA256

SUPPORTED_LANGUAGES = ("Chinese", "Cantonese")
_LANGUAGE_TAGS = {"Chinese": "zh", "Cantonese": "yue"}
SPECIAL_LABELS = {"AP", "SP", "EP", "GS", "sil", "br", "pau"}
GLOBAL_SYMBOLS = ("AP", "SP", "EP", "GS", "sil", "br", "pau")
STOP_SYMBOLS = ("SP", "sil", "pau")
DEFAULT_SKIP_PENALTY = 0.5

# TiFA is an utterance-level aligner: feeding a window words that are not sung in that audio
# compresses them into instrumental passages. We anchor every word roughly (from OmniaSR's global
# pass, interpolated for missing characters) and only refine words inside their own time neighborhood.
PIPELINE_VERSION = 4
# Unvoiced/obstruent initials have noisy friction without a clean pitch; pitch-tracked notes
# start closer to the following voiced phone (vowel / nasal / liquid) than to the friction.
OBSTRUENT_INITIALS = frozenset({"b", "p", "d", "t", "g", "k", "j", "q", "x", "zh", "ch", "sh", "z", "c", "s", "f", "h"})
GROUP_SECONDS = 12.0
MAX_GROUP_WORDS = 36
CONTEXT_WORDS = 4
EDGE_PAD_SECONDS = 1.5
MIN_WORD_SECONDS = 0.08
MAX_TIFA_WORD_SECONDS = 4.0
ANCHOR_OVERLAP_SLACK = 2.0
MAX_FALLBACK_WIDTH = 2.5

REQUIRED_FILES = (
    "model.pt",
    "config.yaml",
    "vocabulary.json",
    "dictionaries/ds-zh-pinyin-lite.txt",
    "dictionaries/jyutping_dict.txt",
)
EXPECTED_FILE_SHA256 = {
    "model.pt": "20a0bf2ed21dd2d7160bea76e1805db5365e0339739efd2ada50f83eec879057",
    "config.yaml": "30b0f4e6dccf63f737c276232bf223e8dd8658ba9af234be1ebdaa51e6178f42",
    "vocabulary.json": "b1e471955bcfcacc5552f586cff4adbd4bd7e0069ab59935f08a2bc29a485d35",
    "dictionaries/ds-zh-pinyin-lite.txt": "1d52f8c9c7821edf46bac484229c0695e93a37a9644c6ff6cfc5bc3b09a245ae",
    "dictionaries/jyutping_dict.txt": "21f6e62320b454a3fec292d227af14e2ba6ec81fe51f1894138227703975475a",
}
MISSING_MESSAGE = "TiFA official PyTorch checkpoint is incomplete or failed SHA-256 verification"

_VERIFIED_MODELS: dict[str, tuple[int, int]] = {}


def supports(language: str) -> bool:
    """Whether `language` (UI name) is aligned by TiFA rather than OmniaSR."""
    return language in SUPPORTED_LANGUAGES


def model_dir() -> pathlib.Path:
    return data_dir("models", "tifa-1.0-pytorch")


def _has_files(folder: pathlib.Path) -> bool:
    return all((folder / name).is_file() for name in REQUIRED_FILES)


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified(folder: pathlib.Path) -> bool:
    folder = folder.resolve()
    if not _has_files(folder):
        return False
    pt = folder / "model.pt"
    pt_stat = pt.stat()
    pt_stamp = (pt_stat.st_size, pt_stat.st_mtime_ns)
    key = str(folder)
    # Only the 159 MB model.pt gets a size/mtime cache; the small text/dictionary files are
    # re-hashed every time so rapid rewrites can never be masked by a stale stat stamp.
    if _VERIFIED_MODELS.get(key) != pt_stamp:
        if _sha256_file(pt) != EXPECTED_FILE_SHA256["model.pt"]:
            return False
        _VERIFIED_MODELS[key] = pt_stamp
    return all(
        _sha256_file(folder / rel) == EXPECTED_FILE_SHA256[rel]
        for rel in REQUIRED_FILES
        if rel != "model.pt"
    )


def resolve_model(explicit: str | pathlib.Path | None = None, *, progress=None) -> pathlib.Path:
    """Official checkpoint folder: verified existing folder, or fetched from OpenVPI's release.

    Downloaded zip is deleted in a `finally` block so the ~151 MB archive never lingers on disk.
    """
    from namioto import net

    chosen = explicit or os.environ.get("NAMIOTO_TIFA_MODEL")
    if chosen:
        target = pathlib.Path(chosen)
        if _verified(target):
            return target
        raise FileNotFoundError(f"{MISSING_MESSAGE}: {target}")

    target = model_dir()
    if _verified(target):
        return target
    target.mkdir(parents=True, exist_ok=True)
    zip_path = target.parent / f".{target.name}.official-download.zip"
    try:
        net.download_file(
            net.mirrored(OFFICIAL_ZIP_URL),
            zip_path,
            fallback_url=None,
            label="TIFA-1.0.zip",
            progress=progress,
            open_url=net.opener(),
        )
        if _sha256_file(zip_path) != OFFICIAL_ZIP_SHA256:
            raise RuntimeError("official TIFA-1.0.zip SHA-256 does not match the published release digest")
        with zipfile.ZipFile(zip_path) as archive:
            for rel in REQUIRED_FILES:
                dest = target / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open("TIFA-1.0/" + rel) as src, dest.open("wb") as out:
                    import shutil

                    shutil.copyfileobj(src, out)
    finally:
        zip_path.unlink(missing_ok=True)
    if not _verified(target):
        raise RuntimeError(MISSING_MESSAGE)
    return target


def _vendor_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent / "_tifa_official"


def _ensure_vendor_path() -> None:
    root = str(_vendor_root())
    if not sys.path or sys.path[0] != root:
        sys.path.insert(0, root)


def _build_g2p(folder: pathlib.Path):
    from g2pflow import G2PPipelineConfig, build_pipeline_from_config

    pinyin_dict = str(folder / "dictionaries" / "ds-zh-pinyin-lite.txt")
    jyutping_dict = str(folder / "dictionaries" / "jyutping_dict.txt")
    config = G2PPipelineConfig.model_validate(
        {
            "preprocessors": [{"id": "filter-punctuation"}, {"id": "strip-whitespace"}, {"id": "lowercase"}],
            "converters": [
                {"id": "chinese-pinyin", "kwargs": {"dict_path": pinyin_dict}},
                {"id": "yue-jyutping", "kwargs": {"dict_path": jyutping_dict}},
                {"id": "dictionary", "language": "zh", "kwargs": {"dict_path": pinyin_dict}},
                {"id": "dictionary", "language": "yue", "kwargs": {"dict_path": jyutping_dict}},
                {"id": "passthrough"},
            ],
        }
    )
    return build_pipeline_from_config(config)


def load(directory: str | pathlib.Path, device: str = "cpu") -> dict:
    """Load official `model.pt` into official `ForcedAlignmentInferenceModel` (no Lightning)."""
    try:
        import torch
        import yaml
    except ImportError as error:
        raise ImportError(f"PyTorch and PyYAML are required for TiFA PyTorch inference: {error}") from error
    import g2pflow  # noqa: F401

    _ensure_vendor_path()
    from inference.backend import ForcedAlignmentInferenceModel
    from lib.config.schema import ConfigurationScope, InferenceConfig, ModelConfig
    from lib.vocabulary import Vocabulary

    folder = pathlib.Path(directory)
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    model_config = ModelConfig.model_validate(cfg["model"], scope=ConfigurationScope.FA)
    inference_config = InferenceConfig.model_validate(cfg["inference"], scope=ConfigurationScope.FA)
    backend = ForcedAlignmentInferenceModel(model_config, inference_config)
    checkpoint = torch.load(str(folder / "model.pt"), map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    backend.load_state_dict(state_dict, strict=True)
    backend.eval()

    torch_device = "cuda" if str(device).startswith(("cuda", "gpu")) and torch.cuda.is_available() else "cpu"
    backend.to(torch_device)
    return {
        "torch": torch,
        "device": torch_device,
        "backend": backend,
        "vocab": Vocabulary.from_file(folder / "vocabulary.json"),
        "g2p": _build_g2p(folder),
    }


def _align_chunk(model: dict, seg, text: str, lang_tag: str) -> list[tuple[str, float, float]]:
    """Official backend flow: spectrogram -> score -> materialize_paths -> align (on `seg` audio)."""
    if not text.strip():
        return []
    torch = model["torch"]
    backend = model["backend"]
    device = model["device"]

    from lib.g2p_encoding import encode_paths
    from lib.path_traversal import materialize_paths

    gw = model["g2p"].convert(text, languages=[lang_tag])
    data, _lex, texts = encode_paths(
        gw,
        model["vocab"],
        "force",
        languages=[lang_tag],
        global_symbols=GLOBAL_SYMBOLS,
        stop_symbols=STOP_SYMBOLS,
    )
    if not data["paths"].any():
        return []

    wave = torch.from_numpy(seg).to(device)[None].float()
    dur = torch.tensor([len(seg) / backend.sample_rate], dtype=torch.float32).to(device)
    paths = torch.from_numpy(data["paths"][None].astype("int64")).to(device)
    words = torch.from_numpy(data["words"][None].astype("int64")).to(device)
    groups_in = torch.from_numpy(data["groups"][None].astype("int64")).to(device)
    cands = torch.from_numpy(data["candidates"][None].astype(bool)).to(device)

    with torch.inference_mode():
        spec = backend.spectrogram(wave, dur)
        scored = backend.score(spec, paths=paths, words=words, candidates=cands, unit="levenshtein")
        tokens, w_ids, grps = materialize_paths(paths, words, groups_in, scored.choices)
        result = backend.align(spec, tokens=tokens, groups=grps, unit="second", skip_penalty=DEFAULT_SKIP_PENALTY)

    n_len = int((tokens[0] != 0).sum().item())
    ws = w_ids[0, :n_len].tolist()
    spans = result.spans[0, :n_len].tolist()

    # Official SaveTextGridCallback with skip_handling="omit": drop zero-width skipped phones
    # before interval clamping and semantic-word aggregation.
    vocab = model["vocab"]
    phone_intervals: list[tuple[float, float, int, str]] = []
    for wid, tok, span in zip(ws, tokens[0, :n_len].tolist(), spans, strict=True):
        onset, offset = round(float(span[0]), 3), round(float(span[1]), 3)
        if onset >= offset:
            continue
        if phone_intervals and onset < phone_intervals[-1][1]:
            onset = phone_intervals[-1][1]
        if offset <= onset:
            offset = onset + 0.001
        symbols = vocab.decode(tok)
        symbol = symbols[-1].split("/")[-1] if symbols else ""
        phone_intervals.append((onset, offset, wid, symbol))

    out: list[tuple[str, float, float]] = []
    intervals: list[tuple[float, float]] = []
    i = 0
    while i < len(phone_intervals):
        owner = phone_intervals[i][2]
        j = i + 1
        while j < len(phone_intervals) and phone_intervals[j][2] == owner:
            j += 1
        onset = phone_intervals[i][0]
        offset = phone_intervals[j - 1][1]
        if intervals and onset < intervals[-1][1]:
            onset = intervals[-1][1]
        if offset <= onset:
            offset = onset + 0.001
        intervals.append((onset, offset))
        label = texts[owner - 1] if 0 <= owner - 1 < len(texts) else ""
        if label and label not in SPECIAL_LABELS:
            start = onset
            if phone_intervals[i][3] in OBSTRUENT_INITIALS:
                for m in range(i + 1, j):
                    if phone_intervals[m][3] not in OBSTRUENT_INITIALS:
                        start = max(start, phone_intervals[m][0])
                        break
            start = min(start, offset - 0.001)
            out.append((label, max(0.0, start), max(0.0, offset)))
        i = j
    return out


def _is_word_token(token: str) -> bool:
    return any(ch.isalnum() for ch in token)


def _rough_anchors(
    coarse: Sequence[tuple[float, float] | None], words: Sequence[str], duration: float
) -> list[tuple[float, float] | None]:
    """One monotonic rough `(start, end)` per real word: known spans kept, gaps linearly interpolated.

    Leading/trailing gaps extrapolate from the nearest known anchor; if nothing was anchored at all,
    fall back to an even spread over the audio duration. Pure punctuation gets `None`.
    """
    n = len(words)
    result: list[tuple[float, float] | None] = [None] * n
    known = [
        i
        for i in range(min(n, len(coarse)))
        if _is_word_token(words[i]) and coarse[i] is not None and coarse[i][1] > coarse[i][0]
    ]
    if not known:
        step = duration / max(1, n + 1)
        for i in range(n):
            if _is_word_token(words[i]):
                result[i] = (i * step, (i + 0.8) * step)
        return result

    first = known[0]
    s0, e0 = coarse[first][0], coarse[first][1]
    lead_step = max(0.1, min(0.5, e0 - s0))
    for offset, i in enumerate(range(first - 1, -1, -1), start=1):
        if not _is_word_token(words[i]):
            continue
        end = max(0.0, s0 - offset * lead_step)
        result[i] = (end - lead_step * 0.8, end + 0.01)

    for i in known:
        start = float(coarse[i][0])
        end = min(float(coarse[i][1]), start + MAX_FALLBACK_WIDTH)
        result[i] = (start, end)

    for prev, nxt in zip(known, known[1:], strict=False):
        ps, pe = result[prev]
        ns, ne = result[nxt]
        gap_count = nxt - prev - 1
        if gap_count <= 0:
            continue
        for k in range(1, gap_count + 1):
            idx = prev + k
            if not _is_word_token(words[idx]):
                continue
            f = k / (gap_count + 1)
            s = ps + (ns - ps) * f
            e = pe + (ne - pe) * f
            result[idx] = (s, max(e, s + 0.05))

    last = known[-1]
    ls, le = result[last]
    last_step = max(0.1, min(0.5, le - ls))
    for offset, i in enumerate(range(last + 1, n), start=1):
        if not _is_word_token(words[i]):
            continue
        start = min(duration, ls + offset * last_step)
        result[i] = (start, min(duration, start + last_step * 0.8))
    return result


def _word_groups(anchors: Sequence[tuple[float, float] | None]) -> list[tuple[int, int]]:
    """Disjoint half-open word index slices `[lo, hi)` of roughly `GROUP_SECONDS` each."""
    groups: list[tuple[int, int]] = []
    n = len(anchors)
    i = 0
    while i < n:
        j = i + 1
        first = anchors[i]
        while j < n and (j - i) < MAX_GROUP_WORDS:
            cur = anchors[j]
            if first is not None and cur is not None and cur[0] - first[0] > GROUP_SECONDS:
                break
            j += 1
        groups.append((i, j))
        i = j
    return groups


def align_song(
    model: dict,
    audio,
    words: Sequence[str],
    language: str,
    queue=None,
    anchors: Sequence[tuple[float, float] | None] | None = None,
) -> list[tuple[float, float] | None]:
    """Coarse-anchored local TiFA refinement returning one span (or None) per input word.

    Core word groups are disjoint, but each TiFA window is given `CONTEXT_WORDS` neighbor words on
    both sides and audio spanning those context words plus `EDGE_PAD_SECONDS` — so a core word never
    sits at the text or audio edge (where it would be squished or drift into neighboring phrases).
    Only core words are reported; context words are discarded. TiFA spans are accepted only when
    their width is plausible and they intersect the word's rough anchor neighborhood; rejected
    words keep their (width-capped) rough anchor span.
    """
    import librosa
    import numpy as np

    if language not in _LANGUAGE_TAGS:
        raise ValueError(f"TiFA does not support language {language!r}")
    if not words:
        return []
    lang_tag = _LANGUAGE_TAGS[language]
    sr = model["backend"].sample_rate
    if isinstance(audio, np.ndarray):
        wav = np.asarray(audio, dtype=np.float32)
    else:
        wav = librosa.load(str(audio), sr=sr, mono=True)[0]
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    duration = len(wav) / float(sr)
    coarse = list(anchors) if anchors is not None else [None] * len(words)
    rough = _rough_anchors(coarse, words, duration)
    groups = _word_groups(rough)
    spans: list[tuple[float, float] | None] = [None] * len(words)

    for group_index, (w_lo, w_hi) in enumerate(groups):
        ctx_lo = max(0, w_lo - CONTEXT_WORDS)
        ctx_hi = min(len(words), w_hi + CONTEXT_WORDS)
        ctx_words = list(words[ctx_lo:ctx_hi])
        ctx_anchors = [span for span in rough[ctx_lo:ctx_hi] if span is not None]
        if ctx_anchors:
            slice_start = max(0.0, ctx_anchors[0][0] - EDGE_PAD_SECONDS)
            slice_end = min(duration, ctx_anchors[-1][1] + EDGE_PAD_SECONDS)
            seg = wav[int(slice_start * sr) : int(slice_end * sr)]
            found = _align_chunk(model, seg, " ".join(ctx_words), lang_tag)
            units = [Unit(text, start + slice_start, end + slice_start) for text, start, end in found]
            matched = match_units(units, ctx_words)[w_lo - ctx_lo : w_hi - ctx_lo]
            for offset, span in enumerate(matched):
                idx = w_lo + offset
                target = rough[idx]
                chosen: tuple[float, float] | None = None
                if span is not None and target is not None:
                    width = span[1] - span[0]
                    overlaps_anchor = (
                        span[1] >= target[0] - ANCHOR_OVERLAP_SLACK and span[0] <= target[1] + ANCHOR_OVERLAP_SLACK
                    )
                    if MIN_WORD_SECONDS <= width <= MAX_TIFA_WORD_SECONDS and overlaps_anchor:
                        chosen = (max(0.0, float(span[0])), min(duration, float(span[1])))
                if chosen is None and target is not None:
                    chosen = (max(0.0, float(target[0])), min(duration, float(target[1])))
                spans[idx] = chosen if chosen and chosen[1] > chosen[0] else None
        if queue is not None:
            queue.put(("progress", "chunks", group_index + 1, len(groups)))

    last_start = 0.0
    for i, span in enumerate(spans):
        if span is None:
            continue
        start, end = span
        if start < last_start:
            start = last_start
            end = max(end, min(duration, start + 0.05))
        last_start = start
        spans[i] = (start, max(start + 1e-3, end))
    return spans
