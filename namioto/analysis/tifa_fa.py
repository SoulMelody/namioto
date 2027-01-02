# SPDX-License-Identifier: AGPL-3.0-only
"""TiFA 1.0 ONNX forced alignment for Mandarin and Cantonese (no PyTorch).

Runs `tifa-1.0.onnx` from the OpenKara `word-timing-v1` model release (`thedavidweng/openkara-models`),
exported from OpenVPI's official `TIFA-1.0.zip` weights (same archive SHA-256 as upstream v1.0.0).
The graph takes a 48 kHz waveform and unpadded phoneme IDs and returns their cross cosine similarity
at 10 ms per frame; Namioto supplies G2P, Viterbi decoding and coarse-anchored windowing itself.

G2P uses `g2pflow` (`chinese-pinyin` / `yue-jyutping`) so context decides ordinary readings and rare
Hanzi are mapped through pinyin/jyutping. The toneless syllable tables and phoneme IDs are OpenVPI's
own tables (MIT, vendored in `namioto/analysis/_tifa_tables.py`), and the dynamic program is a Python
port of OpenKara's Viterbi decoder (`decodeSimilarity`, OpenKara AGPL-3.0 — equivalent to TiFA's official
Viterbi decoder with `skip_penalty=0.5`, group gaps restricted to syllable boundaries).

`onnxruntime` is imported lazily inside `load` only. Weights license: CC BY-NC-SA 4.0 (non-commercial,
share-alike); downloaded into the data directory on first use, never bundled.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
from collections.abc import Callable, Sequence

import numpy as np

from namioto import net
from namioto.analysis import _tifa_tables
from namioto.analysis.omniasr_aligner import Unit, match_units
from namioto.utils import data_dir

MODEL_NAME = "tifa-1.0.onnx"
MODEL_URL = "https://github.com/thedavidweng/openkara-models/releases/download/word-timing-v1/tifa-1.0.onnx"
MODEL_SIZE = 80_786_858
MODEL_SHA256 = "c157dee0bf02e273115dcfee4f4246247b3c0f3958f23aee5d8fba68a37bb9a1"
REVISION = MODEL_SHA256
ENV_MODEL = "NAMIOTO_TIFA_MODEL"

SAMPLE_RATE = 48000
TIMESTEP = 0.01  # hop 480 samples at 48 kHz
MIN_PHONE_ID = 3  # token 0 is padding/reserved; TIFA's zh/ and yue/ phones start at 80

SUPPORTED_LANGUAGES = ("Chinese", "Cantonese")
_LANGUAGE_TAGS = {"Chinese": "zh", "Cantonese": "yue"}
SPECIAL_LABELS = {"AP", "SP", "EP", "GS", "sil", "br", "pau"}
OBSTRUENT_INITIALS = frozenset({"b", "p", "d", "t", "g", "k", "j", "q", "x", "zh", "ch", "sh", "z", "c", "s", "f", "h"})
DEFAULT_SKIP_PENALTY = 0.5

# TiFA is an utterance-level aligner: feeding a window words that are not sung in that audio
# compresses them into instrumental passages. We anchor every word roughly (from OmniaSR's global
# pass, interpolated for missing characters) and only refine words inside their own time neighborhood.
PIPELINE_VERSION = 5
GROUP_SECONDS = 12.0
MAX_GROUP_WORDS = 36
CONTEXT_WORDS = 4
EDGE_PAD_SECONDS = 1.5
MIN_WORD_SECONDS = 0.08
MAX_TIFA_WORD_SECONDS = 4.0
ANCHOR_OVERLAP_SLACK = 2.0
MAX_FALLBACK_WIDTH = 2.5

MISSING_MESSAGE = "TiFA 1.0 ONNX checkpoint is missing or failed SHA-256 verification"

_VERIFIED: dict[str, tuple[int, int]] = {}
_PHONE_IDS: dict[str, int] | None = None


def supports(language: str) -> bool:
    """Whether `language` (UI name) is aligned by TiFA rather than OmniaSR."""
    return language in SUPPORTED_LANGUAGES


def model_dir() -> pathlib.Path:
    return data_dir("models", "tifa-1.0-onnx")


def _phone_ids() -> dict[str, int]:
    global _PHONE_IDS
    if _PHONE_IDS is None:
        _PHONE_IDS = {}
        for line in _tifa_tables.PHONES_TXT.splitlines():
            line = line.strip()
            if line:
                symbol, number = line.split("\t")
                _PHONE_IDS[symbol] = int(number)
    return _PHONE_IDS


def _model_file(candidate: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(candidate)
    return p / MODEL_NAME if p.is_dir() or p.suffix.lower() != ".onnx" else p


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified(path: pathlib.Path) -> bool:
    if not path.is_file():
        return False
    stat = path.stat()
    if stat.st_size != MODEL_SIZE:
        return False
    stamp = (stat.st_size, stat.st_mtime_ns)
    key = str(path.resolve())
    if _VERIFIED.get(key) != stamp:
        if _sha256_file(path) != MODEL_SHA256:
            return False
        _VERIFIED[key] = stamp
    return True


def resolve_model(
    explicit: str | pathlib.Path | None = None,
    *,
    download: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> pathlib.Path:
    """Verified `tifa-1.0.onnx` file path: explicit/env copy, cached copy, or downloaded release."""
    for candidate in (explicit, os.environ.get(ENV_MODEL) or None):
        if candidate is not None:
            target = _model_file(candidate)
            if not _verified(target):
                raise FileNotFoundError(f"{target} is missing or failed size/SHA-256 verification for TiFA ONNX")
            return target
    target = model_dir() / MODEL_NAME
    if _verified(target):
        return target
    if not download:
        raise FileNotFoundError(f"no TiFA ONNX model in {model_dir()}")
    target.parent.mkdir(parents=True, exist_ok=True)
    net.download_file(
        net.mirrored(MODEL_URL),
        target,
        fallback_url=MODEL_URL,
        expected_size=MODEL_SIZE,
        label=MODEL_NAME,
        progress=progress,
        open_url=net.opener(),
    )
    _VERIFIED.pop(str(target.resolve()), None)
    if not _verified(target):
        target.unlink(missing_ok=True)
        raise RuntimeError("Downloaded TiFA ONNX model failed its SHA-256 checksum")
    return target


def _session_device(device: str) -> str:
    from namioto.analysis import devices

    key = {"mps": "mlx", "xpu": "openvino", "": "cpu"}.get(device, device)
    try:
        return devices.get(key).key
    except ValueError:
        return "cpu"


def _ensure_tables() -> tuple[str, str]:
    """Write the two tiny syllable dictionaries to disk for g2pflow's file-based dictionaries."""
    table_dir = model_dir() / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in (("zh.txt", _tifa_tables.ZH_DICT_TXT), ("yue.txt", _tifa_tables.YUE_DICT_TXT)):
        target = table_dir / name
        text = content.encode("utf-8")
        if not target.is_file() or target.read_bytes() != text:
            target.write_bytes(text)
        paths.append(str(target))
    return paths[0], paths[1]


def _build_g2p():
    from g2pflow import G2PPipelineConfig, build_pipeline_from_config

    pinyin_dict, jyutping_dict = _ensure_tables()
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


def load(model_path: str | pathlib.Path, device: str = "cpu") -> dict:
    """Open the TiFA ONNX session, g2pflow pipeline and phone table."""
    from namioto.analysis import model_store

    source = _model_file(model_path)
    if not _verified(source):
        raise FileNotFoundError(MISSING_MESSAGE)
    provider = _session_device(device)
    try:
        session = model_store.session(source, provider)
    except Exception:
        if provider == "cpu":
            raise
        session = model_store.session(source, "cpu")
    inputs = session.get_inputs()
    wave_input = next((i.name for i in inputs if i.name == "waveform"), inputs[0].name)
    token_input = next((i.name for i in inputs if i.name != wave_input), inputs[1].name)
    ids = _phone_ids()
    return {
        "session": session,
        "model_path": source,
        "sample_rate": SAMPLE_RATE,
        "g2p": _build_g2p(),
        "phone_ids": ids,
        "id_to_phone": {tid: symbol.split("/", 1)[-1] for symbol, tid in ids.items()},
        "wave_input": wave_input,
        "token_input": token_input,
    }


def _encode_chunk(
    g2p, phone_ids: dict[str, int], text: str, lang_tag: str
) -> tuple[list[int], list[int], list[int], list[str]]:
    """G2P -> (token IDs, 1-based word owners, syllable group IDs, original labels).

    Picks the first fully encodable reading per word (cpp-pinyin's context-aware primary reading
    first). Words with no encodable phone path are omitted, matching `oov_handling="force"`.
    """
    gw = g2p.convert(text, languages=[lang_tag])
    tokens: list[int] = []
    word_ids: list[int] = []
    syl_ids: list[int] = []
    labels: list[str] = []
    syl_counter = 0
    for word in gw:
        chosen: list[list[int]] | None = None
        for reading in word.readings:
            for path in reading.paths:
                groups_tokens: list[list[int]] = []
                ok = True
                for group in path:
                    group_tokens = []
                    for phoneme in group.phonemes:
                        tid = phone_ids.get(phoneme if phoneme in phone_ids else f"{lang_tag}/{phoneme}")
                        if tid is None or tid < MIN_PHONE_ID:
                            ok = False
                            break
                        group_tokens.append(tid)
                    if not ok:
                        break
                    if group_tokens:
                        groups_tokens.append(group_tokens)
                if ok and groups_tokens:
                    chosen = groups_tokens
                    break
            if chosen is not None:
                break
        if not chosen:
            continue
        owner = len(labels) + 1
        labels.append(word.text)
        for group_tokens in chosen:
            syl_counter += 1
            tokens.extend(group_tokens)
            word_ids.extend([owner] * len(group_tokens))
            syl_ids.extend([syl_counter] * len(group_tokens))
    return tokens, word_ids, syl_ids, labels


def _decode_viterbi(
    sim: np.ndarray, syl_groups: Sequence[int], skip_penalty: float = DEFAULT_SKIP_PENALTY
) -> np.ndarray:
    """Max-sum path maximizing summed similarity minus `skip_penalty` per skipped token.

    Python port of OpenKara's `decodeSimilarity` (AGPL-3.0): `WAIT=0, EXIT=1, SKIP=2`; gaps are entered
    only at syllable-group boundaries (`syl_groups[i-1] != syl_groups[i]`). Returns `[N, 2]` frame spans.
    """
    frames, n_tokens = int(sim.shape[0]), int(sim.shape[1])
    out = np.zeros((n_tokens, 2), dtype=np.int64)
    if frames <= 0 or n_tokens <= 0:
        return out
    rows = np.asarray(sim[:frames, :n_tokens], dtype=np.float64).tolist()
    width = n_tokens + 1
    wait, exit_op, skip_op = 0, 1, 2
    neg = float("-inf")

    gap_back = [bytearray(width) for _ in range(frames + 1)]
    entered = [bytearray(n_tokens) for _ in range(frames + 1)]
    gap_before = [False] * width
    for i in range(1, n_tokens):
        gap_before[i] = syl_groups[i - 1] != syl_groups[i]

    gap = [0.0] * width
    token = [neg] * n_tokens
    back0 = gap_back[0]
    for i in range(n_tokens):
        gap[i + 1] = gap[i] - skip_penalty
        back0[i + 1] = skip_op

    for t in range(1, frames + 1):
        row = rows[t - 1]
        ng = [neg] * width
        nt = [neg] * n_tokens
        ent = entered[t]
        b_row = gap_back[t]
        for i in range(n_tokens):
            best = token[i]
            flag = 0
            if gap[i] > best:
                best, flag = gap[i], 1
            ent[i] = flag
            nt[i] = best + row[i]
        for i in range(width):
            if i == 0 or i == n_tokens or gap_before[i]:
                ng[i] = gap[i]
        for i in range(n_tokens):
            target = i + 1
            if nt[i] > ng[target]:
                ng[target] = nt[i]
                b_row[target] = exit_op
            skipped = ng[i] - skip_penalty
            if skipped > ng[target]:
                ng[target] = skipped
                b_row[target] = skip_op
        gap, token = ng, nt

    t, i = frames, n_tokens
    while t > 0 or i > 0:
        op = gap_back[t][i]
        if op == wait:
            t -= 1
        elif op == skip_op:
            i -= 1
            out[i, 0] = t
            out[i, 1] = t
        else:
            i -= 1
            end = t
            while not entered[t][i]:
                t -= 1
            t -= 1
            out[i, 0] = t
            out[i, 1] = end
    return out


def _run_similarity(model: dict, seg: np.ndarray, tokens: list[int]) -> np.ndarray:
    session = model["session"]
    feed = {
        model["wave_input"]: np.ascontiguousarray(seg[None], dtype=np.float32),
        model["token_input"]: np.asarray([tokens], dtype=np.float32),
    }
    try:
        sim = session.run(None, feed)[0]
    except Exception:
        from namioto.analysis import model_store

        cpu_session = model_store.session(model["model_path"], "cpu")
        model["session"] = cpu_session
        model["cpu_fallback"] = True
        inputs = cpu_session.get_inputs()
        wave_input = next((i.name for i in inputs if i.name == "waveform"), inputs[0].name)
        token_input = next((i.name for i in inputs if i.name != wave_input), inputs[1].name)
        model["wave_input"], model["token_input"] = wave_input, token_input
        sim = cpu_session.run(
            None,
            {
                wave_input: np.ascontiguousarray(seg[None], dtype=np.float32),
                token_input: np.asarray([tokens], dtype=np.float32),
            },
        )[0]
    return np.asarray(sim[0], dtype=np.float32)


def _align_chunk(model: dict, seg, text: str, lang_tag: str) -> list[tuple[str, float, float]]:
    """ONNX similarity -> Viterbi -> semantic word spans on `seg` (48 kHz mono float32)."""
    if not text.strip():
        return []
    seg = np.ascontiguousarray(seg, dtype=np.float32)
    if len(seg) == 0:
        return []
    tokens, w_ids, syl_ids, texts = _encode_chunk(model["g2p"], model["phone_ids"], text, lang_tag)
    if not tokens:
        return []
    similarity = _run_similarity(model, seg, tokens)
    n_len = min(len(tokens), similarity.shape[1] if similarity.ndim == 2 else 0)
    if n_len == 0:
        return []
    spans = _decode_viterbi(similarity, syl_ids[:n_len], DEFAULT_SKIP_PENALTY)

    # Same post-processing as OpenVPI's SaveTextGridCallback (skip_handling="omit"): drop zero-width
    # skipped phones before interval clamping and semantic-word aggregation.
    id_to_phone = model["id_to_phone"]
    phone_intervals: list[tuple[float, float, int, str]] = []
    for wid, tok, span in zip(w_ids[:n_len], tokens[:n_len], spans[:n_len].tolist(), strict=True):
        onset, offset = round(span[0] * TIMESTEP, 3), round(span[1] * TIMESTEP, 3)
        if onset >= offset:
            continue
        if phone_intervals and onset < phone_intervals[-1][1]:
            onset = phone_intervals[-1][1]
        if offset <= onset:
            offset = onset + 0.001
        phone_intervals.append((onset, offset, wid, id_to_phone.get(tok, "")))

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

    if language not in _LANGUAGE_TAGS:
        raise ValueError(f"TiFA does not support language {language!r}")
    if not words:
        return []
    lang_tag = _LANGUAGE_TAGS[language]
    sr = model["sample_rate"]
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
