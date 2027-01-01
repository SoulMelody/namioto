# SPDX-License-Identifier: AGPL-3.0-only
"""AstraF0 inference in cancellable, overlapping windows, indexed on the source clock."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from namioto.analysis.transcription import normalise_time_range
from namioto.pitch_curve import FPS, Sample

_CHUNK = 16 * FPS
_CONTEXT = 3 * FPS  # AstraF0 uses 296 frames on each side of an internal chunk


def analyse_pitch(
    path: str | Path,
    span: tuple[float, float] | None = None,
    *,
    threshold: float = 0.06,
    a4: float = 440.0,
    device: str = "cpu",
    progress: Callable[[int], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[int, list[Sample]] | None:
    """Return the first global frame and its samples. Never return a partial run on cancellation."""
    import soundfile as sf

    span = normalise_time_range(span)
    if cancelled():
        return None
    with sf.SoundFile(path) as audio:
        rate = audio.samplerate
        # Frame i is centred on i / FPS. Never let a model's extra endpoint cross the selection.
        first = math.ceil(span[0] * FPS - 1e-9) if span else 0
        end = (audio.frames * FPS + rate - 1) // rate
        if span:
            end = min(end, math.ceil(span[1] * FPS - 1e-9))
        if end <= first:
            raise ValueError("No audio frames in this range")
        try:
            import torch
            from astraf0 import AstraF0
        except ImportError as exc:
            raise RuntimeError("AstraF0 requires namioto[cpu], namioto[cuda] or namioto[webgpu]") from exc

        from namioto.analysis import devices

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        model = AstraF0().to(devices.torch_target(device))
        values: list[Sample] = []
        for i in range(first, end, _CHUNK):
            if cancelled():
                return None
            stop = min(i + _CHUNK, end)
            # Align the left context with the model's four-frame downsampling grid.
            left = max(0, i - _CONTEXT) // 4 * 4
            start_sample = round(left * rate / FPS)
            stop_sample = min(audio.frames, round((stop + _CONTEXT) * rate / FPS))
            audio.seek(start_sample)
            samples = audio.read(stop_sample - start_sample, dtype="float32", always_2d=True)
            if len(samples) < stop_sample - start_sample:
                # MP3 headers can count a trailing MPEG frame that the decoder drops.
                actual_end = left + (len(samples) * FPS + rate - 1) // rate
                end = min(end, actual_end)
                stop = min(stop, end)
                if stop <= i:
                    if not values:
                        raise ValueError("No audio frames in this range")
                    if progress:
                        progress(100)
                    break
            mono = torch.from_numpy(samples.mean(axis=1))
            hz, _ = model(mono, rate, threshold=threshold)
            part = hz[i - left : stop - left].tolist()
            if len(part) != stop - i:
                raise ValueError("Incomplete AstraF0 output")
            for f in part:
                pitch = 69 + 12 * math.log2(f / a4) if f > 0 else -1
                values.append(round(pitch, 5) if 0 <= pitch <= 127 else None)
            if progress:
                progress((stop - first) * 100 // (end - first))
            if stop == end:
                break
        return None if cancelled() else (first, values)
