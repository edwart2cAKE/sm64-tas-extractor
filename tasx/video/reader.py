"""Decode videos with PyAV. Frames always carry their presentation timestamp
(seconds); frame indices are never used for timing (VFR-safe, PLAN.md 2.2)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


def _av():
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise SystemExit("video support needs PyAV: .venv/bin/pip install av opencv-python-headless") from e
    return av


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    frames: int          # container's frame count (0 if unknown)
    fps: float           # average frame rate reported by the container
    duration: float      # seconds (0 if unknown)
    codec: str


def probe(path: "str | Path") -> VideoInfo:
    av = _av()
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 0.0
        dur = float(s.duration * s.time_base) if s.duration else (c.duration or 0) / 1e6
        return VideoInfo(str(path), s.codec_context.width, s.codec_context.height, int(s.frames or 0),
                         fps, dur, s.codec_context.name)


def iter_frames(path: "str | Path", every: int = 1, only: Optional[set] = None
                ) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield ``(index, pts_seconds, rgb uint8 (H, W, 3))``. ``every`` keeps every
    n-th decoded frame, ``only`` keeps the given indices (decoding continues
    through the others, which is cheap next to the RGB conversion)."""
    if only is not None and not only:
        return                                  # asked for no frames
    av = _av()
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        last = max(only) if only else -1
        for i, fr in enumerate(c.decode(s)):
            if only is not None:
                if i not in only:
                    if i > last:
                        break
                    continue
            elif i % every:
                continue
            t = float(fr.pts * fr.time_base) if fr.pts is not None else float(fr.time or 0.0)
            yield i, t, fr.to_ndarray(format="rgb24")


def read_pts(path: "str | Path") -> np.ndarray:
    """Presentation timestamps of every frame, in decode order (no RGB conversion)."""
    av = _av()
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for fr in c.decode(s):
            out.append(float(fr.pts * fr.time_base))
    return np.array(out)
