"""Write lossless RGB video (H.264 RGB with qp 0, or FFV1, in Matroska) with one frame per VI."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

from .reader import _av


class VideoWriter:
    """``VideoWriter(path, fps=60)``; ``write(rgb)`` appends a frame with pts = index.
    Both ``libx264rgb`` (qp 0, the default: ~10x smaller) and ``ffv1`` are
    bit-exact for 8-bit RGB."""

    def __init__(self, path: "str | Path", fps: int = 60, codec: str = "libx264rgb"):
        av = _av()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.c = av.open(str(self.path), "w")
        opts = {"qp": "0", "preset": "veryfast"} if codec == "libx264rgb" else {}
        self.s = self.c.add_stream(codec, rate=fps, options=opts)
        self.s.codec_context.time_base = Fraction(1, fps)
        self.s.pix_fmt = {"ffv1": "bgr0", "libx264rgb": "rgb24"}.get(codec, "yuv444p")
        self.tb = Fraction(1, fps)
        self.n = 0
        self._av = av

    def write(self, rgb: np.ndarray, pts: "int | None" = None) -> None:
        """Append a frame. ``pts`` (in 1/fps units) defaults to the frame count;
        pass it explicitly to leave a gap (a dropped frame) without shifting the
        timestamps of the frames after it."""
        if self.n == 0:
            self.s.width, self.s.height = rgb.shape[1], rgb.shape[0]
        fr = self._av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        fr.pts = self.n if pts is None else int(pts)
        fr.time_base = self.tb
        for p in self.s.encode(fr):
            self.c.mux(p)
        self.n += 1

    def close(self) -> None:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
