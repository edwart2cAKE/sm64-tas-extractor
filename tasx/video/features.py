"""Video frames -> the emulator's feature space (PLAN.md 3.2), with a cache.

A video frame is mapped to the emulator geometry by a :class:`Geometry`: the
rectangle, in video pixels, that the full 640x480 emulator frame occupies
(it may extend past the video edges, e.g. for cropped overscan). That rectangle
is area-resampled straight to 80x60 RGB (``cv2.INTER_AREA``, an exact block
average for integer factors), colour-corrected with a per-channel affine model
and handed to :func:`tasx.observe.features_from_small`, the same function the
emulator side uses.

Because everything up to the gray conversion is linear, the 80x60 RGB
thumbnails are what gets cached; changing the colour model doesn't need a
re-decode, changing the geometry does.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..observe import EMU_H, EMU_W, FEAT_H, FEAT_W, features_from_small
from .reader import iter_frames


def _cv2():
    try:
        import cv2
    except ImportError as e:  # pragma: no cover
        raise SystemExit("video support needs OpenCV: .venv/bin/pip install opencv-python-headless") from e
    return cv2


@dataclass
class Geometry:
    """Where the full emulator frame (640x480) sits in the video, in video pixels."""
    x: float
    y: float
    w: float
    h: float

    @classmethod
    def identity(cls) -> "Geometry":
        return cls(0.0, 0.0, float(EMU_W), float(EMU_H))

    def rounded(self) -> tuple[int, int, int, int]:
        x0, y0 = int(round(self.x)), int(round(self.y))
        return x0, y0, int(round(self.x + self.w)) - x0, int(round(self.y + self.h)) - y0

    def is_integral(self, tol: float = 1e-3) -> bool:
        return all(abs(v - round(v)) < tol for v in (self.x, self.y, self.w, self.h))

    def to_emu(self, frame: np.ndarray, size: tuple[int, int] = (FEAT_W, FEAT_H)) -> np.ndarray:
        """Resample the emulator-frame rectangle of ``frame`` to ``size`` (w, h)
        float32 RGB, black outside the video.

        Integer rectangle: one exact area resample. Sub-pixel rectangle: area
        shrink to about emulator scale, a linear warp onto the 640x480 grid,
        then a block average (so a sub-pixel ECC/box geometry isn't rounded)."""
        cv2 = _cv2()
        H, W = frame.shape[:2]
        if not self.is_integral():
            sx, sy = self.w / EMU_W, self.h / EMU_H
            src = frame.astype(np.float32)
            fx = fy = 1.0
            if sx > 1.0 or sy > 1.0:
                pw, ph = max(1, round(W / max(sx, 1.0))), max(1, round(H / max(sy, 1.0)))
                src = cv2.resize(src, (pw, ph), interpolation=cv2.INTER_AREA)
                fx, fy = W / pw, H / ph
            # destination pixel centre u + 0.5 -> source pixel index (centre convention)
            M = np.array([[sx / fx, 0, (self.x + 0.5 * sx) / fx - 0.5],
                          [0, sy / fy, (self.y + 0.5 * sy) / fy - 0.5]], np.float32)
            emu = cv2.warpAffine(src, M, (EMU_W, EMU_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return cv2.resize(emu, size, interpolation=cv2.INTER_AREA)
        x, y, w, h = self.rounded()
        if x < 0 or y < 0 or x + w > W or y + h > H:
            pad = np.zeros((h, w, 3), frame.dtype)
            sx0, sy0 = max(x, 0), max(y, 0)
            sx1, sy1 = min(x + w, W), min(y + h, H)
            if sx1 > sx0 and sy1 > sy0:
                pad[sy0 - y:sy1 - y, sx0 - x:sx1 - x] = frame[sy0:sy1, sx0:sx1]
            sub = pad
        else:
            sub = frame[y:y + h, x:x + w]
        # float input: cv2 returns uint8 (rounded) for uint8 input
        return cv2.resize(sub.astype(np.float32), size, interpolation=cv2.INTER_AREA)


@dataclass
class ColorModel:
    """Per-channel ``video * gain + offset`` -> emulator colours."""
    gain: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    offset: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def apply(self, small: np.ndarray) -> np.ndarray:
        return small * np.asarray(self.gain, np.float32) + np.asarray(self.offset, np.float32)


def features(small: np.ndarray, color: Optional[ColorModel] = None,
             keep: Optional[np.ndarray] = None) -> np.ndarray:
    """(N, 60, 80, 3) thumbnails -> (N, 2, 60, 80) features (``keep``: see
    :func:`tasx.observe.features_from_small`)."""
    if color is not None:
        small = color.apply(small)
    return np.stack([features_from_small(s, keep) for s in small]) if len(small) else \
        np.zeros((0, 2, FEAT_H, FEAT_W), np.float32)


def duplicates(small: np.ndarray, threshold: float = 0.75, keep: Optional[np.ndarray] = None) -> np.ndarray:
    """Flag frames that (nearly) repeat the previous one: mean absolute RGB
    difference at 80x60 below ``threshold`` (0-255 scale). Compression noise
    stays well under 0.75 at 80x60; a one-VI game change is several units.
    With ``keep``, only kept cells count, so a burned-in timer that changes every
    VI doesn't hide repeats."""
    if len(small) == 0:
        return np.zeros(0, bool)
    diff = np.abs(np.diff(small, axis=0))
    if keep is not None:
        d = diff[:, np.asarray(keep, bool)].mean(axis=(1, 2))
    else:
        d = diff.mean(axis=(1, 2, 3))
    return np.concatenate([[False], d < threshold])


# ---------------------------------------------------------------------------
# cache


def _cache_key(video: Path, geom: Geometry) -> str:
    st = video.stat()
    key = json.dumps([str(video.resolve()), st.st_size, st.st_mtime_ns,
                      [round(v, 3) for v in (geom.x, geom.y, geom.w, geom.h)]])
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def load_thumbnails(video: "str | Path", geom: Geometry, cache_dir: "str | Path | None" = None,
                    progress=None) -> tuple[np.ndarray, np.ndarray]:
    """``(pts (N,), thumbnails (N, 60, 80, 3) float32)`` for every frame, cached
    in ``cache_dir`` (default: next to the video) by path/size/mtime/geometry."""
    video = Path(video)
    cache_dir = Path(cache_dir) if cache_dir else video.parent / ".tasx_cache"
    path = cache_dir / f"{video.stem}_{_cache_key(video, geom)}.npz"
    if path.exists():
        with np.load(path) as z:
            return z["pts"], z["small"]
    pts_l, small_l = [], []
    for i, t, fr in iter_frames(video):
        pts_l.append(t)
        small_l.append(geom.to_emu(fr))
        if progress and i % 500 == 0:
            progress(i)
    pts = np.array(pts_l)
    small = np.stack(small_l).astype(np.float32) if small_l else np.zeros((0, FEAT_H, FEAT_W, 3), np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, pts=pts, small=small, geom=np.array([geom.x, geom.y, geom.w, geom.h]))
    tmp.replace(path)
    return pts, small


def geometry_dict(g: Geometry) -> dict:
    return asdict(g)
