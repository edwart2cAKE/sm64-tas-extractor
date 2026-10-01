"""Mario's screen position from a rendered frame: the red cap.

The pixel scorer's 80x60 features carry Mario as a few cells, so a landing a poll late
or a hop a few units off barely moves them. The cap is the one fully saturated red
object that is not part of the HUD (castle roofs are orange, flowers are small), and
it can be found in the emulator's frame and in the video frame (resampled to the
emulator's 640x480 grid) the same way, so the two centroids compare directly."""
from __future__ import annotations

import numpy as np

HUD_ROWS = 64            # lives / star counter / coin counter are above this (640x480 rows)
BOTTOM_ROWS = 470        # the camera icon row and burned-in overlays sit below


def _cv2():
    import cv2
    return cv2


def locate_cap(rgb: np.ndarray) -> "tuple[float, float, float] | None":
    """(x, y, area) of the largest saturated-red blob in a 640x480 RGB frame, or None."""
    cv2 = _cv2()
    img = np.ascontiguousarray(rgb[HUD_ROWS:BOTTOM_ROWS].astype(np.uint8))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h <= 6) | (h >= 172)) & (s >= 170) & (v >= 110)
    if not m.any():
        return None
    n, _, stats, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return float(cent[k][0]), float(cent[k][1] + HUD_ROWS), float(stats[k, cv2.CC_STAT_AREA])
