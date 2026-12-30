"""Observations of the emulator and distances to the target.

Two scorers share one interface:

* ``ram``   - the oracle of PLAN.md milestone 2: compares Mario/camera RAM state
              with the ground-truth trace. Tests the search without perception.
* ``pixel`` - compares the rendered frame with the target frame at 80x60
              (normalised grayscale + gradient magnitude), PLAN.md section 3.

Targets are keyed by VI count, so a node is compared with whatever target frame
lines up with its own VI (lag-safe).

Feature pipeline (shared by the emulator and video sides, PLAN.md 3.2):
``(H, W, 3)`` image in emulator geometry -> area average to 80x60 RGB
(:func:`downscale`) -> gray, normalised over the SM64 viewport, gradient
magnitude (:func:`features_from_small`). Everything before the gray conversion
is linear, so the video side can crop/resize/colour-correct at 80x60 and still
match the emulator side exactly.

**Viewport mask.** SM64 draws a black letterbox (8 of 240 lines top and
bottom, rows 0-15 and 464-479 at 640x480). Rice never clears it, so it keeps
stale pixels from whatever the process rendered before (e.g. a red line in
row 0 left from the boot sequence). Those pixels depend on process history,
not on the game state, and gave the ~0.006 in-sync pixel distance between
ground truth recorded after a boot and search workers that only loaded a
savestate. The letterbox rows are excluded from the features.
"""
from __future__ import annotations

import numpy as np

from pym64 import Input, StaleFrameError

from .locate import locate_cap
from .sm64.state import ram_obs
from .sm64.stick import yaw_dist

FEAT_W, FEAT_H = 80, 60
EMU_W, EMU_H = 640, 480
# SM64 viewport in feature rows (16/480 = 2/60 letterbox rows top and bottom)
VIEW_TOP, VIEW_BOTTOM = 2, 58
GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def downscale(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) image whose size is a multiple of 80x60 -> (60, 80, 3) float32 area average."""
    h, w = img.shape[:2]
    fy, fx = h // FEAT_H, w // FEAT_W
    img = img[: fy * FEAT_H, : fx * FEAT_W]
    if img.dtype == np.uint8 and fy * fx <= 256:
        # integer sums first: ~6x faster than a float mean over (1, 3)
        rows = img.reshape(FEAT_H, fy, fx * FEAT_W * 3).sum(axis=1, dtype=np.uint16)
        return rows.reshape(FEAT_H, FEAT_W, fx, 3).sum(axis=2, dtype=np.float32) / (fy * fx)
    return img.reshape(FEAT_H, fy, FEAT_W, fx, 3).mean(axis=(1, 3), dtype=np.float32)


def features_from_small(small_rgb: np.ndarray, keep: "np.ndarray | None" = None) -> np.ndarray:
    """(60, 80, 3) float RGB -> (2, 60, 80) float32: normalised gray + gradient magnitude.
    Rows outside the SM64 viewport are 0 in both channels.

    ``keep`` ((60, 80) bool, optional) excludes cells, e.g. a video's burned-in
    overlays: the gray is normalised over the kept viewport cells only, excluded
    cells are set to 0 *before* the gradient, and both channels are 0 there. Both
    sides of a comparison must use the same ``keep``; then the excluded cells
    cancel exactly and nothing of the overlay leaks into the statistics."""
    gray = np.asarray(small_rgb, dtype=np.float32) @ GRAY_WEIGHTS
    view = gray[VIEW_TOP:VIEW_BOTTOM]
    out = np.zeros((2, FEAT_H, FEAT_W), dtype=np.float32)
    if keep is None:
        g = (view - view.mean()) / (view.std() + 8.0)
    else:
        k = np.asarray(keep, bool)[VIEW_TOP:VIEW_BOTTOM]
        sel = view[k]
        g = (view - sel.mean()) / (sel.std() + 8.0)
        g[~k] = 0.0
    out[0, VIEW_TOP:VIEW_BOTTOM] = g
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    out[1, VIEW_TOP:VIEW_BOTTOM] = np.hypot(gx, gy)
    if keep is not None:
        out[:, ~np.asarray(keep, bool)] = 0.0
    return out


def frame_features(img: np.ndarray, keep: "np.ndarray | None" = None) -> np.ndarray:
    """(H, W, 3) uint8 emulator frame -> (2, 60, 80) float32 features."""
    return features_from_small(downscale(img), keep)


class Targets(dict):
    """VI -> target features, plus the ``keep`` mask the targets were computed
    with (None = every cell). The scorer computes the emulator's features with
    the same mask. The mask rides on the targets so it reaches every worker
    process and every runner (search, repair) that the targets reach."""

    def __init__(self, *args, keep: "np.ndarray | None" = None, **kw):
        super().__init__(*args, **kw)
        self.keep = None if keep is None else np.asarray(keep, bool)
        self.cap: "dict | None" = None      # vi -> Mario's cap (x, y, area) in the video (None = not used)


def warm_up_renderer(emu, state) -> None:
    """Render one frame, then return to ``state``.

    The very first frame a Rice instance renders differs slightly (~900 pixels
    around Mario at 640x480) from the same frame rendered by an instance that
    has drawn anything before, even an unrelated state. Every process that
    records or scores frames calls this once so all of them are in the same
    "has rendered before" condition."""
    emu.load_state(state)
    emu.set_input(Input())
    emu.advance_frame(1)
    emu.load_state(state)


def ram_distance(a: np.ndarray, b: np.ndarray) -> float:
    pos = float(np.linalg.norm(a[:3] - b[:3]))
    vel = abs(a[3] - b[3]) + abs(a[4] - b[4])
    face = float(yaw_dist(int(a[5]), int(b[5]))) / 256.0
    act = 0.0 if a[6] == b[6] else 20.0
    cam = float(yaw_dist(int(a[7]), int(b[7]))) / 256.0
    other = abs(a[8] - b[8]) / 64.0 + 5.0 * abs(a[9] - b[9])
    return pos + vel + face + act + cam + other


def pixel_distance(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(0.5 * np.mean(d[0] ** 2) + 0.5 * np.mean(d[1] ** 2)) * 100.0


class Scorer:
    """Distance between the emulator's current output and the target at the same VI."""

    def __init__(self, kind: str, targets: dict[int, np.ndarray], clip: "float | None" = None,
                 slack: int = 0, slack_cost: float = 0.0, cap_weight: float = 0.0, cap_clip: float = 40.0):
        if kind not in ("ram", "pixel"):
            raise ValueError(kind)
        self.kind = kind
        self.clip = clip                    # cap on one poll's distance (None = no cap)
        # timing slack (pixel): compare with the targets within +-slack VIs and take
        # the best, plus slack_cost per VI of offset. Another emulator lags on other
        # frames (SM64 drops to 20 fps in heavy scenes), so the video's VI for a
        # poll drifts by a VI or two against ours between loads.
        self.slack, self.slack_cost = slack, slack_cost
        self.targets = targets
        self.keep = getattr(targets, "keep", None)     # see Targets
        # Mario's cap position (tasx/locate.py): the 80x60 features carry Mario as a few
        # cells, so a hop a poll off barely shows. cap_weight x (pixels between the
        # emulator's cap and the video's, capped at cap_clip) is added to the distance.
        self.cap_weight, self.cap_clip = cap_weight, cap_clip
        self.cap = getattr(targets, "cap", None)       # vi -> (x, y, area) or None, see Targets

    def observe(self, emu, g):
        if self.kind == "ram":
            return ram_obs(g)
        if emu.frames_since_load < 1:
            return None                     # plugin hasn't rendered this branch yet
        try:
            return frame_features(emu.get_frame(), self.keep)
        except StaleFrameError:
            return None

    def _cap_dist(self, ecap, tcap) -> float:
        if ecap is None and tcap is None:
            return 0.0
        if ecap is None or tcap is None:
            return 0.5 * self.cap_clip                 # Mario visible in only one of them
        return min(float(np.hypot(ecap[0] - tcap[0], ecap[1] - tcap[1])), self.cap_clip)

    def distance(self, emu, g) -> "float | None":
        vi = emu.vi_count
        if self.slack and self.kind == "pixel":
            near = [(k, self.targets[vi + k]) for k in range(-self.slack, self.slack + 1) if vi + k in self.targets]
            if not near:
                return None
            obs = self.observe(emu, g)
            if obs is None:
                return None
            if self.cap_weight > 0 and self.cap is not None:
                ecap = locate_cap(emu.get_frame())
                best = float("inf")
                for k, t in near:
                    pd = pixel_distance(obs, t)
                    if self.clip is not None:
                        pd = min(pd, self.clip)
                    cd = self._cap_dist(ecap, self.cap.get(vi + k))
                    best = min(best, pd + self.slack_cost * abs(k) + self.cap_weight * cd)
                return best
            d = min(pixel_distance(obs, t) + self.slack_cost * abs(k) for k, t in near)
            return d if self.clip is None else min(d, self.clip)
        tgt = self.targets.get(vi)
        if tgt is None:
            return None
        obs = self.observe(emu, g)
        if obs is None:
            return None
        d = ram_distance(obs, tgt) if self.kind == "ram" else pixel_distance(obs, tgt)
        return d if self.clip is None else min(d, self.clip)
