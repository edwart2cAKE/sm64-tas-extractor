"""Per-video calibration (PLAN.md 3.1, 2.2-2.3): crop/scale, colour, ``vi0`` and phase.

Flow (:func:`calibrate`):

1. **Crop.** The SM64 viewport (640x448 inside the 640x480 frame, black
   letterbox above and below) is found in the video as the bounding box of
   pixels that are lit in a good share of ~48 sampled frames. The box gives a
   first :class:`Geometry` (scale + offset, non-square pixels allowed).
2. **Thumbnails.** Every frame is cropped and area-resampled to 80x60 RGB (cached).
3. **Reference.** The emulator renders the frames the video should start with:
   * ``mode="state"`` (the PoC): from the start savestate with neutral input
     for 24 VIs. Only the first frames are input-independent, so the early
     VIs weigh more.
   * ``mode="power-on"``: from power-on with neutral input for 440 VIs (boot
     logo, before the title screen can take START).
4. **Time offset.** Every ``vi0`` is scored against the reference on coarse
   20x15 features (:func:`tasx.align.timemap.offset_costs`). In ``state`` mode
   the best few offsets are then re-scored by a small greedy input fit
   (neutral, A/B/Z, 16 stick directions) over the first polls: the true
   offset fits almost exactly, a wrong one doesn't.
5. **Geometry refinement.** ECC (``cv2.findTransformECC``, affine) between the
   emulator frame and the synced full-resolution video frame.
6. **Colour.** Per-channel gain/offset fitted on the synced 80x60 pairs
   (robust least squares).

The result is saved as JSON (``calibration.json``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from pym64 import Input, SaveState
from pym64.sm64 import SM64

from ..observe import (EMU_H, EMU_W, FEAT_H, FEAT_W, GRAY_WEIGHTS, VIEW_BOTTOM, VIEW_TOP, Scorer,
                       Targets, downscale, features_from_small, frame_features, pixel_distance,
                       warm_up_renderer)
from ..sm64.stick import stick_table
from ..video.features import (ColorModel, Geometry, _cv2, duplicates, features,
                              load_thumbnails)
from ..video.reader import iter_frames, probe
from .timemap import (TimeMap, frame_vis_rel, offset_costs, paired_t, vi_costs, video_frame_for_vi,
                      video_targets)

# the SM64 viewport inside the 640x480 emulator frame: x0, y0, x1, y1 (exclusive).
# This is Rice's lit area; other plugins light a slightly different one (glide64mk2
# lights all 640 columns), so the box only initialises the geometry, and
# polish_geometry() refines it on the synced frames.
EMU_VIEW = (0, 16, 639, 464)
# A rival offset ties with the chosen one only if it fails BOTH tests: not
# consistently worse (paired t < AMBIGUOUS_T) and not much worse (its cost <
# CLEAR_RATIO x the chosen cost). With a zero floor (same plugin) the true offset
# reproduces the video exactly, so any rival residual is decisive even when 8 polls
# give t little power (t ~ 2.6, ratio ~ x1000). With a floor (another plugin) the
# ratio collapses toward 1 and t decides.
AMBIGUOUS_T = 3.0
CLEAR_RATIO = 3.0
# power-on reference length: ends before the title screen can take START (~VI 470)
POWER_ON_REF_VIS = 440
# overlay mask proposal: a cell is an overlay cell when its gray differs from the
# emulator by more than MASK_DIFF levels (0-255) in at least MASK_FRAC of the synced
# frames; the proposal is refused when it covers more than MASK_MAX_AREA of the viewport
MASK_DIFF = 24.0
MASK_FRAC = 0.5
MASK_MAX_AREA = 0.25


def keep_from_boxes(boxes) -> Optional[np.ndarray]:
    """(60, 80) bool keep-mask (False inside the boxes), or None without boxes."""
    if not boxes:
        return None
    keep = np.ones((FEAT_H, FEAT_W), bool)
    for r0, c0, r1, c1 in boxes:
        keep[r0:r1, c0:c1] = False
    return keep


def propose_mask(vsmall: list[np.ndarray], esmall: list[np.ndarray], merge: int = 2) -> tuple[list, float]:
    """Overlay boxes from synced (video, emulator) 80x60 RGB thumbnail pairs.

    Cells whose gray differs by more than MASK_DIFF in at least MASK_FRAC of the
    pairs are candidates. The candidate map is dilated by ``merge`` cells before
    grouping into 8-connected components, so the pieces of one widget (an input
    display's stick circle and its thin, weakly differing button letters) fuse
    into one component; each component with 2+ candidate cells becomes its
    bounding box (already padded by ``merge``). Boxes, not the differing cells,
    because the synced frames (the power-on intro) take no input: an input
    display is static there, and the cells a moving stick dot or a lit button
    covers later in gameplay never differed. Returns (boxes, fraction of the
    viewport they cover)."""
    cv2 = _cv2()
    if not vsmall:
        return [], 0.0
    v = np.stack(vsmall) @ GRAY_WEIGHTS
    e = np.stack(esmall) @ GRAY_WEIGHTS
    frac = (np.abs(v - e) > MASK_DIFF).mean(axis=0)
    cand = np.zeros((FEAT_H, FEAT_W), np.uint8)
    cand[VIEW_TOP:VIEW_BOTTOM] = frac[VIEW_TOP:VIEW_BOTTOM] >= MASK_FRAC
    grown = cv2.dilate(cand, np.ones((2 * merge + 1, 2 * merge + 1), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    boxes = []
    for i in range(1, n):
        if int(cand[labels == i].sum()) < 2:
            continue                        # a single stray cell: noise, not an overlay
        x, y, w, h, _ = (int(t) for t in stats[i])
        boxes.append([max(VIEW_TOP, y), x, min(VIEW_BOTTOM, y + h), x + w])
    keep = keep_from_boxes(boxes)
    area = 0.0 if keep is None else float((~keep[VIEW_TOP:VIEW_BOTTOM]).mean())
    return boxes, area


def boxes_from_video_rects(rects, geom: Geometry) -> list:
    """``x,y,w,h`` rectangles in video pixels -> feature-cell boxes (covering)."""
    out = []
    sx, sy = geom.w / EMU_W, geom.h / EMU_H
    cw, ch = EMU_W / FEAT_W, EMU_H / FEAT_H
    for x, y, w, h in rects:
        ex0, ey0 = (x - geom.x) / sx, (y - geom.y) / sy
        ex1, ey1 = (x + w - geom.x) / sx, (y + h - geom.y) / sy
        out.append([max(0, int(np.floor(ey0 / ch))), max(0, int(np.floor(ex0 / cw))),
                    min(FEAT_H, int(np.ceil(ey1 / ch))), min(FEAT_W, int(np.ceil(ex1 / cw)))])
    return out


@dataclass
class Calibration:
    video: str
    width: int
    height: int
    frames: int
    fps: float                      # measured from the timestamps
    geometry: Geometry
    color: ColorModel
    vi0: int                        # VI of video frame 0
    t0: float                       # pts of video frame 0
    rate: float = 60.0
    mode: str = "state"
    phase: Optional[int] = None     # parity of the frames' VIs (30 fps videos)
    align_cost: float = 0.0         # mean pixel distance at the chosen offset
    align_margin: float = 0.0       # cost of the best non-equivalent offset / best cost
    # paired t statistic of (closest non-equivalent rival - chosen) over the scored
    # VIs/polls. Unlike align_margin it holds up when both costs sit on a floor
    # (another plugin, compression). A rival is tied when it fails both this and
    # the ratio test (see AMBIGUOUS_T / CLEAR_RATIO).
    align_t: Optional[float] = None
    ambiguous: bool = False
    tied: list = field(default_factory=list)     # rival vi0s that tie with the chosen one
    ecc: Optional[float] = None     # ECC correlation of the geometry refinement
    duplicates: int = 0
    bbox: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    # burned-in overlays to ignore: [row0, col0, row1, col1] boxes (end exclusive)
    # in 80x60 feature cells, see propose_mask()
    mask_boxes: list = field(default_factory=list)

    def keep(self) -> Optional[np.ndarray]:
        return keep_from_boxes(self.mask_boxes)

    def timemap(self) -> TimeMap:
        return TimeMap(self.vi0, self.t0, self.rate)

    def save(self, path: "str | Path") -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: "str | Path") -> "Calibration":
        d = json.loads(Path(path).read_text())
        d["geometry"] = Geometry(**d["geometry"])
        d["color"] = ColorModel(**d["color"])
        return cls(**d)


# ---------------------------------------------------------------------------
# geometry


def detect_bbox(frames: list[np.ndarray], thr: float = 24.0) -> tuple[float, float, float, float]:
    """Bounding box (x0, y0, x1, y1) of the active picture, in pixel-edge
    coordinates with sub-pixel precision.

    Coarse: pixels brighter than ``thr`` in >= 10 % of the frames, rows/columns
    with >= 30 % such pixels. Fine: each edge is placed where the mean
    row/column brightness crosses half of the level just inside it, which is
    robust to the ringing and blur of scaled video."""
    lum = np.stack([f.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) for f in frames])
    act = (lum > thr).mean(axis=0) >= 0.1
    rows = np.nonzero(act.mean(axis=1) >= 0.3)[0]
    cols = np.nonzero(act.mean(axis=0) >= 0.3)[0]
    h, w = act.shape
    if len(rows) == 0 or len(cols) == 0:
        return 0.0, 0.0, float(w), float(h)
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    mean = lum.mean(axis=0)
    prow = mean[:, c0:c1].mean(axis=1)
    pcol = mean[r0:r1].mean(axis=0)
    box = (_edge(pcol, c0, +1), _edge(prow, r0, +1), _edge(pcol, c1, -1), _edge(prow, r1, -1))
    # sharp (unscaled) edges come out within a few 1/100 px of an integer
    x0, y0, x1, y1 = (float(round(v)) if abs(v - round(v)) < 0.1 else v for v in box)
    return x0, y0, x1, y1


def _edge(p: np.ndarray, e: int, direction: int, inner: int = 6, reach: int = 4) -> float:
    """Sub-pixel position of the dark->content edge near the coarse edge ``e``
    (``direction`` +1: content after ``e``, -1: content before ``e``)."""
    n = len(p)
    if direction > 0:
        lvl = p[min(n - 1, e + 2):min(n, e + 2 + inner)]
    else:
        lvl = p[max(0, e - 2 - inner):max(0, e - 2)]
    if len(lvl) == 0:
        return float(e)
    half = 0.5 * float(np.median(lvl))
    # linear interpolation between pixel centres i + 0.5 and i + 1.5; a sharp
    # step at boundary B gives exactly B. Walk inward from the dark side.
    lo, hi = max(0, e - reach), min(n - 1, e + reach)
    idx = range(lo, hi) if direction > 0 else range(hi - 1, lo - 1, -1)
    for i in idx:
        a, b = float(p[i]), float(p[i + 1])
        if min(a, b) < half <= max(a, b) and a != b:
            return i + 0.5 + (half - a) / (b - a)
    return float(e)


def geometry_from_bbox(bbox, view=EMU_VIEW) -> Geometry:
    """Map the emulator viewport ``view`` onto the video box ``bbox``."""
    x0, y0, x1, y1 = bbox
    ex0, ey0, ex1, ey1 = view
    sx = (x1 - x0) / (ex1 - ex0)
    sy = (y1 - y0) / (ey1 - ey0)
    return Geometry(x0 - ex0 * sx, y0 - ey0 * sy, EMU_W * sx, EMU_H * sy)


def refine_geometry_ecc(video_frame: np.ndarray, emu_frame: np.ndarray, geom: Geometry,
                        view=EMU_VIEW, exclude=()) -> tuple[Geometry, float]:
    """Affine ECC between the emulator frame (template) and the video frame.
    Returns the refined geometry and the correlation (``-1`` on failure)."""
    cv2 = _cv2()
    H, W = video_frame.shape[:2]
    f = max(1.0, geom.w / EMU_W)            # bring the video near emulator scale first
    ws, hs = max(1, round(W / f)), max(1, round(H / f))
    fx, fy = W / ws, H / hs
    vid = cv2.resize(video_frame, (ws, hs), interpolation=cv2.INTER_AREA)
    def gray(im):
        return cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY).astype(np.float32)

    tmpl, inp = gray(emu_frame), gray(vid)
    warp = np.array([[geom.w / EMU_W / fx, 0, geom.x / fx],
                     [0, geom.h / EMU_H / fy, geom.y / fy]], np.float32)
    # the mask is on the *input* image: the viewport under the initial warp, shrunk a little
    mask = np.zeros(inp.shape, np.uint8)
    x0, x1 = (warp[0, 0] * np.array(view[0::2]) + warp[0, 2]).tolist()
    y0, y1 = (warp[1, 1] * np.array(view[1::2]) + warp[1, 2]).tolist()
    mask[max(0, int(y0) + 3):max(0, int(y1) - 3), max(0, int(x0) + 3):max(0, int(x1) - 3)] = 1
    # overlay boxes (feature cells of the emulator frame) under the initial warp
    cw, ch = EMU_W / FEAT_W, EMU_H / FEAT_H
    for r0, c0, r1, c1 in exclude:
        ex = warp[0, 0] * np.array([c0 * cw, c1 * cw]) + warp[0, 2]
        ey = warp[1, 1] * np.array([r0 * ch, r1 * ch]) + warp[1, 2]
        mask[max(0, int(ey[0]) - 2):max(0, int(np.ceil(ey[1])) + 2),
             max(0, int(ex[0]) - 2):max(0, int(np.ceil(ex[1])) + 2)] = 0
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(tmpl, inp, warp, cv2.MOTION_AFFINE, crit, mask, 5)
    except cv2.error:
        return geom, -1.0
    g = Geometry(float(warp[0, 2] * fx), float(warp[1, 2] * fy),
                 float(warp[0, 0] * EMU_W * fx), float(warp[1, 1] * EMU_H * fy))
    return g, float(cc)


def polish_geometry(vids: list[np.ndarray], targets: list[np.ndarray], geom: Geometry,
                    rounds: int = 4, keep: Optional[np.ndarray] = None) -> tuple[Geometry, float, float]:
    """Coordinate descent on (x, y, w, h) that minimises the mean feature distance
    between the resampled video frames ``vids`` and the synced emulator features
    ``targets``. It optimises exactly what the scorer compares, so it catches what
    the lit-area box misses (another plugin's viewport, a half-pixel
    pixel-centre offset) and works when ECC doesn't converge.
    Returns (geometry, cost before, cost after)."""
    scale = geom.w / EMU_W

    def cost(p):
        g = Geometry(*p)
        return float(np.mean([pixel_distance(features_from_small(g.to_emu(v), keep), t)
                              for v, t in zip(vids, targets)]))

    p = [geom.x, geom.y, geom.w, geom.h]
    c0 = best = cost(p)
    steps = [0.5 * scale, 0.5 * scale, 1.0 * scale, 1.0 * scale]
    for _ in range(rounds):
        for i in range(4):
            for sgn in (+1, -1):
                while True:
                    q = list(p)
                    q[i] += sgn * steps[i]
                    c = cost(q)
                    if c < best - 1e-6:
                        p, best = q, c
                    else:
                        break
        steps = [s / 2 for s in steps]
    return Geometry(*p), c0, best


# ---------------------------------------------------------------------------
# colour


def fit_color(vsmall: np.ndarray, esmall: np.ndarray, keep: Optional[np.ndarray] = None) -> ColorModel:
    """Per-channel robust least squares ``emu ~ gain * video + offset`` on the viewport
    (without the cells ``keep`` excludes)."""
    sel = np.zeros((FEAT_H, FEAT_W), bool)
    sel[VIEW_TOP:VIEW_BOTTOM] = True
    if keep is not None:
        sel &= np.asarray(keep, bool)
    v = vsmall[:, sel].reshape(-1, 3).astype(np.float64)
    e = esmall[:, sel].reshape(-1, 3).astype(np.float64)
    gain, off = [], []
    for c in range(3):
        x, y = v[:, c], e[:, c]
        keep = np.ones(len(x), bool)
        for _ in range(3):
            A = np.stack([x[keep], np.ones(keep.sum())], 1)
            (a, b), *_ = np.linalg.lstsq(A, y[keep], rcond=None)
            r = np.abs(y - (a * x + b))
            keep = r <= max(3.0 * np.median(r[keep]) * 1.4826, 2.0)
        gain.append(float(a))
        off.append(float(b))
    return ColorModel(gain, off)


# ---------------------------------------------------------------------------
# emulator reference frames


def rollout_state(emu, start: SaveState, n_vis: int) -> dict[int, np.ndarray]:
    """VI -> frame, from ``start`` with neutral input (skips the stale first VI)."""
    warm_up_renderer(emu, start)
    emu.clear_queue()
    emu.set_input(Input())
    out = {}
    for _ in range(n_vis):
        emu.advance_vi(1)
        if emu.frames_since_load > 0:
            out[emu.vi_count] = emu.get_frame()
    return out


def rollout_power_on(emu, n_vis: int) -> dict[int, np.ndarray]:
    """VI -> frame from power-on with neutral input (black before the first render)."""
    emu.reset()
    emu.clear_queue()
    emu.set_input(Input())
    out, black = {}, None
    for _ in range(n_vis):
        emu.advance_vi(1)
        if emu.frames_since_load == 0:
            if black is None:
                black = np.zeros_like(emu.get_frame(allow_stale=True))
            out[emu.vi_count] = black
        else:
            out[emu.vi_count] = emu.get_frame()
    return out


def greedy_fit(emu, start: SaveState, targets: dict[int, np.ndarray], polls: int = 8,
               yaws: int = 16) -> tuple[float, dict[int, np.ndarray], dict[int, float]]:
    """Fit the first ``polls`` inputs greedily (one poll at a time, small candidate
    set) against ``targets``. Returns (mean best distance, VI -> emulator frame
    of the fitted path, poll index -> best distance). ``inf`` if the targets
    don't cover the polls."""
    g = SM64(emu)
    warm_up_renderer(emu, start)
    T = stick_table(emu.rdram)
    sc = Scorer("pixel", targets)
    state = start
    ds: list[float] = []
    frames: dict[int, np.ndarray] = {}
    for _ in range(polls):
        emu.load_state(state)
        cam = g.camera_yaw
        cands = [Input(), Input("A"), Input("B"), Input("Z")]
        if cam is not None:
            for i in range(yaws):
                x, y = T.raw_for_world((i * 0x10000 // yaws) & 0xFFFF, cam)
                cands += [Input("", x, y), Input("A", x, y)]
        best, best_d = None, np.inf
        for c in cands:
            emu.load_state(state)
            emu.set_input(c)
            emu.advance_poll()
            d = sc.distance(emu, g)
            if d is None:
                return float("inf"), frames, dict(enumerate(ds))
            if d < best_d:
                best, best_d = c, d
        emu.load_state(state)
        emu.set_input(best)
        emu.advance_poll()
        frames[emu.vi_count] = emu.get_frame()
        state = emu.save_state()
        ds.append(best_d)
    return float(np.mean(ds)), frames, dict(enumerate(ds))


# ---------------------------------------------------------------------------


def _decode_frames(video, indices: set[int]) -> dict[int, np.ndarray]:
    return {i: fr for i, _, fr in iter_frames(video, only=set(indices))}


def calibrate(video: "str | Path", emu, start: Optional[SaveState] = None, mode: str = "state", *,
              geometry: Optional[Geometry] = None, cache_dir=None, ref_vis: Optional[int] = None,
              top_k: int = 6, ecc: bool = True, log: Callable[[str], None] = print,
              auto_mask: bool = True, mask_rects: Optional[list] = None) -> Calibration:
    video = Path(video)
    info = probe(video)
    notes: list[str] = []

    # 1. crop / scale from the active-picture bounding box
    n_est = info.frames or int(info.duration * (info.fps or 60)) or 600
    sample = [fr for _, _, fr in iter_frames(video, every=max(1, n_est // 48))]
    bbox = detect_bbox(sample)
    geom = geometry or geometry_from_bbox(bbox)
    log(f"video {info.width}x{info.height} {info.codec}, ~{n_est} frames; active box {bbox} -> "
        f"emulator frame at x={geom.x:.1f} y={geom.y:.1f} w={geom.w:.1f} h={geom.h:.1f}")

    # 2. thumbnails
    pts, small = load_thumbnails(video, geom, cache_dir)
    feats = features(small)
    rel = frame_vis_rel(pts)
    fps = float((len(pts) - 1) / (pts[-1] - pts[0])) if len(pts) > 1 and pts[-1] > pts[0] else 0.0

    # 3. reference
    if mode == "state":
        if start is None:
            raise ValueError("mode 'state' needs the start savestate")
        ref_frames = rollout_state(emu, start, ref_vis or 24)
        decay = 6.0
    elif mode == "power-on":
        # The reference must end before any input can matter. The title screen
        # accepts START from about VI 470 (the 16-star TAS presses it there; the
        # PoC movie waits until VI 662), after which a player's video and a
        # neutral rollout diverge. So only the first POWER_ON_REF_VIS VIs: black,
        # then the logo zoom (the informative part, about VI 100-300).
        ref_frames = rollout_power_on(emu, ref_vis or POWER_ON_REF_VIS)
        decay = None
    else:
        raise ValueError(mode)
    ref = {v: frame_features(f) for v, f in ref_frames.items()}

    # 4. time offset
    costs = offset_costs(rel, feats, ref, decay=decay)
    if not costs:
        raise RuntimeError("video does not overlap the reference window")
    top: list[tuple[float, int, int]] = []
    for c in costs:                       # distinct candidates (a 30 fps neighbour is equivalent)
        if all(abs(c[1] - t[1]) > 0 for t in top):
            top.append(c)
        if len(top) >= top_k:
            break
    log("coarse offsets (cost, vi0, overlap): " + ", ".join(f"({c:.4f}, {v}, {n})" for c, v, n in top))
    scored: list[tuple[float, int, dict[int, np.ndarray], dict[int, float]]] = []
    if mode == "state":
        assert start is not None                      # checked when the reference was built
        for _, v0, _ in top:
            tm = TimeMap(v0, float(pts[0]))
            tg = video_targets(tm, pts, feats, vi_min=start.vi_count)
            d, fr, per = greedy_fit(emu, start, tg)
            scored.append((d, v0, fr, per))
            log(f"  vi0 {v0}: greedy fit distance {d:.4f}")
        scored.sort(key=lambda t: t[0])
        best_cost, vi0, synced, best_per = scored[0]
    else:
        for _, v0, _ in top:
            per = vi_costs(TimeMap(v0, float(pts[0])), pts, feats, ref)
            cost = float(np.mean(list(per.values()))) if per else float("inf")
            scored.append((cost, v0, {}, per))           # synced frames: the reference itself, below
        scored.sort(key=lambda t: t[0])
        best_cost, vi0, _, best_per = scored[0]
        synced = ref_frames
    # rivals: offsets that are not equivalent to the chosen one (a 60 fps vi0 +- 1
    # can show the identical picture, since SM64 renders every 2 VIs)
    rivals = [(s[1], s[0], s[3]) for s in scored[1:] if abs(s[1] - vi0) >= 2 and np.isfinite(s[0])]
    others = [c for _, c, _ in rivals]
    margin = (min(others) / max(best_cost, 1e-3)) if others else float("inf")
    ts = [(v, paired_t(best_per, per), c / max(best_cost, 1e-3)) for v, c, per in rivals]
    ts = [(v, t, r) for v, t, r in ts if not np.isnan(t)]
    align_t = min((t for _, t, _ in ts), default=float("inf"))
    tied = sorted(v for v, t, r in ts if t < AMBIGUOUS_T and r < CLEAR_RATIO)
    ambiguous = bool(tied)
    tm = TimeMap(vi0, float(pts[0]))
    log(f"vi0 = {vi0} (video frame 0), cost {best_cost:.4f}, next non-equivalent offset x{margin:.1f}, "
        f"paired t {align_t:.1f}")
    if ambiguous:
        msg = (f"AMBIGUOUS offset: vi0 {vi0} is not clearly better than {tied} "
               f"(paired t < {AMBIGUOUS_T} and cost ratio < x{CLEAR_RATIO}). "
               + ("In state mode a shifted offset can be explained by the player acting a poll "
                  "earlier or later; calibrate from a power-on video (--mode power-on) instead."
                  if mode == "state" else "The video may not match this emulator setup."))
        notes.append(msg)

    # 4b. overlay mask. Sync first (with the overlays present: they are a small
    # share of the frame), then find them, then refine geometry and colour with
    # them excluded. Auto-proposal in power-on mode only, where the synced
    # reference (the intro) is exact; --mask rectangles in any mode.
    boxes: list = []
    if auto_mask and mode == "power-on":
        vmap = video_frame_for_vi(tm, pts)
        mp = [(v, vmap[v]) for v in synced if v in vmap]
        boxes, area = propose_mask([small[k] for _, k in mp], [downscale(synced[v]) for v, _ in mp])
        if area > MASK_MAX_AREA:
            notes.append(f"overlay mask proposal covers {area:.0%} of the viewport (> {MASK_MAX_AREA:.0%}), "
                         f"not used: the video may not match the emulator")
            boxes = []
        elif boxes:
            log(f"overlay mask: {len(boxes)} box(es) {boxes} (feature cells), {area:.1%} of the viewport")
    if mask_rects:
        boxes = boxes + boxes_from_video_rects(mask_rects, geom)
    keep = keep_from_boxes(boxes)
    if keep is not None:
        feats = features(small, None, keep)
    def efeat_of(img):
        return frame_features(img, keep)

    # 5. geometry refinement (ECC) on the synced frames with the most texture
    vmap = video_frame_for_vi(tm, pts)
    pairs = [(v, vmap[v]) for v in synced if v in vmap and synced[v].std() > 20]
    ecc_cc = None
    if ecc and pairs and geometry is None:
        pairs = sorted(pairs, key=lambda p: -float(synced[p[0]].std()))[:3]
        vids = _decode_frames(video, {k for _, k in pairs})
        res = [refine_geometry_ecc(vids[k], synced[v], geom, exclude=boxes) for v, k in pairs]
        good = [(g, cc) for g, cc in res if cc > 0.8]
        if good:
            med = Geometry(*np.median([[g.x, g.y, g.w, g.h] for g, _ in good], axis=0).tolist())
            ecc_cc = float(np.median([cc for _, cc in good]))
            # accept small corrections only (the box is already close)
            dx = max(abs(med.x - geom.x), abs(med.y - geom.y), abs(med.w - geom.w), abs(med.h - geom.h))
            # the synced emulator frames can be approximate (state mode), so ECC
            # must also lower the feature distance on those frames
            def dist(gm):
                return float(np.mean([pixel_distance(features_from_small(gm.to_emu(vids[k]), keep),
                                                     efeat_of(synced[v])) for v, k in pairs]))
            d_box, d_ecc = dist(geom), dist(med)
            if dx > 0.05 * geom.w or d_ecc >= d_box:
                notes.append(f"ECC geometry (x={med.x:.1f} y={med.y:.1f} w={med.w:.1f} h={med.h:.1f}, "
                             f"cc {ecc_cc:.3f}) not better than the box ({d_ecc:.4f} vs {d_box:.4f}), not used")
            else:
                old = geom
                geom = med
                log(f"ECC (cc {ecc_cc:.3f}): x={geom.x:.1f} y={geom.y:.1f} w={geom.w:.1f} h={geom.h:.1f}")
                if geom != old:
                    pts, small = load_thumbnails(video, geom, cache_dir)
                    feats = features(small, None, keep)
        else:
            notes.append("ECC did not converge: " + ", ".join(f"{cc:.3f}" for _, cc in res))

    # 5b. polish the geometry on the scorer's own distance (see polish_geometry).
    # Power-on only: there the synced reference (the intro) takes no input, so it
    # is exact. In state mode it comes from the greedy input fit and is only
    # approximate, and fitting geometry to it would move a correct box off-true.
    if geometry is None and mode == "power-on":
        vmap = video_frame_for_vi(tm, pts)
        ppairs = sorted(((v, vmap[v]) for v in synced if v in vmap and synced[v].std() > 20),
                        key=lambda p: -float(synced[p[0]].std()))[:12]
        if ppairs:
            vids = _decode_frames(video, {k for _, k in ppairs})
            new, c0, c1 = polish_geometry([vids[k] for _, k in ppairs],
                                          [efeat_of(synced[v]) for v, _ in ppairs], geom, keep=keep)
            if c1 < 0.99 * c0:
                log(f"geometry polish: x={new.x:.2f} y={new.y:.2f} w={new.w:.2f} h={new.h:.2f} "
                    f"(synced distance {c0:.4f} -> {c1:.4f})")
                geom = new
                pts, small = load_thumbnails(video, geom, cache_dir)
                feats = features(small, None, keep)

    # 6. colour
    vmap = video_frame_for_vi(tm, pts)
    cpairs = [(v, vmap[v]) for v in synced if v in vmap]
    color = ColorModel()
    if cpairs:
        efeat = {v: efeat_of(synced[v]) for v, _ in cpairs}
        before = float(np.mean([pixel_distance(feats[k], efeat[v]) for v, k in cpairs]))
        vs = np.stack([small[k] for _, k in cpairs])
        es = np.stack([downscale(synced[v]) for v, _ in cpairs])
        fitted = fit_color(vs, es, keep)
        f2 = features(small, fitted, keep)
        after = float(np.mean([pixel_distance(f2[k], efeat[v]) for v, k in cpairs]))
        # the synced emulator frames are only approximately right in state mode
        # (greedy fit), so keep identity unless the fit clearly helps
        if after < 0.8 * before:
            color, feats, best_cost = fitted, f2, after
        else:
            best_cost = before
        log(f"colour fit gain {np.round(fitted.gain, 3).tolist()} offset {np.round(fitted.offset, 2).tolist()}: "
            f"synced distance {before:.4f} -> {after:.4f} ({'kept' if color is fitted else 'identity kept'})")
    for n in notes:
        log("note: " + n)
    dup = duplicates(small, keep=keep)
    phase = int(vi0 % 2) if fps < 45 else None
    return Calibration(video=str(video), width=info.width, height=info.height, frames=len(pts),
                       fps=round(fps, 3), geometry=geom, color=color, vi0=int(vi0), t0=float(pts[0]),
                       rate=60.0, mode=mode, phase=phase, align_cost=float(best_cost),
                       align_margin=float(margin), align_t=float(align_t), ambiguous=ambiguous,
                       tied=[int(v) for v in tied], ecc=ecc_cc, duplicates=int(dup.sum()),
                       bbox=list(bbox), notes=notes, mask_boxes=[[int(t) for t in b] for b in boxes])


def targets_from_video(video: "str | Path", cal: Calibration, vi_min=None, vi_max=None,
                       cache_dir=None) -> dict[int, np.ndarray]:
    """Search targets (VI -> features) of a calibrated video."""
    pts, small = load_thumbnails(video, cal.geometry, cache_dir)
    keep = cal.keep()
    feats = features(small, cal.color, keep)
    tg = video_targets(cal.timemap(), pts, feats, vi_min, vi_max, duplicates(small, keep=keep))
    return Targets(tg, keep=keep)
