"""Video time <-> VI mapping (PLAN.md 2.2) and the search targets built from it.

``vi(frame k) = vi0 + round((t_k - t0) * rate)`` with ``t_k`` the frame's
presentation timestamp and ``rate`` = 60 VI/s. At 30 fps the parity of the
mapped VIs is the capture phase; it is found together with ``vi0``.

SM64 renders in the VI interval of the poll, so the emulator image at the
poll's VI ``v`` stays on screen at ``v + 1``. The search reads the frame at
``v``; when the video has no frame mapped to ``v`` (30 fps, other phase) the
frame mapped to ``v + 1`` shows the same picture and stands in for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..observe import pixel_distance


@dataclass
class TimeMap:
    vi0: int            # VI shown by the frame with pts t0
    t0: float
    rate: float = 60.0

    def vis(self, pts: np.ndarray) -> np.ndarray:
        return self.vi0 + np.round((np.asarray(pts) - self.t0) * self.rate).astype(np.int64)


def frame_vis_rel(pts: np.ndarray, rate: float = 60.0) -> np.ndarray:
    """VI of each frame relative to the first one."""
    pts = np.asarray(pts, dtype=np.float64)
    return np.round((pts - pts[0]) * rate).astype(np.int64)


def video_targets(tm: TimeMap, pts: np.ndarray, feats: np.ndarray, vi_min: Optional[int] = None,
                  vi_max: Optional[int] = None, dup: Optional[np.ndarray] = None) -> dict[int, np.ndarray]:
    """VI -> target features. A VI with several frames keeps the first
    non-duplicate one; a missing VI ``v`` takes the frame at ``v + 1``.

    **Stale frames (60 fps).** SM64 shows each game frame on two consecutive VIs:
    a "fresh" VI with the new picture, then a repeat. An *isolated* frame on a
    fresh VI that repeats its predecessor while the very next frame (VI
    ``v + 1``) differs is a capture that repeated the previous frame. That VI
    takes the frame at ``v + 1``, the second copy of the real picture. Runs of
    the pattern come from SM64 itself and are left alone (:func:`isolated_stale`).
    Which VI parity is fresh comes from the data (:func:`fresh_parity`); it
    depends on the calibrated ``vi0``, since ``vi0 - 1`` is an equivalent offset
    that puts every poll on the repeat. A static scene repeats on both VIs, so
    the rule leaves it alone. At 30 fps there is no frame at ``v + 1``, so it
    never applies (a repeat there is indistinguishable from a static scene)."""
    vis = tm.vis(pts)
    every: dict[int, int] = {}                 # VI -> frame over the whole video
    for k, v in enumerate(vis):
        v = int(v)
        cur = every.get(v)
        if cur is None or (dup is not None and dup[cur] and not dup[k]):
            every[v] = k
    direct = {v: k for v, k in every.items()
              if not ((vi_min is not None and v < vi_min - 1) or (vi_max is not None and v > vi_max + 1))}
    idx = dict(direct)
    # judged on the whole video, so a run of patterns crossing the window's edge
    # doesn't look isolated at the edge
    for v in isolated_stale(every, vis, dup):
        if v in direct:
            idx[v] = every[v] + 1
    for v, k in direct.items():
        if v - 1 not in direct:
            idx[v - 1] = k
    return {v: feats[k] for v, k in idx.items()
            if (vi_min is None or v >= vi_min) and (vi_max is None or v <= vi_max)}


def fresh_parity(vis: np.ndarray, dup: Optional[np.ndarray], min_gap: float = 0.3) -> Optional[int]:
    """VI parity (0/1) of the frames that carry SM64's new pictures in a 60 fps
    video, or None if there is no clear pairing (30 fps, a mostly static clip).
    While the game moves, the repeat VI of each pair is always a duplicate and
    the fresh VI only in static stretches, so the fresh parity is the one with
    the clearly lower duplicate rate."""
    if dup is None or len(vis) < 8:
        return None
    par = np.asarray(vis) % 2
    rates = []
    for p in (0, 1):
        n = int((par == p).sum())
        if n < 4:
            return None
        rates.append(float(np.asarray(dup)[par == p].mean()))
    if abs(rates[0] - rates[1]) <= min_gap:
        return None
    return 0 if rates[0] < rates[1] else 1


def repeat_patterns(direct: dict[int, int], vis: np.ndarray, dup: Optional[np.ndarray]) -> list[int]:
    """VIs on the fresh parity whose frame repeats its predecessor while the very
    next frame (VI + 1) differs: "a repeat, then a new picture"."""
    fresh = fresh_parity(vis, dup)
    if fresh is None or dup is None:
        return []
    return sorted(v for v, k in direct.items()
                  if v % 2 == fresh and dup[k] and direct.get(v + 1) == k + 1 and not dup[k + 1])


def isolated_stale(direct: dict[int, int], vis: np.ndarray, dup: Optional[np.ndarray]) -> list[int]:
    """The repeat patterns the stale-frame rule repairs: only isolated ones.

    A stale capture is a one-off. SM64 itself produces *runs* of the pattern,
    one every 2 VIs, and there the rule must not act:
    * the pairing phase flips (after a lag frame): the pictures move to the other
      parity, so every repeat on the usual parity matches;
    * the picture lags its poll by a VI (seen in the level-entry transition):
      the poll VI still shows the old picture, and "repairing" it would give it
      the next one.
    So a pattern counts only if the fresh VIs 2 before and 2 after are normal."""
    pats = repeat_patterns(direct, vis, dup)
    s = set(pats)
    return [v for v in pats if v - 2 not in s and v + 2 not in s]


def video_frame_for_vi(tm: TimeMap, pts: np.ndarray) -> dict[int, int]:
    """VI -> video frame index, same rule as :func:`video_targets`."""
    vis = tm.vis(pts)
    direct: dict[int, int] = {}
    for k, v in enumerate(vis):
        direct.setdefault(int(v), k)
    idx = dict(direct)
    for v, k in direct.items():
        if v - 1 not in direct:
            idx[v - 1] = k
    return idx


def _coarse(feats: np.ndarray) -> np.ndarray:
    """(N, 2, 60, 80) -> (N, 300): gray channel pooled to 20x15."""
    g = feats[:, 0]
    return g.reshape(len(g), 15, 4, 20, 4).mean(axis=(2, 4)).reshape(len(g), -1)


def offset_costs(rel: np.ndarray, vfeats: np.ndarray, ref: dict[int, np.ndarray],
                 candidates: Optional[np.ndarray] = None, min_overlap: Optional[int] = None,
                 decay: Optional[float] = None) -> list[tuple[float, int, int]]:
    """Score every ``vi0`` (VI of video frame 0) against emulator reference
    frames ``ref`` (VI -> features). Returns ``[(cost, vi0, overlap)]`` sorted
    by cost. The cost is the (weighted) mean coarse squared difference over
    the video frames that land on a reference VI. ``decay`` (in VIs) weights
    early reference VIs more (the savestate-start reference is only exact for
    its first frames)."""
    rv = np.array(sorted(ref))
    r0, r1 = int(rv[0]), int(rv[-1])
    lut = np.full(r1 - r0 + 1, -1, np.int64)
    lut[rv - r0] = np.arange(len(rv))
    R = _coarse(np.stack([ref[int(v)] for v in rv]))
    V = _coarse(vfeats)
    if candidates is None:
        candidates = np.arange(r0 - int(rel[-1]), r1 + 1)
    span = int(np.searchsorted(rel, rel[0] + (r1 - r0), side="right"))
    if min_overlap is None:
        # frames the video could put into the reference window (fps-aware)
        min_overlap = max(2, min(span, len(rv)) // 2)
    out = []
    for c in candidates:
        j = c + rel - r0
        ok = (j >= 0) & (j < len(lut))
        ks = np.nonzero(ok)[0]
        if len(ks) < min_overlap:
            continue
        ri = lut[j[ks]]
        m = ri >= 0
        ks, ri = ks[m], ri[m]
        if len(ks) < min_overlap:
            continue
        d = ((V[ks] - R[ri]) ** 2).mean(axis=1)
        if decay:
            w = np.exp(-(rv[ri] - r0) / decay)
            cost = float((d * w).sum() / w.sum())
        else:
            cost = float(d.mean())
        out.append((cost, int(c), int(len(ks))))
    out.sort()
    return out


def vi_costs(tm: TimeMap, pts: np.ndarray, vfeats: np.ndarray, ref: dict[int, np.ndarray]) -> dict[int, float]:
    """VI -> full pixel distance between the reference frame and the video frame mapped there."""
    idx = video_frame_for_vi(tm, pts)
    return {v: pixel_distance(vfeats[idx[v]], f) for v, f in ref.items() if v in idx}


def full_cost(tm: TimeMap, pts: np.ndarray, vfeats: np.ndarray, ref: dict[int, np.ndarray]) -> tuple[float, int]:
    """Mean full pixel distance between reference VIs and the video frames mapped there."""
    ds = list(vi_costs(tm, pts, vfeats, ref).values())
    return (float(np.mean(ds)) if ds else float("inf")), len(ds)


def paired_t(best: dict, other: dict) -> float:
    """How clearly ``other`` is worse than ``best``: paired t statistic of
    ``other - best`` over their common keys (``inf`` if it is worse on every key
    by the same amount, ``nan`` with fewer than 2 common keys). Unlike a ratio of
    mean costs it stays meaningful when both costs sit on a nonzero floor (for
    example a video from another graphics plugin)."""
    keys = sorted(set(best) & set(other))
    if len(keys) < 2:
        return float("nan")
    d = np.array([other[k] - best[k] for k in keys], np.float64)
    if not np.all(np.isfinite(d)):
        return float("inf")
    sd = float(d.std(ddof=1))
    if sd == 0.0:
        return float("inf") if d.mean() > 0 else 0.0
    return float(d.mean() / (sd / np.sqrt(len(d))))
