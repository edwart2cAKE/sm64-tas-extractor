"""Pre-flight analysis of a video before the (slow) search: ``tasx preflight``.

Stage 1 reads only the container and a thumbnail pass: timestamps (frame rate,
variable frame rate, dropped frames), the active picture box and its scale,
and a black lead-in. Stage 2 calibrates (a minute at most, no search):
offset and its confidence, overlay mask, rendering floor (synced distance),
and the 60 fps repeat pairing with the repeats the stale-frame rule will
repair.

The verdict only relies on what the degradation ladder has validated
(README "Degradation ladder" and rungs 5-6). Every check reports whether its
value is inside a validated range; anything outside is called untested, not
judged. The thresholds below cite the rung that validated them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..align.calibrate import Calibration, detect_bbox, geometry_from_bbox
from ..align.timemap import fresh_parity, frame_vis_rel, isolated_stale, repeat_patterns
from ..observe import EMU_H, EMU_W, GRAY_WEIGHTS
from .features import duplicates, load_thumbnails
from .reader import iter_frames, probe, read_pts

# rendering floor = calibration's synced distance (pixel distance, 80x60 features),
# measured on the calibration's own reference, so the thresholds depend on the mode.
# power-on: the boot logo (the first 440 VIs, calibrate.POWER_ON_REF_VIS)
FLOOR_SAME_POWER_ON = 0.03       # rungs 1, 4 (lead-in, CRF 28), 6: <= 0.014
FLOOR_VALIDATED_POWER_ON = 0.1   # rung 5 (glide64mk2 vs Rice): 0.074
# state: the greedy input fit from the start savestate
FLOOR_SAME_STATE = 0.1           # rungs 1-4: <= 0.04; no other-plugin rung validated here
# power-on is chosen when the intro is clearly there: offset not ambiguous and the
# logo not wildly off (a mid-game video can't be aligned with the logo at all)
POWER_ON_ACCEPT = 10.0
MASK_AREA_VALIDATED = 0.08   # rung 6: one 8.0% box (timer + input display)
SCALE_VALIDATED = 2.25       # rung 4: 1440x1080 / 1920x1080 pillarboxed (2.25x)
VFR_TOLERANCE = 0.05         # share of irregular frame intervals still counted as constant rate
# measured search speed, beam 8, 12 workers, 16-thread Ryzen 7 6800H:
#   3.3 s/poll: pixel scorer, easy windows (polls 0-45, rungs 5-6: 3.3-4.6)
#   22.3 s/poll: RAM scorer + --repair, the hardest stretch measured (stick circle,
#                polls 340-500, 7 repairs); the pixel scorer was never timed there
SEC_PER_POLL = (3.3, 22.3)


@dataclass
class Check:
    name: str
    value: str
    # "ok" (validated), "caution" (validated but lossy, or not checkable), "untested"
    # (outside the ladder), "fail"; "info" is reported but doesn't affect the verdict
    status: str
    note: str = ""


@dataclass
class Report:
    video: str
    checks: list = field(default_factory=list)
    verdict: str = ""
    mode: str = ""
    calibration: Optional[str] = None
    est_polls: int = 0
    est_hours: tuple = (0.0, 0.0)

    def add(self, *a, **k) -> None:
        self.checks.append(Check(*a, **k))


# ---------------------------------------------------------------------------
# stage 1: the container and the picture, no emulator


def frame_timing(pts: np.ndarray) -> dict:
    """Frame rate class, irregular intervals and dropped frames, from timestamps."""
    if len(pts) < 3:
        return {"kind": "too short", "fps": 0.0, "drops": 0, "irregular": 1.0}
    iv = np.diff(pts) * 60.0                     # intervals in VIs
    med = float(np.median(iv))
    kind = "60" if abs(med - 1) < 0.1 else "30" if abs(med - 2) < 0.2 else "other"
    step = round(med) if kind != "other" else med
    drops = int(np.sum(np.round(iv / step) - 1)) if kind != "other" else 0
    irregular = float(np.mean(np.abs(iv / step - np.round(iv / step)) > 0.25))
    # mean rate: containers round timestamps (Matroska to 1 ms), which skews the median
    span = float(pts[-1] - pts[0])
    fps = (len(pts) - 1 + max(0, drops)) / span if span > 0 else 0.0
    return {"kind": kind, "fps": fps, "drops": max(0, drops),
            "irregular": irregular, "median_interval_vi": med}


def black_leadin(small: np.ndarray, level: float = 8.0) -> int:
    """Frames before the first one whose mean gray exceeds ``level`` (0-255)."""
    lum = (small @ GRAY_WEIGHTS).mean(axis=(1, 2))
    lit = np.nonzero(lum > level)[0]
    return int(lit[0]) if len(lit) else len(small)


def analyse_container(video: Path, rep: Report) -> dict:
    info = probe(video)
    pts = read_pts(video)
    t = frame_timing(pts)
    rep.add("container", f"{info.codec} {info.width}x{info.height}, {len(pts)} frames, "
            f"{(pts[-1] - pts[0]) if len(pts) > 1 else 0:.1f} s", "ok")
    if t["kind"] == "60":
        st, note = "ok", "one frame per VI (validated: rungs 1, 3-6)"
    elif t["kind"] == "30":
        st, note = "ok", "one frame per game frame (validated: rungs 2, 4)"
    else:
        st, note = "untested", "neither 60 nor 30 fps: no rung covers it"
    rep.add("frame rate", f"{t['fps']:.2f} fps", st, note)
    if t["irregular"] > VFR_TOLERANCE:
        rep.add("frame timing", f"{t['irregular']:.0%} irregular intervals", "untested",
                "variable frame rate (e.g. an encode that dropped SM64's repeat frames): "
                "rung 7 territory, not validated")
    if t["drops"]:
        st = "ok" if t["kind"] == "60" else "untested"
        rep.add("dropped frames", f"{t['drops']} (gaps in the timestamps)", st,
                "a dropped poll VI takes the next VI's copy of the same picture (validated: rung 6)"
                if st == "ok" else "only validated for 60 fps")
    # the picture: box, scale, lead-in (these thumbnails are cached for calibrate)
    n_est = len(pts)
    sample = [fr for _, _, fr in iter_frames(video, every=max(1, n_est // 48))]
    bbox = detect_bbox(sample)
    geom = geometry_from_bbox(bbox)
    scale = max(geom.w / EMU_W, geom.h / EMU_H)
    st = "ok" if scale <= SCALE_VALIDATED + 0.01 else "untested"
    pad = "pillarboxed" if geom.x > 1 else "letterboxed" if geom.y > 1 else "full frame"
    rep.add("picture", f"{pad}, scale x{scale:.2f} vs 640x480", st,
            "validated up to x2.25 (rung 4)" if st == "ok" else "larger than any tested video")
    _, small = load_thumbnails(video, geom)
    lead = black_leadin(small)
    if lead:
        rep.add("black lead-in", f"{lead} frames", "ok",
                "power-on calibration handles it (validated: power-on lead-in rung, 37 frames)")
    return {"timing": t, "pts": pts, "geometry": geom, "scale": scale}


# ---------------------------------------------------------------------------
# stage 2: calibration


def _calibrate(video: Path, emu, start, mode: str):
    from ..align.calibrate import calibrate
    return calibrate(video, emu, start, mode, log=lambda s: None)


def choose_calibration(video: Path, emu, start, mode: str) -> tuple[Optional[Calibration], str, str]:
    """``mode`` "auto": power-on if the video starts at boot (the only mode without
    the state-mode offset ambiguity), else the PoC savestate. Returns
    (calibration or None, mode used, why)."""
    if mode in ("power-on", "state"):
        try:
            return _calibrate(video, emu, start, mode), mode, "requested"
        except RuntimeError as e:
            return None, mode, str(e)
    try:
        cal = _calibrate(video, emu, start, "power-on")
        # judged on offset confidence; a high floor is reported, not a reason to switch mode
        if not cal.ambiguous and cal.align_cost <= POWER_ON_ACCEPT:
            return cal, "power-on", "the video starts at power-on"
    except RuntimeError:
        pass
    try:
        return _calibrate(video, emu, start, "state"), "state", "the video does not start at power-on"
    except RuntimeError as e:
        return None, "state", str(e)


def analyse_calibration(video: Path, cal: Calibration, mode: str, rep: Report) -> None:
    rep.add("start", "power-on" if mode == "power-on" else "PoC start savestate", "ok",
            "the intro takes no input, so the offset is unambiguous" if mode == "power-on" else
            "assumes the video starts exactly at --start-cache's savestate")
    if cal.ambiguous:
        rep.add("time offset", f"vi0 {cal.vi0}, tied with {cal.tied} (paired t {cal.align_t:.1f})", "caution",
                "the recovered inputs may be shifted by a poll (validated failure mode: rung 5, state "
                "mode). Use a power-on video if there is one")
    else:
        rep.add("time offset", f"vi0 {cal.vi0} (paired t {cal.align_t:.1f}, ratio x{cal.align_margin:.1f})", "ok")
    f = cal.align_cost
    same = FLOOR_SAME_POWER_ON if mode == "power-on" else FLOOR_SAME_STATE
    other = FLOOR_VALIDATED_POWER_ON if mode == "power-on" else FLOOR_SAME_STATE
    if f <= same:
        st, note = "ok", "matches this emulator setup (validated: rungs 1-4, 6)"
    elif f <= other:
        st, note = "caution", ("renders differently from this emulator, like another graphics plugin "
                               "(validated: rung 5 recovered every action and button, position within "
                               "~1 unit over 45 polls, with a ~1 degree stick ambiguity)")
    else:
        st, note = "untested", (f"further from this emulator than anything tested "
                                f"(validated up to {other} in {mode} mode)")
    note += ("; measured on the boot logo, which understates gameplay differences" if mode == "power-on"
             else "; in state mode this is measured on an approximate reference")
    rep.add("rendering floor", f"synced distance {f:.3f}", st, note)
    if cal.mask_boxes:
        keep = cal.keep()
        assert keep is not None
        area = float((~keep[2:58]).mean())
        st = "ok" if area <= MASK_AREA_VALIDATED + 1e-6 else "untested"
        rep.add("overlays", f"{len(cal.mask_boxes)} masked box(es), {area:.1%} of the viewport", st,
                "validated: rung 6 (timer + input display, 8%)" if st == "ok" else "larger than tested (8%)")
    elif mode == "state":
        rep.add("overlays", "not checked", "caution",
                "overlays are only detected in power-on mode; add --mask x,y,w,h to calibrate if the "
                "video has any")
    else:
        rep.add("overlays", "none found", "ok")
    for n in cal.notes:
        if "overlay mask proposal covers" in n:
            rep.add("overlay proposal", "refused (too large)", "fail", n)
    # the 60 fps repeat pairing and the repeats the stale-frame rule will repair
    pts, small = load_thumbnails(video, cal.geometry)
    dup = duplicates(small, keep=cal.keep())
    vis = cal.timemap().vis(pts)
    fresh = fresh_parity(vis, dup)
    if fresh is not None:
        every = {int(v): k for k, v in enumerate(vis)}
        pats = repeat_patterns(every, vis, dup)
        stale = isolated_stale(every, vis, dup)
        rep.add("stale frames", f"{len(stale)} isolated repeat(s) on picture VIs", "ok",
                "repaired from the next VI's copy (validated: rung 6)" if stale else
                "SM64's 60 fps pairing found, no stale captures")
        if len(pats) > len(stale):
            rep.add("pairing shifts", f"{len(pats) - len(stale)} VI(s) in runs", "info",
                    "stretches where SM64 itself shifts its pictures (a lag frame flips the pairing, "
                    "or pictures appear a VI after their poll, e.g. level entry); left alone, and on "
                    "the clean power-on renders the rule changes no poll VI target anywhere")
    elif frame_vis_rel(pts).size and np.median(np.diff(frame_vis_rel(pts))) >= 2:
        rep.add("repeated frames", f"{int(dup.sum())} frame(s) repeat the previous one", "info",
                "normal for static scenes; at 30 fps a stale capture looks the same and is not "
                "repaired (untested)")


def verdict(rep: Report) -> str:
    st = {c.status for c in rep.checks}
    if "fail" in st:
        return "NO-GO"
    if "untested" in st:
        return "UNTESTED (outside the validated ladder; the search may still work)"
    if "caution" in st:
        return "GO WITH CAUTION"
    return "GO"


def run_preflight(video: "str | Path", emu, start, mode: str = "auto",
                  out: "str | Path | None" = None) -> Report:
    video = Path(video)
    rep = Report(str(video))
    stage1 = analyse_container(video, rep)
    cal, used, why = choose_calibration(video, emu, start, mode)
    rep.mode = used
    if cal is None:
        rep.add("calibration", f"failed ({used} mode)", "fail", why)
    else:
        rep.add("calibration", f"{used} mode", "ok", why)
        analyse_calibration(video, cal, used, rep)
        path = Path(out) if out else video.with_suffix(".calib.json")
        cal.save(path)
        rep.calibration = str(path)
        dur = float(stage1["pts"][-1] - stage1["pts"][0]) if len(stage1["pts"]) > 1 else 0.0
        rep.est_polls = int(dur * 30)
        rep.est_hours = tuple(round(rep.est_polls * s / 3600, 1) for s in SEC_PER_POLL)
    rep.verdict = verdict(rep)
    return rep


def format_report(rep: Report) -> str:
    mark = {"ok": "  ok ", "info": " info", "caution": " CAUT", "untested": " UNTS", "fail": " FAIL"}
    lines = [f"pre-flight: {rep.video}"]
    for c in rep.checks:
        lines.append(f"[{mark[c.status]}] {c.name:16s} {c.value}")
        if c.note:
            lines.append(f"        {c.note}")
    lines.append(f"verdict: {rep.verdict}")
    if rep.calibration:
        lines.append(f"calibration saved: {rep.calibration}")
        lines.append(f"search: tasx search RUN --video {rep.video} --calib {rep.calibration} --workers 12"
                     "   (RUN: run directory; the PoC search still needs its gt.npz)")
        lines.append(f"estimate: ~{rep.est_polls} polls, {rep.est_hours[0]}-{rep.est_hours[1]} h at "
                     f"{SEC_PER_POLL[0]}-{SEC_PER_POLL[1]} s/poll (12 workers, machine-dependent: easy "
                     f"stretches measured with the pixel scorer, the hard end with the RAM scorer + "
                     f"repair; pixel-scorer speed on hard stretches is untested)")
    return "\n".join(lines)


def report_dict(rep: Report) -> dict:
    return asdict(rep)
