"""Degradation ladder rung 6 (PLAN.md 10.2): burn-in overlays plus dropped and
duplicated frames, applied to a lossless ground-truth video.

* **Timer**: ``m:ss.cc`` from the VI count, so it changes on every VI.
* **Input display**: stick circle with a dot at the stick position, and A / B /
  Z / S / C buttons lit when pressed, driven by the ground-truth inputs (the
  input of the most recent poll at or before the VI; neutral before gameplay).

Both sit inside the SM64 viewport on the left, clear of the HUD (lives, coins
and stars along the top, the camera icon bottom right), as TAS encodes often
place them.

* **Dropped frame** at VI ``v``: not written, and the frames after it keep
  their timestamps (a gap in the PTS, not a shift).
* **Duplicated frame** at VI ``v``: the previous output frame is written again
  in its place, overlay included, as an encoder repeating a frame would.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pym64 import Button, Input

from .features import _cv2
from .reader import iter_frames
from .writer import VideoWriter

TIMER_ORG = (12, 452)             # text baseline, bottom left of the viewport
PAD_CENTER, PAD_R = (52, 380), 30  # stick circle
BUTTONS = [("A", Button.A), ("B", Button.B), ("Z", Button.Z), ("S", Button.START)]
C_BUTTONS = [("^", Button.C_UP), ("v", Button.C_DOWN), ("<", Button.C_LEFT), (">", Button.C_RIGHT)]


def _text(cv2, img, s, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_overlays(img: np.ndarray, vi: int, inp: Input) -> np.ndarray:
    cv2 = _cv2()
    out = img.copy()
    t = vi / 60.0
    _text(cv2, out, f"{int(t // 60)}:{t % 60:05.2f}", TIMER_ORG)
    cx, cy = PAD_CENTER
    cv2.circle(out, (cx, cy), PAD_R, (255, 255, 255), 1, cv2.LINE_AA)
    dot = (cx + int(round(inp.x / 128 * PAD_R)), cy - int(round(inp.y / 128 * PAD_R)))
    cv2.circle(out, dot, 4, (255, 60, 60), -1, cv2.LINE_AA)
    for i, (name, b) in enumerate(BUTTONS):
        on = bool(inp.buttons & b)
        _text(cv2, out, name, (cx + PAD_R + 10 + 18 * i, cy - 8), 0.5,
              (255, 220, 0) if on else (110, 110, 110))
    for i, (name, b) in enumerate(C_BUTTONS):
        on = bool(inp.buttons & b)
        _text(cv2, out, name, (cx + PAD_R + 10 + 18 * i, cy + 16), 0.5,
              (255, 220, 0) if on else (110, 110, 110))
    return out


def overlay_video(src: "str | Path", dst: "str | Path", first_vi: int, poll_vis: list[int],
                  inputs: np.ndarray, drops=(), dups=()) -> dict:
    """Write ``dst`` = ``src`` (frame k shows VI ``first_vi + k``) with overlays,
    dropped frames at the VIs in ``drops`` and duplicated frames at ``dups``.
    ``poll_vis[i]`` is the VI after poll i, which read ``inputs[i]``."""
    drops, dups = set(int(v) for v in drops), set(int(v) for v in dups)
    poll_vis = np.asarray(poll_vis)
    prev = None
    n_in = n_out = 0
    with VideoWriter(dst) as w:
        for k, _, img in iter_frames(src):
            vi = first_vi + k
            i = int(np.searchsorted(poll_vis, vi, side="right")) - 1
            inp = Input.from_value(int(inputs[i])) if i >= 0 else Input()
            frame = draw_overlays(img, vi, inp)
            n_in += 1
            if vi in drops:
                continue                        # gap in the PTS, later frames keep theirs
            if vi in dups and prev is not None:
                frame = prev                    # encoder repeat: overlay included
            w.write(frame, pts=k)
            prev = frame
            n_out += 1
    meta = {"source": Path(src).name, "first_vi": first_vi, "frames_in": n_in, "frames_out": n_out,
            "dropped_vis": sorted(drops), "duplicated_vis": sorted(dups),
            "overlays": {"timer_org": TIMER_ORG, "pad_center": PAD_CENTER, "pad_r": PAD_R}}
    Path(dst).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta
