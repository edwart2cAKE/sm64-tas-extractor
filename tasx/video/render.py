"""Render a ground-truth run to a lossless 60 fps video (one frame per VI).

Timeline (measured, Rice, SM64 gameplay): the game polls and renders in the
same VI interval, so the image changes at the VI right after each poll (the VI
that ``advance_poll`` stops at, and the key of the ground truth) and the next
VI shows the same image again. A 60 fps video therefore holds every game frame
twice; a 30 fps video holds it once, on either VI (the "phase").

Frame ``k`` of the video is the plugin's output at VI ``first_vi + k``, which
is exactly what the search sees at that VI after ``advance_poll``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from pym64 import Input, SaveState

from ..observe import warm_up_renderer
from ..sm64.state import GameplayHasher
from .writer import VideoWriter


def render_run(emu, inputs: np.ndarray, out: "str | Path", *, start: Optional[SaveState] = None,
               prefix: Optional[np.ndarray] = None, tail_vis: int = 8, progress=None) -> dict:
    """Play ``inputs`` and write every VI to ``out`` (FFV1 .mkv) plus ``out.json``.

    * ``start`` given: begin at that savestate (the PoC). The first VI after a load
      shows a stale framebuffer, so the video starts at the first VI with a frame
      rendered from ``start`` (``start.vi_count + 2`` in SM64 gameplay).
    * ``prefix`` given (and ``start`` optional, for a check): begin at power-on and
      play ``prefix`` then ``inputs``. VIs before the first render are black.

    ``tail_vis`` extra VIs (neutral input) are rendered after the last poll."""
    out = Path(out)
    inputs = np.asarray(inputs, dtype=np.uint32)
    if prefix is not None:
        emu.reset()
        seq = np.concatenate([np.asarray(prefix, dtype=np.uint32), inputs])
        poll0 = emu.poll_count
    else:
        if start is None:
            raise ValueError("need start or prefix")
        warm_up_renderer(emu, start)
        seq = inputs
        poll0 = start.poll_count
    emu.clear_queue()
    emu.set_input(Input())
    emu.queue_inputs(seq)
    end_poll = poll0 + len(seq)
    first_vi = None
    poll_vis, state_check, final_hash = [], None, None
    gt_poll0 = poll0 + (len(prefix) if prefix is not None else 0)
    black = None
    with VideoWriter(out, fps=60) as w:
        tail = 0
        while emu.poll_count < end_poll or tail < tail_vis:
            polls_before = emu.poll_count
            emu.advance_vi(1)
            if emu.poll_count >= end_poll:
                tail += 1
            new_poll = emu.poll_count != polls_before
            if new_poll and gt_poll0 < emu.poll_count <= end_poll:
                poll_vis.append(emu.vi_count)
            if new_poll and emu.poll_count == end_poll:
                final_hash = int(GameplayHasher(emu.rdram)())
            if prefix is not None and start is not None and emu.poll_count == poll0 + len(prefix) \
                    and state_check is None and polls_before != emu.poll_count:
                state_check = (emu.vi_count == start.vi_count)
            if emu.frames_since_load == 0:
                if prefix is None:
                    continue                    # stale buffer after a savestate load
                if black is None:
                    h, wd = emu.get_frame(allow_stale=True).shape[:2]
                    black = np.zeros((h, wd, 3), np.uint8)
                img = black
            else:
                img = emu.get_frame()
            if first_vi is None:
                first_vi = emu.vi_count
            w.write(img)
            if progress and w.n % 600 == 0:
                progress(w.n)
        n_frames = w.n
    emu.clear_queue()
    if first_vi is None:
        raise RuntimeError(f"no frame was rendered for {out}: nothing to write")
    meta = {
        "video": out.name,
        "fps": 60,
        "first_vi": int(first_vi),
        "frames": int(n_frames),
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "from_power_on": prefix is not None,
        "start_vi": int(start.vi_count) if start is not None else None,
        "start_poll": int(start.poll_count) if start is not None else None,
        "polls": int(len(inputs)),
        "poll_vis": [int(v) for v in poll_vis],
        "final_hash": final_hash,
        "prefix_reaches_start_vi": state_check,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta
