"""Fit the intro button presses (START at the title, A at the file select) to the video."""
import sys, time, json
import numpy as np
from pathlib import Path
from pym64 import Emulator, Input, SaveState
from tasx.align.calibrate import Calibration, targets_from_video
from tasx.observe import frame_features, pixel_distance, warm_up_renderer
ROMJ = "/home/sriha/repack-stable-windows-x64/roms/Super Mario 64 (Japan).z64"
CLIP = "runs/gs/gs_0_230.mp4"
cal = Calibration.load(CLIP.replace(".mp4", ".calib.json"))
tg = targets_from_video(CLIP, cal, vi_min=500, vi_max=1100, cache_dir="runs/gs/cache")
print("targets", len(tg), min(tg), max(tg), "vi0", cal.vi0, flush=True)
emu = Emulator(ROMJ)
P0 = 240
emu.reset() if False else None
emu.advance_vi(470)
s0 = emu.save_state(); vi_s0 = emu.vi_count
print("state at vi", vi_s0, "poll", emu.poll_count, flush=True)
warm_up_renderer(emu, s0)
def run(v1, v2, until=1000, hold=1):
    """START on the first poll at VI >= v1, A on the first poll at VI >= v2."""
    emu.load_state(s0)
    ds = []; sp = ap = 0
    while emu.vi_count < until:
        vi = emu.vi_count
        btn = ""
        if vi >= v1 and sp < hold: btn, sp = "START", sp + 1
        elif vi >= v2 and ap < hold: btn, ap = "A", ap + 1
        emu.step(Input(btn))
        vi = emu.vi_count
        if vi in tg and vi >= 560:
            try: ds.append(pixel_distance(frame_features(emu.get_frame()), tg[vi]))
            except Exception: pass
    return float(np.mean(ds)) if ds else 99.0, len(ds)
if __name__ == "__main__":
    res = {}
    t0 = time.time()
    for v1 in range(477, 483):
        for dv in range(30, 46, 1):
            res[(v1, v1 + dv)] = run(v1, v1 + dv)
        best = min((v[0], k) for k, v in res.items() if k[0] == v1)
        print(v1, best, f"{time.time()-t0:.0f}s", flush=True)
    print(sorted((v[0], k) for k, v in res.items())[:8])
