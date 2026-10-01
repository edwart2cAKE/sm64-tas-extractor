"""Search an RTA clip (no ground truth): targets from the calibrated video, beam from a
start state; writes inputs, an m64 and the per-poll distance.

Loads re-sync the timeline: the emulator that recorded the video can spend a
different number of VIs loading a room (a door: 16 VIs fewer than Mupen64Plus).
The search runs in segments; a segment stops when a load (polls with no new frame)
is followed by a rising distance. Then the shift that best matches the best path's
post-load frames is measured, the targets after the load are re-keyed by it, and
the search restarts at the end of the load.
usage: search_rta.py OUT POLLS [start=STATE] [extra Params as key=value]"""
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pym64 import Emulator, SaveState
from pym64.pool import EmulatorPool
from pym64.sm64 import SM64
from tasx import repair as R
from tasx import search as S
from tasx.align.calibrate import Calibration, targets_from_video
from tasx.observe import Targets, frame_features, pixel_distance, warm_up_renderer
from tasx.sm64.state import GameplayHasher

ROM = "/home/sriha/repack-stable-windows-x64/roms/Super Mario 64 (Japan).z64"
CLIP = "runs/gs/gs_0_230.mp4"
SHIFT_RANGE = range(-90, 91)
RESYNC_POLLS = 6          # post-load frames used to measure the shift
LOSS_D0 = 5.0             # after a load, a best distance above this (3 polls running) means "out of sync"
LOSS_WITHIN = 10          # ... within this many polls of the load
RP_REL, RP_ABS, RP_BACK, RP_CMA = 1.8, 6.0, 30, True    # desync repair (tasx/repair.py)
CHUNK = 300               # polls per search call: workers only hold the targets of a window (memory)
LOAD_VIS = 8              # a load: one poll spanning at least this many VIs (the game doesn't poll while loading)
FREEZE_RUN = 3            # a video freeze: at least this many consecutive repeated frames; their targets are dropped


class LoadStop:
    """External stop for R.search: a load (one poll spanning >= LOAD_VIS VIs) followed by
    rising distance within LOSS_WITHIN polls. State is per S.run segment (``pos`` changes
    when a repair restarts the search)."""

    def __init__(self):
        self.pos = None
        self.gap_rel = None
        self.gap = None            # poll index (relative to the R.search start) of the load

    def __call__(self, res, pos, seg_state):
        if pos != self.pos:
            self.pos, self.gap_rel = pos, None
        d = [s.best_d0 for s in res.log]
        prev = res.log[-2].vi if len(res.log) > 1 else seg_state.vi_count
        if res.log[-1].vi - prev >= LOAD_VIS:        # a load (not just a lag or missing target)
            self.gap_rel = len(d) - 1
        if self.gap_rel is None:
            return False
        after = [x for x in d[self.gap_rel:self.gap_rel + LOSS_WITHIN] if np.isfinite(x)]
        hit = len(after) >= 3 and len(d) - self.gap_rel <= LOSS_WITHIN and all(x > LOSS_D0 for x in after[-3:])
        if hit:
            self.gap = pos + self.gap_rel
        return hit


def video_caps(clip: str, geometry, cache: str) -> np.ndarray:
    """(n_frames, 3) Mario cap (x, y, area) per video frame in emulator pixels, NaN where none."""
    import cv2

    from tasx.locate import locate_cap
    path = Path(cache) / (Path(clip).stem + "_caps.npy")
    if path.exists():
        return np.load(path)
    cap = cv2.VideoCapture(clip)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        c = locate_cap(geometry.to_emu(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), size=(640, 480)))
        out.append(c if c is not None else (np.nan,) * 3)
    arr = np.array(out, np.float32)
    np.save(path, arr)
    return arr


def shifted(video: dict, shifts: list[tuple[int, int]], keep, vi_lo: "int | None" = None,
            vi_hi: "int | None" = None, caps: "dict | None" = None) -> Targets:
    """Targets keyed by the emulator's VI: from VI ``v0`` on, emulator VI v shows
    video VI v + shift (the last (v0, shift) with v0 <= v applies)."""
    out = {}
    lo = min(video) - 200 if vi_lo is None else vi_lo
    hi = max(video) + 200 if vi_hi is None else vi_hi
    for v in range(lo, hi):
        sh = 0
        for v0, s in shifts:
            if v >= v0:
                sh = s
        if v + sh in video:
            out[v] = video[v + sh]
    t = Targets(out, keep=keep)
    if caps is not None:
        t.cap = {v: caps.get(v + sh) for v in out}
    return t


def replay(emu, g, state, inputs):
    """(vi, features or None, action) per poll."""
    emu.load_state(state)
    rows = []
    for v in inputs:
        emu.set_input(int(v))
        emu.advance_poll()
        try:
            f = frame_features(emu.get_frame())
        except Exception:
            f = None
        rows.append((emu.vi_count, f, g.mario().action))
    return rows


def main():
    out, n = Path(sys.argv[1]), int(sys.argv[2])
    args = dict(a.split("=", 1) for a in sys.argv[3:])
    start_path = args.pop("start", "runs/gs/ctrl.state")
    global args_shift0, args_resume
    args_shift0 = args.pop("shift0", "0")
    args_resume = args.pop("resume", None)
    pilot_path, pilot_skip = args.pop("pilot", None), int(args.pop("pilot_skip", "0"))
    global args_norepair, args_cma, args_maxrep, args_back, args_gens
    args_back = int(args.pop("back", str(RP_BACK)))
    args_gens = int(args.pop("gens", "30"))
    global args_force
    args_force = args.pop("force", "0") == "1"
    args_norepair = args.pop("norepair", "0") == "1"
    args_cma = args.pop("cma", "1") == "1"
    args_maxrep = int(args.pop("maxrep", "200"))
    kw = {k: eval(v) for k, v in args.items()}
    p = S.Params(**{**dict(beam=8, pair_toggles=True, greedy_slots=4, button_slots=4, prior_weight=0.4,
                           repeat_prior=0.5, mag_refine=True, twin_cap=1, clip=25.0,
                           press_mags=(12.0, 18.0, 24.0)), **kw})
    cal = Calibration.load(CLIP.replace(".mp4", ".calib.json"))
    start = SaveState.from_bytes(Path(start_path).read_bytes())
    prefix = np.load("runs/gs/ctrl.prefix.npy")          # power-on inputs up to ctrl.state
    video = targets_from_video(CLIP, cal, cache_dir="runs/gs/cache")
    keep = getattr(video, "keep", None)
    # capture freezes (the recording software repeating one frame, e.g. through a
    # door's cutscene) carry no timing: drop those targets and let the search coast
    from tasx.align.timemap import video_frame_for_vi
    from tasx.video.features import duplicates, load_thumbnails
    pts, small = load_thumbnails(CLIP, cal.geometry, "runs/gs/cache")
    dup = duplicates(small, keep=keep)
    frozen = np.zeros(len(dup), bool)
    i = 0
    while i < len(dup):
        j = i
        while j < len(dup) and dup[j]:
            j += 1
        if j - i >= FREEZE_RUN:
            frozen[i - 1:j] = True             # the frame repeated, and its repeats
        i = j + 1
    vmap = video_frame_for_vi(cal.timemap(), pts)
    capframes = video_caps(CLIP, cal.geometry, 'runs/gs/cache')
    caps_vi = {v: (None if np.isnan(capframes[vmap[v]][0]) else tuple(capframes[vmap[v]])) for v in video
               if v in vmap and vmap[v] < len(capframes)}
    dropped = [v for v in list(video) if v in vmap and frozen[vmap[v]]]
    for v in dropped:
        del video[v]
    print(f"{int(frozen.sum())} frozen video frames ({len(dropped)} targets dropped)", flush=True)
    shifts: list[tuple[int, int]] = [(0, int(args_shift0))] if args_shift0 else []
    out.mkdir(parents=True, exist_ok=True)
    committed: list[int] = []
    repairs_all: list = []
    rp = R.RepairParams(relative=RP_REL, abs_min=RP_ABS, back=args_back, beyond=10, generations=args_gens, max_repairs=0 if args_norepair else args_maxrep,
                        cma=args_cma, force_cma=args_force)
    logs: list = []
    t0 = time.time()
    with Emulator(ROM) as emu, EmulatorPool(12, ROM) as pool:
        warm_up_renderer(emu, start)
        g = SM64(emu)
        state = start
        if pilot_path:                      # a previous pass's intents, replayed to judge candidates (S.pilot_rollout)
            from tasx.sm64.stick import stick_table
            raws = np.load(pilot_path)[pilot_skip:]
            p = replace(p, pilot=S.pilot_intents(emu, g, stick_table(emu.rdram), start, raws))
            print(f"pilot: {len(raws)} polls from {pilot_path}, horizon {p.pilot_horizon}", flush=True)
        resume = args_resume
        if resume:
            committed = [int(v) for v in np.load(Path(resume) / "partial.npy")]
            shifts[:] = [tuple(x) for x in json.loads((Path(resume) / "partial_shifts.json").read_text())]
            emu.load_state(state)
            for v in committed:
                emu.set_input(int(v))
                emu.advance_poll()
            state = emu.save_state()
            print(f"resumed {len(committed)} polls from {resume}, shifts {shifts}", flush=True)
        while len(committed) < n:
            pos = len(committed)
            n_chunk = min(n - pos, CHUNK)
            targets = shifted(video, shifts, keep, state.vi_count - 80, state.vi_count + 2 * n_chunk + 400,
                               caps_vi if p.cap_weight > 0 else None)
            emu.load_state(state)
            h = GameplayHasher(emu.rdram)()
            lstop = LoadStop()
            info: dict = {}

            def ckpt(inputs, committed=committed):
                np.save(out / "partial.npy", np.array(committed + list(inputs), np.uint32))
                (out / "partial_shifts.json").write_text(json.dumps(shifts))

            def progress(s, pos=pos):
                if (pos + s.depth) % 10 == 0:
                    print(f"poll {pos + s.depth:4d}/{n} beam {s.beam:3d} cost {s.best_cost:8.2f} "
                          f"d0 {s.best_d0:6.2f} {s.seconds:5.1f}s", flush=True)

            def make_runner(par, st, targets=targets):
                return S.PoolRunner(pool, "pixel", targets, par, st)

            inputs, logs_seg, reps, _ = R.search(make_runner, emu, state, n_chunk, p, rp, progress,
                                                 external_stop=lstop, info=info, checkpoint=ckpt)
            seg = list(inputs)
            repairs_all += [(pos, r) for r in reps]
            if not info.get("external"):           # ran to the end of the chunk without a re-sync
                committed += seg
                logs += [replace(s, depth=pos + s.depth) for s in logs_seg]
                if len(committed) >= n:
                    break
                emu.load_state(state)
                for v in seg:
                    emu.set_input(int(v))
                    emu.advance_poll()
                state = emu.save_state()
                continue
            # a load, then out of sync: measure the shift on the post-load frames
            rows = replay(emu, g, state, seg)
            gap = lstop.gap
            # the load itself: the latest poll near the gap that spans many VIs (a
            # missing target, e.g. a duplicated video frame, also gives no distance)
            prev_vi = [state.vi_count] + [r[0] for r in rows[:-1]]
            jumps = [i for i in range(max(0, gap - 2), len(rows)) if rows[i][0] - prev_vi[i] >= LOAD_VIS]
            end = next((i for i in range(jumps[-1], len(rows)) if rows[i][1] is not None), None) if jumps else None
            if end is None:
                print(f"no-distance poll {pos + gap} without a load: no re-sync, continuing", flush=True)
                committed += seg
                logs += [replace(s, depth=pos + s.depth) for s in logs_seg]
                emu.load_state(state)
                for v in seg:
                    emu.set_input(int(v))
                    emu.advance_poll()
                state = emu.save_state()
                continue
            use = [(vi, f) for vi, f, _ in rows[end:end + RESYNC_POLLS] if f is not None]
            base = shifts[-1][1] if shifts else 0
            best = min(SHIFT_RANGE, key=lambda s: float(np.mean(
                [pixel_distance(f, video[vi + s]) if (vi + s) in video else 25.0 for vi, f in use])))
            vi_from = rows[end][0] - 1
            if best == base:
                # not a timing shift after all: keep the segment and go on
                print(f"gap at poll {pos + gap}: no timeline shift, continuing", flush=True)
                committed += seg
                logs += [replace(s, depth=pos + s.depth) for s in logs_seg]
                emu.load_state(state)
                for v in seg:
                    emu.set_input(int(v))
                    emu.advance_poll()
                state = emu.save_state()
                continue
            print(f"load at poll {pos + jumps[-1]} ({rows[jumps[-1]][0] - prev_vi[jumps[-1]]} VIs): frames resume at poll {pos + end} (VI {rows[end][0]}); "
                  f"timeline shift {best:+d} VIs (was {base:+d})", flush=True)
            shifts.append((vi_from, best))
            # keep the inputs up to the end of the load (chosen before the shift mattered)
            committed += seg[:end]
            logs += [replace(s, depth=pos + s.depth) for s in logs_seg[:end]]
            emu.load_state(state)
            for v in seg[:end]:
                emu.set_input(int(v))
                emu.advance_poll()
            state = emu.save_state()
        ins = np.array(committed[:n], np.uint32)
        np.save(out / "inputs.npy", ins)
        with open(out / "log.jsonl", "w") as f:
            for s in logs:
                f.write(json.dumps(asdict(s)) + "\n")
        (out / "shifts.json").write_text(json.dumps(shifts))
        emu.make_movie(np.concatenate([prefix, ins]), vi_count=start.vi_count + 2 * len(ins) + 400,
                       author="tas-extractor", description=f"RTA extraction from {CLIP}").write(out / "result.m64")
        d0 = [s.best_d0 for s in logs]
        print(f"done in {time.time() - t0:.0f}s; {len(ins)} polls; shifts {shifts}; best-path d0 mean "
              f"{np.nanmean(d0):.2f}, quartiles {np.nanpercentile(d0, [25, 50, 75, 100]).round(2).tolist()}")


if __name__ == "__main__":
    main()
