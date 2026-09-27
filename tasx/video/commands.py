"""Video CLI commands (registered by :mod:`tasx.cli`).

    tasx render-gt  runs/basic [-o runs/basic/video/gt60.mkv] [--power-on]
    tasx degrade    runs/basic/video/gt60.mkv [-o runs/basic/video] [--rungs r2_30even,...]
    tasx calibrate  VIDEO [--mode state|power-on] [-o VIDEO.calib.json] [--crop x,y,w,h]
    tasx search     runs/basic --scorer pixel --video VIDEO [--calib VIDEO.calib.json] ...
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

# degradation ladder (PLAN.md 10.2 rungs 1-4) as ffmpeg arguments applied to the
# lossless 60 fps ground-truth video. ``None`` = the source itself.
_X264 = ["-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p"]
_LOSSLESS = ["-c:v", "libx264rgb", "-qp", "0", "-preset", "veryfast", "-pix_fmt", "rgb24"]
_EVEN = "select=not(mod(n\\,2)),setpts=N/30/TB"
_ODD = "select=mod(n\\,2),setpts=N/30/TB"
_UP = "scale=1440:1080:flags=lanczos"
_PILLAR = _UP + ",pad=1920:1080:240:0:black"
RUNGS: dict[str, tuple[str, list]] = {
    "r1_lossless60": ("mkv", []),
    "r2_30even": ("mkv", ["-vf", _EVEN, "-r", "30", *_LOSSLESS]),
    "r2_30odd": ("mkv", ["-vf", _ODD, "-r", "30", *_LOSSLESS]),
    "r3_crf23": ("mp4", [*_X264, "-crf", "23"]),
    "r3_crf28": ("mp4", [*_X264, "-crf", "28"]),
    "r4_1440_crf23": ("mp4", ["-vf", _UP, *_X264, "-crf", "23"]),
    "r4_pillar1080_crf23": ("mp4", ["-vf", _PILLAR, *_X264, "-crf", "23"]),
    # the M4 exit criterion: 30 fps + H.264 + upscaled, all at once
    "r4_pillar1080_30odd_crf28": ("mp4", ["-vf", _ODD + "," + _PILLAR, "-r", "30", *_X264, "-crf", "28"]),
}


def _rom(args) -> str:
    rom = args.rom or os.environ.get("SM64_ROM")
    if not rom:
        sys.exit("give --rom or set SM64_ROM")
    return rom


def cmd_render_gt(args) -> None:
    from pym64 import Emulator

    from .. import groundtruth as G
    from .render import render_run

    run_dir = Path(args.run)
    gt = G.load(run_dir / "gt.npz")
    out = Path(args.out) if args.out else run_dir / "video" / ("gt60_poweron.mkv" if args.power_on else "gt60.mkv")
    with Emulator(_rom(args), video=args.video_plugin) as emu:
        start, prefix = G.start_state(emu, Path(args.start_cache))
        meta = render_run(emu, gt["inputs"], out, start=start, prefix=prefix if args.power_on else None,
                          progress=lambda n: print(f"  {n} frames", flush=True))
    # Timing must match the ground truth for any plugin: every poll lands on the same VI.
    timing_ok = meta["poll_vis"] == [int(v) for v in gt["vi"]]
    if args.video_plugin == "rice":
        # same plugin the ground truth was recorded with: the whole RDRAM matches too
        ok = timing_ok and meta["final_hash"] == int(gt["hash"][-1])
        check = "final state matches ground truth"
    else:
        # another plugin writes its own framebuffer/depth data into RDRAM, so the
        # RDRAM hash differs on every poll even though the game runs identically
        # (checked: same VI per poll and same Mario/camera state on all 271 polls
        # with glide64mk2). Only the timing is checked here.
        ok = timing_ok
        check = "timing matches ground truth (RDRAM hash not comparable across plugins)"
    print(f"wrote {out} [{args.video_plugin}]: {meta['frames']} frames at 60 fps, first VI {meta['first_vi']}, "
          f"{meta['polls']} polls; {check}: {ok}"
          + (f"; prefix reaches the start VI: {meta['prefix_reaches_start_vi']}" if args.power_on else ""))
    if not ok:
        sys.exit("rendered run does not reproduce the ground truth")


def cmd_degrade(args) -> None:
    src = Path(args.video)
    out_dir = Path(args.out) if args.out else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    names = args.rungs.split(",") if args.rungs else list(RUNGS)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found (install it with your package manager, e.g. `sudo pacman -S ffmpeg`)")
    for name in names:
        ext, extra = RUNGS[name]
        dst = out_dir / f"{name}.{ext}"
        if not extra:
            if dst.resolve() != src.resolve():
                shutil.copyfile(src, dst)
        else:
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-threads", "2", *extra, "-an", str(dst)]
            subprocess.run(cmd, check=True)
        print(f"{name:28s} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


def _parse_crop(s):
    from .features import Geometry

    if not s:
        return None
    x, y, w, h = (float(v) for v in s.split(","))
    return Geometry(x, y, w, h)


def cmd_calibrate(args) -> None:
    from pym64 import Emulator

    from .. import groundtruth as G
    from ..align.calibrate import calibrate

    video = Path(args.video)
    out = Path(args.out) if args.out else video.with_suffix(".calib.json")
    with Emulator(_rom(args), video=args.search_plugin) as emu:
        start, _ = G.start_state(emu, Path(args.start_cache))
        cal = calibrate(video, emu, start, args.mode, geometry=_parse_crop(args.crop), ecc=not args.no_ecc,
                        auto_mask=not args.no_auto_mask,
                        mask_rects=[(g.x, g.y, g.w, g.h) for g in map(_parse_crop, args.mask or [])])
    cal.save(out)
    print(f"wrote {out}: vi0 {cal.vi0}, fps {cal.fps}, phase {cal.phase}, "
          f"geometry ({cal.geometry.x:.1f}, {cal.geometry.y:.1f}, {cal.geometry.w:.1f}, {cal.geometry.h:.1f}), "
          f"synced distance {cal.align_cost:.4f}, margin x{cal.align_margin:.1f}, paired t {cal.align_t:.1f}"
          + (f" -- AMBIGUOUS, tied with vi0 {cal.tied}" if cal.ambiguous else ""))
    if args.check_gt:
        from ..align.calibrate import targets_from_video

        gt = G.load(Path(args.check_gt) / "gt.npz")
        tg = targets_from_video(video, cal)
        if cal.mask_boxes:
            print("note: gt.npz holds unmasked features, so with an overlay mask the distances below "
                  "include the mask's effect on normalisation (not zero even in sync)")
        from ..observe import pixel_distance

        ds = [pixel_distance(tg[int(v)], gt["pix"][i]) for i, v in enumerate(gt["vi"]) if int(v) in tg]
        print(f"video targets vs ground-truth frames: {len(ds)}/{len(gt['vi'])} polls covered, "
              f"distance mean {np.mean(ds):.4f} max {np.max(ds):.4f}")


def cmd_overlay(args) -> None:
    import json

    from .. import groundtruth as G
    from .overlay import overlay_video

    src = Path(args.video)
    meta = json.loads(src.with_suffix(".json").read_text())      # written by render-gt
    gt = G.load(Path(args.run) / "gt.npz")
    out = Path(args.out) if args.out else src.with_name(src.stem + "_overlay.mkv")
    m = overlay_video(src, out, meta["first_vi"], meta["poll_vis"], gt["inputs"],
                      drops=args.drop or (), dups=args.dup or ())
    print(f"wrote {out}: {m['frames_out']} of {m['frames_in']} frames; "
          f"dropped VIs {m['dropped_vis']}, duplicated VIs {m['duplicated_vis']}")


def cmd_preflight(args) -> None:
    import json

    from pym64 import Emulator

    from .. import groundtruth as G
    from .preflight import format_report, report_dict, run_preflight

    video = Path(args.video)
    with Emulator(_rom(args), video=args.search_plugin) as emu:
        start, _ = G.start_state(emu, Path(args.start_cache))
        rep = run_preflight(video, emu, start, args.mode, args.out)
    print(format_report(rep))
    if args.json:
        Path(args.json).write_text(json.dumps(report_dict(rep), indent=1))
    if rep.verdict == "NO-GO":
        sys.exit(1)


def video_search_targets(args, run_dir: Path, gt: dict, n: int, lookahead: int) -> dict:
    """``tasx search --video``: targets from the calibrated video instead of ``gt.npz``."""
    from ..align.calibrate import Calibration, targets_from_video

    video = Path(args.video)
    cal = Calibration.load(args.calib or video.with_suffix(".calib.json"))
    vis = gt["vi"][: n + lookahead]
    tg = targets_from_video(video, cal, vi_min=int(vis[0]) - 2, vi_max=int(vis[-1]) + 1)
    missing = [int(v) for v in vis[:n] if int(v) not in tg]
    print(f"video targets: {len(tg)} VIs from {video.name} (vi0 {cal.vi0}, fps {cal.fps}); "
          f"{len(missing)} of {n} poll VIs without a frame", flush=True)
    if getattr(cal, "ambiguous", False):
        print(f"WARNING: the calibration's offset is ambiguous (vi0 {cal.vi0} vs {cal.tied}, "
              f"paired t {cal.align_t:.1f}); results may be shifted by a poll", flush=True)
    if not args.out:
        args.out = str(run_dir / f"result_pixel_video_{video.stem}")
    return tg


def add_search_args(p) -> None:
    p.add_argument("--video", help="score against this calibrated video (implies --scorer pixel)")
    p.add_argument("--calib", help="calibration JSON (default: VIDEO.calib.json)")


def add_commands(sub) -> None:
    p = sub.add_parser("render-gt", help="render a ground-truth run to a lossless 60 fps video")
    p.add_argument("run")
    p.add_argument("-o", "--out")
    p.add_argument("--power-on", action="store_true", help="start at power-on (prefix + run)")
    p.add_argument("--video-plugin", default="rice", choices=["rice", "glide64mk2"],
                   help="graphics plugin that renders the source video (PLAN.md 10.2 rung 5: "
                        "differs from --search-plugin on tasx search)")
    p.set_defaults(fn=cmd_render_gt)
    p = sub.add_parser("preflight", help="analyse a video before searching: timing, drops, overlays, "
                       "calibration confidence, rendering floor; saves the calibration")
    p.add_argument("video")
    p.add_argument("--mode", default="auto", choices=["auto", "power-on", "state"],
                   help="auto: power-on if the video starts at boot, else the start savestate")
    p.add_argument("-o", "--out", help="calibration JSON to write (default: VIDEO.calib.json)")
    p.add_argument("--json", help="also write the pre-flight report as JSON")
    p.add_argument("--search-plugin", default="rice", choices=["rice", "glide64mk2"],
                   help="graphics plugin the search will use")
    p.set_defaults(fn=cmd_preflight)
    p = sub.add_parser("overlay", help="burn in a timer and input display, drop/duplicate frames "
                       "(PLAN.md 10.2 rung 6)")
    p.add_argument("video", help="lossless video from render-gt (its .json gives the VI layout)")
    p.add_argument("run", help="run directory with gt.npz (inputs for the input display)")
    p.add_argument("-o", "--out")
    p.add_argument("--drop", type=int, action="append", metavar="VI", help="drop the frame at this VI")
    p.add_argument("--dup", type=int, action="append", metavar="VI",
                   help="replace the frame at this VI with a repeat of the previous one")
    p.set_defaults(fn=cmd_overlay)
    p = sub.add_parser("degrade", help="build degradation-ladder videos (PLAN.md 10.2) with ffmpeg")
    p.add_argument("video")
    p.add_argument("-o", "--out")
    p.add_argument("--rungs", help="comma-separated subset of: " + ",".join(RUNGS))
    p.set_defaults(fn=cmd_degrade)
    p = sub.add_parser("calibrate", help="crop/scale/colour/vi0/phase of a video")
    p.add_argument("video")
    p.add_argument("--mode", default="state", choices=["state", "power-on"],
                   help="video starts at the start savestate (PoC) or at power-on")
    p.add_argument("-o", "--out")
    p.add_argument("--crop", help="override geometry: x,y,w,h of the 640x480 emulator frame in video pixels")
    p.add_argument("--no-ecc", action="store_true")
    p.add_argument("--check-gt", metavar="RUN", help="compare the video targets with RUN/gt.npz")
    p.add_argument("--mask", action="append", metavar="X,Y,W,H",
                   help="ignore this rectangle (video pixels), e.g. a burned-in overlay; repeatable")
    p.add_argument("--no-auto-mask", action="store_true",
                   help="don't propose overlay masks automatically (power-on mode)")
    p.add_argument("--search-plugin", default="rice", choices=["rice", "glide64mk2"],
                   help="graphics plugin used to render the reference frames calibration aligns "
                        "against - should match `tasx search`'s --search-plugin, not necessarily "
                        "the source video's own plugin (PLAN.md 10.2 rung 5)")
    p.set_defaults(fn=cmd_calibrate)
