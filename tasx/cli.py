"""tasx command line (proof of concept).

    tasx gt     --rom SM64.z64 [--script basic] -o runs/basic
    tasx search runs/basic --rom SM64.z64 [--scorer ram|pixel] [--beam 4] [--lookahead 3]
                           [--polls N] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import groundtruth as G
from .evaluate import evaluate, replay_movie_equivalent, replay_movie_matches
from .search import LocalRunner, Params, PoolRunner, run


def _rom(args) -> str:
    rom = args.rom or os.environ.get("SM64_ROM")
    if not rom:
        sys.exit("give --rom or set SM64_ROM")
    return rom


def cmd_gt(args) -> None:
    from pym64 import Emulator

    out = Path(args.out)
    with Emulator(_rom(args)) as emu:
        start, prefix = G.start_state(emu, Path(args.start_cache))
        gt = G.record(emu, start, G.SCRIPTS[args.script]())
    G.save(out / "gt.npz", gt)
    print(f"wrote {out / 'gt.npz'}: {len(gt['inputs'])} polls, VIs {gt['vi'][0]}..{gt['vi'][-1]}")


def _check_worker_masks(pool, targets) -> None:
    """Every worker's scorer must use the coordinator's overlay mask: a mask that
    only one side applies would silently skew every pixel distance."""
    from .search import scorer_mask_cells

    keep = getattr(targets, "keep", None)
    want = 0 if keep is None else int((~keep).sum())
    seen = pool.broadcast(scorer_mask_cells)
    if any(n != want for n in seen):
        sys.exit(f"overlay mask mismatch: coordinator {want} masked cells, workers {seen}")
    if want:
        print(f"overlay mask: {want} feature cells excluded, confirmed in all {len(seen)} workers", flush=True)


def cmd_search(args) -> None:
    from pym64 import Emulator
    from pym64.pool import EmulatorPool

    run_dir = Path(args.run)
    gt = G.load(run_dir / "gt.npz")
    skip = args.start_poll
    gt_inputs_all = gt["inputs"]
    if skip:
        # start from the ground-truth state after `skip` polls (fast iteration on a subset)
        total = len(gt["inputs"])
        gt = {k: (v[skip:] if getattr(v, "shape", ()) and len(v) == total else v) for k, v in gt.items()}
    n = min(args.polls or len(gt["inputs"]), len(gt["inputs"]))
    key = "ram" if args.scorer == "ram" else "pix"
    targets = {int(v): gt[key][i] for i, v in enumerate(gt["vi"][:n + args.lookahead])}
    if getattr(args, "video", None):
        from .video.commands import video_search_targets

        args.scorer = "pixel"
        targets = video_search_targets(args, run_dir, gt, n, args.lookahead)
    params = Params(beam=args.beam, lookahead=args.lookahead, joint_margin=args.joint_margin,
                    extras_margin=None if args.extras_margin < 0 else args.extras_margin,
                    look_margin=args.look_margin, beam_tau=args.beam_tau, beam_min=args.beam_min,
                    press_c=not args.no_c_buttons, pair_toggles=args.pair_toggles,
                    greedy_slots=args.greedy_slots, button_slots=args.button_slots,
                    repeat_prior=args.repeat_prior, mag_refine=args.mag_refine, twin_cap=args.twin_cap,
                    clip=args.clip, press_mags=tuple(args.press_mags),
                    pos_grid=args.pos_grid, bucket_cap=args.bucket_cap,
                    pilot_horizon=args.pilot_horizon, pilot_weight=args.pilot_weight, pilot_top=args.pilot_top,
                    **({} if args.prior_weight is None else {"prior_weight": args.prior_weight}))
    rom = _rom(args)

    emu = Emulator(rom, video=args.search_plugin)
    start, prefix = G.start_state(emu, Path(args.start_cache))
    if skip:
        emu.load_state(start)
        emu.run_inputs([int(v) for v in gt_inputs_all[:skip]])
        start = emu.save_state()
        prefix = np.concatenate([prefix, gt_inputs_all[:skip]]).astype(np.uint32)
    from .sm64.state import GameplayHasher

    if args.pilot:
        import dataclasses

        from pym64.sm64 import SM64

        from .search import pilot_intents
        from .sm64.stick import stick_table

        raws = np.load(args.pilot)[skip:]
        emu.load_state(start)                   # the stick table is read from game RAM
        params = dataclasses.replace(params, pilot=pilot_intents(emu, SM64(emu), stick_table(emu.rdram), start, raws))
        print(f"pilot: {len(raws)} polls from {args.pilot}, horizon {params.pilot_horizon}", flush=True)
    emu.load_state(start)
    start_hash = GameplayHasher(emu.rdram)()

    def progress(s):
        if s.depth % 10 == 0 or s.depth == n:
            print(f"poll {s.depth:4d}/{n}  beam {s.beam:3d}  evals {s.evals:4d}  "
                  f"cost {s.best_cost:8.3f}  d0 {s.best_d0:8.3f}  {s.seconds:5.2f}s", flush=True)

    t0 = time.time()
    repairs = None
    if args.repair:
        from types import SimpleNamespace

        from . import repair as R

        # absolute threshold for the RAM scorer (0.5) or when given explicitly;
        # the pixel scorer triggers relative to its own in-sync floor
        relative = args.repair_factor if (args.repair_threshold is None and args.scorer == "pixel") else None
        rp = R.RepairParams(threshold=0.5 if args.repair_threshold is None else args.repair_threshold,
                            relative=relative, back=args.repair_back,
                            beyond=args.repair_beyond, cma=not args.no_cma, max_repairs=args.max_repairs)

        def search(make_runner):
            inputs, logs, reps, evals = R.search(make_runner, emu, start, n, params, rp, progress)
            return SimpleNamespace(inputs=inputs, log=logs, evals=evals), reps

        if args.workers > 1:
            with EmulatorPool(args.workers, rom, video=args.search_plugin) as pool:
                def make_runner(p, st):
                    r = PoolRunner(pool, args.scorer, targets, p, st)
                    _check_worker_masks(pool, targets)
                    return r
                res, repairs = search(make_runner)
        else:
            res, repairs = search(lambda p, st: LocalRunner(emu, args.scorer, targets, p, st))
    elif args.workers > 1:
        with EmulatorPool(args.workers, rom, video=args.search_plugin) as pool, \
                PoolRunner(pool, args.scorer, targets, params, start) as runner:
            _check_worker_masks(pool, targets)
            res = run(runner, start, start_hash, n, params, progress)
    else:
        with LocalRunner(emu, args.scorer, targets, params, start) as runner:
            res = run(runner, start, start_hash, n, params, progress)
    wall = time.time() - t0

    inputs = np.array(res.inputs if repairs is not None else res.best.inputs(), dtype=np.uint32)
    rep = evaluate(emu, start, gt, list(inputs))
    movie_inputs = np.concatenate([prefix, inputs])
    e2e = replay_movie_matches(emu, movie_inputs, int(gt["hash"][n - 1]))
    e2e_equiv = replay_movie_equivalent(emu, movie_inputs, np.concatenate([prefix, gt["inputs"][:n]]))
    out = Path(args.out) if args.out else run_dir / f"result_{args.scorer}"
    out.mkdir(parents=True, exist_ok=True)
    emu.make_movie(movie_inputs, vi_count=int(gt["vi"][n - 1]), author="tas-extractor",
                   description=f"recovered from {run_dir.name} ({args.scorer} scorer)").write(out / "result.m64")
    np.save(out / "inputs.npy", inputs)
    with open(out / "log.jsonl", "w") as f:
        for s in res.log:
            f.write(json.dumps(asdict(s)) + "\n")
    emu.close()

    summary = [f"scorer {args.scorer} ({args.search_plugin}), beam {args.beam}, "
              f"lookahead {args.lookahead}, workers {args.workers}",
               f"wall time               {wall:.1f} s ({wall / n * 1000:.0f} ms/poll), {res.evals} evaluations",
               *rep.lines(),
               f"m64 replays from power-on to the same final state: {e2e} (equivalent state: {e2e_equiv})"]
    if repairs is not None:
        summary.append(f"repairs                 {len(repairs)}")
        summary += [f"  desync at poll {r.poll}: window [{r.start}, {r.end}) old {r.old_cost:.2f} "
                    f"level1 {r.level1_cost:.2f} level2 {r.level2_cost:.2f} -> {r.chosen}" for r in repairs]
    (out / "report.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"wrote {out}/result.m64")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="tasx")
    ap.add_argument("--rom")
    ap.add_argument("--start-cache", default="runs/ingame.state")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gt", help="generate synthetic ground truth")
    p.add_argument("--script", default="basic", choices=sorted(G.SCRIPTS))
    p.add_argument("-o", "--out", required=True)
    p.set_defaults(fn=cmd_gt)
    p = sub.add_parser("search", help="recover the inputs of a ground-truth run")
    p.add_argument("run")
    p.add_argument("--scorer", default="ram", choices=["ram", "pixel"])
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--lookahead", type=int, default=3)
    p.add_argument("--polls", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--search-plugin", default="rice", choices=["rice", "glide64mk2"],
                   help="graphics plugin the search itself renders with (pixel scorer only; "
                        "PLAN.md 10.2 rung 5 sets this to differ from render-gt's --video-plugin)")
    p.add_argument("--repair", action="store_true",
                   help="desync detection + windowed repair (tasx/repair.py, PLAN.md 5.7)")
    p.add_argument("--repair-threshold", type=float, default=None,
                   help="absolute mean best distance over 3 polls that triggers a repair (default: 0.5 "
                        "with the ram scorer; the pixel scorer uses --repair-factor instead)")
    p.add_argument("--repair-factor", type=float, default=3.0,
                   help="pixel scorer: repair when the recent distance exceeds this multiple of the "
                        "in-sync floor (a low quantile of the best distances so far)")
    p.add_argument("--repair-back", type=int, default=20)
    p.add_argument("--repair-beyond", type=int, default=10)
    p.add_argument("--no-cma", action="store_true", help="repair level 1 only")
    p.add_argument("--max-repairs", type=int, default=12, help="stop repairing after this many")
    p.add_argument("--no-c-buttons", action="store_true",
                   help="don't try C-button (camera) presses as candidates")
    p.add_argument("--pair-toggles", action="store_true",
                   help="also try changing two of A/B/Z on the same poll")
    p.add_argument("--greedy-slots", type=int, default=0,
                   help="extra beam nodes for the best children by path cost without lookahead")
    p.add_argument("--button-slots", type=int, default=0,
                   help="extra beam nodes for the best child of each button set the beam lacks")
    p.add_argument("--prior-weight", type=float, help="weight of the input prior (default 0.05, ram scale)")
    p.add_argument("--repeat-prior", type=float, default=0.0,
                   help="prior cost of changing the raw stick from the previous poll")
    p.add_argument("--mag-refine", action="store_true", help="bisect the stick magnitude (4, 2, 1)")
    p.add_argument("--twin-cap", type=int, default=0,
                   help="at most this many children with the same observation and scores (0 = off)")
    p.add_argument("--clip", type=float, help="pixel scorer: cap on one poll's distance")
    p.add_argument("--press-mags", type=float, nargs="*", default=[],
                   help="also try a newly pressed button with the stick at these partial magnitudes (0-32)")
    p.add_argument("--pilot", help="inputs.npy of a previous pass: re-score the best children by rollouts of it")
    p.add_argument("--pilot-horizon", type=int, default=15)
    p.add_argument("--pilot-weight", type=float, default=0.25)
    p.add_argument("--pilot-top", type=int, default=24)
    p.add_argument("--pos-grid", type=float, default=0.0,
                   help="beam diversity by Mario position on a grid of this many units (0 = off)")
    p.add_argument("--bucket-cap", type=int, default=2, help="max beam nodes per diversity bucket")
    p.add_argument("--start-poll", type=int, default=0,
                   help="start from the ground-truth state after this many polls")
    p.add_argument("--out", help="result directory (default: RUN/result_<scorer>)")
    g = p.add_argument_group("speed options (off by default, see README 'Search speed')")
    g.add_argument("--joint-margin", type=float, help="joint stick search only for button sets "
                   "whose best variant's lookahead is <= best held + this")
    g.add_argument("--extras-margin", type=float, default=1.0,
                   help="extra lookahead continuations only when d0 <= node's best d0 + this "
                   "(default 1; negative = always)")
    g.add_argument("--look-margin", type=float, help="no lookahead when d0 > node's best d0 + this")
    g.add_argument("--beam-tau", type=float, help="adaptive beam: keep nodes within best key + tau")
    g.add_argument("--beam-min", type=int, default=1, help="adaptive beam: minimum width")
    from .video.commands import add_commands, add_search_args

    add_search_args(p)
    p.set_defaults(fn=cmd_search)
    add_commands(sub)
    args = ap.parse_args(argv)
    args.fn(args)
