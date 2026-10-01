"""Desync detection and windowed repair (PLAN.md 5.7).

:func:`search` wraps :func:`tasx.search.run`. The beam search runs in segments.
After every poll the best node's recent distance is checked; when its mean over
the last ``window`` polls rises above ``threshold`` (a *desync*, at poll ``D``),
the segment stops and the window ``[b, e) = [D - back, D + beyond)`` is repaired:

* **Level 1**: re-run the beam search over the window from the state at ``b``
  with a wider beam and a longer lookahead.
* **Level 2**: windowed optimisation. The window's intended inputs (world yaw
  per poll, plus stick magnitude level and buttons) are optimised jointly: a
  separable CMA-ES over the yaws plus discrete mutations (move a button edge,
  toggle a button, toggle the stick). Fitness = total distance over the window
  plus ``extra`` polls beyond it, where the last intent is held.

The best of the original trajectory, level 1 and level 2 is committed and the
beam search resumes after it. All three are compared on the same range
[b, e + extra): the original trajectory has no data past the desync poll D (the
interrupted search stopped there), so it is extended by holding its last
intent, the same continuation policy level 1/level 2 already use for their own
trailing `extra` polls. Level 2 always runs whenever `rp.cma` is set and the
better of {original, level 1} is still above the threshold - not only when
level 1 already won, which would let a losing level 1 silently veto level 2
even though level 2 might succeed where level 1 didn't. Each repair starts
from a fresh root (the beam's diversity at the cut is lost).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from pym64 import Button, Input, SaveState

from . import search as S
from .sm64.state import GameplayHasher
from .sm64.stick import FULL_MAG

MAG_LEVELS = (0.0, 8.0, 16.0, 24.0, FULL_MAG)
MUTABLE_BUTTONS = (Button.A, Button.B, Button.Z)
_C_BUTTONS = Button.C_LEFT | Button.C_RIGHT | Button.C_UP | Button.C_DOWN


@dataclass
class RepairParams:
    threshold: float = 0.5      # mean best distance over `window` polls that counts as a desync
    window: int = 3
    # Relative trigger (the pixel scorer): a desync is the recent mean above
    # max(abs_min, relative x baseline), the baseline being a low quantile of the
    # best distances of the in-sync history. None = the absolute `threshold`
    # (the RAM scorer, whose in-sync distance is exactly 0). A pixel distance
    # instead sits on a per-video floor: ~0 for the same plugin, ~1.3 for
    # another plugin, ~5 on a real encode (README rungs 5 and 7).
    relative: Optional[float] = None
    abs_min: float = 1.0        # pixel units: nothing below this is a desync
    baseline_q: float = 0.35    # a low quantile, so a slow derailment can't drag the baseline up
    baseline_polls: int = 300   # in-sync history the baseline looks at (most recent)
    min_history: int = 10       # polls of history before the relative trigger arms
    back: int = 20              # polls to backtrack from the desync point
    beyond: int = 10            # polls past the desync point that the repair also re-does
    beam_mult: int = 3          # level 1: wider beam ...
    look_mult: int = 2          # ... and longer lookahead
    cma: bool = True            # level 2
    force_cma: bool = False     # level 2 on every repair, not only when level 1 is still above the trigger
    extra: int = 8              # level 2 fitness: polls scored after the window
    popsize: int = 16
    generations: int = 30
    sigma0: float = 4.0         # initial CMA step, in units of 256 yaw units
    discrete_p: float = 0.35    # probability that a CMA sample also gets a discrete mutation
    max_repairs: int = 12
    cooldown: int = 8           # polls after a repair before the detector can fire again
    seed: int = 0


@dataclass
class RepairLog:
    poll: int                   # desync detected after this many polls
    start: int                  # window [start, end)
    end: int
    # old/level1/level2 costs are all on the SAME range [start, end + extra), so
    # they are directly comparable; "old" is extended past the desync poll by
    # holding its last intent (it has no real data there - see search() below).
    old_cost: float
    level1_cost: float
    level2_cost: float          # nan if level 2 didn't run (rp.cma=False, or old/level1 already <= threshold)
    chosen: str


# ---------------------------------------------------------------------------
# worker side (runs where search.setup() has prepared the context)

Intent = tuple  # (world yaw or None, magnitude level, buttons)


def _play(ctx, intents: list, extra: int):
    """Play intents from the current emulator state, then hold the last one for
    ``extra`` polls. Returns (distances, raw inputs, intents actually played)."""
    emu, g, T = ctx.emu, ctx.g, ctx.table
    ds, raws = [], []
    seq = list(intents)
    if extra and seq:
        w, m, b = seq[-1]
        seq += [(w, m, b & ~_C_BUTTONS)] * extra
    for world, mag, buttons in seq:
        cam = g.camera_yaw
        if world is None or mag <= 0 or cam is None:
            inp = Input(buttons)
        else:
            inp = Input(buttons, *T.raw_for_world(int(world), cam, mag))
        emu.set_input(inp)
        emu.advance_poll()
        raws.append(inp.value)
        ds.append(ctx.scorer.distance(emu, g))
    return ds, raws


def score_intents(emu, handle, intents: list, extra: int):
    """Worker task: distances (None where there is no target) and the raw inputs."""
    ctx = S._ctx()
    emu.load_state(S._arena().state(handle))
    return _play(ctx, intents, extra)


def score_raws(emu, handle, raws: list[int]):
    """Worker task: play raw inputs; returns (distances, intents)."""
    ctx = S._ctx()
    emu.load_state(S._arena().state(handle))
    g, T = ctx.g, ctx.table
    ds, intents = [], []
    for v in raws:
        inp = Input.from_value(int(v))
        cam = g.camera_yaw
        rel, mag = T.describe(inp.x, inp.y)
        world = None if (mag <= 0 or cam is None) else (rel + cam) & 0xFFFF
        intents.append((world, _level(mag), int(inp.buttons)))
        emu.set_input(inp)
        emu.advance_poll()
        ds.append(ctx.scorer.distance(emu, g))
    return ds, intents


def _level(mag: float) -> float:
    return min(MAG_LEVELS, key=lambda lvl: abs(lvl - mag)) if mag > 0 else 0.0


def total(ds) -> float:
    return float(sum(d for d in ds if d is not None))


def desync_threshold(history: list, rp: RepairParams) -> float:
    """The recent-mean distance above which the search counts as desynced.
    ``history``: best distance per in-sync poll, oldest first (polls inside a
    repaired window and the recent window being judged are not in it)."""
    if rp.relative is None:
        return rp.threshold
    h = [float(d) for d in history if d is not None and np.isfinite(d)]
    if len(h) < rp.min_history:
        return float("inf")                     # not armed yet
    base = float(np.quantile(h[-rp.baseline_polls:], rp.baseline_q))
    return max(rp.abs_min, rp.relative * base)


# ---------------------------------------------------------------------------
# separable CMA-ES (Ros & Hansen 2008), minimisation


class SepCMA:
    def __init__(self, x0, sigma0: float, popsize: int, rng: np.random.Generator):
        n = len(x0)
        self.n, self.lam, self.rng = n, popsize, rng
        self.mean = np.asarray(x0, dtype=float).copy()
        self.sigma = float(sigma0)
        self.C = np.ones(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        mu = popsize // 2
        w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mu = mu
        self.mueff = 1.0 / float(np.sum(self.w ** 2))
        me = self.mueff
        self.cs = (me + 2) / (n + me + 5)
        self.ds = 1 + 2 * max(0.0, math.sqrt((me - 1) / (n + 1)) - 1) + self.cs
        self.cc = 4 / (n + 4)
        self.c1 = 2 / ((n + 1.3) ** 2 + me) * (n + 2) / 3
        self.cmu = min(1 - self.c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me) * (n + 2) / 3)
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.gen = 0

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.lam, self.n))
        return self.mean + self.sigma * z * np.sqrt(self.C)

    def tell(self, xs: np.ndarray, fs) -> None:
        idx = np.argsort(fs)[: self.mu]
        y = (xs[idx] - self.mean) / self.sigma
        ym = self.w @ y
        self.mean = self.mean + self.sigma * ym
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * ym / np.sqrt(self.C)
        self.gen += 1
        norm = float(np.linalg.norm(self.ps))
        hsig = norm / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * ym
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (self.pc ** 2 + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (self.w @ (y ** 2)))
        self.sigma *= math.exp(self.cs / self.ds * (norm / self.chin - 1))
        self.sigma = min(self.sigma, 64.0)


# ---------------------------------------------------------------------------
# discrete part of the genome


def mutate_discrete(mags: list, buttons: list, rng: np.random.Generator):
    """One random discrete mutation: move a button edge by one poll, toggle a button
    at one poll, or toggle the stick (neutral <-> full) at one poll."""
    mags, buttons = list(mags), list(buttons)
    n = len(buttons)
    i = int(rng.integers(n))
    kind = rng.random()
    if kind < 0.45 and n > 1:
        # copy the neighbour's buttons = move an edge
        j = i - 1 if (i > 0 and (i == n - 1 or rng.random() < 0.5)) else i + 1
        buttons[i] = buttons[j]
    elif kind < 0.8:
        buttons[i] ^= int(MUTABLE_BUTTONS[int(rng.integers(len(MUTABLE_BUTTONS)))])
    else:
        mags[i] = 0.0 if mags[i] > 0 else FULL_MAG
    return mags, buttons


# ---------------------------------------------------------------------------
# coordinator side


def _map(runner, fn, jobs):
    if hasattr(runner, "pool"):
        return runner.pool.map(fn, jobs)
    return [fn(runner.emu, *j) for j in jobs]


def optimise_window(runner, handle, seed_intents: list, extra: int, rp: RepairParams,
                    rng: np.random.Generator):
    """Level 2. Returns (best fitness, best raw inputs for the window, evaluations)."""
    n = len(seed_intents)
    yaws0 = np.array([0.0 if w is None else float(w) for w, _, _ in seed_intents])
    mags = [float(m) for _, m, _ in seed_intents]
    buttons = [int(b) for _, _, b in seed_intents]
    # yaw of polls with a neutral stick: use the nearest non-neutral yaw (if the
    # stick gets toggled on there, it starts from a sensible direction)
    known = [i for i in range(n) if seed_intents[i][0] is not None]
    if not known:
        yaws0[:] = 0.0
    else:
        for i in range(n):
            if seed_intents[i][0] is None:
                yaws0[i] = yaws0[min(known, key=lambda k: abs(k - i))]

    def intents_of(dx, ms, bs):
        ys = (yaws0 + 256.0 * dx).round().astype(np.int64) & 0xFFFF
        return [(int(ys[i]) if ms[i] > 0 else None, ms[i], bs[i]) for i in range(n)]

    base = [(handle, intents_of(np.zeros(n), mags, buttons), extra)]
    (ds, raws), = _map(runner, score_intents, base)
    best = (total(ds), raws[:n], np.zeros(n), mags, buttons)
    evals = 1
    es = SepCMA(np.zeros(n), rp.sigma0, rp.popsize, rng)
    for _ in range(rp.generations):
        xs = es.ask()
        xs[0] = best[2]                              # elitist sample
        genomes = []
        for k in range(len(xs)):
            ms, bs = best[3], best[4]
            if k > 0 and rng.random() < rp.discrete_p:
                ms, bs = mutate_discrete(ms, bs, rng)
            genomes.append((ms, bs))
        jobs = [(handle, intents_of(xs[k], *genomes[k]), extra) for k in range(len(xs))]
        out = _map(runner, score_intents, jobs)
        evals += len(jobs)
        fs = [total(d) for d, _ in out]
        k = int(np.argmin(fs))
        if fs[k] < best[0]:
            best = (fs[k], out[k][1][:n], xs[k].copy(), *genomes[k])
        es.tell(xs, fs)
        if best[0] <= 1e-9:
            break
    return best[0], best[1], evals


def search(make_runner: Callable, emu, start: SaveState, n_polls: int, params: S.Params,
           rp: Optional[RepairParams] = None, progress=None, external_stop: Optional[Callable] = None,
           info: Optional[dict] = None, checkpoint: Optional[Callable] = None):
    """Beam search with desync detection and windowed repair.

    ``make_runner(params, state)`` returns a fresh runner (context manager) whose
    workers are set up with ``params`` and ``state``; ``emu`` is a coordinator-side
    emulator used to replay committed inputs. Returns (inputs, logs, repairs, evals)."""
    rp = rp or RepairParams()
    rng = np.random.default_rng(rp.seed)
    hasher = GameplayHasher(emu.rdram, timing=False)
    committed: list[int] = []
    logs: list[S.StepLog] = []
    repairs: list[RepairLog] = []
    hist: dict[int, float] = {}                 # poll -> best distance, committed and in sync
    evals = 0
    last_repair_end, floor = -10 ** 9, 0

    def state_after(k: int) -> tuple[SaveState, int]:
        emu.load_state(start)
        for v in committed[:k]:
            emu.set_input(int(v))
            emu.advance_poll()
        return emu.save_state(), hasher()

    while len(committed) < n_polls:
        pos = len(committed)
        seg_state, seg_hash = state_after(pos)
        stopped: list[int] = []
        triggers: list[float] = []

        def stop(res, pos=pos, stopped=stopped, last_end=last_repair_end, triggers=triggers, seg_state=seg_state,
                 committed=committed):
            d = len(res.log)
            if checkpoint is not None and d % 20 == 0:
                checkpoint(committed + list(res.best.inputs()))
            if external_stop is not None and external_stop(res, pos, seg_state):
                if info is not None:
                    info["external"] = True
                return True
            if len(repairs) >= rp.max_repairs or d < rp.window or pos + d - last_end < rp.cooldown:
                return False
            recent = [s.best_d0 for s in res.log[-rp.window:]]
            history = [hist[p] for p in sorted(hist) if p < pos] + [s.best_d0 for s in res.log[:-rp.window]]
            trig = desync_threshold(history, rp)
            if np.nanmean(recent) > trig:
                stopped.append(pos + d)
                triggers.append(trig)
                return True
            return False

        def prog(s, pos=pos):
            if progress:
                progress(dataclasses.replace(s, depth=pos + s.depth))

        with make_runner(params, seg_state) as runner:
            res = S.run(runner, seg_state, seg_hash, n_polls - pos, params, prog, stop)
        logs += [dataclasses.replace(s, depth=pos + s.depth) for s in res.log]
        for s in res.log:
            hist[pos + s.depth - 1] = s.best_d0
        evals += res.evals
        committed += res.best.inputs()
        if info is not None and info.get("external"):
            break
        if not stopped:
            break

        # ---- repair the window [b, e) around the desync at D
        D = stopped[0]
        b = max(D - rp.back, floor, 0)
        e = min(D + rp.beyond, n_polls)
        state_b, hash_b = state_after(b)
        old = committed[b:D]
        wide = dataclasses.replace(params, beam=params.beam * rp.beam_mult,
                                   lookahead=params.lookahead * rp.look_mult)
        with make_runner(wide, state_b) as runner:
            r1 = S.run(runner, state_b, hash_b, e - b, wide)
            evals += r1.evals
            new = r1.best.inputs()
            handle = runner.arena.put(0, state_b)
            (d_old, intents_old), (d_new, intents_new) = _map(runner, score_raws, [(handle, old), (handle, new)])
            evals += 2
            # Compare old/level1/level2 on the SAME range [b, e + rp.extra), so a
            # losing level1 can never silently block level 2. `old` has no data
            # past D (the interrupted original run stopped there when it detected
            # the desync), so it is extended by holding its last intent for the
            # remainder - the same continuation policy level1/level2 already use
            # for their own trailing `extra` polls. Previously CMA-ES only ran
            # when level1 had already beaten `old` on the shorter [b, D) prefix,
            # so a losing level1 meant level 2 never even ran, and "old" (a no-op:
            # it doesn't cover [D, e) at all) kept getting re-chosen every
            # cooldown period with the same desync never actually addressed.
            pad = (e - D) + rp.extra
            if intents_old:
                (d_old_pad, _), = _map(runner, score_intents, [(handle, intents_old, pad)])
                old_full_cost = total(d_old) + total(d_old_pad)
                evals += 1
            else:
                old_full_cost = float("inf")
            (d_seed, _), = _map(runner, score_intents, [(handle, intents_new, rp.extra)])
            l1_full_cost = total(d_seed)
            evals += 1
            chosen, best_cost, window = "old", old_full_cost, old
            if l1_full_cost < best_cost:
                chosen, best_cost, window = "level1", l1_full_cost, new
            l2_cost = float("nan")
            escalate = (best_cost > rp.threshold if rp.relative is None
                        else best_cost / max(1, (e - b) + rp.extra) > triggers[0])
            if rp.cma and (escalate or rp.force_cma):
                l2_cost, raws, n_ev = optimise_window(runner, handle, intents_new, rp.extra, rp, rng)
                evals += n_ev
                if l2_cost < best_cost - 1e-9:
                    chosen, best_cost, window = "level2", l2_cost, raws
        committed = committed[:b] + list(window)
        for p in [p for p in hist if p >= b]:
            del hist[p]
        repairs.append(RepairLog(D, b, b + len(window), old_full_cost, l1_full_cost, l2_cost, chosen))
        last_repair_end, floor = len(committed), b
        if progress:
            print(f"repair at poll {D}: window [{b}, {b + len(window)}) old {old_full_cost:.2f} "
                  f"level1 {l1_full_cost:.2f} level2 {l2_cost:.2f} -> {chosen}", flush=True)
    return committed[:n_polls], logs, repairs, evals
