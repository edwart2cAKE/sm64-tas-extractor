"""Beam search over SM64 inputs (PLAN.md section 5, simplified for the PoC).

One search step = one input poll (one game frame). For every beam node:

1. **Stick.** A relevance probe (neutral vs two opposite full sticks) decides
   whether the stick matters this frame. If it does: previous stick, same world
   yaw as before, a ring of 8 world yaws, then bisection of the best yaw down to
   16 units, then a few magnitudes. Sticks are chosen in intended-yaw space via
   :class:`~tasx.sm64.stick.StickTable` and the camera yaw read before the step.
2. **Buttons.** For the best two sticks: toggle A / B / Z / R, press a C button.
3. Every candidate is scored by the distance at the stepped frame plus a
   lookahead of ``k`` polls with a continuation policy (same world yaw and
   magnitude, same buttons held).

Children are merged by gameplay hash (identical futures) and the ``beam`` best
survive. Only survivors get a savestate (lazy materialisation, 5.6).

The functions that touch the emulator are module level and take ``emu`` first,
so they run the same in-process or inside a :class:`pym64.pool.EmulatorPool`.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from pym64 import Button, Input, SaveState
from pym64.sm64 import SM64

from .observe import Scorer, warm_up_renderer
from .continuations import Hist, Policy, turning_policies
from .sm64.state import GameplayHasher, ram_obs
from .sm64.stick import FULL_MAG, StickTable, stick_table, yaw_dist

C_BUTTONS = (Button.C_LEFT, Button.C_RIGHT, Button.C_UP, Button.C_DOWN)
TOGGLES = (Button.A, Button.B, Button.Z, Button.R)
PAIR_TOGGLES = (Button.A | Button.B, Button.A | Button.Z, Button.B | Button.Z)
BUCKET_BUTTONS = Button.A | Button.B | Button.Z | Button.R
RING = [i * 0x1000 for i in range(16)]
# yaws near Mario's facing: running turns at most 0x800 per frame, so outside this
# band every yaw on one side gives the same frame and only inside it the exact yaw
# matters; the ring alone let the bisection miss it (e.g. poll 222, stick circle)
FACE_OFFSETS = [0, 256, -256, 768, -768, 1280, -1280, 1792, -1792]
BISECT = [2048, 1024, 512, 256, 128, 64, 32, 16]
PARTIAL_MAGS = (8.0, 16.0, 24.0)
FINE_RADIUS = 24
# 8 directions at full raw magnitude (a keyboard's arrow keys): any raw value past
# the dead zone and the clamp gives the same intended magnitude, so only the
# direction matters
DIGITAL_STICK = ((0, 127), (0, -128), (127, 0), (-128, 0), (127, 127), (127, -128), (-128, 127), (-128, -128))


@dataclass
class Params:
    beam: int = 4
    lookahead: int = 3
    button_sticks: int = 2          # how many of the best sticks get button variants
    joint_button_sets: int = 2      # new button sets that get their own full stick search
    press_c: bool = True
    # two of A / B / Z changed on the same poll (e.g. Z -> Z|B|A, a dive out of a
    # long jump): one toggle at a time can't reach it (README "Rung 7 extraction")
    pair_toggles: bool = False
    # extra beam nodes, beyond `beam`, for the best children by path cost alone
    # (no lookahead): the lookahead's continuations can't foresee a multi-poll
    # manoeuvre (crouch, then long jump), so it can bury the frame-accurate child
    greedy_slots: int = 0
    # extra beam nodes for the best child of each button set (A/B/Z/R) the beam
    # lacks: when the frame doesn't depend on the input yet (e.g. the poll a jump
    # is pressed), only a later button shows whether the press was right
    button_slots: int = 0
    # prior cost of changing the raw stick from the previous poll (TAS inputs hold
    # one raw stick for many polls while the camera turns; the world-yaw term
    # alone doesn't reward that). Scaled by prior_weight like the rest of the prior.
    repeat_prior: float = 0.0
    # after the fixed partial magnitudes, bisect the magnitude of the best one
    # (4, 2, 1): e.g. B|A with a stick of magnitude ~18 sets a speed that 16 or 24
    # miss by ~9 units a few polls later
    mag_refine: bool = False
    # at most this many children per (observation, d0, lookahead): held-button
    # variants with the same frame and the same scores (Z|B|R, Z|R, B|R, ...) would
    # otherwise take one beam node each. 0 = off.
    twin_cap: int = 0
    # pixel scorer: cap one poll's distance (a target frame the emulator can't
    # reproduce, e.g. an encoder artefact, would otherwise swamp the lookahead)
    clip: Optional[float] = None
    # a newly pressed button is also tried with the base stick at these partial
    # magnitudes: the magnitude can decide the action itself (poll 103 of the
    # rung-7 window: B|A at magnitude ~18 is a jump kick, at full magnitude it isn't)
    press_mags: tuple = ()
    # pilot rollouts (a second pass): the `pilot_top` best children by key are
    # re-scored by playing a previous pass's intents (world yaw, magnitude,
    # buttons per poll, see pilot_intents) for `pilot_horizon` polls, and selected
    # by path cost + pilot_weight x the rollout's total distance. The lookahead
    # sees 3 polls; a landing a poll late 15 polls on only shows in a rollout.
    pilot: tuple = ()
    pilot_horizon: int = 0
    pilot_weight: float = 0.25
    pilot_top: int = 24
    # position diversity: with pos_grid > 0 the beam's diversity bucket is Mario's
    # action, position on a grid of this many units and facing in 1024ths, capped
    # at bucket_cap nodes each. A few units of air steering barely change the frame
    # but decide a landing 40 polls later; without this the beam's nodes sit within
    # a unit of each other and none has the right position when it matters.
    pos_grid: float = 0.0
    # digital stick (keyboard play, e.g. RTA runs with arrow keys): the stick only
    # takes these raw (x, y) values (plus neutral) instead of the analog search.
    # See DIGITAL_STICK.
    stick_set: tuple = ()
    # pixel scorer timing slack (Scorer.slack / slack_cost)
    slack: int = 0
    slack_cost: float = 0.0
    # pixel scorer: weight of the cap-position distance (Scorer.cap_weight), 0 = off
    cap_weight: float = 0.0
    cap_clip: float = 40.0
    decay: float = 0.9              # path cost decay per poll
    look_weight: float = 0.25       # lookahead only breaks near-ties with the current frame
    bucket_cap: int = 2             # max beam nodes per identical Mario/camera observation
    prior_weight: float = 0.05      # tie-break toward continuity and full-magnitude sticks
    turning: bool = True            # "keep turning" lookahead continuations (continuations.py)
    turn_start_d0: float = 3.0      # a turn's first step is continued only if d0 <= this (ram scale)
    # speed knobs (README "Search speed"); the defaults run the full search
    joint_margin: Optional[float] = None    # joint stick search only for button sets whose best
                                            # variant's lookahead is <= best held one + margin
    beam_tau: Optional[float] = None        # adaptive width: keep nodes within best key + tau ...
    beam_min: int = 1                       # ... but at least this many
    extras_margin: Optional[float] = 1.0    # extra continuation policies only for candidates
                                            # whose d0 is <= the node's best d0 so far + margin
    look_margin: Optional[float] = None     # no lookahead at all (look = inf) when d0 is above
                                            # the node's best d0 so far + margin


# ---------------------------------------------------------------------------
# worker side


class Context:
    def __init__(self, emu, kind: str, targets: dict, params: Params):
        self.emu = emu
        self.g = SM64(emu)
        # timing-insensitive: states that differ only in CPU-timing artefacts have the
        # same future (sm64/state.py TIMING_REGIONS), so they merge and the stick
        # relevance probe is not fooled by them
        self.hash = GameplayHasher(emu.rdram, timing=False)
        self.table = stick_table(emu.rdram)
        self.scorer = Scorer(kind, targets, clip=params.clip, slack=params.slack, slack_cost=params.slack_cost,
                             cap_weight=params.cap_weight, cap_clip=params.cap_clip)
        self.p = params
        self.arena: Optional["StateArena"] = None


_CTX: Optional[Context] = None


def _ctx() -> Context:
    """This process's worker context; setup() must have run here."""
    if _CTX is None:
        raise RuntimeError("tasx.search.setup() has not run in this process")
    return _CTX


def _arena() -> "StateArena":
    """This process's state arena; attach_arena() (or a LocalRunner) must have run here."""
    arena = _ctx().arena
    if arena is None:
        raise RuntimeError("no state arena attached in this process")
    return arena


def scorer_mask_cells(emu) -> int:
    """Feature cells this process's scorer excludes (overlay mask); -1 without a
    context. Used to check that every worker got the same mask as the coordinator."""
    if _CTX is None:
        return -1
    k = _CTX.scorer.keep
    return 0 if k is None else int((~k).sum())


def setup(emu, kind: str, targets: dict, params: Params, start: SaveState) -> None:
    """Prepare this process's emulator. ``start`` is loaded first so the game's
    tables (e.g. gArctanTable) are in RAM."""
    global _CTX
    warm_up_renderer(emu, start)    # first render of a process differs (observe.py)
    _CTX = Context(emu, kind, targets, params)


@dataclass
class Eval:
    inp: int                  # raw uint32
    hash: int
    d0: Optional[float]       # distance right after the step
    look: float               # weighted lookahead mean (includes d0)
    vi: int
    poll: int
    world_yaw: Optional[int]  # intended world yaw (None when the stick is neutral)
    mag: float
    bucket: int = 0           # coarse state (Mario/camera observation), for diversity caps
    obs: int = 0              # the observation alone (without the held buttons)
    cell: int = 0             # position cell (Params.pos_grid), for position diversity
    ops: int = 0              # emulator operations spent (state loads + polls), for profiling


def _intent(ctx: Context, inp: Input, cam: Optional[int]):
    rel, mag = ctx.table.describe(inp.x, inp.y)
    if mag <= 0 or cam is None:
        return None, 0.0
    return (rel + cam) & 0xFFFF, mag


def _evaluate(ctx: Context, state: SaveState, inp: Input, hist: Optional[Hist] = None,
              below: tuple = (math.inf, math.inf)) -> Eval:
    """Step ``inp`` from ``state`` and score it. Cheap tiers (Params.look_margin,
    extras_margin): ``below`` = (d0 limit for any lookahead, d0 limit for the
    continuations beyond "hold the world yaw")."""
    emu, g, p = ctx.emu, ctx.g, ctx.p
    emu.load_state(state)
    cam = g.camera_yaw
    world, mag = _intent(ctx, inp, cam)
    emu.set_input(inp)
    emu.advance_poll()
    h = ctx.hash()
    # held A/B/Z/R change the future without changing Mario yet (jump height, edges,
    # camera mode), so they are part of the diversity bucket
    ro = ram_obs(g)
    ob = np.round(ro, 1).tobytes()
    bucket = hash((ob, int(inp.buttons & BUCKET_BUTTONS)))
    cell = 0
    if p.pos_grid > 0:
        cell = hash((int(ro[6]), *(int(np.floor(v / p.pos_grid)) for v in ro[:3]), int(ro[5]) // 1024))
    vi, poll = emu.vi_count, emu.poll_count
    d0 = ctx.scorer.distance(emu, g)
    if d0 is not None and d0 > below[0]:
        return Eval(inp.value, h, d0, math.inf, vi, poll, world, mag, bucket, 2, hash(ob), cell)
    # optimistic lookahead: a candidate is as good as the best of a few plausible
    # continuations (hold the stick in world space, hold the raw stick, let go of it)
    look, differed, _ = _lookahead(ctx, inp, world, mag, d0, "world")
    policies: list[str | Policy] = []
    if differed:
        policies.append("raw")
    if world is not None:
        policies.append("neutral")
    if p.turning:
        policies += turning_policies(ctx.table, inp, world, mag, hist,
                                     d0 is not None and d0 <= p.turn_start_d0)
    if d0 is not None and d0 > below[1]:
        policies = []
    ops = 2 + p.lookahead
    for pol in policies:
        # the result is min(look, ...): skip a continuation that provably can't go lower
        if look <= 0.0:
            break
        if _cannot_beat(d0 or 0.0, _max_weight(ctx, d0), look):
            continue
        emu.load_state(state)
        emu.set_input(inp)
        emu.advance_poll()
        v, _, polls = _lookahead(ctx, inp, world, mag, d0, pol, bound=look)
        look = min(look, v)
        ops += 2 + polls
    return Eval(inp.value, h, d0, look, vi, poll, world, mag, bucket, ops, hash(ob), cell)


def _max_weight(ctx: Context, d0) -> float:
    """Total lookahead weight if every step has a target (see _lookahead)."""
    return (1.0 if d0 is not None else 0.0) + sum(1.0 + 0.5 * (j + 1) for j in range(ctx.p.lookahead))


def _cannot_beat(partial: float, max_weight: float, bound: float) -> bool:
    """Distances are >= 0, so a weighted mean whose weighted sum is already
    ``partial`` is at least ``partial / max_weight``. True if that is above ``bound``
    (with a margin for float rounding), so the lookahead can stop: exact pruning."""
    return partial / max_weight > bound * (1.0 + 1e-9) + 1e-12


def _lookahead(ctx: Context, inp: Input, world, mag, d0, policy: "str | Policy", bound: float = math.inf):
    """Continue ``lookahead`` polls from the stepped state. Returns (weighted mean
    distance, whether the world-yaw continuation ever differed from the raw stick,
    polls run). Stops early with ``inf`` once the mean can't end up <= ``bound``."""
    emu, g, p = ctx.emu, ctx.g, ctx.p
    ds, ws, differed = [], [], False
    if d0 is not None:
        ds.append(d0)
        ws.append(1.0)
    wmax = _max_weight(ctx, d0)
    for j in range(p.lookahead):
        if bound < math.inf and _cannot_beat(float(np.dot(ds, ws)), wmax, bound):
            return math.inf, differed, j
        cont = inp
        if callable(policy):
            cont = policy(j, g.camera_yaw)
        elif policy == "neutral":
            cont = Input(inp.buttons)
        elif policy == "world" and world is not None:
            c = g.camera_yaw
            x, y = ctx.table.raw_for_world(world, c if c is not None else 0, mag)
            if ctx.table.describe(x, y)[0] != ctx.table.describe(inp.x, inp.y)[0]:
                differed = True
                cont = Input(inp.buttons, x, y)
        emu.set_input(cont)
        emu.advance_poll()
        d = ctx.scorer.distance(emu, g)
        if d is not None:
            ds.append(d)
            ws.append(1.0 + 0.5 * (j + 1))
    return (float(np.average(ds, weights=ws)) if ds else 0.0), differed, p.lookahead


class NodeCache(dict):
    """A node's evaluations by raw input value, plus the best d0 seen so far."""
    best_d0 = math.inf


def _ev(done: NodeCache, order: list, *inps: Input):
    """Generator step: evaluate ``inps`` (those not in ``done``) as one batch.
    ``order`` records every request, so the final candidate order is the same as
    evaluating one by one."""
    order.extend(i.value for i in inps)
    todo = list(dict.fromkeys(i.value for i in inps if i.value not in done))
    if todo:
        res = yield todo
        done.update(zip(todo, res))
        done.best_d0 = min([done.best_d0, *(e.d0 for e in res if e.d0 is not None)])
    return [done[i.value] for i in inps]


def _lockstep(gens: list):
    """Run several request generators side by side, merging their batches."""
    results: list = [None] * len(gens)
    reqs = {}
    for i, g in enumerate(gens):
        try:
            reqs[i] = next(g)
        except StopIteration as stop:
            results[i] = stop.value
    while reqs:
        todo = list(dict.fromkeys(v for r in reqs.values() for v in r))
        got = dict(zip(todo, (yield todo)))
        for i in list(reqs):
            try:
                reqs[i] = gens[i].send([got[v] for v in reqs[i]])
            except StopIteration as stop:
                results[i] = stop.value
                del reqs[i]
    return results


def expand_gen(T, p: Params, cam: Optional[int], face: int, prev_value: int,
               prev_world: Optional[int], prev_mag: float, done: Optional[NodeCache] = None):
    """Candidate generation of one node as a generator: it yields batches of raw
    input values to evaluate from the node's state and is sent back the list of
    :class:`Eval` (same order). Returns every distinct evaluation. Batches only
    contain candidates whose evaluation doesn't depend on the other ones of the
    batch, so a batch can be spread over workers. ``cam`` / ``face`` are the
    camera and facing yaw of the node's state. ``done`` (optional) receives the
    evaluations as they come back."""
    prev = Input.from_value(prev_value)
    held = prev.buttons & ~(Button.C_LEFT | Button.C_RIGHT | Button.C_UP | Button.C_DOWN)
    done = NodeCache() if done is None else done

    def rank(e: Eval):
        # running turns at a capped rate, so many yaws score the same over a short
        # lookahead: break those ties toward the smallest turn from the current facing
        turn = 0 if e.world_yaw is None else int(yaw_dist(e.world_yaw, face))
        # same criterion as beam selection (d0 in the path cost + look_weight x lookahead):
        # ranking by the lookahead alone steered the bisection to yaws that anticipate a
        # turn and away from the exact one (start of the stick circle, poll 221)
        return (round((e.d0 or 0.0) + p.look_weight * e.look, 6), turn)

    def stick_search(buttons, order: list):
        """Neutral, relevance probe, then (if the stick matters) previous stick,
        ring, bisection, exact-yaw fine step and partial magnitudes."""
        def at(world: int, mag: float = FULL_MAG) -> Input:
            x, y = T.raw_for_world(world, cam, mag)
            return Input(buttons, x, y)

        def ev(*inps):
            return (yield from _ev(done, order, *inps))

        if p.stick_set:
            return (yield from ev(Input(buttons), *(Input(buttons, x, y) for x, y in p.stick_set)))
        if cam is None:
            return (yield from ev(Input(buttons)))
        neutral, *probe = yield from ev(Input(buttons), at(0), at(0x8000))
        out = [neutral]
        if all(e.hash == neutral.hash for e in probe):
            return out                      # stick has no effect this frame
        out += probe
        first = [Input(buttons, prev.x, prev.y)]
        if prev_world is not None:
            first.append(at(prev_world, prev_mag or FULL_MAG))
        out += yield from ev(*first, *(at(w) for w in RING), *(at(face + o) for o in FACE_OFFSETS))
        moving = [e for e in out if e.world_yaw is not None and e.mag >= FULL_MAG - 1e-3]
        best = min(moving, key=rank)
        center = best.world_yaw
        for step in BISECT:
            pair = yield from ev(at(center - step), at(center + step))
            out += pair
            best = min([best, *pair], key=rank)
            center = best.world_yaw if best.world_yaw is not None else center
        # last step: every exactly reachable yaw around the best one
        fine = yield from ev(*(Input(buttons, x, y) for x, y in T.raws_near(center - cam, FINE_RADIUS)))
        out += fine
        best = min([best, *fine], key=rank)
        center = best.world_yaw if best.world_yaw is not None else center
        mags = yield from ev(*(at(center, m) for m in PARTIAL_MAGS))
        out += mags
        if p.mag_refine:
            bm = min([best, *mags], key=rank)
            for dm in (4.0, 2.0, 1.0):
                pair = yield from ev(*(at(center, m) for m in (bm.mag - dm, bm.mag + dm) if 0 < m <= FULL_MAG))
                out += pair
                bm = min([bm, *pair], key=rank)
        return out

    orders: list[list] = [[], []]
    # 1. stick with the buttons held as before
    stick_evals = yield from stick_search(held, orders[0])
    # 2. button changes on the best sticks
    ranked = sorted({e.inp: e for e in stick_evals}.values(), key=rank)
    bases = [Input.from_value(e.inp) for e in ranked[: p.button_sticks]]
    prev_stick = Input(held, prev.x, prev.y)
    if prev_stick not in bases:
        bases.append(prev_stick)            # continuity: same stick, new buttons
    variants = []
    for base in bases:
        bsets = [base.buttons ^ b for b in TOGGLES]
        if p.pair_toggles:
            bsets += [base.buttons ^ b for b in PAIR_TOGGLES]
        if p.press_c and cam is not None:
            bsets += [base.buttons | b for b in C_BUTTONS if not base.buttons & b]
        variants += [Input(v, base.x, base.y) for v in bsets]
        if p.press_mags and not p.stick_set and cam is not None and (base.x, base.y) != (0, 0):
            rel, _ = T.describe(base.x, base.y)
            for v in bsets:
                if v & ~base.buttons & BUCKET_BUTTONS:          # presses something new
                    for m in p.press_mags:
                        x, y = T.raw_for_world((rel + cam) & 0xFFFF, cam, m)
                        variants.append(Input(v, x, y))
    button_evals = yield from _ev(done, orders[1], *variants)
    # 3. a button change often comes with a stick change on the same frame:
    #    redo the stick search for the most promising new button sets
    best_held = ranked[0]
    changed = sorted((e for e in button_evals if e.hash != best_held.hash), key=rank)
    sets = []
    for e in changed:
        if p.joint_margin is not None and round(e.look, 6) > round(best_held.look, 6) + p.joint_margin:
            break                           # sorted: no later button set is promising either
        bset = Input.from_value(e.inp).buttons
        if bset not in sets:
            sets.append(bset)
            if len(sets) >= p.joint_button_sets:
                break
    joint: list[list[int]] = [[] for _ in sets]
    yield from _lockstep([stick_search(b, o) for b, o in zip(sets, joint)])
    return [done[v] for v in dict.fromkeys(v for o in orders + joint for v in o)]


def expand(emu, state: SaveState, prev_value: int, prev_world: Optional[int], prev_mag: float) -> list[Eval]:
    """Generate and score the candidates of one node in this process. Returns every
    distinct evaluation."""
    ctx = _ctx()
    assert ctx.emu is emu, "call setup() in this process first"
    emu.load_state(state)
    cache = NodeCache()
    gen = expand_gen(ctx.table, ctx.p, ctx.g.camera_yaw, ctx.g.face_yaw, prev_value, prev_world,
                     prev_mag, cache)
    hist = Hist(prev_value, prev_world)
    return _drive(gen, lambda vals: [_evaluate(ctx, state, Input.from_value(v), hist,
                                               _tiers(ctx.p, cache)) for v in vals])


def _drive(gen, evaluate):
    try:
        req = next(gen)
        while True:
            req = gen.send(evaluate(req))
    except StopIteration as stop:
        return stop.value


class StateArena:
    """Fixed-size savestate slots in one buffer. With ``shared=True`` the buffer is
    POSIX shared memory, so every worker process can load any beam node's state
    without pickling 17 MB per task (PLAN.md 7.3)."""

    def __init__(self, n_slots: int, slot_size: int, shared: bool = False, name: Optional[str] = None):
        self.n_slots, self.slot_size, self.shm = n_slots, slot_size, None
        if shared or name is not None:
            from multiprocessing import shared_memory

            if name is None:
                self.shm = shared_memory.SharedMemory(create=True, size=n_slots * slot_size)
            elif sys.version_info >= (3, 13):
                # the creator owns the segment: attach without registering it with
                # this process's resource tracker, which would unlink it on exit
                self.shm = shared_memory.SharedMemory(name=name, track=False)
            else:
                # Python < 3.13 has no track=: attach, then undo the registration
                from multiprocessing import resource_tracker

                self.shm = shared_memory.SharedMemory(name=name)
                resource_tracker.unregister(self.shm._name, "shared_memory")  # type: ignore[attr-defined]
            self.buf = np.ndarray((n_slots * slot_size,), dtype=np.uint8, buffer=self.shm.buf)
        else:
            self.buf = np.empty(n_slots * slot_size, dtype=np.uint8)
        self.md5 = ""

    def spec(self):
        return (self.n_slots, self.slot_size, self.shm.name if self.shm else None)

    def view(self, slot: int) -> np.ndarray:
        return self.buf[slot * self.slot_size:(slot + 1) * self.slot_size]

    def state(self, handle) -> SaveState:
        slot, counters = handle
        return SaveState(self.view(slot), counters, self.md5)

    def put(self, slot: int, state: SaveState):
        self.view(slot)[:] = state.data
        self.md5 = state.rom_md5
        return (slot, state.counters)

    def close(self, unlink: bool = False) -> None:
        if self.shm is not None:
            del self.buf
            self.shm.close()
            if unlink:
                self.shm.unlink()
            self.shm = None


def attach_arena(emu, spec, md5: str) -> None:
    """Worker side: attach this process's context to the coordinator's state arena."""
    n, size, name = spec
    arena = StateArena(n, size, name=name)
    arena.md5 = md5
    _ctx().arena = arena


def node_info(emu, handle):
    """(camera yaw, facing yaw) of a stored state."""
    ctx = _ctx()
    emu.load_state(_arena().state(handle))
    return ctx.g.camera_yaw, ctx.g.face_yaw


def eval_batch(emu, handle, values: list[int], hist: Optional[Hist] = None,
               below: tuple = (math.inf, math.inf)) -> list[Eval]:
    """Evaluate raw inputs from the stored state ``handle`` = (slot, counters)."""
    ctx = _ctx()
    state = _arena().state(handle)
    return [_evaluate(ctx, state, Input.from_value(v), hist, below) for v in values]


def pilot_intents(emu, g, table, start: SaveState, raws) -> tuple:
    """(world yaw or None, magnitude, buttons) per poll of ``raws`` played from
    ``start``: the form a pilot is replayed in (the camera may differ)."""
    emu.load_state(start)
    out = []
    for v in raws:
        inp = Input.from_value(int(v))
        cam = g.camera_yaw
        rel, mag = table.describe(inp.x, inp.y)
        world = None if (mag <= 0 or cam is None) else (rel + cam) & 0xFFFF
        out.append((world, float(mag), int(inp.buttons)))
        emu.set_input(inp)
        emu.advance_poll()
    return tuple(out)


def pilot_rollout(emu, handle, inp_value: int, poll: int) -> float:
    """Step ``inp_value`` from the stored state (poll index ``poll`` of the run),
    then play the pilot's intents for the next Params.pilot_horizon polls.
    Returns the total distance (polls without a target count 0)."""
    ctx = _ctx()
    p, g, T = ctx.p, ctx.g, ctx.table
    emu.load_state(_arena().state(handle))
    emu.set_input(inp_value)
    emu.advance_poll()
    tot = 0.0
    for j in range(poll + 1, poll + 1 + p.pilot_horizon):
        world, mag, buttons = p.pilot[min(j, len(p.pilot) - 1)]
        cam = g.camera_yaw
        inp = Input(buttons) if (world is None or cam is None) else Input(buttons, *T.raw_for_world(world, cam, mag))
        emu.set_input(inp)
        emu.advance_poll()
        d = ctx.scorer.distance(emu, g)
        if d is not None:
            tot += d
    return tot


def materialize_slot(emu, handle, inp_value: int, out_slot: int):
    """Step the stored state by one poll into ``out_slot``. Returns the child's
    handle, camera yaw and facing yaw."""
    ctx, arena = _ctx(), _arena()
    emu.load_state(arena.state(handle))
    emu.set_input(inp_value)
    emu.advance_poll()
    out = emu.save_state(into=SaveState(arena.view(out_slot), ()))
    return (out_slot, out.counters), ctx.g.camera_yaw, ctx.g.face_yaw


# ---------------------------------------------------------------------------
# coordinator side


@dataclass
class Node:
    parent: Optional["Node"]
    inp: int
    state: Optional[tuple]           # (arena slot, counters) while in the beam
    hash: int
    vi: int
    poll: int
    cost: float
    world_yaw: Optional[int] = None
    mag: float = 0.0
    depth: int = 0
    cam: Optional[int] = None    # camera / facing yaw of the node's state (for expand_gen)
    face: int = 0

    def inputs(self) -> list[int]:
        out, n = [], self
        while n.parent is not None:
            out.append(n.inp)
            n = n.parent
        return out[::-1]


@dataclass
class StepLog:
    depth: int
    beam: int
    evals: int
    best_cost: float
    best_d0: float
    seconds: float
    ops: int = 0              # emulator operations (state loads + polls)
    vi: int = 0               # VI count after the best node's poll (a load spans many VIs in one poll)


@dataclass
class SearchResult:
    best: Node
    log: list[StepLog] = field(default_factory=list)
    evals: int = 0
    ops: int = 0


class _Done:
    """A finished future (LocalRunner computes eagerly)."""

    def __init__(self, value):
        self.value = value

    def done(self) -> bool:
        return True

    def result(self):
        return self.value


class LocalRunner:
    """Runs the search on one in-process emulator."""

    workers = 1

    def __init__(self, emu, kind: str, targets: dict, params: Params, start: SaveState):
        self.emu = emu
        setup(emu, kind, targets, params, start)
        ctx = _ctx()
        self.arena = ctx.arena = StateArena(2 * beam_width(params) + 1, start.nbytes)
        self.table = ctx.table

    def put(self, slot: int, state: SaveState):
        handle = self.arena.put(slot, state)
        return handle, node_info(self.emu, handle)

    def evaluate(self, handle, values, hist=None, below=(math.inf, math.inf)):
        return _Done(eval_batch(self.emu, handle, values, hist, below))

    def materialize(self, handle, inp_value, out_slot):
        return _Done(materialize_slot(self.emu, handle, inp_value, out_slot))

    def rollout(self, handle, inp_value, poll):
        return _Done(pilot_rollout(self.emu, handle, inp_value, poll))

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PoolRunner(LocalRunner):
    """Runs the search on an :class:`EmulatorPool`. Beam states live in a shared
    memory arena, so any worker can evaluate any candidate: a node's candidates
    are spread over all workers and only raw inputs and small results are pickled."""

    def __init__(self, pool, kind: str, targets: dict, params: Params, start: SaveState):
        self.pool = pool
        self.workers = len(pool)
        self.arena = StateArena(2 * beam_width(params) + 1, start.nbytes, shared=True)
        self.arena.md5 = start.rom_md5
        pool.broadcast(setup, kind, targets, params, start)
        pool.broadcast(attach_arena, self.arena.spec(), start.rom_md5)
        # every process has it mapped now: remove the name, so the memory is freed
        # when the processes exit, even if they are killed
        assert self.arena.shm is not None             # created with shared=True
        self.arena.shm.unlink()
        self.table = StickTable(pool.workers[0].run(_table_data))

    def put(self, slot: int, state: SaveState):
        handle = self.arena.put(slot, state)
        return handle, self.pool.submit(node_info, handle).result()

    def evaluate(self, handle, values, hist=None, below=(math.inf, math.inf)):
        return self.pool.submit(eval_batch, handle, values, hist, below)

    def materialize(self, handle, inp_value, out_slot):
        return self.pool.submit(materialize_slot, handle, inp_value, out_slot)

    def rollout(self, handle, inp_value, poll):
        return self.pool.submit(pilot_rollout, handle, inp_value, poll)

    def close(self) -> None:
        self.arena.close()


def _table_data(emu) -> np.ndarray:
    return _ctx().table.tab


def select(children: list, params: Params, main: Optional[list] = None) -> list:
    """The children (key, node, eval) that survive into the next beam, best key
    first: ``beam`` by key under the per-bucket cap, then the reserved slots
    (Params.greedy_slots, Params.button_slots). ``main`` (optional, same form,
    re-keyed children such as pilot rollouts) fills the ``beam`` part instead;
    the reserved slots still come from all ``children``."""
    ranked = sorted(children, key=lambda t: (t[0], _complexity(t[2].inp)))
    full = ranked
    if main is not None:
        ranked = sorted(main, key=lambda t: (t[0], _complexity(t[2].inp)))
    if params.twin_cap:
        # same frame, same scores: prefer the one holding the parent's buttons
        def held_same(t):
            par = t[1].parent
            same = par is not None and Input.from_value(par.inp).buttons == Input.from_value(t[2].inp).buttons
            return 0 if same else 1
        twins: dict = {}
        for t in sorted(ranked, key=lambda t: (t[0], held_same(t), _complexity(t[2].inp))):
            twins.setdefault((t[2].obs, round(t[2].d0 or 0.0, 6), round(t[2].look, 6)), []).append(t)
        ok = {id(t) for g in twins.values() for t in g[:params.twin_cap]}
        ranked = [t for t in ranked if id(t) in ok]
    keep: list = []
    per_bucket: dict[int, int] = {}
    for t in ranked:
        if params.beam_tau is not None and len(keep) >= params.beam_min \
                and t[0] > ranked[0][0] + params.beam_tau:
            break                       # adaptive width (PLAN.md 5.5)
        b = t[2].cell if params.pos_grid > 0 else t[2].bucket
        if per_bucket.get(b, 0) >= params.bucket_cap:
            continue
        per_bucket[b] = per_bucket.get(b, 0) + 1
        keep.append(t)
        if len(keep) == params.beam:
            break
    if params.greedy_slots:
        kept = {t[1].hash for t in keep}
        by_cost = sorted(full, key=lambda t: (t[1].cost, _complexity(t[2].inp)))
        keep += [t for t in by_cost if t[1].hash not in kept][:params.greedy_slots]
    if params.button_slots:
        have = {Input.from_value(t[2].inp).buttons & BUCKET_BUTTONS for t in keep}
        extra = []
        for t in full:                      # best key first
            bset = Input.from_value(t[2].inp).buttons & BUCKET_BUTTONS
            if bset not in have:
                have.add(bset)
                extra.append(t)
                if len(extra) == params.button_slots:
                    break
        keep += extra
    return keep


def beam_width(p: Params) -> int:
    """Most nodes a beam can hold (``beam`` plus the reserved slots)."""
    return p.beam + p.greedy_slots + p.button_slots


def run(runner, start: SaveState, start_hash: int, n_polls: int, params: Params,
        progress=None, stop=None) -> SearchResult:
    """Beam search over ``n_polls`` polls. ``runner`` is a :class:`LocalRunner` or a
    :class:`PoolRunner` (already set up with the scorer and ``start``). ``stop(res)``,
    if given, is called after every poll; returning True ends the search early
    (used by :mod:`tasx.repair` for desync detection)."""
    free = list(range(runner.arena.n_slots))
    handle, (cam, face) = runner.put(free.pop(), start)
    root = Node(None, 0, handle, start_hash, start.vi_count, start.poll_count, 0.0, cam=cam, face=face)
    beam = [root]
    res = SearchResult(root)
    for depth in range(1, n_polls + 1):
        t0 = time.time()
        results = _expand_all(runner, beam, params)
        children: dict[int, tuple[float, Node, Eval]] = {}
        n_evals = n_ops = 0
        for parent, evals in zip(beam, results):
            n_evals += len(evals)
            n_ops += sum(e.ops for e in evals)
            for e in evals:
                cost = (parent.cost * params.decay + (e.d0 or 0.0)
                        + params.prior_weight * _prior(parent, e, params.repeat_prior))
                key = cost + params.look_weight * e.look
                cur = children.get(e.hash)
                # identical futures: keep the better path (ties -> simpler input)
                if cur is None or (key, _complexity(e.inp)) < (cur[0], _complexity(cur[2].inp)):
                    node = Node(parent, e.inp, None, e.hash, e.vi, e.poll, cost,
                                e.world_yaw, e.mag, depth)
                    children[e.hash] = (key, node, e)
        if params.pilot and params.pilot_horizon:
            ranked = sorted(children.values(), key=lambda t: (t[0], _complexity(t[2].inp)))
            top = ranked[:params.pilot_top]
            rolls = []
            for t in top:
                par = t[1].parent
                assert par is not None and par.state is not None
                rolls.append(runner.rollout(par.state, t[2].inp, depth - 1))
            keep = select(ranked, params, [(t[1].cost + params.pilot_weight * f.result(), t[1], t[2])
                                           for t, f in zip(top, rolls)])
        else:
            keep = select(list(children.values()), params)
        futs = []
        for t in keep:
            par = t[1].parent
            assert par is not None                    # every child has one
            futs.append(runner.materialize(par.state, t[1].inp, free.pop()))
        new_beam = []
        for (_key, node, _e), f in zip(keep, futs):
            node.state, node.cam, node.face = f.result()
            new_beam.append(node)
        # parents' states are no longer needed
        for n in beam:
            assert n.state is not None                # every beam node holds a slot
            free.append(n.state[0])
            n.state = None
        beam = new_beam
        res.evals += n_evals
        res.ops += n_ops
        best = keep[0]
        res.log.append(StepLog(depth, len(beam), n_evals, best[1].cost,
                               best[2].d0 if best[2].d0 is not None else float("nan"),
                               time.time() - t0, n_ops, best[1].vi))
        if progress:
            progress(res.log[-1])
        res.best = min(beam, key=lambda n: n.cost)       # so `stop` (and checkpoints) can read the path so far
        if stop is not None and stop(res):
            break
    res.best = min(beam, key=lambda n: n.cost)
    return res


def _expand_all(runner, beam: list[Node], params: Params) -> list[list[Eval]]:
    """Expand every beam node concurrently. Each node's generator advances as soon
    as its current batch is back; a batch is split into up to ``runner.workers``
    tasks so all workers stay busy even when the beam is narrow."""
    from concurrent.futures import FIRST_COMPLETED, wait

    caches = [NodeCache() for _ in beam]
    gens = [expand_gen(runner.table, params, n.cam, n.face, n.inp, n.world_yaw, n.mag, c)
            for n, c in zip(beam, caches)]
    results: list = [None] * len(beam)
    pending: dict[int, tuple[list, list]] = {}      # node -> (request, futures)

    def advance(i: int, sent=None):
        try:
            req = next(gens[i]) if sent is None else gens[i].send(sent)
        except StopIteration as stop:
            results[i] = stop.value
            pending.pop(i, None)
            return
        size = -(-len(req) // runner.workers)
        chunks = [req[k:k + size] for k in range(0, len(req), size)]
        par = beam[i].parent
        hist = Hist(beam[i].inp, beam[i].world_yaw,
                    par.inp if par else 0, par.world_yaw if par else None)
        below = _tiers(params, caches[i])
        pending[i] = (req, [runner.evaluate(beam[i].state, c, hist, below) for c in chunks])

    for i in range(len(beam)):
        advance(i)
    while pending:
        live = [f for _, fs in pending.values() for f in fs if not f.done()]
        if live:
            wait(live, return_when=FIRST_COMPLETED)
        for i in [i for i, (_, fs) in pending.items() if all(f.done() for f in fs)]:
            advance(i, [e for f in pending[i][1] for e in f.result()])
    return results


def _tiers(p: Params, cache: NodeCache) -> tuple:
    """d0 limits of the cheap evaluation tiers for a node's next batch."""
    return tuple(math.inf if m is None else cache.best_d0 + m for m in (p.look_margin, p.extras_margin))


def _prior(parent: Node, e: Eval, repeat: float = 0.0) -> float:
    """Input-model prior (0 = most plausible): TAS-style inputs keep the previous
    intent, press few buttons, and use full-magnitude sticks. Releasing a button is
    free: a held button with no visible effect is more likely let go (ties then go
    to fewer held buttons), while a release that matters shows in the lookahead."""
    prev, cur = Input.from_value(parent.inp), Input.from_value(e.inp)
    p = bin(int(cur.buttons & ~prev.buttons)).count("1") * 1.0
    if e.world_yaw is not None:
        if e.mag < FULL_MAG - 1e-3:
            p += 1.0
        if parent.world_yaw is not None:
            d = (e.world_yaw - parent.world_yaw) & 0xFFFF
            p += min(d, 0x10000 - d) / 0x8000
        else:
            p += 0.5
    elif parent.world_yaw is not None:
        p += 0.5
    if repeat and (cur.x, cur.y) != (prev.x, prev.y):
        p += repeat
    return p


def _complexity(v: int) -> int:
    i = Input.from_value(v)
    return bin(int(i.buttons)).count("1") * 64 + abs(i.x) + abs(i.y)
