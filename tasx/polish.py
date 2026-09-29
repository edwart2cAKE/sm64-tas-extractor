"""Long-horizon polish of a found input sequence (README "Rung 7 extraction").

The beam's lookahead is a few polls, but some choices only show much later: a
few units of air steering are invisible at 80x60, yet decide 15 polls later
whether a landing happens on this poll or the next. TAS inputs come in runs of
identical inputs ("segments"), so the polish works on segments rather than
single polls: rotate a segment's stick, change its magnitude, or move its start
by one poll, and keep a change only if the total distance from the segment's
start to ``horizon`` polls past its end goes down. Few parameters, each judged
over a long horizon, instead of per-poll values (repair level 2) that can fit
the encode's noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from pym64 import Button, Input, SaveState

from .sm64.stick import FULL_MAG

YAW_STEPS = (512, 128, 32)          # relative-yaw rotations tried per segment (both signs)
MAG_STEPS = (4.0, 1.0)              # magnitude changes tried per segment (both signs)
TOGGLES = (Button.A, Button.B, Button.Z)    # per-poll mode: buttons toggled on one poll


@dataclass
class PolishLog:
    sweep: int
    segment: tuple[int, int]
    change: str
    gain: float


def segments(raws: list[int]) -> list[tuple[int, int]]:
    """Maximal runs [start, end) of identical raw inputs."""
    out, s = [], 0
    for i in range(1, len(raws) + 1):
        if i == len(raws) or raws[i] != raws[s]:
            out.append((s, i))
            s = i
    return out


class Replayer:
    """Replays input sequences from a start state in one emulator, with a
    savestate every ``every`` polls of the current sequence."""

    def __init__(self, emu, g, scorer, start: SaveState, every: int = 8, missing: float = 0.0):
        self.emu, self.g, self.scorer, self.start, self.every = emu, g, scorer, start, every
        # cost of a poll without a distance (no target at its VI, stale frame): the
        # clip value, so that dropping a poll (a lag shift) never counts as a gain
        self.missing = missing
        self.ck: dict[int, SaveState] = {}
        self.seq: list[int] = []

    def set_sequence(self, raws: list[int]) -> None:
        """Make ``raws`` the current sequence (checkpoints are rebuilt lazily from
        the first poll that changed)."""
        first = next((i for i, (a, b) in enumerate(zip(self.seq, raws)) if a != b), min(len(self.seq), len(raws)))
        self.ck = {k: v for k, v in self.ck.items() if k <= first}
        self.seq = list(raws)

    def _state_at(self, k: int) -> SaveState:
        base = max([c for c in self.ck if c <= k], default=None)
        if base is None:
            self.emu.load_state(self.start)
            base = 0
            self.ck[0] = self.start
        else:
            self.emu.load_state(self.ck[base])
        for i in range(base, k):
            self.emu.set_input(self.seq[i])
            self.emu.advance_poll()
            if (i + 1) % self.every == 0 and (i + 1) not in self.ck:
                self.ck[i + 1] = self.emu.save_state()
        return self.emu.save_state() if k not in self.ck else self.ck[k]

    def cost(self, a: int, raws: list[int], b: int) -> float:
        """Total distance of polls [a, b) when playing ``raws`` (a full sequence
        that agrees with the current one before ``a``)."""
        self.emu.load_state(self._state_at(a))
        tot = 0.0
        for i in range(a, b):
            self.emu.set_input(raws[i])
            self.emu.advance_poll()
            d = self.scorer.distance(self.emu, self.g)
            tot += self.missing if d is None else d
        return tot


def _variants(T, raws: list[int], s: int, e: int, per_poll: bool = False):
    """(description, first changed poll, new sequence) for segment [s, e)."""
    inp = Input.from_value(raws[s])
    out = []
    if per_poll:
        for b in TOGGLES:
            v = Input(inp.buttons ^ b, inp.x, inp.y).value
            out.append((f"toggle {b.name}", s, raws[:s] + [v] * (e - s) + raws[e:]))
    if (inp.x, inp.y) != (0, 0):
        rel, mag = T.describe(inp.x, inp.y)
        for dy in YAW_STEPS:
            for sgn in (1, -1):
                x, y = T.raw_for_world((rel + sgn * dy) & 0xFFFF, 0, mag)
                if (x, y) != (inp.x, inp.y):
                    v = Input(inp.buttons, x, y).value
                    out.append((f"yaw {sgn * dy:+d}", s, raws[:s] + [v] * (e - s) + raws[e:]))
        for dm in MAG_STEPS:
            for sgn in (1, -1):
                m = min(FULL_MAG, max(1.0, mag + sgn * dm))
                if abs(m - mag) > 1e-6:
                    x, y = T.raw_for_world(rel, 0, m)
                    if (x, y) != (inp.x, inp.y):
                        v = Input(inp.buttons, x, y).value
                        out.append((f"mag {m - mag:+.1f}", s, raws[:s] + [v] * (e - s) + raws[e:]))
    if s > 0 and not per_poll:  # start one poll earlier / later (the neighbour gives or takes a poll)
        out.append(("start -1", s - 1, raws[:s - 1] + [raws[s]] + raws[s:]))
        if e - s > 1:
            out.append(("start +1", s, raws[:s] + [raws[s - 1]] + raws[s + 1:]))
    # sequences keep their length: an earlier start drops the last poll
    n = len(raws)
    return [(d, f, r[:n]) for d, f, r in out]


def polish(rep: Replayer, T, raws: list[int], horizon: int = 30, sweeps: int = 2,
           lo: int = 0, hi: Optional[int] = None, end: Optional[int] = None, per_poll: bool = False,
           progress: Optional[Callable[[PolishLog], None]] = None) -> tuple[list[int], list[PolishLog]]:
    """Coordinate descent over the segments that start in [lo, hi). Each change is
    judged by the total distance up to ``end`` (default: ``horizon`` polls past the
    segment). ``per_poll``: every poll is its own segment, and button toggles on
    one poll are tried too."""
    raws = list(raws)
    n = len(raws)
    hi = n if hi is None else hi
    logs: list[PolishLog] = []
    rep.set_sequence(raws)
    for sweep in range(sweeps):
        changed = False
        i = 0
        while True:
            segs = ([(t, t + 1) for t in range(lo, hi)] if per_poll
                    else [sg for sg in segments(raws) if lo <= sg[0] < hi])
            if i >= len(segs):
                break
            s, e = segs[i]
            i += 1
            b = min(n, e + horizon) if end is None else end
            best = None
            for desc, first, cand in _variants(T, raws, s, e, per_poll):
                a = first
                base = rep.cost(a, raws, b)
                c = rep.cost(a, cand, b)
                gain = base - c
                if gain > 1e-6 and (best is None or gain > best[1]):
                    best = (desc, gain, cand)
            if best is not None:
                raws = best[2]
                rep.set_sequence(raws)
                changed = True
                log = PolishLog(sweep, (s, e), best[0], best[1])
                logs.append(log)
                if progress:
                    progress(log)
        if not changed:
            break
    return raws, logs
