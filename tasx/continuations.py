"""Lookahead continuation policies (PLAN.md 5.4).

The optimistic lookahead scores a candidate by the best of several plausible
continuations of the input. :mod:`tasx.search` has the "hold" family (hold the
world yaw, hold the raw stick, let go of the stick). This module adds the
"keep turning" family for continuously changing inputs such as a stick circle:

* ``turn_world``: keep changing the intended *world* yaw by the same amount as
  from the parent's input to the candidate (``rate = world - prev_world``).
* ``turn_raw``: keep rotating the *raw* stick by the same angle as from the
  parent's raw stick to the candidate's (what a player rolling the stick does;
  it differs from ``turn_world`` when the camera turns).

Both need the parent's and grandparent's inputs, which the search passes as
:class:`Hist`. A turn is continued when the parent already turned the same way
(an *established* turn), or, for the first step of a turn, only when the caller
says the candidate fits the current frame (``allow_start``; the search uses
d0 <= Params.turn_start_d0). Without that gate, on a straight run just before a
curve (poll 48 of runs/basic) a slightly turned *wrong* candidate got the "keep
turning" continuation, which fits the coming curve, and beat the exact input;
without the start case, the first step of the stick circle (poll 222) was lost. A
policy is a callable ``(j, camera_yaw) -> Input`` for lookahead step ``j`` (0 =
the first poll after the candidate).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

from pym64 import Input

from .sm64.stick import s16

Policy = Callable[[int, Optional[int]], Input]

MIN_RATE = 128          # |world-yaw change| per poll below which "turning" = "holding"
MAX_RATE = 0x1800       # above this the candidate is a new direction, not a turn
MIN_ANGLE = math.radians(2.0)
MAX_ANGLE = math.radians(45.0)
# the first step of a turn (parent not turning yet) must be a deliberate one: a
# small deviation from a straight run is an anticipation of a curve, not a turn
START_MIN_RATE = 0x300
START_MIN_ANGLE = math.radians(6.0)


@dataclass(frozen=True)
class Hist:
    """What the lookahead knows about the path before the candidate."""
    prev_value: int = 0                 # parent's raw input
    prev_world: Optional[int] = None    # parent's intended world yaw (None = stick neutral)
    pprev_value: int = 0                # grandparent's raw input
    pprev_world: Optional[int] = None   # grandparent's intended world yaw


def turn_rate(world: Optional[int], hist: Optional[Hist], allow_start: bool = False) -> Optional[int]:
    """Signed world-yaw change per poll implied by the candidate, or None if it is
    not a (plausible, established unless ``allow_start``) turn."""
    if world is None or hist is None or hist.prev_world is None:
        return None
    r = s16(world - hist.prev_world)
    if not MIN_RATE <= abs(r) <= MAX_RATE:
        return None
    if allow_start and abs(r) >= START_MIN_RATE:
        return r
    if hist.pprev_world is None:
        return None
    rp = s16(hist.prev_world - hist.pprev_world)
    if not MIN_RATE <= abs(rp) <= MAX_RATE:
        return None
    return r if (r > 0) == (rp > 0) else None


def raw_rotation(inp: Input, hist: Optional[Hist], allow_start: bool = False) -> Optional[float]:
    """Signed angle (radians) the raw stick turned from the parent's input, or None.

    ``allow_start`` is accepted for symmetry with :func:`turn_rate` but not used to
    start a turn here: a raw-angle threshold alone is too easy to cross by chance
    right next to a straight hold (e.g. a bisection candidate a few units off full
    forward can read as several degrees of "rotation" near the stick's pole), and
    that let a near-truth candidate outscore the exact input at a button press
    (poll 171 of runs/basic, a Z-press during a straight run). Starting a turn is
    world-yaw only (:func:`turn_rate`); the raw-stick continuation still applies
    once :func:`turning_policies` is called for an *established* turn, or for the
    poll right after a world-yaw-established start (its own ``hist`` then has a
    real ``prev``/``pprev`` pair)."""
    if hist is None:
        return None
    a = _angle(Input.from_value(hist.prev_value), inp)
    ap = _angle(Input.from_value(hist.pprev_value), Input.from_value(hist.prev_value))
    if a is None or ap is None or (a > 0) != (ap > 0):
        return None
    return a


def _angle(a: Input, b: Input) -> Optional[float]:
    """Signed raw-stick rotation from ``a`` to ``b`` if it is a plausible turn step."""
    if (a.x == 0 and a.y == 0) or (b.x == 0 and b.y == 0):
        return None
    d = math.atan2(b.y, b.x) - math.atan2(a.y, a.x)
    d = (d + math.pi) % (2 * math.pi) - math.pi
    return d if MIN_ANGLE <= abs(d) <= MAX_ANGLE else None


def rotate_raw(x: int, y: int, angle: float) -> tuple[int, int]:
    """Rotate a raw stick by ``angle`` keeping its length; rounds and clips to int8."""
    c, s = math.cos(angle), math.sin(angle)
    rx, ry = round(x * c - y * s), round(x * s + y * c)
    return max(-128, min(127, rx)), max(-128, min(127, ry))


def turn_world_policy(table, inp: Input, world: int, mag: float, rate: int) -> Policy:
    def cont(j: int, cam: Optional[int]) -> Input:
        x, y = table.raw_for_world(world + rate * (j + 1), cam if cam is not None else 0, mag)
        return Input(inp.buttons, x, y)
    return cont


def turn_raw_policy(inp: Input, angle: float) -> Policy:
    def cont(j: int, cam: Optional[int]) -> Input:
        return Input(inp.buttons, *rotate_raw(inp.x, inp.y, angle * (j + 1)))
    return cont


def turning_policies(table, inp: Input, world: Optional[int], mag: float,
                     hist: Optional[Hist], allow_start: bool = False) -> list[Policy]:
    """The "keep turning" continuations that apply to this candidate (maybe none)."""
    out: list[Policy] = []
    rate = turn_rate(world, hist, allow_start)
    if rate is not None and world is not None:          # turn_rate is None without a world yaw
        out.append(turn_world_policy(table, inp, world, mag, rate))
    ang = raw_rotation(inp, hist, allow_start)
    if ang is not None:
        out.append(turn_raw_policy(inp, ang))
    return out
