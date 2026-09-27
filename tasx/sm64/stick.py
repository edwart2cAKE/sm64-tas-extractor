"""SM64 stick model: raw int8 stick -> (relative intended yaw, intendedMag), and back.

Ports of the decomp's ``adjust_analog_stick`` (game_init.c), ``atan2s``
(math_util.c) and the intendedMag formula in ``update_mario_joystick_inputs``
(mario.c), all in float32 like the game. ``intendedYaw = rel_yaw + camera_yaw``,
where camera_yaw must be read *before* the poll's step (see pym64 README).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

ARCTAN_TABLE_US = 0x8038B000   # gArctanTable, 1025 u16 entries (found in RAM, ends at 0x2000)
FULL_MAG = 32.0
_f32 = np.float32


def load_arctan_table(rdram) -> np.ndarray:
    tab = np.frombuffer(rdram.read(ARCTAN_TABLE_US, 1025 * 2), dtype=">u2").astype(np.int64)
    if tab[0] != 0 or tab[1024] != 0x2000 or not np.all(np.diff(tab) >= 0):
        raise ValueError("gArctanTable not found at the expected address (not SM64 US?)")
    return tab


def adjust_stick(rx, ry):
    """Vectorised adjust_analog_stick: returns float32 (stickX, stickY, stickMag)."""
    rx = np.asarray(rx, dtype=np.int32)
    ry = np.asarray(ry, dtype=np.int32)

    def axis(v):
        return np.where(v <= -8, v + 6, np.where(v >= 8, v - 6, 0)).astype(_f32)

    x, y = axis(rx), axis(ry)
    mag = np.sqrt(x * x + y * y, dtype=_f32)
    over = mag > _f32(64)
    scale = np.where(over, _f32(64) / np.where(mag == 0, _f32(1), mag), _f32(1)).astype(_f32)
    x = (x * scale).astype(_f32)
    y = (y * scale).astype(_f32)
    mag = np.where(over, _f32(64), mag).astype(_f32)
    return x, y, mag


def atan2s(tab: np.ndarray, y, x) -> np.ndarray:
    """Vectorised port of SM64 ``atan2s(y, x)``; returns int (0..0xFFFF, as u16)."""
    y = np.asarray(y, dtype=_f32)
    x = np.asarray(x, dtype=_f32)

    def lookup(a, b):  # atan2_lookup(a, b) = table[(s32)(a / b * 1024 + 0.5)]; b == 0 -> table[0]
        safe = np.where(b == 0, _f32(1), b)
        idx = (a / safe * _f32(1024) + _f32(0.5)).astype(_f32)
        idx = np.where(b == 0, 0, np.trunc(idx).astype(np.int64))
        return tab[np.clip(idx, 0, 1024)]

    ay, ax = np.abs(y), np.abs(x)
    ret = np.select(
        [
            (x >= 0) & (y >= 0) & (y >= x),
            (x >= 0) & (y >= 0),
            (x >= 0) & (ay < x),
            (x >= 0),
            (x < 0) & (y < 0) & (ay >= ax),
            (x < 0) & (y < 0),
            (x < 0) & (y < ax),
        ],
        [
            lookup(x, y),
            0x4000 - lookup(y, x),
            0x4000 + lookup(ay, x),
            0x8000 - lookup(x, ay),
            0x8000 + lookup(ax, ay),
            0xC000 - lookup(ay, ax),
            0xC000 + lookup(y, ax),
        ],
        default=-lookup(ax, y),
    )
    return ret & 0xFFFF


def intended(tab, rx, ry):
    """raw stick -> (relative intended yaw u16, intendedMag float32, nonzero mask).
    For zero magnitude the game keeps intendedYaw = faceYaw (rel yaw is meaningless)."""
    x, y, mag = adjust_stick(rx, ry)
    rel = atan2s(tab, -y, x)
    m = (mag / _f32(64)) * (mag / _f32(64)) * _f32(64)
    return rel, (m / _f32(2)).astype(_f32), mag > 0


def s16(v: int) -> int:
    v &= 0xFFFF
    return v - 0x10000 if v >= 0x8000 else v


def yaw_dist(a, b):
    d = (np.asarray(a, dtype=np.int64) - np.asarray(b, dtype=np.int64)) & 0xFFFF
    return np.minimum(d, 0x10000 - d)


def canonical_keys(xs, ys, level: float) -> tuple:
    """Sort keys (least significant first, for ``np.lexsort``) that pick the canonical
    raw among the raws with the same intended yaw at magnitude ``level``.

    Full magnitude: the edge of the stick, as TAS input tools and most TASers use
    (|raw| up to 127). Such raws take the game's "scale to 64" branch in
    adjust_analog_stick like any other over-range stick, so the game runs the same
    code path (same CPU timing, see tasx.sm64.state.TIMING_REGIONS) as for the
    usual TAS/keyboard inputs; -128 is avoided (not reachable on many tools).
    Partial magnitudes: the smallest |raw| (all of them are unscaled anyway)."""
    xs, ys = np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)
    l1 = np.abs(xs) + np.abs(ys)
    if level != FULL_MAG:
        return (l1,)
    ax = np.where(np.abs(xs) >= 8, np.abs(xs) - 6, 0)
    ay = np.where(np.abs(ys) >= 8, np.abs(ys) - 6, 0)
    unscaled = (ax * ax + ay * ay <= 64 * 64).astype(np.int8)    # adjusted |stick| not > 64
    cheb = np.minimum(np.maximum(np.abs(xs), np.abs(ys)), 127)
    neg128 = ((xs == -128) | (ys == -128)).astype(np.int8)
    return (l1, -cheb, neg128, unscaled)


class StickTable:
    """Inverse lookup: (relative yaw, magnitude level) -> canonical raw (x, y)."""

    MAG_LEVELS = (8.0, 16.0, 24.0, FULL_MAG)

    def __init__(self, tab: np.ndarray):
        self.tab = tab
        r = np.arange(-128, 128)
        gx, gy = np.meshgrid(r, r, indexing="ij")
        rx, ry = gx.ravel(), gy.ravel()
        rel, mag, nz = intended(tab, rx, ry)
        # every raw stick, indexed [x + 128, y + 128], for describe()
        self._rel = rel.reshape(256, 256).astype(np.int64)
        self._mag = mag.reshape(256, 256).astype(np.float64)
        self.levels = {}
        for lvl in self.MAG_LEVELS:
            tol = 0.0 if lvl == FULL_MAG else 0.75
            sel = nz & (np.abs(mag - lvl) <= tol)
            yaws, xs, ys = rel[sel], rx[sel], ry[sel]
            order = np.lexsort((*canonical_keys(xs, ys, lvl), yaws))
            yaws, xs, ys = yaws[order], xs[order], ys[order]
            first = np.concatenate(([True], np.diff(yaws) != 0))
            self.levels[lvl] = (yaws[first], xs[first], ys[first])

    def raw_for(self, rel_yaw: int, mag: float = FULL_MAG) -> tuple[int, int]:
        """Raw stick whose relative intended yaw is closest to ``rel_yaw`` at level ``mag``."""
        yaws, xs, ys = self.levels[min(self.MAG_LEVELS, key=lambda lvl: abs(lvl - mag))]
        rel_yaw &= 0xFFFF
        i = int(np.searchsorted(yaws, rel_yaw))
        cands = [(i - 1) % len(yaws), i % len(yaws)]
        j = min(cands, key=lambda k: int(yaw_dist(yaws[k], rel_yaw)))
        return int(xs[j]), int(ys[j])

    def raws_near(self, rel_yaw: int, radius: int, mag: float = FULL_MAG) -> list[tuple[int, int]]:
        """Canonical raws of every distinct reachable yaw within ``radius`` of ``rel_yaw``."""
        yaws, xs, ys = self.levels[min(self.MAG_LEVELS, key=lambda lvl: abs(lvl - mag))]
        sel = np.nonzero(yaw_dist(yaws, rel_yaw & 0xFFFF) <= radius)[0]
        return [(int(xs[j]), int(ys[j])) for j in sel]

    def raw_for_world(self, world_yaw: int, camera_yaw: int, mag: float = FULL_MAG) -> tuple[int, int]:
        return self.raw_for(world_yaw - camera_yaw, mag)

    def describe(self, rx: int, ry: int) -> tuple[int, float]:
        """(relative intended yaw, intendedMag) of a raw stick (table lookup)."""
        return int(self._rel[rx + 128, ry + 128]), float(self._mag[rx + 128, ry + 128])


@lru_cache(maxsize=1)
def _cached_table(key: bytes) -> StickTable:
    return StickTable(np.frombuffer(key, dtype=np.int64))


def stick_table(rdram) -> StickTable:
    return _cached_table(load_arctan_table(rdram).tobytes())
