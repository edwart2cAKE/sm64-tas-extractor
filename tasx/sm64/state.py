"""SM64 (US) gameplay state: equivalence hash and a compact RAM observation.

The gameplay hash covers all of RDRAM except values the game recomputes from the
controller every frame (so they never influence the future). Two states with the
same hash have identical futures for identical inputs. The excluded words were
found empirically: stepping the same state with two deadzone sticks (or with the
unused L button) changes exactly the controller/pad-buffer words below.
"""
from __future__ import annotations

import numpy as np

from pym64.sm64 import ADDRS, MS, US, SM64

def _exclude_words(ver: str) -> list[int]:
    a = ADDRS[ver]
    ctrl0 = a["gControllers"]           # struct Controller gControllers[0] (0x1C bytes)
    ctrl2 = ctrl0 + 2 * 0x1C            # gPlayer3Controller, a copy of player 1
    mario = a["gMarioStates"]
    # the two OSContPad buffers sit at fixed offsets from the bss base (US 0x8033AFF8, 0x80367054)
    d = a["gMarioStates"] - US["gMarioStates"]
    # whole words to drop: rawStickX/Y, stickX, stickY, stickMag of both controllers,
    # and the two OSContPad buffers (button + stick packed in one word)
    return sorted({
        *(c + off for c in (ctrl0, ctrl2) for off in (0x00, 0x04, 0x08, 0x0C)),
        0x8033AFF8 + d, 0x80367054 + d,
        mario + 0x00,                   # u16 playerIndex, u16 input flags (rebuilt every frame)
        mario + MS["intendedMag"],      # f32, rebuilt every frame
    })


def _masked_words(ver: str) -> list[tuple[int, int]]:
    # (word address, keep-mask) for words that share a per-frame field with persistent data.
    # The mask is in N64 (big-endian) value order.
    return [(ADDRS[ver]["gMarioStates"] + MS["intendedYaw"], 0x0000FFFF)]   # s16 intendedYaw | s16 invincTimer


EXCLUDE_WORDS = _exclude_words("US")
MASKED_WORDS = _masked_words("US")


# CPU-timing artefacts (found with runs/acc/equiv_scan.py: 351 swaps of a ground-truth
# stick for another raw with the same intendedYaw/intendedMag, 30 polls each; these are
# the only hashed words that ever differed, and Mario/camera never did). A raw stick
# that takes a different branch in adjust_analog_stick (e.g. (0,70), adjusted length
# exactly 64, vs (0,127), scaled down to 64) costs a few dozen CPU cycles more or less.
# That shifts where interrupts land, so these values differ although the game
# computes the same thing:
#   * saved CPU contexts (__OSThreadContext = OSThread+0x20, 0x190 bytes) of the
#     four threads in main.c's .bss (idle, 3 = scheduler, 5 = game loop, 4 = sound):
#     registers saved at the last context switch, incl. dead temporaries and FP
#     registers left over from the stick maths;
#   * the profiler (gProfilerFrameData[2], 0x8033C390, 2 x 0x170 bytes): osGetTime()
#     stamps, only drawn by the debug profiler;
#   * one 64-bit osGetTime() value in each of two thread stacks (0x80202D90 and
#     0x80206D90).
# The game never reads any of them to decide gameplay (a thread resumes from its own
# callee-saved registers; the profiler is display-only), so two states that differ
# only here have the same future. Excluded only by ``GameplayHasher(timing=False)``.
def _timing_regions(ver: str) -> list[tuple[int, int]]:
    d = ADDRS[ver]["gMarioStates"] - US["gMarioStates"]
    threads = [t + d for t in (0x8033A730, 0x8033A8E0, 0x8033AA90, 0x8033AC40)]   # OSThread ids 1, 3, 5, 4
    # the osGetTime() stamps in two thread stacks: US 0x80202D90/0x80206D90, JP 0x80203190/0x80207190
    stack = (0x80202D90, 0x80206D90) if ver == "US" else (0x80203190, 0x80207190)
    return [
        *((t + 0x20, 0x190) for t in threads),
        (0x8033C390 + d, 2 * 0x170),
        *((a, 8) for a in stack),
    ]


TIMING_REGIONS = _timing_regions("US")


class GameplayHasher:
    """Hash of the gameplay-relevant RDRAM. ``timing=False`` also ignores the
    CPU-timing artefacts in :data:`TIMING_REGIONS` (state *equivalence*: same future,
    not necessarily bit-identical RAM)."""

    def __init__(self, rdram, timing: bool = True):
        self.ram = rdram
        regions, start = [], 0x80000000
        self.version = ver = getattr(rdram, "sm64_version", "US")
        masked = _masked_words(ver)
        self.masked = masked
        skip = set(_exclude_words(ver)) | {a for a, _ in masked}
        if not timing:
            skip |= {a + k for a, n in _timing_regions(ver) for k in range(0, n, 4)}
        for a in sorted(skip):
            if a > start:
                regions.append((start, a - start))
            start = a + 4
        end = 0x80000000 + rdram.size
        regions.append((start, end - start))
        self.regions = regions

    def __call__(self) -> int:
        h = self.ram.hash(self.regions)
        for a, mask in self.masked:
            h = (h * 0x100000001B3) ^ (self.ram.u32(a) & mask)
        return h & 0xFFFFFFFFFFFFFFFF


# RAM observation vector used by the oracle scorer and by evaluation
OBS_FIELDS = ("x", "y", "z", "fvel", "vy", "face_yaw", "action", "cam_yaw", "hp", "coins")


def ram_obs(g: SM64) -> np.ndarray:
    r, m = g.ram, g.m
    x, y, z = r.vec3f(m + MS["pos"])
    cam = g.camera_yaw
    return np.array([
        x, y, z, r.f32(m + MS["forwardVel"]), r.f32(m + MS["vel"] + 4),
        r.s16(m + MS["faceAngle"] + 2), r.u32(m + MS["action"]),
        0 if cam is None else cam, r.s16(m + MS["health"]), r.s16(m + MS["numCoins"]),
    ], dtype=np.float64)
