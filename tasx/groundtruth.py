"""Synthetic ground truth (PLAN.md 10.1): scripted inputs from a start state,
recorded as inputs + RAM trace + gameplay hashes + frame features, keyed by VI.

The PoC starts from a savestate with Mario idle at the start of the castle
grounds instead of power-on, so the search is measured on gameplay only.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from pym64 import Emulator, Input, SaveState
from pym64.sm64 import SM64

from .observe import frame_features, warm_up_renderer
from .sm64.state import GameplayHasher, ram_obs

IDLE = 0x0C400201


def reach_gameplay(emu: Emulator, max_polls: int = 3000) -> tuple[SaveState, np.ndarray]:
    """From power-on, mash Start/A until Mario is idle outside the castle.
    Returns the state and the inputs polled since power-on (the movie prefix)."""
    emu.reset()
    g = SM64(emu)
    emu.set_input(Input())
    emu.start_recording()
    emu.advance_vi(660)
    for i in range(max_polls):
        phase = i % 4
        emu.step(Input("START") if phase == 0 else (Input("A") if phase == 2 else Input()))
        if g.action == IDLE:
            prefix = emu.stop_recording()[:, 0].astype(np.uint32)
            return emu.save_state(), prefix
    raise RuntimeError("did not reach gameplay")


def start_state(emu: Emulator, cache: Path) -> tuple[SaveState, np.ndarray]:
    """The PoC start state (cached) and the power-on input prefix that reaches it."""
    prefix_path = cache.with_suffix(".prefix.npy")
    if cache.exists() and prefix_path.exists():
        return SaveState.from_bytes(cache.read_bytes()), np.load(prefix_path)
    s, prefix = reach_gameplay(emu)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(s.to_bytes(compress=1))
    np.save(prefix_path, prefix)
    return s, prefix


def _seq(n, buttons="", x=0, y=0):
    return [Input(buttons, x, y)] * n


def script_basic() -> list[Input]:
    """~10 s of castle-grounds movement touching each mechanic once."""
    s = []
    s += _seq(10)
    s += _seq(40, y=127)                                  # run forward
    s += _seq(20, x=60, y=110)                            # curve right
    s += _seq(8, "A", y=127) + _seq(10, y=127)            # held jump
    s += _seq(3, "A", y=127) + _seq(12, x=-80, y=90)      # short jump, curve left
    s += _seq(15)                                         # stop
    s += _seq(20, y=40)                                   # half-magnitude walk
    s += _seq(1, "C_LEFT") + _seq(12) + _seq(20, y=127)   # rotate camera, run
    s += _seq(1, "Z", y=127) + _seq(5, "Z|A", y=127) + _seq(20, y=127)  # long jump
    s += _seq(10) + _seq(1, "B") + _seq(6) + _seq(1, "B") + _seq(6)     # punches
    for i in range(30):                                   # run a circle
        a = 2 * math.pi * i / 30
        s.append(Input(x=int(100 * math.sin(a)), y=int(100 * math.cos(a))))
    s += _seq(20, y=-127)                                 # turn around
    return s


def script_minute() -> list[Input]:
    """~60 s (1800 polls) of castle-grounds movement: six ~10 s legs built from
    :func:`script_basic`, alternating stick sign so Mario roughly retraces his
    path each pair of legs instead of drifting indefinitely (there's a moat and
    loading doors not far from the start). Padded/truncated to exactly 1800
    polls (30 polls/s nominal, so this is 1 minute of game time if there is no
    lag; a real recovered clip may have lag frames and cover slightly less)."""
    target = 1800
    out: list[Input] = []
    leg = 0
    while len(out) < target:
        block = script_basic()
        if leg % 2 == 1:
            block = [Input(i.buttons, -i.x, -i.y) for i in block]
        out += block
        leg += 1
    if len(out) < target:
        out += _seq(target - len(out))
    return out[:target]


SCRIPTS = {"basic": script_basic, "minute": script_minute}


def record(emu: Emulator, start: SaveState, inputs: list[Input]) -> dict:
    warm_up_renderer(emu, start)
    g = SM64(emu)
    hasher = GameplayHasher(emu.rdram)
    vis, polls, hashes, obs, pix, cams = [], [], [], [], [], []
    for inp in inputs:
        cams.append(g.camera_yaw)
        emu.set_input(inp)
        emu.advance_poll()
        vis.append(emu.vi_count)
        polls.append(emu.poll_count)
        hashes.append(hasher())
        obs.append(ram_obs(g))
        pix.append(frame_features(emu.get_frame(allow_stale=True)))
    return {
        "inputs": np.array([i.value for i in inputs], dtype=np.uint32),
        "vi": np.array(vis, dtype=np.int64),
        "poll": np.array(polls, dtype=np.int64),
        "hash": np.array(hashes, dtype=np.uint64),
        "ram": np.array(obs),
        "pix": np.array(pix),
        "cam_before": np.array(cams, dtype=np.int64),
        "start_vi": np.int64(start.vi_count),
        "start_poll": np.int64(start.poll_count),
    }


def save(path: Path, gt: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **gt)


def load(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
