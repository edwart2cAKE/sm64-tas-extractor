"""Super Mario 64 (US) RAM helpers.

Addresses and struct offsets come from the SM64 decompilation (``sm64.us.map``
symbol map, ``include/types.h`` ``struct MarioState`` / ``struct Area`` /
``struct Camera`` / ``struct Controller``) and match STROOP. Each one listed
under "verified" was also checked in this emulator by running the game (see
``tests/test_sm64.py``):

* ``gMarioStates`` 0x8033B170: action (walk 0x04000440, jump 0x03000880,
  idle 0x0C400201), position moves with stick input, health 0x880 = full.
* ``gGlobalTimer`` 0x8032D5D4 increments once per input poll (game frame).
* ``gNumVblanks`` 0x8032D580 equals pym64's VI counter minus one.
* ``gCurrLevelNum`` 0x8032DDF8 = 16 (castle grounds) at game start;
  ``gCurrAreaIndex`` 0x8033BACA = 1; ``gCurrCourseNum`` 0x8033BAC6 = 0.
* ``gMarioObject`` 0x80361158 equals ``gMarioStates.marioObj``.
* ``gRandomSeed16`` 0x8038EEE0 changes every frame.
* camera yaw = ``gMarioStates->area->camera->yaw``:
  ``intendedYaw - cameraYaw == 0x8000`` for stick straight up, as in
  ``update_mario_joystick_inputs``. Note the camera updates *after* Mario in
  a frame, so the yaw that turns a raw stick into this frame's intendedYaw is
  the one read *before* the step.
* ``gMarioStates->controller`` 0x8033AF90 (``gControllers[0]``): rawStickX/Y
  equal the injected stick values.

The US version (md5 20B854B2...) and the JP 1.0 version (md5 85D61F55...) are mapped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:  # pragma: no cover
    from .emulator import Emulator
    from .memory import RDRAM

US = {
    "gMarioStates": 0x8033B170,
    "gGlobalTimer": 0x8032D5D4,
    "gNumVblanks": 0x8032D580,
    "gCurrLevelNum": 0x8032DDF8,
    "gCurrAreaIndex": 0x8033BACA,
    "gCurrCourseNum": 0x8033BAC6,
    "gMarioObject": 0x80361158,
    "gRandomSeed16": 0x8038EEE0,
    "gControllers": 0x8033AF90,
}

# Japanese 1.0 (the version 16-star RTA runs use). Found by scanning the running game
# (runs/gs/jp_probe*.py): bss symbols (main.c and after) sit 0x1370 lower than in the US
# build, .data symbols 0xF40 lower; the struct layouts are the same. gArctanTable is at
# the same address in both. Verified: gMarioStates (health/lives/marioObj), the
# controller pointer, gGlobalTimer/gNumVblanks (per-poll and per-VI counters).
_JP_BSS, _JP_DATA = -0x1370, -0xF40
JP = {k: v + (_JP_DATA if k in ("gGlobalTimer", "gNumVblanks", "gCurrLevelNum") else _JP_BSS)
      for k, v in US.items() if k not in ("gMarioObject", "gRandomSeed16")}
ADDRS = {"US": US, "JP": JP}

# struct MarioState offsets (decomp include/types.h)
MS = {
    "input": 0x02, "flags": 0x04, "particleFlags": 0x08, "action": 0x0C, "prevAction": 0x10,
    "actionState": 0x18, "actionTimer": 0x1A, "actionArg": 0x1C, "intendedMag": 0x20,
    "intendedYaw": 0x24, "invincTimer": 0x26, "framesSinceA": 0x28, "framesSinceB": 0x29,
    "wallKickTimer": 0x2A, "doubleJumpTimer": 0x2B, "faceAngle": 0x2C, "angleVel": 0x32,
    "slideYaw": 0x38, "twirlYaw": 0x3A, "pos": 0x3C, "vel": 0x48, "forwardVel": 0x54,
    "slideVelX": 0x58, "slideVelZ": 0x5C, "wall": 0x60, "ceil": 0x64, "floor": 0x68,
    "ceilHeight": 0x6C, "floorHeight": 0x70, "floorAngle": 0x74, "waterLevel": 0x76,
    "interactObj": 0x78, "heldObj": 0x7C, "usedObj": 0x80, "riddenObj": 0x84, "marioObj": 0x88,
    "area": 0x90, "statusForCamera": 0x94, "marioBodyState": 0x98, "controller": 0x9C,
    "numCoins": 0xA8, "numStars": 0xAA, "numKeys": 0xAC, "numLives": 0xAD, "health": 0xAE,
    "hurtCounter": 0xB2, "healCounter": 0xB3, "squishTimer": 0xB4, "capTimer": 0xB6,
    "peakHeight": 0xBC, "quicksandDepth": 0xC0,
}
AREA_CAMERA = 0x24      # struct Area: struct Camera *camera
CAMERA_YAW = 0x02       # struct Camera: s16 yaw
# struct Controller
CTRL_RAW_X, CTRL_RAW_Y, CTRL_STICK_X, CTRL_STICK_Y, CTRL_MAG = 0x00, 0x02, 0x04, 0x08, 0x0C
CTRL_BUTTON_DOWN, CTRL_BUTTON_PRESSED = 0x10, 0x12

# Action IDs observed in this emulator (names from decomp include/sm64.h).
# Deliberately short: extend from the decomp rather than guessing.
ACTIONS = {
    0x0C400201: "IDLE",
    0x04000440: "WALKING",
    0x03000880: "JUMP",
    0x04001301: "INTRO_CUTSCENE",
}


@dataclass(frozen=True)
class MarioSnapshot:
    action: int
    action_state: int
    action_timer: int
    pos: tuple[float, float, float]
    vel: tuple[float, float, float]
    forward_vel: float
    face_angle: tuple[int, int, int]   # pitch, yaw, roll (s16)
    intended_yaw: int
    intended_mag: float
    health: int
    coins: int
    stars: int
    lives: int
    camera_yaw: "int | None"

    @property
    def face_yaw(self) -> int:
        return self.face_angle[1]

    @property
    def action_name(self) -> str:
        return ACTIONS.get(self.action, f"0x{self.action:08X}")

    @property
    def hp_segments(self) -> int:
        return self.health >> 8


class SM64:
    """RAM accessors for SM64 US bound to an emulator (or an :class:`RDRAM`)."""

    def __init__(self, emu_or_ram: "Emulator | RDRAM", check_version: bool = True):
        ram = getattr(emu_or_ram, "rdram", emu_or_ram)
        if ram is None:
            raise ValueError("emulator has no RDRAM yet (load a ROM first)")
        self.ram: "RDRAM" = cast("RDRAM", ram)
        info = getattr(emu_or_ram, "rom_info", None)
        if check_version and info is not None:
            from .rom import SM64_MD5

            ver = SM64_MD5.get(info.md5)
            if ver not in ADDRS:
                raise ValueError(f"only the SM64 US and JP ROMs are mapped (got md5 {info.md5}, version {ver})")
        else:
            ver = getattr(self.ram, "sm64_version", "US")
        self.version = ver
        self.addr = dict(ADDRS[ver])
        self.m = self.addr["gMarioStates"]

    # -- globals -------------------------------------------------------------
    @property
    def global_timer(self) -> int:
        return self.ram.u32(self.addr["gGlobalTimer"])

    @property
    def num_vblanks(self) -> int:
        return self.ram.u32(self.addr["gNumVblanks"])

    @property
    def rng(self) -> int:
        return self.ram.u16(self.addr["gRandomSeed16"])

    @property
    def level(self) -> int:
        return self.ram.s16(self.addr["gCurrLevelNum"])

    @property
    def area_index(self) -> int:
        return self.ram.s16(self.addr["gCurrAreaIndex"])

    @property
    def course(self) -> int:
        return self.ram.s16(self.addr["gCurrCourseNum"])

    # -- Mario ---------------------------------------------------------------
    def field(self, name: str) -> int:
        return self.m + MS[name]

    @property
    def action(self) -> int:
        return self.ram.u32(self.m + MS["action"])

    @property
    def pos(self) -> tuple[float, float, float]:
        return self.ram.vec3f(self.m + MS["pos"])

    @property
    def vel(self) -> tuple[float, float, float]:
        return self.ram.vec3f(self.m + MS["vel"])

    @property
    def forward_vel(self) -> float:
        return self.ram.f32(self.m + MS["forwardVel"])

    @property
    def face_yaw(self) -> int:
        return self.ram.s16(self.m + MS["faceAngle"] + 2)

    @property
    def intended_yaw(self) -> int:
        return self.ram.s16(self.m + MS["intendedYaw"])

    @property
    def intended_mag(self) -> float:
        return self.ram.f32(self.m + MS["intendedMag"])

    @property
    def camera_yaw(self) -> "int | None":
        """``gMarioStates->area->camera->yaw`` (None outside gameplay)."""
        area = self.ram.u32(self.m + MS["area"])
        if not (0x80000000 <= area < 0x80800000):
            return None
        cam = self.ram.u32(area + AREA_CAMERA)
        if not (0x80000000 <= cam < 0x80800000):
            return None
        return self.ram.s16(cam + CAMERA_YAW)

    def controller(self) -> dict:
        c = self.addr["gControllers"]
        return {
            "raw_x": self.ram.s16(c + CTRL_RAW_X), "raw_y": self.ram.s16(c + CTRL_RAW_Y),
            "stick_x": self.ram.f32(c + CTRL_STICK_X), "stick_y": self.ram.f32(c + CTRL_STICK_Y),
            "mag": self.ram.f32(c + CTRL_MAG),
            "down": self.ram.u16(c + CTRL_BUTTON_DOWN), "pressed": self.ram.u16(c + CTRL_BUTTON_PRESSED),
        }

    def mario(self) -> MarioSnapshot:
        r, m = self.ram, self.m
        return MarioSnapshot(
            action=r.u32(m + MS["action"]),
            action_state=r.u16(m + MS["actionState"]),
            action_timer=r.u16(m + MS["actionTimer"]),
            pos=r.vec3f(m + MS["pos"]),
            vel=r.vec3f(m + MS["vel"]),
            forward_vel=r.f32(m + MS["forwardVel"]),
            face_angle=r.vec3s(m + MS["faceAngle"]),
            intended_yaw=r.s16(m + MS["intendedYaw"]),
            intended_mag=r.f32(m + MS["intendedMag"]),
            health=r.s16(m + MS["health"]),
            coins=r.s16(m + MS["numCoins"]),
            stars=r.s16(m + MS["numStars"]),
            lives=r.s8(m + MS["numLives"]),
            camera_yaw=self.camera_yaw,
        )


def adjust_stick(raw_x: int, raw_y: int) -> tuple[float, float, float]:
    """SM64 ``adjust_analog_stick``: raw int8 stick -> (stickX, stickY, stickMag).
    Deadzone of 8, offset of 6, clamp to magnitude 64."""
    def axis(v: int) -> float:
        if v <= -8:
            return float(v + 6)
        if v >= 8:
            return float(v - 6)
        return 0.0

    x, y = axis(raw_x), axis(raw_y)
    mag = math.sqrt(x * x + y * y)
    if mag > 64.0:
        x *= 64.0 / mag
        y *= 64.0 / mag
        mag = 64.0
    return x, y, mag
