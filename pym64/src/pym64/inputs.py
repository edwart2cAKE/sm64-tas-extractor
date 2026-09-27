"""N64 controller input: button flags and the 4-byte sample format.

A sample is the ``BUTTONS`` union of the Mupen64Plus input API, stored as a
little-endian ``uint32`` (this is also exactly what a ``.m64`` stores per
controller per poll):

======  ===================================================================
byte 0  bit0 D-Right, bit1 D-Left, bit2 D-Down, bit3 D-Up, bit4 Start,
        bit5 Z, bit6 B, bit7 A
byte 1  bit0 C-Right, bit1 C-Left, bit2 C-Down, bit3 C-Up, bit4 R, bit5 L,
        bits 6-7 reserved
byte 2  analog X, int8 (right is positive)
byte 3  analog Y, int8 (up is positive)
======  ===================================================================
"""
from __future__ import annotations

import enum
import struct
from dataclasses import dataclass
from typing import Union


class Button(enum.IntFlag):
    """Button bits within the low 16 bits of a sample."""

    NONE = 0
    D_RIGHT = 1 << 0
    D_LEFT = 1 << 1
    D_DOWN = 1 << 2
    D_UP = 1 << 3
    START = 1 << 4
    Z = 1 << 5
    B = 1 << 6
    A = 1 << 7
    C_RIGHT = 1 << 8
    C_LEFT = 1 << 9
    C_DOWN = 1 << 10
    C_UP = 1 << 11
    R = 1 << 12
    L = 1 << 13


_ALIASES = {
    "DR": Button.D_RIGHT, "DL": Button.D_LEFT, "DD": Button.D_DOWN, "DU": Button.D_UP,
    "S": Button.START, "CR": Button.C_RIGHT, "CL": Button.C_LEFT, "CD": Button.C_DOWN,
    "CU": Button.C_UP,
}


def parse_buttons(spec: Union[str, int, Button, None]) -> Button:
    """Parse ``"A|B|C_UP"`` / ``"A B"`` / ``"a+z"`` or an int into :class:`Button`."""
    if spec is None:
        return Button.NONE
    if isinstance(spec, int):
        return Button(spec & 0x3FFF)
    out = Button.NONE
    for tok in spec.replace("|", " ").replace("+", " ").replace(",", " ").split():
        key = tok.strip().upper().replace("-", "_")
        if key in _ALIASES:
            out |= _ALIASES[key]
        else:
            try:
                out |= Button[key]
            except KeyError:
                raise ValueError(f"unknown button {tok!r}") from None
    return out


def _clamp8(v: int) -> int:
    v = int(v)
    if not -128 <= v <= 127:
        raise ValueError(f"stick value {v} out of int8 range")
    return v


@dataclass(frozen=True, init=False)
class Input:
    """One controller sample: buttons plus analog stick (int8 X/Y). ``buttons``
    accepts a :class:`Button`, an int, or a string such as ``"A|B"``."""

    buttons: Button = Button.NONE
    x: int = 0
    y: int = 0

    def __init__(self, buttons: Union[Button, str, int, None] = Button.NONE, x: int = 0, y: int = 0):
        object.__setattr__(self, "buttons", parse_buttons(buttons))
        object.__setattr__(self, "x", _clamp8(x))
        object.__setattr__(self, "y", _clamp8(y))

    # -- conversions ---------------------------------------------------------
    @property
    def value(self) -> int:
        """The sample as the little-endian uint32 used by the core / .m64."""
        return int(self.buttons) | ((self.x & 0xFF) << 16) | ((self.y & 0xFF) << 24)

    def to_bytes(self) -> bytes:
        return struct.pack("<I", self.value)

    @classmethod
    def from_value(cls, v: int) -> "Input":
        v &= 0xFFFFFFFF
        x = (v >> 16) & 0xFF
        y = (v >> 24) & 0xFF
        return cls(Button(v & 0x3FFF), x - 256 if x >= 128 else x, y - 256 if y >= 128 else y)

    @classmethod
    def from_bytes(cls, b: bytes) -> "Input":
        if len(b) != 4:
            raise ValueError("an input sample is exactly 4 bytes")
        return cls.from_value(struct.unpack("<I", b)[0])

    def with_(self, buttons=None, x=None, y=None) -> "Input":
        return Input(self.buttons if buttons is None else buttons,
                     self.x if x is None else x, self.y if y is None else y)

    def pressed(self, b: Union[Button, str]) -> bool:
        return bool(self.buttons & parse_buttons(b))

    def __str__(self) -> str:
        names = [b.name for b in Button if b and b in self.buttons and b.name]
        return f"Input({'|'.join(names) or '-'}, x={self.x}, y={self.y})"


InputLike = Union[Input, int, bytes, bytearray, tuple, dict, str, None]


def to_value(inp: InputLike) -> int:
    """Coerce many input representations to the raw uint32 sample.

    Accepted: :class:`Input`, raw ``int``, 4 ``bytes`` (.m64 layout), a tuple
    ``(buttons, x, y)``, a dict ``{"buttons": ..., "x": .., "y": ..}``, a button
    string such as ``"A|B"``, or ``None`` (neutral).
    """
    if inp is None:
        return 0
    if isinstance(inp, Input):
        return inp.value
    if isinstance(inp, bool):
        raise TypeError("bool is not a valid input")
    if isinstance(inp, int):
        return inp & 0xFFFFFFFF
    if isinstance(inp, (bytes, bytearray, memoryview)):
        return struct.unpack("<I", bytes(inp))[0]
    if isinstance(inp, tuple):
        return Input(*inp).value
    if isinstance(inp, dict):
        return Input(**inp).value
    if isinstance(inp, str):
        return Input(inp).value
    raise TypeError(f"cannot convert {type(inp)!r} to an input sample")


NEUTRAL = Input()
