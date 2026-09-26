"""Read and write Mupen64 ``.m64`` movie files.

Layout (version 3, all integers little-endian; see TASVideos "M64" format
page and mupen64-rr-lua's ``vcr.h``):

======  ====  ===========================================================
offset  size  field
======  ====  ===========================================================
0x000   4     signature ``4D 36 34 1A`` ("M64\\x1A")
0x004   u32   version (3)
0x008   u32   movie UID (recording start time, Unix seconds)
0x00C   u32   number of VIs
0x010   u32   rerecord count
0x014   u8    VIs per second (60 NTSC / 50 PAL)
0x015   u8    number of controllers
0x016   u8    extended version (mupen64-rr-lua; 0 = none)
0x017   u8    extended flags
0x018   u32   number of input samples
0x01C   u16   start type (1 = snapshot, 2 = power-on, 4 = EEPROM)
0x01E   u16   reserved
0x020   u32   controller flags (bit n: controller n+1 present,
              bit 4+n: mempak, bit 8+n: rumble pak)
0x024   32    extended data (mupen64-rr-lua; zero otherwise)
0x044   128   reserved
0x0C4   32    internal ROM name (ASCII)
0x0E4   u32   ROM CRC1 (ROM header bytes 0x10..0x13 read as LE u32)
0x0E8   u16   ROM country code (ROM header bytes 0x3E..0x3F read as LE u16)
0x0EA   56    reserved
0x122   64    video plugin name
0x162   64    sound plugin name
0x1A2   64    input plugin name
0x1E2   64    RSP plugin name
0x222   222   author (UTF-8)
0x300   256   description (UTF-8)
0x400   ...   input data: per sample, 4 bytes for each *present*
              controller in port order (see :mod:`pym64.inputs`)
======  ====  ===========================================================
"""
from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .inputs import Input, InputLike, to_value

SIGNATURE = b"M64\x1a"
HEADER_SIZE = 0x400

START_SNAPSHOT = 1
START_POWER_ON = 2
START_EEPROM = 4
_START_NAMES = {"snapshot": START_SNAPSHOT, "power_on": START_POWER_ON, "poweron": START_POWER_ON,
                "eeprom": START_EEPROM}


def _cstr(b: bytes, encoding="ascii") -> str:
    return b.split(b"\x00", 1)[0].decode(encoding, "replace")


def _pad(s: "str | bytes", size: int, encoding="ascii") -> bytes:
    b = s if isinstance(s, (bytes, bytearray)) else s.encode(encoding, "replace")
    b = bytes(b)[:size]
    if encoding == "utf-8":  # don't cut a multi-byte character in half
        b = b.decode("utf-8", "ignore").encode("utf-8")
    return b + b"\x00" * (size - len(b))


@dataclass
class M64Header:
    version: int = 3
    uid: int = 0
    vi_count: int = 0
    rerecords: int = 0
    vi_per_second: int = 60
    controllers: int = 1
    extended_version: int = 0
    extended_flags: int = 0
    input_samples: int = 0
    start_type: int = START_POWER_ON
    controller_flags: int = 0x1
    extended_data: bytes = b"\x00" * 32
    rom_name: str = ""
    rom_crc: int = 0
    rom_country: int = 0
    video_plugin: str = ""
    audio_plugin: str = ""
    input_plugin: str = ""
    rsp_plugin: str = ""
    author: str = ""
    description: str = ""
    raw: Optional[bytes] = field(default=None, repr=False)  # original 1024 bytes when read

    # -- controller flag helpers ---------------------------------------------
    def present_ports(self) -> list[int]:
        return [p for p in range(4) if self.controller_flags & (1 << p)]

    @staticmethod
    def make_controller_flags(present=(0,), mempak=(), rumble=()) -> int:
        f = 0
        for p in present:
            f |= 1 << p
        for p in mempak:
            f |= 1 << (4 + p)
        for p in rumble:
            f |= 1 << (8 + p)
        return f

    # -- (de)serialisation ------------------------------------------------------
    @classmethod
    def unpack(cls, b: bytes) -> "M64Header":
        if len(b) < HEADER_SIZE:
            raise ValueError("file too short for an .m64 header")
        if b[:4] != SIGNATURE:
            raise ValueError(f"bad .m64 signature {b[:4]!r}")
        (version, uid, vi_count, rerecords, vips, ncont, extv, extf, nsamples,
         start, _res, cflags) = struct.unpack_from("<IIIIBBBBIHHI", b, 4)
        return cls(
            version=version, uid=uid, vi_count=vi_count, rerecords=rerecords,
            vi_per_second=vips, controllers=ncont, extended_version=extv,
            extended_flags=extf, input_samples=nsamples, start_type=start,
            controller_flags=cflags, extended_data=bytes(b[0x24:0x44]),
            rom_name=_cstr(b[0xC4:0xE4]),
            rom_crc=struct.unpack_from("<I", b, 0xE4)[0],
            rom_country=struct.unpack_from("<H", b, 0xE8)[0],
            video_plugin=_cstr(b[0x122:0x162]), audio_plugin=_cstr(b[0x162:0x1A2]),
            input_plugin=_cstr(b[0x1A2:0x1E2]), rsp_plugin=_cstr(b[0x1E2:0x222]),
            author=_cstr(b[0x222:0x300], "utf-8"), description=_cstr(b[0x300:0x400], "utf-8"),
            raw=bytes(b[:HEADER_SIZE]),
        )

    def pack(self) -> bytes:
        # start from the original bytes so unknown/reserved regions round-trip
        out = bytearray(self.raw if self.raw is not None else b"\x00" * HEADER_SIZE)
        out[0:4] = SIGNATURE
        struct.pack_into("<IIIIBBBBIHHI", out, 4, self.version, self.uid & 0xFFFFFFFF,
                         self.vi_count, self.rerecords, self.vi_per_second, self.controllers,
                         self.extended_version, self.extended_flags, self.input_samples,
                         self.start_type, 0 if self.raw is None else struct.unpack_from("<H", self.raw, 0x1E)[0],
                         self.controller_flags)
        out[0x24:0x44] = _pad(self.extended_data, 32)
        out[0xC4:0xE4] = _pad(self.rom_name, 32)
        struct.pack_into("<IH", out, 0xE4, self.rom_crc & 0xFFFFFFFF, self.rom_country & 0xFFFF)
        out[0x122:0x162] = _pad(self.video_plugin, 64)
        out[0x162:0x1A2] = _pad(self.audio_plugin, 64)
        out[0x1A2:0x1E2] = _pad(self.input_plugin, 64)
        out[0x1E2:0x222] = _pad(self.rsp_plugin, 64)
        out[0x222:0x300] = _pad(self.author, 222, "utf-8")
        out[0x300:0x400] = _pad(self.description, 256, "utf-8")
        return bytes(out)


@dataclass
class Movie:
    """An .m64 movie: header + ``samples`` array of shape (n, controllers), dtype uint32."""

    header: M64Header
    samples: np.ndarray

    def __len__(self) -> int:
        return int(self.samples.shape[0])

    def inputs(self, port_index: int = 0) -> list[Input]:
        """Samples of the ``port_index``-th *present* controller as :class:`Input`."""
        return [Input.from_value(int(v)) for v in self.samples[:, port_index]]

    def values(self, port_index: int = 0) -> np.ndarray:
        return self.samples[:, port_index].copy()

    def queue_entries(self) -> np.ndarray:
        """Samples expanded to the (n, 4) per-port layout used by the input plugin queue."""
        q = np.zeros((len(self), 4), dtype=np.uint32)
        for i, port in enumerate(self.header.present_ports()):
            q[:, port] = self.samples[:, i]
        return q

    # -- io -----------------------------------------------------------------------
    @classmethod
    def read(cls, path: "str | os.PathLike") -> "Movie":
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "Movie":
        h = M64Header.unpack(data)
        ncont = max(1, len(h.present_ports()) or h.controllers)
        body = data[HEADER_SIZE:]
        n_avail = len(body) // (4 * ncont)
        n = min(h.input_samples, n_avail) if h.input_samples else n_avail
        arr = np.frombuffer(body[: n * 4 * ncont], dtype="<u4").astype(np.uint32).reshape(n, ncont)
        return cls(h, arr)

    def to_bytes(self) -> bytes:
        h = self.header
        s = np.asarray(self.samples, dtype=np.uint32)
        if s.ndim == 1:
            s = s[:, None]
        h.input_samples = int(s.shape[0])
        h.controllers = int(s.shape[1])
        return h.pack() + s.astype("<u4").tobytes()

    def write(self, path: "str | os.PathLike") -> None:
        Path(path).write_bytes(self.to_bytes())


def make_movie(
    inputs: "Iterable[InputLike] | np.ndarray",
    rom=None,
    *,
    vi_count: Optional[int] = None,
    start: "str | int" = "power_on",
    author: str = "",
    description: str = "",
    rerecords: int = 0,
    vi_per_second: Optional[int] = None,
    plugins: Sequence[str] = ("", "", "pym64 programmatic input", ""),
    uid: Optional[int] = None,
) -> Movie:
    """Build a single-controller :class:`Movie` from per-poll inputs.

    ``rom`` is a :class:`pym64.rom.RomInfo` (fills name/CRC/country/VI rate).
    ``vi_count`` should be the emulator's VI counter at the end of the movie;
    if omitted it is estimated as ``2 * len(inputs)`` (SM64 runs at 2 VIs per
    poll without lag), which only affects the length shown by players.
    """
    if isinstance(inputs, np.ndarray):
        vals = inputs.astype(np.uint32).reshape(-1)
    else:
        vals = np.array([to_value(i) for i in inputs], dtype=np.uint32)
    st = _START_NAMES[start] if isinstance(start, str) else int(start)
    h = M64Header(
        uid=int(time.time()) if uid is None else uid,
        vi_count=int(vi_count if vi_count is not None else 2 * len(vals)),
        rerecords=rerecords,
        vi_per_second=vi_per_second or (rom.vi_per_second if rom is not None else 60),
        controllers=1,
        input_samples=len(vals),
        start_type=st,
        controller_flags=0x1,
        rom_name=(rom.name_raw.rstrip(b"\x00").decode("ascii", "replace") if rom is not None else ""),
        rom_crc=rom.m64_crc if rom is not None else 0,
        rom_country=rom.m64_country if rom is not None else 0,
        video_plugin=plugins[0], audio_plugin=plugins[1], input_plugin=plugins[2], rsp_plugin=plugins[3],
        author=author, description=description,
    )
    return Movie(h, vals.reshape(-1, 1))


def read_m64(path: "str | os.PathLike") -> Movie:
    return Movie.read(path)


def write_m64(path: "str | os.PathLike", inputs, rom=None, **kw) -> Movie:
    """Write an .m64 (see :func:`make_movie` for the keyword arguments)."""
    m = make_movie(inputs, rom, **kw)
    m.write(path)
    return m
