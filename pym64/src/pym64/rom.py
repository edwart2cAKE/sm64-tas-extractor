"""ROM file helpers: byte-order normalisation and header parsing."""
from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass
from pathlib import Path

Z64_MAGIC = b"\x80\x37\x12\x40"  # big-endian (native)
V64_MAGIC = b"\x37\x80\x40\x12"  # 16-bit byte-swapped
N64_MAGIC = b"\x40\x12\x37\x80"  # 32-bit little-endian words


def to_z64(data: bytes) -> bytes:
    """Return the ROM in big-endian (.z64) byte order."""
    magic = bytes(data[:4])
    if magic == Z64_MAGIC:
        return bytes(data)
    import numpy as np

    arr = np.frombuffer(data, dtype=np.uint8)
    if magic == V64_MAGIC:
        return arr.reshape(-1, 2)[:, ::-1].tobytes()
    if magic == N64_MAGIC:
        return arr.reshape(-1, 4)[:, ::-1].tobytes()
    raise ValueError(f"not an N64 ROM (unknown magic {magic.hex()})")


# country code byte (header 0x3E) -> region / VI rate
_COUNTRIES = {
    0x37: ("Beta", 60), 0x41: ("Asia (NTSC)", 60), 0x42: ("Brazil", 60),
    0x43: ("China", 50), 0x44: ("Germany", 50), 0x45: ("USA", 60), 0x46: ("France", 50),
    0x47: ("Gateway 64 (NTSC)", 60), 0x48: ("Netherlands", 50), 0x49: ("Italy", 50),
    0x4A: ("Japan", 60), 0x4B: ("Korea", 60), 0x4C: ("Gateway 64 (PAL)", 50),
    0x4E: ("Canada", 60), 0x50: ("Europe", 50), 0x53: ("Spain", 50),
    0x55: ("Australia", 50), 0x57: ("Scandinavia", 50), 0x58: ("Europe", 50),
    0x59: ("Europe", 50),
}


@dataclass(frozen=True)
class RomInfo:
    path: str
    name: str            # internal name (header 0x20, 20 bytes, stripped)
    name_raw: bytes      # the 20 raw bytes
    crc1: int            # header 0x10, big-endian value (as shown in mupen64plus.ini)
    crc2: int            # header 0x14
    game_id: str         # 4 chars, e.g. "NSME"
    country: int         # header 0x3E byte, e.g. 0x45 ('E' = USA)
    version: int         # header 0x3F
    md5: str             # md5 of the .z64 (big-endian) image, uppercase hex like mupen64plus
    size: int
    header: bytes        # first 0x40 bytes, z64 order

    @property
    def region(self) -> str:
        return _COUNTRIES.get(self.country, ("Unknown", 60))[0]

    @property
    def vi_per_second(self) -> int:
        return _COUNTRIES.get(self.country, ("Unknown", 60))[1]

    @property
    def m64_crc(self) -> int:
        """Value of the .m64 ``ROM CRC`` field (header bytes 0x10..0x13 read little-endian)."""
        return struct.unpack("<I", self.header[0x10:0x14])[0]

    @property
    def m64_country(self) -> int:
        """Value of the .m64 ``country code`` field (header bytes 0x3E..0x3F read little-endian)."""
        return struct.unpack("<H", self.header[0x3E:0x40])[0]

    @classmethod
    def from_bytes(cls, data: bytes, path: str = "") -> "RomInfo":
        z = to_z64(data)
        h = z[:0x40]
        name_raw = h[0x20:0x34]
        return cls(
            path=path,
            name=name_raw.split(b"\x00")[0].decode("ascii", "replace").strip(),
            name_raw=name_raw,
            crc1=struct.unpack(">I", h[0x10:0x14])[0],
            crc2=struct.unpack(">I", h[0x14:0x18])[0],
            game_id=h[0x3B:0x3F].decode("ascii", "replace"),
            country=h[0x3E],
            version=h[0x3F],
            md5=hashlib.md5(z).hexdigest().upper(),
            size=len(z),
            header=h,
        )

    @classmethod
    def from_file(cls, path: "str | os.PathLike") -> "RomInfo":
        p = Path(path)
        return cls.from_bytes(p.read_bytes(), str(p))


# Known Super Mario 64 dumps (md5 of the .z64 image).
SM64_MD5 = {
    "20B854B239203BAF6C961B850A4A51A2": "US",
    "85D61F5525AF708C9F1E84DCE6DC10E9": "JP",
    "45676429EF6B90E65B517129B700308E": "EU",
    "2D727C3278AA232D94F2FB45AEC4D303": "SH",  # Shindou
}
