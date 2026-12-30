"""RDRAM access with N64 (big-endian) semantics.

Mupen64Plus keeps RDRAM as an array of host-endian 32-bit words, so on a
little-endian host the N64 byte at address ``a`` lives at host byte
``a ^ 3`` and the halfword at ``a`` at host halfword ``(a ^ 2) >> 1``. This
class hides that. :attr:`RDRAM.words` is the zero-copy raw view (host-endian
words), which is what you want for hashing.

Addresses may be KSEG0 (``0x80xxxxxx``), KSEG1 (``0xA0xxxxxx``) or physical.
Access is only safe while the emulator is parked (between ``advance_*`` calls).
"""
from __future__ import annotations

import ctypes
import struct
import sys
from typing import Any

import numpy as np

if sys.byteorder != "little":  # pragma: no cover
    raise ImportError("pym64.memory assumes a little-endian host")


class RDRAM:
    def __init__(self, ptr: int, size: int):
        self.base_ptr = int(ptr)          # host address of RDRAM (not the ptr() method)
        self.size = int(size)
        self.sm64_version = "US"          # which SM64 address map applies (set by Emulator.load_rom)
        arr_t = ctypes.c_uint32 * (self.size // 4)
        self._carr = arr_t.from_address(self.base_ptr)
        #: zero-copy numpy view of RDRAM as host-endian uint32 words
        self.words: np.ndarray = np.ctypeslib.as_array(self._carr)
        #: same memory as raw host bytes (NOT N64 byte order)
        self.raw: np.ndarray = self.words.view(np.uint8)

    # -- address helpers ---------------------------------------------------------
    def phys(self, addr: int) -> int:
        a = int(addr) & 0x1FFFFFFF
        if a >= self.size:
            raise IndexError(f"address {addr:#x} outside RDRAM ({self.size:#x} bytes)")
        return a

    def view(self) -> memoryview:
        """Raw memoryview of RDRAM (host-endian words) for fast hashing."""
        return memoryview(self.raw)

    # -- bulk -------------------------------------------------------------------
    def read(self, addr: int, size: int) -> bytes:
        """``size`` bytes starting at ``addr`` in N64 (big-endian) byte order."""
        if size <= 0:
            return b""
        a = self.phys(addr)
        end = a + size
        if end > self.size:
            raise IndexError("read past end of RDRAM")
        w0, w1 = a >> 2, (end + 3) >> 2
        be = self.words[w0:w1].byteswap().tobytes()
        off = a - (w0 << 2)
        return be[off:off + size]

    def write(self, addr: int, data: bytes) -> None:
        """Write big-endian ``data`` at ``addr``. Beware: with the dynarec,
        overwriting *code* needs a cache invalidation that this does not do."""
        data = bytes(data)
        if not data:
            return
        a = self.phys(addr)
        end = a + len(data)
        if end > self.size:
            raise IndexError("write past end of RDRAM")
        w0, w1 = a >> 2, (end + 3) >> 2
        be = bytearray(self.words[w0:w1].byteswap().tobytes())
        off = a - (w0 << 2)
        be[off:off + len(data)] = data
        self.words[w0:w1] = np.frombuffer(bytes(be), dtype=">u4")

    def read_words(self, addr: int, count: int) -> np.ndarray:
        """``count`` u32 values (numeric, word-aligned ``addr``)."""
        a = self.phys(addr)
        if a & 3:
            raise ValueError("unaligned word address")
        return self.words[a >> 2:(a >> 2) + count].copy()

    # -- scalars ------------------------------------------------------------------
    def u32(self, addr: int) -> int:
        a = self.phys(addr)
        if a & 3:
            return struct.unpack(">I", self.read(addr, 4))[0]
        return int(self.words[a >> 2])

    def u16(self, addr: int) -> int:
        a = self.phys(addr)
        if a & 1:
            return struct.unpack(">H", self.read(addr, 2))[0]
        w = int(self.words[a >> 2])
        return (w >> 16) & 0xFFFF if (a & 2) == 0 else w & 0xFFFF

    def u8(self, addr: int) -> int:
        a = self.phys(addr)
        return int(self.raw[a ^ 3])

    def s8(self, addr: int) -> int:
        v = self.u8(addr)
        return v - 0x100 if v & 0x80 else v

    def s16(self, addr: int) -> int:
        v = self.u16(addr)
        return v - 0x10000 if v & 0x8000 else v

    def s32(self, addr: int) -> int:
        v = self.u32(addr)
        return v - 0x100000000 if v & 0x80000000 else v

    def u64(self, addr: int) -> int:
        return (self.u32(addr) << 32) | self.u32(addr + 4)

    def f32(self, addr: int) -> float:
        return struct.unpack(">f", struct.pack(">I", self.u32(addr)))[0]

    def f64(self, addr: int) -> float:
        return struct.unpack(">d", struct.pack(">Q", self.u64(addr)))[0]

    def vec3f(self, addr: int) -> tuple[float, float, float]:
        return struct.unpack(">3f", self.read(addr, 12))

    def vec3s(self, addr: int) -> tuple[int, int, int]:
        return struct.unpack(">3h", self.read(addr, 6))

    def ptr(self, addr: int) -> int:
        """Read a pointer (u32); returns 0 for NULL."""
        return self.u32(addr)

    # -- scalar writes ---------------------------------------------------------------
    def write_u32(self, addr: int, v: int) -> None:
        a = self.phys(addr)
        if a & 3:
            self.write(addr, struct.pack(">I", v & 0xFFFFFFFF))
        else:
            self.words[a >> 2] = v & 0xFFFFFFFF

    def write_u16(self, addr: int, v: int) -> None:
        self.write(addr, struct.pack(">H", v & 0xFFFF))

    def write_u8(self, addr: int, v: int) -> None:
        a = self.phys(addr)
        self.raw[a ^ 3] = v & 0xFF

    def write_f32(self, addr: int, v: float) -> None:
        self.write(addr, struct.pack(">f", v))

    def write_s16(self, addr: int, v: int) -> None:
        self.write_u16(addr, v)

    # -- hashing ---------------------------------------------------------------------
    def hash(self, regions=None) -> int:
        """Fast 64-bit hash of RDRAM (or of ``[(addr, size), ...]`` regions,
        word aligned). Uses xxhash if installed, else blake2b."""
        h: Any    # xxhash.xxh3_64 or hashlib.blake2b: both have update() and digest()
        try:
            import xxhash

            h = xxhash.xxh3_64()
        except ImportError:  # pragma: no cover
            import hashlib

            h = hashlib.blake2b(digest_size=8)
        if regions is None:
            h.update(memoryview(self.raw))
        else:
            for addr, size in regions:
                a = self.phys(addr)
                h.update(memoryview(self.raw[a & ~3:(a + size + 3) & ~3]))
        d = h.digest()
        return int.from_bytes(d[:8], "little")
