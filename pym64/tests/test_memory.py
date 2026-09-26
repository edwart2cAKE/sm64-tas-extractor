import struct

import numpy as np
import pytest

from pym64.memory import RDRAM


@pytest.fixture
def ram():
    buf = np.zeros(0x1000 // 4, dtype=np.uint32)
    r = RDRAM(buf.ctypes.data, buf.nbytes)
    r._keep = buf
    return r


def test_word_byteswap_semantics(ram):
    # m64p stores RDRAM as host-endian 32-bit words
    ram.words[0] = 0x11223344
    assert ram.u32(0x80000000) == 0x11223344
    assert ram.read(0x80000000, 4) == bytes.fromhex("11223344")
    assert ram.u8(0x80000000) == 0x11 and ram.u8(0x80000003) == 0x44
    assert ram.u16(0x80000000) == 0x1122 and ram.u16(0x80000002) == 0x3344
    assert ram.raw[0] == 0x44  # raw host byte order


def test_unaligned_and_writes(ram):
    ram.write(0x80000001, bytes.fromhex("AABBCCDDEE"))
    assert ram.read(0x80000000, 8) == bytes.fromhex("00AABBCCDDEE0000")
    assert ram.u32(0x80000001) == 0xAABBCCDD
    ram.write_u16(0xA0000010, 0xBEEF)
    assert ram.u16(0x10) == 0xBEEF
    ram.write_f32(0x80000020, 1.5)
    assert ram.f32(0x80000020) == 1.5
    assert ram.read(0x20, 4) == struct.pack(">f", 1.5)
    ram.write_u8(0x80000033, 0x7F)
    assert ram.words[0x30 // 4] == 0x7F
    assert ram.s16(0x80000010) == struct.unpack(">h", bytes.fromhex("BEEF"))[0]


def test_hash_changes(ram):
    h0 = ram.hash()
    ram.write_u8(0x80000100, 1)
    assert ram.hash() != h0
    assert ram.hash([(0x80000000, 0x10)]) == ram.hash([(0x80000000, 0x10)])


def test_bounds(ram):
    with pytest.raises(IndexError):
        ram.u32(0x80001000)
