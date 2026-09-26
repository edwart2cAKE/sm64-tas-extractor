import struct

import numpy as np

from pym64 import Input, M64Header, Movie, make_movie, read_m64, write_m64
from pym64.rom import RomInfo


def fake_rom():
    h = bytearray(0x1000)
    h[0:4] = b"\x80\x37\x12\x40"
    h[0x10:0x14] = bytes.fromhex("635A2BFF")
    h[0x14:0x18] = bytes.fromhex("8B022326")
    h[0x20:0x34] = b"SUPER MARIO 64      "
    h[0x3B:0x3F] = b"NSME"
    return RomInfo.from_bytes(bytes(h))


def test_header_offsets(tmp_path):
    rom = fake_rom()
    inputs = [Input("A", 1, 2), Input(x=-5, y=7), Input("START")]
    p = tmp_path / "t.m64"
    write_m64(p, inputs, rom, vi_count=123, author="me", description="desc", rerecords=9, uid=42)
    b = p.read_bytes()
    assert len(b) == 0x400 + 4 * 3
    assert b[:4] == b"M64\x1a"
    assert struct.unpack_from("<I", b, 0x4)[0] == 3
    assert struct.unpack_from("<I", b, 0x8)[0] == 42
    assert struct.unpack_from("<I", b, 0xC)[0] == 123
    assert struct.unpack_from("<I", b, 0x10)[0] == 9
    assert b[0x14] == 60 and b[0x15] == 1 and b[0x16] == 0 and b[0x17] == 0
    assert struct.unpack_from("<I", b, 0x18)[0] == 3
    assert struct.unpack_from("<H", b, 0x1C)[0] == 2
    assert struct.unpack_from("<I", b, 0x20)[0] == 1
    assert b[0xC4:0xD8] == b"SUPER MARIO 64      "
    # CRC and country: ROM header bytes copied verbatim (LE read of BE header)
    assert b[0xE4:0xE8] == bytes.fromhex("635A2BFF")
    assert b[0xE8:0xEA] == b"E\x00"
    assert b[0x222:0x224] == b"me"
    assert b[0x300:0x304] == b"desc"
    assert b[0x400:0x404] == bytes([0x80, 0, 1, 2])
    assert b[0x404:0x408] == bytes([0, 0, 0xFB, 7])


def test_roundtrip(tmp_path):
    rom = fake_rom()
    inputs = [Input("A", i % 100, -i % 100) for i in range(500)]
    p = tmp_path / "r.m64"
    write_m64(p, inputs, rom, author="ü" * 200)
    m = read_m64(p)
    assert m.inputs() == inputs
    assert m.header.rom_name.startswith("SUPER MARIO 64")
    assert m.header.rom_crc == rom.m64_crc
    assert len(m.header.author.encode()) <= 222
    # rewrite is byte-identical
    assert m.to_bytes() == p.read_bytes()


def test_multi_controller_and_reserved_roundtrip():
    h = M64Header(controller_flags=M64Header.make_controller_flags(present=(0, 2)), controllers=2)
    samples = np.array([[1, 2], [3, 4]], dtype=np.uint32)
    raw = bytearray(Movie(h, samples).to_bytes())
    raw[0x50] = 0xAB  # something in a reserved region
    m = Movie.from_bytes(bytes(raw))
    assert m.header.present_ports() == [0, 2]
    assert m.samples.tolist() == [[1, 2], [3, 4]]
    q = m.queue_entries()
    assert q[1].tolist() == [3, 0, 4, 0]
    assert m.to_bytes()[0x50] == 0xAB
