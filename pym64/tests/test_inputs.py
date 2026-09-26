import struct

import pytest

from pym64 import Button, Input, parse_buttons, to_value


def test_byte_layout_matches_m64():
    # byte0 bit7 = A, byte0 bit4 = Start, byte1 bit0 = C-Right, byte1 bit4 = R
    assert Input("A").to_bytes() == bytes([0x80, 0, 0, 0])
    assert Input("START").to_bytes() == bytes([0x10, 0, 0, 0])
    assert Input("Z").to_bytes() == bytes([0x20, 0, 0, 0])
    assert Input("B").to_bytes() == bytes([0x40, 0, 0, 0])
    assert Input("D_RIGHT").to_bytes() == bytes([0x01, 0, 0, 0])
    assert Input("C_RIGHT").to_bytes() == bytes([0, 0x01, 0, 0])
    assert Input("C_UP").to_bytes() == bytes([0, 0x08, 0, 0])
    assert Input("R").to_bytes() == bytes([0, 0x10, 0, 0])
    assert Input("L").to_bytes() == bytes([0, 0x20, 0, 0])
    assert Input(x=-128, y=127).to_bytes() == bytes([0, 0, 0x80, 0x7F])


def test_roundtrip_all_fields():
    i = Input("A|B|Z|C_LEFT|R", x=-37, y=100)
    assert Input.from_value(i.value) == i
    assert Input.from_bytes(i.to_bytes()) == i
    assert struct.unpack("<I", i.to_bytes())[0] == i.value


def test_coercions():
    assert to_value(None) == 0
    assert to_value("A") == 0x80
    assert to_value((Button.A | Button.B, 1, -1)) == Input("A B", 1, -1).value
    assert to_value({"buttons": "Z", "x": 5}) == Input("Z", 5).value
    assert to_value(bytes([0x80, 0, 0, 0])) == 0x80
    assert parse_buttons("a+cu") == Button.A | Button.C_UP


def test_range_checks():
    with pytest.raises(ValueError):
        Input(x=128)
    with pytest.raises(ValueError):
        parse_buttons("Q")
