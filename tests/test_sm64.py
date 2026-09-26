import numpy as np

from pym64 import Input
from pym64.sm64 import SM64
from tasx.sm64.state import GameplayHasher
from tasx.sm64.stick import adjust_stick, intended, s16, stick_table, yaw_dist


def test_adjust_stick_deadzone_and_clamp():
    x, y, m = adjust_stick([0, 7, 8, -8, 127], [0, -7, 0, 0, 127])
    assert list(x[:4]) == [0, 0, 2, -2] and list(y[:4]) == [0, 0, 0, 0]
    assert m[4] == 64


def test_stick_model_matches_game(emu, ingame):
    emu.load_state(ingame)
    g, T = SM64(emu), stick_table(emu.rdram)
    rng = np.random.default_rng(0)
    emu.step(Input(x=0, y=100))
    checked = 0
    for i in range(120):
        if i % 40 == 0:
            emu.step(Input("C_LEFT"))
            emu.step(Input())
        x, y = (int(v) for v in rng.integers(-128, 128, 2))
        cam = g.camera_yaw
        emu.step(Input(x=x, y=y))
        rel, mag, nz = intended(T.tab, x, y)
        if nz:
            assert s16(int(rel) + cam) == g.intended_yaw
            assert np.float32(mag) == np.float32(g.intended_mag)
            checked += 1
    assert checked > 100


def test_inverse_table_round_trip(emu, ingame):
    emu.load_state(ingame)
    T = stick_table(emu.rdram)
    for yaw in range(0, 0x10000, 1009):
        rx, ry = T.raw_for(yaw)
        rel, mag = T.describe(rx, ry)
        assert yaw_dist(rel, yaw) <= 96 and mag == 32.0


def test_gameplay_hash_ignores_input_echoes(emu, ingame):
    h = GameplayHasher(emu.rdram)
    out = []
    for inp in (Input(x=0, y=0), Input(x=7, y=-7), Input(x=45, y=-59), Input(x=84, y=-112)):
        emu.load_state(ingame)
        for _ in range(3):
            emu.step(inp)
        out.append(h())
    assert out[0] == out[1]            # both inside the deadzone
    assert out[2] == out[3]            # identical adjusted stick
    assert out[0] != out[2]            # moving vs standing still
