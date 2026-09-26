import math

from pym64 import Input
from pym64.sm64 import SM64, adjust_stick

from conftest import needs_rom

pytestmark = needs_rom


def test_mario_state_and_camera(emu, ingame):
    emu.load_state(ingame)
    g = SM64(emu)
    m = g.mario()
    assert m.action_name == "IDLE"
    assert m.health == 0x880 and m.lives == 4
    assert g.level == 16 and g.area_index == 1 and g.course == 0  # castle grounds
    assert emu.rdram.u32(0x80361158) == emu.rdram.u32(g.field("marioObj"))
    x0, y0, z0 = m.pos
    cam_before = g.camera_yaw
    emu.step(Input(x=0, y=127))  # stick straight up
    m2 = g.mario()
    assert m2.action_name == "WALKING"
    assert m2.intended_mag == 32.0
    # intendedYaw = atan2s(-stickY, stickX) + camera yaw; stick up -> +0x8000
    assert (m2.intended_yaw - cam_before) & 0xFFFF == 0x8000
    assert m2.pos != (x0, y0, z0)
    emu.step(Input("A"))
    assert g.mario().action_name == "JUMP"


def test_rng_changes(emu, ingame):
    emu.load_state(ingame)
    g = SM64(emu)
    r0 = g.rng
    emu.advance_poll()
    assert g.rng != r0


def test_adjust_stick():
    assert adjust_stick(5, -7) == (0.0, 0.0, 0.0)
    assert adjust_stick(8, 0)[0] == 2.0
    x, y, mag = adjust_stick(127, 127)
    assert mag == 64.0 and math.isclose(x, y)
