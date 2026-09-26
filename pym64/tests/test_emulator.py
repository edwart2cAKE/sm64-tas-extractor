import numpy as np
import pytest

from pym64 import Emulator, EmulatorError, Input, SaveState, StaleFrameError
from pym64.sm64 import SM64

from conftest import needs_rom

pytestmark = needs_rom


def run_hash(emu, inputs):
    for i in inputs:
        emu.step(i)
    return emu.rdram.hash()


def rand_inputs(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b = int(rng.integers(0, 1 << 14)) & ~0x10  # never Start (pause menu)
        out.append(Input(b & 0x3FEF, int(rng.integers(-128, 128)), int(rng.integers(-128, 128))))
    return out


def test_power_on_counters(emu):
    emu.reset()
    assert (emu.vi_count, emu.poll_count, emu.frame_count) == (0, 0, 0)
    one_emu_only = pytest.raises(EmulatorError)
    with one_emu_only:
        Emulator()


def test_advance_vi_exact(emu):
    emu.reset()
    info = emu.advance_vi(1)
    assert info.vi_count == 1 and info.vis == 1
    info = emu.advance_vi(59)
    assert info.vi_count == 60 and info.vis == 59


def test_advance_poll_and_timer(emu):
    emu.reset()
    emu.advance_vi(660)
    g = SM64(emu)
    for _ in range(10):
        info = emu.advance_poll()
        assert info.polls == 1 and not info.hit_limit
        assert info.vis in (1, 2, 3)
    # gGlobalTimer counts game frames = polls (it starts one behind)
    assert g.global_timer == emu.poll_count - 1
    # gNumVblanks counts VIs
    assert g.num_vblanks == emu.vi_count - 1


def test_poll_limit_reported(emu):
    emu.reset()
    info = emu.advance_poll(1, max_vis=5)  # no polls in the first VIs after boot
    assert info.hit_limit and info.polls == 0 and info.vis == 5


def test_input_reaches_game(emu, ingame):
    emu.load_state(ingame)
    g = SM64(emu)
    emu.step(Input("A", x=30, y=-100))
    c = g.controller()
    assert (c["raw_x"], c["raw_y"]) == (30, -100)
    assert c["down"] & 0x8000  # A in the game's button mask
    assert emu.last_polled() == Input("A", 30, -100)


def test_savestate_determinism_same_process(emu, ingame):
    seq = rand_inputs(120, seed=1)
    emu.load_state(ingame)
    h1 = run_hash(emu, seq)
    f1 = emu.get_frame()
    c1 = (emu.vi_count, emu.poll_count, emu.frame_count)
    emu.load_state(ingame)
    h2 = run_hash(emu, seq)
    f2 = emu.get_frame()
    assert h1 == h2
    assert c1 == (emu.vi_count, emu.poll_count, emu.frame_count)
    assert np.array_equal(f1, f2)
    # a different input sequence diverges
    emu.load_state(ingame)
    assert run_hash(emu, rand_inputs(120, seed=2)) != h1


def test_save_mid_sequence_and_bytes_roundtrip(emu, ingame):
    seq = rand_inputs(60, seed=3)
    emu.load_state(ingame)
    run_hash(emu, seq[:30])
    mid = SaveState.from_bytes(emu.save_state().to_bytes(compress=1))
    h_ref = run_hash(emu, seq[30:])
    emu.load_state(ingame)  # somewhere else
    emu.load_state(mid)
    assert emu.poll_count == mid.poll_count and emu.vi_count == mid.vi_count
    assert run_hash(emu, seq[30:]) == h_ref


def test_save_into_reuses_buffer(emu, ingame):
    emu.load_state(ingame)
    s = emu.save_state()
    buf_id = id(s.data)
    emu.advance_poll()
    emu.save_state(into=s)
    assert id(s.data) == buf_id and s.poll_count == ingame.poll_count + 1


def test_stale_frame_after_load(emu, ingame):
    emu.load_state(ingame)
    with pytest.raises(StaleFrameError):
        emu.get_frame()
    emu.advance_poll()
    img = emu.get_frame()
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
    assert img.std() > 10  # not a blank frame


def test_queue_play_equals_stepping(emu, ingame):
    seq = rand_inputs(40, seed=4)
    emu.load_state(ingame)
    h_step = run_hash(emu, seq)
    c_step = emu.poll_count
    emu.load_state(ingame)
    info = emu.play(seq)
    assert info.polls == 40
    assert emu.poll_count == c_step
    assert emu.rdram.hash() == h_step


def test_recording_to_movie(emu, ingame, tmp_path):
    seq = rand_inputs(20, seed=5)
    emu.load_state(ingame)
    emu.start_recording()
    run_hash(emu, seq)
    rec = emu.stop_recording()
    assert rec.shape == (20, 4)
    assert [Input.from_value(int(v)) for v in rec[:, 0]] == seq
    mv = emu.make_movie(rec[:, 0], vi_count=emu.vi_count)
    p = tmp_path / "x.m64"
    mv.write(p)
    from pym64 import read_m64

    assert read_m64(p).inputs() == seq


def test_poll_callback(emu, ingame):
    emu.load_state(ingame)
    seen = []

    def cb(port, idx, cur):
        seen.append(idx)
        return Input("B", 0, 50)

    emu.set_poll_callback(cb)
    try:
        emu.advance_poll(3)
    finally:
        emu.set_poll_callback(None)
    assert seen == [ingame.poll_count, ingame.poll_count + 1, ingame.poll_count + 2]
    assert SM64(emu).controller()["raw_y"] == 50


def test_reset_restores_power_on(emu):
    emu.reset()
    h0 = emu.rdram.hash()
    emu.advance_vi(100)
    emu.reset()
    assert emu.vi_count == 0 and emu.rdram.hash() == h0
