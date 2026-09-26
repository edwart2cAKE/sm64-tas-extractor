"""Cross-process tests: every worker is a separate process with its own core."""
import numpy as np

from pym64 import Input
from pym64.pool import EmulatorPool

from conftest import needs_rom, rom_path

pytestmark = needs_rom


def _boot_and_hash(emu, n_vi, inputs):
    emu.reset()
    emu.advance_vi(n_vi)
    for i in inputs:
        emu.step(i)
    return emu.rdram.hash(), emu.vi_count, emu.poll_count, emu.get_frame().tobytes()


def _state_after(emu, n_vi):
    emu.reset()
    emu.advance_vi(n_vi)
    return emu.save_state()


def _continue_from(emu, state, inputs):
    emu.load_state(state)
    for i in inputs:
        emu.step(i)
    return emu.rdram.hash(), emu.vi_count, emu.poll_count


def test_cross_process_determinism_and_state_transfer():
    inputs = [Input("START") if i % 8 == 0 else Input(x=i % 50, y=-(i % 70)) for i in range(120)]
    with EmulatorPool(2, rom_path()) as pool:
        a = pool.submit_to(0, _boot_and_hash, 700, inputs)
        b = pool.submit_to(1, _boot_and_hash, 700, inputs)
        ra, rb = a.result(), b.result()
        assert ra == rb  # RAM hash, counters and framebuffer identical across processes
        # a state made in worker 0 continues identically in worker 1
        st = pool.submit_to(0, _state_after, 700).result()
        c0 = pool.submit_to(0, _continue_from, st, inputs).result()
        c1 = pool.submit_to(1, _continue_from, st, inputs).result()
        assert c0 == c1 == ra[:3]
