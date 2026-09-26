"""Shared fixtures.

Tests that need the emulator require the patched core (scripts/build_mupen64plus.sh)
and a Super Mario 64 (US) ROM given by the SM64_ROM environment variable; they
are skipped otherwise. Only one Emulator can exist per process, so emulator
tests share one session-scoped instance and reset it as needed.
"""
import os
from pathlib import Path

import pytest

ROM_ENV = "SM64_ROM"


def rom_path():
    p = os.environ.get(ROM_ENV)
    if not p or not Path(p).is_file():
        return None
    return p


def core_available():
    try:
        from pym64.paths import find_paths

        find_paths()
        return True
    except FileNotFoundError:
        return False


needs_rom = pytest.mark.skipif(
    rom_path() is None or not core_available(),
    reason=f"needs the patched core and a SM64 US ROM in ${ROM_ENV}",
)


@pytest.fixture(scope="session")
def rom():
    p = rom_path()
    if p is None or not core_available():
        pytest.skip(f"needs the patched core and a SM64 US ROM in ${ROM_ENV}")
    return p


@pytest.fixture(scope="session")
def emu(rom):
    from pym64 import Emulator

    e = Emulator(rom)
    yield e
    e.close()


def mash_to_gameplay(emu, max_polls=3000):
    """From power-on, press Start/A until Mario is idle outside the castle."""
    from pym64 import Input
    from pym64.sm64 import SM64

    emu.reset()
    g = SM64(emu)
    emu.advance_vi(660)
    for i in range(max_polls):
        phase = i % 4
        emu.step(Input("START") if phase == 0 else (Input("A") if phase == 2 else Input()))
        if g.action == 0x0C400201:
            return emu.save_state()
    raise RuntimeError("did not reach gameplay")


@pytest.fixture(scope="session")
def ingame(emu):
    """SaveState with Mario idle at the start of castle grounds."""
    return mash_to_gameplay(emu)
