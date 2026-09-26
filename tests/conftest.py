import os
from pathlib import Path

import pytest

ROM = os.environ.get("SM64_ROM")


@pytest.fixture(scope="session")
def emu():
    if not ROM or not Path(ROM).is_file():
        pytest.skip("needs a SM64 US ROM in $SM64_ROM")
    from pym64 import Emulator

    e = Emulator(ROM)
    yield e
    e.close()


@pytest.fixture(scope="session")
def ingame(emu):
    from tasx.groundtruth import reach_gameplay

    return reach_gameplay(emu)[0]
