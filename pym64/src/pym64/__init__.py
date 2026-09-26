"""pym64 - a programmatic Python interface to Mupen64Plus for input search / TAS work."""
from .emulator import Emulator, EmulatorError, SaveState, StaleFrameError, StepInfo
from .inputs import NEUTRAL, Button, Input, parse_buttons, to_value
from .m64 import M64Header, Movie, make_movie, read_m64, write_m64
from .memory import RDRAM
from .paths import find_paths
from .rom import RomInfo

__all__ = [
    "Emulator", "EmulatorError", "SaveState", "StaleFrameError", "StepInfo",
    "Button", "Input", "NEUTRAL", "parse_buttons", "to_value",
    "M64Header", "Movie", "make_movie", "read_m64", "write_m64",
    "RDRAM", "RomInfo", "find_paths",
]
__version__ = "0.1.0"
