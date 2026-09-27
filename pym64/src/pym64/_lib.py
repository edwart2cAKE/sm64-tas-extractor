"""Low-level ctypes bindings for the Mupen64Plus core and the pym64 input plugin.

Only what pym64 needs is bound. Everything here is private; use
:class:`pym64.Emulator`.
"""
from __future__ import annotations

import ctypes
import os
from ctypes import (
    CFUNCTYPE, POINTER, Structure, byref, c_char_p, c_float, c_int, c_size_t,
    c_uint, c_uint32, c_uint64, c_long, c_void_p,
)

# --- m64p_types.h -----------------------------------------------------------
M64ERR_SUCCESS = 0
M64ERR_NAMES = [
    "SUCCESS", "NOT_INIT", "ALREADY_INIT", "INCOMPATIBLE", "INPUT_ASSERT",
    "INPUT_INVALID", "INPUT_NOT_FOUND", "NO_MEMORY", "FILES", "INTERNAL",
    "INVALID_STATE", "PLUGIN_FAIL", "SYSTEM_FAIL", "UNSUPPORTED", "WRONG_TYPE",
]

M64PLUGIN_RSP, M64PLUGIN_GFX, M64PLUGIN_AUDIO, M64PLUGIN_INPUT, M64PLUGIN_CORE = 1, 2, 3, 4, 5

M64TYPE_INT, M64TYPE_FLOAT, M64TYPE_BOOL, M64TYPE_STRING = 1, 2, 3, 4

M64MSG_ERROR, M64MSG_WARNING, M64MSG_INFO, M64MSG_STATUS, M64MSG_VERBOSE = 1, 2, 3, 4, 5

M64CORE_EMU_STATE = 1
M64CORE_VIDEO_MODE = 2
M64CORE_SPEED_LIMITER = 5
M64CORE_VIDEO_SIZE = 6

M64CMD_ROM_OPEN = 1
M64CMD_ROM_CLOSE = 2
M64CMD_ROM_GET_HEADER = 3
M64CMD_ROM_GET_SETTINGS = 4
M64CMD_EXECUTE = 5
M64CMD_STOP = 6
M64CMD_CORE_STATE_QUERY = 9
M64CMD_SET_FRAME_CALLBACK = 15
M64CMD_CORE_STATE_SET = 17
M64CMD_RESET = 19

M64P_DBG_PTR_RDRAM = 1

FRONTEND_API_VERSION = 0x020106

DebugCallback = CFUNCTYPE(None, c_void_p, c_int, c_char_p)
StateCallback = CFUNCTYPE(None, c_void_p, c_int, c_int)


class Counters(Structure):
    """Mirror of ``pym64_counters`` in pym64_input.c."""

    _fields_ = [
        ("vi", c_uint64),
        ("polls", c_uint64),
        ("frames", c_uint64),
        ("lag_vis", c_uint64),
        ("frames_since_load", c_uint64),
        ("polls_this_vi", c_uint64),
    ]

    def as_tuple(self) -> tuple[int, ...]:
        return tuple(getattr(self, f[0]) for f in self._fields_)

    @classmethod
    def from_tuple(cls, t) -> "Counters":
        return cls(*t)


# run modes (pym64_input.c)
MODE_FREE, MODE_ANY, MODE_VI, MODE_POLL, MODE_FRAME = 0, 1, 2, 3, 4
WAIT_STOPPED, WAIT_TIMEOUT, WAIT_ENDED = 1, 0, -1


class M64Error(RuntimeError):
    """Error returned by a Mupen64Plus API call."""

    def __init__(self, what: str, code: int):
        name = M64ERR_NAMES[code] if 0 <= code < len(M64ERR_NAMES) else str(code)
        super().__init__(f"{what} failed: M64ERR_{name} ({code})")
        self.code = code


def check(what: str, code: int) -> None:
    if code != M64ERR_SUCCESS:
        raise M64Error(what, code)


def load_core(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path, mode=os.RTLD_NOW | ctypes.RTLD_GLOBAL)
    f = lib.CoreStartup
    f.argtypes = [c_int, c_char_p, c_char_p, c_void_p, DebugCallback, c_void_p, StateCallback]
    f.restype = c_int
    lib.CoreShutdown.argtypes = []
    lib.CoreShutdown.restype = c_int
    lib.CoreAttachPlugin.argtypes = [c_int, c_void_p]
    lib.CoreAttachPlugin.restype = c_int
    lib.CoreDetachPlugin.argtypes = [c_int]
    lib.CoreDetachPlugin.restype = c_int
    lib.CoreDoCommand.argtypes = [c_int, c_int, c_void_p]
    lib.CoreDoCommand.restype = c_int
    lib.CoreErrorMessage.argtypes = [c_int]
    lib.CoreErrorMessage.restype = c_char_p
    lib.ConfigOpenSection.argtypes = [c_char_p, POINTER(c_void_p)]
    lib.ConfigOpenSection.restype = c_int
    lib.ConfigSetParameter.argtypes = [c_void_p, c_char_p, c_int, c_void_p]
    lib.ConfigSetParameter.restype = c_int
    lib.ConfigGetParameter.argtypes = [c_void_p, c_char_p, c_int, c_void_p, c_int]
    lib.ConfigGetParameter.restype = c_int
    lib.DebugMemGetPointer.argtypes = [c_int]
    lib.DebugMemGetPointer.restype = c_void_p
    try:
        lib.CoreSetInterruptHook.argtypes = [c_void_p, c_void_p]
        lib.CoreSetInterruptHook.restype = c_int
        lib.CoreStateMemSize.argtypes = []
        lib.CoreStateMemSize.restype = c_size_t
    except AttributeError as e:  # stock core without the pym64 patch
        raise RuntimeError(
            f"{path} is not a pym64-patched Mupen64Plus core (missing {e}). "
            "Build it with pym64/scripts/build_mupen64plus.sh."
        ) from None
    return lib


def load_plugin(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
    lib.PluginStartup.argtypes = [c_void_p, c_void_p, DebugCallback]
    lib.PluginStartup.restype = c_int
    lib.PluginShutdown.argtypes = []
    lib.PluginShutdown.restype = c_int
    return lib


def bind_hook(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Declare the pym64_* functions of the input plugin."""
    sig = {
        "pym64_set_core_functions": ([c_void_p, c_void_p], None),
        "pym64_set_readscreen": ([c_void_p], None),
        "pym64_reset_session": ([], None),
        "pym64_mark_ended": ([], None),
        "pym64_wait": ([c_long], c_int),
        "pym64_resume": ([c_int, c_uint64, c_uint64], c_int),
        "pym64_run": ([c_int, c_uint64, c_uint64, c_long], c_int),
        "pym64_release": ([], None),
        "pym64_save_state": ([c_void_p, c_size_t, POINTER(c_size_t)], c_int),
        "pym64_load_state": ([c_void_p, c_size_t], c_int),
        "pym64_read_screen": ([c_void_p, c_int, POINTER(c_int), POINTER(c_int)], c_int),
        "pym64_call_on_emu_thread": ([c_void_p, c_void_p], c_int),
        "pym64_is_stopped": ([], c_int),
        "pym64_is_ended": ([], c_int),
        "pym64_hit_limit": ([], c_int),
        "pym64_stop_event": ([], c_uint),
        "pym64_get_counters": ([POINTER(Counters)], None),
        "pym64_set_counters": ([POINTER(Counters)], None),
        "pym64_set_input": ([c_int, c_uint32], None),
        "pym64_get_input": ([c_int], c_uint32),
        "pym64_get_last_polled": ([c_int], c_uint32),
        "pym64_set_queue": ([c_void_p, c_size_t], None),
        "pym64_queue_remaining": ([], c_size_t),
        "pym64_set_poll_callback": ([c_void_p], None),
        "pym64_set_present": ([c_int, c_int, c_int], None),
        "pym64_set_recording": ([c_int], None),
        "pym64_clear_recording": ([], None),
        "pym64_recording_length": ([], c_size_t),
        "pym64_recording_data": ([], POINTER(c_uint32)),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
    return lib


def set_config(lib: ctypes.CDLL, section: str, name: str, value) -> None:
    """Set a Mupen64Plus configuration parameter, inferring its type."""
    handle = c_void_p()
    check(f"ConfigOpenSection({section})", lib.ConfigOpenSection(section.encode(), byref(handle)))
    v: ctypes._SimpleCData | ctypes.Array   # c_int, c_float or a char buffer
    if isinstance(value, bool):
        v = c_int(int(value))
        t = M64TYPE_BOOL
    elif isinstance(value, int):
        v = c_int(value)
        t = M64TYPE_INT
    elif isinstance(value, float):
        v = c_float(value)
        t = M64TYPE_FLOAT
    elif isinstance(value, (str, os.PathLike)):
        v = ctypes.create_string_buffer(os.fsencode(value))
        t = M64TYPE_STRING
    else:
        raise TypeError(f"unsupported config value type for {section}/{name}: {type(value)!r}")
    check(f"ConfigSetParameter({section}/{name})",
          lib.ConfigSetParameter(handle, name.encode(), t, ctypes.cast(byref(v), c_void_p)))
