"""The :class:`Emulator`: a synchronous, step-driven Mupen64Plus frontend."""
from __future__ import annotations

import ctypes
import logging
import os
import shutil
import struct
import tempfile
import threading
import zlib
from ctypes import byref, c_int, c_size_t, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from . import _lib
from ._lib import Counters, check
from .inputs import Input, InputLike, to_value
from .m64 import Movie, make_movie
from .memory import RDRAM
from .paths import Paths, find_paths
from .rom import RomInfo

log = logging.getLogger("pym64")

_active_lock = threading.Lock()
_active: Optional["Emulator"] = None

EMUMODES = {"pure": 0, "interpreter": 0, "cached": 1, "cached_interpreter": 1, "dynarec": 2}


class EmulatorError(RuntimeError):
    pass


class StaleFrameError(EmulatorError):
    """The framebuffer does not reflect the current state (no frame rendered since the last load)."""


@dataclass(frozen=True)
class StepInfo:
    """Result of an ``advance_*`` call. Counters are absolute (since power-on);
    ``vis``/``polls``/``frames``/``lag_vis`` are deltas for this step."""

    vi_count: int
    poll_count: int
    frame_count: int
    vis: int
    polls: int
    frames: int
    lag_vis: int
    hit_limit: bool = False

    @property
    def polled(self) -> bool:
        return self.polls > 0

    @property
    def lag(self) -> bool:
        """True if no input poll happened during this step."""
        return self.polls == 0


_STATE_MAGIC = b"PYM64ST1"


class SaveState:
    """An in-memory savestate plus the frontend counters at that point.

    ``data`` is a numpy ``uint8`` array holding the core's (uncompressed)
    m64p-format state followed by the cartridge save memory. Use
    :meth:`to_bytes` / :meth:`from_bytes` to move it between processes or to
    disk (optionally zlib-compressed).
    """

    __slots__ = ("data", "counters", "rom_md5")

    def __init__(self, data: np.ndarray, counters: tuple, rom_md5: str = ""):
        self.data = data
        self.counters = tuple(counters)
        self.rom_md5 = rom_md5

    @property
    def vi_count(self) -> int:
        return self.counters[0]

    @property
    def poll_count(self) -> int:
        return self.counters[1]

    @property
    def frame_count(self) -> int:
        return self.counters[2]

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)

    def copy(self) -> "SaveState":
        return SaveState(self.data.copy(), self.counters, self.rom_md5)

    def to_bytes(self, compress: int = 0) -> bytes:
        """Serialise. ``compress`` is a zlib level (0 = raw, 1 = fast, ~13x smaller)."""
        payload = self.data.tobytes()
        flags = 0
        if compress:
            payload = zlib.compress(payload, compress)
            flags = 1
        md5 = self.rom_md5.encode().ljust(32, b"\x00")[:32]
        hdr = _STATE_MAGIC + struct.pack("<I6Q", flags, *self.counters) + md5
        return hdr + payload

    @classmethod
    def from_bytes(cls, b: bytes) -> "SaveState":
        if b[:8] != _STATE_MAGIC:
            raise ValueError("not a pym64 savestate")
        flags, *cnt = struct.unpack_from("<I6Q", b, 8)
        off = 8 + 4 + 48
        md5 = b[off:off + 32].rstrip(b"\x00").decode()
        payload = b[off + 32:]
        if flags & 1:
            payload = zlib.decompress(payload)
        return cls(np.frombuffer(payload, dtype=np.uint8).copy(), tuple(cnt), md5)

    def __repr__(self) -> str:
        return (f"SaveState(vi={self.vi_count}, polls={self.poll_count}, "
                f"frames={self.frame_count}, {self.nbytes / 1e6:.1f} MB)")


class Emulator:
    """One Mupen64Plus instance (the core is a per-process singleton).

    The emulation thread only runs inside ``advance_*`` calls; between calls
    it is parked at a *safe point* at the end of an interrupt (normally a VI),
    where state saves/loads are exact and synchronous.

    Parameters
    ----------
    rom:
        Path to a ROM (.z64/.v64/.n64). If omitted, call :meth:`load_rom`.
    video:
        Video plugin short name or path (``"rice"``, ``"glide64mk2"``) or
        ``None`` for the core's dummy video (no rendering, no frames).
    rsp:
        RSP plugin (default ``"rsp-hle"``).
    emumode:
        ``"dynarec"`` (fastest), ``"cached"`` or ``"pure"`` interpreter.
    resolution:
        Output resolution of the video plugin (window/offscreen size).
    headless:
        Use SDL's offscreen video driver (no window). Must be decided before
        the first core start in the process.
    config:
        Extra Mupen64Plus config: ``{"Section": {"Param": value}}``, applied
        after pym64's defaults.
    """

    def __init__(
        self,
        rom: "str | os.PathLike | None" = None,
        *,
        video: Optional[str] = "rice",
        rsp: str = "rsp-hle",
        audio: Optional[str] = None,
        emumode: str = "dynarec",
        resolution: tuple[int, int] = (640, 480),
        headless: bool = True,
        config: Optional[dict] = None,
        paths: Optional[Paths] = None,
        log_level: int = logging.WARNING,
        count_per_op: int = 0,
        workdir: "str | os.PathLike | None" = None,
        timeout: float = 120.0,
    ):
        global _active
        with _active_lock:
            if _active is not None:
                raise EmulatorError(
                    "only one Emulator per process (the Mupen64Plus core is a global singleton); "
                    "use pym64.pool for parallelism"
                )
            _active = self
        self._closed = False
        self._started = False
        self._thread: Optional[threading.Thread] = None
        self._plugins: list[tuple[int, ctypes.CDLL, str]] = []
        self._rom_loaded = False
        self._keep: list = []  # ctypes objects that must outlive the core
        self._queue_buf: Optional[np.ndarray] = None
        self._poll_cb: Optional[Callable] = None
        self._screen_buf: Optional[np.ndarray] = None
        self._screen_size: Optional[tuple[int, int]] = None
        self._power_on: Optional[SaveState] = None
        self._state_size = 0
        self.timeout_ms = int(timeout * 1000)
        self.rom_info: Optional[RomInfo] = None
        self.rdram: Optional[RDRAM] = None
        self.log_level = log_level
        try:
            self._init(video, rsp, audio, emumode, resolution, headless, config, paths,
                       count_per_op, workdir)
            if rom is not None:
                self.load_rom(rom)
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ setup
    def _init(self, video, rsp, audio, emumode, resolution, headless, config, paths,
              count_per_op, workdir):
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "offscreen"
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        self.paths = paths or find_paths()
        self._own_workdir = workdir is None
        self.workdir = Path(tempfile.mkdtemp(prefix="pym64-")) if workdir is None else Path(workdir)
        for sub in ("config", "save", "states", "screenshots"):
            (self.workdir / sub).mkdir(parents=True, exist_ok=True)

        self.core = _lib.load_core(str(self.paths.core))
        self._debug_cb = _lib.DebugCallback(self._on_debug)
        self._state_cb = _lib.StateCallback(lambda ctx, p, v: None)
        check("CoreStartup", self.core.CoreStartup(
            _lib.FRONTEND_API_VERSION, str(self.workdir / "config").encode(),
            str(self.paths.data_dir).encode(), None, self._debug_cb, None, self._state_cb))
        self._core_started = True

        if emumode not in EMUMODES:
            raise ValueError(f"emumode must be one of {sorted(EMUMODES)}")
        core_cfg = {
            "R4300Emulator": EMUMODES[emumode],
            "RandomizeInterrupt": False,     # determinism
            "CountPerOp": int(count_per_op),  # 0 = ROM database default
            "DisableExtraMem": False,
            "EnableDebugger": False,
            "AutoStateSlotIncrement": False,
            "OnScreenDisplay": False,
            "SaveStatePath": str(self.workdir / "states") + "/",
            "SaveSRAMPath": str(self.workdir / "save") + "/",
            "ScreenshotPath": str(self.workdir / "screenshots") + "/",
            "SharedDataPath": str(self.paths.data_dir),
        }
        for k, v in core_cfg.items():
            _lib.set_config(self.core, "Core", k, v)

        # plugins: video, audio, input, rsp (attach order required by the core)
        self._input_path = self.paths.plugin("mupen64plus-input-pym64.so")
        specs = [
            (_lib.M64PLUGIN_GFX, video),
            (_lib.M64PLUGIN_AUDIO, audio),
            (_lib.M64PLUGIN_INPUT, str(self._input_path)),
            (_lib.M64PLUGIN_RSP, rsp),
        ]
        core_handle = c_void_p(self.core._handle)
        for ptype, name in specs:
            if name is None:
                continue
            path = str(self.paths.plugin(name))
            lib = _lib.load_plugin(path)
            check(f"PluginStartup({path})", lib.PluginStartup(core_handle, None, self._debug_cb))
            self._plugins.append((ptype, lib, path))
            if ptype == _lib.M64PLUGIN_INPUT:
                self.hook = _lib.bind_hook(lib)
            if ptype == _lib.M64PLUGIN_GFX:
                self._video_lib = lib
        self.video_plugin = video

        w, h = resolution
        plugin_cfg = {
            "Video-General": {"Fullscreen": False, "ScreenWidth": int(w), "ScreenHeight": int(h),
                              "VerticalSync": False},
        }
        for section, params in plugin_cfg.items():
            for k, v in params.items():
                _lib.set_config(self.core, section, k, v)
        for section, params in (config or {}).items():
            for k, v in params.items():
                _lib.set_config(self.core, section, k, v)

    def _on_debug(self, ctx, level, msg):
        try:
            text = msg.decode("utf-8", "replace") if msg else ""
            pylevel = {1: logging.ERROR, 2: logging.WARNING, 3: logging.INFO,
                       4: logging.INFO, 5: logging.DEBUG}.get(level, logging.DEBUG)
            if pylevel >= self.log_level:
                log.log(pylevel, "m64p: %s", text)
        except Exception:  # never propagate into C
            pass

    # ------------------------------------------------------------------ ROM / run
    def load_rom(self, rom: "str | os.PathLike") -> RomInfo:
        """Open a ROM and power on. The emulator is left parked at the first
        safe interrupt (``vi_count == 0``); that point is kept as the power-on
        state used by :meth:`reset`."""
        if self._rom_loaded:
            raise EmulatorError("a ROM is already loaded; create a new Emulator (in a new process) instead")
        data = Path(rom).read_bytes()
        self.rom_info = RomInfo.from_bytes(data, str(rom))
        buf = ctypes.create_string_buffer(data, len(data))
        check("ROM_OPEN", self.core.CoreDoCommand(_lib.M64CMD_ROM_OPEN, len(data), buf))
        self._rom_loaded = True
        for ptype, lib, path in self._plugins:
            check(f"CoreAttachPlugin({path})", self.core.CoreAttachPlugin(ptype, c_void_p(lib._handle)))

        h = self.hook
        h.pym64_reset_session()
        h.pym64_set_core_functions(
            ctypes.cast(self.core.CoreStateSaveMem, c_void_p),
            ctypes.cast(self.core.CoreStateLoadMem, c_void_p))
        if hasattr(self, "_video_lib"):
            try:
                h.pym64_set_readscreen(ctypes.cast(self._video_lib.ReadScreen2, c_void_p))
            except AttributeError:
                pass
        check("SET_FRAME_CALLBACK", self.core.CoreDoCommand(
            _lib.M64CMD_SET_FRAME_CALLBACK, 0, ctypes.cast(h.pym64_frame_callback, c_void_p)))
        check("CoreSetInterruptHook", self.core.CoreSetInterruptHook(
            ctypes.cast(h.pym64_interrupt_hook, c_void_p), None))

        self._thread = threading.Thread(target=self._execute, name="m64p-emu", daemon=True)
        self._thread.start()
        r = h.pym64_wait(self.timeout_ms)
        if r != _lib.WAIT_STOPPED:
            raise EmulatorError("emulation did not start (see log output)")
        self._started = True
        # no frame limiter
        v = c_int(0)
        self.core.CoreDoCommand(_lib.M64CMD_CORE_STATE_SET, _lib.M64CORE_SPEED_LIMITER, byref(v))

        ptr = self.core.DebugMemGetPointer(_lib.M64P_DBG_PTR_RDRAM)
        if not ptr:
            raise EmulatorError("DebugMemGetPointer(RDRAM) returned NULL")
        self.rdram = RDRAM(ptr, 0x800000)
        from .rom import SM64_MD5
        self.rdram.sm64_version = SM64_MD5.get(self.rom_info.md5, "US")
        self._state_size = int(self.core.CoreStateMemSize())
        self._power_on = self.save_state()
        return self.rom_info

    def _execute(self):
        try:
            rc = self.core.CoreDoCommand(_lib.M64CMD_EXECUTE, 0, None)
            if rc != 0:
                log.error("M64CMD_EXECUTE returned %d", rc)
        finally:
            self.hook.pym64_mark_ended()

    def _require_running(self):
        if not self._started or self._closed:
            raise EmulatorError("emulator is not running (load a ROM first)")
        if self.hook.pym64_is_ended():
            raise EmulatorError("emulation thread has ended")

    # ------------------------------------------------------------------ counters
    def counters(self) -> Counters:
        c = Counters()
        self.hook.pym64_get_counters(byref(c))
        return c

    @property
    def vi_count(self) -> int:
        return int(self.counters().vi)

    @property
    def poll_count(self) -> int:
        return int(self.counters().polls)

    @property
    def frame_count(self) -> int:
        """Rendered frames (gfx tasks) since power-on."""
        return int(self.counters().frames)

    @property
    def frames_since_load(self) -> int:
        return int(self.counters().frames_since_load)

    # ------------------------------------------------------------------ input
    def set_input(self, inp: InputLike, port: int = 0) -> None:
        """Set the value returned to the game on its next poll(s) of ``port``
        (held until changed). Accepts :class:`Input`, raw uint32, 4 bytes in
        .m64 layout, ``(buttons, x, y)``, a dict or a button string."""
        self.hook.pym64_set_input(port, to_value(inp))

    def get_input(self, port: int = 0) -> Input:
        return Input.from_value(self.hook.pym64_get_input(port))

    def last_polled(self, port: int = 0) -> Input:
        return Input.from_value(self.hook.pym64_get_last_polled(port))

    def queue_inputs(self, inputs: "Iterable[InputLike] | np.ndarray", port: int = 0) -> int:
        """Queue one sample per future poll (consumed one per poll, the last one
        is then held). ``inputs`` may also be an ``(n, 4)`` uint32 array with
        one column per port."""
        if isinstance(inputs, np.ndarray) and inputs.ndim == 2 and inputs.shape[1] == 4:
            q = np.ascontiguousarray(inputs, dtype=np.uint32)
        else:
            vals = inputs if isinstance(inputs, np.ndarray) else [to_value(i) for i in inputs]
            q = np.zeros((len(vals), 4), dtype=np.uint32)
            if len(vals):
                cur = [self.hook.pym64_get_input(p) for p in range(4)]
                q[:] = cur
                q[:, port] = np.asarray(vals, dtype=np.uint32).reshape(-1)
        self._queue_buf = q
        self.hook.pym64_set_queue(q.ctypes.data if len(q) else None, len(q))
        return len(q)

    def clear_queue(self) -> None:
        self.hook.pym64_set_queue(None, 0)
        self._queue_buf = None

    @property
    def queue_remaining(self) -> int:
        return int(self.hook.pym64_queue_remaining())

    def set_poll_callback(self, fn: Optional[Callable[[int, int, int], int]]) -> None:
        """Call ``fn(port, poll_index, current_value) -> value`` at every poll
        (on the emulation thread). Slower than set_input/queue; ``None`` removes it."""
        if fn is None:
            self.hook.pym64_set_poll_callback(None)
            self._poll_cb = None
            return
        proto = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32)

        def _cb(port, idx, cur):
            try:
                return to_value(fn(port, idx, cur)) & 0xFFFFFFFF
            except Exception:  # pragma: no cover - must not raise into C
                log.exception("poll callback failed")
                return cur

        self._poll_cb = proto(_cb)
        self.hook.pym64_set_poll_callback(ctypes.cast(self._poll_cb, c_void_p))

    def set_controller(self, port: int, present: bool = True, pak: str = "none") -> None:
        """Configure controller presence/pak. Takes effect for the next ROM start."""
        paks = {"none": 1, "mempak": 2, "rumble": 3, "transfer": 4}
        self.hook.pym64_set_present(port, int(present), paks[pak])

    # ------------------------------------------------------------------ stepping
    def _run(self, mode: int, target: int, max_vi: int) -> StepInfo:
        self._require_running()
        before = self.counters()
        r = self.hook.pym64_run(mode, target, max_vi, self.timeout_ms)
        if r == -2:
            raise EmulatorError("emulator is not parked")
        if r == _lib.WAIT_TIMEOUT:
            raise EmulatorError(f"step timed out after {self.timeout_ms} ms")
        if r == _lib.WAIT_ENDED:
            raise EmulatorError("emulation ended during step")
        after = self.counters()
        return StepInfo(
            vi_count=after.vi, poll_count=after.polls, frame_count=after.frames,
            vis=after.vi - before.vi, polls=after.polls - before.polls,
            frames=after.frames - before.frames, lag_vis=after.lag_vis - before.lag_vis,
            hit_limit=bool(self.hook.pym64_hit_limit()),
        )

    def advance_vi(self, n: int = 1) -> StepInfo:
        """Run exactly ``n`` VIs (stops at the end of the n-th VI interrupt, or
        at the next safe interrupt if that one was unsafe - rare)."""
        if n < 1:
            raise ValueError("n must be >= 1")
        c = self.counters()
        return self._run(_lib.MODE_VI, c.vi + n, 0)

    def advance_poll(self, n: int = 1, max_vis: Optional[int] = None) -> StepInfo:
        """Run until ``n`` more input polls have happened, then stop at the
        next VI. With one poll per game frame (SM64) this is one game frame
        per ``n``; the input set before the call is consumed by the poll(s).
        ``max_vis`` bounds the run (default ``300 * n``); ``hit_limit`` is
        set in the result if it was reached before the polls happened."""
        if n < 1:
            raise ValueError("n must be >= 1")
        c = self.counters()
        max_vis = 300 * n if max_vis is None else max_vis
        return self._run(_lib.MODE_POLL, c.polls + n, c.vi + max_vis)

    def advance_frame(self, n: int = 1, max_vis: Optional[int] = None) -> StepInfo:
        """Run until ``n`` more frames were rendered (gfx tasks), then stop at the next VI."""
        if n < 1:
            raise ValueError("n must be >= 1")
        c = self.counters()
        max_vis = 300 * n if max_vis is None else max_vis
        return self._run(_lib.MODE_FRAME, c.frames + n, c.vi + max_vis)

    def step(self, inp: InputLike = None, port: int = 0, unit: str = "poll") -> StepInfo:
        """``set_input(inp)`` then advance one ``unit`` (``"poll"``, ``"vi"`` or ``"frame"``)."""
        self.set_input(inp, port)
        return {"poll": self.advance_poll, "vi": self.advance_vi, "frame": self.advance_frame}[unit]()

    def run_inputs(self, inputs: Iterable[InputLike], port: int = 0,
                   on_step: Optional[Callable[[int, StepInfo], Optional[bool]]] = None) -> list[StepInfo]:
        """Feed one input per poll, stepping with :meth:`advance_poll`.
        ``on_step(i, info)`` may return ``False`` to stop early."""
        out = []
        for i, inp in enumerate(inputs):
            info = self.step(inp, port)
            out.append(info)
            if on_step is not None and on_step(i, info) is False:
                break
        return out

    def play(self, inputs: "Iterable[InputLike] | np.ndarray | Movie", port: int = 0) -> StepInfo:
        """Fast playback: queue all samples and run until they are consumed
        (stopping at the VI after the last poll). Accepts a :class:`Movie`."""
        if isinstance(inputs, Movie):
            n = self.queue_inputs(inputs.queue_entries())
        else:
            n = self.queue_inputs(inputs, port)
        if n == 0:
            c = self.counters()
            return StepInfo(c.vi, c.polls, c.frames, 0, 0, 0, 0)
        return self.advance_poll(n)

    # ------------------------------------------------------------------ savestates
    def save_state(self, into: Optional[SaveState] = None) -> SaveState:
        """Synchronous in-memory savestate of the current (parked) position.
        Pass ``into`` to reuse an existing buffer (no allocation)."""
        self._require_running()
        size = self._state_size or int(self.core.CoreStateMemSize())
        if into is not None and into.data.nbytes >= size:
            buf = into.data
        else:
            buf = np.empty(size, dtype=np.uint8)
        out = c_size_t(0)
        r = self.hook.pym64_save_state(buf.ctypes.data, buf.nbytes, byref(out))
        if r != 0:
            raise EmulatorError(f"save_state failed ({r})")
        if out.value != buf.nbytes:
            buf = buf[: out.value]
        cnt = self.counters().as_tuple()
        md5 = self.rom_info.md5 if self.rom_info else ""
        if into is not None:
            into.data, into.counters, into.rom_md5 = buf, cnt, md5
            return into
        return SaveState(buf, cnt, md5)

    def load_state(self, state: SaveState) -> None:
        """Synchronously restore a state (counters included). The framebuffer
        is stale until the next rendered frame (see :meth:`get_frame`)."""
        self._require_running()
        if self.rom_info and state.rom_md5 and state.rom_md5 != self.rom_info.md5:
            raise EmulatorError("savestate belongs to a different ROM")
        data = np.ascontiguousarray(state.data)
        r = self.hook.pym64_load_state(data.ctypes.data, data.nbytes)
        if r != 0:
            raise EmulatorError(f"load_state failed ({r})")
        cnt = list(state.counters)
        cnt[4] = 0  # frames_since_load
        c = Counters.from_tuple(cnt)
        self.hook.pym64_set_counters(byref(c))

    def reset(self, hard: bool = True) -> None:
        """Return to power-on (loads the state captured when the ROM started,
        which includes clean cartridge save memory). Input queue is cleared
        and all ports are set to neutral."""
        if not hard:
            raise NotImplementedError("soft reset is not implemented")
        self.load_state(self.power_on_state)
        self.clear_queue()
        for p in range(4):
            self.hook.pym64_set_input(p, 0)

    @property
    def power_on_state(self) -> SaveState:
        if self._power_on is None:
            raise EmulatorError("no power-on state yet (load a ROM first)")
        return self._power_on

    def _ram(self) -> RDRAM:
        self._require_running()
        if self.rdram is None:
            raise EmulatorError("no RDRAM yet (load a ROM first)")
        return self.rdram

    # ------------------------------------------------------------------ memory shortcuts
    def read_rdram(self, addr: int, size: int) -> bytes:
        """``size`` bytes at ``addr`` in N64 (big-endian) byte order. See :class:`~pym64.memory.RDRAM`."""
        return self._ram().read(addr, size)

    def write_rdram(self, addr: int, data: bytes) -> None:
        self._ram().write(addr, data)

    def rdram_view(self) -> memoryview:
        """Zero-copy view of raw RDRAM (host-endian 32-bit words), e.g. for hashing."""
        return self._ram().view()

    # ------------------------------------------------------------------ video
    def screen_size(self) -> tuple[int, int]:
        self._require_running()
        w, h = c_int(0), c_int(0)
        r = self.hook.pym64_read_screen(None, 0, byref(w), byref(h))
        if r != 0:
            raise EmulatorError("video plugin has no ReadScreen2 (dummy video?)")
        return int(w.value), int(h.value)

    def get_frame(self, front: bool = False, allow_stale: bool = False,
                  out: Optional[np.ndarray] = None) -> np.ndarray:
        """Read the video plugin's output as an ``(H, W, 3)`` uint8 RGB array
        (top row first). Raises :class:`StaleFrameError` if no frame has been
        rendered since the last :meth:`load_state` (unless ``allow_stale``).

        ``front=False`` reads the buffer the plugin last rendered into, which
        is what an offscreen (single-buffered) context holds; see README."""
        self._require_running()
        if not allow_stale and self.frames_since_load == 0:
            raise StaleFrameError("no frame rendered since the last load_state; advance first")
        w, h = self.screen_size()
        n = w * h * 3
        if self._screen_buf is None or self._screen_buf.size < n:
            self._screen_buf = np.empty(n, dtype=np.uint8)
        buf = self._screen_buf
        r = self.hook.pym64_read_screen(buf.ctypes.data, int(front), None, None)
        if r != 0:
            raise EmulatorError("ReadScreen2 failed")
        img = buf[:n].reshape(h, w, 3)[::-1]
        if out is not None:
            np.copyto(out, img)
            return out
        return img.copy()

    def call_on_emu_thread(self, fn: Callable[[], None]) -> None:
        """Run ``fn()`` on the emulation thread (where the GL context is current)."""
        self._require_running()
        err: list = []
        proto = ctypes.CFUNCTYPE(None, c_void_p)

        def _cb(_):
            try:
                fn()
            except BaseException as e:  # pragma: no cover
                err.append(e)

        cb = proto(_cb)
        self.hook.pym64_call_on_emu_thread(ctypes.cast(cb, c_void_p), None)
        if err:
            raise err[0]

    # ------------------------------------------------------------------ recording / movies
    def start_recording(self) -> None:
        """Record every polled sample (all 4 ports) from now on."""
        self.hook.pym64_clear_recording()
        self.hook.pym64_set_recording(1)

    def stop_recording(self) -> np.ndarray:
        """Stop recording; returns an ``(n, 4)`` uint32 array (one row per poll)."""
        self.hook.pym64_set_recording(0)
        return self.recorded()

    def recorded(self) -> np.ndarray:
        n = int(self.hook.pym64_recording_length())
        if n == 0:
            return np.zeros((0, 4), dtype=np.uint32)
        ptr = self.hook.pym64_recording_data()
        return np.ctypeslib.as_array(ptr, shape=(n * 4,)).reshape(n, 4).copy()

    def make_movie(self, inputs, **kw) -> Movie:
        """Build an .m64 :class:`Movie` for this ROM (plugin names filled in)."""
        names = (Path(self._plugin_path(_lib.M64PLUGIN_GFX)).stem,
                 Path(self._plugin_path(_lib.M64PLUGIN_AUDIO)).stem,
                 "pym64 programmatic input",
                 Path(self._plugin_path(_lib.M64PLUGIN_RSP)).stem)
        kw.setdefault("plugins", names)
        return make_movie(inputs, self.rom_info, **kw)

    def _plugin_path(self, ptype: int) -> str:
        for t, _, p in self._plugins:
            if t == ptype:
                return p
        return ""

    # ------------------------------------------------------------------ teardown
    def close(self) -> None:
        global _active
        if self._closed:
            return
        self._closed = True
        try:
            if self._thread is not None and self._thread.is_alive():
                self.core.CoreDoCommand(_lib.M64CMD_STOP, 0, None)
                self.hook.pym64_release()
                self._thread.join(timeout=30)
            if getattr(self, "core", None) is not None:
                for ptype, _, _ in self._plugins:
                    if self._rom_loaded:
                        self.core.CoreDetachPlugin(ptype)
                if self._rom_loaded:
                    self.core.CoreDoCommand(_lib.M64CMD_ROM_CLOSE, 0, None)
                for _, lib, _ in self._plugins:
                    lib.PluginShutdown()
                if getattr(self, "_core_started", False):
                    self.core.CoreShutdown()
        finally:
            if getattr(self, "_own_workdir", False) and getattr(self, "workdir", None):
                shutil.rmtree(self.workdir, ignore_errors=True)
            with _active_lock:
                if _active is self:
                    _active = None

    def __enter__(self) -> "Emulator":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):  # best effort
        try:
            self.close()
        except Exception:
            pass
