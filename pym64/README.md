# pym64

A Python interface to Mupen64Plus for input search and TAS work. Emulation
advances only when you tell it to. Savestates are exact, synchronous and
held in memory. Input comes straight from Python. It runs headless.

The package name is `pym64`, so it doesn't collide with the existing `m64py`
GUI frontend. PLAN.md calls this package `m64py`; the API follows PLAN.md
section 8.

## Setup

```sh
# 1. build the patched core, plugins and the pym64 input plugin (no root needed)
pym64/scripts/build_mupen64plus.sh            # ~30 s; installs into pym64/third_party/m64p
# 2. install the package (the repo's venv is .venv)
.venv/bin/pip install -e 'pym64[test,fast]'
# 3. run the tests (emulator tests are skipped without a ROM)
SM64_ROM="/path/to/Super Mario 64 (USA).z64" .venv/bin/python -m pytest pym64/tests
```

Build requirements are git, make, gcc/g++, pkg-config, SDL2 (or sdl2-compat),
zlib, libpng, minizip, freetype2, libGL/GLU, and boost for glide64mk2. If
`nasm` is missing, the script builds it locally. To use a core somewhere
else, set `PYM64_M64P_DIR` (a directory that contains `libmupen64plus.so.2`,
`plugins/` and `data/`).

The stock `mupen64plus` package can't be used: pym64 needs the small core
patch in `patches/` (see "How it works" below).

## Quick start

```python
from pym64 import Emulator, Input, read_m64, write_m64
from pym64.sm64 import SM64

emu = Emulator("sm64.z64")            # headless; stopped at power-on (vi_count == 0)
g = SM64(emu)                          # SM64 US RAM helpers

emu.advance_vi(660)                    # run exactly 660 VIs (title screen)
info = emu.step(Input("START"))        # set input, run until the game polls it + next VI
print(info)                            # StepInfo(vi_count, poll_count, frame_count, vis, polls, frames, lag_vis, hit_limit)

s = emu.save_state()                   # ~2 ms, in memory, exact
for cand in [Input(x=0, y=127), Input("A", x=40, y=90)]:
    emu.load_state(s)                  # ~1.4 ms
    emu.set_input(cand)
    emu.advance_poll()                 # one game frame (one .m64 sample)
    print(g.mario().pos, g.camera_yaw, emu.rdram.hash())
    img = emu.get_frame()              # (480, 640, 3) uint8 RGB

# movies
emu.reset()                            # back to the power-on state (clean EEPROM)
emu.play(read_m64("run.m64"))          # queue every sample and run until they are consumed
emu.start_recording(); ...; rec = emu.stop_recording()     # (n, 4) uint32, one row per poll
emu.make_movie(rec[:, 0], vi_count=emu.vi_count, author="me").write("out.m64")
emu.close()
```

### Parallel workers

The core is a process-wide singleton, so pym64 allows **one Emulator per
process**. For parallel work, send whole tasks to worker processes:

```python
from pym64.pool import EmulatorPool

def evaluate(emu, state, candidates):          # must be a module-level function
    out = []
    for c in candidates:
        emu.load_state(state); emu.set_input(c); emu.advance_poll()
        out.append(emu.rdram.hash())
    return out

with EmulatorPool(8, "sm64.z64") as pool:      # 8 processes, started in parallel
    results = pool.map(evaluate, [(state, chunk) for chunk in chunks])
    pool.submit_to(3, fn, ...)                 # pin to a worker (it keeps its own states)
    pool.broadcast(fn, ...)                    # run on every worker
```

A `SaveState` pickles fine (17 MB raw). `SaveState.to_bytes(compress=1)`
brings it down to about 1.8 MB in 15 ms, and `SaveState.from_bytes` reverses it.

## API overview

| | |
|---|---|
| `Emulator(rom, video="rice", rsp="rsp-hle", emumode="dynarec", resolution=(640,480), headless=True, config={...})` | start the core; `config` takes extra m64p parameters as `{"Section": {"Param": value}}` |
| `advance_vi(n)` | run exactly n VIs |
| `advance_poll(n, max_vis=300*n)` | run until n more controller polls have happened, then stop at the next VI. One poll = one `.m64` sample = one SM64 game frame |
| `advance_frame(n)` | run until n more frames have been rendered (gfx tasks), then stop at the next VI |
| `step(inp, unit="poll")`, `run_inputs(seq)`, `play(seq or Movie)` | convenience wrappers |
| `set_input(inp, port=0)`, `queue_inputs(seq)`, `set_poll_callback(fn)`, `last_polled()` | input. `inp` can be an `Input`, a raw uint32, 4 `.m64` bytes, `(buttons, x, y)`, or `"A|B"` |
| `vi_count`, `poll_count`, `frame_count`, `frames_since_load` | exact counters. They are stored in savestates and restored by `load_state` |
| `save_state(into=None)` / `load_state(s)` / `reset()` / `power_on_state` | synchronous, in-memory savestates. They include EEPROM/SRAM/FlashRAM |
| `get_frame(front=False, allow_stale=False)` | `(H, W, 3)` uint8. Raises `StaleFrameError` until a frame has been rendered after a load |
| `rdram` (`RDRAM`): `read/write` (big-endian bytes), `u8..u64/s8..s32/f32/f64/vec3f/vec3s`, `words` (zero-copy host-endian `uint32` numpy view), `hash()` | RAM access; addresses may be `0x80…`, `0xA0…` or physical. `emu.read_rdram/write_rdram/rdram_view` are shortcuts |
| `pym64.m64`: `Movie`, `M64Header`, `read_m64`, `write_m64`, `make_movie` | `.m64` v3 read/write. Unknown or reserved header bytes survive a round trip |
| `pym64.sm64.SM64(emu)` | `mario()`, `pos`, `vel`, `action`, `camera_yaw`, `intended_yaw`, `global_timer`, `num_vblanks`, `rng`, `level`, `controller()`, …; plus `adjust_stick()` |
| `pym64.rom.RomInfo` | name, CRC1/CRC2, country, md5 (of the `.z64` image), and the values to use in `.m64` headers |

## How it works

* **Core patch** (`patches/mupen64plus-core-pym64.patch`, made against a pinned
  upstream commit):
  1. `CoreSetInterruptHook`: a frontend hook called at the end of every r4300
     interrupt, with a flag that says whether it is a safe point. The emulation
     thread parks inside this hook between steps.
  2. `CoreStateSaveMem` / `CoreStateLoadMem` / `CoreStateMemSize`: synchronous
     savestates in the m64p format, without compression, with the cartridge save
     memory added. The stock core only saves through files, compresses with gzip
     on a worker thread, and runs the save or load at an unspecified later
     interrupt.
  3. A load only invalidates recompiled code for the 4 KB RDRAM pages that
     actually changed. With the dynarec, the time for "load + 1 poll" drops from
     20 ms to 2.9 ms.
  4. Bug fix: after a load, the stock core invalidated the code cache *after*
     jumping to the loaded PC, so the first block kept stale code. This hung
     SM64 when a state was loaded right after boot.
* **`mupen64plus-input-pym64.so`** (`src/pym64/native/pym64_input.c`) is a real
  input plugin. It returns values set from Python, from a queue, or from a
  callback. It also keeps the VI, poll, frame and lag counters and holds the
  parking and wake-up logic. Python waits in C with the GIL released. Savestates
  and screen reads run on the emulation thread while it is parked, because the
  GL context lives there.
* **Where a step stops:** a step always ends at the end of an interrupt, and
  normally that interrupt is the VI that ends the step. (If that VI happens in
  an unsafe state, which is rare, the step ends at the next safe interrupt.) For
  `advance_poll`, that is the first VI after the poll. In SM64 the next poll
  comes after that VI, so the input you set between steps is exactly what the
  next poll reads.
* **Headless:** SDL's `offscreen` video driver gives the plugin a GL context
  with no window. The context is single-buffered, so `front=True` and
  `front=False` read the same buffer: the last image the plugin rendered.
* **Determinism settings:** `RandomizeInterrupt=0` (the stock default is 1, which
  is nondeterministic), no speed limiter, no audio plugin, and `CountPerOp` from
  the ROM database. Each instance gets a fresh temporary config and save
  directory, so EEPROM is clean at power-on.

## Measured (Ryzen 7 6800H, RTX 3050 Ti laptop, SM64 US, gameplay at the castle grounds)

| | dynarec | cached interp. | pure interp. |
|---|---|---|---|
| gameplay speed (rice 640×480) | 710 polls/s = 1420 VI/s | 422 polls/s = 845 VI/s | 314 polls/s = 629 VI/s |
| `save_state` / `save_state(into=)` | 2.2 / 1.9 ms | 1.9 / 1.8 ms | 2.0 / 2.1 ms |
| `load_state` | 1.4 ms | 1.0 ms | 1.2 ms |
| load + 1 poll | 2.9 ms | 4.2 ms | 5.0 ms |

Other numbers:

* `get_frame` takes 0.6–0.8 ms at 640×480 (rice) and 1.2 ms with glide64mk2.
* `rdram.hash()` over 8 MB with xxh3 takes 0.27 ms.
* A state is 17.0 MB raw, or 1.8 MB with zlib level 1 (15 ms).
* Startup takes 0.2 s. Getting from power-on to gameplay by mashing Start/A
  (3788 VIs) takes 2.6 s.
* glide64mk2 runs at 491 polls/s. Rendering at 320×240 instead of 640×480
  doesn't speed up emulation.
* Parallel runs (load + 5 polls + frame grab per cycle): 1 worker 102
  cycles/s, 4 workers 267, 8 workers 383, 12 workers 416.

## Caveats

* **Use the same `emumode` everywhere.** Pure and cached interpreter give
  identical results. The dynarec is deterministic with itself, including across
  processes and after any number of loads, but it diverges from the
  interpreters. A state or movie made in one mode won't necessarily sync in
  another.
* `video=None` (the core's dummy video) stalls SM64, because the game waits for
  the RDP. There is no "render off" switch yet.
* The SM64 map covers the US ROM only. The addresses that were checked against
  the running game are listed in `sm64.py`.
* The camera updates *after* Mario within a frame. The camera yaw that turns
  this frame's stick into `intendedYaw` is the value read *before* the step.
* Writing RDRAM that holds code doesn't invalidate the dynarec's compiled code.
