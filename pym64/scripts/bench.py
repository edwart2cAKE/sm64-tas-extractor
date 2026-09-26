"""Benchmark pym64 on SM64 gameplay.

usage: SM64_ROM=/path/sm64.z64 python scripts/bench.py [--emumode dynarec] [--video rice|glide64mk2|none]
       [--resolution 320x240]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from conftest import mash_to_gameplay  # noqa: E402

from pym64 import Emulator, Input  # noqa: E402


def timeit(fn, n):
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emumode", default="dynarec")
    ap.add_argument("--video", default="rice")
    ap.add_argument("--resolution", default="640x480")
    a = ap.parse_args()
    w, h = map(int, a.resolution.split("x"))
    video = None if a.video == "none" else a.video
    t0 = time.perf_counter()
    emu = Emulator(os.environ["SM64_ROM"], emumode=a.emumode, video=video, resolution=(w, h))
    print(f"startup: {time.perf_counter() - t0:.2f} s")
    t0 = time.perf_counter()
    st = mash_to_gameplay(emu)
    print(f"boot->gameplay ({emu.vi_count} VIs): {time.perf_counter() - t0:.2f} s")
    rng = np.random.default_rng(0)
    inputs = [Input(int(rng.integers(0, 1 << 14)) & 0x3FEF, int(rng.integers(-128, 128)),
                    int(rng.integers(-128, 128))) for _ in range(600)]
    emu.load_state(st)
    t = time.perf_counter()
    vi0 = emu.vi_count
    for i in inputs:
        emu.step(i)
    dt = time.perf_counter() - t
    vis = emu.vi_count - vi0
    print(f"gameplay: {len(inputs) / dt:.0f} polls/s, {vis / dt:.0f} VI/s ({dt / len(inputs) * 1e3:.2f} ms/poll)")
    s = emu.save_state()
    print(f"state size: {s.nbytes / 1e6:.1f} MB")
    print(f"save_state (new buffer): {timeit(lambda: emu.save_state(), 50):.2f} ms")
    print(f"save_state(into=...):    {timeit(lambda: emu.save_state(into=s), 50):.2f} ms")
    print(f"load_state:              {timeit(lambda: emu.load_state(s), 50):.2f} ms")
    print(f"to_bytes(compress=1):    {timeit(lambda: s.to_bytes(compress=1), 5):.1f} ms "
          f"({len(s.to_bytes(compress=1)) / 1e6:.2f} MB)")

    def cycle():
        emu.load_state(s)
        emu.step(Input(x=0, y=127))
    print(f"load + 1 poll:           {timeit(cycle, 100):.2f} ms")
    if video:
        emu.advance_poll()
        print(f"get_frame {emu.screen_size()}:  {timeit(lambda: emu.get_frame(), 50):.2f} ms")
    print(f"rdram.hash (8 MB):       {timeit(lambda: emu.rdram.hash(), 50):.2f} ms")
    print(f"rdram.read 4 KB:         {timeit(lambda: emu.rdram.read(0x8033B170, 4096), 1000) * 1e3:.1f} us")
    emu.close()


if __name__ == "__main__":
    main()
