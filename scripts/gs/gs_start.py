"""Power-on -> START at the title (VI>=479) -> A at the file select (VI>=515) -> neutral until control."""
import numpy as np
from pym64 import Emulator, Input
from pym64.sm64 import SM64
ROMJ = "/home/sriha/repack-stable-windows-x64/roms/Super Mario 64 (Japan).z64"
emu = Emulator(ROMJ); g = SM64(emu)
emu.set_input(Input()); emu.start_recording()
emu.advance_vi(470)
sp = ap = 0; log = []
for i in range(4000):
    vi = emu.vi_count; btn = ""
    if vi >= 479 and sp < 1: btn, sp = "START", 1
    elif vi >= 515 and ap < 1: btn, ap = "A", 1
    emu.step(Input(btn))
    a = g.action
    if i % 100 == 0 or a in (0x0C400201, 0x04000440): log.append((i, emu.vi_count, hex(a), g.level))
    if emu.vi_count >= 3200: break
pre = emu.stop_recording()[:, 0].astype(np.uint32)
print(log[-8:], "polls", len(pre), "vi", emu.vi_count, "level", hex(g.action), g.mario().pos)
np.save("runs/gs/ctrl.prefix.npy", pre)
open("runs/gs/ctrl.state", "wb").write(emu.save_state().to_bytes())
