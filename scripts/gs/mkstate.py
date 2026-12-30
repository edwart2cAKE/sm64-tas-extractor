"""mkstate.py INPUTS.npy K OUT: state after the first K inputs from ctrl.state (+ prefix for the movie)."""
import sys, numpy as np
from pathlib import Path
from pym64 import Emulator, SaveState
ins = np.load(sys.argv[1])[:int(sys.argv[2])]
emu = Emulator("/home/sriha/repack-stable-windows-x64/roms/Super Mario 64 (Japan).z64")
emu.load_state(SaveState.from_bytes(Path("runs/gs/ctrl.state").read_bytes()))
for v in ins:
    emu.set_input(int(v)); emu.advance_poll()
Path(sys.argv[3]).write_bytes(emu.save_state().to_bytes())
np.save(sys.argv[3].replace(".state", ".prefix.npy"), np.concatenate([np.load("runs/gs/ctrl.prefix.npy"), ins]).astype(np.uint32))
print("vi", emu.vi_count, "polls", len(ins))
