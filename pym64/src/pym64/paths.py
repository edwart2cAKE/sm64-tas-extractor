"""Locate the (patched) Mupen64Plus core, plugins and data files."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_PKG = Path(__file__).resolve().parent


def _candidate_roots() -> list[Path]:
    roots = []
    env = os.environ.get("PYM64_M64P_DIR")
    if env:
        roots.append(Path(env))
    # source checkout: <repo>/pym64/src/pym64 -> <repo>/pym64/third_party/m64p
    roots.append(_PKG.parent.parent / "third_party" / "m64p")
    roots.append(Path.home() / ".local" / "share" / "pym64" / "m64p")
    return roots


@dataclass(frozen=True)
class Paths:
    core: Path
    plugin_dir: Path
    data_dir: Path

    def plugin(self, name: str) -> Path:
        """Resolve a plugin by short name (``"rice"``), file name, or path."""
        p = Path(name)
        if p.is_absolute() or "/" in name:
            return p
        cands = [name, f"mupen64plus-{name}.so", f"mupen64plus-video-{name}.so",
                 f"mupen64plus-rsp-{name}.so", f"mupen64plus-audio-{name}.so",
                 f"mupen64plus-input-{name}.so"]
        for c in cands:
            q = self.plugin_dir / c
            if q.exists():
                return q
        raise FileNotFoundError(f"plugin {name!r} not found in {self.plugin_dir}")


def find_paths(core: Optional[str] = None, plugin_dir: Optional[str] = None,
               data_dir: Optional[str] = None) -> Paths:
    core = core or os.environ.get("PYM64_CORE")
    plugin_dir = plugin_dir or os.environ.get("PYM64_PLUGIN_DIR")
    data_dir = data_dir or os.environ.get("PYM64_DATA_DIR")
    if core is None:
        for r in _candidate_roots():
            if (r / "libmupen64plus.so.2").exists():
                core = str(r / "libmupen64plus.so.2")
                plugin_dir = plugin_dir or str(r / "plugins")
                data_dir = data_dir or str(r / "data")
                break
    if core is None:
        raise FileNotFoundError(
            "patched Mupen64Plus core not found. Run pym64/scripts/build_mupen64plus.sh "
            "or set PYM64_M64P_DIR / PYM64_CORE."
        )
    corep = Path(core)
    plugin_dir = plugin_dir or str(corep.parent / "plugins")
    data_dir = data_dir or str(corep.parent / "data")
    return Paths(corep, Path(plugin_dir), Path(data_dir))
