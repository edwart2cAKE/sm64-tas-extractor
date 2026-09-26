#!/usr/bin/env bash
# Build a patched Mupen64Plus core + plugins + the pym64 input plugin into
# <pym64>/third_party/m64p. No root required.
#
# Needs: git, make, a C/C++ compiler, pkg-config, SDL2 (or sdl2-compat), zlib,
# libpng, minizip, freetype2, libGL/GLU (all present on a typical desktop
# Arch/CachyOS install). NASM is needed for the x86_64 dynarec; if it is not on
# PATH it is built locally from source.
#
# Usage: scripts/build_mupen64plus.sh [--jobs N] [--no-glide]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$HERE/third_party"
SRC="$TP/src"
OUT="$TP/m64p"
JOBS="$(nproc 2>/dev/null || echo 4)"
WITH_GLIDE=1

while [ $# -gt 0 ]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2;;
    --no-glide) WITH_GLIDE=0; shift;;
    *) echo "unknown option $1"; exit 2;;
  esac
done

# Pinned upstream commits (the core patch is made against CORE_REV).
CORE_REV=b20b27ebf9e5b099a978e86dba609111dc98c837
RSP_REV=8a7a472a7172eb2c8725b305eae26818ed7b51a2
RICE_REV=f0a7b9f391b0e9bc14962b114f7da1ba553060be
GLIDE_REV=b07cb0bc8f29d6ee43efdf0a4d5a1b878ba98393
NASM_VER=2.16.03

mkdir -p "$SRC" "$OUT/plugins" "$OUT/data"

fetch() {  # fetch <name> <rev>
  local name="$1" rev="$2" dir="$SRC/mupen64plus-$1"
  if [ ! -d "$dir/.git" ]; then
    git clone -q "https://github.com/mupen64plus/mupen64plus-$name" "$dir"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD)" != "$rev" ]; then
    git -C "$dir" fetch -q --depth 1 origin "$rev" || git -C "$dir" fetch -q origin
    git -C "$dir" checkout -q "$rev"
  fi
}

# --- nasm (x86_64 dynarec) ---
if ! command -v nasm >/dev/null 2>&1; then
  if [ ! -x "$TP/tools/bin/nasm" ]; then
    echo ">> building nasm $NASM_VER locally"
    (cd "$SRC" && curl -sSL -o nasm.tar.xz "https://www.nasm.us/pub/nasm/releasebuilds/$NASM_VER/nasm-$NASM_VER.tar.xz" \
       && tar xf nasm.tar.xz && cd "nasm-$NASM_VER" && ./configure -q --prefix="$TP/tools" >/dev/null \
       && make -s -j"$JOBS" >/dev/null && make -s install >/dev/null)
  fi
  export PATH="$TP/tools/bin:$PATH"
fi

# --- core (patched) ---
fetch core "$CORE_REV"
if ! git -C "$SRC/mupen64plus-core" diff --quiet; then
  echo ">> core already modified (assuming patch applied)"
else
  echo ">> applying pym64 core patch"
  git -C "$SRC/mupen64plus-core" apply "$HERE/patches/mupen64plus-core-pym64.patch"
fi
echo ">> building core"
make -s -C "$SRC/mupen64plus-core/projects/unix" all -j"$JOBS" OSD=0 NETPLAY=0 VULKAN=0 >/dev/null
API="$SRC/mupen64plus-core/src/api"

echo ">> building rsp-hle"
fetch rsp-hle "$RSP_REV"
make -s -C "$SRC/mupen64plus-rsp-hle/projects/unix" all -j"$JOBS" APIDIR="$API" >/dev/null

echo ">> building video-rice"
fetch video-rice "$RICE_REV"
make -s -C "$SRC/mupen64plus-video-rice/projects/unix" all -j"$JOBS" APIDIR="$API" >/dev/null

if [ "$WITH_GLIDE" = 1 ]; then
  echo ">> building video-glide64mk2"
  fetch video-glide64mk2 "$GLIDE_REV"
  make -s -C "$SRC/mupen64plus-video-glide64mk2/projects/unix" all -j"$JOBS" APIDIR="$API" >/dev/null
fi

echo ">> building pym64 input plugin"
cc -O2 -fPIC -shared -fvisibility=hidden -Wall -o "$OUT/plugins/mupen64plus-input-pym64.so" \
   "$HERE/src/pym64/native/pym64_input.c" -lpthread

echo ">> installing into $OUT"
cp -f "$SRC/mupen64plus-core/projects/unix/libmupen64plus.so.2.0.0" "$OUT/libmupen64plus.so.2"
cp -f "$SRC/mupen64plus-core/data/"* "$OUT/data/" 2>/dev/null || true
cp -f "$SRC/mupen64plus-rsp-hle/projects/unix/mupen64plus-rsp-hle.so" "$OUT/plugins/"
cp -f "$SRC/mupen64plus-video-rice/projects/unix/mupen64plus-video-rice.so" "$OUT/plugins/"
cp -f "$SRC/mupen64plus-video-rice/data/"* "$OUT/data/" 2>/dev/null || true
if [ "$WITH_GLIDE" = 1 ]; then
  cp -f "$SRC/mupen64plus-video-glide64mk2/projects/unix/mupen64plus-video-glide64mk2.so" "$OUT/plugins/"
  cp -f "$SRC/mupen64plus-video-glide64mk2/data/"* "$OUT/data/" 2>/dev/null || true
fi
echo ">> done. Installed files:"
find "$OUT" -maxdepth 2 -type f | sort
