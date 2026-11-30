#!/usr/bin/env bash
#
# vrs_cli.sh -- the `vrs` command-line tool (github.com/facebookresearch/vrs) in the VREgo
# container, for cutting Aria recordings by time (scripts/clean_takes.py aria).
#
#   bash docker/run.sh bash docker/vrs_cli.sh          # builds it once (~5 min), then only checks it
#   /root/.cache/egokit_vrs/vrs copy in.vrs --to out.vrs --range <t0> <t1>
#
# Neither the image nor projectaria_tools has a tool that writes VRS, and pyvrs (pip "vrs") reads
# and filters but cannot copy a filtered file. The tool is built from VRS's source at a fixed tag
# into the cache volume (/root/.cache/egokit_vrs), with the shared libraries it needs beside it,
# so that it runs in any later container without installing anything.
set -euo pipefail

VRS_TAG="${VRS_TAG:-v1.2.0}"            # v1.3+ pull Ocean, which needs CMake >= 3.26 (the image has 3.22)
OUT=/root/.cache/egokit_vrs
if [ -x "$OUT/vrs" ] && LD_LIBRARY_PATH="$OUT/lib" "$OUT/vrs" help >/dev/null 2>&1; then
  echo "vrs: $OUT/vrs ($(cat "$OUT/TAG" 2>/dev/null))"
  exit 0
fi

echo "building the vrs tool ($VRS_TAG) ..."
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
  ninja-build libgtest-dev libfmt-dev libturbojpeg0-dev libpng-dev liblz4-dev libzstd-dev libxxhash-dev \
  libboost-system-dev libboost-filesystem-dev libboost-thread-dev libboost-chrono-dev libboost-date-time-dev \
  >/dev/null
SRC=/tmp/vrs-src
rm -rf "$SRC" /tmp/vrs-build
git clone -q --depth 1 --branch "$VRS_TAG" https://github.com/facebookresearch/vrs.git "$SRC"
cmake -S "$SRC" -B /tmp/vrs-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF >/tmp/vrs-cmake.log 2>&1 \
  || { tail -30 /tmp/vrs-cmake.log; exit 1; }
cmake --build /tmp/vrs-build --target vrs -j "$(nproc)" >/tmp/vrs-build.log 2>&1 || { tail -30 /tmp/vrs-build.log; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/lib"
BIN="$(find /tmp/vrs-build -type f -name vrs -perm -u+x | head -1)"
cp "$BIN" "$OUT/vrs"
# the libraries the image lacks: everything ldd resolves, except the C/C++ runtime itself
ldd "$OUT/vrs" | awk '/=> \// {print $3}' | while read -r lib; do
  case "$(basename "$lib")" in
    libc.so*|libm.so*|libpthread.so*|libdl.so*|librt.so*|ld-linux*|libstdc++.so*|libgcc_s.so*) ;;
    *) cp -L "$lib" "$OUT/lib/" ;;
  esac
done
echo "$VRS_TAG" > "$OUT/TAG"
LD_LIBRARY_PATH="$OUT/lib" "$OUT/vrs" help >/dev/null
echo "vrs: built $OUT/vrs ($VRS_TAG), $(ls "$OUT/lib" | wc -l) libraries beside it"
