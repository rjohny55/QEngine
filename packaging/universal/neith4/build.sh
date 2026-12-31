#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
out="$root/packaging/universal/neith4"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
cp -r "$root/src" .
ln -s "$root/cmake" cmake
ln -s "$root/server" server
git apply "$out/../glimmer75.patch"
for name in all8 p2p96 cap wide vision75 gemm dstep draft calibrate freq; do git apply "$out/$name.patch";done
cd src/models/glimmer
cp "$out/direct.cu" "$out/freq.inc" .
export LIBRARY_PATH=/usr/local/cuda/lib64/stubs ARCHS=75 OUT="$work/build"
# Add the direct W4A8 object to the existing linker invocations.
nvcc -arch=sm_75 -std=c++20 -O3 -use_fast_math -Xcompiler -fPIC -w -c direct.cu -o "$work/direct.o"
sed -i '/^step \(glimmer_run\|libqglimmer.so\) /s@"$OUT/gl_engine.o"@"$OUT/gl_engine.o" "$work/direct.o"@' build.sh
export work
bash build.sh
cp "$OUT/libqglimmer.so" "${DEST:-$root/libqglimmer-sm75.so}"
