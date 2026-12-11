#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="${EDGE_GEM5_DIR:-$HOME/edge-gem5}"
jobs="${EDGE_GEM5_JOBS:-4}"
gem5="$work/gem5-v25.0.0.0"
ncnn="$work/ncnn-20250503"
mkdir -p "$work"
if [[ ! -d "$gem5/.git" ]]; then
    git clone --depth 1 --branch v25.0.0.0 https://github.com/gem5/gem5.git "$gem5"
fi
if [[ ! -d "$ncnn/.git" ]]; then
    git clone --depth 1 --branch 20250503 https://github.com/Tencent/ncnn.git "$ncnn"
fi
python3 -m venv "$work/venv"
"$work/venv/bin/pip" install pnnx==20261020
(
    cd "$gem5/util/m5"
    scons build/arm64/out/m5 -j "$jobs"
)
cmake -S "$ncnn" -B "$work/ncnn-build" \
    -DCMAKE_TOOLCHAIN_FILE="$ncnn/toolchains/aarch64-linux-gnu.toolchain.cmake" \
    -DCMAKE_INSTALL_PREFIX="$work/ncnn-install" -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_SHARED_LIB=OFF -DNCNN_VULKAN=OFF -DNCNN_OPENMP=OFF \
    -DNCNN_RUNTIME_CPU=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF
cmake --build "$work/ncnn-build" --parallel "$jobs"
cmake --install "$work/ncnn-build"
aarch64-linux-gnu-g++ -O3 -march=armv8-a -static \
    -I"$work/ncnn-install/include/ncnn" -I"$gem5/include" \
    "$repo/tools/gem5/inference.cpp" \
    "$work/ncnn-install/lib/libncnn.a" "$gem5/util/m5/build/arm64/out/libm5.a" \
    -pthread -o "$work/inference-arm64"
(
    cd "$gem5"
    scons build/ARM/gem5.opt -j "$jobs"
)
"$gem5/build/ARM/gem5.opt" --build-info
