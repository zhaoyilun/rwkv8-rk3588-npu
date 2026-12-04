#!/usr/bin/env bash
# Build script for rwkv8-rk3588-npu.
#
#   ./build.sh host          -> build/rwkv8_host           (CPU sim backend, no RKNN SDK)
#   ./build.sh linux-rk3588  -> build/rwkv8_rk3588         (native Linux ARM64 RK3588 + RKNN)
#   ./build.sh ohos-cross    -> build/aarch64/rwkv8_rk3588 (OpenHarmony musl cross-compile)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

HOST_CXX="${CXX:-g++}"

COMMON_FLAGS=(
  -std=c++17
  -O2
  -ffp-contract=off
  -fno-fast-math
  -fno-unsafe-math-optimizations
  -Wall
  -Wextra
  -Wpedantic
  -pthread
  -I src
)

ENGINE_FLAGS=("${COMMON_FLAGS[@]}" -O3)

build_host() {
  mkdir -p build
  echo "[build] host (sim backend): $HOST_CXX -> build/rwkv8_host"
  "$HOST_CXX" "${ENGINE_FLAGS[@]}" -c -o build/m3_engine_host.o src/m3_engine.cpp
  "$HOST_CXX" "${COMMON_FLAGS[@]}" -o build/rwkv8_host \
    src/common.cpp src/sim_backend.cpp src/trace.cpp src/main.cpp \
    build/m3_engine_host.o src/r8rk.cpp src/engine.cpp
}

build_linux_rk3588() {
  mkdir -p build
  RKNN_INC="${RKNN_INC:-/usr/include}"
  RKNN_LIB="${RKNN_LIB:-/usr/lib}"
  if [[ ! -f "$RKNN_INC/rknn_matmul_api.h" ]]; then
    echo "[build] error: rknn_matmul_api.h not found under RKNN_INC=$RKNN_INC" >&2
    echo "        Set RKNN_INC=/path/to/rknpu2/include RKNN_LIB=/path/to/rknpu2/lib" >&2
    exit 1
  fi
  echo "[build] linux-rk3588: $HOST_CXX -> build/rwkv8_rk3588"
  "$HOST_CXX" "${ENGINE_FLAGS[@]}" -march=armv8.2-a -c \
    -o build/m3_engine_rk3588.o src/m3_engine.cpp
  "$HOST_CXX" "${COMMON_FLAGS[@]}" -march=armv8.2-a -DHAVE_RKNN -I "$RKNN_INC" \
    -o build/rwkv8_rk3588 \
    src/common.cpp src/sim_backend.cpp src/rknn_backend.cpp src/trace.cpp \
    src/main.cpp src/r8rk.cpp src/engine.cpp build/m3_engine_rk3588.o \
    -L "$RKNN_LIB" -lrknnrt -lpthread
}

build_ohos_cross() {
  if [[ -z "${CROSS_CXX:-}" || -z "${RKNN_SDK_DIR:-}" ]]; then
    echo "[build] error: ohos-cross requires CROSS_CXX and RKNN_SDK_DIR" >&2
    echo "        Usage: CROSS_CXX=/path/to/aarch64-linux-musl-g++ RKNN_SDK_DIR=/path/to/rknn_third_party ./build.sh ohos-cross" >&2
    exit 2
  fi
  if [[ ! -x "$CROSS_CXX" ]]; then
    echo "[build] error: CROSS_CXX is not executable: $CROSS_CXX" >&2
    exit 1
  fi
  if [[ ! -f "$RKNN_SDK_DIR/rknn_matmul_api.h" ]]; then
    echo "[build] error: rknn_matmul_api.h not found under RKNN_SDK_DIR=$RKNN_SDK_DIR" >&2
    exit 1
  fi
  mkdir -p build/aarch64
  echo "[build] ohos-cross: $CROSS_CXX -> build/aarch64/rwkv8_rk3588"
  "$CROSS_CXX" "${ENGINE_FLAGS[@]}" -march=armv8.2-a -c \
    -o build/aarch64/m3_engine.o src/m3_engine.cpp
  "$CROSS_CXX" "${COMMON_FLAGS[@]}" -march=armv8.2-a -DHAVE_RKNN -I "$RKNN_SDK_DIR" \
    -o build/aarch64/rwkv8_rk3588 \
    src/common.cpp src/sim_backend.cpp src/rknn_backend.cpp src/trace.cpp \
    src/main.cpp src/r8rk.cpp src/engine.cpp build/aarch64/m3_engine.o \
    -L "$RKNN_SDK_DIR" -Wl,-rpath,/vendor/lib64 \
    -Wl,--exclude-libs,ALL \
    -static-libstdc++ -static-libgcc \
    -l:librknnrt.so -l:libc++_shared.so
}

MODE="${1:-host}"
case "$MODE" in
  host) build_host ;;
  linux-rk3588) build_linux_rk3588 ;;
  ohos-cross) build_ohos_cross ;;
  *)
    echo "usage: $0 [host|linux-rk3588|ohos-cross]" >&2
    exit 2
    ;;
esac

echo "[build] done"
