#!/usr/bin/env bash
# Build the historical OBJ frontend and SLIM local step, replacing only the SPD solver.
# Usage: bash build.sh NEW_BUILD_DIR CHECKOUT_OF_LIBIGL HISTORICAL_VILLA_CHECKOUT
set -euo pipefail
if [ "$#" -ne 3 ]; then echo "usage: $0 NEW_BUILD_DIR LIBIGL VILLA" >&2; exit 2; fi
out=$(realpath -m "$1")
igl=$(realpath "$2")
villa=$(realpath "$3")/volume-cartographer/libs
self=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
mkdir "$out/igl"
sha256sum --check --status <(printf '%s  %s\n' \
  20bb39beb5a854a5a6083072816d3edd343934c33e0fda6c2e455be580f6ccaf "$villa/flatboi/flatboi.cpp" \
  bd6c500847a389e71f85f53c9c970d0574df9644a15131feebcefc49f548a318 "$villa/libigl_changes/include/igl/slim.cpp")
cp "$igl/include/igl/slim.h" "$villa/libigl_changes/include/igl/slim.cpp" "$out/igl/"
patch --batch --forward --output="$out/frontend.cpp" "$villa/flatboi/flatboi.cpp" -i "$self/../flatboi-no-heatmaps.patch"
# Resolve paths from the installed wheel metadata. Colab may have a system
# CUDA of a different version; compile and link against one coherent set.
nvdir=$(python -c 'from importlib.metadata import distribution; print(distribution("nvidia-cudss-cu12").locate_file("nvidia"))')
cvflags=$(pkg-config --cflags --libs opencv4)
eigenflags=$(pkg-config --cflags eigen3)
# pkg-config returns shell words for ordinary system installation paths.
read -r -a cv_args <<< "$cvflags"
read -r -a eigen_args <<< "$eigenflags"
"${CXX:-g++}" -std=c++17 -O2 -DNDEBUG -fopenmp -DPASTIX6 \
  -I"$self" -I"$out" -I"$igl/include" -I"$igl/include/igl" "${eigen_args[@]}" \
  -I"$nvdir/cu12/include" -I"$nvdir/cuda_runtime/include" -I"$nvdir/cuda_nvcc/include" \
  "$out/frontend.cpp" -L"$nvdir/cu12/lib" -L"$nvdir/cuda_runtime/lib" \
  -Wl,-rpath-link,"$nvdir/cublas/lib:$nvdir/cuda_nvrtc/lib" \
  -Wl,-rpath,"$nvdir/cu12/lib:$nvdir/cuda_runtime/lib:$nvdir/cublas/lib:$nvdir/cuda_nvrtc/lib" \
  -l:libcudss.so.1 -l:libcudart.so.12 "${cv_args[@]}" -o "$out/flatboi-cudss"
