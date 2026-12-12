#!/usr/bin/env bash
# Builds kernels/excc_eq1445.ptx: the ExchangeCoin project's CUDA Equihash (144,5) kernels
# (eqcuda1445/, from https://github.com/EXCCoin/gominer commit b996c18, GPLv3) as PTX text, which
# the miner hands to the NVIDIA driver at run time. Built with clang, so NVIDIA's nvcc is not needed;
# clang only wants the toolkit's headers and libdevice:
#   pip download nvidia-cuda-nvcc-cu12 nvidia-cuda-runtime-cu12   (unzip both wheels)
#   CUDA_TK = a folder with include/ (both wheels' headers, plus an empty curand_mtgp32_kernel.h),
#             nvvm/ (from the nvcc wheel), bin/ptxas, and version.txt saying "CUDA Version 12.1.0"
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_TK:?set CUDA_TK to the toolkit folder (see the comment at the top)}"
clang++ -x cuda --cuda-path="$CUDA_TK" --cuda-gpu-arch=sm_75 --cuda-device-only -O3 -std=c++17 \
    -S -o ../../kernels/excc_eq1445.ptx eqcuda1445/solver.cu
grep -c '^\.visible \.entry' ../../kernels/excc_eq1445.ptx
