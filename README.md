# rawops

Zero-PyTorch / Zero-Python / Zero-Triton / Zero-`aclnn` bare-metal GPU & NPU operator library:
- **Huawei Ascend 910C (`Ascend910_9392`)**: pure C-ABI library (`include/rawops/rawops_910c.h`, `librawops_910c.so`, `rawops_910c_static`) with RAW 4-stage ping-pong Ascend C Cube BF16 GEMM (`ascend910c/`, see [ascend910c/README.md](ascend910c/README.md) — `2.21×–2.39×` vs XEngine baseline, beats CANN `aclnnMm` on 5/7 shapes).
- **NVIDIA Blackwell (`sm_120`, RTX 5090)**: pure C++23 FTLC `-fdlopen` Host + PTX `mma.sync` / Decode GEMV BF16 kernels (`src/`).

## Using as an External Library (e.g. in `XEngine/deps/rawops`)

```cmake
# Static embedding into an existing C-ABI library (zero extra .so to deploy):
add_subdirectory(deps/rawops/ascend910c rawops_910c_build)
target_link_libraries(your_target PRIVATE rawops_910c_static)
```

```c
#include "rawops/rawops_910c.h"
// Auto-dispatches 16x96 / 48x96 K512 (decode) or 128x256 / 128x128 K256 (prefill)
int st = rawops_910c_bf16_gemm(a, b, c, M, N, K, /*trans_b=*/1, /*out_f32=*/0, max_aic, stream);
```

Or load `librawops_910c.so` directly via `dlopen` / Python `ctypes`.

## NVIDIA SM120 Architecture
- **Host (`src/host_bench.cpp`)**: Pure C++23 compiled with **`ftlc -std=c++23 -O3 -fdlopen`** (zero CUDA headers; loads `libcuda.so.1` via `dlopen`/`dlsym` and launches AOT `.cubin` directly via `cuLaunchKernel`).
- **Device (`src/gemm_kernels.cu`)**: Pure CUDA C++ + inline PTX compiled AOT via `nvcc -arch=sm_120 --cubin`, progressing from textbook tiling to FlashInfer-inspired Decode GEMV & Split-K Tensor Core MMA.

## Compile Speed & Footprint

| Component | Compiler | Wall Time | Output Size | External Runtime Deps |
| :--- | :--- | :--- | :--- | :--- |
| Host (`host_bench.cpp`) | **`ftlc 0.5.9 -fdlopen`** | **`0.044–0.084 s`** | `111 KiB` | `libc.so.6`, `libdl.so.2`, `libpthread.so.0` (no `libstdc++`) |
| Host (`host_bench.cpp`) | `g++ 16.2 -O3` | `1.981 s` | `44 KiB` | `libstdc++.so.6`, `libc.so.6` |
| Kernels (`gemm_kernels.cu`) | `nvcc 13.3 -arch=sm_120` | `~1.6 s` | `.cubin` | CUDA Driver (`libcuda.so.1`) |

- **Host CPU Launch Overhead (`ftlc -fdlopen` → `cuLaunchKernel`)**: **`2.43 µs/launch`**
- **Important FTLC `-fdlopen` Discovery**: FTLC limits `dlopen` calls to **≤ 15 integer/pointer arguments** (see `ftlc/docs/shared-libraries.md`).
  - `cuLaunchKernel` takes **11 args** → works directly with zero wrapper!
  - `cublasGemmEx` (19 args) and `cublasLtMatmul` (16 args) exceed 15 args → wrapped in a thin C-ABI reference shim (`src/cublas_ref.c`, only used for benchmarking/verification).

## RTX 5090 (`sm_120`) Measured Results

Shape: `C[M, 2048] = A[M, 5120] @ B[2048, 5120]^T` (BF16 in/out, FP32 accumulation, 128 MiB L2 flush before every timed run, median over 20–40 iterations). All kernels pass `cos_sim = 1.000000` vs `cuBLASLt`.

| `M` | `cuBLASLt` (BF16 Ref) | L1 Tiled (no TC, ~40 LOC) | L2 Decode GEMV (4W, ~80 LOC) | L3 MMA 16×64 Split-K (~130 LOC) | L3 MMA 64×64 / 128×128 (~180 LOC) | Best Ours vs `cuBLASLt` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `18.43 µs` (`1139 GB/s`) | `284.67 µs` (`6.5%`) | **`18.43 µs` (`1139 GB/s`)** | `20.45 µs` (`90.1%`) | `51.20 µs` (`36.0%`) | **`100.0%`** (tie) |
| **6** | `20.48 µs` (`1028 GB/s`) | `284.67 µs` (`7.2%`) | `24.58 µs` (`83.3%`) | **`20.45 µs` (`1030 GB/s`)** | `53.25 µs` (`38.5%`) | **`100.2%`** (tie/win) |
| **16** | `20.48 µs` (`1035 GB/s`) | `284.67 µs` (`7.2%`) | `36.86 µs` (`55.6%`) | **`20.48 µs` (`1035 GB/s`)** | `51.20 µs` (`40.0%`) | **`100.0%`** (tie) |
| **48** | `20.48 µs` (`49.2 TF`) | `284.67 µs` (`7.2%`) | — | **`24.58 µs` (`41.0 TF`)** | `53.25 µs` (`38.5%`) | **`83.3%`** |
| **192** | `28.67 µs` (`140.4 TF`) | `753.66 µs` (`3.8%`) | — | `59.36 µs` (`48.3%`) | **`55.30 µs` (`72.8 TF`)** | **`51.9%`** |
| **1024** | `106.50 µs` (`201.7 TF`) | `3091.46 µs` (`3.4%`) | — | — | **`143.33 µs` (`149.8 TF`)** | **`74.3%`** |
| **4096** | `395.23 µs` (`217.3 TF`) | — | — | — | **`479.23 µs` (`179.2 TF`)** | **`82.5%`** |

For comparison with XEngine's RTX 5090 **FlashInfer `b12x` MXFP8** (`5120×2048`):
- At `M = 6`, `b12x` MXFP8 is `15.52 µs` (half the weight bytes of BF16: 10.5 MB vs 21.0 MB).
- At `M = 4096`, `b12x` MXFP8 hits `442.65 TFLOPS` (`194.06 µs`), roughly 2× BF16 Tensor Core throughput (`217 TFLOPS`).

## Key Takeaways (Difficulty vs Performance)

1. **L1 (Textbook Tiling, ~40 LOC, ★☆☆☆☆)**: Only `3%–7%` of cuBLASLt — without Tensor Cores, hand-written CUDA is ~25× slower on prefill.
2. **L2 (Decode GEMV, ~80 LOC, ★★☆☆☆)**: Hits **`100%` of cuBLASLt** at `M = 1` (`18.43 µs`, `1139 GB/s`). Easy to write and saturate memory bandwidth.
3. **L3 Split-K MMA (`16×64`, ~130 LOC, ★★★☆☆)**: Adding Split-K + `mma.sync.m16n8k16` immediately jumps `M = 6, 16` from `40%` → **`100%` of cuBLASLt** (`20.45 µs`), because all 170 SMs on RTX 5090 stay busy!
4. **L3 Prefill MMA (`64×64` / `128×128`, ~180 LOC, ★★★★☆)**: Hits **`82.5%` of cuBLASLt** at `M = 4096` (`179.2 TFLOPS` vs `217.3 TFLOPS`) with zero register spills (`0 bytes spill`), `ldmatrix.x4`, `cp.async` 3-stage pipeline, and XOR swizzle.
5. **The Last 18% (`M = 192..4096`) & MXFP8/MXFP4 (★★★★★)**: Closing the remaining gap requires Blackwell TMA (`cp.async.bulk.tensor`), Warp Specialization (Producer/Consumer warpgroups), Persistent CTAs, `64×64` Split-K tuning for `M=192`, and `mxf8f6f4` block-32 scale layouts — where reusing CUTLASS/CuTe C++ AOT templates behind a pure C-ABI `.so` has much higher ROI than hand-writing PTX.

## Build & Run

```sh
# 1. Build Host with FTLC (-fdlopen)
make host

# 2. Build CUDA .cubin and cuBLASLt reference shim on GPU machine
make kernels ref

# 3. Run on GPU 1
./build/host_bench_ftlc 1 build/kernels.cubin ./build/libcublas_ref.so
```
