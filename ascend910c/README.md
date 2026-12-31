# Ascend 910C (`Ascend910_9392`) Pure C++ BF16 GEMM Benchmark

Zero-PyTorch / Zero-`torch_npu` / Zero-Python / Zero-`aclnn` BF16 GEMM operators on **Huawei Ascend 910C (24 AIC + 48 AIV cores/die)** comparing:
1. **XEngine current 910C BF16 GEMM** ([src/baseline_cube_gemm.cpp](src/baseline_cube_gemm.cpp), verbatim `dsv41_cube_bf16_gemm`: high-level `AscendC::Matmul` `128×128×64`, row-major grid)
2. **Huawei CANN 9.3.0 official `aclnnMm`** (`libopapi.so`)
3. **High-level tuned `AscendC::Matmul`** ([src/new_cube_gemm.cpp](src/new_cube_gemm.cpp))
4. **RAW 4-Stage Asynchronous Ping-Pong Cube GEMM** ([src/raw_cube_gemm.cpp](src/raw_cube_gemm.cpp), ~260 LOC, zero `AscendC::Matmul` API):
   - Direct `DataCopy(Nd2NzParams)` GM→L1 (2-deep `A1/B1` ping-pong, `BK_L1 = 512` for decode 96 KB HBM bursts / `BK_L1 = 256` for prefill)
   - Direct `LoadData2DParams` L1→L0A/L0B (2-deep `A2/B2` ping-pong, contiguous `srcStride=1` on `B^T`)
   - Direct `Mmad` + `Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>` (`F322BF16`) with cross-tile MTE2 prefetch & L2 Swizzle

## Measured Results on Ascend 910C Die 0 (`Ascend910_9392`)

Shape: `C[M, 2048] = A[M, 5120] @ B[2048, 5120]^T` (BF16 in/out, FP32 acc, 128 MiB L2 flush before every timed run, median over 15–30 iterations). Every single RAW kernel matches baseline bit-for-bit (`cos_sim = 1.000000, max_abs = 0.0000`).

| `M` | XEngine 910C (`128×128×64`) | CANN `aclnnMm` (Official) | High-Level Tuned (`new_cube`) | **RAW 4-Stage Ping-Pong (Ours)** | vs XEngine | **vs `aclnnMm`** |
| ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **1** | `27.44 µs` (`765 GB/s`) | `17.26 µs` (`1216 GB/s`) | `16.44 µs` (`1.67×`) | **`12.42 µs` (`1690 GB/s`)** (`16×96 K512`) | **`2.21×`** | **`1.39×` (+39%)** |
| **6** | `27.46 µs` (`767 GB/s`) | `17.12 µs` (`1230 GB/s`) | `16.44 µs` (`1.67×`) | **`12.42 µs` (`1696 GB/s`)** (`16×96 K512`) | **`2.21×`** | **`1.38×` (+38%)** |
| **16** | `28.44 µs` (`746 GB/s`) | `12.42 µs` (`1707 GB/s`) | `16.50 µs` (`1.72×`) | **`12.56 µs` (`1688 GB/s`)** (`16×96 K512`) | **`2.26×`** | **`0.99×` (tie)** |
| **48** | `30.48 µs` (`33.0 TF`) | `14.30 µs` (`70.4 TF`) | `18.58 µs` (`1.64×`) | **`12.92 µs` (`77.9 TF`, `1676 GB/s`)** (`48×96 K512`) | **`2.36×`** | **`1.11×` (+11%)** |
| **192** | `62.62 µs` (`64.3 TF`) | `28.02 µs` (`143.7 TF`) | `40.16 µs` (`1.56×`) | **`26.78 µs` (`150.4 TF`)** (`128×256 K256`) | **`2.34×`** | **`1.05×` (+5%)** |
| **1024** | `174.82 µs` (`122.8 TF`) | `76.36 µs` (`281.2 TF`) | `111.18 µs` (`1.57×`) | **`73.18 µs` (`293.5 TF`)** (`128×256 K256`) | **`2.39×`** | **`1.04×` (+4%)** |
| **4096** | `590.70 µs` (`145.4 TF`) | `257.10 µs` (`334.1 TF`) | `395.58 µs` (`1.49×`) | **`260.92 µs` (`329.2 TF`)** (`128×256 K256`) | **`2.26×`** | **`0.985×` (98.5%)** |

## Why RAW 4-Stage Ping-Pong Wins `2.21×–2.39×` vs XEngine & Beats `aclnnMm` on 5/7 Shapes

1. **Decode (`M = 1, 6, 16, 48`)**:
   - Wave-matched `TN = 96` lights up **22/24 AICores in 1 single wave** (vs 16/24 in XEngine's `TN=128`), exact `BM = 16` / `48` eliminates wasted Cube rows, and `BK_L1 = 512` streams **96 KB contiguous HBM bursts** into 2-deep L1 ping-pong → hits **`1696 GB/s`** effective bandwidth (**`12.42 µs`**, **+39% faster than `aclnnMm` at `M = 1, 6`** and **+11% faster at `M = 48`**!).
2. **Prefill (`M = 192, 1024, 4096`)**:
   - Full 128 KB L0C (`128×256`) + 384 KB 2-deep L1 (`BK_L1 = 256`) + 2-deep L0A/L0B (`BK_L0 = 64`) + cross-tile MTE2 prefetch + L2 Swizzle eliminates all `AscendC::Matmul` `mm.End()` pipeline drains → jumps from `145.4 TFLOPS` → **`329.2 TFLOPS` (`2.26×–2.39×` vs XEngine)**, beating `aclnnMm` at `M = 192` (`+5%`) and `M = 1024` (`+4%`), and matching `98.5%` at `M = 4096`.
3. **Zero Framework Overhead**:
   - Pure `aclrt` C-ABI launcher (`ACLRT_LAUNCH_KERNEL`) with zero `aclnnMmGetWorkspaceSize` host planning overhead and full ACLGraph capture compatibility.
